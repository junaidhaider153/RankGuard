"""Boundary, payload-limit, OpenAPI, and Hypothesis property tests for API (S-07)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from rankguard.api import MaxBodySizeMiddleware, create_app
from rankguard.config import PolicyConfig, get_repo_root, load_configs
from rankguard.data import load_dev_data
from rankguard.predict import BundleManager
from rankguard.storage import LocalSQLiteStore
from rankguard.validation import (
    MAX_CATEGORICAL_LENGTH,
    MAX_RECORD_ID,
    validate_inference_records,
)


def _base_record(record_id: int = 1) -> dict[str, Any]:
    return {
        "record_id": record_id,
        "age": 35,
        "pdays": 999,
        "previous": 0,
        "job": "admin.",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "poutcome": "nonexistent",
    }


def _make_client(
    tmp_path: Path, *, allow_capacity_override: bool = False
) -> tuple[TestClient, BundleManager]:
    root = get_repo_root()
    cfg, pol_cfg = load_configs()
    if allow_capacity_override:
        pol_dict = pol_cfg.model_dump()
        pol_dict["service_limits"]["allow_capacity_override"] = True
        pol_cfg = PolicyConfig.model_validate(pol_dict)
    store = LocalSQLiteStore(db_path=tmp_path / "bounds.db", default_bundle_version="v1.0.1")
    mgr = BundleManager(
        bundles_root=root / "artifacts",
        store=store,
        bank_cfg=cfg,
        policy_cfg=pol_cfg,
    )
    assert mgr.load("v1.0.1"), mgr.status_reason
    app = create_app(manager=mgr)
    return TestClient(app, raise_server_exceptions=False), mgr


@pytest.mark.req("SVC-003", "SVC-004", "NFR-005")
@pytest.mark.needs_data
def test_api_bounds_huge_record_id_long_strings_body_limit_and_openapi(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    client, mgr = _make_client(tmp_path)

    # 1. Huge record_id (2**70, 2**1024) -> structured 422 (/predict) or 200+errors (/predict-batch)
    for bad_rid in (2**70, 2**1024, MAX_RECORD_ID + 1, -1):
        rec = _base_record(record_id=1)
        rec["record_id"] = bad_rid
        r1 = client.post("/predict", json=rec)
        assert r1.status_code == 422
        assert r1.json()["detail"]["errors"][0]["code"] == "out_of_range"

        rb = client.post("/predict-batch", json={"records": [rec]})
        assert rb.status_code == 200
        body = rb.json()
        assert body["valid_count"] == 0
        assert body["errors"][0]["code"] == "out_of_range"

    # Exactly MAX_RECORD_ID succeeds cleanly without SQLite OverflowError
    ok_max_rid = _base_record(record_id=MAX_RECORD_ID)
    assert client.post("/predict", json=ok_max_rid).status_code == 200

    # 2. Categorical length > MAX_CATEGORICAL_LENGTH rejected cleanly (no 500)
    long_rec = _base_record(record_id=2)
    long_rec["job"] = "x" * (MAX_CATEGORICAL_LENGTH + 1)
    r_long = client.post("/predict", json=long_rec)
    assert r_long.status_code == 422
    assert r_long.json()["detail"]["errors"][0]["code"] == "out_of_range"

    # 1 MB string inside body exceeding max_request_body_bytes -> 413
    huge_rec = _base_record(record_id=3)
    huge_rec["job"] = "a" * (1_048_576 + 100)
    r_413 = client.post("/predict", json=huge_rec)
    assert r_413.status_code == 413
    assert r_413.json()["error"] == "payload_too_large"

    # 3. Default allow_capacity_override=False rejects capacity_override with 422
    cfg, _ = load_configs()
    dev_df = load_dev_data(cfg)
    row = dev_df.iloc[28831]
    real_rec = {
        "record_id": int(row["record_id"]),
        **{
            c: row[c].item() if hasattr(row[c], "item") else row[c]
            for c in mgr.feature_schema["required_columns"]
        },
    }
    r_cap_denied = client.post(
        "/predict-batch",
        json={"records": [real_rec], "capacity_override": 0.3},
    )
    assert r_cap_denied.status_code == 422

    # When opted in via config, capacity_override works and emits audit warning log
    client_opt_in, _ = _make_client(tmp_path / "opt_in", allow_capacity_override=True)
    with caplog.at_level(logging.WARNING, logger="rankguard.api"):
        r_cap_ok = client_opt_in.post(
            "/predict-batch",
            json={"records": [real_rec], "capacity_override": 0.3},
        )
    assert r_cap_ok.status_code == 200
    assert any("capacity_override applied" in m for m in caplog.messages)

    # 4. OpenAPI schema documents D04 status-code conventions
    openapi = client.get("/openapi.json").json()
    assert "D04" in openapi["info"]["description"]
    assert "valid_count=0" in openapi["paths"]["/predict-batch"]["post"]["description"]


@pytest.mark.needs_data
def test_streamed_body_limit_and_structured_500_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    client, mgr = _make_client(tmp_path)

    # Unhandled exception returns structured JSON 500 without leaking traceback or secret message
    def _boom(_record: Any) -> dict[str, Any]:
        raise RuntimeError("INTERNAL_SECRET_SHOULD_NOT_LEAK")

    monkeypatch.setattr(mgr, "score_single", _boom)
    r_500 = client.post("/predict", json=_base_record(record_id=10))
    assert r_500.status_code == 500
    assert r_500.json() == {
        "error": "internal_server_error",
        "detail": "An unexpected internal error occurred.",
    }
    assert "INTERNAL_SECRET_SHOULD_NOT_LEAK" not in r_500.text

    # Streamed body without Content-Length exceeding max_bytes triggers ASGI 413
    sent_messages: list[dict[str, Any]] = []

    async def _dummy_app(_scope: Any, _receive: Any, _send: Any) -> None:
        raise AssertionError("downstream app must not run on oversized stream")

    mw = MaxBodySizeMiddleware(_dummy_app, max_bytes=128)
    chunks = [b"x" * 80, b"y" * 80]

    async def _receive() -> dict[str, Any]:
        if chunks:
            return {"type": "http.request", "body": chunks.pop(0), "more_body": bool(chunks)}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(msg: dict[str, Any]) -> None:
        sent_messages.append(msg)

    asyncio.run(mw({"type": "http", "headers": []}, _receive, _send))
    assert sent_messages[0]["status"] == 413


_ANY_RID = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**80), max_value=2**80),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=12),
)
_ANY_NUM = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**100), max_value=2**100),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=12),
)
_ANY_CAT = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10, max_value=10),
    st.text(max_size=90),
)


@pytest.mark.req("SVC-002", "SVC-003", "SVC-004")
@given(
    rid=_ANY_RID,
    age=_ANY_NUM,
    pdays=_ANY_NUM,
    previous=_ANY_NUM,
    job=_ANY_CAT,
    marital=_ANY_CAT,
)
@settings(max_examples=75, deadline=None)
def test_hypothesis_no_500_on_fuzz_inputs(
    tmp_path_factory: pytest.TempPathFactory,
    rid: Any,
    age: Any,
    pdays: Any,
    previous: Any,
    job: Any,
    marital: Any,
) -> None:
    # Lazily cache TestClient once per test run for fast property testing
    if not hasattr(test_hypothesis_no_500_on_fuzz_inputs, "_client"):
        tmp_dir = tmp_path_factory.mktemp("hyp_api")
        client, mgr = _make_client(tmp_dir)
        test_hypothesis_no_500_on_fuzz_inputs._client = client  # type: ignore[attr-defined]
        test_hypothesis_no_500_on_fuzz_inputs._schema = mgr.feature_schema  # type: ignore[attr-defined]

    client: TestClient = test_hypothesis_no_500_on_fuzz_inputs._client  # type: ignore[attr-defined]
    schema: dict[str, Any] = test_hypothesis_no_500_on_fuzz_inputs._schema  # type: ignore[attr-defined]

    rec = _base_record(record_id=1)
    rec["record_id"] = rid
    rec["age"] = age
    rec["pdays"] = pdays
    rec["previous"] = previous
    rec["job"] = job
    rec["marital"] = marital

    # Direct validator never raises unhandled exceptions
    validate_inference_records([rec], schema, strict_extra_fields=True)

    payload_single = json.dumps(rec, allow_nan=True).encode("utf-8")
    r_single = client.post(
        "/predict",
        content=payload_single,
        headers={"Content-Type": "application/json"},
    )
    assert r_single.status_code in (200, 422), (
        f"/predict returned {r_single.status_code}: {r_single.text}"
    )

    payload_batch = json.dumps({"records": [rec]}, allow_nan=True).encode("utf-8")
    r_batch = client.post(
        "/predict-batch",
        content=payload_batch,
        headers={"Content-Type": "application/json"},
    )
    assert r_batch.status_code in (200, 422), (
        f"/predict-batch returned {r_batch.status_code}: {r_batch.text}"
    )
