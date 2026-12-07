"""Unit tests for 3-layer drift monitoring (PSI, TVD/JSD, alerts) and LocalSQLiteStore."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rankguard.config import (
    ACTIVE_BUNDLE,
    get_repo_root,
    load_bank_marketing_config,
    load_configs,
)
from rankguard.data import load_dev_data
from rankguard.monitor import (
    build_monitoring_reference_stats,
    compute_categorical_drift,
    compute_psi,
    evaluate_delayed_outcomes,
    monitor_batch,
    replay_policy_validation_against_monitoring_ref,
    route_monitoring_alerts,
)
from rankguard.predict import BundleManager, MockBundle
from rankguard.storage.local_sqlite import LocalSQLiteStore
from rankguard.validation import validate_inference_records


def _make_mock_records(n: int = 520, *, age: int = 40, job: str = "admin.") -> list[dict]:
    mock = MockBundle()
    base = {
        "age": age,
        "job": job,
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "pdays": 999,
        "previous": 0,
        "poutcome": "nonexistent",
    }
    cols = set(mock.feature_schema["required_columns"])
    row_tpl = {k: v for k, v in base.items() if k in cols}
    return [{"record_id": i + 1, **row_tpl} for i in range(n)]


@pytest.mark.req("OPS-004")
def test_psi_identical_vs_shifted_and_constant() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=40.0, scale=8.0, size=2000)
    same = rng.normal(loc=40.0, scale=8.0, size=1000)
    shifted = rng.normal(loc=65.0, scale=8.0, size=1000)

    psi_same = compute_psi(ref, same, n_bins=10, eps=1e-6)
    psi_shifted = compute_psi(ref, shifted, n_bins=10, eps=1e-6)
    assert psi_same < 0.05
    assert psi_shifted > 0.20

    # Constant reference feature (like train previous == 0): must not crash
    const_ref = np.zeros(500)
    const_act = np.concatenate([np.zeros(400), np.ones(100)])
    psi_const = compute_psi(const_ref, const_act, n_bins=10, eps=1e-6)
    assert np.isfinite(psi_const) and psi_const > 0.20


@pytest.mark.req("OPS-004")
def test_categorical_drift_tvd_jsd_and_unseen_bucket() -> None:
    ref = {"admin.": 0.5, "technician": 0.4, "unknown": 0.1}
    same_series = pd.Series(["admin."] * 50 + ["technician"] * 40 + ["unknown"] * 10)
    d_same = compute_categorical_drift(same_series, ref, eps=1e-6)
    assert d_same["tvd"] < 1e-4
    assert d_same["jsd"] < 1e-4
    assert d_same["unseen_rate"] == 0.0

    shifted_series = pd.Series(["astronaut"] * 80 + ["unknown"] * 20)
    d_shift = compute_categorical_drift(shifted_series, ref, eps=1e-6)
    assert 0.0 <= d_shift["tvd"] <= 1.0
    assert 0.0 <= d_shift["jsd"] <= 1.0
    assert d_shift["tvd"] > 0.5
    assert d_shift["unseen_rate"] == 0.8
    assert d_shift["unknown_rate"] == 0.2


@pytest.mark.req("OPS-003", "OPS-007", "NFR-005")
def test_local_sqlite_store_crud_and_rollback(tmp_path) -> None:
    db_path = tmp_path / "telemetry.db"
    store = LocalSQLiteStore(db_path=db_path, default_bundle_version="v1.0.0")
    assert store.get_active_bundle_version() == "v1.0.0"

    store.set_active_bundle_version("v0.9.0", "drill_rollback", sha256_manifest="abc123")
    assert store.get_active_bundle_version() == "v0.9.0"

    store.log_predictions(
        "batch_1",
        [
            {
                "prediction_id": "p1",
                "record_id": 101,
                "model_version": "v1.0.0",
                "policy_version": "policy_v1.0.0",
                "probability": 0.42,
                "threshold_positive": False,
                "selected": True,
                "predicted_duration_sec": 210.0,
                "anomaly_warning": False,
            }
        ],
    )
    matched = store.ingest_delayed_labels(
        [
            {
                "prediction_id": "p1",
                "record_id": 101,
                "observed_y": 1,
                "observed_duration_sec": 300.0,
            }
        ]
    )
    assert matched == 1
    joined = store.get_joined_outcomes()
    assert len(joined) == 1
    assert joined[0]["observed_y"] == 1

    store.save_drift_report(
        {
            "report_id": "r1",
            "batch_id": "batch_1",
            "model_version": "v1.0.0",
            "valid_rows": 100,
            "rejected_rows": 0,
            "psi": {"age": 0.1},
            "jsd": {"job": 0.02},
            "alerts": [],
        }
    )
    hist = store.get_drift_history(limit=5)
    assert len(hist) == 1 and hist[0]["batch_id"] == "batch_1"


@pytest.mark.req("OPS-003", "OPS-005")
def test_consecutive_batch_alerts_and_delayed_positives_gate(tmp_path) -> None:
    cfg = load_bank_marketing_config()
    store = LocalSQLiteStore(db_path=tmp_path / "mon.db")
    mock = MockBundle(
        reference_stats={
            "numeric_quantiles": {
                "age": {
                    "bin_edges": [18.0, 28.0, 32.0, 35.0, 38.0, 41.0, 44.0, 48.0, 52.0, 57.0, 61.0]
                }
            },
            "categorical_distributions": {
                "job": {
                    "distribution": {"admin.": 0.98, "unknown": 0.02},
                    "unknown_rate": 0.02,
                }
            },
            "reference_metrics": {"lift_at_capacity": 2.0},
        }
    )
    mock.store = store

    # Two shifted consecutive 600-row batches: age=60 (extreme PSI) + 30% unknown job (+28 pp)
    recs = _make_mock_records(600, age=60, job="admin.")
    for i in range(180):
        recs[i]["job"] = "unknown"

    r1 = monitor_batch(recs, mock, cfg, batch_id="b1", store=store)
    assert r1["auto_retrain_policy"] == "disabled_by_design"
    # First batch should not fire consecutive-batch alerts yet
    rules1 = {a["rule"] for a in r1["alerts"]}
    assert "psi_consecutive_batches" not in rules1

    r2 = monitor_batch(recs, mock, cfg, batch_id="b2", store=store)
    rules2 = {a["rule"] for a in r2["alerts"]}
    assert "psi_consecutive_batches" in rules2
    assert "missing_unknown_consecutive_batches" in rules2
    assert r2["auto_retrain_policy"] == "disabled_by_design"

    # Check delayed outcome < 200 positives vs >= 200 positives gate
    # Add 50 positives first
    preds = [
        {
            "prediction_id": f"pred_{i}",
            "record_id": i,
            "model_version": "v1.0.0",
            "policy_version": "policy_v1.0.0",
            "probability": 0.1 + 0.001 * i,
            "threshold_positive": False,
            "selected": i >= 180,
            "predicted_duration_sec": 200.0,
            "anomaly_warning": False,
        }
        for i in range(250)
    ]
    store.log_predictions("delayed_b", preds)
    store.ingest_delayed_labels(
        [
            {"prediction_id": f"pred_{i}", "record_id": i, "observed_y": 1 if i < 50 else 0}
            for i in range(250)
        ]
    )
    l3_small = evaluate_delayed_outcomes(store, mock, cfg)
    assert l3_small["sufficient_positives"] is False
    assert l3_small["average_precision"] is None

    # Ingest enough positives (>= 200) and inverted ranking so lift drops > 20%
    store.ingest_delayed_labels(
        [
            {
                "prediction_id": f"pred_{i}",
                "record_id": i,
                "observed_y": 1 if i < 205 else 0,
            }
            for i in range(250)
        ]
    )
    l3_big = evaluate_delayed_outcomes(store, mock, cfg)
    assert l3_big["sufficient_positives"] is True
    assert l3_big["positives"] == 205
    assert l3_big["average_precision"] is not None
    assert l3_big["auto_retrain_policy"] == "disabled_by_design"


@pytest.mark.req("OPS-005", "OPS-006")
@pytest.mark.needs_data
def test_near_constant_numeric_binary_drift_monitoring_ref_and_alert_sink(tmp_path: Path) -> None:
    """S-10: train+calibration ref + binary near-constant drift + JSONL alert sink."""
    cfg, pol_cfg = load_configs()
    dev_df = load_dev_data(cfg)
    mon_ref = build_monitoring_reference_stats(
        dev_df, cfg, output_path=tmp_path / "monitoring_ref.json"
    )
    assert mon_ref["scope"] == "monitoring_only_not_for_training"
    assert mon_ref["reference_partition"] == "train_plus_calibration_[0,28831)"
    assert mon_ref["numeric_quantiles"]["previous"]["is_near_constant"] is True
    assert mon_ref["numeric_quantiles"]["pdays"]["is_near_constant"] is True
    assert mon_ref["numeric_quantiles"]["age"]["is_near_constant"] is False

    mgr = BundleManager(
        bundles_root=get_repo_root() / "artifacts", bank_cfg=cfg, policy_cfg=pol_cfg
    )
    assert mgr.load("v1.0.1")

    sink = tmp_path / "alerts.jsonl"
    replay = replay_policy_validation_against_monitoring_ref(
        dev_df,
        mgr,
        cfg,
        monitoring_ref=mon_ref,
        output_path=tmp_path / "pol_val_mon.json",
        alert_sink_path=sink,
    )
    assert replay["auto_retrain_policy"] == "disabled_by_design"
    # Continuous PSI map excludes near-constant previous/pdays
    b0 = replay["batches"][0]
    assert "age" in b0["psi"]
    assert "previous" not in b0["psi"] and "pdays" not in b0["psi"]
    assert "previous" in b0["near_constant_numeric_drift"]
    assert "pdays" in b0["near_constant_numeric_drift"]
    # Any fired alert uses only documented rules (e.g., near_constant_consecutive_batches / psi)
    all_rules = {a["rule"] for b in replay["batches"] for a in b["alerts"]}
    assert all_rules <= {
        "near_constant_consecutive_batches",
        "psi_consecutive_batches",
        "missing_unknown_consecutive_batches",
    }

    # Explicit alert routing test writes structured JSONL with owner metadata
    routed = route_monitoring_alerts(
        [{"severity": "INVESTIGATE", "rule": "psi_consecutive_batches", "message": "test psi"}],
        batch_id="b_route",
        model_version="v1.0.1",
        alert_sink_path=sink,
    )
    assert routed == 1
    lines = [json.loads(line) for line in sink.read_text(encoding="utf-8").strip().splitlines()]
    assert any(ev["batch_id"] == "b_route" and ev["owner"] == "ml_oncall" for ev in lines)


@pytest.mark.req("OPS-005", "NFR-006")
def test_p21_alert_webhook_requires_https_scheme(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P2-1: Reject file://, http://, and malformed webhook URLs before calling urlopen."""
    import urllib.request

    from rankguard.monitor import validate_alert_webhook_url

    called_urls: list[str] = []

    class _DummyResponse:
        def __enter__(self) -> _DummyResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: object, timeout: float = 2.0) -> _DummyResponse:
        called_urls.append(getattr(req, "full_url", str(req)))
        return _DummyResponse()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    alerts = [{"severity": "WARN", "rule": "psi_consecutive_batches", "message": "test"}]
    for bad_url in (
        "file:///etc/passwd",
        "http://alerts.example.com/hook",
        "ftp://alerts.example.com/hook",
        "https:///missing-host",
        "https://alerts.example.com/hook\r\nX-Test: 1",
    ):
        with pytest.raises(ValueError, match="https://|control characters"):
            validate_alert_webhook_url(bad_url)
        with pytest.raises(ValueError, match="https://|control characters"):
            route_monitoring_alerts(
                alerts,
                batch_id="b_bad_hook",
                model_version="v1.0.2",
                alert_sink_path=tmp_path / "alerts.jsonl",
                webhook_url=bad_url,
            )
    assert called_urls == []

    monkeypatch.setenv("RANKGUARD_ALERT_WEBHOOK_URL", "file:///C:/Windows/win.ini")
    with pytest.raises(ValueError, match="https://"):
        route_monitoring_alerts(
            alerts,
            batch_id="b_bad_env",
            model_version="v1.0.2",
        )
    assert called_urls == []

    monkeypatch.setenv("RANKGUARD_ALERT_WEBHOOK_URL", "https://hooks.example.com/rankguard")
    routed = route_monitoring_alerts(
        alerts,
        batch_id="b_ok",
        model_version="v1.0.2",
        alert_sink_path=tmp_path / "alerts_ok.jsonl",
    )
    assert routed == 1
    assert called_urls == ["https://hooks.example.com/rankguard"]


@pytest.mark.req("OPS-005", "GOV-003")
def test_p22_monitoring_reference_hash_pinned_and_bundle_ref_readonly(tmp_path: Path) -> None:
    """P2-2: Pin monitoring reference stats by SHA-256 and lock runtime reference_stats."""
    from rankguard.config import (
        ACTIVE_BUNDLE,
        get_repo_root,
        load_configs,
        load_trusted_monitoring_reference,
    )
    from rankguard.monitor import load_verified_monitoring_reference_stats
    from rankguard.predict import BundleManager

    pin = load_trusted_monitoring_reference()
    assert pin["path"] == "reports/monitoring_reference_stats.json"
    verified = load_verified_monitoring_reference_stats()
    assert verified["reference_partition"] == "train_plus_calibration_[0,28831)"

    # Tampered reference file must fail closed on single-read SHA-256 check
    tampered_ref = tmp_path / "tampered_monitoring_ref.json"
    tampered_ref.write_text('{"scope": "tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_monitoring_reference_stats(tampered_ref)

    # Missing/invalid pin entry in trust root must fail closed
    bad_trust = tmp_path / "bad_trusted_bundles.json"
    bad_trust.write_text('{"active_bundle": "v1.0.2", "trusted_bundles": {}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="monitoring_reference_stats"):
        load_trusted_monitoring_reference(bad_trust)

    # BundleManager.reference_stats rejects runtime setter mutation & returns deep copies
    cfg, pol_cfg = load_configs()
    mgr = BundleManager(
        bundles_root=get_repo_root() / "artifacts", bank_cfg=cfg, policy_cfg=pol_cfg
    )
    assert mgr.load(ACTIVE_BUNDLE)
    with pytest.raises(AttributeError):
        mgr.reference_stats = {"tampered": True}  # type: ignore[misc]
    ref_copy = mgr.reference_stats
    ref_copy["tampered_nested"] = True
    assert "tampered_nested" not in mgr.reference_stats


@pytest.mark.req("SVC-004", "SVC-006")
def test_validate_inference_records_error_codes() -> None:
    mock = MockBundle()
    valid_rec = _make_mock_records(1)[0]
    batch = [
        valid_rec,
        {**valid_rec, "record_id": 1},  # duplicate_record_id
        {k: v for k, v in valid_rec.items() if k != "age"} | {"record_id": 2},  # missing_field
        {**valid_rec, "record_id": 3, "duration": 100},  # forbidden_field
        {**valid_rec, "record_id": 4, "extra_col": 1},  # unexpected_field
        {**valid_rec, "record_id": 5, "age": "forty"},  # invalid_type
        {**valid_rec, "record_id": 6, "age": 999},  # out_of_range
        {**valid_rec, "record_id": 7, "age": float("inf")},  # non_finite
        "not_a_mapping",  # invalid_shape
    ]
    valid_df, row_idx, rids, errors = validate_inference_records(batch, mock.feature_schema)
    assert len(valid_df) == 1
    assert row_idx == [0]
    assert rids == [1]
    assert {e.code for e in errors} == {
        "duplicate_record_id",
        "missing_field",
        "forbidden_field",
        "unexpected_field",
        "invalid_type",
        "out_of_range",
        "non_finite",
        "invalid_shape",
    }


@pytest.mark.req("GOV-005", "NFR-002")
def test_sqlite_hardening_fk_wal_retention_and_handover_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-11: WAL + busy_timeout + FK enforcement, retention cleanup, backend guard, zip filter."""
    import importlib.util
    import sqlite3

    from rankguard.storage import get_telemetry_store

    store = LocalSQLiteStore(db_path=tmp_path / "hardened.db")
    with store._connect() as conn:
        jm = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        bt = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
        fk = int(conn.execute("PRAGMA foreign_keys").fetchone()[0])
        assert jm == "wal"
        assert bt >= 5000
        assert fk == 1
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO delayed_outcomes (prediction_id, record_id, observed_y, matured_at) "
                "VALUES ('missing_parent', 999, 1, '2026-01-01T00:00:00Z')"
            )

    # Retention cleanup removes stale rows while preserving recent ones & bundle_registry
    old_ts = "2020-01-01T00:00:00+00:00"
    new_ts = "2099-01-01T00:00:00+00:00"
    store.log_predictions(
        "old_b",
        [
            {
                "prediction_id": "p_old",
                "record_id": 1,
                "model_version": "v1.0.1",
                "policy_version": "policy_v1.0.0",
                "probability": 0.2,
                "threshold_positive": False,
                "selected": False,
                "predicted_duration_sec": 30.0,
                "scored_at": old_ts,
            },
            {
                "prediction_id": "p_new",
                "record_id": 2,
                "model_version": "v1.0.1",
                "policy_version": "policy_v1.0.0",
                "probability": 0.3,
                "threshold_positive": False,
                "selected": False,
                "predicted_duration_sec": 30.0,
                "scored_at": new_ts,
            },
        ],
    )
    store.ingest_delayed_labels(
        [
            {"prediction_id": "p_old", "observed_y": 1, "matured_at": old_ts},
            {"prediction_id": "p_new", "observed_y": 0, "matured_at": new_ts},
        ]
    )
    store.save_drift_report(
        {
            "report_id": "d_old",
            "batch_id": "old_b",
            "model_version": "v1.0.1",
            "valid_rows": 1,
            "rejected_rows": 0,
            "created_at": old_ts,
        }
    )

    dry = store.cleanup_old_records(older_than_days=30, dry_run=True)
    assert dry["deleted_prediction_logs"] == 1
    assert dry["deleted_delayed_outcomes"] == 1
    assert dry["deleted_drift_reports"] == 1

    cleaned = store.cleanup_old_records(older_than_days=30, dry_run=False)
    assert cleaned["deleted_prediction_logs"] == 1
    joined = store.get_joined_outcomes()
    assert len(joined) == 1 and joined[0]["prediction_id"] == "p_new"
    assert store.get_active_bundle_version() == ACTIVE_BUNDLE

    # Unimplemented Supabase backend fails loudly
    monkeypatch.setenv("STORAGE_BACKEND", "supabase")
    with pytest.raises(ValueError, match="Unsupported STORAGE_BACKEND"):
        get_telemetry_store(db_path=tmp_path / "unused.db")
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)
    monkeypatch.delenv("LOCAL_SQLITE_PATH", raising=False)
    monkeypatch.setattr("rankguard.storage.local_sqlite.get_repo_root", lambda: tmp_path)
    default_store = get_telemetry_store()
    assert isinstance(default_store, LocalSQLiteStore)
    assert default_store.db_path == tmp_path / ".rankguard" / "telemetry.db"

    # make_handover.keep excludes .rankguard and SQLite files
    spec = importlib.util.spec_from_file_location(
        "make_handover", get_repo_root() / "scripts" / "make_handover.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.keep(".rankguard/telemetry.db") is False
    assert mod.keep("foo/bar.sqlite3") is False
    assert mod.keep("artifacts/v1.0.1/calibrator.joblib") is True
