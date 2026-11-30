"""Unit tests for 3-layer drift monitoring (PSI, TVD/JSD, alerts) and LocalSQLiteStore."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rankguard.config import load_bank_marketing_config
from rankguard.monitor import (
    compute_categorical_drift,
    compute_psi,
    evaluate_delayed_outcomes,
    monitor_batch,
)
from rankguard.predict import MockBundle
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


def test_consecutive_batch_alerts_and_delayed_positives_gate(tmp_path) -> None:
    cfg = load_bank_marketing_config()
    store = LocalSQLiteStore(db_path=tmp_path / "mon.db")
    mock = MockBundle()
    mock.store = store
    mock.reference_stats = {
        "numeric_quantiles": {
            "age": {"bin_edges": [18.0, 28.0, 32.0, 35.0, 38.0, 41.0, 44.0, 48.0, 52.0, 57.0, 61.0]}
        },
        "categorical_distributions": {
            "job": {
                "distribution": {"admin.": 0.98, "unknown": 0.02},
                "unknown_rate": 0.02,
            }
        },
        "reference_metrics": {"lift_at_capacity": 2.0},
    }

    # Two shifted consecutive 600-row batches: age=60 (extreme PSI) + 30% unknown job (+28 pp)
    recs = _make_mock_records(600, age=60, job="admin.")
    for i in range(180):
        recs[i]["job"] = "unknown"

    r1 = monitor_batch(recs, mock, cfg, batch_id="b1", store=store)
    assert r1["auto_retrain_triggered"] is False
    # First batch should not fire consecutive-batch alerts yet
    rules1 = {a["rule"] for a in r1["alerts"]}
    assert "psi_consecutive_batches" not in rules1

    r2 = monitor_batch(recs, mock, cfg, batch_id="b2", store=store)
    rules2 = {a["rule"] for a in r2["alerts"]}
    assert "psi_consecutive_batches" in rules2
    assert "missing_unknown_consecutive_batches" in rules2
    assert r2["auto_retrain_triggered"] is False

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
    assert l3_big["auto_retrain_triggered"] is False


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
