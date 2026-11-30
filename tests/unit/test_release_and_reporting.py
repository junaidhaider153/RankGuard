"""Unit tests for release gates, pre-freeze locks, bootstrap CI, and slice weak-evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from rankguard.config import get_repo_root, load_configs
from rankguard.data import load_dev_data
from rankguard.predict import BundleManager
from rankguard.release import compute_release_decision, evaluate_release_gates_from_dicts
from rankguard.reporting import (
    compute_slice_metrics,
    evaluate_frozen_final_test,
    moving_block_bootstrap_ci,
    run_dev_error_analysis,
)
from rankguard.validation import FinalTestLockError


def _mock_freeze_manifest() -> dict[str, Any]:
    gates = {
        "bootstrap": {
            "method": "moving_block",
            "block_length": 200,
            "n_resamples": 200,
            "confidence_level": 0.95,
        },
        "go": {
            "ap_ci_lower_gt_random_ap": True,
            "lift_at_20pct_ci_lower_gt": 1.0,
            "offline_value_at_20pct_gt": 0.0,
            "max_relative_brier_deterioration_vs_policy_val": 0.25,
            "max_hard_operational_or_parity_failures": 0,
        },
        "limited_pilot": {"rule": "test"},
        "no_go_criteria": ["other"],
    }
    gates_sha = hashlib.sha256(
        json.dumps(gates, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "data_sha256": "d" * 64,
        "split_sha256": "s" * 64,
        "release_gates_sha256": gates_sha,
        "freeze_manifest_sha256": "f" * 64,
        "artifacts": {"clf_pipeline.joblib": "a" * 64},
        "release_gates": gates,
        "dev_metrics": {
            "signal_gate_g0": {"verdict": "NO_DETECTABLE_SIGNAL"},
            "policy_validation": {
                "prevalence": 0.12,
                "average_precision": 0.18,
                "lift_at_20pct": 1.6,
                "brier_score": 0.10,
                "reg_mae_seconds": 185.0,
            },
        },
    }


def _mock_final_metrics(
    *,
    ap_lo: float = 0.14,
    lift_lo: float = 1.25,
    random_ap: float = 0.10,
    offline_val: float = 5000.0,
    brier: float = 0.11,
    hard_fail: int = 0,
) -> dict[str, Any]:
    return {
        "hard_operational_or_parity_failures": hard_fail,
        "mean_calibrated_probability": 0.105,
        "random_baseline_ap_at_test_prevalence": random_ap,
        "classification": {
            "prevalence": random_ap,
            "average_precision": ap_lo + 0.02,
            "brier_score": brier,
        },
        "moving_block_bootstrap": {
            "average_precision": {"ci_lower": ap_lo, "ci_upper": ap_lo + 0.05},
            "lift_at_20pct": {"ci_lower": lift_lo, "ci_upper": lift_lo + 0.3},
        },
        "policy": {
            "expected_value_capped_20pct": {
                "lift_at_capacity": lift_lo + 0.15,
                "offline_value": offline_val,
            }
        },
        "regression_workload": {"mae_seconds": 180.0, "total_workload_bias_pct": -3.0},
    }


def test_release_and_final_eval_refuse_before_freeze(tmp_path: Path) -> None:
    missing_freeze = tmp_path / "freeze_manifest.json"
    with pytest.raises(FinalTestLockError):
        compute_release_decision(
            final_metrics_path=tmp_path / "final_metrics.json",
            freeze_manifest_path=missing_freeze,
        )

    mgr = BundleManager(bundles_root=get_repo_root() / "artifacts")
    with pytest.raises(FinalTestLockError):
        evaluate_frozen_final_test(
            mgr,
            allow_final_test=False,
            freeze_manifest_path=missing_freeze,
        )


def test_release_gate_decision_branches_and_tamper_detection() -> None:
    fm = _mock_freeze_manifest()

    go_res = evaluate_release_gates_from_dicts(_mock_final_metrics(), fm)
    assert go_res["decision"] == "GO"

    # LIMITED PILOT: lift > 1.0, but Brier deterioration > 0.25 (0.14 vs 0.10 = 0.40)
    lp_brier = evaluate_release_gates_from_dicts(_mock_final_metrics(brier=0.14), fm)
    assert lp_brier["decision"] == "LIMITED PILOT"

    # LIMITED PILOT: lift > 1.0, but negative offline value
    lp_val = evaluate_release_gates_from_dicts(_mock_final_metrics(offline_val=-100.0), fm)
    assert lp_val["decision"] == "LIMITED PILOT"

    # NO-GO: lift CI lower <= 1.0
    nogo_lift = evaluate_release_gates_from_dicts(_mock_final_metrics(lift_lo=0.95), fm)
    assert nogo_lift["decision"] == "NO-GO"

    # NO-GO: AP CI lower <= random AP at test prevalence (with lift <= 1.0 -> NO-GO)
    nogo_ap = evaluate_release_gates_from_dicts(_mock_final_metrics(ap_lo=0.09, lift_lo=1.2), fm)
    assert nogo_ap["decision"] == "NO-GO"

    # NO-GO: hard operational/parity failure overrides everything
    nogo_fail = evaluate_release_gates_from_dicts(_mock_final_metrics(hard_fail=1), fm)
    assert nogo_fail["decision"] == "NO-GO"

    # Tampered release gates hash must raise FinalTestLockError
    tampered = json.loads(json.dumps(fm))
    tampered["release_gates"]["go"]["max_relative_brier_deterioration_vs_policy_val"] = 0.99
    with pytest.raises(FinalTestLockError, match="hash mismatch"):
        evaluate_release_gates_from_dicts(_mock_final_metrics(), tampered)


def test_slice_weak_evidence_flags_and_moving_block_bootstrap() -> None:
    rng = np.random.default_rng(7)
    n = 600
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 65, size=n),
            "marital": ["married"] * 520 + ["single"] * 70 + ["divorced"] * 10,
            "previous": [0] * 580 + [1] * 20,
            "poutcome": ["nonexistent"] * 595 + ["success"] * 5,
            "job": ["admin."] * 590 + ["unknown"] * 10,
            "education": ["university.degree"] * 600,
            "default": ["no"] * 600,
        }
    )
    y = np.zeros(n, dtype=np.int64)
    y[::7] = 1
    probs = np.clip(0.05 + 0.3 * y + rng.normal(0, 0.05, size=n), 0.01, 0.99)
    sel = probs >= np.quantile(probs, 0.80)

    slices = {r["slice"]: r for r in compute_slice_metrics(df, y, probs, sel)}
    assert slices["all_rows"]["weak_evidence"] is False
    assert slices["marital_single"]["weak_evidence"] is True  # n_rows=70 < 100
    assert slices["poutcome_success"]["weak_evidence"] is True  # n_rows=5 < 100

    boot = moving_block_bootstrap_ci(
        np.arange(n),
        y,
        probs,
        block_length=50,
        n_resamples=30,
        seed=2026,
    )
    assert boot["average_precision"]["ci_lower"] <= boot["average_precision"]["ci_upper"]
    assert boot["lift_at_20pct"]["valid_draws"] == 30


@pytest.mark.needs_data
def test_dev_error_analysis_on_policy_validation(tmp_path: Path) -> None:
    cfg, pol_cfg = load_configs()
    dev_df = load_dev_data(cfg)
    mgr = BundleManager(
        bundles_root=get_repo_root() / "artifacts", bank_cfg=cfg, policy_cfg=pol_cfg
    )
    assert mgr.load("v1.0.0")

    out_p = tmp_path / "dev_err.json"
    res = run_dev_error_analysis(dev_df, mgr, cfg, output_path=out_p)
    assert out_p.is_file()
    assert len(res["error_examples"]["false_positives"]) >= 10
    assert len(res["error_examples"]["false_negatives"]) >= 10
    assert any(s["weak_evidence"] for s in res["slices"])
    assert len(res["feature_importance"]["column_comparison"]) == 10
    assert res["proxy_review"]["reviewed_attributes"] == ["age", "marital"]
