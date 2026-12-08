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
    evaluate_frozen_split,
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
        "freeze_version": "v1.0.1",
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
        "split": "final_test",
        "bundle_version": "v1.0.1",
        "freeze_manifest_sha256": "f" * 64,
        "hard_operational_or_parity_failures": hard_fail,
        "feature_contract_audit": {
            "passed": True,
            "schema_matches_freeze": True,
            "forbidden_hits": [],
        },
        "slice_collapse_audit": {
            "passed": True,
            "inconclusive": False,
            "checked_slices": ["age_30_to_50"],
            "collapsed_slices": [],
        },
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


@pytest.mark.req("GOV-001", "GOV-004")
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


@pytest.mark.req("GOV-004")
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


@pytest.mark.req("GOV-003")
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


@pytest.mark.req("GOV-003")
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


@pytest.mark.req("GOV-004")
def test_release_gate_all_truth_table_combinations() -> None:
    fm = _mock_freeze_manifest()

    # Enumerate all 2^3 combinations of (ap_ok, lift_ok, value_or_brier_ok)
    for ap_ok in (False, True):
        for lift_ok in (False, True):
            for val_and_brier_ok in (False, True):
                metrics = _mock_final_metrics(
                    ap_lo=0.14 if ap_ok else 0.08,
                    lift_lo=1.25 if lift_ok else 0.90,
                    offline_val=5000.0 if val_and_brier_ok else -50.0,
                    brier=0.11 if val_and_brier_ok else 0.14,
                )
                out = evaluate_release_gates_from_dicts(metrics, fm)
                if ap_ok and lift_ok and val_and_brier_ok:
                    assert out["decision"] == "GO"
                elif ap_ok and lift_ok and not val_and_brier_ok:
                    assert out["decision"] == "LIMITED PILOT"
                else:
                    assert out["decision"] == "NO-GO"

    # Mandatory no-go criteria overrides even if GO thresholds otherwise pass
    fc_bad = _mock_final_metrics()
    fc_bad["feature_contract_audit"] = {"passed": False, "forbidden_hits": ["duration"]}
    assert evaluate_release_gates_from_dicts(fc_bad, fm)["decision"] == "NO-GO"

    sc_bad = _mock_final_metrics()
    sc_bad["slice_collapse_audit"] = {
        "passed": False,
        "checked_slices": ["age_30_to_50"],
        "collapsed_slices": [{"slice": "age_30_to_50", "within_slice_lift": 0.2}],
    }
    assert evaluate_release_gates_from_dicts(sc_bad, fm)["decision"] == "NO-GO"


@pytest.mark.req("GOV-004")
def test_release_engine_fails_closed_on_wrong_evidence_missing_audits_and_empty_slices(
    tmp_path: Path,
) -> None:
    """P0-1: Reject wrong split, forged provenance, missing audits, and empty checked_slices."""
    from rankguard.reporting import compute_slice_collapse_audit

    fm = _mock_freeze_manifest()

    # 1. Wrong split / rehearsal metrics must fail closed (both synthetic and real rehearsal file)
    rehearsal_like = _mock_final_metrics()
    rehearsal_like["split"] = "policy_validation"
    with pytest.raises(FinalTestLockError, match="non-final split"):
        evaluate_release_gates_from_dicts(rehearsal_like, fm)

    root = get_repo_root()
    with pytest.raises(FinalTestLockError, match="non-final split"):
        compute_release_decision(
            final_metrics_path=root / "reports" / "rehearsal_metrics.json",
            freeze_manifest_path=root / "artifacts" / "v1.0.1" / "freeze_manifest.json",
            output_path=tmp_path / "should_not_exist.json",
        )
    assert not (tmp_path / "should_not_exist.json").exists()

    # 2. Deleting any required audit key raises FinalTestLockError instead of defaulting to pass
    for key in (
        "hard_operational_or_parity_failures",
        "feature_contract_audit",
        "slice_collapse_audit",
    ):
        missing = _mock_final_metrics()
        del missing[key]
        with pytest.raises(FinalTestLockError):
            evaluate_release_gates_from_dicts(missing, fm)

    # 3. Forged provenance fields raise FinalTestLockError
    for field, bad_val, match in (
        ("freeze_manifest_sha256", "0" * 64, "SHA-256 mismatch"),
        ("bundle_version", "v9.9.9", "Bundle version mismatch"),
        ("split", "calibration", "non-final split"),
    ):
        forged = _mock_final_metrics()
        forged[field] = bad_val
        with pytest.raises(FinalTestLockError, match=match):
            evaluate_release_gates_from_dicts(forged, fm)

    # 4. Empty checked_slices is inconclusive, never a pass
    empty_audit = compute_slice_collapse_audit([])
    assert empty_audit["inconclusive"] is True
    assert empty_audit["passed"] is False

    empty_slices_metrics = _mock_final_metrics()
    empty_slices_metrics["slice_collapse_audit"] = {
        "passed": True,
        "checked_slices": [],
        "collapsed_slices": [],
    }
    inconclusive_res = evaluate_release_gates_from_dicts(empty_slices_metrics, fm)
    assert inconclusive_res["decision"] == "NO-GO"
    assert inconclusive_res["gate_checks"]["no_severe_slice_collapse"]["inconclusive"] is True
    assert inconclusive_res["gate_checks"]["no_severe_slice_collapse"]["passed"] is False


@pytest.mark.req("GOV-003")
@pytest.mark.needs_data
def test_rehearsal_on_policy_validation_and_rejected_row_hard_stop(tmp_path: Path) -> None:
    cfg, pol_cfg = load_configs()
    mgr = BundleManager(
        bundles_root=get_repo_root() / "artifacts", bank_cfg=cfg, policy_cfg=pol_cfg
    )
    assert mgr.load("v1.0.1"), mgr.status_reason

    reh_out = tmp_path / "rehearsal_metrics.json"
    reh = evaluate_frozen_split(
        mgr,
        cfg,
        split="policy_validation",
        output_path=reh_out,
    )
    assert reh_out.is_file()
    assert reh["record_id_aligned"] is True
    assert reh["rejected_count"] == 0
    assert reh["moving_block_bootstrap"]["n_resamples"] == 2000
    assert reh["operational_parity_audit"]["hard_failures"] == 0
    assert reh["feature_contract_audit"]["passed"] is True
    assert reh["slice_collapse_audit"]["passed"] is True

    # Inject a rejected row -> hard stop BEFORE consuming any access log
    acc_log = tmp_path / "final_test_access_log.json"
    with pytest.raises(ValueError, match="rejected by contract"):
        evaluate_frozen_split(
            mgr,
            cfg,
            split="policy_validation",
            output_path=tmp_path / "bad_rehearsal.json",
            access_log_path=acc_log,
            inject_rejected_row_for_test=True,
        )
    assert not acc_log.exists()


@pytest.mark.req("GOV-002")
@pytest.mark.needs_data
def test_two_phase_access_log_recovery_and_completed_lock(tmp_path: Path) -> None:
    import shutil

    from rankguard.config import write_json_lf

    cfg, pol_cfg = load_configs()
    dev_df = load_dev_data(cfg)
    start, end = cfg.splits.partitions.final_test
    n = end - start

    # Synthetic dummy parquet matching final_test shape/ids (no sealed bytes touched!)
    dummy_sealed = tmp_path / "dummy_final_test.parquet"
    sample_rows = pd.concat([dev_df.iloc[28831:32950], dev_df.iloc[28831:32950]], ignore_index=True)
    dummy_df = sample_rows.iloc[:n].copy().reset_index(drop=True)
    dummy_df["record_id"] = list(range(start, end))
    dummy_df.to_parquet(dummy_sealed, index=False, engine="pyarrow")

    bundles_root = tmp_path / "artifacts"
    shutil.copytree(get_repo_root() / "artifacts" / "v1.0.1", bundles_root / "v1.0.1")
    mgr = BundleManager(bundles_root=bundles_root, bank_cfg=cfg, policy_cfg=pol_cfg)
    assert mgr.load("v1.0.1")

    acc_log = tmp_path / "final_test_access_log.json"
    receipt = tmp_path / ".final_test_consumed.json"
    out_metrics = tmp_path / "final_metrics.json"
    fm_v101 = json.loads(
        (bundles_root / "v1.0.1" / "freeze_manifest.json").read_text(encoding="utf-8")
    )
    auth_p = tmp_path / "final_test_authorization.json"
    write_json_lf(
        auth_p,
        {
            "authorized": True,
            "freeze_version": fm_v101["freeze_version"],
            "freeze_manifest_sha256": fm_v101["freeze_manifest_sha256"],
            "approved_by": "test_lead",
            "approved_utc": "2026-12-07T00:00:00+00:00",
        },
    )

    # Simulate mid-run crash: status="started" present, but no metrics emitted
    write_json_lf(
        acc_log,
        {
            "first_access_utc": "2026-12-06T00:00:00Z",
            "access_count": 1,
            "status": "started",
            "events": [],
        },
    )
    with pytest.raises(FinalTestLockError, match="incomplete 'started'"):
        evaluate_frozen_split(
            mgr,
            cfg,
            split="final_test",
            allow_final_test=True,
            authorization_path=auth_p,
            output_path=out_metrics,
            access_log_path=acc_log,
            consumed_receipt_path=receipt,
            sealed_path=dummy_sealed,
        )

    # Human-approved logged retry succeeds cleanly and transitions status -> completed
    res = evaluate_frozen_split(
        mgr,
        cfg,
        split="final_test",
        allow_final_test=True,
        authorization_path=auth_p,
        output_path=out_metrics,
        access_log_path=acc_log,
        consumed_receipt_path=receipt,
        sealed_path=dummy_sealed,
        human_approved_retry_reason="verified_zero_metrics_after_oos_kill",
    )
    assert out_metrics.is_file()
    log_data = json.loads(acc_log.read_text(encoding="utf-8"))
    assert log_data["status"] == "completed"
    assert res["access_count"] == 2

    # Subsequent call is permanently locked even with a retry reason
    with pytest.raises(FinalTestLockError):
        evaluate_frozen_split(
            mgr,
            cfg,
            split="final_test",
            allow_final_test=True,
            authorization_path=auth_p,
            output_path=out_metrics,
            access_log_path=acc_log,
            consumed_receipt_path=receipt,
            sealed_path=dummy_sealed,
            human_approved_retry_reason="attempt_rerun",
        )

    # Deleting access_log while consumed receipt exists remains locked even with retry reason
    acc_log.unlink()
    out_metrics.unlink()
    with pytest.raises(FinalTestLockError):
        evaluate_frozen_split(
            mgr,
            cfg,
            split="final_test",
            allow_final_test=True,
            authorization_path=auth_p,
            output_path=out_metrics,
            access_log_path=acc_log,
            consumed_receipt_path=receipt,
            sealed_path=dummy_sealed,
            human_approved_retry_reason="attempt_after_deleting_log",
        )


@pytest.mark.req("GOV-002", "GOV-003", "GOV-004")
def test_evaluate_frozen_split_and_release_fast_synthetic(tmp_path: Path) -> None:
    """Fast-CI synthetic coverage of unified evaluate_frozen_split & release gate (S-15)."""
    from dataclasses import replace

    from rankguard.calibrate import fit_base_on_train_only, fit_calibrator_on_cal_only
    from rankguard.config import BankMarketingConfig, write_json_lf
    from rankguard.predict import MockBundle, canonical_freeze_sha256, sha256_file

    b_cfg, _ = load_configs()
    cfg_dict = b_cfg.model_dump()
    cfg_dict["dataset"]["expected_rows"] = 240
    cfg_dict["splits"]["partitions"] = {
        "train": [0, 140],
        "calibration": [140, 180],
        "policy_validation": [180, 220],
        "final_test": [220, 240],
    }
    cfg_dict["splits"]["forward_folds"] = [
        {"name": "fold_1", "train": [0, 60], "val": [60, 85]},
        {"name": "fold_2", "train": [0, 85], "val": [85, 110]},
        {"name": "fold_3", "train": [0, 110], "val": [110, 140]},
    ]
    cfg_dict["evaluation"]["bootstrap"]["block_length"] = 5
    cfg_dict["evaluation"]["bootstrap"]["n_resamples"] = 25
    small_cfg = BankMarketingConfig.model_validate(cfg_dict)

    rng = np.random.default_rng(55)
    n_all = 240
    all_df = pd.DataFrame(
        {
            "record_id": np.arange(n_all, dtype=np.int64),
            "age": rng.integers(20, 65, size=n_all),
            "pdays": rng.choice([999, 7], p=[0.85, 0.15], size=n_all),
            "previous": rng.choice([0, 1], p=[0.80, 0.20], size=n_all),
            "job": rng.choice(["admin.", "blue-collar", "unknown"], size=n_all),
            "marital": rng.choice(["married", "single", "divorced"], size=n_all),
            "education": rng.choice(["university.degree", "high.school", "unknown"], size=n_all),
            "default": rng.choice(["no", "unknown"], size=n_all),
            "housing": rng.choice(["yes", "no"], size=n_all),
            "loan": rng.choice(["no", "yes"], size=n_all),
            "poutcome": rng.choice(["nonexistent", "success"], size=n_all),
            "duration": rng.integers(30, 400, size=n_all),
            "y": rng.choice(["no", "yes"], p=[0.80, 0.20], size=n_all),
        }
    )
    dev_p = tmp_path / "dev.parquet"
    sealed_p = tmp_path / "sealed.parquet"
    all_df.iloc[:220].to_parquet(dev_p, index=False, engine="pyarrow")
    all_df.iloc[220:240].to_parquet(sealed_p, index=False, engine="pyarrow")

    bundle_dir = tmp_path / "artifacts" / "v1.0.1"
    pol_p = write_json_lf(bundle_dir / "policy.json", {"policy_version": "policy_v1.0.0"})
    mock = MockBundle(version="v1.0.1")
    mock.bundles_root = tmp_path / "artifacts"
    base_pipe = fit_base_on_train_only(
        all_df.iloc[:220],
        small_cfg,
        algorithm="LogisticRegression",
        hyperparameters={"C": 0.1},
    )
    cal_pipe = fit_calibrator_on_cal_only(base_pipe, all_df.iloc[:220], small_cfg)
    assert mock._bundle is not None
    mock._bundle = replace(mock._bundle, clf_pipeline=base_pipe, calibrator=cal_pipe)
    fm = _mock_freeze_manifest()
    fm["artifacts"] = {"policy.json": sha256_file(pol_p)}
    fm["freeze_manifest_sha256"] = canonical_freeze_sha256(fm)
    fm_p = tmp_path / "freeze_manifest.json"
    write_json_lf(fm_p, fm)

    from rankguard.config import write_text_lf

    sc_p = tmp_path / "chaos_scorecard.md"
    sc_lines = [
        "# Scorecard",
        "| ID | Drill | Category | Fix Helped | Outcome | Impact Summary |",
        "| :---: | :--- | :--- | :---: | :---: | :--- |",
        *[f"| D{i:02d} | Drill {i} | synthetic | Yes | **PASS** | ok |" for i in range(1, 17)],
    ]
    write_text_lf(sc_p, "\n".join(sc_lines) + "\n")
    write_json_lf(
        tmp_path / "chaos_scorecard.json",
        {
            "schema_version": "chaos_scorecard_v1",
            "total_drills": 16,
            "passed_drills": 16,
            "scorecard_md_sha256": sha256_file(sc_p),
            "drills": [{"drill_id": f"D{i:02d}", "outcome_status": "PASS"} for i in range(1, 17)],
        },
    )

    # 1. Rehearsal on policy_validation leaves zero access logs
    rehearsal = evaluate_frozen_split(
        mock,
        small_cfg,
        split="policy_validation",
        dev_path=dev_p,
        freeze_manifest_path=fm_p,
        scorecard_path=sc_p,
        output_path=tmp_path / "rehearsal.json",
    )
    assert rehearsal["record_id_aligned"] is True
    assert rehearsal["rejected_count"] == 0

    # 2. Final test single evaluation & release decision (requires signed authorization)
    auth_syn = tmp_path / "syn_auth.json"
    write_json_lf(
        auth_syn,
        {
            "authorized": True,
            "freeze_version": fm["freeze_version"],
            "freeze_manifest_sha256": fm["freeze_manifest_sha256"],
            "approved_by": "test_lead",
            "approved_utc": "2026-12-07T00:00:00+00:00",
        },
    )
    final_m = evaluate_frozen_split(
        mock,
        small_cfg,
        split="final_test",
        allow_final_test=True,
        dev_path=dev_p,
        sealed_path=sealed_p,
        freeze_manifest_path=fm_p,
        authorization_path=auth_syn,
        scorecard_path=sc_p,
        output_path=tmp_path / "final_metrics.json",
        access_log_path=tmp_path / "access.json",
        consumed_receipt_path=tmp_path / "consumed.json",
    )
    assert final_m["access_count"] == 1
    rel = compute_release_decision(
        final_metrics_path=tmp_path / "final_metrics.json",
        freeze_manifest_path=fm_p,
        output_path=tmp_path / "release_decision.json",
    )
    assert rel["decision"] in {"GO", "LIMITED PILOT", "NO-GO"}

    err_rep = run_dev_error_analysis(
        all_df.iloc[:220],
        mock,
        small_cfg,
        output_path=tmp_path / "dev_err.json",
    )
    assert "error_examples" in err_rep and "proxy_review" in err_rep


@pytest.mark.req("CAL-003", "GOV-003", "GOV-004")
def test_calibration_diagnostics_bss_slope_intercept_and_edge_cases() -> None:
    """D-5 G-3: Verify Brier Skill Score (vs prevalence baseline) and logistic diagnostics."""
    from rankguard.evaluate import compute_calibration_diagnostics

    y_true = np.array([1, 0, 1, 0, 1, 0, 0, 0, 1, 0], dtype=np.int64)
    # Well-calibrated scores beat prevalence-only baseline -> BSS > 0
    y_good = np.array([0.85, 0.10, 0.80, 0.15, 0.75, 0.20, 0.15, 0.10, 0.90, 0.20])
    good = compute_calibration_diagnostics(y_true, y_good)
    assert good["prevalence"] == pytest.approx(0.4)
    assert good["brier_reference_prevalence_only"] == pytest.approx(0.24)
    assert good["brier_skill_score"] is not None and good["brier_skill_score"] > 0.5
    assert good["calibration_slope"] is not None and good["calibration_slope"] > 0.5
    assert good["calibration_intercept"] is not None

    # Constant prevalence prediction gives BSS == 0.0 and None slope/intercept
    y_const = np.full(10, 0.4)
    const = compute_calibration_diagnostics(y_true, y_const)
    assert const["brier_skill_score"] == pytest.approx(0.0, abs=1e-6)
    assert const["calibration_slope"] is None
    assert const["calibration_intercept"] is None

    # Overconfident miscalibrated scores worse than prevalence -> BSS < 0
    y_bad = np.array([0.05, 0.95, 0.05, 0.90, 0.05, 0.85, 0.80, 0.90, 0.05, 0.85])
    bad = compute_calibration_diagnostics(y_true, y_bad)
    assert bad["brier_skill_score"] is not None and bad["brier_skill_score"] < 0.0

    # Single-class edge case returns None safely without crashing
    all_zero = compute_calibration_diagnostics(np.zeros(5, dtype=np.int64), np.full(5, 0.1))
    assert all_zero["brier_skill_score"] is None
    assert all_zero["calibration_slope"] is None


@pytest.mark.req("POL-001", "GOV-003", "GOV-004")
def test_chunked_select_and_heuristic_comparators() -> None:
    """D-5 G-2/G-4: Verify 1,000-row chunked selection and non-random comparators."""
    from rankguard.policy import chunked_select_mask, compute_heuristic_comparators

    n_rows = 25
    eval_df = pd.DataFrame(
        {
            "record_id": np.arange(100, 100 + n_rows, dtype=np.int64),
            "poutcome": ["success"] * 4 + ["failure"] * 6 + ["nonexistent"] * 15,
            "previous": [2] * 4 + [1] * 6 + [0] * 15,
        }
    )
    y_true = np.array(
        [1, 1, 0, 1] + [1, 0, 0, 0, 1, 0] + [0] * 14 + [1],
        dtype=np.int64,
    )
    # Chunk size 10 creates chunks [0:10], [10:20], [20:25]
    probs = np.linspace(0.05, 0.50, n_rows)
    chk_mask = chunked_select_mask(
        eval_df["record_id"], probs, batch_size=10, capacity_fraction=0.20
    )
    # 2 + 2 + 1 = 5 selected across chunks
    assert int(chk_mask.sum()) == 5
    # Model misses all 4 prior-success rows because probs are monotonically increasing
    model_pooled = np.zeros(n_rows, dtype=bool)
    model_pooled[-5:] = True

    comp = compute_heuristic_comparators(
        eval_df,
        y_true,
        model_pooled,
        chunked_selected_20pct=chk_mask,
        batch_size=10,
        capacity_fraction=0.20,
    )
    heur = comp["comparators"]
    assert set(heur.keys()) == {
        "poutcome_eq_success",
        "poutcome_success_gt_failure",
        "previous_gt_0",
    }
    assert heur["poutcome_eq_success"]["matched_rows"] == 4
    assert heur["poutcome_eq_success"]["pooled_20pct"]["true_positives"] >= 3
    assert heur["poutcome_success_gt_failure"]["pooled_20pct"]["selected_count"] == 5
    assert heur["previous_gt_0"]["matched_rows"] == 10
    cov = comp["prior_success_coverage"]
    assert cov["total_prior_success"] == 4
    assert cov["model_pooled_selected"] == 0
    assert cov["model_pooled_miss_rate"] == pytest.approx(1.0)
    assert cov["model_chunked_miss_rate"] == pytest.approx(1.0)


@pytest.mark.req("GOV-001", "GOV-004")
def test_v102_d5_release_gate_truth_table_and_missing_evidence() -> None:
    """D-5 (G-1..G-3): Verify exhaustive v1.0.2 gate truth table and fail-closed schema check."""
    gates = {
        "bootstrap": {
            "method": "moving_block",
            "block_length": 200,
            "n_resamples": 200,
            "confidence_level": 0.95,
        },
        "go": {
            "ap_ci_lower_gt_random_ap": True,
            "chunked_lift_at_20pct_ci_lower_gt": 1.0,
            "chunked_value_uplift_over_random_gt": 0.0,
            "min_brier_skill_score_gt": 0.0,
            "max_hard_operational_or_parity_failures": 0,
        },
        "limited_pilot": {
            "rule": "ap_ok and chunked_lift_ok and ops_ok and (not uplift_ok or not bss_ok)"
        },
        "no_go_criteria": ["other"],
    }
    gates_sha = hashlib.sha256(
        json.dumps(gates, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    fm = {
        "freeze_version": "v1.0.2",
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
                "chunked_lift_at_20pct": 1.53,
                "brier_score": 0.106,
                "brier_skill_score": 0.02,
                "reg_mae_seconds": 185.0,
            },
        },
    }

    def _m(
        *,
        ap_lo: float = 0.14,
        chk_lift_lo: float = 1.25,
        chk_uplift: float = 1500.0,
        bss: float = 0.03,
        hard_fail: int = 0,
    ) -> dict[str, Any]:
        return {
            "split": "final_test",
            "bundle_version": "v1.0.2",
            "freeze_manifest_sha256": "f" * 64,
            "hard_operational_or_parity_failures": hard_fail,
            "feature_contract_audit": {
                "passed": True,
                "schema_matches_freeze": True,
                "forbidden_hits": [],
            },
            "slice_collapse_audit": {
                "passed": True,
                "inconclusive": False,
                "checked_slices": ["age_30_to_50"],
                "collapsed_slices": [],
            },
            "mean_calibrated_probability": 0.105,
            "random_baseline_ap_at_test_prevalence": 0.10,
            "classification": {"prevalence": 0.10, "average_precision": 0.16, "brier_score": 0.087},
            "calibration_diagnostics": {
                "brier_reference_prevalence_only": 0.09,
                "brier_skill_score": bss,
                "calibration_intercept": 0.05,
                "calibration_slope": 0.95,
            },
            "moving_block_bootstrap": {
                "average_precision": {"ci_lower": ap_lo, "ci_upper": ap_lo + 0.05},
                "lift_at_20pct": {"ci_lower": chk_lift_lo + 0.05, "ci_upper": chk_lift_lo + 0.35},
                "chunked_lift_at_20pct": {"ci_lower": chk_lift_lo, "ci_upper": chk_lift_lo + 0.3},
            },
            "policy": {
                "expected_value_capped_20pct": {"lift_at_capacity": 1.4, "offline_value": 4000.0},
                "batched_1000_eval": {
                    "pooled_per_batch_lift": 1.35,
                    "pooled_per_batch_offline_value": 4500.0,
                    "pooled_per_batch_random_baseline_value": 3000.0,
                    "pooled_per_batch_value_uplift_over_random": chk_uplift,
                },
            },
            "regression_workload": {"mae_seconds": 180.0, "total_workload_bias_pct": -3.0},
        }

    # Exhaustive 2^3 combinations across (chk_lift_ok, chk_uplift_ok, bss_ok) when ap_ok & ops_ok
    for chk_lift_ok in (True, False):
        for chk_uplift_ok in (True, False):
            for bss_ok in (True, False):
                res = evaluate_release_gates_from_dicts(
                    _m(
                        chk_lift_lo=1.20 if chk_lift_ok else 0.95,
                        chk_uplift=1500.0 if chk_uplift_ok else -50.0,
                        bss=0.02 if bss_ok else -0.02,
                    ),
                    fm,
                )
                if chk_lift_ok and chk_uplift_ok and bss_ok:
                    assert res["decision"] == "GO"
                elif chk_lift_ok:
                    assert res["decision"] == "LIMITED PILOT"
                else:
                    assert res["decision"] == "NO-GO"

    assert evaluate_release_gates_from_dicts(_m(ap_lo=0.08), fm)["decision"] == "NO-GO"
    assert evaluate_release_gates_from_dicts(_m(hard_fail=1), fm)["decision"] == "NO-GO"

    # Fail closed if v1.0.2 chunked evidence is stripped
    missing_chunked = _m()
    del missing_chunked["policy"]["batched_1000_eval"]
    with pytest.raises(FinalTestLockError, match="v1.0.2 release gates require"):
        evaluate_release_gates_from_dicts(missing_chunked, fm)


@pytest.mark.req("GOV-001", "GOV-004", "OPS-007")
def test_v090_drill_only_metadata_and_production_block(tmp_path: Path) -> None:
    """D-7 / P1-1: Verify v0.9.0 carries truthful metadata and is blocked from production."""
    from typer.testing import CliRunner

    from rankguard.cli import app as cli_app
    from rankguard.config import resolve_active_bundle, write_json_lf

    root = get_repo_root()
    v090 = root / "artifacts" / "v0.9.0"
    bm = json.loads((v090 / "bundle_manifest.json").read_text(encoding="utf-8"))
    fm = json.loads((v090 / "freeze_manifest.json").read_text(encoding="utf-8"))
    fm_v102 = json.loads(
        (root / "artifacts" / "v1.0.2" / "freeze_manifest.json").read_text(encoding="utf-8")
    )

    assert bm["bundle_role"] == "drill_only"
    assert bm["production_eligible"] is False
    assert bm["classifier"]["hyperparameters"]["C"] == pytest.approx(0.5)

    assert fm["bundle_role"] == "drill_only"
    assert fm["production_eligible"] is False
    assert fm["classifier_spec"]["hyperparameters"]["C"] == pytest.approx(0.5)
    assert fm["dev_metrics"]["policy_validation"]["average_precision"] != pytest.approx(
        fm_v102["dev_metrics"]["policy_validation"]["average_precision"]
    )
    assert fm["release_gates"]["status"] == "drill_only"
    assert fm["release_gates"]["production_activation_allowed"] is False

    # Production BundleManager rejects v0.9.0 load and rollback
    prod_mgr = BundleManager(bundles_root=root / "artifacts")
    assert prod_mgr.load("v0.9.0") is False
    assert "drill_only_blocked" in prod_mgr.status_reason
    with pytest.raises(RuntimeError, match="drill_only_blocked"):
        prod_mgr.rollback("v0.9.0", "should_fail")

    # Release gating & frozen eval refuse drill_only bundle
    with pytest.raises(FinalTestLockError, match="drill_only"):
        evaluate_release_gates_from_dicts(_mock_final_metrics(), fm)

    drill_mgr = BundleManager(bundles_root=root / "artifacts", allow_drill_only=True)
    assert drill_mgr.load("v0.9.0") is True
    assert drill_mgr.health_payload()["bundle_role"] == "drill_only"
    with pytest.raises(FinalTestLockError, match="drill_only"):
        evaluate_frozen_split(drill_mgr, split="policy_validation")

    # resolve_active_bundle rejects trusted_bundles pointing active_bundle to drill_only
    bad_tb = tmp_path / "trusted_bundles.json"
    write_json_lf(
        bad_tb,
        {
            "active_bundle": "v0.9.0",
            "trusted_bundles": {"v0.9.0": {"bundle_role": "drill_only"}},
        },
    )
    with pytest.raises(ValueError, match="drill_only"):
        resolve_active_bundle(bad_tb)

    # CLI rollback rejects v0.9.0 without --allow-drill-only
    runner = CliRunner()
    cli_res = runner.invoke(cli_app, ["rollback", "--to-version", "v0.9.0"])
    assert cli_res.exit_code != 0
    assert "drill_only_blocked" in cli_res.output


@pytest.mark.req("FEAT-005", "SVC-008", "OPS-008")
@pytest.mark.needs_data
def test_p12_non_circular_parity_and_non_static_chaos_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-2: Parity compares offline disk pipeline vs fresh API; forged chaos text is rejected."""
    from rankguard.config import write_json_lf, write_text_lf
    from rankguard.predict import sha256_file
    from rankguard.reporting import compute_operational_parity_failures

    cfg, pol_cfg = load_configs()
    dev_df = load_dev_data(cfg)
    p0, p1 = cfg.splits.partitions.policy_validation
    probe_df = dev_df.iloc[p0 : min(p0 + 10, p1)].copy()
    root = get_repo_root()

    mgr = BundleManager(bundles_root=root / "artifacts", bank_cfg=cfg, policy_cfg=pol_cfg)
    assert mgr.load("v1.0.2")
    fm = json.loads(
        (root / "artifacts" / "v1.0.2" / "freeze_manifest.json").read_text(encoding="utf-8")
    )

    ok_audit = compute_operational_parity_failures(
        mgr, probe_df, fm, cfg, scorecard_path=root / "reports" / "chaos_scorecard.md"
    )
    assert ok_audit["hard_failures"] == 0, ok_audit
    assert ok_audit["parity_mode"] == "independent_offline_vs_fresh_api"
    assert ok_audit["live_chaos_probe_passed"] is True
    assert ok_audit["chaos_scorecard_16_16"] is True

    # Naive prose "16/16" without companion JSON + 16 D01..D16 rows must fail
    fake_sc = tmp_path / "chaos_scorecard.md"
    write_text_lf(fake_sc, "# Fake Scorecard\n16/16 passed\n")
    fake_audit = compute_operational_parity_failures(mgr, probe_df, fm, cfg, scorecard_path=fake_sc)
    assert fake_audit["chaos_scorecard_16_16"] is False
    assert "chaos_scorecard_json_missing" in fake_audit["failures"]

    # Tampering 1 byte of chaos_scorecard.md vs chaos_scorecard.json hash must fail
    write_text_lf(
        fake_sc,
        "\n".join([f"| D{i:02d} | d | cat | Yes | **PASS** | ok |" for i in range(1, 17)]) + "\n",
    )
    write_json_lf(
        tmp_path / "chaos_scorecard.json",
        {
            "total_drills": 16,
            "passed_drills": 16,
            "scorecard_md_sha256": sha256_file(fake_sc),
            "drills": [{"drill_id": f"D{i:02d}", "outcome_status": "PASS"} for i in range(1, 17)],
        },
    )
    assert (
        compute_operational_parity_failures(mgr, probe_df, fm, cfg, scorecard_path=fake_sc)[
            "chaos_scorecard_16_16"
        ]
        is True
    )
    write_text_lf(fake_sc, fake_sc.read_text(encoding="utf-8") + "tamper\n")
    tamper_audit = compute_operational_parity_failures(
        mgr, probe_df, fm, cfg, scorecard_path=fake_sc
    )
    assert tamper_audit["chaos_scorecard_16_16"] is False
    assert "chaos_scorecard_verification_failed" in tamper_audit["failures"]

    # Perturbed API scorer vs genuine offline disk pipeline must trigger non-zero parity failure
    from rankguard import predict as rg_predict

    orig_bias = rg_predict.apply_bias_handling

    def _shifted_bias(*args: Any, **kwargs: Any) -> Any:
        return orig_bias(*args, **kwargs) + 2.5

    monkeypatch.setattr(rg_predict, "apply_bias_handling", _shifted_bias)
    bad_parity = compute_operational_parity_failures(
        mgr, probe_df, fm, cfg, scorecard_path=root / "reports" / "chaos_scorecard.md"
    )
    assert bad_parity["hard_failures"] >= 1
    assert any(f.startswith("parity_diff_") for f in bad_parity["failures"])


@pytest.mark.req("GOV-004", "GOV-005")
def test_p14_d6_conditional_outcome_templates() -> None:
    """P1-4 / D-6: Verify conditional GO/LIMITED PILOT/NO-GO templates in code and docs."""
    from rankguard.release import COMMUNICATION_TEMPLATES

    fm = _mock_freeze_manifest()
    go_res = evaluate_release_gates_from_dicts(_mock_final_metrics(), fm)
    assert go_res["communication_statement"] == COMMUNICATION_TEMPLATES["GO"]
    assert "approved for controlled rollout" in go_res["communication_statement"]

    lp_res = evaluate_release_gates_from_dicts(_mock_final_metrics(offline_val=-10.0), fm)
    assert lp_res["communication_statement"] == COMMUNICATION_TEMPLATES["LIMITED PILOT"]
    assert "time-boxed pilot" in lp_res["communication_statement"]

    nogo_res = evaluate_release_gates_from_dicts(_mock_final_metrics(lift_lo=0.9), fm)
    assert nogo_res["communication_statement"] == COMMUNICATION_TEMPLATES["NO-GO"]
    assert "blocking unverified deployment" in nogo_res["communication_statement"]

    root = get_repo_root()
    for rel_doc in ("docs/MODEL_CARD.md", "reports/FINAL_REPORT.md"):
        text = (root / rel_doc).read_text(encoding="utf-8")
        assert "Pre-Committed Decision D-6 (Conditional Outcome Templates)" in text
        assert "If `GO`:" in text and "If `LIMITED PILOT`:" in text and "If `NO-GO`:" in text
        assert "NO-GO Communication Contingency" not in text
        assert "approved for controlled rollout under active drift monitoring." in text
        assert "time-boxed pilot with recalibration monitoring." in text
        assert "blocking unverified deployment." in text


@pytest.mark.req("GOV-003", "POL-006")
def test_s301_chunk_preserving_bootstrap_contains_point_estimate_under_regime_shift() -> None:
    """S3-01: Chunk-preserving bootstrap CI bounds sequential chunked lift under regime shift."""
    import numpy as np

    from rankguard.reporting import moving_block_bootstrap_ci

    rng = np.random.default_rng(7)
    n_chunks = 6
    chunk_size = 1000
    n = n_chunks * chunk_size
    rids = np.arange(n, dtype=np.int64)
    y_true = np.zeros(n, dtype=np.int64)
    y_score = np.zeros(n, dtype=float)

    # Strong regime shift across contiguous 1,000-row chunks:
    # early chunks have low scores/low prevalence, late chunks have high scores/high prevalence,
    # with only modest within-chunk ranking so pooled lift >> sequential chunked lift.
    for idx_c in range(n_chunks):
        s, e = idx_c * chunk_size, (idx_c + 1) * chunk_size
        base_p = 0.05 + 0.08 * idx_c
        noise = rng.uniform(0.0, 0.04, size=chunk_size)
        scores_c = np.clip(base_p + noise, 0.06, 0.95)
        probs_c = np.clip(base_p + 0.25 * (noise - 0.02), 0.01, 0.95)
        y_score[s:e] = scores_c
        y_true[s:e] = (rng.uniform(0.0, 1.0, size=chunk_size) < probs_c).astype(np.int64)

    # Compute exact sequential 1,000-row chunked lift point estimate
    c_k = 0
    c_tp = 0
    for idx_c in range(n_chunks):
        s, e = idx_c * chunk_size, (idx_c + 1) * chunk_size
        order = np.lexsort((rids[s:e], -y_score[s:e]))
        sel = order[:200]
        c_k += int(sel.size)
        c_tp += int(y_true[s:e][sel].sum())
    seq_point_lift = float((c_tp / c_k) / float(y_true.mean()))

    fixed = moving_block_bootstrap_ci(
        rids,
        y_true,
        y_score,
        block_length=200,
        n_resamples=300,
        batch_size=chunk_size,
        seed=2026,
        chunk_mode="chunk_preserving",
    )
    assert fixed["chunk_mode"] == "chunk_preserving"
    ci_lo = float(fixed["chunked_lift_at_20pct"]["ci_lower"])
    ci_hi = float(fixed["chunked_lift_at_20pct"]["ci_upper"])
    assert ci_lo <= seq_point_lift <= ci_hi, (
        f"chunk_preserving CI [{ci_lo}, {ci_hi}] failed to contain point lift {seq_point_lift}"
    )

    legacy = moving_block_bootstrap_ci(
        rids,
        y_true,
        y_score,
        block_length=200,
        n_resamples=300,
        batch_size=chunk_size,
        seed=2026,
        chunk_mode="legacy_resampled_chunks",
    )
    assert legacy["chunk_mode"] == "legacy_resampled_chunks"
    assert float(legacy["chunked_lift_at_20pct"]["mean"]) > float(
        fixed["chunked_lift_at_20pct"]["mean"]
    )

    root = get_repo_root()
    assert "## ADR-022:" in (root / "docs" / "decision_log.md").read_text(encoding="utf-8")
    for rel_doc in (
        "CHANGELOG.md",
        "docs/decision_log.md",
        "docs/MODEL_CARD.md",
        "reports/FINAL_REPORT.md",
    ):
        for line in (root / rel_doc).read_text(encoding="utf-8").splitlines():
            if "1.43493" in line:
                assert "ADR-022" in line or "mis-specified" in line, (
                    f"Missing ADR-022 caveat in {rel_doc}: {line}"
                )
