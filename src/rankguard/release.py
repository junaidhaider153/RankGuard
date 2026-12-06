"""Pre-registered GO / LIMITED PILOT / NO-GO release gate engine (SRS GOV-004)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from rankguard.config import get_repo_root, write_json_lf
from rankguard.data import DEFAULT_FINAL_METRICS_PATH as DEFAULT_FINAL_METRICS_PATH
from rankguard.validation import (
    DEFAULT_FREEZE_MANIFEST_PATH,
    FinalTestLockError,
    validate_freeze_for_final_test,
)

DEFAULT_RELEASE_DECISION_PATH = Path("reports/release_decision.json")
ReleaseDecisionLabel = Literal["GO", "LIMITED PILOT", "NO-GO"]


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_metrics_provenance_and_audits(
    final_metrics: dict[str, Any],
    freeze_manifest: dict[str, Any],
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """Fail closed if evidence split, bundle provenance, or required audits are missing/forged."""
    split = final_metrics.get("split")
    if split != "final_test":
        raise FinalTestLockError(
            f"Refusing release decision for non-final split {split!r}; "
            "split == 'final_test' required."
        )

    freeze_version = freeze_manifest.get("freeze_version")
    if not isinstance(freeze_version, str) or not freeze_version.strip():
        raise FinalTestLockError("Freeze manifest missing non-empty 'freeze_version'.")
    bundle_version = final_metrics.get("bundle_version")
    if bundle_version != freeze_version:
        raise FinalTestLockError(
            f"Bundle version mismatch: metrics={bundle_version!r} != freeze={freeze_version!r}."
        )

    freeze_sha = freeze_manifest.get("freeze_manifest_sha256")
    if not isinstance(freeze_sha, str) or not freeze_sha.strip():
        raise FinalTestLockError("Freeze manifest missing non-empty 'freeze_manifest_sha256'.")
    metrics_sha = final_metrics.get("freeze_manifest_sha256")
    if metrics_sha != freeze_sha:
        raise FinalTestLockError(
            f"Freeze manifest SHA-256 mismatch: metrics={metrics_sha!r} != freeze={freeze_sha!r}."
        )

    if "hard_operational_or_parity_failures" not in final_metrics:
        raise FinalTestLockError(
            "Metrics missing required 'hard_operational_or_parity_failures' audit count."
        )
    raw_hard = final_metrics["hard_operational_or_parity_failures"]
    if isinstance(raw_hard, bool) or not isinstance(raw_hard, int):
        raise FinalTestLockError(
            f"Invalid 'hard_operational_or_parity_failures' type: {type(raw_hard).__name__}."
        )

    fc_audit = final_metrics.get("feature_contract_audit")
    if not isinstance(fc_audit, dict) or not isinstance(fc_audit.get("passed"), bool):
        raise FinalTestLockError(
            "Metrics missing valid 'feature_contract_audit' dictionary with bool 'passed'."
        )

    sc_audit = final_metrics.get("slice_collapse_audit")
    if (
        not isinstance(sc_audit, dict)
        or not isinstance(sc_audit.get("passed"), bool)
        or not isinstance(sc_audit.get("checked_slices"), list)
    ):
        raise FinalTestLockError(
            "Metrics missing valid 'slice_collapse_audit' with bool 'passed' "
            "and list 'checked_slices'."
        )

    return raw_hard, fc_audit, sc_audit


def evaluate_release_gates_from_dicts(
    final_metrics: dict[str, Any],
    freeze_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate pre-registered release gates against finalized metrics & freeze manifest."""
    expected_gates_sha = str(freeze_manifest.get("release_gates_sha256", ""))
    gates = freeze_manifest.get("release_gates")
    if not isinstance(gates, dict):
        raise FinalTestLockError("Freeze manifest missing 'release_gates' dictionary.")
    computed_gates_sha = _canonical_sha256(gates)
    if computed_gates_sha != expected_gates_sha:
        raise FinalTestLockError(
            f"release_gates hash mismatch ({computed_gates_sha} != {expected_gates_sha})."
        )

    hard_failures, fc_audit, sc_audit = _validate_metrics_provenance_and_audits(
        final_metrics, freeze_manifest
    )

    go_cfg = gates["go"]
    dev_pol = freeze_manifest["dev_metrics"]["policy_validation"]
    dev_brier = float(dev_pol["brier_score"])

    clf = final_metrics["classification"]
    boot = final_metrics["moving_block_bootstrap"]
    pol20 = final_metrics["policy"]["expected_value_capped_20pct"]

    ap_ci_lower = boot["average_precision"]["ci_lower"]
    lift_ci_lower = boot["lift_at_20pct"]["ci_lower"]
    random_ap = float(final_metrics["random_baseline_ap_at_test_prevalence"])
    offline_val_20 = float(pol20["offline_value"])
    test_brier = float(clf["brier_score"])
    rel_brier_det = (test_brier - dev_brier) / dev_brier if dev_brier > 0 else float("inf")
    feature_contract_valid = bool(fc_audit["passed"])
    checked_slices = list(sc_audit["checked_slices"])
    slice_inconclusive = len(checked_slices) == 0
    no_slice_collapse = (not slice_inconclusive) and bool(sc_audit["passed"])

    max_brier_det = float(go_cfg["max_relative_brier_deterioration_vs_policy_val"])
    max_hard_fail = int(go_cfg["max_hard_operational_or_parity_failures"])
    min_lift_lo = float(go_cfg["lift_at_20pct_ci_lower_gt"])
    min_value = float(go_cfg["offline_value_at_20pct_gt"])

    gate_checks = {
        "zero_hard_failures": {
            "passed": hard_failures <= max_hard_fail,
            "observed": hard_failures,
            "threshold": max_hard_fail,
        },
        "feature_contract_valid": {
            "passed": feature_contract_valid,
            "forbidden_hits": fc_audit.get("forbidden_hits", []),
            "schema_matches_freeze": fc_audit.get("schema_matches_freeze"),
        },
        "no_severe_slice_collapse": {
            "passed": no_slice_collapse,
            "inconclusive": slice_inconclusive,
            "collapsed_slices": sc_audit.get("collapsed_slices", []),
            "checked_slices": checked_slices,
        },
        "ap_ci_lower_gt_random_ap": {
            "passed": (ap_ci_lower is not None) and (float(ap_ci_lower) > random_ap),
            "observed": ap_ci_lower,
            "random_baseline_ap": random_ap,
        },
        "lift_at_20pct_ci_lower_gt_1": {
            "passed": (lift_ci_lower is not None) and (float(lift_ci_lower) > min_lift_lo),
            "observed": lift_ci_lower,
            "threshold": min_lift_lo,
        },
        "offline_value_at_20pct_gt_0": {
            "passed": offline_val_20 > min_value,
            "observed": round(offline_val_20, 2),
            "threshold": min_value,
        },
        "relative_brier_deterioration_le_0_25": {
            "passed": rel_brier_det <= max_brier_det,
            "observed": round(rel_brier_det, 6),
            "dev_policy_val_brier": dev_brier,
            "test_brier": round(test_brier, 6),
            "threshold": max_brier_det,
        },
    }

    zero_fail = bool(gate_checks["zero_hard_failures"]["passed"])
    fc_ok = bool(gate_checks["feature_contract_valid"]["passed"])
    slice_ok = bool(gate_checks["no_severe_slice_collapse"]["passed"])
    ap_ok = bool(gate_checks["ap_ci_lower_gt_random_ap"]["passed"])
    lift_ok = bool(gate_checks["lift_at_20pct_ci_lower_gt_1"]["passed"])
    val_ok = bool(gate_checks["offline_value_at_20pct_gt_0"]["passed"])
    brier_ok = bool(gate_checks["relative_brier_deterioration_le_0_25"]["passed"])

    if not zero_fail or not fc_ok or not slice_ok:
        decision: ReleaseDecisionLabel = "NO-GO"
        reasons: list[str] = []
        if not zero_fail:
            reasons.append("hard operational or parity failure")
        if not fc_ok:
            reasons.append("feature contract violation")
        if not slice_ok:
            if slice_inconclusive:
                reasons.append("slice collapse audit inconclusive (checked_slices empty)")
            else:
                reasons.append("severe unmitigated slice collapse")
        rationale = f"NO-GO triggered by mandatory no-go criteria: {', '.join(reasons)}."
    elif ap_ok and lift_ok and val_ok and brier_ok:
        decision = "GO"
        rationale = (
            "All pre-registered GO gates satisfied: AP 95% lower CI clears random baseline at "
            "test prevalence, lift@20% lower CI exceeds 1.0, offline value@20% > 0, relative Brier "
            "deterioration <= 0.25, zero hard failures, intact feature contract, and zero slice "
            "collapse."
        )
    elif ap_ok and lift_ok and (not val_ok or not brier_ok):
        decision = "LIMITED PILOT"
        rationale = (
            "AP and lift@20% lower CIs clear random baseline / 1.0 with zero hard/contract/slice "
            "failures, but value or calibration tolerance failed; requires shadow scoring, "
            "recalibration, and randomized pilot."
        )
    else:
        decision = "NO-GO"
        rationale = (
            "Pre-registered ranking/signal gates not met "
            "(failed AP-above-random or lift@20% lower CI)."
        )

    reg_test = final_metrics.get("regression_workload", {})
    diagnosis = {
        "prevalence_policy_val": dev_pol["prevalence"],
        "prevalence_final_test": round(float(clf["prevalence"]), 6),
        "prevalence_delta_pp": round(
            (float(clf["prevalence"]) - float(dev_pol["prevalence"])) * 100.0, 2
        ),
        "mean_pred_prob_final_test": final_metrics.get("mean_calibrated_probability"),
        "ap_policy_val": dev_pol["average_precision"],
        "ap_final_test": round(float(clf["average_precision"]), 6),
        "lift_20pct_policy_val": dev_pol["lift_at_20pct"],
        "lift_20pct_final_test": round(float(pol20["lift_at_capacity"]), 6)
        if pol20.get("lift_at_capacity") is not None
        else None,
        "brier_policy_val": dev_brier,
        "brier_final_test": round(test_brier, 6),
        "relative_brier_deterioration": round(rel_brier_det, 6),
        "reg_mae_policy_val_sec": dev_pol.get("reg_mae_seconds"),
        "reg_mae_final_test_sec": reg_test.get("mae_seconds"),
        "reg_total_workload_bias_pct_final_test": reg_test.get("total_workload_bias_pct"),
        "signal_gate_g0_prior": freeze_manifest["dev_metrics"]["signal_gate_g0"]["verdict"],
    }

    return {
        "decision": decision,
        "rationale": rationale,
        "decided_utc": datetime.now(UTC).isoformat(),
        "freeze_manifest_sha256": freeze_manifest.get("freeze_manifest_sha256"),
        "release_gates_sha256": expected_gates_sha,
        "gate_checks": gate_checks,
        "dev_vs_test_diagnosis": diagnosis,
        "note": "Model artifacts were NOT tuned, refitted, or modified after final-test access.",
    }


def compute_release_decision(
    *,
    final_metrics_path: Path | None = None,
    freeze_manifest_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Compute final GO / LIMITED PILOT / NO-GO decision; refuses to run before freeze."""
    root = get_repo_root()
    f_path = freeze_manifest_path or (root / DEFAULT_FREEZE_MANIFEST_PATH)
    freeze_manifest = validate_freeze_for_final_test(f_path, allow_final_test=True)

    m_path = final_metrics_path or (root / DEFAULT_FINAL_METRICS_PATH)
    if not m_path.is_file():
        raise FinalTestLockError(
            f"Final test metrics not found at {m_path}; evaluate frozen final test once first."
        )
    final_metrics = json.loads(m_path.read_text(encoding="utf-8"))

    result = evaluate_release_gates_from_dicts(final_metrics, freeze_manifest)
    out_p = output_path or (root / DEFAULT_RELEASE_DECISION_PATH)
    write_json_lf(out_p, result)
    return result
