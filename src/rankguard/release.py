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

COMMUNICATION_TEMPLATES: dict[ReleaseDecisionLabel, str] = {
    "GO": (
        "RankGuard evaluated the frozen v1.0.2 model against pre-registered release gates on "
        "the single-touch sealed holdout and issued a GO decision. The model cleared chunked lift, "
        "value uplift over random, Brier skill score, and zero hard operational/parity/contract "
        "failures, and is approved for controlled rollout under active drift monitoring."
    ),
    "LIMITED PILOT": (
        "RankGuard evaluated the frozen v1.0.2 model on the single-touch sealed holdout and "
        "issued a LIMITED PILOT decision. While ranking lift exceeded random with zero hard "
        "failures, value uplift or calibration stability did not clear full-release thresholds; "
        "deployment is restricted to a time-boxed pilot with recalibration monitoring."
    ),
    "NO-GO": (
        "RankGuard evaluated the frozen v1.0.2 model on the single-touch sealed holdout and "
        "issued a NO-GO decision. Consistent with development Signal Gate G0 "
        "(NO_DETECTABLE_SIGNAL) and documented temporal regime shift in prior contacts, the model "
        "failed pre-registered release gates; the release-gating pipeline worked as designed by "
        "blocking unverified deployment."
    ),
}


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
    if (
        freeze_manifest.get("bundle_role") == "drill_only"
        or freeze_manifest.get("production_eligible") is False
    ):
        raise FinalTestLockError(
            f"Bundle '{freeze_manifest.get('freeze_version')}' is marked 'drill_only' "
            "and is blocked from release gating."
        )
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
    random_ap = float(final_metrics["random_baseline_ap_at_test_prevalence"])
    test_brier = float(clf["brier_score"])
    rel_brier_det = (test_brier - dev_brier) / dev_brier if dev_brier > 0 else float("inf")
    feature_contract_valid = bool(fc_audit["passed"])
    checked_slices = list(sc_audit["checked_slices"])
    slice_inconclusive = len(checked_slices) == 0
    no_slice_collapse = (not slice_inconclusive) and bool(sc_audit["passed"])
    max_hard_fail = int(go_cfg["max_hard_operational_or_parity_failures"])

    is_v102_gates = "chunked_lift_at_20pct_ci_lower_gt" in go_cfg

    gate_checks: dict[str, Any] = {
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
    }

    batched_eval = final_metrics.get("policy", {}).get("batched_1000_eval", {})
    cal_diag = final_metrics.get("calibration_diagnostics", {})
    bss_obs = cal_diag.get("brier_skill_score", clf.get("brier_skill_score"))

    if is_v102_gates:
        if "chunked_lift_at_20pct" not in boot or "batched_1000_eval" not in final_metrics.get(
            "policy", {}
        ):
            raise FinalTestLockError(
                "v1.0.2 release gates require 'chunked_lift_at_20pct' bootstrap and "
                "'policy.batched_1000_eval' evidence."
            )
        if bss_obs is None and cal_diag.get("brier_reference_prevalence_only", 0.0) == 0.0:
            raise FinalTestLockError(
                "v1.0.2 release gates require 'calibration_diagnostics.brier_skill_score'."
            )
        chunked_lift_lo = boot["chunked_lift_at_20pct"]["ci_lower"]
        min_chunked_lift_lo = float(go_cfg["chunked_lift_at_20pct_ci_lower_gt"])
        chunked_uplift = float(batched_eval["pooled_per_batch_value_uplift_over_random"])
        min_chunked_uplift = float(go_cfg["chunked_value_uplift_over_random_gt"])
        min_bss = float(go_cfg["min_brier_skill_score_gt"])

        gate_checks["chunked_lift_at_20pct_ci_lower_gt_1"] = {
            "passed": (chunked_lift_lo is not None)
            and (float(chunked_lift_lo) > min_chunked_lift_lo),
            "observed": chunked_lift_lo,
            "point_estimate": batched_eval.get("pooled_per_batch_lift"),
            "threshold": min_chunked_lift_lo,
        }
        gate_checks["chunked_value_uplift_over_random_gt_0"] = {
            "passed": chunked_uplift > min_chunked_uplift,
            "observed": round(chunked_uplift, 2),
            "random_baseline_value": batched_eval.get("pooled_per_batch_random_baseline_value"),
            "threshold": min_chunked_uplift,
        }
        gate_checks["brier_skill_score_gt_0"] = {
            "passed": (bss_obs is not None) and (float(bss_obs) > min_bss),
            "observed": bss_obs,
            "brier_reference_prevalence_only": cal_diag.get("brier_reference_prevalence_only"),
            "calibration_intercept": cal_diag.get("calibration_intercept"),
            "calibration_slope": cal_diag.get("calibration_slope"),
            "threshold": min_bss,
        }
        lift_ok = bool(gate_checks["chunked_lift_at_20pct_ci_lower_gt_1"]["passed"])
        val_ok = bool(gate_checks["chunked_value_uplift_over_random_gt_0"]["passed"])
        brier_ok = bool(gate_checks["brier_skill_score_gt_0"]["passed"])
    else:
        lift_ci_lower = boot["lift_at_20pct"]["ci_lower"]
        offline_val_20 = float(pol20["offline_value"])
        max_brier_det = float(go_cfg["max_relative_brier_deterioration_vs_policy_val"])
        min_lift_lo = float(go_cfg["lift_at_20pct_ci_lower_gt"])
        min_value = float(go_cfg["offline_value_at_20pct_gt"])

        gate_checks["lift_at_20pct_ci_lower_gt_1"] = {
            "passed": (lift_ci_lower is not None) and (float(lift_ci_lower) > min_lift_lo),
            "observed": lift_ci_lower,
            "threshold": min_lift_lo,
        }
        gate_checks["offline_value_at_20pct_gt_0"] = {
            "passed": offline_val_20 > min_value,
            "observed": round(offline_val_20, 2),
            "threshold": min_value,
        }
        gate_checks["relative_brier_deterioration_le_0_25"] = {
            "passed": rel_brier_det <= max_brier_det,
            "observed": round(rel_brier_det, 6),
            "dev_policy_val_brier": dev_brier,
            "test_brier": round(test_brier, 6),
            "threshold": max_brier_det,
        }
        lift_ok = bool(gate_checks["lift_at_20pct_ci_lower_gt_1"]["passed"])
        val_ok = bool(gate_checks["offline_value_at_20pct_gt_0"]["passed"])
        brier_ok = bool(gate_checks["relative_brier_deterioration_le_0_25"]["passed"])

    zero_fail = bool(gate_checks["zero_hard_failures"]["passed"])
    fc_ok = bool(gate_checks["feature_contract_valid"]["passed"])
    slice_ok = bool(gate_checks["no_severe_slice_collapse"]["passed"])
    ap_ok = bool(gate_checks["ap_ci_lower_gt_random_ap"]["passed"])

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
            "test prevalence, chunked lift@20% lower CI exceeds 1.0, chunked value uplift over "
            "random > 0, Brier skill score > 0, zero hard failures, intact feature contract, "
            "and zero slice collapse."
            if is_v102_gates
            else "All pre-registered GO gates satisfied: AP 95% lower CI clears random baseline at "
            "test prevalence, lift@20% lower CI exceeds 1.0, offline value@20% > 0, relative Brier "
            "deterioration <= 0.25, zero hard failures, intact feature contract, and zero slice "
            "collapse."
        )
    elif ap_ok and lift_ok and (not val_ok or not brier_ok):
        decision = "LIMITED PILOT"
        rationale = (
            "AP and lift@20% lower CIs clear random baseline / 1.0 with zero hard/contract/slice "
            "failures, but value uplift or calibration skill failed; requires shadow scoring, "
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
        "chunked_lift_20pct_policy_val": dev_pol.get("chunked_lift_at_20pct"),
        "chunked_lift_20pct_final_test": batched_eval.get("pooled_per_batch_lift"),
        "chunked_value_uplift_over_random_final_test": batched_eval.get(
            "pooled_per_batch_value_uplift_over_random"
        ),
        "brier_policy_val": dev_brier,
        "brier_final_test": round(test_brier, 6),
        "brier_skill_score_final_test": bss_obs,
        "calibration_intercept_final_test": cal_diag.get("calibration_intercept"),
        "calibration_slope_final_test": cal_diag.get("calibration_slope"),
        "relative_brier_deterioration": round(rel_brier_det, 6),
        "heuristic_comparators_final_test": final_metrics.get("heuristic_comparators"),
        "prior_success_coverage_final_test": final_metrics.get("prior_success_coverage"),
        "reg_mae_policy_val_sec": dev_pol.get("reg_mae_seconds"),
        "reg_mae_final_test_sec": reg_test.get("mae_seconds"),
        "reg_total_workload_bias_pct_final_test": reg_test.get("total_workload_bias_pct"),
        "signal_gate_g0_prior": freeze_manifest["dev_metrics"]["signal_gate_g0"]["verdict"],
    }

    return {
        "decision": decision,
        "rationale": rationale,
        "communication_statement": COMMUNICATION_TEMPLATES[decision],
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
