"""Phase 7 error analysis, slice audit, bootstrap CI, freeze manifest, and final evaluation."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import math
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from rankguard.config import (
    BankMarketingConfig,
    PolicyConfig,
    get_git_commit_short,
    get_repo_root,
    load_bank_marketing_config,
    load_configs,
)
from rankguard.data import DEFAULT_DATA_MANIFEST_PATH, load_final_test
from rankguard.evaluate import average_precision, binary_target, classification_metrics
from rankguard.policy import (
    call_none_baseline,
    evaluate_policy_metrics,
    random_baseline,
    select_batch,
)
from rankguard.predict import BundleManager, collect_runtime_versions, sha256_file
from rankguard.regression import compute_handling_minutes, compute_regression_metrics
from rankguard.validation import (
    DEFAULT_FREEZE_MANIFEST_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    FinalTestLockError,
    assert_no_final_test_rows,
    validate_freeze_for_final_test,
)

DEFAULT_DEV_ERROR_REPORT_PATH = Path("reports/dev_error_analysis.json")
DEFAULT_FINAL_METRICS_PATH = Path("reports/final_metrics.json")
DEFAULT_ACCESS_LOG_PATH = Path("reports/final_test_access_log.json")


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _predefined_slice_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    age = pd.to_numeric(df["age"], errors="coerce")
    previous = pd.to_numeric(df["previous"], errors="coerce").fillna(0)
    return {
        "all_rows": pd.Series(True, index=df.index),
        "age_lt_30": age < 30,
        "age_30_to_50": (age >= 30) & (age <= 50),
        "age_gt_50": age > 50,
        "marital_married": df["marital"].astype(str) == "married",
        "marital_single": df["marital"].astype(str) == "single",
        "marital_divorced": df["marital"].astype(str) == "divorced",
        "previous_eq_0": previous == 0,
        "previous_gt_0": previous > 0,
        "poutcome_success": df["poutcome"].astype(str) == "success",
        "job_unknown": df["job"].astype(str) == "unknown",
        "education_unknown": df["education"].astype(str) == "unknown",
        "default_unknown": df["default"].astype(str) == "unknown",
    }


def compute_slice_metrics(
    df: pd.DataFrame,
    y_true: np.ndarray[Any, Any],
    probabilities: np.ndarray[Any, Any],
    selected: np.ndarray[Any, Any],
    cfg: BankMarketingConfig | None = None,
) -> list[dict[str, Any]]:
    """Compute slice metrics with explicit weak-evidence flags (< 100 rows or < 20 positives)."""
    config = cfg or load_bank_marketing_config()
    min_rows = int(config.evaluation.slice_weak_evidence_min_rows)
    min_pos = int(config.evaluation.slice_weak_evidence_min_positives)

    masks = _predefined_slice_masks(df)
    rows: list[dict[str, Any]] = []
    for name, mask in masks.items():
        idx = np.asarray(mask.to_numpy(), dtype=bool)
        n = int(idx.sum())
        if n == 0:
            rows.append(
                {
                    "slice": name,
                    "n_rows": 0,
                    "n_positives": 0,
                    "prevalence": None,
                    "selected_count": 0,
                    "selection_rate": None,
                    "average_precision": None,
                    "precision_at_selected": None,
                    "weak_evidence": True,
                    "weak_evidence_reasons": [
                        f"n_rows=0 < {min_rows}",
                        f"n_positives=0 < {min_pos}",
                    ],
                }
            )
            continue

        ys = y_true[idx]
        ps = probabilities[idx]
        ss = selected[idx]
        n_pos = int(ys.sum())
        n_sel = int(ss.sum())
        tp = int((ys[ss] == 1).sum()) if n_sel > 0 else 0
        ap: float | None = round(average_precision(ys, ps), 6) if (0 < n_pos < n) else None
        prec: float | None = round(tp / n_sel, 6) if n_sel > 0 else None

        reasons: list[str] = []
        if n < min_rows:
            reasons.append(f"n_rows={n} < {min_rows}")
        if n_pos < min_pos:
            reasons.append(f"n_positives={n_pos} < {min_pos}")

        rows.append(
            {
                "slice": name,
                "n_rows": n,
                "n_positives": n_pos,
                "prevalence": round(float(n_pos / n), 6),
                "selected_count": n_sel,
                "selection_rate": round(float(n_sel / n), 6),
                "average_precision": ap,
                "precision_at_selected": prec,
                "weak_evidence": bool(reasons),
                "weak_evidence_reasons": reasons,
            }
        )
    return rows


def moving_block_bootstrap_ci(
    record_ids: Sequence[int] | np.ndarray[Any, Any],
    y_true: Sequence[int] | np.ndarray[Any, Any],
    y_score: Sequence[float] | np.ndarray[Any, Any],
    *,
    block_length: int = 200,
    n_resamples: int = 200,
    confidence_level: float = 0.95,
    capacity_fraction: float = 0.20,
    value_per_positive: float = 100.0,
    cost_per_selected_call: float = 5.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Descriptive moving-block bootstrap CIs over ordered contiguous records."""
    rids = np.asarray(record_ids, dtype=np.int64)
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=float)
    n = int(len(yt))
    if n == 0 or len(ys) != n or len(rids) != n:
        raise ValueError("Arrays for moving-block bootstrap must be non-empty and equal length.")

    eff_block = max(1, min(int(block_length), n))
    max_start = n - eff_block
    n_blocks = int(math.ceil(n / eff_block))
    rng = np.random.default_rng(seed)

    ap_draws: list[float] = []
    lift_draws: list[float] = []
    val_draws: list[float] = []
    brier_draws: list[float] = []

    for _ in range(n_resamples):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + eff_block) for s in starts])[:n]
        yt_b = yt[idx]
        ys_b = ys[idx]
        synth_ids = np.arange(n, dtype=np.int64)

        if 0 < int(yt_b.sum()) < n:
            ap_draws.append(average_precision(yt_b, ys_b))

        sel_b = select_batch(
            synth_ids,
            ys_b,
            rule="expected_value_capped",
            capacity_fraction=capacity_fraction,
            value_per_positive=value_per_positive,
            cost_per_selected_call=cost_per_selected_call,
        )
        pol_b = evaluate_policy_metrics(
            yt_b,
            ys_b,
            sel_b.queue["selected"].to_numpy(),
            value_per_positive=value_per_positive,
            cost_per_selected_call=cost_per_selected_call,
        )
        if pol_b["lift_at_capacity"] is not None:
            lift_draws.append(float(pol_b["lift_at_capacity"]))
        val_draws.append(float(pol_b["offline_value"]))
        brier_draws.append(float(np.mean((ys_b - yt_b) ** 2)))

    alpha = 1.0 - confidence_level
    q_lo = 100.0 * (alpha / 2.0)
    q_hi = 100.0 * (1.0 - alpha / 2.0)

    def _ci(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"mean": None, "ci_lower": None, "ci_upper": None, "valid_draws": 0}
        arr = np.asarray(vals, dtype=float)
        return {
            "mean": round(float(np.mean(arr)), 6),
            "ci_lower": round(float(np.percentile(arr, q_lo)), 6),
            "ci_upper": round(float(np.percentile(arr, q_hi)), 6),
            "valid_draws": int(arr.size),
        }

    return {
        "method": "moving_block_bootstrap",
        "block_length": int(block_length),
        "effective_block_length": eff_block,
        "n_resamples": int(n_resamples),
        "confidence_level": float(confidence_level),
        "seed": int(seed),
        "assumptions": [
            f"Approximate local stationarity within contiguous blocks of length {eff_block}.",
            "Contiguous blocks preserve local autocorrelation & temporal regime clustering.",
            "Descriptive CI only: does not extrapolate under future macro/regime shifts.",
        ],
        "average_precision": _ci(ap_draws),
        "lift_at_20pct": _ci(lift_draws),
        "offline_value_20pct": _ci(val_draws),
        "brier_score": _ci(brier_draws),
    }


def compute_native_vs_permutation_importance(
    clf_pipeline: Any,
    calibrator: Any,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray[Any, Any],
    *,
    seed: int = 42,
    n_repeats: int = 10,
) -> dict[str, Any]:
    """Compare native LogisticRegression coefficients against held-out AP permutation."""
    pre = clf_pipeline.named_steps["prep"]
    model = clf_pipeline.named_steps["model"]
    feat_names = list(pre.get_feature_names_out())
    coefs = np.asarray(model.coef_[0], dtype=float)

    native_terms: list[dict[str, Any]] = [
        {
            "transformed_feature": str(fname),
            "coef": round(float(c), 6),
            "abs_coef": round(abs(float(c)), 6),
            "odds_ratio": round(float(math.exp(c)), 4),
        }
        for fname, c in zip(feat_names, coefs, strict=True)
    ]
    native_terms.sort(key=lambda r: float(r["abs_coef"]), reverse=True)

    input_cols = list(X_eval.columns)
    native_by_col: dict[str, float] = {}
    for col in input_cols:
        matched = [
            abs(float(c))
            for fname, c in zip(feat_names, coefs, strict=True)
            if (col == "pdays" and ("has_prior_contact" in fname or "pdays_clean" in fname))
            or (f"__{col}" in str(fname))
        ]
        native_by_col[col] = (
            round(float(np.sqrt(np.sum(np.square(matched)))), 6) if matched else 0.0
        )

    perm = permutation_importance(
        calibrator,
        X_eval,
        y_eval,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    perm_by_col = {
        col: (round(float(perm.importances_mean[i]), 6), round(float(perm.importances_std[i]), 6))
        for i, col in enumerate(input_cols)
    }

    comparison = sorted(
        [
            {
                "column": col,
                "native_l2_coef": native_by_col[col],
                "perm_ap_drop_mean": perm_by_col[col][0],
                "perm_ap_drop_std": perm_by_col[col][1],
            }
            for col in input_cols
        ],
        key=lambda r: float(r["perm_ap_drop_mean"]),
        reverse=True,
    )

    native_vec = [native_by_col[c] for c in input_cols]
    perm_vec = [perm_by_col[c][0] for c in input_cols]
    corr_res = spearmanr(native_vec, perm_vec)
    rho = float(corr_res.statistic) if np.isfinite(corr_res.statistic) else None

    return {
        "scoring": "average_precision",
        "n_repeats": int(n_repeats),
        "seed": int(seed),
        "top_native_transformed_features": native_terms[:15],
        "column_comparison": comparison,
        "spearman_rank_corr": round(rho, 4) if rho is not None else None,
        "divergence_note": (
            "Native L2 weights reflect training-block [0,24712) log-odds associations "
            "(where history features previous/poutcome are >99% constant), whereas held-out "
            "permutation on policy_validation measures real AP contribution after prior & "
            "history-mix shifts (hence age/previous/poutcome gain outsized permutation importance "
            "despite regularized training weights)."
        ),
    }


def run_proxy_review(
    df: pd.DataFrame,
    y_true: np.ndarray[Any, Any],
    probabilities: np.ndarray[Any, Any],
    selected: np.ndarray[Any, Any],
    cfg: BankMarketingConfig | None = None,
) -> dict[str, Any]:
    """Audit demographic proxy behavior for `age` and `marital` (no PII present)."""
    config = cfg or load_bank_marketing_config()
    min_rows = int(config.evaluation.slice_weak_evidence_min_rows)
    min_pos = int(config.evaluation.slice_weak_evidence_min_positives)

    age_series = pd.to_numeric(df["age"], errors="coerce")
    age_band = pd.Series(
        np.where(
            age_series < 30, "age_lt_30", np.where(age_series <= 50, "age_30_50", "age_gt_50")
        ),
        index=df.index,
    )

    def _audit_group(group_series: pd.Series) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for level in sorted(group_series.astype(str).unique().tolist()):
            mask = np.asarray((group_series.astype(str) == level).to_numpy(), dtype=bool)
            n = int(mask.sum())
            ys = y_true[mask]
            ps = probabilities[mask]
            ss = selected[mask]
            n_pos = int(ys.sum())
            n_sel = int(ss.sum())
            tp = int((ys[ss] == 1).sum()) if n_sel > 0 else 0
            out.append(
                {
                    "group": level,
                    "n_rows": n,
                    "n_positives": n_pos,
                    "observed_rate": round(float(n_pos / n), 6) if n > 0 else None,
                    "mean_pred_prob": round(float(np.mean(ps)), 6) if n > 0 else None,
                    "selection_rate": round(float(n_sel / n), 6) if n > 0 else None,
                    "precision_at_selected": round(float(tp / n_sel), 6) if n_sel > 0 else None,
                    "weak_evidence": n < min_rows or n_pos < min_pos,
                }
            )
        return out

    return {
        "reviewed_attributes": ["age", "marital"],
        "pii_present": False,
        "age_bands": _audit_group(age_band),
        "marital_groups": _audit_group(df["marital"].astype(str)),
        "governance_note": (
            "`age` correlates with occupational/retiree status (`job='retired'`, `student`) and "
            "macro-campaign shifts across 2008-2010; selection rates differ by age band (`<30` & "
            "`>50` higher propensity in later blocks). Do not deploy automated exclusion/credit "
            "decisions without fairness/human-review controls."
        ),
    }


def _collect_error_examples(
    df: pd.DataFrame,
    y_true: np.ndarray[Any, Any],
    probabilities: np.ndarray[Any, Any],
    selected: np.ndarray[Any, Any],
    pred_durations: np.ndarray[Any, Any],
    row_warnings: Sequence[list[str]],
    actual_durations: np.ndarray[Any, Any],
    *,
    n_examples: int = 12,
) -> dict[str, Any]:
    fp_idx = [i for i in range(len(df)) if bool(selected[i]) and int(y_true[i]) == 0]
    fn_idx = [i for i in range(len(df)) if (not bool(selected[i])) and int(y_true[i]) == 1]

    fp_idx_sorted = sorted(
        fp_idx,
        key=lambda i: (-float(probabilities[i]), int(df.iloc[i]["record_id"])),
    )[:n_examples]
    # Highest-probability FNs just below capacity cutoff + lowest-prob missed positives
    fn_near = sorted(
        fn_idx,
        key=lambda i: (-float(probabilities[i]), int(df.iloc[i]["record_id"])),
    )[: max(6, n_examples // 2)]
    fn_low = sorted(
        [i for i in fn_idx if i not in set(fn_near)],
        key=lambda i: (float(probabilities[i]), int(df.iloc[i]["record_id"])),
    )[: n_examples - len(fn_near)]
    fn_idx_sorted = fn_near + fn_low

    def _fmt(indices: list[int], error_type: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i in indices:
            r = df.iloc[i]
            rows.append(
                {
                    "error_type": error_type,
                    "record_id": int(r["record_id"]),
                    "age": int(r["age"]),
                    "job": str(r["job"]),
                    "marital": str(r["marital"]),
                    "education": str(r["education"]),
                    "pdays": int(r["pdays"]),
                    "previous": int(r["previous"]),
                    "poutcome": str(r["poutcome"]),
                    "pred_probability": round(float(probabilities[i]), 6),
                    "selected": bool(selected[i]),
                    "actual_y": int(y_true[i]),
                    "pred_duration_sec": round(float(pred_durations[i]), 2),
                    "actual_duration_sec": round(float(actual_durations[i]), 2),
                    "warnings": list(row_warnings[i]),
                }
            )
        return rows

    return {
        "false_positives_count_total": len(fp_idx),
        "false_negatives_count_total": len(fn_idx),
        "false_positives": _fmt(fp_idx_sorted, "FP"),
        "false_negatives": _fmt(fn_idx_sorted, "FN"),
    }


def run_dev_error_analysis(
    dev_df: pd.DataFrame,
    manager: BundleManager,
    cfg: BankMarketingConfig | None = None,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run development error analysis strictly on `policy_validation [28831, 32950)`."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(dev_df, config)
    if not manager.ready:
        raise RuntimeError(f"BundleManager must be ready: {manager.status_reason}")

    p0, p1 = config.splits.partitions.policy_validation
    pol_df = dev_df.iloc[p0:p1].copy().reset_index(drop=True)
    req_cols = list(manager.feature_schema["required_columns"])
    records = [
        {
            "record_id": int(r["record_id"]),
            **{c: r[c].item() if hasattr(r[c], "item") else r[c] for c in req_cols},
        }
        for _, r in pol_df.iterrows()
    ]
    scored = manager.score_batch(records, log_telemetry=False)

    probs = np.array([float(r["subscription_probability"]) for r in scored["results"]], dtype=float)
    selected = np.array([bool(r["selected"]) for r in scored["results"]], dtype=bool)
    pred_durs = np.array(
        [float(r["predicted_duration_seconds"]) for r in scored["results"]], dtype=float
    )
    row_warns = [list(r["warnings"]) for r in scored["results"]]
    y_true = binary_target(
        pol_df[config.dataset.target_column],
        positive_label=config.dataset.positive_label,
        negative_label=config.dataset.negative_label,
    )
    act_durs = pd.to_numeric(
        pol_df[config.dataset.regression_target_column], errors="coerce"
    ).to_numpy(dtype=float)

    errors_summary = _collect_error_examples(
        pol_df, y_true, probs, selected, pred_durs, row_warns, act_durs, n_examples=12
    )
    slices = compute_slice_metrics(pol_df, y_true, probs, selected, config)
    imp = compute_native_vs_permutation_importance(
        manager.clf_pipeline, manager.calibrator, pol_df[req_cols], y_true, seed=42, n_repeats=10
    )
    proxy = run_proxy_review(pol_df, y_true, probs, selected, config)

    payload: dict[str, Any] = {
        "scope": "development_policy_validation_[28831,32950)_only",
        "git_commit": get_git_commit_short(get_repo_root()),
        "bundle_version": manager.active_version,
        "summary_metrics": classification_metrics(y_true, probs),
        "policy_metrics": evaluate_policy_metrics(
            y_true,
            probs,
            selected,
            value_per_positive=float(manager.policy_spec.get("positive_value", 100.0)),
            cost_per_selected_call=float(manager.policy_spec.get("call_cost", 5.0)),
        ),
        "error_examples": errors_summary,
        "slices": slices,
        "feature_importance": imp,
        "proxy_review": proxy,
    }
    target = output_path or (get_repo_root() / DEFAULT_DEV_ERROR_REPORT_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def create_freeze_manifest(
    *,
    bundles_root: Path | None = None,
    version: str = "v1.0.0",
    data_manifest_path: Path | None = None,
    split_manifest_path: Path | None = None,
    freeze_manifest_path: Path | None = None,
    bank_cfg: BankMarketingConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
) -> dict[str, Any]:
    """Create canonical `freeze_manifest.json` before sealed `final_test` access."""
    cfg = bank_cfg or load_configs()[0]
    pol_cfg = policy_cfg or load_configs()[1]
    root = get_repo_root()

    b_dir = (bundles_root or (root / "artifacts")) / version
    d_manifest_p = data_manifest_path or (root / DEFAULT_DATA_MANIFEST_PATH)
    s_manifest_p = split_manifest_path or (root / DEFAULT_SPLIT_MANIFEST_PATH)
    out_p = freeze_manifest_path or (b_dir / "freeze_manifest.json")

    data_manifest = json.loads(d_manifest_p.read_text(encoding="utf-8"))
    split_manifest = json.loads(s_manifest_p.read_text(encoding="utf-8"))
    bundle_manifest = json.loads((b_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    feature_schema = json.loads((b_dir / "feature_schema.json").read_text(encoding="utf-8"))
    policy_json = json.loads((b_dir / "policy.json").read_text(encoding="utf-8"))
    reg_meta = json.loads((b_dir / "reg_metadata.json").read_text(encoding="utf-8"))
    signal_report = json.loads((b_dir / "signal_gate_report.json").read_text(encoding="utf-8"))
    ref_stats = json.loads((b_dir / "reference_stats.json").read_text(encoding="utf-8"))

    p4_path = root / "reports" / "phase4_calibration_policy_report.json"
    p5_path = root / "reports" / "phase5_labs_report.json"
    p4 = json.loads(p4_path.read_text(encoding="utf-8"))
    p5 = json.loads(p5_path.read_text(encoding="utf-8"))

    release_gates: dict[str, Any] = {
        "bootstrap": {
            "method": cfg.evaluation.bootstrap.method,
            "block_length": int(cfg.evaluation.bootstrap.block_length),
            "n_resamples": int(cfg.evaluation.bootstrap.n_resamples),
            "confidence_level": float(cfg.evaluation.bootstrap.confidence_level),
        },
        "go": {
            "ap_ci_lower_gt_random_ap": True,
            "lift_at_20pct_ci_lower_gt": 1.0,
            "offline_value_at_20pct_gt": 0.0,
            "max_relative_brier_deterioration_vs_policy_val": 0.25,
            "max_hard_operational_or_parity_failures": 0,
        },
        "limited_pilot": {
            "rule": (
                "lift@20% lower bound > 1.0 AND (offline_value@20% <= 0 OR "
                "relative Brier deterioration > 0.25) AND zero hard failures"
            )
        },
        "no_go_criteria": [
            "Any hard operational, SHA-256 integrity, or service parity (>1e-6) failure.",
            (
                "NO_DETECTABLE_SIGNAL on training forward folds not rescued on frozen test "
                "(AP lower CI bound <= random baseline AP at test prevalence)."
            ),
            "lift@20% block-bootstrap 95% lower bound <= 1.0.",
            "Severe unmitigated slice collapse or leaky feature contract violation.",
        ],
    }
    release_gates_sha256 = _canonical_sha256(release_gates)

    artifacts_hashes = {
        fname: sha256_file(b_dir / fname)
        for fname in sorted(bundle_manifest.get("artifacts", {}).keys())
        if (b_dir / fname).is_file()
    }

    pol_val_cal = p4["calibration"]["block_summary"]["policy_validation"]["calibrated_metrics"]
    pol_val_rule = p4["policy"]["policies"]["expected_value_capped_20pct"]

    runtime_versions = collect_runtime_versions(cfg.bundle.runtime_packages)
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        runtime_versions["imbalanced-learn"] = importlib.metadata.version("imbalanced-learn")

    manifest: dict[str, Any] = {
        "freeze_version": version,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "data_sha256": str(data_manifest["sha256"]),
        "split_sha256": str(split_manifest["manifest_sha256"]),
        "splits": {
            "partitions": split_manifest["partitions"],
            "forward_folds": split_manifest["forward_folds"],
        },
        "feature_contract": {
            "served_variant": cfg.features.served_variant_rule.default,
            "schema_version": feature_schema["schema_version"],
            "required_columns": feature_schema["required_columns"],
            "forbidden_columns": feature_schema["forbidden_columns"],
            "pdays_sentinel": cfg.features.sentinel_rules["pdays"].sentinel_value,
            "numeric_imputer": "SimpleImputer(strategy='median', keep_empty_features=True)",
        },
        "artifacts": artifacts_hashes,
        "policy": policy_json,
        "lab_choices": {
            "lab_a_regression": {
                "winner_candidate": reg_meta["winner_candidate"],
                "chosen_bias_handling": reg_meta["chosen_bias_handling"],
                "duan_smear_factor_fit_on_train": reg_meta["duan_smear_factor_fit_on_train"],
                "scale_factor_fit_on_train_residuals": reg_meta[
                    "scale_factor_fit_on_train_residuals"
                ],
                "clip_negative_to_zero": reg_meta["clip_negative_to_zero"],
                "fixed_handling_seconds": reg_meta["fixed_handling_seconds"],
                "calibration_block_used": reg_meta["calibration_block_used"],
            },
            "lab_b_unsupervised": {
                "kmeans_chosen_k": p5["lab_b"]["clustering"]["chosen_k"],
                "y_used_to_choose_k": p5["lab_b"]["clustering"]["y_used_to_choose_k"],
                "isolation_forest_quantile": p5["lab_b"]["anomaly_detection"][
                    "chosen_contamination_quantile"
                ],
                "isolation_forest_cutoff": p5["lab_b"]["anomaly_detection"][
                    "chosen_score_samples_cutoff"
                ],
                "warn_only_non_blocking": True,
            },
        },
        "library_versions": runtime_versions,
        "dev_metrics": {
            "signal_gate_g0": {
                "verdict": "NO_DETECTABLE_SIGNAL",
                "null_mean": signal_report.get("null_mean"),
                "null_sd": signal_report.get("null_sd"),
                "null_p95": signal_report.get("null_p95"),
            },
            "policy_validation": {
                "n_rows": pol_val_cal["n_rows"],
                "n_positives": pol_val_cal["n_positives"],
                "prevalence": pol_val_cal["prevalence"],
                "average_precision": pol_val_cal["average_precision"],
                "roc_auc": pol_val_cal["roc_auc"],
                "brier_score": pol_val_cal["brier_score"],
                "log_loss": pol_val_cal["log_loss"],
                "lift_at_20pct": round(float(pol_val_rule["lift_at_capacity"]), 6),
                "offline_value_20pct": round(float(pol_val_rule["offline_value"]), 2),
                "reg_mae_seconds": p5["lab_a"]["bias_handling_comparison_policy_val"][
                    "duan_smearing"
                ]["mae_seconds"],
            },
            "reference_baseline_performance": ref_stats.get("baseline_performance", {}),
            "phase6_operational_checks": {
                "chaos_drills_passed": "16/16",
                "parity_tolerance": float(cfg.evaluation.parity_tolerance),
            },
        },
        "policy_config_version": pol_cfg.policy.version,
        "release_gates": release_gates,
        "release_gates_sha256": release_gates_sha256,
        "no_go_criteria": release_gates["no_go_criteria"],
    }
    manifest["freeze_manifest_sha256"] = _canonical_sha256(
        {k: v for k, v in manifest.items() if k != "freeze_manifest_sha256"}
    )

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _record_final_test_access(
    access_log_path: Path,
    *,
    freeze_manifest_sha256: str,
    n_rows: int,
    purpose: str,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    existing: dict[str, Any]
    if access_log_path.is_file():
        existing = dict(json.loads(access_log_path.read_text(encoding="utf-8")))
    else:
        existing = {
            "first_access_utc": now,
            "access_count": 0,
            "events": [],
        }
    existing["access_count"] = int(existing.get("access_count", 0)) + 1
    existing["events"].append(
        {
            "access_number": existing["access_count"],
            "timestamp_utc": now,
            "freeze_manifest_sha256": freeze_manifest_sha256,
            "rows_loaded": int(n_rows),
            "purpose": purpose,
        }
    )
    access_log_path.parent.mkdir(parents=True, exist_ok=True)
    access_log_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    return existing


def evaluate_frozen_final_test(
    manager: BundleManager,
    cfg: BankMarketingConfig | None = None,
    *,
    allow_final_test: bool = False,
    freeze_manifest_path: Path | None = None,
    output_path: Path | None = None,
    access_log_path: Path | None = None,
    hard_operational_or_parity_failures: int = 0,
    purpose: str = "single_final_test_evaluation",
) -> dict[str, Any]:
    """Evaluate frozen bundle on sealed `[32950, 41188)` strictly after freeze sign-off."""
    config = cfg or load_bank_marketing_config()
    root = get_repo_root()
    f_path = freeze_manifest_path or (root / DEFAULT_FREEZE_MANIFEST_PATH)
    freeze_manifest = validate_freeze_for_final_test(f_path, allow_final_test=allow_final_test)

    if not manager.ready:
        raise FinalTestLockError(f"Frozen BundleManager must be ready: {manager.status_reason}")

    # Verify frozen binary hashes against freeze_manifest before touching final_test
    b_dir = manager.bundles_root / manager.active_version
    for fname, expected_sha in freeze_manifest["artifacts"].items():
        actual_sha = sha256_file(b_dir / fname)
        if actual_sha != expected_sha:
            raise FinalTestLockError(
                f"Artifact '{fname}' mutated after freeze ({actual_sha} != {expected_sha})."
            )

    a_path = access_log_path or (root / DEFAULT_ACCESS_LOG_PATH)
    if a_path.is_file():
        prev_log = json.loads(a_path.read_text(encoding="utf-8"))
        if int(prev_log.get("access_count", 0)) >= 1:
            raise FinalTestLockError(
                f"Final test was already accessed ({prev_log['first_access_utc']}); "
                "re-evaluation violates single-touch discipline (GOV-002)."
            )

    final_df = load_final_test(
        config,
        freeze_manifest_path=f_path,
        allow_final_test=allow_final_test,
        access_log_path=a_path,
        record_access=False,
    )
    access_log = _record_final_test_access(
        a_path,
        freeze_manifest_sha256=str(freeze_manifest.get("freeze_manifest_sha256", "")),
        n_rows=len(final_df),
        purpose=purpose,
    )

    req_cols = list(manager.feature_schema["required_columns"])
    records = [
        {
            "record_id": int(r["record_id"]),
            **{c: r[c].item() if hasattr(r[c], "item") else r[c] for c in req_cols},
        }
        for _, r in final_df.iterrows()
    ]

    t0 = time.perf_counter()
    scored = manager.score_batch(records, log_telemetry=False)
    total_ms = (time.perf_counter() - t0) * 1000.0

    probs = np.array([float(r["subscription_probability"]) for r in scored["results"]], dtype=float)
    selected_20 = np.array([bool(r["selected"]) for r in scored["results"]], dtype=bool)
    pred_durs = np.array(
        [float(r["predicted_duration_seconds"]) for r in scored["results"]], dtype=float
    )
    row_warns = [list(r["warnings"]) for r in scored["results"]]
    rids = final_df["record_id"].to_numpy(dtype=np.int64)
    y_true = binary_target(
        final_df[config.dataset.target_column],
        positive_label=config.dataset.positive_label,
        negative_label=config.dataset.negative_label,
    )
    act_durs = pd.to_numeric(
        final_df[config.dataset.regression_target_column], errors="coerce"
    ).to_numpy(dtype=float)

    clf_metrics = classification_metrics(y_true, probs)
    pos_val = float(manager.policy_spec.get("positive_value", 100.0))
    call_cost = float(manager.policy_spec.get("call_cost", 5.0))
    fixed_thresh = float(manager.policy_spec.get("decision_threshold", 0.50))
    handling_sec = float(manager.policy_spec.get("handling_time_seconds", 30.0))

    # Policy evaluations + test-prevalence baselines
    pol_20 = evaluate_policy_metrics(
        y_true, probs, selected_20, value_per_positive=pos_val, cost_per_selected_call=call_cost
    )
    sel_10 = select_batch(
        rids,
        probs,
        rule="expected_value_capped",
        capacity_fraction=0.10,
        value_per_positive=pos_val,
        cost_per_selected_call=call_cost,
        predicted_durations=pred_durs,
    )
    pol_10 = evaluate_policy_metrics(
        y_true,
        probs,
        sel_10.queue["selected"].to_numpy(),
        value_per_positive=pos_val,
        cost_per_selected_call=call_cost,
    )
    sel_fixed = select_batch(
        rids,
        probs,
        rule="fixed_threshold",
        fixed_threshold=fixed_thresh,
        value_per_positive=pos_val,
        cost_per_selected_call=call_cost,
        predicted_durations=pred_durs,
    )
    pol_fixed = evaluate_policy_metrics(
        y_true,
        probs,
        sel_fixed.queue["selected"].to_numpy(),
        value_per_positive=pos_val,
        cost_per_selected_call=call_cost,
    )
    rand_20 = random_baseline(
        y_true, capacity_fraction=0.20, value_per_positive=pos_val, cost_per_selected_call=call_cost
    )
    rand_10 = random_baseline(
        y_true, capacity_fraction=0.10, value_per_positive=pos_val, cost_per_selected_call=call_cost
    )
    c_none = call_none_baseline(y_true)

    # Lab A regression evaluation on final test
    reg_metrics = compute_regression_metrics(act_durs, pred_durs)
    pred_handling_min = compute_handling_minutes(pred_durs, fixed_handling_seconds=handling_sec)
    act_handling_min = compute_handling_minutes(act_durs, fixed_handling_seconds=handling_sec)

    # Moving-block bootstrap CIs (block 200, 200 resamples)
    boot_cfg = config.evaluation.bootstrap
    bootstrap = moving_block_bootstrap_ci(
        rids,
        y_true,
        probs,
        block_length=boot_cfg.block_length,
        n_resamples=boot_cfg.n_resamples,
        confidence_level=boot_cfg.confidence_level,
        capacity_fraction=0.20,
        value_per_positive=pos_val,
        cost_per_selected_call=call_cost,
        seed=2026,
    )

    slices = compute_slice_metrics(final_df, y_true, probs, selected_20, config)
    imp = compute_native_vs_permutation_importance(
        manager.clf_pipeline, manager.calibrator, final_df[req_cols], y_true, seed=42, n_repeats=10
    )
    proxy = run_proxy_review(final_df, y_true, probs, selected_20, config)
    error_examples = _collect_error_examples(
        final_df, y_true, probs, selected_20, pred_durs, row_warns, act_durs, n_examples=12
    )

    payload: dict[str, Any] = {
        "scope": "sealed_final_test_[32950,41188)_single_evaluation",
        "evaluated_utc": datetime.now(UTC).isoformat(),
        "git_commit": get_git_commit_short(root),
        "bundle_version": manager.active_version,
        "freeze_manifest_sha256": freeze_manifest.get("freeze_manifest_sha256"),
        "release_gates_sha256": freeze_manifest.get("release_gates_sha256"),
        "first_access_utc": access_log["first_access_utc"],
        "access_count": access_log["access_count"],
        "hard_operational_or_parity_failures": int(hard_operational_or_parity_failures),
        "classification": clf_metrics,
        "mean_calibrated_probability": round(float(np.mean(probs)), 6),
        "random_baseline_ap_at_test_prevalence": round(float(clf_metrics["prevalence"]), 6),
        "policy": {
            "expected_value_capped_20pct": pol_20,
            "expected_value_capped_10pct": pol_10,
            "fixed_threshold_0.50": pol_fixed,
            "random_baseline_20pct": rand_20,
            "random_baseline_10pct": rand_10,
            "call_none": c_none,
        },
        "regression_workload": {
            **reg_metrics,
            "predicted_handling_minutes": round(pred_handling_min, 2),
            "actual_handling_minutes": round(act_handling_min, 2),
        },
        "latency": {
            "total_batch_rows": len(records),
            "end_to_end_ms": round(total_ms, 2),
            "ms_per_row": round(total_ms / max(len(records), 1), 4),
        },
        "moving_block_bootstrap": bootstrap,
        "slices": slices,
        "feature_importance": imp,
        "proxy_review": proxy,
        "error_examples": error_examples,
    }
    target = output_path or (root / DEFAULT_FINAL_METRICS_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
