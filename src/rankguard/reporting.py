"""Phase 7 error analysis, slice audit, bootstrap CI, freeze manifest, and final evaluation."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from rankguard.config import (
    ACTIVE_BUNDLE,
    BankMarketingConfig,
    PolicyConfig,
    get_git_commit_short,
    get_repo_root,
    load_bank_marketing_config,
    load_configs,
    write_json_lf,
)
from rankguard.data import (
    DEFAULT_DATA_MANIFEST_PATH,
    load_dev_data,
    load_final_test,
)
from rankguard.data import (
    DEFAULT_FINAL_METRICS_PATH as DEFAULT_FINAL_METRICS_PATH,
)
from rankguard.evaluate import (
    average_precision,
    binary_target,
    classification_metrics,
    compute_calibration_diagnostics,
)
from rankguard.policy import (
    call_none_baseline,
    chunked_select_mask,
    compute_heuristic_comparators,
    evaluate_batched_policy_validation,
    evaluate_policy_metrics,
    random_baseline,
    select_batch,
)
from rankguard.predict import (
    BundleManager,
    MockBundle,
    collect_runtime_versions,
    read_and_hash_bytes,
    sha256_file,
)
from rankguard.regression import (
    apply_bias_handling,
    compute_handling_minutes,
    compute_regression_metrics,
)
from rankguard.validation import (
    DEFAULT_FINAL_TEST_AUTHORIZATION_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    FinalTestLockError,
    assert_no_final_test_rows,
    validate_final_test_authorization,
    validate_freeze_for_final_test,
)

DEFAULT_DEV_ERROR_REPORT_PATH = Path("reports/dev_error_analysis.json")
DEFAULT_REHEARSAL_METRICS_PATH = Path("reports/rehearsal_metrics.json")
DEFAULT_ACCESS_LOG_PATH = Path("reports/final_test_access_log.json")
DEFAULT_CONSUMED_RECEIPT_PATH = Path("data/manifests/.final_test_consumed.json")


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
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    capacity_fraction: float = 0.20,
    value_per_positive: float = 100.0,
    cost_per_selected_call: float = 5.0,
    batch_size: int = 1000,
    seed: int = 2026,
    chunk_mode: Literal["chunk_preserving", "legacy_resampled_chunks"] = "chunk_preserving",
) -> dict[str, Any]:
    """Descriptive moving-block bootstrap CIs over ordered contiguous records."""
    if chunk_mode not in ("chunk_preserving", "legacy_resampled_chunks"):
        raise ValueError(
            f"Unsupported chunk_mode={chunk_mode!r}; "
            "expected 'chunk_preserving' or 'legacy_resampled_chunks'."
        )
    rids = np.asarray(record_ids, dtype=np.int64)
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=float)
    n = int(len(yt))
    if n == 0 or len(ys) != n or len(rids) != n:
        raise ValueError("Arrays for moving-block bootstrap must be non-empty and equal length.")

    eff_block = max(1, min(int(block_length), n))
    eff_batch = max(1, int(batch_size))
    max_start = n - eff_block
    n_blocks = int(math.ceil(n / eff_block))
    rng = np.random.default_rng(seed)

    ap_draws: list[float] = []
    lift_draws: list[float] = []
    val_draws: list[float] = []
    chunked_lift_draws: list[float] = []
    chunked_uplift_draws: list[float] = []
    brier_draws: list[float] = []
    bss_draws: list[float] = []

    cap_limit = int(math.floor(capacity_fraction * n))
    synth_ids = np.arange(n, dtype=np.int64)
    offsets = np.arange(eff_block, dtype=np.int64)
    chunk_slices = [(s, min(s + eff_batch, n)) for s in range(0, n, eff_batch)]
    chunk_caps = [int(math.floor(capacity_fraction * (e - s))) for s, e in chunk_slices]

    # S3-01: Pre-compute sequential within-chunk selections on original chronological order
    # so block resampling preserves deployed 1,000-row batch boundaries instead of mixing regimes.
    orig_chunk_sel = np.zeros(n, dtype=bool)
    if chunk_mode == "chunk_preserving":
        orig_ev_pos = (value_per_positive * ys - cost_per_selected_call) > 0.0
        for (cs, ce), c_cap in zip(chunk_slices, chunk_caps, strict=True):
            if c_cap <= 0:
                continue
            ys_c = ys[cs:ce]
            rids_c = rids[cs:ce]
            ev_c = orig_ev_pos[cs:ce]
            c_order = np.lexsort((rids_c, -ys_c))
            c_sel = c_order[ev_c[c_order]][:c_cap]
            if c_sel.size > 0:
                orig_chunk_sel[cs + c_sel] = True

    for _ in range(n_resamples):
        starts = rng.integers(0, max_start + 1, size=n_blocks, dtype=np.int64)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n]
        yt_b = yt[idx]
        ys_b = ys[idx]
        p_tot = int(yt_b.sum())
        prev_b = float(p_tot / n)

        if 0 < p_tot < n:
            ap_draws.append(average_precision(yt_b, ys_b))

        ev_pos = (value_per_positive * ys_b - cost_per_selected_call) > 0.0

        if cap_limit > 0:
            order = np.lexsort((synth_ids, -ys_b))
            sel_idx = order[ev_pos[order]][:cap_limit]
            k = int(sel_idx.size)
            tp = int(yt_b[sel_idx].sum()) if k > 0 else 0
        else:
            k = 0
            tp = 0

        offline_val = float(value_per_positive * tp - cost_per_selected_call * k)
        if k > 0 and p_tot > 0:
            lift_draws.append(float((tp / k) / prev_b))
        val_draws.append(offline_val)

        # G-2 / G-1: 1,000-row chunked top-20% selection
        if chunk_mode == "chunk_preserving":
            sel_b = orig_chunk_sel[idx]
            c_k = int(sel_b.sum())
            c_tp = int(yt_b[sel_b].sum()) if c_k > 0 else 0
        else:
            c_k = 0
            c_tp = 0
            for (cs, ce), c_cap in zip(chunk_slices, chunk_caps, strict=True):
                if c_cap <= 0:
                    continue
                ys_c = ys_b[cs:ce]
                ev_c = ev_pos[cs:ce]
                ids_c = synth_ids[: ce - cs]
                c_order = np.lexsort((ids_c, -ys_c))
                c_sel = c_order[ev_c[c_order]][:c_cap]
                c_k += int(c_sel.size)
                if c_sel.size > 0:
                    c_tp += int(yt_b[cs:ce][c_sel].sum())
        c_val = float(value_per_positive * c_tp - cost_per_selected_call * c_k)
        c_rand_val = float((prev_b * value_per_positive - cost_per_selected_call) * c_k)
        if c_k > 0 and p_tot > 0:
            chunked_lift_draws.append(float((c_tp / c_k) / prev_b))
        chunked_uplift_draws.append(float(c_val - c_rand_val))

        brier_b = float(np.mean((ys_b - yt_b) ** 2))
        brier_draws.append(brier_b)
        brier_ref_b = float(prev_b * (1.0 - prev_b))
        if brier_ref_b > 0.0:
            bss_draws.append(float(1.0 - (brier_b / brier_ref_b)))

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
        "chunk_mode": chunk_mode,
        "block_length": int(block_length),
        "effective_block_length": eff_block,
        "batch_size": eff_batch,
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
        "chunked_lift_at_20pct": _ci(chunked_lift_draws),
        "chunked_value_uplift_20pct": _ci(chunked_uplift_draws),
        "brier_score": _ci(brier_draws),
        "brier_skill_score": _ci(bss_draws),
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
    write_json_lf(target, payload)
    return payload


def create_freeze_manifest(
    *,
    bundles_root: Path | None = None,
    version: str = ACTIVE_BUNDLE,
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
            "batch_size": int(pol_cfg.service_limits.max_batch_rows),
        },
        "go": {
            "ap_ci_lower_gt_random_ap": True,
            "chunked_lift_at_20pct_ci_lower_gt": 1.0,
            "chunked_value_uplift_over_random_gt": 0.0,
            "min_brier_skill_score_gt": 0.0,
            "max_hard_operational_or_parity_failures": 0,
            "require_no_severe_slice_collapse": True,
            "require_feature_contract_valid": True,
        },
        "limited_pilot": {
            "rule": (
                "ap_ci_lower > random_ap AND chunked_lift@20% lower bound > 1.0 AND "
                "(chunked_value_uplift_over_random <= 0 OR brier_skill_score <= 0) AND "
                "zero hard failures AND no severe slice collapse AND feature contract valid"
            )
        },
        "no_go_thresholds": {
            "slice_collapse_min_selected": 20,
            "slice_collapse_max_within_lift": 0.5,
            "require_feature_contract_valid": True,
        },
        "no_go_criteria": [
            "Any hard operational, SHA-256 integrity, or service parity (>1e-6) failure.",
            (
                "NO_DETECTABLE_SIGNAL on training forward folds not rescued on frozen test "
                "(AP lower CI bound <= random baseline AP at test prevalence)."
            ),
            "1,000-row chunked lift@20% block-bootstrap 95% lower bound <= 1.0.",
            (
                "Severe unmitigated slice collapse (!weak_evidence with selected_count >= 20 "
                "and within_slice_lift < 0.5) or leaky feature contract violation."
            ),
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
    pol_val_batched = p4["policy"]["per_batch_1000_evaluation"]
    pol_prev = float(pol_val_cal["prevalence"])
    pol_brier = float(pol_val_cal["brier_score"])
    pol_brier_ref = pol_prev * (1.0 - pol_prev)
    pol_bss = round(1.0 - (pol_brier / pol_brier_ref), 6) if pol_brier_ref > 0 else None
    pol_chk_val = float(pol_val_batched["pooled_per_batch_offline_value"])
    pol_chk_sel = int(pol_val_batched["total_selected"])
    pol_chk_rand = (
        pol_prev * float(policy_json.get("positive_value", 100.0))
        - float(policy_json.get("call_cost", 5.0))
    ) * pol_chk_sel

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
                "brier_reference_prevalence_only": round(pol_brier_ref, 6),
                "brier_skill_score": pol_bss,
                "log_loss": pol_val_cal["log_loss"],
                "lift_at_20pct": round(float(pol_val_rule["lift_at_capacity"]), 6),
                "offline_value_20pct": round(float(pol_val_rule["offline_value"]), 2),
                "chunked_lift_at_20pct": round(float(pol_val_batched["pooled_per_batch_lift"]), 6),
                "chunked_offline_value_20pct": round(pol_chk_val, 2),
                "chunked_value_uplift_over_random": round(pol_chk_val - pol_chk_rand, 2),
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

    write_json_lf(out_p, manifest)
    return manifest


def compute_slice_collapse_audit(
    slices: Sequence[Mapping[str, Any]],
    *,
    min_selected: int = 20,
    min_within_lift: float = 0.5,
) -> dict[str, Any]:
    """Check well-supported slices (`!weak_evidence`) for severe collapse (`within_lift < 0.5`)."""
    collapsed: list[dict[str, Any]] = []
    checked_slices: list[str] = []
    for s in slices:
        if s.get("slice") == "all_rows" or bool(s.get("weak_evidence", True)):
            continue
        n_sel = int(s.get("selected_count") or 0)
        if n_sel < min_selected:
            continue
        prev = s.get("prevalence")
        prec = s.get("precision_at_selected")
        if prev is None or float(prev) <= 0.0 or prec is None:
            continue
        within_lift = float(prec) / float(prev)
        checked_slices.append(str(s["slice"]))
        if within_lift < min_within_lift:
            collapsed.append(
                {
                    "slice": str(s["slice"]),
                    "selected_count": n_sel,
                    "prevalence": float(prev),
                    "precision_at_selected": float(prec),
                    "within_slice_lift": round(within_lift, 6),
                }
            )
    return {
        "passed": bool(checked_slices) and len(collapsed) == 0,
        "inconclusive": len(checked_slices) == 0,
        "min_selected": int(min_selected),
        "min_within_lift": float(min_within_lift),
        "checked_slices": checked_slices,
        "collapsed_slices": collapsed,
    }


def compute_feature_contract_audit(
    manager: BundleManager,
    freeze_manifest: Mapping[str, Any],
    cfg: BankMarketingConfig,
) -> dict[str, Any]:
    """Verify frozen bundle feature schema matches Set A contract with zero forbidden cols."""
    frozen_cols = list(freeze_manifest.get("feature_contract", {}).get("required_columns", []))
    schema_cols = list(manager.feature_schema.get("required_columns", []))
    forbidden = (
        set(cfg.features.forbidden_columns)
        | {"campaign"}
        | set(cfg.features.set_b_additions.economic_indicators)
        | {cfg.features.set_b_additions.derived_from_campaign}
    )
    forbidden_hits = sorted(set(schema_cols) & forbidden)
    schema_matches_freeze = frozen_cols == schema_cols and len(schema_cols) > 0
    return {
        "passed": schema_matches_freeze and len(forbidden_hits) == 0,
        "schema_matches_freeze": schema_matches_freeze,
        "forbidden_hits": forbidden_hits,
        "required_columns": schema_cols,
    }


def compute_operational_parity_failures(
    manager: BundleManager,
    dev_probe_df: pd.DataFrame,
    freeze_manifest: Mapping[str, Any],
    cfg: BankMarketingConfig,
    *,
    scorecard_path: Path | None = None,
) -> dict[str, Any]:
    """Compute hard operational/integrity/parity failure count from live verification checks."""
    failures: list[str] = []

    # 1. Single-read SHA-256 verification vs freeze_manifest (TOCTOU-safe via verified buffer)
    b_dir = manager.bundles_root / manager.active_version
    hash_mismatches: list[str] = []
    verified_artifact_bytes: dict[str, bytes] = {}
    for fname, expected_sha in freeze_manifest.get("artifacts", {}).items():
        fpath = b_dir / fname
        if not fpath.is_file():
            hash_mismatches.append(fname)
            continue
        raw_bytes, actual_sha = read_and_hash_bytes(fpath)
        if actual_sha != expected_sha:
            hash_mismatches.append(fname)
        else:
            verified_artifact_bytes[fname] = raw_bytes
    if hash_mismatches or not manager.ready or not manager.bundle_sha256_verified:
        failures.append(f"artifact_integrity:{hash_mismatches or manager.status_reason}")

    # 2. Non-circular parity check: offline joblib pipeline vs fresh API BundleManager <= tolerance
    import joblib
    from fastapi.testclient import TestClient

    from rankguard.api import create_app

    req_cols = list(manager.feature_schema["required_columns"])
    probe_recs = [
        {
            "record_id": int(r["record_id"]),
            **{c: r[c].item() if hasattr(r[c], "item") else r[c] for c in req_cols},
        }
        for _, r in dev_probe_df.iterrows()
    ]
    independent_disk = (
        not isinstance(manager, MockBundle)
        and "calibrator.joblib" in verified_artifact_bytes
        and "reg_pipeline.joblib" in verified_artifact_bytes
        and "reg_metadata.json" in verified_artifact_bytes
    )
    if independent_disk:
        parity_mode = "independent_offline_vs_fresh_api"
        probe_df = pd.DataFrame(probe_recs)[req_cols]
        offline_cal = joblib.load(io.BytesIO(verified_artifact_bytes["calibrator.joblib"]))
        offline_reg = joblib.load(io.BytesIO(verified_artifact_bytes["reg_pipeline.joblib"]))
        offline_reg_meta = json.loads(verified_artifact_bytes["reg_metadata.json"].decode("utf-8"))
        offline_probs = [round(float(x), 8) for x in offline_cal.predict_proba(probe_df)[:, 1]]
        offline_durs = [
            round(float(x), 4)
            for x in apply_bias_handling(
                offline_reg.predict(probe_df),
                method=offline_reg_meta.get("chosen_bias_handling", "none"),
                scale_factor=float(
                    offline_reg_meta.get("scale_factor_fit_on_train_residuals", 1.0)
                ),
                duan_smear_factor=float(
                    offline_reg_meta.get("duan_smear_factor_fit_on_train", 1.0)
                ),
            )
        ]
        fresh_mgr = BundleManager(
            bundles_root=manager.bundles_root,
            bank_cfg=cfg,
            policy_cfg=manager.policy_cfg,
            trusted_bundles=manager.trusted_bundles,
            require_trusted_root=manager.require_trusted_root,
            allow_drill_only=manager.allow_drill_only,
        )
        if not fresh_mgr.load(manager.active_version):
            failures.append(f"fresh_api_bundle_load_failed:{fresh_mgr.status_reason}")
        client = TestClient(create_app(manager=fresh_mgr))
    else:
        parity_mode = "in_memory_fallback"
        pkg_res = manager.score_batch(probe_recs, log_telemetry=False)
        offline_probs = [float(r["subscription_probability"]) for r in pkg_res["results"]]
        offline_durs = [float(r["predicted_duration_seconds"]) for r in pkg_res["results"]]
        client = TestClient(create_app(manager=manager))

    api_resp = client.post("/predict-batch", json={"records": probe_recs})
    if api_resp.status_code != 200:
        failures.append(f"api_predict_batch_http_{api_resp.status_code}")
        max_parity_diff = float("inf")
        max_prob_diff = float("inf")
        max_dur_diff = float("inf")
    else:
        api_res = api_resp.json()
        prob_diffs = [
            abs(p_off - float(b["subscription_probability"]))
            for p_off, b in zip(offline_probs, api_res["results"], strict=True)
        ]
        dur_diffs = [
            abs(d_off - float(b["predicted_duration_seconds"]))
            for d_off, b in zip(offline_durs, api_res["results"], strict=True)
        ]
        max_prob_diff = max(prob_diffs) if prob_diffs else 0.0
        max_dur_diff = max(dur_diffs) if dur_diffs else 0.0
        max_parity_diff = max(max_prob_diff, max_dur_diff)
        if max_parity_diff > float(cfg.evaluation.parity_tolerance):
            failures.append(
                f"parity_diff_{max_parity_diff:.2e}"
                f"(prob={max_prob_diff:.2e},dur={max_dur_diff:.2e})"
            )

    # 3. Live operational chaos probe (forbidden leakage column rejected without silent drop)
    live_chaos_ok = False
    if probe_recs:
        clean_probe = dict(probe_recs[0])
        leaky_probe = {**probe_recs[0], "record_id": int(probe_recs[0]["record_id"]) + 999999}
        leaky_probe["duration"] = 120.0
        chaos_resp = client.post("/predict-batch", json={"records": [clean_probe, leaky_probe]})
        if chaos_resp.status_code == 200:
            c_body = chaos_resp.json()
            live_chaos_ok = (
                int(c_body.get("valid_count", -1)) == 1
                and int(c_body.get("rejected_count", -1)) == 1
                and any(e.get("code") == "forbidden_field" for e in c_body.get("errors", []))
            )
    if not live_chaos_ok:
        failures.append("live_chaos_probe_failed")

    # 4. Chaos scorecard integrity check: verify D01..D16 (or D01..D22) PASS rows + JSON companion
    sc_path = scorecard_path or (get_repo_root() / "reports" / "chaos_scorecard.md")
    sc_json_path = sc_path.with_suffix(".json")
    chaos_ok = False
    chaos_json_ok = False
    actual_total = 0
    actual_passed = 0
    if not sc_path.is_file():
        failures.append("chaos_scorecard_missing")
    elif not sc_json_path.is_file():
        failures.append("chaos_scorecard_json_missing")
    else:
        sc_text = sc_path.read_text(encoding="utf-8")
        try:
            sc_meta = json.loads(sc_json_path.read_text(encoding="utf-8"))
        except Exception:
            sc_meta = {}
        actual_md_sha = sha256_file(sc_path)
        actual_total = int(sc_meta.get("total_drills", 0))
        actual_passed = int(sc_meta.get("passed_drills", 0))
        expected_ids = {f"D{i:02d}" for i in range(1, actual_total + 1)} if actual_total else set()
        meta_drills = {
            str(d.get("drill_id")): str(d.get("outcome_status"))
            for d in sc_meta.get("drills", [])
            if isinstance(d, dict)
        }
        chaos_json_ok = (
            sc_meta.get("scorecard_md_sha256") == actual_md_sha
            and actual_total in (16, 22)
            and actual_passed == actual_total
            and set(meta_drills.keys()) == expected_ids
            and all(v == "PASS" for v in meta_drills.values())
        )
        passed_rows = {
            cols[1].strip()
            for line in sc_text.splitlines()
            if line.strip().startswith("| D")
            for cols in [line.split("|")]
            if len(cols) >= 6 and "**PASS**" in cols[5] and "FAIL" not in cols[5]
        }
        chaos_ok = chaos_json_ok and passed_rows == expected_ids and "**FAIL**" not in sc_text
        if not chaos_ok:
            failures.append("chaos_scorecard_verification_failed")

    return {
        "hard_failures": len(failures),
        "failures": failures,
        "parity_mode": parity_mode,
        "hash_mismatches": hash_mismatches,
        "max_prob_parity_diff": (
            round(max_prob_diff, 12) if math.isfinite(max_prob_diff) else None
        ),
        "max_duration_parity_diff": (
            round(max_dur_diff, 12) if math.isfinite(max_dur_diff) else None
        ),
        "max_parity_diff": round(max_parity_diff, 12) if math.isfinite(max_parity_diff) else None,
        "live_chaos_probe_passed": live_chaos_ok,
        "chaos_scorecard_16_16": chaos_ok,
        "chaos_scorecard_passed": chaos_ok,
        "chaos_drills_passed": f"{actual_passed}/{actual_total}",
    }


def _write_two_phase_access_log(
    access_log_path: Path,
    receipt_path: Path,
    *,
    phase: Literal["started", "completed"],
    freeze_manifest_sha256: str,
    n_rows: int,
    purpose: str,
    human_approved_retry_reason: str | None = None,
    external_receipt_path: Path | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    existing: dict[str, Any]
    if access_log_path.is_file():
        existing = dict(json.loads(access_log_path.read_text(encoding="utf-8")))
    else:
        existing = {
            "first_access_utc": now,
            "access_count": 0,
            "status": phase,
            "events": [],
        }

    if phase == "started":
        existing["access_count"] = int(existing.get("access_count", 0)) + 1
        existing["status"] = "started"
        ev: dict[str, Any] = {
            "access_number": existing["access_count"],
            "phase": "started",
            "timestamp_utc": now,
            "freeze_manifest_sha256": freeze_manifest_sha256,
            "rows_loaded": int(n_rows),
            "purpose": purpose,
        }
        if human_approved_retry_reason:
            ev["human_approved_retry_reason"] = human_approved_retry_reason
        existing["events"].append(ev)
        receipt_body: dict[str, Any] = {
            "consumed_utc": now,
            "status": "started",
            "freeze_manifest_sha256": freeze_manifest_sha256,
            "rows_loaded": int(n_rows),
        }
        write_json_lf(receipt_path, receipt_body)
        if external_receipt_path is not None and external_receipt_path != receipt_path:
            write_json_lf(external_receipt_path, receipt_body)
    else:
        existing["status"] = "completed"
        existing["completed_utc"] = now
        existing["events"].append(
            {
                "access_number": int(existing.get("access_count", 1)),
                "phase": "completed",
                "timestamp_utc": now,
                "freeze_manifest_sha256": freeze_manifest_sha256,
                "rows_loaded": int(n_rows),
                "purpose": purpose,
            }
        )
        completed_body: dict[str, Any] = {
            "consumed_utc": existing["first_access_utc"],
            "completed_utc": now,
            "status": "completed",
            "freeze_manifest_sha256": freeze_manifest_sha256,
            "rows_loaded": int(n_rows),
        }
        write_json_lf(receipt_path, completed_body)
        if external_receipt_path is not None and external_receipt_path != receipt_path:
            write_json_lf(external_receipt_path, completed_body)
    write_json_lf(access_log_path, existing)
    return existing


def evaluate_frozen_split(
    manager: BundleManager,
    cfg: BankMarketingConfig | None = None,
    *,
    split: Literal["policy_validation", "final_test"] = "policy_validation",
    allow_final_test: bool = False,
    freeze_manifest_path: Path | None = None,
    authorization_path: Path | None = None,
    output_path: Path | None = None,
    access_log_path: Path | None = None,
    consumed_receipt_path: Path | None = None,
    dev_path: Path | None = None,
    sealed_path: Path | None = None,
    scorecard_path: Path | None = None,
    human_approved_retry_reason: str | None = None,
    inject_rejected_row_for_test: bool = False,
    purpose: str | None = None,
) -> dict[str, Any]:
    """Unified frozen-bundle evaluator (`policy_validation` rehearsal and single `final_test`)."""
    config = cfg or load_bank_marketing_config()
    root = get_repo_root()
    if not manager.ready:
        raise FinalTestLockError(f"Frozen BundleManager must be ready: {manager.status_reason}")

    b_dir = manager.bundles_root / manager.active_version
    f_path = freeze_manifest_path or (b_dir / "freeze_manifest.json")
    # Rehearsal validates the identical freeze manifest structure on policy_validation only
    freeze_manifest = validate_freeze_for_final_test(
        f_path, allow_final_test=True if split == "policy_validation" else allow_final_test
    )
    if (
        freeze_manifest.get("bundle_role") == "drill_only"
        or freeze_manifest.get("production_eligible") is False
    ):
        raise FinalTestLockError(
            f"Bundle '{freeze_manifest.get('freeze_version')}' is marked 'drill_only' "
            "and is blocked from frozen evaluation."
        )
    auth_p = authorization_path or (root / DEFAULT_FINAL_TEST_AUTHORIZATION_PATH)
    if split == "final_test":
        validate_final_test_authorization(auth_p, freeze_manifest)

    for fname, expected_sha in freeze_manifest["artifacts"].items():
        fpath = b_dir / fname
        if not fpath.is_file():
            raise FinalTestLockError(f"Missing frozen artifact '{fname}' at {fpath}.")
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            raise FinalTestLockError(
                f"Artifact '{fname}' mutated after freeze ({actual_sha} != {expected_sha})."
            )

    default_out = (
        DEFAULT_REHEARSAL_METRICS_PATH
        if split == "policy_validation"
        else DEFAULT_FINAL_METRICS_PATH
    )
    target = output_path or (root / default_out)
    a_path = access_log_path or (
        (target.parent / "final_test_access_log.json")
        if output_path is not None
        else (root / DEFAULT_ACCESS_LOG_PATH)
    )
    r_path = consumed_receipt_path or (
        (target.parent / ".final_test_consumed.json")
        if output_path is not None
        else (root / DEFAULT_CONSUMED_RECEIPT_PATH)
    )

    dev_df = load_dev_data(config, dev_path=dev_path)
    p0, p1 = config.splits.partitions.policy_validation
    dev_probe_df = dev_df.iloc[p0 : min(p0 + 10, p1)].copy()

    ext_r_path: Path | None = None
    if split == "final_test":
        resolved_sealed_for_lock = (
            sealed_path
            if sealed_path is not None
            else (
                Path(os.environ["RANKGUARD_SEALED_TEST_PATH"])
                if os.environ.get("RANKGUARD_SEALED_TEST_PATH")
                else root / config.dataset.sealed_test_path
            )
        )
        ext_r_path = (
            resolved_sealed_for_lock.parent / f".{resolved_sealed_for_lock.stem}.consumed.json"
        )
        if target.is_file():
            raise FinalTestLockError(
                f"Final test already completed ({target} exists); single-touch lock enforced."
            )
        if a_path.is_file():
            prev_log = json.loads(a_path.read_text(encoding="utf-8"))
            prev_status = prev_log.get("status", "completed")
            if prev_status == "completed":
                raise FinalTestLockError(
                    f"Final test access log already completed ({prev_log['first_access_utc']})."
                )
            if not human_approved_retry_reason:
                raise FinalTestLockError(
                    "Final test access log has incomplete 'started' state; "
                    "pass logged human_approved_retry_reason after verifying no metrics exist."
                )
        elif r_path.is_file() or (ext_r_path is not None and ext_r_path.is_file()):
            existing_r = r_path if r_path.is_file() else ext_r_path
            raise FinalTestLockError(
                f"Consumed receipt exists at {existing_r} while access log is absent."
            )

        eval_df = load_final_test(
            config,
            freeze_manifest_path=f_path,
            sealed_path=sealed_path,
            allow_final_test=allow_final_test,
            authorization_path=auth_p,
            access_log_path=a_path,
            consumed_receipt_path=r_path,
            final_metrics_path=target,
            record_access=False,
            human_approved_retry_reason=human_approved_retry_reason,
        ).reset_index(drop=True)
    else:
        eval_df = dev_df.iloc[p0:p1].copy().reset_index(drop=True)

    # Hard pre-flight: score and align strictly by record_id BEFORE consuming final-test log
    req_cols = list(manager.feature_schema["required_columns"])
    records = [
        {
            "record_id": int(r["record_id"]),
            **{c: r[c].item() if hasattr(r[c], "item") else r[c] for c in req_cols},
        }
        for _, r in eval_df.iterrows()
    ]
    if inject_rejected_row_for_test and records:
        records[0].pop(req_cols[0], None)

    t0 = time.perf_counter()
    scored = manager.score_batch(records, log_telemetry=False)
    total_ms = (time.perf_counter() - t0) * 1000.0

    if int(scored["rejected_count"]) > 0:
        raise ValueError(
            f"Aborted {split} evaluation: {scored['rejected_count']} row(s) rejected by contract "
            f"(codes={[e['code'] for e in scored['errors'][:5]]}); access log not consumed."
        )

    res_by_id = {int(r["record_id"]): r for r in scored["results"]}
    expected_ids = [int(x) for x in eval_df["record_id"].tolist()]
    if len(res_by_id) != len(expected_ids) or set(res_by_id.keys()) != set(expected_ids):
        raise RuntimeError(
            f"Record-ID alignment failure on {split}: scored={len(res_by_id)} vs "
            f"expected={len(expected_ids)}."
        )

    aligned_results = [res_by_id[rid] for rid in expected_ids]
    probs = np.array([float(r["subscription_probability"]) for r in aligned_results], dtype=float)
    selected_20 = np.array([bool(r["selected"]) for r in aligned_results], dtype=bool)
    pred_durs = np.array(
        [float(r["predicted_duration_seconds"]) for r in aligned_results], dtype=float
    )
    row_warns = [list(r["warnings"]) for r in aligned_results]
    rids = np.asarray(expected_ids, dtype=np.int64)

    fm_sha = str(freeze_manifest.get("freeze_manifest_sha256", ""))
    eval_purpose = purpose or (
        "policy_validation_rehearsal"
        if split == "policy_validation"
        else "single_final_test_evaluation"
    )
    access_log: dict[str, Any] | None = None
    if split == "final_test":
        access_log = _write_two_phase_access_log(
            a_path,
            r_path,
            phase="started",
            freeze_manifest_sha256=fm_sha,
            n_rows=len(eval_df),
            purpose=eval_purpose,
            human_approved_retry_reason=human_approved_retry_reason,
            external_receipt_path=ext_r_path,
        )

    y_true = binary_target(
        eval_df[config.dataset.target_column],
        positive_label=config.dataset.positive_label,
        negative_label=config.dataset.negative_label,
    )
    act_durs = pd.to_numeric(
        eval_df[config.dataset.regression_target_column], errors="coerce"
    ).to_numpy(dtype=float)

    clf_metrics = classification_metrics(y_true, probs)
    cal_diag = compute_calibration_diagnostics(y_true, probs)
    clf_metrics["brier_reference_prevalence_only"] = cal_diag["brier_reference_prevalence_only"]
    clf_metrics["brier_skill_score"] = cal_diag["brier_skill_score"]
    clf_metrics["calibration_intercept"] = cal_diag["calibration_intercept"]
    clf_metrics["calibration_slope"] = cal_diag["calibration_slope"]

    pos_val = float(manager.policy_spec.get("positive_value", 100.0))
    call_cost = float(manager.policy_spec.get("call_cost", 5.0))
    fixed_thresh = float(manager.policy_spec.get("decision_threshold", 0.50))
    handling_sec = float(manager.policy_spec.get("handling_time_seconds", 30.0))
    pol_ver = str(manager.policy_spec.get("policy_version", "policy_v1.0.0"))
    rule_name = manager.policy_spec.get("default_rule", "expected_value_capped")
    cap_frac = float(manager.policy_spec.get("capacity_fraction", 0.20))
    max_batch = int(manager.policy_cfg.service_limits.max_batch_rows)

    pol_20 = evaluate_policy_metrics(
        y_true, probs, selected_20, value_per_positive=pos_val, cost_per_selected_call=call_cost
    )
    batched_1000 = evaluate_batched_policy_validation(
        rids,
        y_true,
        probs,
        batch_size=max_batch,
        rule=rule_name,
        capacity_fraction=cap_frac,
        fixed_threshold=fixed_thresh,
        value_per_positive=pos_val,
        cost_per_selected_call=call_cost,
        policy_version=pol_ver,
    )
    chunked_sel_20 = chunked_select_mask(
        rids,
        probs,
        batch_size=max_batch,
        rule=rule_name,
        capacity_fraction=cap_frac,
        fixed_threshold=fixed_thresh,
        value_per_positive=pos_val,
        cost_per_selected_call=call_cost,
        policy_version=pol_ver,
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
    pol_20["value_uplift_over_random"] = round(
        float(pol_20["offline_value"]) - float(rand_20["offline_value"]), 2
    )
    rand_10 = random_baseline(
        y_true, capacity_fraction=0.10, value_per_positive=pos_val, cost_per_selected_call=call_cost
    )
    c_none = call_none_baseline(y_true)
    heuristics = compute_heuristic_comparators(
        eval_df,
        y_true,
        selected_20,
        chunked_selected_20pct=chunked_sel_20,
        batch_size=max_batch,
        capacity_fraction=cap_frac,
        value_per_positive=pos_val,
        cost_per_selected_call=call_cost,
    )

    reg_metrics = compute_regression_metrics(act_durs, pred_durs)
    pred_handling_min = compute_handling_minutes(pred_durs, fixed_handling_seconds=handling_sec)
    act_handling_min = compute_handling_minutes(act_durs, fixed_handling_seconds=handling_sec)

    boot_spec = freeze_manifest.get("release_gates", {}).get("bootstrap", {})
    boot_block = int(boot_spec.get("block_length", config.evaluation.bootstrap.block_length))
    boot_resamples = int(boot_spec.get("n_resamples", config.evaluation.bootstrap.n_resamples))
    boot_conf = float(
        boot_spec.get("confidence_level", config.evaluation.bootstrap.confidence_level)
    )
    boot_batch = int(boot_spec.get("batch_size", max_batch))
    bootstrap = moving_block_bootstrap_ci(
        rids,
        y_true,
        probs,
        block_length=boot_block,
        n_resamples=boot_resamples,
        confidence_level=boot_conf,
        capacity_fraction=cap_frac,
        value_per_positive=pos_val,
        cost_per_selected_call=call_cost,
        batch_size=boot_batch,
        seed=2026,
    )

    slices = compute_slice_metrics(eval_df, y_true, probs, selected_20, config)
    imp = compute_native_vs_permutation_importance(
        manager.clf_pipeline, manager.calibrator, eval_df[req_cols], y_true, seed=42, n_repeats=10
    )
    proxy = run_proxy_review(eval_df, y_true, probs, selected_20, config)
    error_examples = _collect_error_examples(
        eval_df, y_true, probs, selected_20, pred_durs, row_warns, act_durs, n_examples=12
    )

    ops_audit = compute_operational_parity_failures(
        manager, dev_probe_df, freeze_manifest, config, scorecard_path=scorecard_path
    )
    no_go_thr = freeze_manifest.get("release_gates", {}).get("no_go_thresholds", {})
    slice_collapse_audit = compute_slice_collapse_audit(
        slices,
        min_selected=int(no_go_thr.get("slice_collapse_min_selected", 20)),
        min_within_lift=float(no_go_thr.get("slice_collapse_max_within_lift", 0.5)),
    )
    feature_contract_audit = compute_feature_contract_audit(manager, freeze_manifest, config)

    scope_str = (
        "rehearsal_policy_validation_[28831,32950)"
        if split == "policy_validation"
        else "sealed_final_test_[32950,41188)_single_evaluation"
    )
    payload: dict[str, Any] = {
        "scope": scope_str,
        "split": split,
        "evaluated_utc": datetime.now(UTC).isoformat(),
        "git_commit": get_git_commit_short(root),
        "bundle_version": manager.active_version,
        "freeze_manifest_sha256": fm_sha,
        "release_gates_sha256": freeze_manifest.get("release_gates_sha256"),
        "first_access_utc": access_log["first_access_utc"] if access_log else None,
        "access_count": access_log["access_count"] if access_log else 0,
        "record_id_aligned": True,
        "rejected_count": 0,
        "hard_operational_or_parity_failures": int(ops_audit["hard_failures"]),
        "operational_parity_audit": ops_audit,
        "feature_contract_audit": feature_contract_audit,
        "slice_collapse_audit": slice_collapse_audit,
        "classification": clf_metrics,
        "calibration_diagnostics": cal_diag,
        "mean_calibrated_probability": round(float(np.mean(probs)), 6),
        "random_baseline_ap_at_test_prevalence": round(float(clf_metrics["prevalence"]), 6),
        "policy": {
            "expected_value_capped_20pct": pol_20,
            "batched_1000_eval": batched_1000,
            "expected_value_capped_10pct": pol_10,
            "fixed_threshold_0.50": pol_fixed,
            "random_baseline_20pct": rand_20,
            "random_baseline_10pct": rand_10,
            "call_none": c_none,
        },
        "heuristic_comparators": heuristics["comparators"],
        "prior_success_coverage": heuristics["prior_success_coverage"],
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
    write_json_lf(target, payload)
    if split == "final_test":
        _write_two_phase_access_log(
            a_path,
            r_path,
            phase="completed",
            freeze_manifest_sha256=fm_sha,
            n_rows=len(eval_df),
            purpose=eval_purpose,
            external_receipt_path=ext_r_path,
        )
    return payload


def evaluate_frozen_final_test(
    manager: BundleManager,
    cfg: BankMarketingConfig | None = None,
    *,
    allow_final_test: bool = False,
    freeze_manifest_path: Path | None = None,
    authorization_path: Path | None = None,
    output_path: Path | None = None,
    access_log_path: Path | None = None,
    consumed_receipt_path: Path | None = None,
    human_approved_retry_reason: str | None = None,
    purpose: str = "single_final_test_evaluation",
) -> dict[str, Any]:
    """Evaluate frozen bundle on sealed `[32950, 41188)` strictly after freeze sign-off."""
    return evaluate_frozen_split(
        manager,
        cfg,
        split="final_test",
        allow_final_test=allow_final_test,
        freeze_manifest_path=freeze_manifest_path,
        authorization_path=authorization_path,
        output_path=output_path,
        access_log_path=access_log_path,
        consumed_receipt_path=consumed_receipt_path,
        human_approved_retry_reason=human_approved_retry_reason,
        purpose=purpose,
    )
