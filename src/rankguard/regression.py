"""Lab A: Workload duration regression from Set A inputs only (calibration block unused)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from rankguard.config import (
    DEFAULT_ACTIVE_ARTIFACTS_DIR,
    BankMarketingConfig,
    PolicyConfig,
    format_repo_path,
    get_repo_root,
    load_configs,
    write_json_lf,
)
from rankguard.features import (
    build_hgb_pipeline,
    build_sparse_pipeline,
    resolve_feature_columns,
)
from rankguard.validation import assert_no_final_test_rows

DEFAULT_ARTIFACTS_DIR = DEFAULT_ACTIVE_ARTIFACTS_DIR
DEFAULT_FIGURES_DIR = Path("reports/figures")

RETRANSFORMATION_BIAS_EXPLANATION = (
    "By Jensen's inequality, for convex exp(z) - 1, E[exp(Z) - 1] > exp(E[Z]) - 1 when "
    "log-scale residuals have positive variance. Fitting a model on log1p(duration) and "
    "inverting with expm1 estimates the conditional geometric mean (closer to the median) "
    "rather than the conditional arithmetic mean, systematically under-forecasting total "
    "call-center workload. Similarly, absolute-error (L1) models estimate the conditional "
    "median of right-skewed duration and under-forecast total workload unless adjusted "
    "(e.g., via Duan smearing E[exp(eps)] or a training-residual scale factor)."
)


def compute_handling_minutes(
    predicted_seconds: ArrayLike,
    *,
    fixed_handling_seconds: float = 30.0,
) -> float:
    """Compute total handling minutes `sum(max(pred, 0) + fixed_handling_seconds) / 60`."""
    preds = np.asarray(predicted_seconds, dtype=float)
    clipped = np.clip(preds, 0.0, None)
    return float(np.sum(clipped + fixed_handling_seconds) / 60.0)


def compute_regression_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    clip_negative_to_zero: bool = True,
) -> dict[str, Any]:
    """Compute MAE (primary), RMSE, R^2, MedAE, negative-clip impact, and workload bias."""
    yt = np.asarray(y_true, dtype=float)
    yp_raw = np.asarray(y_pred, dtype=float)
    neg_count = int(np.sum(yp_raw < 0.0))
    unclipped_mae = float(mean_absolute_error(yt, yp_raw))
    yp = np.clip(yp_raw, 0.0, None) if clip_negative_to_zero else yp_raw

    actual_sum = float(np.sum(yt))
    pred_sum = float(np.sum(yp))
    bias_sec = pred_sum - actual_sum
    bias_pct = (100.0 * bias_sec / actual_sum) if actual_sum > 0 else None

    return {
        "n_rows": int(len(yt)),
        "mae_seconds": round(float(mean_absolute_error(yt, yp)), 4),
        "unclipped_mae_seconds": round(unclipped_mae, 4),
        "negative_predictions_clipped": neg_count,
        "rmse_seconds": round(float(root_mean_squared_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)), 6),
        "medae_seconds": round(float(median_absolute_error(yt, yp)), 4),
        "actual_total_seconds": round(actual_sum, 2),
        "predicted_total_seconds": round(pred_sum, 2),
        "total_workload_bias_seconds": round(bias_sec, 2),
        "total_workload_bias_pct": round(bias_pct, 4) if bias_pct is not None else None,
    }


def build_regression_candidate(
    cfg: BankMarketingConfig,
    candidate: str,
    *,
    variant: str = "A_no_regime",
) -> Any:
    """Build a Set A regression pipeline (`duration` target; `y` never permitted)."""
    seed = cfg.project.random_seed
    resolved = resolve_feature_columns(cfg, feature_set="set_a", variant=variant)
    cat_mask: list[bool] | None = (
        [False] * len(resolved.numeric_columns) + [True] * len(resolved.categorical_columns)
        if resolved.categorical_columns
        else None
    )

    if candidate == "dummy_median":
        return build_sparse_pipeline(
            cfg, DummyRegressor(strategy="median"), variant=variant, scale_numeric=False
        )
    if candidate == "ridge":
        return build_sparse_pipeline(cfg, Ridge(alpha=10.0), variant=variant, scale_numeric=True)
    if candidate == "hgb_squared_error":
        est = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            categorical_features=cat_mask,
            random_state=seed,
        )
        return build_hgb_pipeline(cfg, est, variant=variant)
    if candidate == "hgb_absolute_error":
        est = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            categorical_features=cat_mask,
            random_state=seed,
        )
        return build_hgb_pipeline(cfg, est, variant=variant)
    if candidate == "ridge_log1p":
        base = build_sparse_pipeline(cfg, Ridge(alpha=10.0), variant=variant, scale_numeric=True)
        return TransformedTargetRegressor(regressor=base, func=np.log1p, inverse_func=np.expm1)
    if candidate == "hgb_log1p":
        est = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            categorical_features=cat_mask,
            random_state=seed,
        )
        base = build_hgb_pipeline(cfg, est, variant=variant)
        return TransformedTargetRegressor(regressor=base, func=np.log1p, inverse_func=np.expm1)
    raise ValueError(f"Unknown regression candidate '{candidate}'.")


def apply_bias_handling(
    predictions: ArrayLike,
    *,
    method: Literal["none", "scale_factor_fit_on_train_residuals", "duan_smearing"],
    scale_factor: float = 1.0,
    duan_smear_factor: float = 1.0,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Apply training-fitted workload bias adjustment to non-negative duration predictions."""
    clipped = np.asarray(np.clip(np.asarray(predictions, dtype=float), 0.0, None), dtype=np.float64)
    if method == "none":
        return clipped
    if method == "scale_factor_fit_on_train_residuals":
        return np.asarray(np.clip(clipped * scale_factor, 0.0, None), dtype=np.float64)
    if method == "duan_smearing":
        # Retransformation smearing factor E[exp(log1p(y) - log1p(pred))] fitted on train
        return np.asarray(
            np.clip((clipped + 1.0) * duan_smear_factor - 1.0, 0.0, None), dtype=np.float64
        )
    raise ValueError(f"Unknown bias handling method '{method}'.")


def run_regression_lab(
    dev_df: pd.DataFrame,
    bank_cfg: BankMarketingConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    *,
    variant: str = "A_no_regime",
    artifacts_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Lab A on canonical partitions (`train` -> `policy_validation`; `calibration` unused)."""
    b_default, p_default = load_configs()
    b_cfg = bank_cfg or b_default
    p_cfg = policy_cfg or p_default
    assert_no_final_test_rows(dev_df, b_cfg)

    t0, t1 = b_cfg.splits.partitions.train
    p0, p1 = b_cfg.splits.partitions.policy_validation
    train_df = dev_df.iloc[t0:t1]
    pol_df = dev_df.iloc[p0:p1]

    input_cols = list(
        resolve_feature_columns(b_cfg, feature_set="set_a", variant=variant).input_columns
    )
    target_col = b_cfg.dataset.regression_target_column  # duration
    clip_neg = b_cfg.regression_lab.clip_negative_to_zero
    handling_sec = p_cfg.policy.workload.fixed_handling_seconds

    X_train = train_df[input_cols]
    y_train = pd.to_numeric(train_df[target_col], errors="raise").to_numpy(dtype=float)
    X_pol = pol_df[input_cols]
    y_pol = pd.to_numeric(pol_df[target_col], errors="raise").to_numpy(dtype=float)

    # 1. Forward-fold CV inside train [0, 24712) + full-train -> policy_validation evaluation
    candidate_summaries: list[dict[str, Any]] = []
    pol_predictions: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {}
    train_predictions: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {}
    fitted_models: dict[str, Any] = {}

    for cand in b_cfg.regression_lab.candidates:
        fold_maes: list[float] = []
        fold_biases: list[float] = []
        for fold in b_cfg.splits.forward_folds:
            ft0, ft1 = fold.train
            fv0, fv1 = fold.val
            pipe_fold = build_regression_candidate(b_cfg, cand, variant=variant)
            pipe_fold.fit(X_train.iloc[ft0:ft1], y_train[ft0:ft1])
            pred_fold = pipe_fold.predict(X_train.iloc[fv0:fv1])
            m_fold = compute_regression_metrics(
                y_train[fv0:fv1], pred_fold, clip_negative_to_zero=clip_neg
            )
            fold_maes.append(float(m_fold["mae_seconds"]))
            fold_biases.append(float(m_fold["total_workload_bias_pct"] or 0.0))

        # Fit on full train [0, 24712) ONLY (calibration block strictly unused)
        pipe_full = build_regression_candidate(b_cfg, cand, variant=variant)
        pipe_full.fit(X_train, y_train)
        pred_tr = np.asarray(pipe_full.predict(X_train), dtype=float)
        pred_pol = np.asarray(pipe_full.predict(X_pol), dtype=float)
        m_pol = compute_regression_metrics(y_pol, pred_pol, clip_negative_to_zero=clip_neg)

        fitted_models[cand] = pipe_full
        train_predictions[cand] = pred_tr
        pol_predictions[cand] = pred_pol

        candidate_summaries.append(
            {
                "candidate": cand,
                "forward_fold_maes": [round(x, 4) for x in fold_maes],
                "forward_mean_mae": round(float(np.mean(fold_maes)), 4),
                "forward_fold_bias_pct": [round(x, 2) for x in fold_biases],
                "policy_validation_metrics": m_pol,
                "policy_validation_handling_minutes_raw": round(
                    compute_handling_minutes(pred_pol, fixed_handling_seconds=handling_sec), 2
                ),
            }
        )

    # Select winner on primary metric MAE (forward-fold mean MAE)
    winner_row = min(candidate_summaries, key=lambda r: float(r["forward_mean_mae"]))
    winner_name = str(winner_row["candidate"])
    winner_model = fitted_models[winner_name]
    winner_pred_tr = train_predictions[winner_name]
    winner_pred_pol = pol_predictions[winner_name]

    # 2. Compute training-fitted bias-handling parameters & compare on policy_validation
    clipped_tr = np.clip(winner_pred_tr, 0.0, None)
    scale_factor = float(np.sum(y_train) / max(float(np.sum(clipped_tr)), 1e-9))

    # Duan smearing factor computed strictly on train residuals (applied on log1p scale)
    log_res = np.log1p(y_train) - np.log1p(clipped_tr)
    duan_factor = float(np.mean(np.exp(log_res)))

    bias_options: dict[str, Any] = {}
    for opt in b_cfg.regression_lab.bias_handling_options:
        adj_pol = apply_bias_handling(
            winner_pred_pol,
            method=opt,  # type: ignore[arg-type]
            scale_factor=scale_factor,
            duan_smear_factor=duan_factor,
        )
        m_opt = compute_regression_metrics(y_pol, adj_pol, clip_negative_to_zero=True)
        bias_options[opt] = {
            **m_opt,
            "handling_minutes": round(
                compute_handling_minutes(adj_pol, fixed_handling_seconds=handling_sec), 2
            ),
            "actual_handling_minutes": round(
                compute_handling_minutes(y_pol, fixed_handling_seconds=handling_sec), 2
            ),
        }

    chosen_bias_method = min(
        bias_options,
        key=lambda k: abs(float(bias_options[k]["total_workload_bias_pct"] or 0.0)),
    )

    # 3. Residual & workload bias plot (Chart 14)
    root = get_repo_root()
    fig_dir = figures_dir or (root / DEFAULT_FIGURES_DIR)
    art_dir = artifacts_dir or (root / DEFAULT_ARTIFACTS_DIR)
    fig_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    clipped_pol = np.clip(winner_pred_pol, 0.0, None)
    residuals = y_pol - clipped_pol

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax1.hist(residuals, bins=40, color="#2563eb", alpha=0.8)
    ax1.axvline(0.0, color="black", linestyle="--", linewidth=1)
    ax1.axvline(
        float(np.mean(residuals)),
        color="#dc2626",
        linestyle="-",
        linewidth=1.5,
        label="Mean residual",
    )
    ax1.set_xlabel("Residual (Actual - Clipped Pred, seconds)")
    ax1.set_ylabel("Count")
    ax1.set_title(f"Residuals on Policy Val ({winner_name})")
    ax1.legend()

    c_names = [r["candidate"] for r in candidate_summaries]
    c_bias = [
        float(r["policy_validation_metrics"]["total_workload_bias_pct"] or 0.0)
        for r in candidate_summaries
    ]
    colors = ["#dc2626" if b < -10 else "#0d9488" for b in c_bias]
    ax2.barh(c_names[::-1], c_bias[::-1], color=colors[::-1])
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1)
    ax2.set_xlabel("Total Workload Bias (%)")
    ax2.set_title("Workload Bias by Candidate (Policy Validation)")

    fig.suptitle("Chart 14: Lab A Duration Residuals & Total-Workload Bias")
    fig.tight_layout()
    fig.savefig(fig_dir / "14_lab_a_residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    captions_path = fig_dir / "captions.json"
    captions: list[dict[str, str]] = (
        json.loads(captions_path.read_text(encoding="utf-8")) if captions_path.is_file() else []
    )
    item = {
        "file": "14_lab_a_residuals.png",
        "title": "Lab A Duration Residuals and Workload Bias",
        "scope": "train [0, 24712) -> policy_validation [28831, 32950) (calibration unused)",
        "caption": (
            f"MAE winner {winner_name} under-forecasts total workload before bias correction; "
            f"{chosen_bias_method} minimizes absolute workload bias on policy validation."
        ),
    }
    if item["file"] not in {c["file"] for c in captions}:
        captions.append(item)
        write_json_lf(captions_path, captions)

    reg_path = art_dir / "reg_pipeline.joblib"
    joblib.dump(winner_model, reg_path)
    reg_meta = {
        "winner_candidate": winner_name,
        "variant": variant,
        "calibration_block_used": False,
        "clip_negative_to_zero": clip_neg,
        "fixed_handling_seconds": handling_sec,
        "chosen_bias_handling": chosen_bias_method,
        "scale_factor_fit_on_train_residuals": round(scale_factor, 6),
        "duan_smear_factor_fit_on_train": round(duan_factor, 6),
        "retransformation_bias_explanation": RETRANSFORMATION_BIAS_EXPLANATION,
    }
    write_json_lf(art_dir / "reg_metadata.json", reg_meta)

    return {
        "scope": "train_[0,24712)_to_policy_validation_[28831,32950)_calibration_unused",
        "calibration_block_used": False,
        "variant": variant,
        "candidates": candidate_summaries,
        "winner_candidate": winner_name,
        "bias_handling_comparison_policy_val": bias_options,
        "chosen_bias_handling": chosen_bias_method,
        "bias_handling_selection_provenance": "selected_on_policy_validation_not_validated",
        "bias_selection_caveat": (
            "Bias handling is selected on policy_validation by lowest |total_workload_bias_pct| "
            "(not validated out-of-sample on this same block); final_test is the sole validation."
        ),
        "scale_factor_fit_on_train_residuals": round(scale_factor, 6),
        "duan_smear_factor_fit_on_train": round(duan_factor, 6),
        "retransformation_bias_explanation": RETRANSFORMATION_BIAS_EXPLANATION,
        "artifact_path": format_repo_path(reg_path, root),
    }
