"""Pure classification and fold-comparison metrics (positive class `y == 'yes' -> 1`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def binary_target(
    y: pd.Series | Sequence[str] | Sequence[int] | np.ndarray[Any, Any],
    *,
    positive_label: str = "yes",
    negative_label: str = "no",
) -> np.ndarray[Any, np.dtype[np.int64]]:
    """Convert raw labels (`yes`/`no` or `0`/`1`) into binary `int64` with `positive_label -> 1`."""
    series = pd.Series(y) if not isinstance(y, pd.Series) else y
    if series.isna().any():
        raise ValueError("Target labels contain missing values.")
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_integer_dtype(series):
        arr = np.asarray(series.to_numpy(), dtype=np.int64)
        unique_vals = set(np.unique(arr).tolist())
        if not unique_vals.issubset({0, 1}):
            raise ValueError(
                f"Numeric binary target must contain only {{0, 1}}, got {unique_vals}."
            )
        return arr

    str_vals = series.astype(str)
    unique_strs = set(str_vals.unique().tolist())
    allowed = {positive_label, negative_label}
    if not unique_strs.issubset(allowed):
        raise ValueError(
            f"String target labels must be a subset of {sorted(allowed)}, "
            f"got {sorted(unique_strs)}."
        )
    return np.asarray((str_vals == positive_label).to_numpy(), dtype=np.int64)


def average_precision(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Compute scikit-learn `average_precision_score` (never trapezoidal PR-AUC)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=float)
    return float(average_precision_score(yt, ys))


def roc_auc(y_true: ArrayLike, y_score: ArrayLike) -> float | None:
    """Compute ROC-AUC, returning `None` when fewer than two target classes are present."""
    yt = np.asarray(y_true, dtype=np.int64)
    if np.unique(yt).size < 2:
        return None
    ys = np.asarray(y_score, dtype=float)
    return float(roc_auc_score(yt, ys))


def brier_score(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Compute Brier score loss."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=float)
    return float(brier_score_loss(yt, ys))


def log_loss_score(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Compute binary log-loss with probability clipping."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.clip(np.asarray(y_score, dtype=float), 1e-15, 1.0 - 1e-15)
    return float(log_loss(yt, ys, labels=[0, 1]))


def classification_metrics(y_true: ArrayLike, y_score: ArrayLike) -> dict[str, Any]:
    """Compute classification metric suite alongside block size, positives, and prevalence."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=float)
    n_rows = int(yt.shape[0])
    if n_rows == 0:
        raise ValueError("Cannot compute classification metrics on empty target array.")
    n_pos = int(yt.sum())
    return {
        "n_rows": n_rows,
        "n_positives": n_pos,
        "prevalence": float(n_pos / n_rows),
        "average_precision": average_precision(yt, ys),
        "roc_auc": roc_auc(yt, ys),
        "brier_score": brier_score(yt, ys),
        "log_loss": log_loss_score(yt, ys),
    }


def compute_calibration_diagnostics(y_true: ArrayLike, y_score: ArrayLike) -> dict[str, Any]:
    """Compute Brier Skill Score (vs prevalence baseline) and logistic slope/intercept (G-3)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=float)
    n_rows = int(yt.shape[0])
    if n_rows == 0 or ys.shape[0] != n_rows:
        raise ValueError("y_true and y_score must be non-empty and equal length.")

    prev = float(yt.mean())
    brier = brier_score(yt, ys)
    brier_ref = float(prev * (1.0 - prev))
    bss: float | None = float(1.0 - (brier / brier_ref)) if brier_ref > 0.0 else None

    cal_intercept: float | None = None
    cal_slope: float | None = None
    if 0 < int(yt.sum()) < n_rows:
        clipped = np.clip(ys, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped))
        if float(np.std(logits)) > 1e-12:
            lr = LogisticRegression(C=1e9, max_iter=1000)
            lr.fit(logits.reshape(-1, 1), yt)
            cal_intercept = float(lr.intercept_[0])
            cal_slope = float(lr.coef_[0, 0])

    return {
        "prevalence": round(prev, 6),
        "brier_score": round(brier, 6),
        "brier_reference_prevalence_only": round(brier_ref, 6),
        "brier_skill_score": round(bss, 6) if bss is not None else None,
        "calibration_intercept": round(cal_intercept, 6) if cal_intercept is not None else None,
        "calibration_slope": round(cal_slope, 6) if cal_slope is not None else None,
    }


def paired_fold_differences(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> dict[str, Any]:
    """Compute per-fold paired differences `a_i - b_i` and summary."""
    if len(scores_a) != len(scores_b) or len(scores_a) == 0:
        raise ValueError("Fold score sequences must be non-empty and have equal length.")
    diffs = [round(float(a - b), 6) for a, b in zip(scores_a, scores_b, strict=True)]
    a_wins = sum(1 for d in diffs if d > 0)
    b_wins = sum(1 for d in diffs if d < 0)
    ties = len(diffs) - a_wins - b_wins
    return {
        "fold_diffs": diffs,
        "mean_diff": round(float(np.mean(diffs)), 6),
        "a_wins": a_wins,
        "b_wins": b_wins,
        "ties": ties,
    }
