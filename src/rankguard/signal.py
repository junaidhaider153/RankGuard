"""Signal Gate G0: random-score null distribution, verdicts, and noise-aware tie selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from rankguard.evaluate import average_precision

Verdict = Literal["SIGNAL", "NO_DETECTABLE_SIGNAL"]

# Simplicity tie-break ordering (lower is simpler/preferred when scores are within 1 null-SD)
DEFAULT_SIMPLICITY_ORDER: dict[str, int] = {
    "DummyClassifier": 0,
    "LogisticRegression": 1,
    "DecisionTreeClassifier": 2,
    "RandomForestClassifier": 3,
    "HistGradientBoostingClassifier": 4,
    "KNeighborsClassifier": 5,
}


@dataclass(frozen=True)
class NullReport:
    """Random-score null distribution summary for mean forward-fold Average Precision."""

    null_draws: int
    null_seed: int
    fold_prevalences: tuple[float, ...]
    null_mean: float
    null_sd: float
    null_p95: float
    null_scores: tuple[float, ...]


def _normalize_val_bounds(
    folds: Sequence[Any],
) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    for f in folds:
        if hasattr(f, "val"):
            v0, v1 = f.val
            bounds.append((int(v0), int(v1)))
        elif (
            isinstance(f, tuple)
            and len(f) == 2
            and isinstance(f[0], (int, np.integer))
            and isinstance(f[1], (int, np.integer))
        ):
            bounds.append((int(f[0]), int(f[1])))
        elif isinstance(f, tuple) and len(f) == 2 and isinstance(f[1], tuple):
            v0, v1 = f[1]
            bounds.append((int(v0), int(v1)))
        else:
            raise ValueError(f"Unsupported fold bound specification: {f!r}")
    if not bounds:
        raise ValueError("At least one validation fold is required for Signal Gate G0.")
    return bounds


def null_distribution(
    y: ArrayLike,
    folds: Sequence[Any],
    draws: int = 300,
    seed: int = 2026,
) -> NullReport:
    """Compute random-score null distribution of mean forward-fold AP (pure, deterministic)."""
    if draws <= 0:
        raise ValueError(f"draws must be positive, got {draws}.")
    y_arr = np.asarray(y, dtype=np.int64)
    val_bounds = _normalize_val_bounds(folds)

    fold_targets = [y_arr[v0:v1] for v0, v1 in val_bounds]
    fold_prevs = tuple(float(np.mean(t)) for t in fold_targets)

    rng = np.random.default_rng(seed)
    null_means: list[float] = []
    for _ in range(draws):
        fold_aps = [average_precision(t, rng.random(len(t))) for t in fold_targets]
        null_means.append(float(np.mean(fold_aps)))

    arr = np.asarray(null_means, dtype=float)
    return NullReport(
        null_draws=draws,
        null_seed=seed,
        fold_prevalences=fold_prevs,
        null_mean=float(np.mean(arr)),
        null_sd=float(np.std(arr, ddof=0)),
        null_p95=float(np.quantile(arr, 0.95)),
        null_scores=tuple(float(x) for x in null_means),
    )


def verdict(candidate_mean_ap: float, null: NullReport) -> Verdict:
    """Return `SIGNAL` if `candidate_mean_ap > null.null_p95`, else `NO_DETECTABLE_SIGNAL`."""
    return "SIGNAL" if candidate_mean_ap > null.null_p95 else "NO_DETECTABLE_SIGNAL"


def tie_set(
    scores: Mapping[str, float],
    null_sd: float,
    margin: float = 1.0,
) -> list[str]:
    """Return candidates within `margin * null_sd` of the highest score."""
    if not scores:
        return []
    if null_sd < 0 or margin < 0:
        raise ValueError("null_sd and margin must be non-negative.")
    best = max(scores.values())
    threshold = best - (margin * null_sd) - 1e-12
    return [name for name, val in scores.items() if val >= threshold]


def select_shortlist(
    candidate_records: Sequence[Mapping[str, Any]],
    null: NullReport,
    *,
    tie_margin_in_null_sd: float = 1.0,
    max_shortlist: int = 2,
) -> dict[str, Any]:
    """Apply pre-registered Signal Gate G0 and noise-aware tie rule to select `<= 2` candidates."""
    comparable = [r for r in candidate_records if r.get("comparable", True)]
    if not comparable:
        raise ValueError("No comparable candidates provided for Signal Gate selection.")

    score_map = {str(r["name"]): float(r["mean_ap"]) for r in comparable}
    tied_names = tie_set(score_map, null.null_sd, margin=tie_margin_in_null_sd)
    tied_set = set(tied_names)

    verdicts = {str(r["name"]): verdict(float(r["mean_ap"]), null) for r in candidate_records}
    comparable_signal = any(verdicts[str(r["name"])] == "SIGNAL" for r in comparable)
    overall_verdict: Verdict = "SIGNAL" if comparable_signal else "NO_DETECTABLE_SIGNAL"

    def _tie_rank(rec: Mapping[str, Any]) -> tuple[int, float, float, float]:
        algo = str(rec.get("algorithm", rec["name"]))
        simplicity = DEFAULT_SIMPLICITY_ORDER.get(algo, 99)
        fit_sec = float(rec.get("fit_seconds", 0.0))
        spread = float(rec.get("score_spread", 0.0))
        mean_ap = float(rec["mean_ap"])
        return (simplicity, spread, fit_sec, -mean_ap)

    tied_records = [r for r in comparable if str(r["name"]) in tied_set]
    tied_sorted = sorted(tied_records, key=_tie_rank)
    simplest_tied = str(tied_sorted[0]["name"])

    # Shortlist up to 2 tunable/predictive candidates from the tied set (excluding Dummy if
    # predictive learners exist in the tied set, while preserving simplest_tied for G0 reporting).
    predictive_tied = [r for r in tied_sorted if str(r.get("algorithm", "")) != "DummyClassifier"]
    pool = predictive_tied if predictive_tied else tied_sorted
    shortlisted = [str(r["name"]) for r in pool[:max_shortlist]]

    return {
        "overall_verdict": overall_verdict,
        "ranking_claims_supported": comparable_signal,
        "ranking_claims_label": "supported" if comparable_signal else "unsupported",
        "verdicts": verdicts,
        "best_comparable_candidate": max(score_map, key=lambda k: score_map[k]),
        "best_comparable_mean_ap": max(score_map.values()),
        "tie_margin_in_null_sd": tie_margin_in_null_sd,
        "tie_set": tied_names,
        "simplest_tied_candidate": simplest_tied,
        "shortlisted_candidates": shortlisted,
    }
