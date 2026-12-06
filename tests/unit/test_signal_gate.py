"""Unit tests for Signal Gate G0 (signal.py) and classification metrics (evaluate.py)."""

from __future__ import annotations

import numpy as np
import pytest

from rankguard.evaluate import (
    average_precision,
    binary_target,
    classification_metrics,
    paired_fold_differences,
)
from rankguard.signal import null_distribution, select_shortlist, tie_set, verdict


def test_binary_target_positive_class_yes() -> None:
    arr = binary_target(["no", "yes", "no", "yes"])
    assert arr.tolist() == [0, 1, 0, 1]
    with pytest.raises(ValueError, match="String target labels"):
        binary_target(["no", "maybe"])


def test_classification_metrics_and_paired_diffs() -> None:
    y = np.array([1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.1])
    metrics = classification_metrics(y, p)
    assert metrics["prevalence"] == pytest.approx(0.4)
    assert metrics["n_positives"] == 2
    assert metrics["average_precision"] == pytest.approx(average_precision(y, p))

    pair = paired_fold_differences([0.06, 0.07, 0.05], [0.05, 0.06, 0.06])
    assert pair["fold_diffs"] == pytest.approx([0.01, 0.01, -0.01])
    assert pair["a_wins"] == 2
    assert pair["b_wins"] == 1


@pytest.mark.req("SIG-001")
def test_null_distribution_reproducible_seed_2026() -> None:
    rng = np.random.default_rng(7)
    y = rng.choice([0, 1], size=300, p=[0.94, 0.06])
    folds = [((0, 100), (100, 160)), ((0, 160), (160, 230)), ((0, 230), (230, 300))]

    rep_a = null_distribution(y, folds, draws=300, seed=2026)
    rep_b = null_distribution(y, folds, draws=300, seed=2026)

    assert rep_a.null_draws == 300
    assert rep_a.null_seed == 2026
    assert rep_a.null_mean == pytest.approx(rep_b.null_mean, abs=1e-12)
    assert rep_a.null_sd == pytest.approx(rep_b.null_sd, abs=1e-12)
    assert rep_a.null_p95 == pytest.approx(rep_b.null_p95, abs=1e-12)
    assert rep_a.null_scores == rep_b.null_scores


@pytest.mark.req("SIG-001", "SIG-002")
def test_verdict_and_tie_set_logic() -> None:
    rng = np.random.default_rng(11)
    y = rng.choice([0, 1], size=200, p=[0.9, 0.1])
    rep = null_distribution(y, [(50, 100), (100, 150), (150, 200)], draws=50, seed=2026)

    assert verdict(rep.null_p95, rep) == "NO_DETECTABLE_SIGNAL"
    assert verdict(rep.null_p95 + 1e-4, rep) == "SIGNAL"

    tied = tie_set(
        {"LogReg": 0.0610, "HGB": 0.0605, "Dummy": 0.0589, "WeakTree": 0.0520},
        null_sd=0.0022,
        margin=1.0,
    )
    assert set(tied) == {"LogReg", "HGB", "Dummy"}
    assert "WeakTree" not in tied


@pytest.mark.req("MODEL-007", "SIG-002", "SIG-003")
def test_select_shortlist_no_signal_and_excludes_non_comparable() -> None:
    y = np.tile([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], 20)
    rep = null_distribution(y, [(50, 100), (100, 150), (150, 200)], draws=50, seed=2026)

    records = [
        {
            "name": "Dummy",
            "algorithm": "DummyClassifier",
            "mean_ap": rep.null_mean,
            "score_spread": 0.002,
            "fit_seconds": 0.01,
            "comparable": True,
        },
        {
            "name": "LogReg",
            "algorithm": "LogisticRegression",
            "mean_ap": rep.null_mean + 0.5 * rep.null_sd,
            "score_spread": 0.003,
            "fit_seconds": 0.5,
            "comparable": True,
        },
        {
            "name": "HGB",
            "algorithm": "HistGradientBoostingClassifier",
            "mean_ap": rep.null_mean + 0.4 * rep.null_sd,
            "score_spread": 0.004,
            "fit_seconds": 1.2,
            "comparable": True,
        },
        {
            "name": "KNN_sub",
            "algorithm": "KNeighborsClassifier",
            "mean_ap": 0.99,
            "score_spread": 0.001,
            "fit_seconds": 0.1,
            "comparable": False,
        },
    ]
    decision = select_shortlist(records, rep, tie_margin_in_null_sd=1.0, max_shortlist=2)
    assert decision["overall_verdict"] == "NO_DETECTABLE_SIGNAL"
    assert decision["ranking_claims_label"] == "unsupported"
    assert decision["simplest_tied_candidate"] == "Dummy"
    assert "KNN_sub" not in decision["shortlisted_candidates"]
    assert len(decision["shortlisted_candidates"]) <= 2
    assert decision["shortlisted_candidates"] == ["LogReg", "HGB"]
