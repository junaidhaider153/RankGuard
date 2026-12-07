"""Unit tests for checkpointed runner, failure/timeout logging, KNN cap, and dev guard."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from rankguard.config import BankMarketingConfig, get_repo_root, load_bank_marketing_config
from rankguard.features import build_sparse_pipeline
from rankguard.train import (
    ExperimentSpec,
    compute_capacity_and_learning_curves,
    run_forward_fold_experiment,
    run_phase3_baselines_and_signal_gate,
)
from rankguard.validation import FinalTestLockError


class _SlowDummyEstimator(BaseEstimator, ClassifierMixin):  # type: ignore[misc]
    """Slow mock estimator for testing per-fit wall-clock timeout handling."""

    def __init__(self, delay_seconds: float = 0.4) -> None:
        self.delay_seconds = delay_seconds

    def fit(self, X: Any, y: Any) -> _SlowDummyEstimator:
        time.sleep(self.delay_seconds)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray[Any, np.dtype[np.float64]]:
        n = len(X)
        return np.column_stack([np.full(n, 0.9), np.full(n, 0.1)])


def _small_config(tmp_path: Path) -> BankMarketingConfig:
    raw = yaml.safe_load(
        (get_repo_root() / "configs" / "bank_marketing.yaml").read_text(encoding="utf-8")
    )
    raw["dataset"]["expected_rows"] = 180
    raw["splits"]["partitions"] = {
        "train": [0, 120],
        "calibration": [120, 140],
        "policy_validation": [140, 160],
        "final_test": [160, 180],
    }
    raw["splits"]["forward_folds"] = [
        {"name": "fold_1", "train": [0, 60], "val": [60, 80]},
        {"name": "fold_2", "train": [0, 80], "val": [80, 100]},
        {"name": "fold_3", "train": [0, 100], "val": [100, 120]},
    ]
    path = tmp_path / "small_bank.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_bank_marketing_config(path)


def _synthetic_train_df(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "record_id": np.arange(n, dtype=np.int64),
            "age": rng.integers(20, 60, size=n),
            "job": rng.choice(["admin.", "blue-collar", "technician"], size=n),
            "marital": rng.choice(["married", "single"], size=n),
            "education": rng.choice(["university.degree", "high.school"], size=n),
            "default": rng.choice(["no", "unknown"], size=n),
            "housing": rng.choice(["yes", "no"], size=n),
            "loan": rng.choice(["no", "yes"], size=n),
            "contact": rng.choice(["telephone", "cellular"], size=n),
            "month": rng.choice(["may", "jun", "jul"], size=n),
            "day_of_week": rng.choice(["mon", "tue", "wed"], size=n),
            "pdays": np.full(n, 999, dtype=int),
            "previous": np.zeros(n, dtype=int),
            "poutcome": np.full(n, "nonexistent", dtype=object),
            "y": rng.choice(["no", "yes"], p=[0.85, 0.15], size=n),
        }
    )


@pytest.mark.req("MODEL-003")
def test_checkpoint_resume_and_hash_invalidation(tmp_path: Path) -> None:
    cfg = _small_config(tmp_path)
    df = _synthetic_train_df(120)
    exp_csv = tmp_path / "experiments.csv"

    call_count = 0

    def factory() -> Pipeline:
        nonlocal call_count
        call_count += 1
        return build_sparse_pipeline(cfg, DummyClassifier(strategy="prior"), variant="A_no_regime")

    spec = ExperimentSpec(
        name="DummyTest",
        feature_set="set_a:A_no_regime",
        variant="A_no_regime",
        preprocessing_config={"variant": "A_no_regime"},
        algorithm="DummyClassifier",
        hyperparameters={"strategy": "prior"},
        pipeline_factory=factory,
    )

    first = run_forward_fold_experiment(
        df,
        spec,
        cfg,
        experiments_csv_path=exp_csv,
        code_hash="code_v1",
        config_hash="cfg_v1",
        split_hash="split_v1",
    )
    assert not first["resumed_from_checkpoint"]
    assert call_count == 3

    # Matching hashes -> resumes without calling factory
    second = run_forward_fold_experiment(
        df,
        spec,
        cfg,
        experiments_csv_path=exp_csv,
        code_hash="code_v1",
        config_hash="cfg_v1",
        split_hash="split_v1",
    )
    assert second["resumed_from_checkpoint"]
    assert second["run_id"] == first["run_id"]
    assert call_count == 3

    # Changed code_hash -> invalidates checkpoint and re-fits
    third = run_forward_fold_experiment(
        df,
        spec,
        cfg,
        experiments_csv_path=exp_csv,
        code_hash="code_v2",
        config_hash="cfg_v1",
        split_hash="split_v1",
    )
    assert not third["resumed_from_checkpoint"]
    assert third["run_id"] != first["run_id"]
    assert call_count == 6


@pytest.mark.req("MODEL-002", "MODEL-006")
def test_failure_and_timeout_logged_to_experiments_csv(tmp_path: Path) -> None:
    cfg = _small_config(tmp_path)
    df = _synthetic_train_df(120)
    exp_csv = tmp_path / "experiments.csv"

    bad_spec = ExperimentSpec(
        name="InvalidC",
        feature_set="set_a:A_no_regime",
        variant="A_no_regime",
        preprocessing_config={"variant": "A_no_regime"},
        algorithm="LogisticRegression",
        hyperparameters={"C": -1.0},
        pipeline_factory=lambda: build_sparse_pipeline(
            cfg, LogisticRegression(C=-1.0), variant="A_no_regime"
        ),
    )
    bad_res = run_forward_fold_experiment(
        df, bad_spec, cfg, experiments_csv_path=exp_csv, use_checkpoint=False
    )
    assert bad_res["status"] == "failed"

    slow_spec = ExperimentSpec(
        name="SlowTimeout",
        feature_set="set_a:A_no_regime",
        variant="A_no_regime",
        preprocessing_config={"variant": "A_no_regime"},
        algorithm="SlowMock",
        hyperparameters={"delay": 0.4},
        pipeline_factory=lambda: build_sparse_pipeline(
            cfg, _SlowDummyEstimator(0.4), variant="A_no_regime"
        ),
    )
    slow_res = run_forward_fold_experiment(
        df,
        slow_spec,
        cfg,
        experiments_csv_path=exp_csv,
        timeout_seconds=0.05,
        use_checkpoint=False,
    )
    assert slow_res["status"] == "failed"
    assert "TimeoutError" in slow_res["warnings"]

    rows = list(csv.DictReader(exp_csv.open("r", encoding="utf-8")))
    assert len(rows) == 2
    assert all(r["status"] == "failed" and r["provenance"] == "live_git" for r in rows)


def test_train_refuses_final_test_rows(tmp_path: Path) -> None:
    cfg = _small_config(tmp_path)
    leaky_df = _synthetic_train_df(120)
    leaky_df.loc[leaky_df.index[-1], "record_id"] = cfg.splits.partitions.final_test[0]

    dummy_spec = ExperimentSpec(
        name="Dummy",
        feature_set="set_a:A_no_regime",
        variant="A_no_regime",
        preprocessing_config={},
        algorithm="DummyClassifier",
        hyperparameters={},
        pipeline_factory=lambda: build_sparse_pipeline(
            cfg, DummyClassifier(strategy="prior"), variant="A_no_regime"
        ),
    )
    with pytest.raises(FinalTestLockError):
        run_forward_fold_experiment(
            leaky_df, dummy_spec, cfg, experiments_csv_path=tmp_path / "e.csv"
        )
    with pytest.raises(FinalTestLockError):
        compute_capacity_and_learning_curves(leaky_df, cfg, figures_dir=tmp_path)
    with pytest.raises(FinalTestLockError):
        run_phase3_baselines_and_signal_gate(
            leaky_df,
            cfg,
            experiments_csv_path=tmp_path / "e.csv",
            report_path=tmp_path / "r.json",
            figures_dir=tmp_path,
        )


@pytest.mark.req("MODEL-001", "MODEL-004")
def test_p18_forward_fold_models_and_capacity_learning_curves(tmp_path: Path) -> None:
    """P1-8 / MODEL-001 & MODEL-004: Behavioral tests for fold learners and curves."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.tree import DecisionTreeClassifier

    from rankguard.features import build_hgb_pipeline

    cfg = _small_config(tmp_path)
    df = _synthetic_train_df(120)
    # Fold 1 train [0, 50) all pdays=999 -> tests all-NaN pdays_clean imputation cleanly
    df.loc[:49, "pdays"] = 999
    exp_csv = tmp_path / "p18_experiments.csv"

    for name, algo, factory in (
        (
            "Dummy",
            "DummyClassifier",
            lambda: build_sparse_pipeline(
                cfg, DummyClassifier(strategy="prior"), variant="A_no_regime"
            ),
        ),
        (
            "LogReg",
            "LogisticRegression",
            lambda: build_sparse_pipeline(
                cfg, LogisticRegression(C=0.1, max_iter=200), variant="A_no_regime"
            ),
        ),
        (
            "Tree",
            "DecisionTreeClassifier",
            lambda: build_sparse_pipeline(
                cfg,
                DecisionTreeClassifier(max_depth=4, random_state=42),
                variant="A_no_regime",
                scale_numeric=False,
            ),
        ),
        (
            "HGB",
            "HistGradientBoostingClassifier",
            lambda: build_hgb_pipeline(
                cfg,
                HistGradientBoostingClassifier(max_iter=20, random_state=42),
                variant="A_no_regime",
            ),
        ),
    ):
        spec = ExperimentSpec(
            name=name,
            feature_set="set_a:A_no_regime",
            variant="A_no_regime",
            preprocessing_config={"variant": "A_no_regime"},
            algorithm=algo,
            hyperparameters={},
            pipeline_factory=factory,
        )
        res = run_forward_fold_experiment(
            df, spec, cfg, experiments_csv_path=exp_csv, use_checkpoint=False
        )
        assert res["status"] == "completed", res
        assert len(res["fold_aps"]) == 3 and 0.0 <= float(res["mean_ap"]) <= 1.0

    curves = compute_capacity_and_learning_curves(
        df,
        cfg,
        figures_dir=tmp_path / "figs",
        tree_depths=[2, 6],
        c_values=[0.1, 1.0],
        prefixes=[30, 60],
    )
    assert len(curves["tree_depth_curve"]) == 2
    assert len(curves["logreg_c_curve"]) == 2
    assert len(curves["prefix_learning_curve"]) == 2
    assert (tmp_path / "figs" / "10_capacity_curve.png").is_file()
    assert (tmp_path / "figs" / "11_learning_curve_confounded.png").is_file()
