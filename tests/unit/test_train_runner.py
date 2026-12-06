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
    assert all(r["status"] == "failed" for r in rows)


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
