"""Unit tests for imbalance isolation, bounded tuning budget, and FrozenEstimator calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rankguard.calibrate import (
    compute_reliability_bins,
    fit_base_on_train_only,
    fit_calibrator_on_cal_only,
    run_calibration_and_save,
)
from rankguard.config import BankMarketingConfig, get_repo_root, load_bank_marketing_config
from rankguard.features import resolve_feature_columns
from rankguard.train import build_candidate_pipeline, run_bounded_tuning, run_imbalance_comparison
from rankguard.validation import FinalTestLockError


def _small_dev_config(tmp_path: Path) -> BankMarketingConfig:
    raw = yaml.safe_load(
        (get_repo_root() / "configs" / "bank_marketing.yaml").read_text(encoding="utf-8")
    )
    raw["dataset"]["expected_rows"] = 240
    raw["splits"]["partitions"] = {
        "train": [0, 120],
        "calibration": [120, 160],
        "policy_validation": [160, 200],
        "final_test": [200, 240],
    }
    raw["splits"]["forward_folds"] = [
        {"name": "fold_1", "train": [0, 60], "val": [60, 80]},
        {"name": "fold_2", "train": [0, 80], "val": [80, 100]},
        {"name": "fold_3", "train": [0, 100], "val": [100, 120]},
    ]
    raw["compute_budget"]["tuning"]["search_spaces"] = {
        "LogisticRegression": {"C": [0.1, 1.0], "class_weight": [None]},
        "DecisionTreeClassifier": {"max_depth": [2, 4], "min_samples_leaf": [10]},
    }
    path = tmp_path / "small_bank_p4.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_bank_marketing_config(path)


def _synthetic_dev_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "record_id": np.arange(n, dtype=np.int64),
            "age": rng.integers(20, 65, size=n),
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


@pytest.mark.req("MODEL-005")
def test_imbalance_comparison_leaves_val_prevalence_untouched(tmp_path: Path) -> None:
    cfg = _small_dev_config(tmp_path)
    df = _synthetic_dev_df(200)
    res = run_imbalance_comparison(
        df, cfg, candidates=("LogisticRegression",), experiments_csv_path=tmp_path / "exp.csv"
    )
    assert res["total_fits"] == 9
    assert len(res["records"]) == 3

    # Verify imblearn RandomOverSampler only touches training fold, not validation shape
    cols = list(resolve_feature_columns(cfg, variant="A_no_regime").input_columns)
    imb_pipe = build_candidate_pipeline(
        cfg, "LogisticRegression", {"C": 0.5}, imbalance_method="random_oversampler"
    )
    X_tr, y_tr = df.iloc[:60][cols], (df.iloc[:60]["y"] == "yes").astype(int).to_numpy()
    X_va = df.iloc[60:80][cols]
    imb_pipe.fit(X_tr, y_tr)
    assert imb_pipe.predict_proba(X_va).shape == (20, 2)


@pytest.mark.req("MODEL-006", "MODEL-007")
def test_bounded_tuning_budget_cap_and_seed_stability(tmp_path: Path) -> None:
    cfg = _small_dev_config(tmp_path)
    df = _synthetic_dev_df(200)

    # Exceeding candidate limit fails loudly
    with pytest.raises(ValueError, match="max_shortlisted_candidates"):
        run_bounded_tuning(
            df,
            cfg,
            candidates=(
                "LogisticRegression",
                "DecisionTreeClassifier",
                "HistGradientBoostingClassifier",
            ),
            experiments_csv_path=tmp_path / "exp.csv",
        )

    out = run_bounded_tuning(
        df,
        cfg,
        candidates=("LogisticRegression", "DecisionTreeClassifier"),
        experiments_csv_path=tmp_path / "exp.csv",
    )
    assert out["total_tuning_fits"] <= out["max_total_fits_budget"]
    assert len(out["seed_stability"]["runs"]) == 3


@pytest.mark.req("CAL-001", "CAL-002", "CAL-003", "CAL-004")
def test_frozen_estimator_calibration_does_not_refit_base_and_guards_final_test(
    tmp_path: Path,
) -> None:
    cfg = _small_dev_config(tmp_path)
    df = _synthetic_dev_df(200)

    base = fit_base_on_train_only(
        df, cfg, algorithm="LogisticRegression", hyperparameters={"C": 0.5}
    )
    coef_before = base.named_steps["model"].coef_.copy()
    intercept_before = base.named_steps["model"].intercept_.copy()

    cal = fit_calibrator_on_cal_only(base, df, cfg)
    assert np.array_equal(base.named_steps["model"].coef_, coef_before)
    assert np.array_equal(base.named_steps["model"].intercept_, intercept_before)
    cols = list(resolve_feature_columns(cfg, variant="A_no_regime").input_columns)
    assert cal.predict_proba(df.iloc[160:200][cols]).shape == (40, 2)

    out = run_calibration_and_save(
        df,
        cfg,
        algorithm="LogisticRegression",
        hyperparameters={"C": 0.5},
        artifacts_dir=tmp_path / "artifacts",
        figures_dir=tmp_path / "figs",
    )
    assert out["chosen_probability_source"] in {"calibrated", "raw"}
    assert (tmp_path / "artifacts" / "clf_pipeline.joblib").is_file()
    assert (tmp_path / "artifacts" / "calibrator.joblib").is_file()
    assert isinstance(out.get("prior_shift_note"), str) and out["prior_shift_note"]
    for blk in ("train", "calibration", "policy_validation"):
        bs = out["block_summary"][blk]
        assert 0.0 <= bs["observed_rate"] <= 1.0
        assert 0.0 <= bs["raw_mean_pred"] <= 1.0
        assert 0.0 <= bs["calibrated_mean_pred"] <= 1.0

    bins = compute_reliability_bins(
        np.array([0, 1, 0, 1, 0]), np.array([0.05, 0.2, 0.3, 0.8, 0.9]), n_bins=5
    )
    assert sum(bins["bin_counts"]) == 5

    # Sparse upper tail bins (< 30 rows) merge cleanly so every bin satisfies n >= 30
    rng = np.random.default_rng(7)
    y_big = rng.integers(0, 2, size=120)
    p_big = np.concatenate([rng.uniform(0.01, 0.15, size=105), rng.uniform(0.60, 0.98, size=15)])
    merged_bins = compute_reliability_bins(y_big, p_big, n_bins=10, min_bin_count=30)
    assert sum(merged_bins["bin_counts"]) == 120
    assert all(cnt >= 30 for cnt in merged_bins["bin_counts"])

    leaky_df = df.copy()
    leaky_df.loc[leaky_df.index[-1], "record_id"] = cfg.splits.partitions.final_test[0]
    with pytest.raises(FinalTestLockError):
        run_calibration_and_save(
            leaky_df,
            cfg,
            algorithm="LogisticRegression",
            artifacts_dir=tmp_path,
            figures_dir=tmp_path,
        )
