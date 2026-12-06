"""Unit tests for Phase 5 Lab A (regression) and Lab B (unsupervised)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from rankguard.config import BankMarketingConfig, get_repo_root, load_bank_marketing_config
from rankguard.regression import (
    apply_bias_handling,
    build_regression_candidate,
    compute_handling_minutes,
    compute_regression_metrics,
    run_regression_lab,
)
from rankguard.unsupervised import (
    CLUSTER_CUSTOMER_HISTORY_COLS,
    make_seeded_synthetic_corruptions,
    run_unsupervised_lab,
    score_anomalies,
)
from rankguard.validation import FeatureContractError, FinalTestLockError


def _small_lab_config(tmp_path: Path) -> BankMarketingConfig:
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
    raw["unsupervised"]["silhouette_max_sample"] = 80
    path = tmp_path / "small_bank_p5.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_bank_marketing_config(path)


def _synthetic_lab_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "record_id": np.arange(n, dtype=np.int64),
            "age": rng.integers(20, 62, size=n),
            "job": rng.choice(["admin.", "blue-collar", "technician", "services"], size=n),
            "marital": rng.choice(["married", "single", "divorced"], size=n),
            "education": rng.choice(["university.degree", "high.school", "unknown"], size=n),
            "default": rng.choice(["no", "unknown"], size=n),
            "housing": rng.choice(["yes", "no"], size=n),
            "loan": rng.choice(["no", "yes"], size=n),
            "contact": rng.choice(["telephone", "cellular"], size=n),
            "month": rng.choice(["may", "jun", "jul"], size=n),
            "day_of_week": rng.choice(["mon", "tue", "wed"], size=n),
            "duration": rng.integers(10, 600, size=n),
            "pdays": np.full(n, 999, dtype=int),
            "previous": np.zeros(n, dtype=int),
            "poutcome": np.full(n, "nonexistent", dtype=object),
            "y": rng.choice(["no", "yes"], p=[0.88, 0.12], size=n),
        }
    )


@pytest.mark.req("REG-003", "REG-005")
def test_handling_minutes_and_negative_clipping() -> None:
    # (max(10,0)+30 + max(0,0)+30 + max(-25,0)+30) / 60 = 100 / 60
    assert compute_handling_minutes(
        [10.0, 0.0, -25.0], fixed_handling_seconds=30.0
    ) == pytest.approx(100.0 / 60.0)

    m = compute_regression_metrics([100.0, 200.0, 50.0], [-20.0, 180.0, 70.0])
    assert m["negative_predictions_clipped"] == 1
    assert m["predicted_total_seconds"] == pytest.approx(250.0)
    assert m["total_workload_bias_seconds"] == pytest.approx(-100.0)

    scaled = apply_bias_handling(
        [-5.0, 100.0], method="scale_factor_fit_on_train_residuals", scale_factor=1.5
    )
    assert scaled.tolist() == pytest.approx([0.0, 150.0])


@pytest.mark.req("REG-001", "REG-002", "REG-004")
def test_regression_excludes_y_and_runs_lab_a(tmp_path: Path) -> None:
    cfg = _small_lab_config(tmp_path)
    df = _synthetic_lab_df(200)

    ridge_pipe = build_regression_candidate(cfg, "ridge")
    with pytest.raises(FeatureContractError):
        ridge_pipe.fit(df[["age", "pdays", "y"]], df["duration"].to_numpy(dtype=float))

    out = run_regression_lab(
        df,
        cfg,
        artifacts_dir=tmp_path / "artifacts",
        figures_dir=tmp_path / "figs",
    )
    assert out["calibration_block_used"] is False
    assert len(out["candidates"]) == 6
    assert out["chosen_bias_handling"] in {
        "none",
        "scale_factor_fit_on_train_residuals",
        "duan_smearing",
    }
    assert (
        out["bias_handling_selection_provenance"] == "selected_on_policy_validation_not_validated"
    )
    assert "selected on policy_validation" in out["bias_selection_caveat"]
    assert out["bias_handling_selection_provenance"] == "selected_on_policy_validation_not_validated"
    assert "selected on policy_validation" in out["bias_selection_caveat"]
    assert (tmp_path / "artifacts" / "reg_pipeline.joblib").is_file()
    assert (tmp_path / "artifacts" / "reg_metadata.json").is_file()

    leaky = df.copy()
    leaky.loc[leaky.index[-1], "record_id"] = cfg.splits.partitions.final_test[0]
    with pytest.raises(FinalTestLockError):
        run_regression_lab(leaky, cfg, artifacts_dir=tmp_path, figures_dir=tmp_path)


@pytest.mark.req("UNS-001", "UNS-002", "UNS-003")
def test_unsupervised_lab_constraints_and_non_blocking_anomalies(tmp_path: Path) -> None:
    cfg = _small_lab_config(tmp_path)
    df = _synthetic_lab_df(200)

    for forbidden in ("contact", "month", "day_of_week", "y", "duration", "record_id", "campaign"):
        assert forbidden not in CLUSTER_CUSTOMER_HISTORY_COLS

    out = run_unsupervised_lab(
        df,
        cfg,
        artifacts_dir=tmp_path / "artifacts",
        figures_dir=tmp_path / "figs",
    )
    assert out["clustering"]["y_used_to_choose_k"] is False
    assert out["clustering"]["k_sweep"][0]["silhouette_rows"] <= 80
    assert len(out["clustering"]["stability_3_seeds"]["seeds"]) == 3
    assert "supervised_ablation" in out["dimensionality_reduction"]
    assert out["anomaly_detection"]["y_or_duration_used"] is False

    bundle = joblib.load(tmp_path / "artifacts" / "anomaly_detector.joblib")
    corrupt = make_seeded_synthetic_corruptions(df.iloc[:40], n_corrupt=20, seed=42)
    scored = score_anomalies(corrupt, bundle)
    assert scored["rows_scored"] == 20
    assert scored["rows_deleted"] == 0
    assert scored["flagged_count"] > 0

    leaky = df.copy()
    leaky.loc[leaky.index[-1], "record_id"] = cfg.splits.partitions.final_test[0]
    with pytest.raises(FinalTestLockError):
        run_unsupervised_lab(leaky, cfg, artifacts_dir=tmp_path, figures_dir=tmp_path)
