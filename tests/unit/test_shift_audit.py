"""Unit tests for Phase 2 population shift audit, adversarial validation, and dev-only guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rankguard.config import BankMarketingConfig, load_bank_marketing_config
from rankguard.shift import (
    adversarial_auc,
    block_summary_table,
    generate_data_quality_report,
    run_phase2_audit_and_shift,
    vocab_coverage,
    window_table,
)
from rankguard.validation import FinalTestLockError


def _synthetic_block(n: int, *, month: str, contact: str, seed: int) -> pd.DataFrame:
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
            "contact": np.full(n, contact, dtype=object),
            "month": np.full(n, month, dtype=object),
            "day_of_week": rng.choice(["mon", "tue", "wed"], size=n),
            "pdays": np.full(n, 999, dtype=int),
            "previous": np.zeros(n, dtype=int),
            "poutcome": np.full(n, "nonexistent", dtype=object),
            "y": rng.choice(["no", "yes"], p=[0.9, 0.1], size=n),
        }
    )


@pytest.mark.req("SHIFT-003")
def test_shift_refuses_final_test_rows() -> None:
    cfg = load_bank_marketing_config()
    leaky_df = _synthetic_block(10, month="may", contact="telephone", seed=1)
    leaky_df.loc[leaky_df.index[-1], "record_id"] = cfg.splits.partitions.final_test[0]

    with pytest.raises(FinalTestLockError):
        generate_data_quality_report(leaky_df, cfg)
    with pytest.raises(FinalTestLockError):
        window_table(leaky_df, cfg)
    with pytest.raises(FinalTestLockError):
        block_summary_table(leaky_df, cfg)
    with pytest.raises(FinalTestLockError):
        vocab_coverage(leaky_df, cfg)
    with pytest.raises(FinalTestLockError):
        run_phase2_audit_and_shift(leaky_df, cfg)
    with pytest.raises(FinalTestLockError):
        adversarial_auc(leaky_df, leaky_df.iloc[:5], cfg)


@pytest.mark.req("SHIFT-002")
def test_adversarial_auc_shifted_vs_control() -> None:
    cfg = load_bank_marketing_config()
    a = _synthetic_block(120, month="may", contact="telephone", seed=10)
    b_shifted = _synthetic_block(120, month="apr", contact="cellular", seed=20)
    b_same = _synthetic_block(120, month="may", contact="telephone", seed=30)

    auc_shifted = adversarial_auc(a, b_shifted, cfg, feature_mode="A_full", seed=42)
    auc_control = adversarial_auc(a, b_same, cfg, feature_mode="A_full", seed=42)

    assert auc_shifted > 0.90
    assert 0.35 <= auc_control <= 0.65


@pytest.mark.req("FEAT-001", "FEAT-002", "SHIFT-001", "SHIFT-002")
def test_phase2_quality_windows_blocks_vocab_and_charts_synthetic(tmp_path: Path) -> None:
    """Fast-CI synthetic coverage of full shift audit + data quality + charts (S-15)."""
    cfg_dict = load_bank_marketing_config().model_dump()
    cfg_dict["dataset"]["expected_rows"] = 240
    cfg_dict["splits"]["partitions"] = {
        "train": [0, 140],
        "calibration": [140, 180],
        "policy_validation": [180, 220],
        "final_test": [220, 240],
    }
    cfg_dict["splits"]["forward_folds"] = [
        {"name": "fold_1", "train": [0, 60], "val": [60, 85]},
        {"name": "fold_2", "train": [0, 85], "val": [85, 110]},
        {"name": "fold_3", "train": [0, 110], "val": [110, 140]},
    ]
    small_cfg = BankMarketingConfig.model_validate(cfg_dict)

    rng = np.random.default_rng(123)
    n = 220
    months = np.array(["may"] * 140 + ["apr"] * 40 + ["mar"] * 40, dtype=object)
    contacts = np.array(["telephone"] * 140 + ["cellular"] * 80, dtype=object)
    df = pd.DataFrame(
        {
            "record_id": np.arange(n, dtype=np.int64),
            "age": rng.integers(18, 70, size=n),
            "job": rng.choice(["admin.", "blue-collar", "technician", "unknown"], size=n),
            "marital": rng.choice(["married", "single", "divorced"], size=n),
            "education": rng.choice(["university.degree", "high.school", "unknown"], size=n),
            "default": rng.choice(["no", "unknown"], size=n),
            "housing": rng.choice(["yes", "no"], size=n),
            "loan": rng.choice(["no", "yes"], size=n),
            "contact": contacts,
            "month": months,
            "day_of_week": rng.choice(["mon", "tue", "wed"], size=n),
            "duration": rng.integers(30, 500, size=n),
            "campaign": rng.integers(1, 5, size=n),
            "pdays": rng.choice([999, 5, 10], p=[0.85, 0.10, 0.05], size=n),
            "previous": rng.choice([0, 1], p=[0.80, 0.20], size=n),
            "poutcome": rng.choice(["nonexistent", "failure", "success"], size=n),
            "emp.var.rate": np.linspace(1.1, -1.8, n),
            "cons.price.idx": np.linspace(93.9, 92.8, n),
            "cons.conf.idx": np.linspace(-36.4, -46.2, n),
            "euribor3m": np.linspace(4.85, 1.30, n),
            "nr.employed": np.linspace(5191.0, 5099.0, n),
            "y": rng.choice(["no", "yes"], p=[0.85, 0.15], size=n),
        }
    )

    out = run_phase2_audit_and_shift(
        df,
        small_cfg,
        quality_report_path=tmp_path / "dq.json",
        shift_audit_path=tmp_path / "shift.json",
        figures_dir=tmp_path / "figs",
    )
    assert (tmp_path / "dq.json").is_file()
    assert (tmp_path / "shift.json").is_file()
    assert len(out["charts_generated"]) >= 8
    assert len(out["blocks"]) == 3
