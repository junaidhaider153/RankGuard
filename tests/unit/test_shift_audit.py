"""Unit tests for Phase 2 population shift audit, adversarial validation, and dev-only guard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rankguard.config import load_bank_marketing_config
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
