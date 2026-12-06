"""Hand-checked policy, ranking tie-break, edge-case, and sensitivity unit tests."""

from __future__ import annotations

import numpy as np
import pytest

from rankguard.policy import (
    call_none_baseline,
    compute_ev_breakeven_sensitivity,
    evaluate_batched_policy_validation,
    evaluate_policy_metrics,
    evaluate_policy_on_policy_validation,
    random_baseline,
    run_sensitivity_grid,
    select_batch,
)


def _selected_mask_in_input_order(
    record_ids: list[int],
    queue_ids: list[int],
    queue_selected: list[bool],
) -> list[bool]:
    sel_map = dict(zip(queue_ids, queue_selected, strict=True))
    return [sel_map[rid] for rid in record_ids]


@pytest.mark.req("POL-001", "POL-004")
def test_hand_checked_five_row_example() -> None:
    # TRD §8 Group 3 & python-quality.md hand check:
    # y=[1,0,1,0,0], p=[0.9,0.8,0.7,0.3,0.1], 40% cap -> K=2, TP=1, prec=0.5, rec=0.5, lift=1.25
    record_ids = [10, 11, 12, 13, 14]
    y = np.array([1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.1])

    sel = select_batch(record_ids, p, rule="expected_value_capped", capacity_fraction=0.40)
    assert sel.capacity_limit == 2
    assert sel.selected_count == 2
    assert sel.binding_constraint == "capacity"

    mask = _selected_mask_in_input_order(
        record_ids, sel.queue["record_id"].tolist(), sel.queue["selected"].tolist()
    )
    metrics = evaluate_policy_metrics(
        y, p, mask, value_per_positive=100.0, cost_per_selected_call=5.0
    )
    assert metrics["selected_count"] == 2
    assert metrics["true_positives"] == 1
    assert metrics["precision_at_capacity"] == pytest.approx(0.5)
    assert metrics["recall_at_capacity"] == pytest.approx(0.5)
    assert metrics["lift_at_capacity"] == pytest.approx(1.25)
    assert metrics["offline_value"] == pytest.approx(90.0)


@pytest.mark.req("POL-002", "POL-004")
def test_edge_cases_p0_k0_small_batch_empty_and_duplicates() -> None:
    # P = 0 -> recall & lift are None
    y_zero = np.array([0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.1])
    sel = select_batch([0, 1, 2, 3, 4], p, capacity_fraction=0.20)
    mask = _selected_mask_in_input_order(
        [0, 1, 2, 3, 4], sel.queue["record_id"].tolist(), sel.queue["selected"].tolist()
    )
    m_p0 = evaluate_policy_metrics(y_zero, p, mask)
    assert m_p0["selected_count"] == 1
    assert m_p0["precision_at_capacity"] == pytest.approx(0.0)
    assert m_p0["recall_at_capacity"] is None
    assert m_p0["lift_at_capacity"] is None
    assert m_p0["offline_value"] == pytest.approx(-5.0)

    # K = 0 (fixed threshold 0.95 selects none; EV-capped with all p < 0.05 selects none)
    y = np.array([1, 0, 0, 0, 0])
    sel_k0 = select_batch([0, 1, 2, 3, 4], np.full(5, 0.02), rule="expected_value_capped")
    assert sel_k0.selected_count == 0
    assert sel_k0.binding_constraint == "expected_value"
    m_k0 = evaluate_policy_metrics(y, np.full(5, 0.02), [False] * 5)
    assert m_k0["precision_at_capacity"] is None
    assert m_k0["lift_at_capacity"] is None
    assert m_k0["recall_at_capacity"] == pytest.approx(0.0)
    assert m_k0["offline_value"] == pytest.approx(0.0)

    # N < 5 -> capacity=0 and small_batch_floor_zero warning
    sel_small = select_batch([1, 2, 3, 4], [0.9, 0.8, 0.7, 0.6], capacity_fraction=0.20)
    assert sel_small.capacity_limit == 0
    assert sel_small.selected_count == 0
    assert "small_batch_floor_zero" in sel_small.warnings
    assert sel_small.binding_constraint == "small_batch_zero_capacity"

    # Empty / all-invalid valid subset (N = 0)
    sel_empty = select_batch([], [])
    assert sel_empty.total_valid == 0
    assert sel_empty.selected_count == 0
    assert sel_empty.binding_constraint == "empty_batch"

    # Duplicate record_id rejected
    with pytest.raises(ValueError, match="duplicate_record_id"):
        select_batch([5, 5, 6, 7, 8], [0.5, 0.4, 0.3, 0.2, 0.1])


@pytest.mark.req("POL-003")
def test_deterministic_tie_breaking_by_ascending_record_id() -> None:
    # Input intentionally unsorted by record_id with identical probabilities
    record_ids = [50, 10, 30, 20, 40]
    probs = [0.6, 0.6, 0.6, 0.6, 0.6]
    sel = select_batch(record_ids, probs, capacity_fraction=0.40)
    assert sel.queue["record_id"].tolist() == [10, 20, 30, 40, 50]
    selected_ids = sel.queue.loc[sel.queue["selected"], "record_id"].tolist()
    assert selected_ids == [10, 20]


@pytest.mark.req("POL-001", "POL-005", "POL-006")
def test_policy_rules_baselines_and_sensitivity_grid() -> None:
    record_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.60, 0.20, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.03, 0.01])

    fixed = select_batch(record_ids, p, rule="fixed_threshold", fixed_threshold=0.50)
    assert fixed.selected_count == 1
    cap_only = select_batch(record_ids, p, rule="capacity_only", capacity_fraction=0.20)
    assert cap_only.selected_count == 2
    ev_cap = select_batch(record_ids, p, rule="expected_value_capped", capacity_fraction=0.20)
    assert ev_cap.selected_count == 2
    assert ev_cap.share_above_breakeven == pytest.approx(0.8)
    assert ev_cap.binding_constraint == "capacity"

    rand = random_baseline(y, capacity_fraction=0.20)
    none_b = call_none_baseline(y)
    assert rand["lift_at_capacity"] == pytest.approx(1.0)
    assert none_b["offline_value"] == pytest.approx(0.0)

    grid = run_sensitivity_grid(
        record_ids, y, p, call_costs=(2.0, 5.0, 10.0), capacities=(0.10, 0.20, 0.30)
    )
    assert len(grid) == 9


def test_batched_policy_evaluation_and_ev_breakeven_sensitivity() -> None:
    record_ids = np.arange(1, 26, dtype=np.int64)
    y = np.array(([1, 0, 0, 0, 0] * 5), dtype=np.int64)
    probs = np.linspace(0.30, 0.04, 25)

    batched = evaluate_batched_policy_validation(
        record_ids,
        y,
        probs,
        batch_size=10,
        capacity_fraction=0.20,
        value_per_positive=100.0,
        cost_per_selected_call=5.0,
    )
    assert batched["n_batches"] == 3
    assert [c["n_rows"] for c in batched["chunks"]] == [10, 10, 5]
    assert batched["total_selected"] == 2 + 2 + 1
    assert batched["lift_summary"]["mean"] is not None

    sens = compute_ev_breakeven_sensitivity(
        record_ids,
        y,
        probs,
        breakeven_thresholds=(0.02, 0.05, 0.25, 0.28, 0.50),
        capacity_fraction=0.20,
        value_per_positive=100.0,
    )
    assert sens["first_ev_binding_breakeven_probability"] == pytest.approx(0.28)
    by_p = {r["breakeven_probability"]: r for r in sens["curve"]}
    assert by_p[0.05]["binding_constraint"] == "capacity"
    assert by_p[0.25]["binding_constraint"] == "tied"
    assert by_p[0.28]["binding_constraint"] == "expected_value"
    assert by_p[0.50]["binding_constraint"] == "expected_value"
    assert by_p[0.50]["selected_count"] == 0


@pytest.mark.req("POL-001", "POL-005", "POL-006", "POL-007")
def test_evaluate_policy_on_policy_validation_synthetic(tmp_path) -> None:
    """Fast-CI synthetic coverage of full policy validation report + Chart 13/14 (S-15)."""
    import pandas as pd

    from rankguard.config import BankMarketingConfig, load_configs

    b_cfg, p_cfg = load_configs()
    cfg_dict = b_cfg.model_dump()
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

    rng = np.random.default_rng(77)
    dev_df = pd.DataFrame(
        {
            "record_id": np.arange(220, dtype=np.int64),
            "y": rng.choice(["no", "yes"], p=[0.80, 0.20], size=220),
        }
    )
    pol_probs = rng.uniform(0.06, 0.45, size=40)
    res = evaluate_policy_on_policy_validation(
        dev_df,
        pol_probs,
        small_cfg,
        p_cfg,
        policy_json_path=tmp_path / "policy.json",
        queue_csv_path=tmp_path / "queue.csv",
        figures_dir=tmp_path / "figs",
    )
    assert (tmp_path / "policy.json").is_file()
    assert (tmp_path / "queue.csv").is_file()
    assert (tmp_path / "figs" / "13_policy_sensitivity.png").is_file()
    assert (tmp_path / "figs" / "14_ev_breakeven_sensitivity.png").is_file()
    assert res["binding_constraint"] == "capacity"
    assert "per_batch_1000_evaluation" in res
