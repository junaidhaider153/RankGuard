"""Decision policy engine: fixed threshold, capacity-only, EV+capacity, baselines, and grid."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rankguard.config import BankMarketingConfig, PolicyConfig, get_repo_root, load_configs
from rankguard.evaluate import binary_target
from rankguard.validation import assert_no_final_test_rows

PolicyRule = Literal["fixed_threshold", "capacity_only", "expected_value_capped"]
DEFAULT_POLICY_ARTIFACT_PATH = Path("artifacts/v1.0.0/policy.json")
DEFAULT_QUEUE_CSV_PATH = Path("predictions/policy_val_ranked_queue.csv")
DEFAULT_FIGURES_DIR = Path("reports/figures")


@dataclass(frozen=True)
class PolicySelectionResult:
    """Deterministic batch selection output and telemetry."""

    queue: pd.DataFrame
    total_valid: int
    capacity_limit: int
    selected_count: int
    eligible_ev_count: int
    share_above_breakeven: float
    binding_constraint: str
    warnings: tuple[str, ...]


def select_batch(
    record_ids: Sequence[int] | np.ndarray[Any, Any] | pd.Series,
    probabilities: Sequence[float] | np.ndarray[Any, Any] | pd.Series,
    *,
    rule: PolicyRule = "expected_value_capped",
    capacity_fraction: float = 0.20,
    fixed_threshold: float = 0.50,
    value_per_positive: float = 100.0,
    cost_per_selected_call: float = 5.0,
    policy_version: str = "policy_v1.0.0",
    predicted_durations: Sequence[float] | np.ndarray[Any, Any] | None = None,
    provenance: str | None = None,
) -> PolicySelectionResult:
    """Apply deterministic policy ranking and selection over valid rows."""
    ids = np.asarray(record_ids, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=float)
    if ids.shape != probs.shape:
        raise ValueError(f"record_ids shape {ids.shape} != probabilities shape {probs.shape}.")
    if ids.ndim != 1:
        raise ValueError("record_ids and probabilities must be 1-dimensional.")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate record_id detected in batch (code=duplicate_record_id).")
    if not np.all(np.isfinite(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("Probabilities must be finite and within [0.0, 1.0].")
    if not (0.0 <= capacity_fraction <= 1.0):
        raise ValueError(f"capacity_fraction must be in [0, 1], got {capacity_fraction}.")

    n_valid = int(len(ids))
    warnings: list[str] = []

    if n_valid == 0:
        empty_cols = [
            "record_id",
            "probability",
            "rank",
            "selected",
            "threshold_positive",
            "policy_version",
            "predicted_duration",
        ]
        if provenance is not None:
            empty_cols.append("provenance")
        return PolicySelectionResult(
            queue=pd.DataFrame(columns=empty_cols),
            total_valid=0,
            capacity_limit=0,
            selected_count=0,
            eligible_ev_count=0,
            share_above_breakeven=0.0,
            binding_constraint="empty_batch",
            warnings=(),
        )

    capacity_limit = int(math.floor(capacity_fraction * n_valid))
    if n_valid < 5 and capacity_limit == 0:
        warnings.append("small_batch_floor_zero")

    ev = value_per_positive * probs - cost_per_selected_call
    ev_positive = ev > 0.0
    eligible_ev_count = int(ev_positive.sum())
    share_above = float(eligible_ev_count / n_valid)
    threshold_pos = probs >= fixed_threshold

    # Deterministic ranking outside the model: (-probability, ascending record_id)
    order = np.lexsort((ids, -probs))
    ranks = np.empty(n_valid, dtype=np.int64)
    ranks[order] = np.arange(1, n_valid + 1, dtype=np.int64)

    selected = np.zeros(n_valid, dtype=bool)
    if rule == "fixed_threshold":
        selected = threshold_pos.copy()
        binding = "fixed_threshold"
    elif rule == "capacity_only":
        if capacity_limit > 0:
            selected[order[:capacity_limit]] = True
        binding = "small_batch_zero_capacity" if n_valid < 5 and capacity_limit == 0 else "capacity"
    elif rule == "expected_value_capped":
        eligible_ordered = [idx for idx in order if ev_positive[idx]]
        if capacity_limit > 0 and eligible_ordered:
            chosen = eligible_ordered[:capacity_limit]
            selected[chosen] = True
        if n_valid < 5 and capacity_limit == 0:
            binding = "small_batch_zero_capacity"
        elif eligible_ev_count > capacity_limit:
            binding = "capacity"
        elif eligible_ev_count < capacity_limit:
            binding = "expected_value"
        else:
            binding = "tied"
    else:
        raise ValueError(f"Unknown policy rule: {rule}")

    dur_arr = (
        np.asarray(predicted_durations, dtype=float)
        if predicted_durations is not None
        else np.full(n_valid, np.nan, dtype=float)
    )
    queue = pd.DataFrame(
        {
            "record_id": ids[order],
            "probability": probs[order],
            "rank": ranks[order],
            "selected": selected[order],
            "threshold_positive": threshold_pos[order],
            "policy_version": policy_version,
            "predicted_duration": dur_arr[order],
        }
    )
    if provenance is not None:
        queue["provenance"] = provenance

    return PolicySelectionResult(
        queue=queue,
        total_valid=n_valid,
        capacity_limit=capacity_limit,
        selected_count=int(selected.sum()),
        eligible_ev_count=eligible_ev_count,
        share_above_breakeven=share_above,
        binding_constraint=binding,
        warnings=tuple(warnings),
    )


def evaluate_policy_metrics(
    y_true: Sequence[int] | np.ndarray[Any, Any],
    probabilities: Sequence[float] | np.ndarray[Any, Any],
    selected: Sequence[bool] | np.ndarray[Any, Any],
    *,
    value_per_positive: float = 100.0,
    cost_per_selected_call: float = 5.0,
) -> dict[str, Any]:
    """Compute policy evaluation metrics per TRD §4.3 (`None` for undefined ratios)."""
    yt = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=float)
    sel = np.asarray(selected, dtype=bool)
    n = int(len(yt))
    k = int(sel.sum())
    p_total = int(yt.sum())
    tp = int((yt[sel] == 1).sum()) if k > 0 else 0

    precision: float | None = (tp / k) if k > 0 else None
    recall: float | None = (tp / p_total) if p_total > 0 else None
    lift: float | None = ((tp / k) / (p_total / n)) if (k > 0 and p_total > 0 and n > 0) else None
    offline_value = float(value_per_positive * tp - cost_per_selected_call * k)
    expected_value = (
        float(np.sum(value_per_positive * probs[sel] - cost_per_selected_call)) if k > 0 else 0.0
    )

    return {
        "n_valid": n,
        "positives": p_total,
        "prevalence": (p_total / n) if n > 0 else None,
        "selected_count": k,
        "true_positives": tp,
        "precision_at_capacity": precision,
        "recall_at_capacity": recall,
        "lift_at_capacity": lift,
        "offline_value": offline_value,
        "expected_value": expected_value,
    }


def random_baseline(
    y_true: Sequence[int] | np.ndarray[Any, Any],
    *,
    capacity_fraction: float = 0.20,
    value_per_positive: float = 100.0,
    cost_per_selected_call: float = 5.0,
) -> dict[str, Any]:
    """Analytic expected performance of uniform random selection at capacity `K`."""
    yt = np.asarray(y_true, dtype=np.int64)
    n = int(len(yt))
    k = int(math.floor(capacity_fraction * n))
    p_total = int(yt.sum())
    prevalence = (p_total / n) if n > 0 else 0.0
    expected_tp = k * prevalence
    return {
        "n_valid": n,
        "positives": p_total,
        "prevalence": prevalence if n > 0 else None,
        "selected_count": k,
        "expected_true_positives": round(float(expected_tp), 4),
        "precision_at_capacity": prevalence if k > 0 else None,
        "recall_at_capacity": (expected_tp / p_total)
        if (k > 0 and p_total > 0)
        else (0.0 if p_total > 0 else None),
        "lift_at_capacity": 1.0 if (k > 0 and p_total > 0) else None,
        "offline_value": float(value_per_positive * expected_tp - cost_per_selected_call * k),
    }


def call_none_baseline(
    y_true: Sequence[int] | np.ndarray[Any, Any],
) -> dict[str, Any]:
    """Call-none baseline (`K=0`, `offline_value=0.0`)."""
    yt = np.asarray(y_true, dtype=np.int64)
    n = int(len(yt))
    p_total = int(yt.sum())
    return {
        "n_valid": n,
        "positives": p_total,
        "prevalence": (p_total / n) if n > 0 else None,
        "selected_count": 0,
        "true_positives": 0,
        "precision_at_capacity": None,
        "recall_at_capacity": 0.0 if p_total > 0 else None,
        "lift_at_capacity": None,
        "offline_value": 0.0,
    }


def run_sensitivity_grid(
    record_ids: Sequence[int] | np.ndarray[Any, Any],
    y_true: Sequence[int] | np.ndarray[Any, Any],
    probabilities: Sequence[float] | np.ndarray[Any, Any],
    *,
    call_costs: Sequence[float] = (2.0, 5.0, 10.0),
    capacities: Sequence[float] = (0.10, 0.20, 0.30),
    value_per_positive: float = 100.0,
    policy_version: str = "policy_v1.0.0",
) -> list[dict[str, Any]]:
    """Evaluate EV+capacity policy over `call_costs x capacities` sensitivity grid."""
    rows: list[dict[str, Any]] = []
    for cost in call_costs:
        for cap in capacities:
            sel_res = select_batch(
                record_ids,
                probabilities,
                rule="expected_value_capped",
                capacity_fraction=float(cap),
                value_per_positive=value_per_positive,
                cost_per_selected_call=float(cost),
                policy_version=policy_version,
            )
            order_map = {int(rid): i for i, rid in enumerate(record_ids)}
            sel_mask = np.zeros(len(record_ids), dtype=bool)
            for rid, is_sel in zip(
                sel_res.queue["record_id"], sel_res.queue["selected"], strict=True
            ):
                sel_mask[order_map[int(rid)]] = bool(is_sel)
            metrics = evaluate_policy_metrics(
                y_true,
                probabilities,
                sel_mask,
                value_per_positive=value_per_positive,
                cost_per_selected_call=float(cost),
            )
            rand_base = random_baseline(
                y_true,
                capacity_fraction=float(cap),
                value_per_positive=value_per_positive,
                cost_per_selected_call=float(cost),
            )
            rows.append(
                {
                    "call_cost": float(cost),
                    "capacity_fraction": float(cap),
                    "breakeven_p": round(float(cost) / value_per_positive, 4),
                    "share_above_breakeven": round(sel_res.share_above_breakeven, 6),
                    "binding_constraint": sel_res.binding_constraint,
                    "selected_count": metrics["selected_count"],
                    "true_positives": metrics["true_positives"],
                    "precision_at_capacity": (
                        round(metrics["precision_at_capacity"], 6)
                        if metrics["precision_at_capacity"] is not None
                        else None
                    ),
                    "recall_at_capacity": (
                        round(metrics["recall_at_capacity"], 6)
                        if metrics["recall_at_capacity"] is not None
                        else None
                    ),
                    "lift_at_capacity": (
                        round(metrics["lift_at_capacity"], 6)
                        if metrics["lift_at_capacity"] is not None
                        else None
                    ),
                    "offline_value": round(metrics["offline_value"], 2),
                    "expected_value": round(metrics["expected_value"], 2),
                    "random_baseline_offline_value": round(rand_base["offline_value"], 2),
                    "value_vs_random": round(
                        metrics["offline_value"] - rand_base["offline_value"], 2
                    ),
                }
            )
    return rows


def write_policy_artifact(
    policy_cfg: PolicyConfig,
    *,
    output_path: Path | None = None,
) -> Path:
    """Write frozen business policy specification JSON (`artifacts/v1.0.0/policy.json`)."""
    root = get_repo_root()
    target = output_path or (root / DEFAULT_POLICY_ARTIFACT_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    p = policy_cfg.policy
    payload: dict[str, Any] = {
        "policy_version": p.version,
        "default_rule": p.default_rule,
        "capacity_fraction": p.capacity_fraction,
        "reporting_capacities": p.reporting_capacities,
        "positive_value": p.unit_economics.value_per_positive,
        "call_cost": p.unit_economics.cost_per_selected_call,
        "decision_threshold": p.fixed_threshold_baseline,
        "ev_breakeven_probability": p.ev_breakeven_probability,
        "handling_time_seconds": p.workload.fixed_handling_seconds,
        "tie_breaker": {
            "column": p.tie_breaker.column,
            "ascending": p.tie_breaker.ascending,
        },
        "small_batch_rule": {
            "formula": p.small_batch_rule.formula,
            "expose_zero_selection_warning": p.small_batch_rule.expose_zero_selection_warning,
        },
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def evaluate_policy_on_policy_validation(
    dev_df: pd.DataFrame,
    probabilities: np.ndarray[Any, np.dtype[np.float64]],
    bank_cfg: BankMarketingConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    *,
    policy_json_path: Path | None = None,
    queue_csv_path: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all policy rules, baselines, and sensitivity on `policy_validation`."""
    b_cfg, p_cfg = load_configs()
    b_cfg = bank_cfg or b_cfg
    p_cfg = policy_cfg or p_cfg
    assert_no_final_test_rows(dev_df, b_cfg)

    p0, p1 = b_cfg.splits.partitions.policy_validation
    pol_df = dev_df.iloc[p0:p1]
    if len(probabilities) != len(pol_df):
        raise ValueError(
            f"Expected {len(pol_df)} probabilities for policy_validation, got {len(probabilities)}."
        )
    y_pol = binary_target(
        pol_df[b_cfg.dataset.target_column],
        positive_label=b_cfg.dataset.positive_label,
        negative_label=b_cfg.dataset.negative_label,
    )
    record_ids = pol_df[b_cfg.dataset.metadata_id_column].to_numpy(dtype=np.int64)
    pol = p_cfg.policy
    provenance = f"development:policy_validation_[{p0},{p1})"

    def _run_rule(
        rule_name: PolicyRule, cap_frac: float
    ) -> tuple[PolicySelectionResult, dict[str, Any]]:
        sel_res = select_batch(
            record_ids,
            probabilities,
            rule=rule_name,
            capacity_fraction=cap_frac,
            fixed_threshold=pol.fixed_threshold_baseline,
            value_per_positive=pol.unit_economics.value_per_positive,
            cost_per_selected_call=pol.unit_economics.cost_per_selected_call,
            policy_version=pol.version,
            provenance=provenance,
        )
        id_to_pos = {int(rid): i for i, rid in enumerate(record_ids)}
        sel_mask = np.zeros(len(record_ids), dtype=bool)
        for rid, is_sel in zip(sel_res.queue["record_id"], sel_res.queue["selected"], strict=True):
            sel_mask[id_to_pos[int(rid)]] = bool(is_sel)
        metrics = evaluate_policy_metrics(
            y_pol,
            probabilities,
            sel_mask,
            value_per_positive=pol.unit_economics.value_per_positive,
            cost_per_selected_call=pol.unit_economics.cost_per_selected_call,
        )
        return sel_res, metrics

    fixed_res, fixed_metrics = _run_rule("fixed_threshold", pol.capacity_fraction)
    cap_res, cap_metrics = _run_rule("capacity_only", pol.capacity_fraction)
    ev_res, ev_metrics = _run_rule("expected_value_capped", pol.capacity_fraction)
    _, ev_10_metrics = _run_rule("expected_value_capped", 0.10)

    rand_20 = random_baseline(
        y_pol,
        capacity_fraction=pol.capacity_fraction,
        value_per_positive=pol.unit_economics.value_per_positive,
        cost_per_selected_call=pol.unit_economics.cost_per_selected_call,
    )
    rand_10 = random_baseline(
        y_pol,
        capacity_fraction=0.10,
        value_per_positive=pol.unit_economics.value_per_positive,
        cost_per_selected_call=pol.unit_economics.cost_per_selected_call,
    )
    none_base = call_none_baseline(y_pol)

    grid = run_sensitivity_grid(
        record_ids,
        y_pol,
        probabilities,
        call_costs=p_cfg.sensitivity_grid.call_costs,
        capacities=p_cfg.sensitivity_grid.capacities,
        value_per_positive=pol.unit_economics.value_per_positive,
        policy_version=pol.version,
    )

    root = get_repo_root()
    policy_path = write_policy_artifact(p_cfg, output_path=policy_json_path)
    queue_path = queue_csv_path or (root / DEFAULT_QUEUE_CSV_PATH)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    ev_res.queue.to_csv(queue_path, index=False)

    # Sensitivity chart
    fig_dir = figures_dir or (root / DEFAULT_FIGURES_DIR)
    fig_dir.mkdir(parents=True, exist_ok=True)
    grid_df = pd.DataFrame(grid)
    piv = grid_df.pivot_table(
        index="call_cost", columns="capacity_fraction", values="offline_value"
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for cost in p_cfg.sensitivity_grid.call_costs:
        sub = grid_df[grid_df["call_cost"] == cost]
        ax.plot(
            100 * sub["capacity_fraction"],
            sub["offline_value"],
            marker="o",
            label=f"Cost = {cost:g}",
        )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1, label="Call-none (0)")
    ax.set_xlabel("Capacity (%)")
    ax.set_ylabel("Offline Value (policy_validation)")
    ax.set_title("Chart 13: Policy Sensitivity Grid (Cost x Capacity)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "13_policy_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    captions_path = fig_dir / "captions.json"
    captions: list[dict[str, str]] = (
        json.loads(captions_path.read_text(encoding="utf-8")) if captions_path.is_file() else []
    )
    item = {
        "file": "13_policy_sensitivity.png",
        "title": "Policy Sensitivity Over Cost and Capacity",
        "scope": provenance,
        "caption": (
            f"Offline value across costs {p_cfg.sensitivity_grid.call_costs} and capacities "
            f"{p_cfg.sensitivity_grid.capacities}; "
            f"default binding constraint={ev_res.binding_constraint}."
        ),
    }
    if item["file"] not in {c["file"] for c in captions}:
        captions.append(item)
        captions_path.write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")

    return {
        "provenance": provenance,
        "policy_json_path": str(policy_path),
        "queue_csv_path": str(queue_path),
        "share_above_ev_breakeven_p05": round(ev_res.share_above_breakeven, 6),
        "eligible_ev_count": ev_res.eligible_ev_count,
        "capacity_limit_20pct": ev_res.capacity_limit,
        "binding_constraint": ev_res.binding_constraint,
        "policies": {
            "fixed_threshold_0.50": {
                **fixed_metrics,
                "binding_constraint": fixed_res.binding_constraint,
            },
            "capacity_only_20pct": {
                **cap_metrics,
                "binding_constraint": cap_res.binding_constraint,
            },
            "expected_value_capped_20pct": {
                **ev_metrics,
                "binding_constraint": ev_res.binding_constraint,
            },
            "expected_value_capped_10pct": ev_10_metrics,
        },
        "baselines": {
            "random_20pct": rand_20,
            "random_10pct": rand_10,
            "call_none": none_base,
        },
        "sensitivity_grid": grid,
        "sensitivity_pivot": piv.to_dict(),
    }
