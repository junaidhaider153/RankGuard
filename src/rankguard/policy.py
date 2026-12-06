"""Decision policy engine: fixed threshold, capacity-only, EV+capacity, baselines, and grid."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from rankguard._plotting import load_pyplot
from rankguard.config import (
    DEFAULT_ACTIVE_ARTIFACTS_DIR,
    BankMarketingConfig,
    PolicyConfig,
    format_repo_path,
    get_repo_root,
    load_configs,
    write_json_lf,
)
from rankguard.evaluate import binary_target
from rankguard.validation import assert_no_final_test_rows

PolicyRule = Literal["fixed_threshold", "capacity_only", "expected_value_capped"]
DEFAULT_POLICY_ARTIFACT_PATH = DEFAULT_ACTIVE_ARTIFACTS_DIR / "policy.json"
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
    write_json_lf(target, payload)
    return target


def chunked_select_mask(
    record_ids: Sequence[int] | np.ndarray[Any, Any],
    probabilities: Sequence[float] | np.ndarray[Any, Any],
    *,
    batch_size: int = 1000,
    rule: PolicyRule = "expected_value_capped",
    capacity_fraction: float = 0.20,
    fixed_threshold: float = 0.50,
    value_per_positive: float = 100.0,
    cost_per_selected_call: float = 5.0,
    policy_version: str = "policy_v1.0.0",
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """Return boolean selection mask from sequential time-ordered `batch_size` chunks (G-2)."""
    ids = np.asarray(record_ids, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=float)
    if ids.shape != probs.shape or ids.ndim != 1:
        raise ValueError("record_ids and probabilities must share 1D shape.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}.")
    out_mask = np.zeros(len(ids), dtype=bool)
    for start in range(0, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        c_ids = ids[start:end]
        c_p = probs[start:end]
        sel_res = select_batch(
            c_ids,
            c_p,
            rule=rule,
            capacity_fraction=capacity_fraction,
            fixed_threshold=fixed_threshold,
            value_per_positive=value_per_positive,
            cost_per_selected_call=cost_per_selected_call,
            policy_version=policy_version,
        )
        id_to_pos = {int(rid): pos for pos, rid in enumerate(c_ids)}
        for rid, is_sel in zip(sel_res.queue["record_id"], sel_res.queue["selected"], strict=True):
            out_mask[start + id_to_pos[int(rid)]] = bool(is_sel)
    return out_mask


def evaluate_batched_policy_validation(
    record_ids: Sequence[int] | np.ndarray[Any, Any],
    y_true: Sequence[int] | np.ndarray[Any, Any],
    probabilities: Sequence[float] | np.ndarray[Any, Any],
    *,
    batch_size: int = 1000,
    rule: PolicyRule = "expected_value_capped",
    capacity_fraction: float = 0.20,
    fixed_threshold: float = 0.50,
    value_per_positive: float = 100.0,
    cost_per_selected_call: float = 5.0,
    policy_version: str = "policy_v1.0.0",
) -> dict[str, Any]:
    """Evaluate `select_batch` across time-ordered `batch_size` chunks matching API caps (S-09)."""
    ids = np.asarray(record_ids, dtype=np.int64)
    yt = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=float)
    if not (ids.shape == yt.shape == probs.shape) or ids.ndim != 1:
        raise ValueError("record_ids, y_true, and probabilities must share 1D shape.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}.")

    chunks: list[dict[str, Any]] = []
    lifts: list[float] = []
    precisions: list[float] = []
    values: list[float] = []
    total_selected = 0
    total_tp = 0

    for chunk_idx, start in enumerate(range(0, len(ids), batch_size)):
        end = min(start + batch_size, len(ids))
        c_ids = ids[start:end]
        c_y = yt[start:end]
        c_p = probs[start:end]
        sel_res = select_batch(
            c_ids,
            c_p,
            rule=rule,
            capacity_fraction=capacity_fraction,
            fixed_threshold=fixed_threshold,
            value_per_positive=value_per_positive,
            cost_per_selected_call=cost_per_selected_call,
            policy_version=policy_version,
        )
        id_to_pos = {int(rid): pos for pos, rid in enumerate(c_ids)}
        sel_mask = np.zeros(len(c_ids), dtype=bool)
        for rid, is_sel in zip(sel_res.queue["record_id"], sel_res.queue["selected"], strict=True):
            sel_mask[id_to_pos[int(rid)]] = bool(is_sel)
        m = evaluate_policy_metrics(
            c_y,
            c_p,
            sel_mask,
            value_per_positive=value_per_positive,
            cost_per_selected_call=cost_per_selected_call,
        )
        total_selected += int(m["selected_count"])
        total_tp += int(m["true_positives"])
        values.append(float(m["offline_value"]))
        if m["lift_at_capacity"] is not None:
            lifts.append(float(m["lift_at_capacity"]))
        if m["precision_at_capacity"] is not None:
            precisions.append(float(m["precision_at_capacity"]))
        chunks.append(
            {
                "batch_index": chunk_idx,
                "row_slice": [int(start), int(end)],
                "n_rows": int(end - start),
                "positives": int(m["positives"]),
                "prevalence": round(float(m["prevalence"]), 6)
                if m["prevalence"] is not None
                else None,
                "selected_count": int(m["selected_count"]),
                "true_positives": int(m["true_positives"]),
                "precision_at_capacity": (
                    round(float(m["precision_at_capacity"]), 6)
                    if m["precision_at_capacity"] is not None
                    else None
                ),
                "lift_at_capacity": (
                    round(float(m["lift_at_capacity"]), 6)
                    if m["lift_at_capacity"] is not None
                    else None
                ),
                "offline_value": round(float(m["offline_value"]), 2),
                "binding_constraint": sel_res.binding_constraint,
            }
        )

    n_all = len(yt)
    p_all = int(yt.sum())
    pooled_prec = (total_tp / total_selected) if total_selected > 0 else None
    pooled_prev = (p_all / n_all) if n_all > 0 else None
    pooled_lift = (
        (pooled_prec / pooled_prev)
        if (pooled_prec is not None and pooled_prev is not None and pooled_prev > 0)
        else None
    )
    pooled_value = float(value_per_positive * total_tp - cost_per_selected_call * total_selected)
    rand_expected_value = (
        float((pooled_prev * value_per_positive - cost_per_selected_call) * total_selected)
        if pooled_prev is not None
        else 0.0
    )

    return {
        "batch_size": batch_size,
        "n_batches": len(chunks),
        "total_rows": int(n_all),
        "total_selected": total_selected,
        "total_true_positives": total_tp,
        "pooled_per_batch_offline_value": round(pooled_value, 2),
        "pooled_per_batch_random_baseline_value": round(rand_expected_value, 2),
        "pooled_per_batch_value_uplift_over_random": round(pooled_value - rand_expected_value, 2),
        "pooled_per_batch_precision": round(pooled_prec, 6) if pooled_prec is not None else None,
        "pooled_per_batch_lift": round(pooled_lift, 6) if pooled_lift is not None else None,
        "lift_summary": {
            "mean": round(float(np.mean(lifts)), 6) if lifts else None,
            "std": round(float(np.std(lifts)), 6) if lifts else None,
            "min": round(float(np.min(lifts)), 6) if lifts else None,
            "max": round(float(np.max(lifts)), 6) if lifts else None,
        },
        "value_summary": {
            "mean": round(float(np.mean(values)), 2) if values else 0.0,
            "std": round(float(np.std(values)), 2) if values else 0.0,
            "min": round(float(np.min(values)), 2) if values else 0.0,
            "max": round(float(np.max(values)), 2) if values else 0.0,
        },
        "precision_summary": {
            "mean": round(float(np.mean(precisions)), 6) if precisions else None,
            "std": round(float(np.std(precisions)), 6) if precisions else None,
        },
        "chunks": chunks,
    }


def compute_heuristic_comparators(
    eval_df: pd.DataFrame,
    y_true: Sequence[int] | np.ndarray[Any, Any],
    model_selected_20pct: Sequence[bool] | np.ndarray[Any, Any],
    *,
    chunked_selected_20pct: Sequence[bool] | np.ndarray[Any, Any] | None = None,
    batch_size: int = 1000,
    capacity_fraction: float = 0.20,
    value_per_positive: float = 100.0,
    cost_per_selected_call: float = 5.0,
) -> dict[str, Any]:
    """Compute non-random domain heuristic comparators and prior-success miss rate (G-4)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ids = pd.to_numeric(eval_df["record_id"], errors="coerce").to_numpy(dtype=np.int64)
    poutcome = eval_df["poutcome"].astype(str).to_numpy()
    previous = pd.to_numeric(eval_df["previous"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    rules: tuple[tuple[str, np.ndarray[Any, np.dtype[np.float64]]], ...] = (
        ("poutcome_eq_success", np.where(poutcome == "success", 1.0, 0.0)),
        (
            "poutcome_success_gt_failure",
            np.where(poutcome == "success", 1.0, np.where(poutcome == "failure", 0.5, 0.0)),
        ),
        ("previous_gt_0", np.where(previous > 0.0, 1.0, 0.0)),
    )

    def _rule_metrics(
        scores: np.ndarray[Any, np.dtype[np.float64]], *, chunked: bool
    ) -> dict[str, Any]:
        if chunked:
            sel = chunked_select_mask(
                ids,
                scores,
                batch_size=batch_size,
                rule="capacity_only",
                capacity_fraction=capacity_fraction,
                value_per_positive=value_per_positive,
                cost_per_selected_call=cost_per_selected_call,
            )
        else:
            sel_res = select_batch(
                ids,
                scores,
                rule="capacity_only",
                capacity_fraction=capacity_fraction,
                value_per_positive=value_per_positive,
                cost_per_selected_call=cost_per_selected_call,
            )
            id_to_pos = {int(rid): i for i, rid in enumerate(ids)}
            sel = np.zeros(len(ids), dtype=bool)
            for rid, is_sel in zip(
                sel_res.queue["record_id"], sel_res.queue["selected"], strict=True
            ):
                sel[id_to_pos[int(rid)]] = bool(is_sel)
        m = evaluate_policy_metrics(
            yt,
            scores,
            sel,
            value_per_positive=value_per_positive,
            cost_per_selected_call=cost_per_selected_call,
        )
        n_tot = int(m["n_valid"])
        k_sel = int(m["selected_count"])
        prev = float(m["prevalence"]) if m["prevalence"] is not None else 0.0
        rand_val = (prev * value_per_positive - cost_per_selected_call) * k_sel if n_tot else 0.0
        return {
            "selected_count": k_sel,
            "true_positives": int(m["true_positives"]),
            "precision_at_capacity": (
                round(float(m["precision_at_capacity"]), 6)
                if m["precision_at_capacity"] is not None
                else None
            ),
            "lift_at_capacity": (
                round(float(m["lift_at_capacity"]), 6)
                if m["lift_at_capacity"] is not None
                else None
            ),
            "offline_value": round(float(m["offline_value"]), 2),
            "value_uplift_over_random": round(float(m["offline_value"]) - rand_val, 2),
        }

    comparators: dict[str, Any] = {}
    for name, prio_scores in rules:
        comparators[name] = {
            "matched_rows": int(np.sum(prio_scores > 0.0)),
            "pooled_20pct": _rule_metrics(prio_scores, chunked=False),
            "chunked_1000_20pct": _rule_metrics(prio_scores, chunked=True),
        }

    # Prior-success miss rate (G-4 documented limitation)
    ps_mask = poutcome == "success"
    ps_total = int(np.sum(ps_mask))
    ps_pos = int(np.sum(yt[ps_mask])) if ps_total > 0 else 0
    m_pool = np.asarray(model_selected_20pct, dtype=bool)
    pool_hit = int(np.sum(m_pool & ps_mask))
    cov: dict[str, Any] = {
        "total_prior_success": ps_total,
        "positive_prior_success": ps_pos,
        "prior_success_prevalence": round(ps_pos / ps_total, 6) if ps_total > 0 else None,
        "model_pooled_selected": pool_hit,
        "model_pooled_missed": ps_total - pool_hit,
        "model_pooled_miss_rate": (round(1.0 - (pool_hit / ps_total), 6) if ps_total > 0 else None),
    }
    if chunked_selected_20pct is not None:
        m_chk = np.asarray(chunked_selected_20pct, dtype=bool)
        chk_hit = int(np.sum(m_chk & ps_mask))
        cov["model_chunked_selected"] = chk_hit
        cov["model_chunked_missed"] = ps_total - chk_hit
        cov["model_chunked_miss_rate"] = (
            round(1.0 - (chk_hit / ps_total), 6) if ps_total > 0 else None
        )

    return {"comparators": comparators, "prior_success_coverage": cov}


def compute_ev_breakeven_sensitivity(
    record_ids: Sequence[int] | np.ndarray[Any, Any],
    y_true: Sequence[int] | np.ndarray[Any, Any],
    probabilities: Sequence[float] | np.ndarray[Any, Any],
    *,
    breakeven_thresholds: Sequence[float] = (
        0.02,
        0.05,
        0.08,
        0.10,
        0.12,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50,
    ),
    capacity_fraction: float = 0.20,
    value_per_positive: float = 100.0,
    policy_version: str = "policy_v1.0.0",
) -> dict[str, Any]:
    """Sweep EV break-even probability `p = cost / value` to locate where EV binds (S-09)."""
    curve: list[dict[str, Any]] = []
    first_ev_binding_p: float | None = None
    id_to_pos = {int(rid): i for i, rid in enumerate(record_ids)}
    for p_be in breakeven_thresholds:
        cost = float(p_be) * float(value_per_positive)
        sel_res = select_batch(
            record_ids,
            probabilities,
            rule="expected_value_capped",
            capacity_fraction=capacity_fraction,
            value_per_positive=value_per_positive,
            cost_per_selected_call=cost,
            policy_version=policy_version,
        )
        sel_mask = np.zeros(len(record_ids), dtype=bool)
        for rid, is_sel in zip(sel_res.queue["record_id"], sel_res.queue["selected"], strict=True):
            sel_mask[id_to_pos[int(rid)]] = bool(is_sel)
        m = evaluate_policy_metrics(
            y_true,
            probabilities,
            sel_mask,
            value_per_positive=value_per_positive,
            cost_per_selected_call=cost,
        )
        if first_ev_binding_p is None and sel_res.binding_constraint == "expected_value":
            first_ev_binding_p = round(float(p_be), 4)
        curve.append(
            {
                "breakeven_probability": round(float(p_be), 4),
                "implied_call_cost": round(cost, 2),
                "eligible_ev_count": sel_res.eligible_ev_count,
                "share_above_breakeven": round(sel_res.share_above_breakeven, 6),
                "binding_constraint": sel_res.binding_constraint,
                "selected_count": int(m["selected_count"]),
                "offline_value": round(float(m["offline_value"]), 2),
                "lift_at_capacity": (
                    round(float(m["lift_at_capacity"]), 6)
                    if m["lift_at_capacity"] is not None
                    else None
                ),
            }
        )

    observed_prevalence = float(np.mean(np.asarray(y_true, dtype=float))) if len(y_true) else 0.0
    return {
        "observed_prevalence": round(observed_prevalence, 6),
        "capacity_fraction": capacity_fraction,
        "first_ev_binding_breakeven_probability": first_ev_binding_p,
        "curve": curve,
    }


def evaluate_policy_on_policy_validation(
    dev_df: pd.DataFrame,
    probabilities: np.ndarray[Any, np.dtype[np.float64]],
    bank_cfg: BankMarketingConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    *,
    policy_json_path: Path | None = None,
    queue_csv_path: Path | None = None,
    figures_dir: Path | None = None,
    write_policy: bool = True,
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
    batched_eval = evaluate_batched_policy_validation(
        record_ids,
        y_pol,
        probabilities,
        batch_size=p_cfg.service_limits.max_batch_rows,
        rule=pol.default_rule,
        capacity_fraction=pol.capacity_fraction,
        fixed_threshold=pol.fixed_threshold_baseline,
        value_per_positive=pol.unit_economics.value_per_positive,
        cost_per_selected_call=pol.unit_economics.cost_per_selected_call,
        policy_version=pol.version,
    )
    be_sensitivity = compute_ev_breakeven_sensitivity(
        record_ids,
        y_pol,
        probabilities,
        capacity_fraction=pol.capacity_fraction,
        value_per_positive=pol.unit_economics.value_per_positive,
        policy_version=pol.version,
    )

    root = get_repo_root()
    policy_path = (
        write_policy_artifact(p_cfg, output_path=policy_json_path)
        if write_policy
        else (policy_json_path or (root / DEFAULT_POLICY_ARTIFACT_PATH))
    )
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
    plt = load_pyplot()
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

    # Chart 14: EV break-even probability vs base-rate / capacity binding threshold
    be_curve = be_sensitivity["curve"]
    be_probs = [100.0 * r["breakeven_probability"] for r in be_curve]
    be_shares = [100.0 * r["share_above_breakeven"] for r in be_curve]
    fig2, ax_be = plt.subplots(figsize=(7.5, 4.3))
    ax_be.plot(be_probs, be_shares, marker="o", linewidth=2, label="% rows clearing EV > 0")
    ax_be.axhline(
        100.0 * pol.capacity_fraction,
        color="crimson",
        linestyle="--",
        linewidth=1.2,
        label=f"Served capacity cap ({100.0 * pol.capacity_fraction:.0f}%)",
    )
    ax_be.axvline(
        100.0 * pol.ev_breakeven_probability,
        color="gray",
        linestyle=":",
        linewidth=1.2,
        label=f"Frozen EV floor ({100.0 * pol.ev_breakeven_probability:.0f}%): 99.83% pass",
    )
    ax_be.set_xlabel("EV Break-Even Probability (cost / value, %)")
    ax_be.set_ylabel("Policy Validation Rows (%)")
    ax_be.set_title("Chart 14: Break-Even Floor vs Capacity Constraint (Vacuous EV at 5%)")
    ax_be.legend()
    fig2.tight_layout()
    fig2.savefig(fig_dir / "14_ev_breakeven_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    captions_path = fig_dir / "captions.json"
    captions: list[dict[str, str]] = (
        json.loads(captions_path.read_text(encoding="utf-8")) if captions_path.is_file() else []
    )
    new_items = [
        {
            "file": "13_policy_sensitivity.png",
            "title": "Policy Sensitivity Over Cost and Capacity",
            "scope": provenance,
            "caption": (
                f"Offline value across costs {p_cfg.sensitivity_grid.call_costs} and "
                f"capacities {p_cfg.sensitivity_grid.capacities}; "
                f"default binding constraint={ev_res.binding_constraint}."
            ),
        },
        {
            "file": "14_ev_breakeven_sensitivity.png",
            "title": "EV Break-Even Threshold vs Capacity Cap",
            "scope": provenance,
            "caption": (
                "At break-even p=0.05 (cost=5, value=100), 99.83% of rows pass so EV gating "
                "is vacuous and 20% capacity binds."
            ),
        },
    ]
    existing_files = {c["file"] for c in captions}
    added = False
    for item in new_items:
        if item["file"] not in existing_files:
            captions.append(item)
            added = True
    if added:
        write_json_lf(captions_path, captions)

    return {
        "provenance": provenance,
        "policy_json_path": format_repo_path(policy_path, root),
        "queue_csv_path": format_repo_path(queue_path, root),
        "share_above_ev_breakeven_p05": round(ev_res.share_above_breakeven, 6),
        "eligible_ev_count": ev_res.eligible_ev_count,
        "capacity_limit_20pct": ev_res.capacity_limit,
        "binding_constraint": ev_res.binding_constraint,
        "vacuous_ev_finding": (
            f"Under default unit economics (value={pol.unit_economics.value_per_positive:g}, "
            f"cost={pol.unit_economics.cost_per_selected_call:g}, breakeven p>"
            f"{pol.ev_breakeven_probability:.2f}), {ev_res.eligible_ev_count}/{len(pol_df)} "
            f"({100.0 * ev_res.share_above_breakeven:.2f}%) rows clear EV>0 while capacity "
            f"allows only {ev_res.capacity_limit}. Capacity—not EV—is the operative constraint "
            f"(expected_value_capped_20pct == capacity_only_20pct)."
        ),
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
        "per_batch_1000_evaluation": batched_eval,
        "ev_breakeven_vs_base_rate_sensitivity": be_sensitivity,
        "sensitivity_grid": grid,
        "sensitivity_pivot": piv.to_dict(),
    }
