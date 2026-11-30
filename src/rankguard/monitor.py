"""Three-layer drift monitoring: PSI, TVD/JSD, consecutive alert rules, and natural replay."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rankguard.config import BankMarketingConfig, get_repo_root, load_bank_marketing_config
from rankguard.evaluate import average_precision, binary_target, brier_score
from rankguard.policy import evaluate_policy_metrics
from rankguard.predict import BundleManager
from rankguard.regression import compute_regression_metrics
from rankguard.storage.base import TelemetryStore
from rankguard.validation import assert_no_final_test_rows

DRIFT_FORMULAS: dict[str, str] = {
    "PSI": "sum((actual_i - expected_i) * ln(actual_i / expected_i)) with Laplace eps=1e-6",
    "TVD": "0.5 * sum(|p_i - q_i|) over reference + unknown + __unseen__ buckets (eps=1e-6)",
    "JSD": "0.5 * KL(P || M) + 0.5 * KL(Q || M), M = 0.5 * (P + Q) (eps=1e-6)",
}


def compute_psi(
    expected_values: Sequence[float] | np.ndarray[Any, Any],
    actual_values: Sequence[float] | np.ndarray[Any, Any],
    *,
    bin_edges: Sequence[float] | None = None,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index using training quantile bin edges and smoothing."""
    exp_arr = np.asarray(expected_values, dtype=float)
    act_arr = np.asarray(actual_values, dtype=float)
    exp_arr = exp_arr[np.isfinite(exp_arr)]
    act_arr = act_arr[np.isfinite(act_arr)]
    if exp_arr.size == 0 or act_arr.size == 0:
        return 0.0

    raw_edges = (
        np.asarray(bin_edges, dtype=float)
        if bin_edges is not None
        else np.quantile(exp_arr, np.linspace(0.0, 1.0, n_bins + 1))
    )
    unique_edges = np.unique(raw_edges)
    if unique_edges.size < 2:
        # Degenerate constant feature in training (e.g. previous==0): split constant vs != constant
        val = float(unique_edges[0])
        exp_counts = np.array([np.sum(exp_arr == val), np.sum(exp_arr != val)], dtype=float)
        act_counts = np.array([np.sum(act_arr == val), np.sum(act_arr != val)], dtype=float)
    else:
        interior = unique_edges[1:-1]
        full_edges = np.concatenate(([-np.inf], interior, [np.inf]))
        exp_counts, _ = np.histogram(exp_arr, bins=full_edges)
        act_counts, _ = np.histogram(act_arr, bins=full_edges)

    p_exp = (exp_counts.astype(float) / max(float(exp_counts.sum()), 1.0)) + eps
    p_act = (act_counts.astype(float) / max(float(act_counts.sum()), 1.0)) + eps
    p_exp /= p_exp.sum()
    p_act /= p_act.sum()
    return float(np.sum((p_act - p_exp) * np.log(p_act / p_exp)))


def compute_psi_from_ref_counts(
    ref_probs: Sequence[float] | None,
    actual_values: Sequence[float] | np.ndarray[Any, Any],
    *,
    bin_edges: Sequence[float],
    eps: float = 1e-6,
) -> float:
    """Compute PSI directly from frozen reference quantile bin edges (without raw training rows)."""
    act_arr = np.asarray(actual_values, dtype=float)
    act_arr = act_arr[np.isfinite(act_arr)]
    if act_arr.size == 0:
        return 0.0
    unique_edges = np.unique(np.asarray(bin_edges, dtype=float))
    if unique_edges.size < 2:
        val = float(unique_edges[0])
        p_exp = np.array([1.0 + eps, eps], dtype=float)
        p_exp /= p_exp.sum()
        act_counts = np.array([np.sum(act_arr == val), np.sum(act_arr != val)], dtype=float)
        p_act = (act_counts / max(float(act_counts.sum()), 1.0)) + eps
        p_act /= p_act.sum()
        return float(np.sum((p_act - p_exp) * np.log(p_act / p_exp)))

    interior = unique_edges[1:-1]
    full_edges = np.concatenate(([-np.inf], interior, [np.inf]))
    act_counts, _ = np.histogram(act_arr, bins=full_edges)
    n_active_bins = len(act_counts)
    if ref_probs is not None and len(ref_probs) == n_active_bins:
        p_exp = np.asarray(ref_probs, dtype=float) + eps
    else:
        # Equal-probability quantile bins from training
        p_exp = np.full(n_active_bins, 1.0 / n_active_bins, dtype=float) + eps
    p_exp /= p_exp.sum()
    p_act = (act_counts.astype(float) / max(float(act_counts.sum()), 1.0)) + eps
    p_act /= p_act.sum()
    return float(np.sum((p_act - p_exp) * np.log(p_act / p_exp)))


def compute_categorical_drift(
    actual_series: pd.Series | Sequence[str],
    ref_distribution: Mapping[str, float],
    *,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute TVD and JSD with explicit `'unknown'` and `'__unseen__'` buckets."""
    buckets = sorted(set(ref_distribution.keys()) | {"unknown", "__unseen__"})
    known = set(ref_distribution.keys())

    series = pd.Series(actual_series) if not isinstance(actual_series, pd.Series) else actual_series
    mapped = (
        series.fillna("unknown")
        .astype(str)
        .map(lambda v: v if v in known or v == "unknown" else "__unseen__")
    )
    vc = mapped.value_counts(normalize=True)

    p = np.array([float(ref_distribution.get(b, 0.0)) + eps for b in buckets], dtype=float)
    q = np.array([float(vc.get(b, 0.0)) + eps for b in buckets], dtype=float)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)

    tvd = float(0.5 * np.sum(np.abs(p - q)))
    jsd = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))
    return {
        "tvd": round(tvd, 6),
        "jsd": round(jsd, 6),
        "unknown_rate": round(float(vc.get("unknown", 0.0)), 6),
        "unseen_rate": round(float(vc.get("__unseen__", 0.0)), 6),
    }


def monitor_batch(
    batch_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    manager: BundleManager,
    cfg: BankMarketingConfig | None = None,
    *,
    batch_id: str | None = None,
    prior_reports: Sequence[Mapping[str, Any]] | None = None,
    store: TelemetryStore | None = None,
) -> dict[str, Any]:
    """Run Layer 1 (inputs) + Layer 2 (outputs) monitoring and consecutive-batch alerts."""
    config = cfg or load_bank_marketing_config()
    active_store = store or manager.store
    bid = batch_id or f"mon_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"

    if not manager.ready:
        report: dict[str, Any] = {
            "batch_id": bid,
            "model_version": manager.active_version,
            "valid_rows": 0,
            "rejected_rows": len(batch_df),
            "psi": {},
            "jsd": {},
            "alerts": [
                {
                    "severity": "HARD_FAIL",
                    "rule": "bundle_integrity",
                    "message": manager.status_reason,
                }
            ],
            "auto_retrain_triggered": False,
        }
        if active_store is not None:
            active_store.save_drift_report(report)
        return report

    t0 = time.perf_counter()
    scored = manager.score_batch(batch_df, batch_id=bid, log_telemetry=(active_store is not None))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw_df = pd.DataFrame(batch_df) if not isinstance(batch_df, pd.DataFrame) else batch_df
    valid_indices = [r["row_index"] for r in scored["results"]]
    valid_df = raw_df.iloc[valid_indices] if valid_indices else pd.DataFrame()

    ref_stats = manager.reference_stats
    eps = config.monitoring.smoothing_epsilon
    alerts_cfg = config.monitoring.alerts

    psi_map: dict[str, float] = {}
    quantiles_map: dict[str, dict[str, float]] = {}
    if len(valid_df) > 0:
        for col, ref_q in ref_stats.get("numeric_quantiles", {}).items():
            if col in valid_df.columns:
                vals = pd.to_numeric(valid_df[col], errors="coerce").dropna().to_numpy(dtype=float)
                if vals.size > 0:
                    psi_val = compute_psi_from_ref_counts(
                        None, vals, bin_edges=ref_q["bin_edges"], eps=eps
                    )
                    psi_map[col] = round(psi_val, 6)
                    quantiles_map[col] = {
                        "p50": round(float(np.median(vals)), 4),
                        "p95": round(float(np.quantile(vals, 0.95)), 4),
                    }

    cat_drift: dict[str, dict[str, float]] = {}
    jsd_map: dict[str, float] = {}
    max_unknown_delta_pp = 0.0
    unknown_delta_cols: dict[str, float] = {}
    if len(valid_df) > 0:
        for col, ref_c in ref_stats.get("categorical_distributions", {}).items():
            if col in valid_df.columns:
                d = compute_categorical_drift(valid_df[col], ref_c["distribution"], eps=eps)
                cat_drift[col] = d
                jsd_map[col] = d["jsd"]
                delta_pp = (d["unknown_rate"] - float(ref_c.get("unknown_rate", 0.0))) * 100.0
                unknown_delta_cols[col] = round(delta_pp, 3)
                max_unknown_delta_pp = max(max_unknown_delta_pp, delta_pp)

    # Layer 2 output summary
    probs = [float(r["subscription_probability"]) for r in scored["results"]]
    hist_counts, _ = (
        np.histogram(probs, bins=np.linspace(0.0, 1.0, 11))
        if probs
        else (np.zeros(10, dtype=int), None)
    )
    anomaly_rate = (
        sum(1 for r in scored["results"] if r["anomaly_warning"]) / len(scored["results"])
        if scored["results"]
        else 0.0
    )
    unseen_rate = (
        sum(1 for r in scored["results"] if any("unseen_category" in w for w in r["warnings"]))
        / len(scored["results"])
        if scored["results"]
        else 0.0
    )

    # Alert triggers (consecutive batches)
    history = (
        list(prior_reports)
        if prior_reports is not None
        else (active_store.get_drift_history(limit=5) if active_store is not None else [])
    )
    prev_report = history[0] if history else None

    alerts: list[dict[str, Any]] = []
    if scored["rejected_count"] > 0:
        alerts.append(
            {
                "severity": "WARN",
                "rule": "schema_row_rejections",
                "message": f"{scored['rejected_count']} row(s) failed input contract.",
            }
        )

    # Numeric PSI > 0.20 for 2 consecutive batches
    high_psi_cols = [c for c, v in psi_map.items() if v > alerts_cfg.psi_threshold]
    if high_psi_cols and prev_report is not None:
        prev_psi = prev_report.get("psi", {})
        consec_psi = [
            c for c in high_psi_cols if float(prev_psi.get(c, 0.0)) > alerts_cfg.psi_threshold
        ]
        if consec_psi:
            alerts.append(
                {
                    "severity": "INVESTIGATE",
                    "rule": "psi_consecutive_batches",
                    "columns": consec_psi,
                    "message": (
                        f"PSI > {alerts_cfg.psi_threshold} for 2 consecutive batches on "
                        f"{consec_psi}; auto_retrain_triggered=False."
                    ),
                }
            )

    # Missing/unknown rate delta > +5 pp for 2 consecutive batches (>= 500 valid rows)
    if (
        scored["valid_count"] >= alerts_cfg.missing_unknown_min_valid_rows
        and max_unknown_delta_pp > alerts_cfg.missing_unknown_delta_pp
        and prev_report is not None
    ):
        prev_valid = int(prev_report.get("valid_rows", 0))
        prev_delta = float(prev_report.get("layer1_inputs", {}).get("max_unknown_delta_pp", 0.0))
        if (
            prev_valid >= alerts_cfg.missing_unknown_min_valid_rows
            and prev_delta > alerts_cfg.missing_unknown_delta_pp
        ):
            alerts.append(
                {
                    "severity": "INVESTIGATE",
                    "rule": "missing_unknown_consecutive_batches",
                    "message": (
                        f"Unknown rate delta +{max_unknown_delta_pp:.2f} pp > "
                        f"+{alerts_cfg.missing_unknown_delta_pp} pp for 2 consecutive batches."
                    ),
                }
            )

    out_report: dict[str, Any] = {
        "batch_id": bid,
        "created_at": datetime.now(UTC).isoformat(),
        "model_version": scored["model_version"],
        "policy_version": scored["policy_version"],
        "valid_rows": scored["valid_count"],
        "rejected_rows": scored["rejected_count"],
        "psi": psi_map,
        "jsd": jsd_map,
        "layer1_inputs": {
            "quantiles": quantiles_map,
            "categorical_drift": cat_drift,
            "unknown_delta_pp": unknown_delta_cols,
            "max_unknown_delta_pp": round(max_unknown_delta_pp, 3),
            "unseen_row_rate": round(unseen_rate, 6),
            "anomaly_rate": round(anomaly_rate, 6),
        },
        "layer2_outputs": {
            "score_histogram_10bins": [int(x) for x in hist_counts],
            "mean_probability": round(float(np.mean(probs)), 6) if probs else None,
            "selected_fraction": (
                round(scored["selected_count"] / scored["valid_count"], 6)
                if scored["valid_count"] > 0
                else 0.0
            ),
            "estimated_handling_minutes": scored["estimated_handling_minutes"],
            "latency_ms": round(latency_ms, 2),
        },
        "alerts": alerts,
        "auto_retrain_triggered": False,
        "formulas": DRIFT_FORMULAS,
        "_scored_results": scored["results"],
    }
    if active_store is not None:
        persist_copy = {k: v for k, v in out_report.items() if not k.startswith("_")}
        active_store.save_drift_report(persist_copy)
    return out_report


def evaluate_delayed_outcomes(
    store: TelemetryStore,
    manager: BundleManager,
    cfg: BankMarketingConfig | None = None,
    *,
    limit: int = 5000,
) -> dict[str, Any]:
    """Layer 3: Evaluate joined delayed outcomes and check `>= 200` positives alert gate."""
    config = cfg or load_bank_marketing_config()
    joined = store.get_joined_outcomes(limit=limit)
    if not joined:
        return {"joined_rows": 0, "positives": 0, "alerts": [], "auto_retrain_triggered": False}

    y_true = np.array([int(r["observed_y"]) for r in joined], dtype=np.int64)
    probs = np.array([float(r["probability"]) for r in joined], dtype=float)
    sel = np.array([bool(r["selected"]) for r in joined], dtype=bool)
    n_pos = int(y_true.sum())

    ap = average_precision(y_true, probs)
    brier = brier_score(y_true, probs)
    pol_m = evaluate_policy_metrics(
        y_true,
        probs,
        sel,
        value_per_positive=float(manager.policy_spec.get("positive_value", 100.0)),
        cost_per_selected_call=float(manager.policy_spec.get("call_cost", 5.0)),
    )

    dur_rows = [r for r in joined if r.get("observed_duration_sec") is not None]
    reg_m = (
        compute_regression_metrics(
            [float(r["observed_duration_sec"]) for r in dur_rows],
            [float(r["predicted_duration_sec"]) for r in dur_rows],
        )
        if dur_rows
        else None
    )

    alerts: list[dict[str, Any]] = []
    min_pos = config.monitoring.alerts.labeled_min_positives
    sufficient_pos = n_pos >= min_pos
    drop_pct = config.monitoring.alerts.labeled_relative_drop_pct
    ref_base = manager.reference_stats.get(
        "baseline_performance",
        manager.reference_stats.get("reference_metrics", {}),
    )
    ref_ap = ref_base.get("average_precision")
    ref_lift = ref_base.get("lift_at_20pct", ref_base.get("lift_at_capacity"))

    if sufficient_pos:
        if ref_ap is not None and float(ref_ap) > 0:
            ap_drop = 100.0 * (float(ref_ap) - ap) / float(ref_ap)
            if ap_drop > drop_pct:
                alerts.append(
                    {
                        "severity": "RETRAIN_REVIEW",
                        "rule": "labeled_ap_drop",
                        "message": (
                            f"AP dropped {ap_drop:.1f}% vs ref ({ap:.4f} vs {float(ref_ap):.4f}); "
                            "auto_retrain_triggered=False."
                        ),
                    }
                )
        if ref_lift is not None and pol_m["lift_at_capacity"] is not None and float(ref_lift) > 0:
            lift_drop = (
                100.0 * (float(ref_lift) - float(pol_m["lift_at_capacity"])) / float(ref_lift)
            )
            if lift_drop > drop_pct:
                alerts.append(
                    {
                        "severity": "RETRAIN_REVIEW",
                        "rule": "labeled_lift_drop",
                        "message": (
                            f"Lift dropped {lift_drop:.1f}% vs ref; auto_retrain_triggered=False."
                        ),
                    }
                )

    return {
        "joined_rows": len(joined),
        "positives": n_pos,
        "sufficient_positives": sufficient_pos,
        "min_positives_required": int(min_pos),
        "prevalence": round(float(n_pos / len(joined)), 6),
        "average_precision": round(ap, 6) if sufficient_pos else None,
        "brier_score": round(brier, 6) if sufficient_pos else None,
        "lift_at_capacity": (
            round(float(pol_m["lift_at_capacity"]), 6)
            if sufficient_pos and pol_m["lift_at_capacity"] is not None
            else None
        ),
        "offline_value": round(float(pol_m["offline_value"]), 2) if sufficient_pos else None,
        "mae_seconds": reg_m["mae_seconds"] if (sufficient_pos and reg_m is not None) else None,
        "alerts": alerts,
        "auto_retrain_triggered": False,
    }


def replay_natural_drift(
    dev_df: pd.DataFrame,
    manager: BundleManager,
    cfg: BankMarketingConfig | None = None,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Replay `calibration` and `policy_validation` in 1,000-row batches to show natural drift."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(dev_df, config)

    c0, _ = config.splits.partitions.calibration
    _, p1 = config.splits.partitions.policy_validation
    replay_df = dev_df.iloc[c0:p1].copy()
    batch_size = config.monitoring.replay_batch_size

    req_cols = list(manager.feature_schema["required_columns"])
    batch_summaries: list[dict[str, Any]] = []
    prior_reports: list[dict[str, Any]] = []
    delayed_labels: list[dict[str, Any]] = []

    for idx, start in enumerate(range(0, len(replay_df), batch_size)):
        chunk = replay_df.iloc[start : start + batch_size]
        payload_df = chunk[["record_id", *req_cols]].copy()
        bid = f"natural_replay_b{idx + 1}"
        rep = monitor_batch(
            payload_df,
            manager,
            config,
            batch_id=bid,
            prior_reports=prior_reports,
        )
        prior_reports.insert(0, rep)

        y_chunk = binary_target(
            chunk[config.dataset.target_column],
            positive_label=config.dataset.positive_label,
            negative_label=config.dataset.negative_label,
        )
        durs_chunk = pd.to_numeric(chunk[config.dataset.regression_target_column], errors="coerce")
        for res_row, y_val, dur_val in zip(
            rep["_scored_results"], y_chunk, durs_chunk, strict=True
        ):
            delayed_labels.append(
                {
                    "prediction_id": res_row["prediction_id"],
                    "record_id": res_row["record_id"],
                    "observed_y": int(y_val),
                    "observed_duration_sec": float(dur_val),
                }
            )

        batch_summaries.append(
            {
                "batch_id": bid,
                "rows": len(chunk),
                "valid_rows": rep["valid_rows"],
                "psi": rep["psi"],
                "jsd": rep["jsd"],
                "unseen_row_rate": rep["layer1_inputs"]["unseen_row_rate"],
                "anomaly_rate": rep["layer1_inputs"]["anomaly_rate"],
                "mean_probability": rep["layer2_outputs"]["mean_probability"],
                "alerts": rep["alerts"],
            }
        )

    matched = 0
    layer3: dict[str, Any] = {}
    if manager.store is not None:
        matched = manager.store.ingest_delayed_labels(delayed_labels)
        layer3 = evaluate_delayed_outcomes(
            manager.store, manager, config, limit=len(delayed_labels)
        )

    payload = {
        "scope": "natural_drift_replay_calibration_and_policy_validation_only",
        "batch_size": batch_size,
        "batches": batch_summaries,
        "delayed_labels_matched": matched,
        "layer3_delayed_outcomes": layer3,
        "formulas": DRIFT_FORMULAS,
    }
    target = output_path or (get_repo_root() / "reports" / "monitoring_replay_report.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
