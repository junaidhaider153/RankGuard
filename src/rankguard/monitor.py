"""Three-layer drift monitoring: PSI, TVD/JSD, consecutive alert rules, and natural replay."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rankguard.config import (
    BankMarketingConfig,
    get_repo_root,
    load_bank_marketing_config,
    load_trusted_monitoring_reference,
    write_json_lf,
)
from rankguard.evaluate import average_precision, binary_target, brier_score
from rankguard.features import resolve_feature_columns
from rankguard.policy import evaluate_policy_metrics
from rankguard.predict import BundleManager
from rankguard.regression import compute_regression_metrics
from rankguard.storage.base import TelemetryStore
from rankguard.validation import assert_no_final_test_rows

logger = logging.getLogger("rankguard.monitor")

AUTO_RETRAIN_POLICY = "disabled_by_design"
DEFAULT_MONITORING_REF_PATH = Path("reports/monitoring_reference_stats.json")

ALERT_OWNERS: dict[str, str] = {
    "bundle_integrity": "ml_oncall",
    "schema_row_rejections": "data_eng",
    "psi_consecutive_batches": "ml_oncall",
    "near_constant_consecutive_batches": "ml_oncall",
    "missing_unknown_consecutive_batches": "data_eng",
    "labeled_ap_drop": "ml_lead",
    "labeled_lift_drop": "ml_lead",
}

DRIFT_FORMULAS: dict[str, str] = {
    "PSI": "sum((actual_i - expected_i) * ln(actual_i / expected_i)) with Laplace eps=1e-6",
    "TVD": "0.5 * sum(|p_i - q_i|) over reference + unknown + __unseen__ buckets (eps=1e-6)",
    "JSD": "0.5 * KL(P || M) + 0.5 * KL(Q || M), M = 0.5 * (P + Q) (eps=1e-6)",
    "NEAR_CONSTANT_NUMERIC": "Binary mode-vs-other JSD/TVD when reference mode share >= 0.90",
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


def _is_near_constant_numeric_ref(
    ref_q: Mapping[str, Any], *, share_threshold: float = 0.90
) -> bool:
    """Return True when a numeric reference entry is near-constant (degenerate quantiles)."""
    if bool(ref_q.get("is_near_constant", False)):
        return True
    if ref_q.get("mode_share") is not None and float(ref_q["mode_share"]) >= share_threshold:
        return True
    edges = ref_q.get("bin_edges", [])
    if len(edges) < 2:
        return True
    unique_cnt = len(set(float(x) for x in edges))
    if unique_cnt < 2:
        return True
    # Quantile edges dominated by identical endpoints (e.g., 10 zeros of 11 quantile points)
    median_val = ref_q.get("median", edges[len(edges) // 2])
    mode_edge_frac = sum(1 for x in edges if float(x) == float(median_val)) / len(edges)
    return mode_edge_frac >= share_threshold


def compute_near_constant_numeric_drift(
    actual_values: Sequence[float] | np.ndarray[Any, Any],
    mode_value: float,
    ref_mode_share: float,
    *,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute binary mode-vs-other TVD/JSD drift for near-constant numeric columns (S-10)."""
    act_arr = np.asarray(actual_values, dtype=float)
    act_arr = act_arr[np.isfinite(act_arr)]
    if act_arr.size == 0:
        return {
            "mode_value": float(mode_value),
            "ref_mode_share": round(float(ref_mode_share), 6),
            "actual_mode_share": 0.0,
            "mode_delta_pp": 0.0,
            "tvd": 0.0,
            "jsd": 0.0,
        }
    actual_mode_share = float(np.mean(act_arr == float(mode_value)))
    ref_dist = {
        "mode": max(0.0, min(1.0, float(ref_mode_share))),
        "non_mode": max(0.0, 1.0 - float(ref_mode_share)),
    }
    labels = pd.Series(["mode" if float(v) == float(mode_value) else "non_mode" for v in act_arr])
    d = compute_categorical_drift(labels, ref_dist, eps=eps)
    return {
        "mode_value": float(mode_value),
        "ref_mode_share": round(float(ref_mode_share), 6),
        "actual_mode_share": round(actual_mode_share, 6),
        "mode_delta_pp": round((actual_mode_share - float(ref_mode_share)) * 100.0, 3),
        "tvd": d["tvd"],
        "jsd": d["jsd"],
    }


def load_verified_monitoring_reference_stats(
    ref_path: Path | None = None,
    *,
    trusted_bundles_path: Path | None = None,
) -> dict[str, Any]:
    """Load `monitoring_reference_stats.json` via single-read SHA-256 verification (P2-2)."""
    pinned = load_trusted_monitoring_reference(trusted_bundles_path)
    expected_sha = pinned["file_sha256"]
    target = ref_path if ref_path is not None else get_repo_root() / pinned["path"]
    if not target.is_file():
        raise FileNotFoundError(f"Pinned monitoring reference stats missing at {target}.")
    raw_bytes = target.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(
            f"monitoring_reference_stats SHA-256 mismatch for {target}: "
            f"expected {expected_sha}, got {actual_sha}."
        )
    payload = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {target}.")
    return payload


def build_monitoring_reference_stats(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
    *,
    variant: str = "A_no_regime",
    baseline_metrics: dict[str, Any] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build monitoring-only reference stats from `train + calibration [0, 28831)` (S-10)."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(dev_df, config)
    t0, _ = config.splits.partitions.train
    _, c1 = config.splits.partitions.calibration
    ref_df = dev_df.iloc[t0:c1].copy()

    resolved = resolve_feature_columns(config, feature_set="set_a", variant=variant)
    n_bins = config.monitoring.psi_num_bins
    quantile_probs = np.linspace(0.0, 1.0, n_bins + 1)
    share_thresh = config.monitoring.alerts.near_constant_share_threshold

    numeric_refs: dict[str, Any] = {}
    for col in ("age", "previous", "pdays"):
        vals = pd.to_numeric(ref_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size == 0:
            continue
        uniq_vals, counts = np.unique(vals, return_counts=True)
        top_idx = int(np.argmax(counts))
        mode_val = float(uniq_vals[top_idx])
        mode_share = float(counts[top_idx] / vals.size)
        is_nc = mode_share >= share_thresh
        edges = np.quantile(vals, quantile_probs).tolist()
        uniq_edges = np.unique(np.asarray(edges, dtype=float))
        ref_probs: list[float] | None = None
        if not is_nc and uniq_edges.size >= 2:
            interior = uniq_edges[1:-1]
            full_edges = np.concatenate(([-np.inf], interior, [np.inf]))
            h_counts, _ = np.histogram(vals, bins=full_edges)
            ref_probs = [round(float(c / vals.size), 6) for c in h_counts]
        numeric_refs[col] = {
            "bin_edges": [float(x) for x in edges],
            "ref_probs": ref_probs,
            "is_near_constant": is_nc,
            "mode_value": mode_val,
            "mode_share": round(mode_share, 6),
            "min": float(np.min(vals)),
            "median": float(np.median(vals)),
            "p95": float(np.quantile(vals, 0.95)),
            "max": float(np.max(vals)),
        }

    categorical_refs: dict[str, Any] = {}
    for col in resolved.categorical_columns:
        vc = ref_df[col].astype(str).value_counts(normalize=True)
        categorical_refs[col] = {
            "distribution": {str(k): round(float(v), 6) for k, v in vc.items()},
            "unknown_rate": round(float(vc.get("unknown", 0.0)), 6),
            "null_rate": round(float(ref_df[col].isna().mean()), 6),
        }

    y_bin = (
        ref_df[config.dataset.target_column].astype(str) == config.dataset.positive_label
    ).astype(int)
    payload: dict[str, Any] = {
        "scope": "monitoring_only_not_for_training",
        "reference_partition": f"train_plus_calibration_[{t0},{c1})",
        "policy_note": (
            "Used solely as drift-monitoring baseline. Base classifier fits on train [0,24712) "
            "and calibrator fits on calibration [24712,28831)."
        ),
        "rows": int(len(ref_df)),
        "prevalence": round(float(y_bin.mean()), 6),
        "psi_num_bins": n_bins,
        "smoothing_epsilon": config.monitoring.smoothing_epsilon,
        "numeric_quantiles": numeric_refs,
        "categorical_distributions": categorical_refs,
        "baseline_performance": baseline_metrics or {},
    }
    if output_path is not None:
        write_json_lf(output_path, payload)
    return payload


def validate_alert_webhook_url(url: str) -> str:
    """Validate that an alert webhook URL uses strictly ``https://`` with a valid host."""
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("Alert webhook URL contains invalid control characters")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.netloc or not parsed.hostname:
        raise ValueError(
            f"Alert webhook URL must use https:// with a valid host; got scheme={parsed.scheme!r}"
        )
    return cleaned


def route_monitoring_alerts(
    alerts: Sequence[Mapping[str, Any]],
    *,
    batch_id: str,
    model_version: str,
    alert_sink_path: Path | None = None,
    webhook_url: str | None = None,
) -> int:
    """Route monitoring alerts to logger, JSONL file sink, and optional webhook (S-10)."""
    if not alerts:
        return 0
    routed = 0
    lines: list[str] = []
    ts = datetime.now(UTC).isoformat()
    for raw_alert in alerts:
        rule = str(raw_alert.get("rule", "unknown"))
        owner = str(raw_alert.get("owner") or ALERT_OWNERS.get(rule, "ml_oncall"))
        event = {
            "timestamp_utc": ts,
            "batch_id": batch_id,
            "model_version": model_version,
            "severity": str(raw_alert.get("severity", "WARN")),
            "owner": owner,
            "rule": rule,
            "message": str(raw_alert.get("message", "")),
        }
        if event["severity"] == "HARD_FAIL":
            logger.error("monitoring_alert %s", json.dumps(event))
        else:
            logger.warning("monitoring_alert %s", json.dumps(event))
        lines.append(json.dumps(event))
        routed += 1

    sink_env = os.environ.get("RANKGUARD_ALERT_LOG_PATH", "").strip()
    sink = alert_sink_path or (Path(sink_env) if sink_env else None)
    if sink is not None:
        sink.parent.mkdir(parents=True, exist_ok=True)
        with sink.open("a", encoding="utf-8", newline="\n") as handle:
            for line in lines:
                handle.write(line + "\n")

    raw_hook = (webhook_url or os.environ.get("RANKGUARD_ALERT_WEBHOOK_URL", "")).strip()
    if raw_hook:
        hook = validate_alert_webhook_url(raw_hook)
        try:
            req = urllib.request.Request(
                hook,
                data=json.dumps({"batch_id": batch_id, "alerts": list(alerts)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0):  # noqa: S310
                pass
        except Exception as exc:
            logger.warning("alert_webhook_failed batch_id=%s error=%s", batch_id, exc)
    return routed


def monitor_batch(
    batch_df: pd.DataFrame | Sequence[Mapping[str, Any]],
    manager: BundleManager,
    cfg: BankMarketingConfig | None = None,
    *,
    batch_id: str | None = None,
    prior_reports: Sequence[Mapping[str, Any]] | None = None,
    store: TelemetryStore | None = None,
    reference_stats: Mapping[str, Any] | None = None,
    alert_sink_path: Path | None = None,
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
            "near_constant_numeric_drift": {},
            "alerts": [
                {
                    "severity": "HARD_FAIL",
                    "owner": ALERT_OWNERS["bundle_integrity"],
                    "rule": "bundle_integrity",
                    "message": manager.status_reason,
                }
            ],
            "auto_retrain_policy": AUTO_RETRAIN_POLICY,
        }
        route_monitoring_alerts(
            report["alerts"],
            batch_id=bid,
            model_version=manager.active_version,
            alert_sink_path=alert_sink_path,
        )
        if active_store is not None:
            active_store.save_drift_report(report)
        return report

    t0 = time.perf_counter()
    scored = manager.score_batch(batch_df, batch_id=bid, log_telemetry=(active_store is not None))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw_df = pd.DataFrame(batch_df) if not isinstance(batch_df, pd.DataFrame) else batch_df
    valid_indices = [r["row_index"] for r in scored["results"]]
    valid_df = raw_df.iloc[valid_indices] if valid_indices else pd.DataFrame()

    ref_stats = reference_stats if reference_stats is not None else manager.reference_stats
    eps = config.monitoring.smoothing_epsilon
    alerts_cfg = config.monitoring.alerts

    psi_map: dict[str, float] = {}
    near_constant_map: dict[str, dict[str, float]] = {}
    quantiles_map: dict[str, dict[str, float]] = {}
    if len(valid_df) > 0:
        for col, ref_q in ref_stats.get("numeric_quantiles", {}).items():
            if col in valid_df.columns:
                vals = pd.to_numeric(valid_df[col], errors="coerce").dropna().to_numpy(dtype=float)
                if vals.size > 0:
                    quantiles_map[col] = {
                        "p50": round(float(np.median(vals)), 4),
                        "p95": round(float(np.quantile(vals, 0.95)), 4),
                    }
                    if _is_near_constant_numeric_ref(
                        ref_q, share_threshold=alerts_cfg.near_constant_share_threshold
                    ):
                        mode_val = float(
                            ref_q.get("mode_value", ref_q.get("median", ref_q["bin_edges"][0]))
                        )
                        mode_share = float(ref_q.get("mode_share", 0.995))
                        near_constant_map[col] = compute_near_constant_numeric_drift(
                            vals, mode_val, mode_share, eps=eps
                        )
                    else:
                        psi_val = compute_psi_from_ref_counts(
                            ref_q.get("ref_probs"), vals, bin_edges=ref_q["bin_edges"], eps=eps
                        )
                        psi_map[col] = round(psi_val, 6)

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
                "owner": ALERT_OWNERS["schema_row_rejections"],
                "rule": "schema_row_rejections",
                "message": f"{scored['rejected_count']} row(s) failed input contract.",
            }
        )

    # Numeric PSI > 0.20 for 2 consecutive batches (continuous features only)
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
                    "owner": ALERT_OWNERS["psi_consecutive_batches"],
                    "rule": "psi_consecutive_batches",
                    "columns": consec_psi,
                    "message": (
                        f"PSI > {alerts_cfg.psi_threshold} for 2 consecutive batches on "
                        f"{consec_psi}; auto_retrain_policy={AUTO_RETRAIN_POLICY}."
                    ),
                }
            )

    # Near-constant numeric regime shift via binary JSD > threshold for 2 consecutive batches
    high_nc_cols = [
        c
        for c, d in near_constant_map.items()
        if float(d.get("jsd", 0.0)) > alerts_cfg.near_constant_jsd_threshold
    ]
    if high_nc_cols and prev_report is not None:
        prev_nc = prev_report.get("layer1_inputs", {}).get("near_constant_numeric_drift", {})
        consec_nc = [
            c
            for c in high_nc_cols
            if float(prev_nc.get(c, {}).get("jsd", 0.0)) > alerts_cfg.near_constant_jsd_threshold
        ]
        if consec_nc:
            alerts.append(
                {
                    "severity": "INFO",
                    "owner": ALERT_OWNERS["near_constant_consecutive_batches"],
                    "rule": "near_constant_consecutive_batches",
                    "columns": consec_nc,
                    "message": (
                        f"Binary regime JSD > {alerts_cfg.near_constant_jsd_threshold} on "
                        f"near-constant numeric column(s) {consec_nc}; "
                        f"auto_retrain_policy={AUTO_RETRAIN_POLICY}."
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
                    "owner": ALERT_OWNERS["missing_unknown_consecutive_batches"],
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
            "near_constant_numeric_drift": near_constant_map,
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
        "auto_retrain_policy": AUTO_RETRAIN_POLICY,
        "formulas": DRIFT_FORMULAS,
        "_scored_results": scored["results"],
    }
    route_monitoring_alerts(
        alerts,
        batch_id=bid,
        model_version=str(scored["model_version"]),
        alert_sink_path=alert_sink_path,
    )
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
        return {
            "joined_rows": 0,
            "positives": 0,
            "alerts": [],
            "auto_retrain_policy": AUTO_RETRAIN_POLICY,
        }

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
                        "owner": ALERT_OWNERS["labeled_ap_drop"],
                        "rule": "labeled_ap_drop",
                        "message": (
                            f"AP dropped {ap_drop:.1f}% vs ref ({ap:.4f} vs {float(ref_ap):.4f}); "
                            f"auto_retrain_policy={AUTO_RETRAIN_POLICY}."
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
                        "owner": ALERT_OWNERS["labeled_lift_drop"],
                        "rule": "labeled_lift_drop",
                        "message": (
                            f"Lift dropped {lift_drop:.1f}% vs ref; "
                            f"auto_retrain_policy={AUTO_RETRAIN_POLICY}."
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
        "auto_retrain_policy": AUTO_RETRAIN_POLICY,
    }


def replay_policy_validation_against_monitoring_ref(
    dev_df: pd.DataFrame,
    manager: BundleManager,
    cfg: BankMarketingConfig | None = None,
    *,
    monitoring_ref: Mapping[str, Any] | None = None,
    output_path: Path | None = None,
    alert_sink_path: Path | None = None,
    trusted_bundles_path: Path | None = None,
) -> dict[str, Any]:
    """Replay `policy_validation` against `train+calibration` monitoring reference (S-10)."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(dev_df, config)
    pinned_ref = get_repo_root() / DEFAULT_MONITORING_REF_PATH
    if monitoring_ref is not None:
        ref_stats: Mapping[str, Any] = monitoring_ref
    elif pinned_ref.is_file():
        ref_stats = load_verified_monitoring_reference_stats(
            pinned_ref, trusted_bundles_path=trusted_bundles_path
        )
    else:
        ref_stats = build_monitoring_reference_stats(dev_df, config)
    p0, p1 = config.splits.partitions.policy_validation
    pol_df = dev_df.iloc[p0:p1].copy()
    batch_size = config.monitoring.replay_batch_size
    req_cols = list(manager.feature_schema["required_columns"])

    batch_summaries: list[dict[str, Any]] = []
    prior_reports: list[dict[str, Any]] = []
    for idx, start in enumerate(range(0, len(pol_df), batch_size)):
        chunk = pol_df.iloc[start : start + batch_size]
        payload_df = chunk[["record_id", *req_cols]].copy()
        bid = f"pol_val_mon_b{idx + 1}"
        rep = monitor_batch(
            payload_df,
            manager,
            config,
            batch_id=bid,
            prior_reports=prior_reports,
            reference_stats=ref_stats,
            alert_sink_path=alert_sink_path,
        )
        prior_reports.insert(0, rep)
        batch_summaries.append(
            {
                "batch_id": bid,
                "rows": len(chunk),
                "valid_rows": rep["valid_rows"],
                "psi": rep["psi"],
                "near_constant_numeric_drift": rep["layer1_inputs"]["near_constant_numeric_drift"],
                "jsd": rep["jsd"],
                "alerts": rep["alerts"],
                "auto_retrain_policy": rep["auto_retrain_policy"],
            }
        )

    payload = {
        "scope": "policy_validation_vs_train_plus_calibration_monitoring_reference",
        "reference_partition": ref_stats.get("reference_partition"),
        "batch_size": batch_size,
        "batches": batch_summaries,
        "auto_retrain_policy": AUTO_RETRAIN_POLICY,
        "formulas": DRIFT_FORMULAS,
    }
    if output_path is not None:
        write_json_lf(output_path, payload)
    return payload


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
    write_json_lf(target, payload)
    return payload
