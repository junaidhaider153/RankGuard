"""Integration parity tests: notebook/package == CLI == API single == API batch <= 1e-6."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rankguard.api import create_app
from rankguard.cli import app as cli_app
from rankguard.config import ACTIVE_BUNDLE, get_repo_root, load_configs
from rankguard.data import load_dev_data
from rankguard.features import resolve_feature_columns
from rankguard.policy import select_batch
from rankguard.predict import BundleManager
from rankguard.regression import apply_bias_handling
from rankguard.storage.local_sqlite import LocalSQLiteStore


def _dev_records(n: int = 25) -> list[dict]:
    cfg, _ = load_configs()
    dev_df = load_dev_data(cfg)
    p0, _ = cfg.splits.partitions.policy_validation
    cols = list(resolve_feature_columns(cfg, variant="A_no_regime").input_columns)
    sub = dev_df.iloc[p0 : p0 + n]
    out = []
    for _, row in sub.iterrows():
        rec = {"record_id": int(row["record_id"])}
        for c in cols:
            v = row[c]
            rec[c] = v.item() if hasattr(v, "item") else v
        out.append(rec)
    return out


@pytest.mark.req("FEAT-005", "SVC-008")
@pytest.mark.needs_data
def test_bundle_direct_vs_service_and_reordered_columns_parity(tmp_path) -> None:
    cfg, pol_cfg = load_configs()
    root = get_repo_root()
    mgr = BundleManager(bundles_root=root / "artifacts", bank_cfg=cfg, policy_cfg=pol_cfg)
    assert mgr.load(version="v1.0.0"), f"Failed to load bundle: {mgr.status_reason}"

    records = _dev_records(25)
    req_cols = list(mgr.feature_schema["required_columns"])
    df = pd.DataFrame(records)[req_cols]

    # Direct reloaded artifact computation (same path as notebooks)
    raw_probs = mgr.calibrator.predict_proba(df)[:, 1]
    raw_durs = apply_bias_handling(
        mgr.reg_pipeline.predict(df),
        method=mgr.reg_metadata.get("chosen_bias_handling", "none"),
        scale_factor=float(mgr.reg_metadata.get("scale_factor_fit_on_train_residuals", 1.0)),
        duan_smear_factor=float(mgr.reg_metadata.get("duan_smear_factor_fit_on_train", 1.0)),
    )
    direct_sel = select_batch(
        [r["record_id"] for r in records],
        raw_probs,
        rule=mgr.policy_spec["default_rule"],
        capacity_fraction=float(mgr.policy_spec["capacity_fraction"]),
        fixed_threshold=float(mgr.policy_spec["decision_threshold"]),
        value_per_positive=float(mgr.policy_spec["positive_value"]),
        cost_per_selected_call=float(mgr.policy_spec["call_cost"]),
        predicted_durations=raw_durs,
    )

    # Package Batch
    pkg_batch = mgr.score_batch(records, log_telemetry=False)
    assert pkg_batch["valid_count"] == 25

    # Reordered keys Batch
    reordered = [{k: r[k] for k in reversed(list(r.keys()))} for r in records]
    reordered_batch = mgr.score_batch(reordered, log_telemetry=False)

    # API batch & single
    client = TestClient(create_app(manager=mgr))
    api_batch = client.post("/predict-batch", json={"records": records}).json()
    api_single_0 = client.post("/predict", json=records[0]).json()
    api_single_last = client.post("/predict", json=records[-1]).json()

    # CLI score-batch
    in_csv = tmp_path / "in.csv"
    out_csv = tmp_path / "out.csv"
    err_csv = tmp_path / "err.csv"
    pd.DataFrame(records).to_csv(in_csv, index=False)

    store = LocalSQLiteStore(db_path=tmp_path / "cli_parity.db")
    assert store.get_active_bundle_version() == ACTIVE_BUNDLE

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "score-batch",
            "--input",
            str(in_csv),
            "--output",
            str(out_csv),
            "--errors",
            str(err_csv),
            "--bundle-version",
            "v1.0.0",
        ],
    )
    assert res.exit_code == 0, res.output
    cli_df = pd.read_csv(out_csv)
    assert len(cli_df) == 25
    assert len(pd.read_csv(err_csv)) == 0

    for i in range(25):
        p_direct = float(raw_probs[i])
        p_pkg = float(pkg_batch["results"][i]["subscription_probability"])
        p_reord = float(reordered_batch["results"][i]["subscription_probability"])
        p_api = float(api_batch["results"][i]["subscription_probability"])
        p_cli = float(cli_df.loc[i, "subscription_probability"])

        assert abs(p_direct - p_pkg) <= 1e-6
        assert abs(p_pkg - p_reord) <= 1e-6
        assert abs(p_pkg - p_api) <= 1e-6
        assert abs(p_pkg - p_cli) <= 1e-6

        d_direct = float(raw_durs[i])
        d_api = float(api_batch["results"][i]["predicted_duration_seconds"])
        d_cli = float(cli_df.loc[i, "predicted_duration_seconds"])
        assert abs(d_direct - d_api) <= 1e-4
        assert abs(d_api - d_cli) <= 1e-4

        assert pkg_batch["results"][i]["rank"] == api_batch["results"][i]["rank"]
        assert pkg_batch["results"][i]["selected"] == api_batch["results"][i]["selected"]
        assert bool(pkg_batch["results"][i]["selected"]) == bool(cli_df.loc[i, "selected"])

    assert abs(float(api_single_0["subscription_probability"]) - float(raw_probs[0])) <= 1e-6
    assert abs(float(api_single_last["subscription_probability"]) - float(raw_probs[-1])) <= 1e-6

    # Rank order matches direct select_batch
    pkg_selected = {r["record_id"] for r in pkg_batch["results"] if r["selected"]}
    direct_selected = set(direct_sel.queue.loc[direct_sel.queue["selected"], "record_id"].tolist())
    assert pkg_selected == direct_selected
