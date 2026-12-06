"""Integration tests for all 16 seeded chaos drills and `rankguard chaos-run` CLI."""

from __future__ import annotations

import pandas as pd
import pytest
from typer.testing import CliRunner

from rankguard.chaos import INCIDENT_LOG_COLUMNS, run_all_chaos_drills
from rankguard.cli import app as cli_app
from rankguard.config import get_repo_root, load_configs
from rankguard.data import load_dev_data
from rankguard.predict import BundleManager


@pytest.mark.req("OPS-001", "OPS-002", "OPS-006", "OPS-008", "NFR-001")
@pytest.mark.needs_data
def test_all_16_chaos_drills_and_cli_scorecard(tmp_path) -> None:
    cfg, pol_cfg = load_configs()
    dev_df = load_dev_data(cfg)
    mgr = BundleManager(
        bundles_root=get_repo_root() / "artifacts",
        bank_cfg=cfg,
        policy_cfg=pol_cfg,
    )
    assert mgr.load("v1.0.0")

    scorecard_p = tmp_path / "chaos_scorecard.md"
    incident_p = tmp_path / "incident_log.csv"
    postmortem_p = tmp_path / "postmortems.md"

    res = run_all_chaos_drills(
        dev_df,
        mgr,
        cfg,
        scorecard_path=scorecard_p,
        incident_csv_path=incident_p,
        postmortems_path=postmortem_p,
        seed=42,
    )
    assert res["total_drills"] == 16
    assert res["passed_drills"] == 16
    assert "D05" in res["non_helpful_fixes"]
    assert "D11" in res["non_helpful_fixes"]

    inc_df = pd.read_csv(incident_p)
    assert len(inc_df) == 16
    assert list(inc_df.columns) == list(INCIDENT_LOG_COLUMNS)
    assert (inc_df["fix_helped"] == False).sum() >= 2  # noqa: E712
    d15_row = inc_df.loc[inc_df["drill_id"] == "D15"].iloc[0]
    assert "process_rss=" in str(d15_row["observed_symptom"])
    assert "peak_traced_ram=" in str(d15_row["observed_symptom"])

    pm_text = postmortem_p.read_text(encoding="utf-8")
    assert "## Postmortem 1:" in pm_text
    assert "## Postmortem 2:" in pm_text
    assert scorecard_p.is_file()
    sc_json_p = tmp_path / "chaos_scorecard.json"
    assert sc_json_p.is_file()
    sc_json = __import__("json").loads(sc_json_p.read_text(encoding="utf-8"))
    assert sc_json["total_drills"] == 16 and sc_json["passed_drills"] == 16
    assert len(sc_json["drills"]) == 16

    # Also test CLI command `rankguard chaos-run` writing to tmp scorecard path
    runner = CliRunner()
    cli_sc = tmp_path / "cli_scorecard.md"
    cli_res = runner.invoke(
        cli_app,
        ["chaos-run", "--seed", "42", "--output", str(cli_sc)],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert "16/16 passed" in cli_res.output
    assert cli_sc.is_file()
