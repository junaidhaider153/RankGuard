"""Command-line interface for RankGuard (acquire, score-batch, monitor, chaos-run, rollback)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any

import pandas as pd

try:
    import typer
except ImportError as exc:
    raise ImportError(
        "RankGuard CLI requires optional 'typer' dependency. "
        'Install with `pip install "rankguard[train]"` (or `pip install -r requirements.txt`).'
    ) from exc

from rankguard.chaos import run_all_chaos_drills
from rankguard.config import get_repo_root, load_bank_marketing_config
from rankguard.data import acquire_dataset, load_dev_data
from rankguard.monitor import monitor_batch
from rankguard.predict import BundleManager
from rankguard.storage import get_telemetry_store
from rankguard.validation import DataContractError, FrozenError, SplitContractError

app = typer.Typer(
    name="rankguard",
    help="RankGuard — CPU-only, policy-aware tabular ML engine.",
    no_args_is_help=True,
)


def _read_csv_records_preserving_types(
    csv_path: Path,
    *,
    numeric_fields: set[str],
) -> list[dict[str, Any]]:
    """Read CSV rows without coercing a whole column to string on single-row type errors."""
    text = csv_path.read_text(encoding="utf-8")
    first_line = text.splitlines()[0] if text.splitlines() else ""
    delim = ";" if ";" in first_line and "," not in first_line else ","
    records: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delim)
        for row in reader:
            parsed: dict[str, Any] = {}
            for k, v in row.items():
                if k is None:
                    continue
                if v == "" or v is None:
                    parsed[k] = None
                elif k in numeric_fields or k == "record_id":
                    try:
                        fval = float(v)
                        parsed[k] = int(fval) if fval.is_integer() and k == "record_id" else fval
                    except ValueError:
                        parsed[k] = v
                else:
                    parsed[k] = v
            records.append(parsed)
    return records


@app.command()
def acquire(
    csv_path: Annotated[
        Path | None,
        typer.Option(
            "--csv-path",
            help="Optional local path to manually downloaded bank-additional-full.csv.",
        ),
    ] = None,
    force_download: Annotated[
        bool,
        typer.Option(
            "--force-download",
            help="Force re-download from UCI even if the local CSV already exists.",
        ),
    ] = False,
    i_understand_invalidates_freeze: Annotated[
        bool,
        typer.Option(
            "--i-understand-this-invalidates-the-freeze",
            help="Explicitly allow re-acquisition even after a model freeze exists.",
        ),
    ] = False,
    verify_only: Annotated[
        bool,
        typer.Option(
            "--verify-only",
            help=(
                "Rebuild dev.parquet and verify hashes against committed manifests "
                "without modifying manifests or writing sealed holdout data."
            ),
        ),
    ] = False,
) -> None:
    """Acquire, SHA-256 verify, manifest, and seal the UCI Bank Marketing dataset."""
    root = get_repo_root()
    cfg = load_bank_marketing_config()
    try:
        result = acquire_dataset(
            cfg,
            root=root,
            raw_csv_path=csv_path,
            force_download=force_download,
            allow_invalidate_freeze=i_understand_invalidates_freeze,
            verify_only=verify_only,
        )
    except (DataContractError, SplitContractError, FrozenError) as exc:
        typer.secho(f"ERROR: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Acquisition mode : {result.acquisition_mode}")
    typer.echo(f"Raw CSV          : {result.raw_csv_path}")
    typer.echo(f"SHA-256 verified : {result.sha256} ({result.byte_size} bytes)")
    typer.echo(f"Development rows : {result.dev_rows} -> {result.dev_parquet_path}")
    if result.acquisition_mode == "verify_only":
        typer.echo(
            "Sealed final test: skipped (verify-only left manifests & sealed block untouched)"
        )
    else:
        typer.echo(f"Sealed final test: written to {result.sealed_parquet_path} (locked)")
    typer.echo(f"Data manifest    : {result.data_manifest_path}")
    typer.echo(f"Split manifest   : {result.split_manifest_path}")


@app.command("score-batch")
def score_batch_cmd(
    input_path: Annotated[Path, typer.Option("--input", help="Input CSV file to score.")],
    output_path: Annotated[Path, typer.Option("--output", help="Predictions output CSV.")],
    errors_path: Annotated[Path, typer.Option("--errors", help="Validation errors CSV.")],
    bundle_version: Annotated[
        str | None,
        typer.Option("--bundle-version", help="Optional explicit bundle version."),
    ] = None,
    capacity_override: Annotated[
        float | None,
        typer.Option(
            "--capacity-override", help="Optional capacity fraction override in [0, 0.5]."
        ),
    ] = None,
) -> None:
    """Score a CSV batch and write predictions and validation errors with zero silent row loss."""
    if not input_path.is_file():
        typer.secho(f"ERROR: Input CSV not found: {input_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    store = get_telemetry_store()
    mgr = BundleManager(store=store)
    if not mgr.load(version=bundle_version):
        typer.secho(f"ERROR: Bundle not ready: {mgr.status_reason}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    numeric_fields = set(mgr.feature_schema.get("numeric_columns", []))
    records = _read_csv_records_preserving_types(input_path, numeric_fields=numeric_fields)
    res = mgr.score_batch(records, capacity_override=capacity_override)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path.parent.mkdir(parents=True, exist_ok=True)

    pred_cols = [
        "row_index",
        "record_id",
        "prediction_id",
        "subscription_probability",
        "threshold_positive",
        "rank",
        "selected",
        "predicted_duration_seconds",
        "anomaly_warning",
        "warnings",
    ]
    pred_rows = [{**r, "warnings": ";".join(r["warnings"])} for r in res["results"]]
    pd.DataFrame(pred_rows, columns=pred_cols).to_csv(output_path, index=False)

    err_cols = ["row_index", "record_id", "field", "code", "message"]
    pd.DataFrame(res["errors"], columns=err_cols).to_csv(errors_path, index=False)

    typer.echo(
        f"Scored {res['valid_count']}/{res['total_rows']} valid rows "
        f"(rejected={res['rejected_count']}, selected={res['selected_count']}) -> {output_path}"
    )


@app.command()
def monitor(
    batch_path: Annotated[Path, typer.Option("--batch", help="CSV batch to monitor.")],
    batch_id: Annotated[
        str | None, typer.Option("--batch-id", help="Optional batch identifier.")
    ] = None,
) -> None:
    """Run three-layer drift monitoring on a batch CSV."""
    if not batch_path.is_file():
        typer.secho(f"ERROR: Batch CSV not found: {batch_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    store = get_telemetry_store()
    mgr = BundleManager(store=store)
    if not mgr.load():
        typer.secho(f"ERROR: Bundle not ready: {mgr.status_reason}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    numeric_fields = set(mgr.feature_schema.get("numeric_columns", []))
    records = _read_csv_records_preserving_types(batch_path, numeric_fields=numeric_fields)
    rep = monitor_batch(records, mgr, batch_id=batch_id, store=store)
    summary = {k: v for k, v in rep.items() if not k.startswith("_")}
    typer.echo(json.dumps(summary, indent=2))


@app.command("chaos-run")
def chaos_run(
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Markdown scorecard output path."),
    ] = None,
    incident_log: Annotated[
        Path | None,
        typer.Option("--incident-log", help="Incident CSV output path."),
    ] = None,
    postmortems: Annotated[
        Path | None,
        typer.Option("--postmortems", help="Postmortems Markdown output path."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for drills.")] = 42,
) -> None:
    """Execute all 22 seeded failure drills (D01-D22) and write the Markdown scorecard."""
    cfg = load_bank_marketing_config()
    dev_df = load_dev_data(cfg)
    store = get_telemetry_store()
    mgr = BundleManager(store=store, bank_cfg=cfg)
    if not mgr.load():
        typer.secho(f"ERROR: Bundle not ready: {mgr.status_reason}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    resolved_inc = (
        incident_log
        if incident_log is not None
        else (output.parent / "incident_log.csv" if output is not None else None)
    )
    resolved_pm = (
        postmortems
        if postmortems is not None
        else (output.parent / "postmortems.md" if output is not None else None)
    )
    res = run_all_chaos_drills(
        dev_df,
        mgr,
        cfg,
        scorecard_path=output,
        incident_csv_path=resolved_inc,
        postmortems_path=resolved_pm,
        seed=seed,
    )
    typer.echo(
        f"Chaos scorecard: {res['passed_drills']}/{res['total_drills']} passed "
        f"-> {res['scorecard_md']}"
    )


@app.command()
def rollback(
    to_version: Annotated[
        str,
        typer.Option(
            "--to-version",
            help="Target prior production bundle version (e.g. v1.0.0; v0.9.0 is drill_only).",
        ),
    ],
    reason: Annotated[
        str,
        typer.Option("--reason", help="Audit reason for rolling back."),
    ] = "cli_rollback",
    allow_drill_only: Annotated[
        bool,
        typer.Option(
            "--allow-drill-only",
            help="Explicitly permit drill_only bundles for non-production drills.",
        ),
    ] = False,
) -> None:
    """Roll back the active model bundle pointer and verify readiness."""
    store = get_telemetry_store()
    mgr = BundleManager(store=store)
    try:
        ok = mgr.rollback(to_version, reason, activated_by="cli", allow_drill_only=allow_drill_only)
    except (RuntimeError, ValueError) as exc:
        typer.secho(f"ERROR: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    if not ok:
        typer.secho(
            f"ERROR: Rollback failed readiness ({mgr.status_reason})", fg=typer.colors.RED, err=True
        )
        raise typer.Exit(code=1)
    typer.echo(json.dumps(mgr.health_payload(), indent=2))


@app.command("cleanup-telemetry")
def cleanup_telemetry(
    older_than_days: Annotated[
        int,
        typer.Option("--older-than-days", help="Delete telemetry records older than N days."),
    ] = 30,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Report counts without deleting rows."),
    ] = False,
) -> None:
    """Prune expired prediction/outcome/drift records from LocalSQLiteStore (S-11)."""
    store = get_telemetry_store()
    summary = store.cleanup_old_records(older_than_days=older_than_days, dry_run=dry_run)
    typer.echo(json.dumps(summary, indent=2))


@app.command()
def handover() -> None:
    """Build the cross-platform handover ZIP via scripts/make_handover.py."""
    root = get_repo_root()
    script = root / "scripts" / "make_handover.py"
    if not script.is_file():
        typer.secho(f"ERROR: handover script not found at {script}.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.stdout:
        typer.echo(proc.stdout.rstrip())
    if proc.stderr:
        typer.echo(proc.stderr.rstrip(), err=True)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


if __name__ == "__main__":
    app()
