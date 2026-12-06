"""Local SQLite TelemetryStore implementation (default zero-secret backend)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rankguard.config import ACTIVE_BUNDLE, get_repo_root

DEFAULT_SQLITE_PATH = Path(".rankguard/telemetry.db")


class LocalSQLiteStore:
    """Zero-secret SQLite persistence for local CPU and Google Colab execution."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        default_bundle_version: str = ACTIVE_BUNDLE,
    ) -> None:
        self.db_path = (
            Path(db_path) if db_path is not None else (get_repo_root() / DEFAULT_SQLITE_PATH)
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._default_bundle_version = default_bundle_version
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            if str(self.db_path) != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    prediction_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    record_id INTEGER NOT NULL,
                    model_version TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    probability REAL NOT NULL,
                    threshold_positive INTEGER NOT NULL,
                    selected INTEGER NOT NULL,
                    predicted_duration_sec REAL NOT NULL,
                    anomaly_warning INTEGER NOT NULL,
                    scored_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pred_record_id ON prediction_logs(record_id);

                CREATE TABLE IF NOT EXISTS delayed_outcomes (
                    prediction_id TEXT PRIMARY KEY,
                    record_id INTEGER NOT NULL,
                    observed_y INTEGER NOT NULL,
                    observed_duration_sec REAL,
                    matured_at TEXT NOT NULL,
                    FOREIGN KEY (prediction_id) REFERENCES prediction_logs(prediction_id)
                );

                CREATE TABLE IF NOT EXISTS drift_reports (
                    report_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    valid_rows INTEGER NOT NULL,
                    rejected_rows INTEGER NOT NULL,
                    psi_json TEXT NOT NULL,
                    jsd_json TEXT NOT NULL,
                    layer1_json TEXT NOT NULL DEFAULT '{}',
                    alerts_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bundle_registry (
                    version TEXT PRIMARY KEY,
                    is_active INTEGER NOT NULL,
                    sha256_manifest TEXT NOT NULL,
                    rollback_reason TEXT NOT NULL,
                    activated_by TEXT NOT NULL DEFAULT 'system',
                    updated_at TEXT NOT NULL
                );
                """
            )
            cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(drift_reports)").fetchall()
            }
            if "layer1_json" not in cols:
                conn.execute(
                    "ALTER TABLE drift_reports ADD COLUMN layer1_json TEXT NOT NULL DEFAULT '{}'"
                )
            reg_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(bundle_registry)").fetchall()
            }
            if "activated_by" not in reg_cols:
                conn.execute(
                    "ALTER TABLE bundle_registry "
                    "ADD COLUMN activated_by TEXT NOT NULL DEFAULT 'system'"
                )
            cur = conn.execute(
                "SELECT version FROM bundle_registry WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if cur is None:
                now = datetime.now(UTC).isoformat()
                conn.execute(
                    """
                    INSERT OR REPLACE INTO bundle_registry
                    (version, is_active, sha256_manifest, rollback_reason, activated_by, updated_at)
                    VALUES (?, 1, ?, ?, ?, ?)
                    """,
                    (self._default_bundle_version, "", "initial_default", "system", now),
                )

    def log_predictions(self, batch_id: str, rows: list[dict[str, Any]]) -> None:
        """Persist scored prediction metadata (zero raw payloads)."""
        if not rows:
            return
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO prediction_logs (
                    prediction_id, batch_id, record_id, model_version, policy_version,
                    probability, threshold_positive, selected, predicted_duration_sec,
                    anomaly_warning, scored_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(r["prediction_id"]),
                        batch_id,
                        int(r["record_id"]),
                        str(r["model_version"]),
                        str(r["policy_version"]),
                        float(r["probability"]),
                        int(bool(r["threshold_positive"])),
                        int(bool(r.get("selected", False))),
                        float(r["predicted_duration_sec"]),
                        int(bool(r.get("anomaly_warning", False))),
                        str(r.get("scored_at", now)),
                    )
                    for r in rows
                ],
            )

    def ingest_delayed_labels(self, labels: list[dict[str, Any]]) -> int:
        """Join delayed labels onto prediction_logs by `prediction_id` or `record_id`."""
        if not labels:
            return 0
        now = datetime.now(UTC).isoformat()
        matched = 0
        with self._connect() as conn:
            for item in labels:
                pred_id = item.get("prediction_id")
                rid = item.get("record_id")
                if pred_id is None and rid is not None:
                    row = conn.execute(
                        "SELECT prediction_id FROM prediction_logs WHERE record_id = ? "
                        "ORDER BY scored_at DESC LIMIT 1",
                        (int(rid),),
                    ).fetchone()
                    if row is not None:
                        pred_id = str(row["prediction_id"])
                if pred_id is None:
                    continue
                exists = conn.execute(
                    "SELECT prediction_id, record_id FROM prediction_logs WHERE prediction_id = ?",
                    (str(pred_id),),
                ).fetchone()
                if exists is None:
                    continue
                conn.execute(
                    """
                    INSERT OR REPLACE INTO delayed_outcomes (
                        prediction_id, record_id, observed_y, observed_duration_sec, matured_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        str(pred_id),
                        int(exists["record_id"]),
                        int(item["observed_y"]),
                        (
                            float(item["observed_duration_sec"])
                            if item.get("observed_duration_sec") is not None
                            else None
                        ),
                        str(item.get("matured_at", now)),
                    ),
                )
                matched += 1
        return matched

    def get_joined_outcomes(self, limit: int = 5000) -> list[dict[str, Any]]:
        """Return joined prediction + matured-outcome records."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    p.prediction_id,
                    p.batch_id,
                    p.record_id,
                    p.model_version,
                    p.policy_version,
                    p.probability,
                    p.selected,
                    p.predicted_duration_sec,
                    d.observed_y,
                    d.observed_duration_sec,
                    d.matured_at
                FROM delayed_outcomes d
                JOIN prediction_logs p ON p.prediction_id = d.prediction_id
                ORDER BY d.matured_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_drift_report(self, report: dict[str, Any]) -> None:
        """Persist a drift report JSON record."""
        now = datetime.now(UTC).isoformat()
        report_id = str(report.get("report_id") or f"{report['batch_id']}_{now}")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO drift_reports (
                    report_id, batch_id, model_version, valid_rows, rejected_rows,
                    psi_json, jsd_json, layer1_json, alerts_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    str(report["batch_id"]),
                    str(report["model_version"]),
                    int(report["valid_rows"]),
                    int(report["rejected_rows"]),
                    json.dumps(report.get("psi", {}), sort_keys=True),
                    json.dumps(report.get("jsd", {}), sort_keys=True),
                    json.dumps(report.get("layer1_inputs", {}), sort_keys=True),
                    json.dumps(report.get("alerts", []), sort_keys=True),
                    str(report.get("created_at", now)),
                ),
            )

    def get_drift_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve recent drift reports."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM drift_reports ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "report_id": r["report_id"],
                    "batch_id": r["batch_id"],
                    "model_version": r["model_version"],
                    "valid_rows": r["valid_rows"],
                    "rejected_rows": r["rejected_rows"],
                    "psi": json.loads(r["psi_json"]),
                    "jsd": json.loads(r["jsd_json"]),
                    "layer1_inputs": json.loads(r["layer1_json"]),
                    "alerts": json.loads(r["alerts_json"]),
                    "created_at": r["created_at"],
                }
            )
        return out

    def get_active_bundle_version(self) -> str:
        """Return currently active bundle version."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT version FROM bundle_registry WHERE is_active = 1 LIMIT 1"
            ).fetchone()
        return str(row["version"]) if row is not None else self._default_bundle_version

    def set_active_bundle_version(
        self,
        version: str,
        reason: str,
        *,
        sha256_manifest: str = "",
        activated_by: str = "system",
    ) -> None:
        """Activate `version` atomically inside a SQLite transaction."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("UPDATE bundle_registry SET is_active = 0")
            conn.execute(
                """
                INSERT OR REPLACE INTO bundle_registry
                (version, is_active, sha256_manifest, rollback_reason, activated_by, updated_at)
                VALUES (?, 1, ?, ?, ?, ?)
                """,
                (version, sha256_manifest, reason, activated_by, now),
            )

    def cleanup_old_records(
        self, *, older_than_days: int = 30, dry_run: bool = False
    ) -> dict[str, Any]:
        """Delete matured outcomes, prediction logs, and drift reports older than cutoff (S-11)."""
        if older_than_days < 0:
            raise ValueError(f"older_than_days must be >= 0, got {older_than_days}.")
        cutoff = (datetime.now(UTC) - timedelta(days=older_than_days)).isoformat()
        with self._connect() as conn:
            stale_delayed = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM delayed_outcomes
                    WHERE matured_at < ?
                       OR prediction_id IN (
                           SELECT prediction_id FROM prediction_logs WHERE scored_at < ?
                       )
                    """,
                    (cutoff, cutoff),
                ).fetchone()[0]
            )
            stale_preds = int(
                conn.execute(
                    "SELECT COUNT(*) FROM prediction_logs WHERE scored_at < ?",
                    (cutoff,),
                ).fetchone()[0]
            )
            stale_drifts = int(
                conn.execute(
                    "SELECT COUNT(*) FROM drift_reports WHERE created_at < ?",
                    (cutoff,),
                ).fetchone()[0]
            )
            if not dry_run:
                conn.execute(
                    """
                    DELETE FROM delayed_outcomes
                    WHERE matured_at < ?
                       OR prediction_id IN (
                           SELECT prediction_id FROM prediction_logs WHERE scored_at < ?
                       )
                    """,
                    (cutoff, cutoff),
                )
                conn.execute("DELETE FROM prediction_logs WHERE scored_at < ?", (cutoff,))
                conn.execute("DELETE FROM drift_reports WHERE created_at < ?", (cutoff,))
        return {
            "cutoff_utc": cutoff,
            "older_than_days": older_than_days,
            "dry_run": dry_run,
            "deleted_delayed_outcomes": stale_delayed,
            "deleted_prediction_logs": stale_preds,
            "deleted_drift_reports": stale_drifts,
        }
