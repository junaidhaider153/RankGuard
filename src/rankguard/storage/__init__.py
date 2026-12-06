"""Telemetry storage backends (Phase 6: LocalSQLiteStore default)."""

from __future__ import annotations

import os
from pathlib import Path

from rankguard.config import ACTIVE_BUNDLE
from rankguard.storage.base import TelemetryStore
from rankguard.storage.local_sqlite import LocalSQLiteStore


def get_telemetry_store(
    *,
    db_path: Path | str | None = None,
    default_bundle_version: str = ACTIVE_BUNDLE,
) -> TelemetryStore:
    """Instantiate configured telemetry store (`STORAGE_BACKEND=local`)."""
    backend = os.environ.get("STORAGE_BACKEND", "local").strip().lower()
    if backend != "local":
        raise ValueError(
            f"Unsupported STORAGE_BACKEND='{backend}' in Phases 1-7; only 'local' is enabled."
        )
    env_path = os.environ.get("LOCAL_SQLITE_PATH", "").strip()
    resolved_path: Path | str | None = db_path if db_path is not None else (env_path or None)
    return LocalSQLiteStore(resolved_path, default_bundle_version=default_bundle_version)


__all__ = ["LocalSQLiteStore", "TelemetryStore", "get_telemetry_store"]
