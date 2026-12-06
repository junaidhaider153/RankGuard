"""TelemetryStore protocol for local SQLite (and future optional cloud adapters)."""

from __future__ import annotations

from typing import Any, Protocol


class TelemetryStore(Protocol):
    """Persistence contract for predictions, delayed labels, drift reports, and bundle state."""

    def log_predictions(self, batch_id: str, rows: list[dict[str, Any]]) -> None:
        """Persist scored prediction metadata (no raw input payloads)."""
        ...

    def ingest_delayed_labels(self, labels: list[dict[str, Any]]) -> int:
        """Upsert matured outcomes and return count matched to logged predictions."""
        ...

    def get_joined_outcomes(self, limit: int = 5000) -> list[dict[str, Any]]:
        """Return joined prediction + matured-outcome rows ordered by matured_at."""
        ...

    def save_drift_report(self, report: dict[str, Any]) -> None:
        """Persist a monitoring/drift report."""
        ...

    def get_drift_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent drift reports in reverse chronological order."""
        ...

    def get_active_bundle_version(self) -> str:
        """Return the currently active model bundle version."""
        ...

    def set_active_bundle_version(
        self,
        version: str,
        reason: str,
        *,
        sha256_manifest: str = "",
        activated_by: str = "system",
    ) -> None:
        """Atomically update the active bundle version pointer with an audit reason."""
        ...

    def cleanup_old_records(
        self, *, older_than_days: int = 30, dry_run: bool = False
    ) -> dict[str, Any]:
        """Prune telemetry rows older than `older_than_days` (preserving bundle_registry)."""
        ...
