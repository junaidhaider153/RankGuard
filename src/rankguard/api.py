"""FastAPI inference, readiness, batch-contract, and rollback endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from rankguard.predict import BundleManager
from rankguard.storage import get_telemetry_store
from rankguard.storage.base import TelemetryStore
from rankguard.validation import validate_inference_records


class BatchPredictRequest(BaseModel):
    """Outer envelope for `POST /predict-batch`."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]]
    capacity_override: float | None = Field(default=None, ge=0.0, le=0.5)


class ActivateBundleRequest(BaseModel):
    """Payload for `POST /bundles/activate` rollback/switch endpoint."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    reason: str = Field(default="manual_rollback", min_length=1)


def create_app(
    manager: BundleManager | None = None,
    *,
    bundles_root: Path | None = None,
    store: TelemetryStore | None = None,
) -> FastAPI:
    """Create a configured FastAPI application backed by a `BundleManager`."""
    if manager is None:
        resolved_store = store or get_telemetry_store()
        active_mgr = BundleManager(bundles_root=bundles_root, store=resolved_store)
        active_mgr.load()
    else:
        active_mgr = manager

    app = FastAPI(
        title="RankGuard Inference Service",
        version="1.0.0",
        description="Hash-verified, policy-aware tabular scoring and rollback service.",
    )
    app.state.bundle_manager = active_mgr

    @app.get("/health")
    def health() -> JSONResponse:
        mgr: BundleManager = app.state.bundle_manager
        payload = mgr.health_payload()
        code = 200 if mgr.ready else 503
        return JSONResponse(status_code=code, content=payload)

    @app.post("/predict")
    def predict_single(record: dict[str, Any] = Body(...)) -> dict[str, Any]:  # noqa: B008
        mgr: BundleManager = app.state.bundle_manager
        if not mgr.ready:
            raise HTTPException(status_code=503, detail=mgr.status_reason)

        valid_df, _, _, errors = validate_inference_records(
            [record],
            mgr.feature_schema,
            strict_extra_fields=bool(mgr.feature_schema.get("strict_extra_fields", True)),
        )
        if errors or len(valid_df) != 1:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Input record failed schema/contract validation.",
                    "errors": [e.model_dump() for e in errors],
                },
            )
        return mgr.score_single(record)

    @app.post("/predict-batch")
    def predict_batch(req: BatchPredictRequest) -> dict[str, Any]:
        mgr: BundleManager = app.state.bundle_manager
        if not mgr.ready:
            raise HTTPException(status_code=503, detail=mgr.status_reason)

        max_rows = mgr.policy_cfg.service_limits.max_batch_rows
        if len(req.records) > max_rows:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Batch size {len(req.records)} exceeds maximum allowed "
                    f"limit of {max_rows} rows."
                ),
            )
        return mgr.score_batch(req.records, capacity_override=req.capacity_override)

    @app.post("/bundles/activate")
    def activate_bundle(req: ActivateBundleRequest) -> dict[str, Any]:
        mgr: BundleManager = app.state.bundle_manager
        try:
            ok = mgr.rollback(req.version, req.reason)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=503, detail=mgr.status_reason)
        return mgr.health_payload()

    return app


app = create_app()
