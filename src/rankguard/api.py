"""FastAPI inference, readiness, batch-contract, and rollback endpoints."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from rankguard.predict import BUNDLE_VERSION_RE, BundleManager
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
    activate_rate_limit: int = 10,
    activate_window_seconds: float = 60.0,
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
    activate_attempts: deque[float] = deque()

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
    def activate_bundle(
        req: ActivateBundleRequest,
        authorization: str | None = Header(default=None),
        x_admin_actor: str | None = Header(default=None),
    ) -> dict[str, Any]:
        # S-05: Disabled by default unless RANKGUARD_ADMIN_TOKEN is configured (never in serverless)
        is_serverless = os.environ.get("VERCEL") == "1" or (
            os.environ.get("RANKGUARD_SERVERLESS_MODE") == "1"
        )
        expected_token = os.environ.get("RANKGUARD_ADMIN_TOKEN", "")
        if is_serverless or not expected_token:
            raise HTTPException(status_code=404, detail="Not Found")

        # Sliding-window rate limit on administrative activations
        now = time.monotonic()
        while activate_attempts and (now - activate_attempts[0]) > activate_window_seconds:
            activate_attempts.popleft()
        if len(activate_attempts) >= activate_rate_limit:
            raise HTTPException(status_code=429, detail="Too many bundle activation requests.")
        activate_attempts.append(now)

        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid Authorization Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        supplied_token = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied_token, expected_token):
            raise HTTPException(status_code=403, detail="Invalid admin token.")

        if not BUNDLE_VERSION_RE.fullmatch(req.version):
            raise HTTPException(
                status_code=422,
                detail="Invalid bundle version format; expected ^v\\d+\\.\\d+\\.\\d+$.",
            )

        token_tag = hashlib.sha256(expected_token.encode("utf-8")).hexdigest()[:8]
        actor = (x_admin_actor or f"admin:{token_tag}").strip()[:64]

        mgr: BundleManager = app.state.bundle_manager
        try:
            ok = mgr.rollback(req.version, req.reason, activated_by=actor)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=503, detail=mgr.status_reason)
        return mgr.health_payload()

    return app


app = create_app()
