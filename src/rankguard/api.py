"""FastAPI inference, readiness, batch-contract, and rollback endpoints.

Run with ASGI factory mode (`uvicorn --factory rankguard.api:create_app`) so
importing this module has no side effects (S-08).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, NoReturn

from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from rankguard.predict import BUNDLE_VERSION_RE, BundleManager
from rankguard.storage import get_telemetry_store
from rankguard.storage.base import TelemetryStore
from rankguard.validation import validate_inference_records

logger = logging.getLogger("rankguard.api")

API_OPENAPI_DESCRIPTION = (
    "Hash-verified, policy-aware tabular scoring and rollback service.\n\n"
    "### Endpoint Validation & Status-Code Contract (D04)\n"
    "- `POST /predict`: Validates a single contact against the active feature schema; "
    "returns **HTTP 422** on any validation/contract error.\n"
    "- `POST /predict-batch`: Validates rows independently. A syntactically valid batch "
    "(<= `max_batch_rows`) returns **HTTP 200** containing `results` for valid rows and "
    "structured `errors` for rejected rows (including when all rows are rejected, with "
    "`valid_count=0`). Exceeding `max_batch_rows`, passing disallowed `capacity_override`, "
    "or failing envelope validation returns **HTTP 422**. Oversized payloads exceeding "
    "`max_request_body_bytes` return **HTTP 413**."
)


class MaxBodySizeMiddleware:
    """Reject requests exceeding `max_bytes` via Content-Length or streamed body (S-07)."""

    def __init__(self, app: Any, *, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        for name, val in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    content_length = int(val.decode("ascii"))
                except (UnicodeDecodeError, ValueError):
                    resp = JSONResponse(
                        status_code=400,
                        content={
                            "error": "invalid_content_length",
                            "detail": "Invalid Content-Length header.",
                        },
                    )
                    await resp(scope, receive, send)
                    return
                if content_length > self.max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "error": "payload_too_large",
                            "detail": f"Request body exceeds maximum {self.max_bytes} bytes.",
                        },
                    )
                    await resp(scope, receive, send)
                    return

        total = 0
        buffered: list[dict[str, Any]] = []
        more = True
        while more:
            message = await receive()
            mtype = message.get("type")
            if mtype == "http.request":
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > self.max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "error": "payload_too_large",
                            "detail": f"Request body exceeds maximum {self.max_bytes} bytes.",
                        },
                    )
                    await resp(scope, receive, send)
                    return
                buffered.append(message)
                more = bool(message.get("more_body", False))
            else:
                buffered.append(message)
                more = False

        idx = 0

        async def replay_receive() -> dict[str, Any]:
            nonlocal idx
            if idx < len(buffered):
                msg = buffered[idx]
                idx += 1
                return msg
            return await receive()  # type: ignore[no-any-return]

        await self.app(scope, replay_receive, send)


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


def _consume_sliding_window(
    attempts: deque[float],
    *,
    now: float,
    window_seconds: float,
    limit: int,
) -> bool:
    """Prune expired entries and record attempt if under `limit`, returning True if allowed."""
    while attempts and (now - attempts[0]) > window_seconds:
        attempts.popleft()
    if len(attempts) >= limit:
        return False
    attempts.append(now)
    return True


def create_app(
    manager: BundleManager | None = None,
    *,
    bundles_root: Path | None = None,
    store: TelemetryStore | None = None,
    activate_rate_limit: int = 10,
    activate_window_seconds: float = 60.0,
    auth_fail_rate_limit: int = 10,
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
        description=API_OPENAPI_DESCRIPTION,
    )
    app.state.bundle_manager = active_mgr
    activate_attempts: deque[float] = deque()
    auth_failures_by_ip: dict[str, deque[float]] = defaultdict(deque)

    max_body_bytes = int(active_mgr.policy_cfg.service_limits.max_request_body_bytes)
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=max_body_bytes)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error while serving %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "detail": "An unexpected internal error occurred.",
            },
        )

    @app.get("/health")
    def health() -> JSONResponse:
        mgr: BundleManager = app.state.bundle_manager
        payload = mgr.health_payload()
        code = 200 if mgr.ready else 503
        return JSONResponse(status_code=code, content=payload)

    @app.post(
        "/predict",
        summary="Score single contact",
        description=(
            "Validate and score a single contact record. Per D04, any validation or schema "
            "contract error returns HTTP 422 with structured error details."
        ),
        responses={
            422: {"description": "Input record failed schema/range/contract validation (D04)."},
            413: {"description": "Request payload exceeds max_request_body_bytes."},
        },
    )
    def predict_single(record: dict[str, Any] = Body(...)) -> dict[str, Any]:  # noqa: B008
        mgr: BundleManager = app.state.bundle_manager
        if not mgr.ready:
            logger.warning("Readiness 503 on /predict: reason=%s", mgr.status_reason)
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

    @app.post(
        "/predict-batch",
        summary="Score batch with capacity selection",
        description=(
            "Validate rows independently and score valid rows under the frozen policy. Per D04, "
            "syntactically valid envelopes return HTTP 200 with structured `errors` entries for "
            "rejected rows (including when all rows are rejected, returning `valid_count=0`). "
            "Batches exceeding `max_batch_rows` or disallowed `capacity_override` fail with 422."
        ),
        responses={
            422: {
                "description": "Envelope, batch size, or capacity_override policy limit violated."
            },
            413: {"description": "Request payload exceeds max_request_body_bytes."},
        },
    )
    def predict_batch(req: BatchPredictRequest) -> dict[str, Any]:
        mgr: BundleManager = app.state.bundle_manager
        if not mgr.ready:
            logger.warning("Readiness 503 on /predict-batch: reason=%s", mgr.status_reason)
            raise HTTPException(status_code=503, detail=mgr.status_reason)

        limits = mgr.policy_cfg.service_limits
        if req.capacity_override is not None:
            if not limits.allow_capacity_override:
                raise HTTPException(
                    status_code=422,
                    detail="capacity_override is disabled by policy configuration.",
                )
            lo, hi = limits.capacity_override_range
            if req.capacity_override < lo or req.capacity_override > hi:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"capacity_override {req.capacity_override} outside configured "
                        f"range [{lo}, {hi}]."
                    ),
                )
            logger.warning(
                "capacity_override applied on /predict-batch: capacity=%.4f rows=%d",
                req.capacity_override,
                len(req.records),
            )

        max_rows = limits.max_batch_rows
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
        request: Request,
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

        # P0-6: Authenticate first; rate-limit failed attempts per IP without starving admin budget.
        now = time.monotonic()
        client_ip = request.client.host if request.client and request.client.host else "unknown"

        def _reject_auth(
            status_code: int, detail: str, headers: dict[str, str] | None = None
        ) -> NoReturn:
            if not _consume_sliding_window(
                auth_failures_by_ip[client_ip],
                now=now,
                window_seconds=activate_window_seconds,
                limit=auth_fail_rate_limit,
            ):
                raise HTTPException(
                    status_code=429,
                    detail="Too many failed authentication attempts from client IP.",
                )
            raise HTTPException(status_code=status_code, detail=detail, headers=headers)

        if not authorization or not authorization.startswith("Bearer "):
            _reject_auth(
                401,
                "Missing or invalid Authorization Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        supplied_token = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied_token, expected_token):
            _reject_auth(403, "Invalid admin token.")

        if not _consume_sliding_window(
            activate_attempts,
            now=now,
            window_seconds=activate_window_seconds,
            limit=activate_rate_limit,
        ):
            raise HTTPException(status_code=429, detail="Too many bundle activation requests.")

        if not BUNDLE_VERSION_RE.fullmatch(req.version):
            raise HTTPException(
                status_code=422,
                detail="Invalid bundle version format; expected ^v\\d+\\.\\d+\\.\\d+$.",
            )

        token_tag = hashlib.sha256(expected_token.encode("utf-8")).hexdigest()[:8]
        actor = (x_admin_actor or f"admin:{token_tag}").strip()[:64]

        mgr: BundleManager = app.state.bundle_manager
        try:
            ok = mgr.rollback(
                req.version,
                req.reason,
                activated_by=actor,
                allow_drill_only=False,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            if "drill_only_blocked" in str(exc):
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=503, detail=mgr.status_reason)
        return mgr.health_payload()

    return app
