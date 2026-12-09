# RankGuard — local/self-hosted FastAPI inference container (ADR-023, 8A).
# Uses the lean serving stack only (requirements-serve.txt + uvicorn==0.54.0).
# Base image pinned by multi-arch OCI manifest digest for python:3.12-slim.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STORAGE_BACKEND=local \
    LOCAL_SQLITE_PATH=/data/telemetry.db

WORKDIR /app

# Create unprivileged runtime user and dedicated writable SQLite volume directory.
RUN groupadd --gid 10001 rankguard \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin rankguard \
    && mkdir -p /data \
    && chown rankguard:rankguard /data \
    && chmod 0750 /data

# Install lean inference stack + exact pinned ASGI server only (no training/plot deps).
COPY requirements-serve.txt ./
RUN python -m pip install --no-cache-dir -r requirements-serve.txt uvicorn==0.54.0

# Copy package metadata, configs, source, pinned monitoring reference stats, and bundle dir.
COPY pyproject.toml README.md LICENSE PROVENANCE.md ./
COPY configs ./configs
COPY src ./src
COPY artifacts ./artifacts
RUN mkdir -p /app/reports
COPY reports/monitoring_reference_stats.json ./reports/monitoring_reference_stats.json

# Install rankguard without pulling extra dependencies; lock /app read-only for non-root user.
RUN python -m pip install --no-cache-dir --no-deps . \
    && chmod -R a-w /app

EXPOSE 8000

# Python stdlib urllib health check (python:3.12-slim does not ship curl).
# /health returns HTTP 200 only when the active bundle passes SHA-256 and runtime checks (else 503).
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); sys.exit(0 if r.status == 200 else 1)"]

USER rankguard

# Exactly one worker is required: BundleManager keeps active bundle state in process memory
# and reads SQLite bundle_registry on startup/activation (multi-worker causes stale-bundle drift).
CMD ["uvicorn", "rankguard.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
