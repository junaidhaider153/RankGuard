---
trigger: glob
globs: "web/**/*, deploy/**/*, api/**/*, Dockerfile, docker-compose.yml"
description: "Phase 8 local/self-hosted deployment and optional read-only UI rules (ADR-023)."
---
# Phase 8 local/self-hosted deployment & optional UI rules (`ADR-023`)
- Do not start optional UI work (`8B`) until Phases 1–7 and `8A` are green and the human lead explicitly approves any new UI framework or Node toolchain (`AGENTS.md` §4).
- Target runtime is local/self-hosted Docker + FastAPI + SQLite (`STORAGE_BACKEND=local`, `LOCAL_SQLITE_PATH=/data/telemetry.db`, `--workers 1`, localhost-only default `127.0.0.1:8000:8000`, zero cloud credentials). Vercel and Supabase are retired (`ADR-023`); `deploy/vercel/` is historical/deprecated only.
- Install only the lean serving stack (`requirements-serve.txt` + `uvicorn==0.54.0` + `pip install --no-deps .`). Never add `matplotlib`, `seaborn`, `pyarrow`, `imbalanced-learn`, `typer`, or `supabase-py` to the serving image.
- Keep model bundles read-only (`/app/artifacts:ro`), run as a non-root user, never ship `data/` or `.env` into the image, and leave `RANKGUARD_SEALED_TEST_PATH` unset.
- If an optional local UI (`8B`) is ever built, it must call the local FastAPI API only (never duplicate scoring/policy logic in the browser) and must prominently display the `LIMITED PILOT` status and all `S3-02` / PRD limitations: propensity != uplift, offline simulation, invented teaching economics, simple `poutcome == "success"` rule outperformed `v1.0.2`, and Lab A duration forecasts (`+180.7%` bias) are not fit for staffing.
