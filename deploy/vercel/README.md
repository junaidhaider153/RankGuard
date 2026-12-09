# Vercel deployment notes (DEPRECATED / NOT SUPPORTED — superseded by `ADR-023`)

> **Status: DEPRECATED / HISTORICAL DRAFT.** Superseded by **`ADR-023`** (local/self-hosted Docker + SQLite deployment via `Dockerfile` and `docker-compose.yml`). Do **not** deploy RankGuard to Vercel or Supabase. Preserved below for historical provenance only.

**Original Status: UNVERIFIED DRAFT.** Nothing here has been deployed. Validate each point below with `vercel dev`
and a preview deployment before relying on it. The InvoZone rubric never requires any of this.

## What was verified (read from Vercel docs, 2026-11-20)
| Fact | Source |
|---|---|
| Python Functions: **500 MB** uncompressed bundle limit (standard) | vercel.com/docs/functions/limitations |
| Supported Python versions: **3.12 (default), 3.13, 3.14** — *3.11 is not offered* | vercel.com/docs/functions/runtimes/python |
| Python version is set via `pyproject.toml`, `.python-version` or `Pipfile.lock` — **not** a `runtime` field in `vercel.json` | same |
| No tree-shaking for Python: every reachable project file is bundled; use `excludeFiles` under `functions` | same |
| Vercel *Services* (beta) can host a Next.js frontend + FastAPI backend in one project via `services` + `rewrites` | vercel.com/docs/services |

## What was measured here
The lean serving stack (`requirements-serve.txt`: numpy, pandas, scipy, scikit-learn, pydantic, fastapi, httpx, joblib, PyYAML)
installs to **≈377 MB** in a fresh venv (largest: scipy 109 MB, pandas 72, scikit-learn 49, numpy 43, plus ~57 MB of bundled native libs).
That leaves **≈120 MB** of headroom for source + model artifacts. Re-measure with `du -sm` on the real bundle.
Do **not** add `supabase-py`, `matplotlib`, `seaborn`, `pyarrow` or `imbalanced-learn` to the serving path.

## Open questions to resolve in Phase 8 (do not assume)
1. Does the `services` backend `root` need to contain the `rankguard` package? The draft assumes a thin
   `deploy/vercel/api/main.py` + its own `requirements.txt` that installs the package (e.g. `pip install .` via a pinned
   wheel or a `../../src` copy at build time). Prove it with `vercel dev` first.
2. If Services proves awkward: fall back to **two Vercel projects** — `web/` (Next.js, Root Directory = `web`) and an API
   project from the repo root (FastAPI auto-detected, entrypoint set with `tool.vercel.entrypoint`).
3. Bundle: confirm artifacts (`artifacts/v1.0.0/*.joblib`, a few MB) are included and `data/`, `notebooks/`, `reports/`, `tests/`,
   `docs/`, `web/` are excluded.
4. Serverless instances are stateless: rollback state and telemetry MUST live in Supabase (`bundle_registry`), never on local disk.
