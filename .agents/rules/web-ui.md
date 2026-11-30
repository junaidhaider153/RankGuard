---
trigger: glob
globs: "web/**/*, deploy/**/*, api/**/*, supabase/**/*"
description: "Phase 8 optional showcase rules: Next.js UI, Vercel and Supabase deployment."
---
# Phase 8 showcase rules
- Do not start until Phases 1–7 exit gates are green and the human lead approves.
- The browser talks only to the FastAPI service; the Supabase service-role key is server-side only and never has a `NEXT_PUBLIC_` prefix.
- Vercel Python runtime: Python 3.12–3.14 only; version from `pyproject.toml`/`.python-version`; 500 MB uncompressed bundle limit (lean serving stack ≈ 377 MB measured). Do not add `supabase-py`, matplotlib, seaborn, pyarrow or imbalanced-learn to the serving path — use `httpx` for PostgREST.
- `deploy/vercel/README.md` lists unverified assumptions: validate with `vercel dev` before claiming anything works.
- Cloud mode must never be required for tests, notebooks, CLI or the graded demo. Rollback state lives in Supabase (`bundle_registry`), not on disk.
- UI states every limit from the PRD: propensity ≠ uplift, offline simulation, invented economics.
