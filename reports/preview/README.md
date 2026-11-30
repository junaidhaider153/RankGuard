# reports/preview — exploratory, read-only

Historical planning-time diagnostics (2026-11-20) produced by `scripts/preview/`. They use **development rows `[0, 32950)` only** (verified: re-running the audit on a copy whose final-test rows were destroyed gives identical output).
They are **not** frozen evidence and **not** part of the production pipeline; `src/rankguard/` never imports from `scripts/preview/`. Canonical equivalents are produced in Phases 2-3 under `reports/`. Excluded from the handover ZIP.
