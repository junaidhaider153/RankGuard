---
trigger: glob
globs: "*.py"
description: "Python code quality rules for the rankguard package, tests and scripts."
---
# Python quality
- Python 3.12, full type hints, `mypy --strict` on `src/`; `ruff` line length 100.
- pandas 3 semantics: dedicated string dtype and copy-on-write — no chained assignment, no object-dtype assumptions.
- Pure functions for metrics/policy/signal/shift; I/O only in `data.py`, `predict.py`, `storage/`, `cli.py`, `api.py`.
- Validation errors are typed objects with stable codes (`missing_field`, `forbidden_field`, `unexpected_field`, `invalid_type`, `out_of_range`, `non_finite`, `duplicate_record_id`, `invalid_shape`).
- Tests: arrange hand-checkable cases (e.g. y=[1,0,1,0,0], p=[0.9,0.8,0.7,0.3,0.1], 40% capacity → K=2, TP=1, precision 0.5, recall 0.5, lift 1.25, value 90). Mark slow tests `@pytest.mark.slow`; tests needing the CSV `@pytest.mark.needs_data`; anything touching the sealed block `@pytest.mark.final_test` (skipped by default).
- Never print or log raw request payloads. Never import from `scripts/preview/`.
