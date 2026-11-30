# Research Notes & Verification Status

What was **verified by running code or reading primary docs on 2026-11-20** versus what is **taken from the assignment** or **still to be verified**.

## A. Verified by execution (sandbox, Python 3.12.3)
| Claim | Result |
| :--- | :--- |
| File integrity | GitHub copy hashes to the assignment's SHA-256 (byte-identical); 5,834,924 bytes; 41,188 rows |
| Pinned stack installs cleanly | Fresh venvs for `requirements.txt` and `requirements-serve.txt`; `pip check` clean |
| `FrozenEstimator` + sigmoid calibration, unseen-category scoring, column-order independence | Worked on scikit-learn 1.9.1 |
| `imblearn.pipeline` + `RandomOverSampler` after `ColumnTransformer` | Worked (imbalanced-learn 0.14.2) |
| HGB crash on all-NaN column; fix with `keep_empty_features=True` | Reproduced and fixed |
| Dataset findings F1–F11 | `reports/preview/*` (development rows only) |
| Serving stack size | ≈377 MB installed |

## B. Verified from primary documentation
| Topic | Finding | Source |
| :--- | :--- | :--- |
| Antigravity rules | `AGENTS.md`/`GEMINI.md` are always-on with **no frontmatter**; `.agents/rules/*.md` need YAML frontmatter with `trigger: always_on\|model_decision\|glob\|manual` or are silently discarded; only flat files are scanned; 24 KB per file; 20,000-token aggregate budget; rules in subfolders below the workspace are not auto-loaded | antigravity.google/docs/rules |
| Vercel Python | 500 MB uncompressed limit; Python 3.12 (default)/3.13/3.14; version via `pyproject.toml`/`.python-version`; no tree-shaking, use `excludeFiles` | vercel.com/docs/functions/runtimes/python, /limitations |
| Vercel Services | Beta; `services` + `rewrites` can host Next.js + FastAPI in one project | vercel.com/docs/services |

## C. From the assignment (not independently re-verified)
Capacity 20%, value 100 / cost 5, handling 30 s, the 16 drills, rubric weights, tool lists, and the reference links on p.26 (scikit-learn cross-validation, pipelines, calibration, threshold tuning, permutation importance, HGBR, persistence; imbalanced-learn pitfalls; Colab FAQ). The scikit-learn behaviours that matter were *tested* (section A); read the cited pages when writing the report.

## D. Still unverified — do not assume
- Vercel Services configuration for this repo layout (`deploy/vercel/README.md`).
- Whether Colab's default Python/library versions install the pins without a runtime restart.
- Cell-level results of tuned models (the spike used un-tuned settings on three folds).
- Anything about `final_test` — deliberately not examined.

## E. Design choices and why
| Choice | Reason |
| :--- | :--- |
| scikit-learn + HGB, no deep learning/AutoML | Assignment scope; tabular, 41k rows, CPU; evidence over complexity |
| Pydantic + pandas contract (no Pandera in serving) | One implementation, smaller bundle |
| Typer CLI, FastAPI service | Matches assignment tool list; testable with `TestClient` |
| Random-score null for AP | Cheap, exact in distribution to label permutation inside folds, interpretable noise floor |
| Moving-block bootstrap | Required by the assignment; respects ordering; cannot prove independence |
| `httpx` for Supabase | Avoids `supabase-py` weight in a 500 MB-limited bundle |
