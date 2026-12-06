# RankGuard

CPU-only, policy-aware tabular-ML engine: leakage-safe temporal splits, held-out probability calibration, capacity-constrained ranking, workload regression, 16 seeded failure drills, three-layer drift monitoring and hash-verified, rollback-able model bundles.
Flagship blueprint: **Campaign Intelligence** (InvoZone Practical ML Engineering Capstone, UCI Bank Marketing).

> **Status:** planning complete (docs v1.3, see `CHANGELOG.md`), implementation not started. Next step: Phase 1 in `ANTIGRAVITY_MASTER_PROMPT.md`.

## Start here
1. `docs/DATASET_ANALYSIS.md` — measured findings that shape the project (read first).
2. `ANTIGRAVITY_MASTER_PROMPT.md` — paste Part A, then one phase prompt at a time.
3. `AGENTS.md` + `.agents/rules/` — rules Antigravity loads automatically.

## Documents
| File | Purpose |
| :--- | :--- |
| `docs/SRS.md` | Numbered requirements + rubric traceability |
| `docs/PRD.md` | Product scope, personas, release gates, backlog |
| `docs/TRD.md` | Exact contracts, formulas, pinned stack, tests |
| `docs/TDD.md` | Module design, bundle, phases |
| `docs/ARCHITECTURE.md` | Context, split timeline, flows, freeze state machine |
| `docs/ROADMAP.md` | Phases, hours, exit gates, risks, cut list |
| `docs/availability_contract.md` | Column-by-column as-of contract + measured addenda |
| `docs/decision_log.md` | ADR-001–013 (005–013 *Proposed* — confirm, then Accept) |
| `docs/RESEARCH_NOTES.md` | What was verified, and what is not |
| `deploy/vercel/` | Optional, **unverified** Phase 8 draft |

## Setup (after Phase 1 creates the package)
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
rankguard acquire            # downloads + SHA-256 verifies bank-additional-full.csv (manual fallback supported)
pytest tests/unit tests/integration
```
The official file belongs at `data/raw/bank-additional-full.csv` (git-ignored). Expected SHA-256: `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`.

## Planning scripts (throwaway)
`scripts/preview/01_dev_audit.py` and `02_forward_fold_spike.py` regenerate `reports/preview/*`. They profile **development rows only**; Phase 2 replaces them with package code.

## Limits
Propensity is not uplift; economics are invented teaching assumptions; the data has no customer ID, full timestamp or label-maturity date. Under default teaching economics (`value = 100`, `cost = 5`, break-even `p > 0.05`), `99.83%` of `policy_validation` rows clear break-even so **20% capacity—not EV—is the operative constraint** (`expected_value_capped_20pct == capacity_only_20pct`); moreover, `/predict-batch` caps batches at `1,000` rows per request so served batch selection achieves `10,985.0` (`lift = 1.5298`) across sequential 1,000-row chunks vs. `11,985.0` (`lift = 1.6311`) when pooled across all 4,119 rows. Data: Moro, Rita & Cortez (2014), UCI, DOI 10.24432/C5K306, CC BY 4.0.

## InvoZone Rubric Handover Map (Brief p. 23)
| Brief Path / Artifact | RankGuard Location |
| :--- | :--- |
| `README.md` | `README.md` |
| `requirements.txt`; `config.yaml` | `requirements.txt`; `configs/bank_marketing.yaml` & `configs/policy_default.yaml` |
| `data_manifest.json`; `split_manifest.json` | `data/manifests/data_manifest.json`; `data/manifests/split_manifest.json` |
| `notebooks/` (numbered: acquisition/audit, modeling, regression, unsupervised, incident, monitoring) | `00_colab_bootstrap` · `01_acquire_and_audit` · `02_modeling_calibration_policy` · `03_regression_lab` · `04_unsupervised_lab` · `05_incident_drills` · `06_monitoring_and_rollback` · `07_frozen_final_evaluation` (`.ipynb`) |
| `src/`; `tests/` | `src/rankguard/`; `tests/{unit,integration,smoke}/` |
| `artifacts/` | `artifacts/v1.0.0/` (manifests committed; binaries bundled via `make handover`) |
| `reports/`; `predictions/`; `docs/` | `reports/`; `predictions/`; `docs/` |

## License & Data Attribution
- **Code:** MIT License (`LICENSE`).
- **Dataset:** UCI Bank Marketing (`bank-additional-full.csv`), CC BY 4.0 — Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing [Dataset]*. UCI Machine Learning Repository. DOI: `10.24432/C5K306`. Research paper: *Decision Support Systems*, 62, 22–31 (`10.1016/j.dss.2014.03.001`).
