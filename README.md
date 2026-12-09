# RankGuard

CPU-only, policy-aware tabular-ML engine: leakage-safe temporal splits, held-out probability calibration, capacity-constrained ranking, workload regression, 22 seeded failure drills, three-layer drift monitoring, and hash-verified, rollback-able model bundles.  
Flagship blueprint: **Campaign Intelligence** (UCI Bank Marketing telemarketing benchmark).

> **Status:** Phases 1–7 **complete** (`v1.0.2` freeze under `ADR-020`; `22/22` chaos drills pass; `87/87` SRS IDs mapped). **Single-touch final test `[32950, 41188)` evaluated (`LIMITED PILOT`, `ADR-021`)** — see `reports/final_metrics.json`, `reports/release_decision.json`, `reports/release_decision_addendum.md`, `reports/FINAL_REPORT.md`, and `PROVENANCE.md`.  
> **Result in one line:** **`LIMITED PILOT`** — ranking beat random (`1.306x` chunked / `1.599x` pooled lift, `+15,518.5` value uplift), calibration skill failed (`BSS = -0.12159` under `+18.84 pp` prevalence shift), a simple `poutcome == "success"` rule outperformed the model (`1.438x` chunked / `1.688x` pooled), and Lab A workload forecasts (`+180.7%` bias) are not fit for staffing ([`reports/release_decision_addendum.md`](reports/release_decision_addendum.md)).

## Start here
1. `docs/DATASET_ANALYSIS.md` — measured dataset & shift findings that govern feature/split design.
2. `reports/FINAL_REPORT.md` & `docs/MODEL_CARD.md` — technical report skeleton and GOV-005 model card (`v1.0.2`).
3. `AGENTS.md` + `.agents/rules/` — non-negotiable leakage, split, and sealed-test rules.

## Documents
| File | Purpose |
| :--- | :--- |
| `docs/SRS.md` & `docs/traceability_matrix.md` | Numbered requirements + automated `@pytest.mark.req` / waiver traceability (`87/87`) |
| `docs/PRD.md` | Product scope, personas, release gates, backlog |
| `docs/TRD.md` & `docs/TDD.md` | Exact contracts, formulas, pinned stack, module & bundle architecture |
| `docs/ARCHITECTURE.md` | Context, split timeline, flows, freeze state machine |
| `docs/ROADMAP.md` | Phases, exit gates, risks, cut list |
| `docs/availability_contract.md` | Column-by-column as-of contract + measured addenda |
| `docs/decision_log.md` | Accepted engineering records **`ADR-001`–`ADR-023`** + 5 Phase-2 hypotheses (`H1`–`H5`) |
| `docs/MODEL_CARD.md` | GOV-005 model card (`v1.0.2`), limitations, proxy review, pre-committed D-6 conditional templates |
| `docs/RUNBOOK.md` | Monitoring alert matrix, manual-only retraining policy, rollback & telemetry cleanup SOPs |
| `docs/THREAT_MODEL.md` | Pickle/joblib deserialization trust boundary, TOCTOU defense, SHA-256 verification, API bounds |
| `docs/VERSIONING.md` | Five version namespaces (`package 1.0.0`, bundles `v0.9.0` (`drill_only`), `v1.0.0`, `v1.0.1`, `v1.0.2`, schema, policy, docs) |
| `docs/REPRODUCTION_LOG.md` | NFR-003 clean CPU / Colab parity reproduction procedure & evidence |
| `reports/FINAL_REPORT.md` & `reports/release_decision_addendum.md` | Technical handover report (`Section 7 LIMITED PILOT`, `ADR-021`, `ADR-022`) & factual gate/heuristic addendum (`S3-02`) |
| `PROVENANCE.md` | Immutable `pre-final-test` Git baseline tag (`086f699`), v1.3 planning-kit anchor & `experiments.csv` reconciliation |
| `.github/workflows/ci.yml` & `.github/dependabot.yml` | Cross-OS GitHub Actions CI (`ubuntu-latest` + `windows-latest`, `--cov-fail-under=80` fast / `85` nightly, `pip-audit`, `lean-serve-smoke`, SHA-pinned actions) & weekly Dependabot |
| `Dockerfile` & `docker-compose.yml` | Primary local/self-hosted FastAPI + SQLite container deployment (`ADR-023`, `--workers 1`, localhost-only `127.0.0.1:8000`) |
| `deploy/vercel/` | **DEPRECATED / NOT SUPPORTED** historical draft (superseded by `ADR-023`) |

## Quickstart & Local/Self-Hosted Deployment (`STORAGE_BACKEND=local`, zero secrets, `ADR-023`)

### Primary Path — Docker Compose (Local / Self-Hosted FastAPI + Persistent SQLite)
> **Model binaries & security note:** `*.joblib` weights and `handover/` are git-ignored. For a fresh Git clone, download `rankguard-handover.zip` (and verify its SHA-256) from [GitHub Releases](https://github.com/junaidhaider153/RankGuard/releases/latest) and extract `artifacts/` into the repo root before running Compose (mounted read-only at `/app/artifacts:ro`). **Security warning:** Model bundles are pickle/joblib files and must only be loaded after verifying they match the trusted SHA-256 pins in [`configs/trusted_bundles.json`](configs/trusted_bundles.json) (see [`SECURITY.md`](SECURITY.md)).

```bash
# 1. Configure (zero cloud credentials required)
cp .env.example .env

# 2. Build and start locally (binds strictly to 127.0.0.1:8000 with --workers 1)
docker compose up --build -d

# 3. Verify readiness (returns HTTP 200 when active bundle passes SHA-256 checks; else 503)
# Open http://127.0.0.1:8000/health
docker compose ps
docker compose logs -f

# 4. Stop WITHOUT deleting persistent SQLite telemetry / bundle_registry volume
docker compose down
```

- **Persistence & data-loss warning:** SQLite telemetry, delayed outcomes, drift logs, and `bundle_registry` state live at `/data/telemetry.db` on the `rankguard_data` named volume and survive `docker compose down` → `docker compose up`. Running **`docker compose down -v` deletes the named volume and permanently erases operational telemetry and bundle-state records** (see [`docs/RUNBOOK.md`](docs/RUNBOOK.md) for backup/restore).
- **Single-worker requirement (`--workers 1`):** `BundleManager` caches the active bundle in process memory and reads `bundle_registry` on load/activation. Running multiple Uvicorn workers against one SQLite file causes stale-bundle divergence across workers after `POST /bundles/activate`; keep `--workers 1`.
- **Network security warning:** `/health`, `/predict`, and `/predict-batch` have **no built-in authentication** (`/bundles/activate` is disabled with HTTP 404 unless `RANKGUARD_ADMIN_TOKEN` is set). Keep the default `127.0.0.1:8000:8000` localhost bind. Before binding to a LAN or non-localhost interface, place an authenticating reverse proxy (or API-key gateway) in front of RankGuard and configure explicit CORS if a separate UI origin is ever added.

### Alternative Path — Direct Python / Uvicorn Development Setup
```bash
# Linux / macOS
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

# Windows PowerShell
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt; pip install -e .
```

### Verification & Common Commands
```bash
rankguard acquire --verify-only                            # downloads/verifies SHA-256 & rebuilds dev.parquet post-freeze without touching sealed data or manifests
python scripts/check_consistency.py                        # configs, pins, splits, notebook list, ADR/SRS integrity
ruff check src tests && ruff format --check src tests      # lint & formatting
mypy src                                                   # strict static typing
pytest tests/unit tests/integration -m "not final_test"    # unit + integration tests (never opens final_test)
rankguard score-batch --input <csv> --output <csv>         # CLI scoring on v1.0.2
uvicorn rankguard.api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1  # local FastAPI service (/health, /predict, /predict-batch)
make handover                                              # cross-platform ZIP with binaries, .github/, .agents/ & SHA-256 checksums
```
Always package handover archives via `make handover` (`python scripts/make_handover.py`) rather than manual OS zipping so hidden dot-folders (`.github/`, `.agents/`) and SHA-256 checksums are preserved. CI workflow definitions live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and [`.github/dependabot.yml`](.github/dependabot.yml).
The official raw file belongs at `data/raw/bank-additional-full.csv` (git-ignored and removed post-acquisition per `.agents/rules/sealed-data-lock.md`). Expected SHA-256: `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`.

## Planning scripts (read-only historical diagnostics)
`scripts/preview/01_dev_audit.py` and `02_forward_fold_spike.py` inspect **development rows only** (`reports/preview/*`). All production preprocessing, modeling, policy, monitoring, and evaluation logic lives in `src/rankguard/`.

## Limits & Measured Findings
- **Pre-Git Provenance (`PROVENANCE.md`):** Phases 1–6 and Stage 7A ran prior to `.git` initialization (`086f699`); pre-registration evidence therefore rests on the external v1.3 planning kit anchor (`a320a3f4…ab22`) and unchanged `ADR-009`/`ADR-010` rules rather than `.git` commit timestamps alone, and pre-git `086f699` rows in `reports/experiments.csv` (`55` deduplicated from `64`) are explicitly tagged `provenance=retroactive`.
- **Signal Gate G0:** Under pre-registered Set `A_no_regime`, forward-fold AP lies inside the random null band (`NO_DETECTABLE_SIGNAL`, `null_mean = 0.059657`, `null_sd = 0.002324`), so ranking comparisons across base learners are labelled `"unsupported"`.
- **Propensity != Uplift & Teaching Economics:** Economics (`value = 100`, `cost = 5`, break-even `p > 0.05`) are invented teaching assumptions. In `policy_validation [28831, 32950)`, `99.83%` of rows clear break-even so **20% capacity—not EV—is the operative constraint** (`expected_value_capped_20pct == capacity_only_20pct`); moreover, `/predict-batch` caps requests at `1,000` rows per batch so sequential chunked selection achieves `10,985.0` (`lift = 1.5298`) vs `11,985.0` (`lift = 1.6311`) when pooled across all `4,119` rows.
- Data citation: Moro, Rita & Cortez (2014), UCI, DOI `10.24432/C5K306`, CC BY 4.0.

## Repository & Handover Artifact Map
| Artifact Category | RankGuard Location |
| :--- | :--- |
| `README.md` | `README.md` |
| `requirements.txt`; `config.yaml` | `requirements.txt`; `configs/bank_marketing.yaml` & `configs/policy_default.yaml` |
| `data_manifest.json`; `split_manifest.json` | `data/manifests/data_manifest.json`; `data/manifests/split_manifest.json` |
| `notebooks/` (numbered: acquisition/audit, modeling, regression, unsupervised, incident, monitoring, final evaluation) | `00_colab_bootstrap` · `01_acquire_and_audit` · `02_modeling_calibration_policy` · `03_regression_lab` · `04_unsupervised_lab` · `05_incident_drills` · `06_monitoring_and_rollback` · `07_frozen_final_evaluation` (`.ipynb`; single-touch evaluation executed via `rankguard.reporting` / `rankguard.release` -> `LIMITED PILOT`) |
| `src/`; `tests/` | `src/rankguard/`; `tests/{unit,integration,smoke}/` |
| `artifacts/` | `artifacts/v1.0.2/` (active candidate), `artifacts/v1.0.1/`, `artifacts/v1.0.0/` (baseline freeze), `artifacts/v0.9.0/` (`drill_only` rollback drill); manifests committed, binaries bundled via `make handover` |
| `reports/`; `predictions/`; `docs/` | `reports/` (`FINAL_REPORT.md`, `chaos_scorecard.md`, `rehearsal_metrics.json`, ...); `predictions/`; `docs/` (`MODEL_CARD.md`, `RUNBOOK.md`, `VERSIONING.md`, `THREAT_MODEL.md`, `decision_log.md`, ...) |

## License & Data Attribution
- **Code:** MIT License (`LICENSE`).
- **Dataset:** UCI Bank Marketing (`bank-additional-full.csv`), CC BY 4.0 — Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing [Dataset]*. UCI Machine Learning Repository. DOI: `10.24432/C5K306`. Research paper: *Decision Support Systems*, 62, 22–31 (`10.1016/j.dss.2014.03.001`).
