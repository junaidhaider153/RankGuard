# Technical Design Document (TDD) — RankGuard

**Project:** RankGuard (`Campaign Intelligence` Blueprint)  
**Document Version:** 1.1.0 (revised 2026-11-20)  
**Target Environments:** Local CPU (Google Antigravity) | Google Colab CPU | Cloud Showcase (Vercel + Supabase)

---

## 1. High-Level System Architecture

```text
+---------------------------------------------------------------------------------+
|                      OFFLINE TRAINING & FREEZE WORKFLOW                         |
|                       (Local CPU / Google Colab CPU)                            |
|                                                                                 |
|  [UCI Archive] -> data.py (SHA-256) -> data/raw/bank-additional-full.csv        |
|                                                |                                |
|                                    validation.py (Temporal Splits)              |
|                                                v                                |
|    +------------------+  +-------------------+  +----------------------+        |
|    | Train [0..24712) |  | Cal [24712..28831)|  | Policy [28831..32950)|        |
|    | - 3 Forward Folds|  | - FrozenEstimator |  | - Raw vs Cal Choice  |        |
|    | - features.py    |  | - Sigmoid Calib.  |  | - policy.py (EV/Cap) |        |
|    | - Clf & Reg Fit  |  +---------+---------+  | - Error/Slice Audit  |        |
|    | - Unsup/IsoForest|            |            +----------+-----------+        |
|    +--------+---------+            |                       |                    |
|             +----------------------+-----------------------+                    |
|                                    v                                            |
|       +---------------------------------------------------------------+         |
|       |      ATOMIC ARTIFACT BUNDLE (artifacts/v1.0.0/)               |         |
|       |  clf_pipeline.joblib | calibrator.joblib | reg_pipeline.joblib|         |
|       |  anomaly_detector.joblib | feature_schema.json | policy.json  |         |
|       |  reference_stats.json | freeze_manifest.json | checksums.sha  |         |
|       +----------------------------+----------------------------------+         |
+------------------------------------|--------------------------------------------+
                                     | (Hash-verified read-only load)
            +------------------------+------------------------+
            v                                                 v
+--------------------------------------+   +--------------------------------------+
|    INFERENCE & POLICY SERVICE        |   |   TELEMETRY, DRIFT & CHAOS ENGINE    |
|                                      |   |                                      |
|  [FastAPI: api.py]   [CLI: cli.py]   |   |  storage/base.py (TelemetryStore)    |
|  GET  /health        score-batch     |   |   |-- local_sqlite.py (Default/Colab)|
|  POST /predict       monitor         |   |   +-- supabase_store.py (Vercel Demo)|
|  POST /predict-batch chaos-run       |   |                                      |
|           |          rollback        |   |  monitor.py                          |
|           v                          |   |   - Input drift: PSI, TVD, JSD       |
|  [Contract Gate: Pydantic + pandas ] |   |   - Output score & workload tracking |
|           |                          |   |   - Delayed-label cohort joins       |
|           v                          |   |                                      |
|  [predict.py: Scorer + Reg + Policy] |-->|  chaos.py (16 Seeded Drills)         |
+--------------------------------------+   +--------------------------------------+
            ^
            | (HTTPS /svc/api/* via Vercel Services — Phase 8 Optional Showcase, unverified)
+--------------------------------------+
|   web/ (Next.js + Tailwind UI)       |
|   - Policy & Cost/Capacity Simulator |
|   - Live Chaos Injection Console     |
|   - Drift Replay & Rollback Monitor  |
+--------------------------------------+
```

---

## 2. Monorepo Structure & Module Responsibilities

Further architecture views (context, data/split timeline, serving flow, freeze state machine, deployment): `docs/ARCHITECTURE.md`.

```text
rankguard/
├── AGENTS.md                        # Always-on Antigravity constitution (no frontmatter)
├── .agents/rules/*.md               # Antigravity rules (frontmatter `trigger:` REQUIRED, flat dir only)
├── ANTIGRAVITY_MASTER_PROMPT.md     # Master prompt + per-phase prompts
├── pyproject.toml  .python-version  # Python 3.12; ruff/mypy/pytest config
├── requirements.txt                 # Full pinned local/Colab stack (verified)
├── requirements-serve.txt           # Lean inference-only stack (verified, ≈377 MB installed)
├── .env.example  .gitignore  Makefile (Phase 1)
├── configs/  bank_marketing.yaml  policy_default.yaml
├── data/ raw/ interim/ sealed/ manifests/ processed/   # raw|interim|sealed|processed are git-ignored; manifests committed
├── src/rankguard/
│   ├── config.py        # Pydantic v2 loader for YAML + env
│   ├── data.py          # UCI download/retry, SHA-256, sealing of dev vs final-test frames
│   ├── validation.py    # Split manifest + guards; Pydantic row/envelope schemas; vectorised pandas contract checks
│   ├── features.py      # PdaysSentinelTransformer, RareCategoryGrouper, sparse + HGB branches, variants A_full/A_no_month/A_no_regime
│   ├── shift.py         # Population Shift Audit + adversarial validation (dev blocks only)
│   ├── signal.py        # Signal Gate G0: random-score null, verdicts, tie set
│   ├── train.py         # Forward folds, bounded tuning, checkpointed experiment runner
│   ├── calibrate.py     # Held-out sigmoid calibrator on FrozenEstimator
│   ├── policy.py        # Threshold / capacity / EV selection, deterministic ties
│   ├── evaluate.py      # AP/PR/ROC/Brier/log-loss, slices, moving-block bootstrap
│   ├── regression.py    # Lab A incl. absolute-error HGBR, workload bias handling
│   ├── unsupervised.py  # Lab B
│   ├── predict.py       # BundleManager, SHA-256 verification, unified inference
│   ├── api.py  cli.py   # FastAPI app; Typer CLI
│   ├── monitor.py  chaos.py  reporting.py  release.py
│   └── storage/ base.py  local_sqlite.py  supabase_store.py
├── scripts/preview/     # Throwaway planning scripts (never imported by the package)
├── deploy/vercel/       # UNVERIFIED Phase 8 draft + notes
├── api/                 # (Phase 8) thin serverless entrypoint
├── supabase/migrations/001_init_rankguard.sql
├── web/                 # (Phase 8) Next.js + Tailwind
├── notebooks/  # import src/rankguard only; canonical numbering (assignment p.23 families):
│     00_colab_bootstrap · 01_acquire_and_audit (quality, EDA, shift) · 02_modeling_calibration_policy
│     03_regression_lab · 04_unsupervised_lab · 05_incident_drills · 06_monitoring_and_rollback · 07_frozen_final_evaluation
├── tests/ unit/ integration/ smoke/
├── artifacts/  reports/  predictions/  docs/
```

## 3. Core Component Designs

### 3.1 Preprocessing & Sentinel Pipeline (`src/rankguard/features.py`)
To guarantee identical behavior across notebooks, CLI, and FastAPI without manual code duplication:
- **`PdaysSentinelTransformer(BaseEstimator, TransformerMixin)`:**
  - Stateless transformation inside `Pipeline`: creates `has_prior_contact = (pdays != 999).astype(float)` and maps `999 -> np.nan` in `pdays_clean`.
  - Validates that `record_id`, `y`, and `duration` are absent before transforming; raises `FeatureContractError` otherwise.
- **`RareCategoryGrouper(BaseEstimator, TransformerMixin)`:**
  - Learns frequent categories (`min_frequency` from YAML) strictly inside `.fit(X_train)` and maps rare/unseen categories cleanly during `.transform(X)`.
- **Dual Model-Specific Pipeline Branches:**
  - `build_sparse_pipeline()` (for `LogisticRegression`, `DecisionTree`, `RandomForest`, `KNN`): Numeric (`SimpleImputer(median)` + optional `log1p` + `StandardScaler` for linear/KNN) + Categorical (`OneHotEncoder(handle_unknown="ignore", sparse_output=True)`).
  - `build_hgb_pipeline()` (for `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`): Numeric passthrough/median + `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)` paired with `categorical_features` indices so HGB uses native categorical splits without dense one-hot memory blowups.
- **Unseen Category Tracker:** Before `ColumnTransformer` runs, `validation.py` compares incoming categorical values against `feature_schema.json`'s training vocabulary to emit exact row-level warnings (`unseen_category: job=astronaut`) and batch unseen-rate telemetry.

**v1.1 implementation notes.** (1) Both pipeline branches impute numerics with `SimpleImputer(median, keep_empty_features=True)` — an all-NaN `pdays_clean` in fold 1 otherwise crashes HistGradientBoosting (reproduced). (2) The feature variants (`A_full`, `A_no_month`, `A_no_regime`) are produced by a `drop` list in config, never by editing code. (3) `validation.py` is the single contract implementation (Pydantic + vectorised pandas); Pandera is not imported by anything under `src/rankguard/`. (4) `PdaysSentinelTransformer` emits both `has_prior_contact` and `pdays_clean`; the cross-field warning `previous>0 & pdays==999` is informational.

### 3.2 Atomic Artifact Bundle & Integrity Gate (`src/rankguard/predict.py`)
Every release version lives in `artifacts/<version>/` (e.g., `artifacts/v1.0.0/`):
- `clf_pipeline.joblib` — Fitted Set A classification pipeline.
- `calibrator.joblib` — Fitted held-out sigmoid calibrator (or passthrough marker if raw wins).
- `reg_pipeline.joblib` — Fitted Set A duration regression pipeline.
- `anomaly_detector.joblib` — Fitted `IsolationForest` + its training preprocessor & dev alert threshold.
- `feature_schema.json` — Allowed columns, dtypes, numeric bounds, training categorical vocabularies, forbidden columns.
- `policy.json` — Frozen `capacity_fraction`, `positive_value`, `call_cost`, `decision_threshold`, `handling_time_seconds`, `policy_version`.
- `signal_gate_report.json` — Null distribution, per-candidate verdicts, tie set (ADR-010).
- `reference_stats.json` — Frozen training quantile bin edges, category distributions, and reference null/unknown rates for drift monitoring.
- `freeze_manifest.json` — Git commit, dataset SHA-256, split SHA-256, library versions, dev metrics, release gates, and SHA-256 hashes of every file above.

**Startup Integrity Check (`BundleManager.load(bundle_dir)`):**
1. Reads `freeze_manifest.json`.
2. Recomputes SHA-256 of every listed artifact file.
3. Compares installed Python/scikit-learn/numpy/pandas/scipy/joblib versions with the manifest (`bundle.verify_runtime_versions`); a scikit-learn/numpy/pandas mismatch is a readiness failure — joblib artifacts are not guaranteed to load across versions.
4. On any missing file, hash mismatch, version mismatch, or corrupt `joblib` deserialization, marks `ready = False`, stores structured error reason, and causes `GET /health` to return HTTP `503`.
4. Also provides a lightweight `MockBundle` for deterministic unit/smoke testing without full model training.

### 3.3 Storage Abstraction (`src/rankguard/storage/`)
Mirroring a clean provider pattern ensures zero friction between Colab CPU and Vercel + Supabase:

```python
class TelemetryStore(Protocol):
    def log_predictions(self, batch_id: str, rows: list[dict]) -> None: ...
    def ingest_delayed_labels(self, labels: list[dict]) -> int: ...
    def save_drift_report(self, report: dict) -> None: ...
    def get_drift_history(self, limit: int = 50) -> list[dict]: ...
    def get_active_bundle_version(self) -> str: ...
    def set_active_bundle_version(self, version: str, reason: str) -> None: ...
```

- **`LocalSQLiteStore` (`STORAGE_BACKEND=local`, default):** Persists tables in `.rankguard/telemetry.db` (zero config, works offline and in Google Colab).
- **`SupabaseStore` (`STORAGE_BACKEND=supabase`, cloud showcase):** Uses `httpx` against Supabase's PostgREST endpoint (no `supabase-py`, to keep the serverless bundle lean) for the Postgres tables defined in `supabase/migrations/001_init_rankguard.sql`:
  - `prediction_logs (prediction_id PK, batch_id, record_id, model_version, policy_version, probability, threshold_positive, selected, predicted_duration_sec, anomaly_warning, scored_at)`
  - `delayed_outcomes (prediction_id PK/FK, record_id, observed_y, observed_duration_sec, matured_at)`
  - `drift_reports (report_id PK, batch_id, model_version, valid_rows, rejected_rows, psi_json, jsd_json, alerts_json, created_at)`
  - `bundle_registry (version PK, is_active, sha256_manifest, rollback_reason, updated_at)`

### 3.4 FastAPI Request & Row-Level Error Contract (`src/rankguard/api.py`)
- **`POST /predict-batch`** validates the outer envelope (`len(records) <= 1000`, duplicate `record_id` detection).
- Each row is validated independently via Pydantic + domain bounds:
  - **Valid rows** proceed as a single vectorized DataFrame through `BundleManager.score_batch()`.
  - **Invalid rows** are appended to `errors: [{row_index, record_id, code, message, field}]` and **excluded** from `N` (the valid denominator for `floor(0.20 * N)`).
  - If `valid_count == 0` (all-invalid batch), return `200 OK` with `valid_count=0, selected_count=0, capacity_limit=0, results=[], errors=[...]`.
  - If `0 < valid_count < 5`, `capacity_limit = 0`, all valid rows receive probabilities and `selected = False`, plus a transparent warning `small_batch_floor_zero`.
- **Parity Enforcement:** Both `/predict` and `/predict-batch` invoke `predict.py`, aligning input columns strictly by schema name (`df[SCHEMA_COLUMNS]`) so shuffled input columns yield identical scores within `1e-6`.

### 3.5 Checkpointed Experiment Runner (`src/rankguard/train.py`)
- Computes a deterministic `run_id = sha256(dataset_hash + split_hash + feature_set + algorithm + sorted_hyperparams + seed)[:12]`.
- Before fitting, checks `reports/experiments.csv`: if a matching `completed` row exists for the exact same code/data/config hash, safely resumes without refitting (critical for Colab session disconnects).
- Enforces per-fit wall-time budget and catches exceptions cleanly, logging `status="failed"` + exception traceback without aborting the sweep.

---

### 3.6 Signal, Shift and Release Modules (v1.1)

| Module | Contract |
| :--- | :--- |
| `signal.py` | `null_distribution(y, folds, draws, seed) -> NullReport`; `verdict(candidate_scores, null) -> {SIGNAL, NO_DETECTABLE_SIGNAL}`; `tie_set(scores, null_sd, margin)`. Pure functions, no I/O. |
| `shift.py` | `window_table(df, windows)`, `vocab_coverage(train, other)`, `adversarial_auc(a, b, features, seed)`; accepts only development frames (asserts `record_id < 32950`). |
| `release.py` | `decide(final_metrics, gates) -> ReleaseDecision`; refuses to run unless `freeze_manifest.json` exists and the gate hash matches; writes `reports/release_decision.json`. |

## 4. Deployment Design (Phase 8 showcase — optional, UNVERIFIED until deployed)

1. **Zero training in the cloud.** Models are trained offline, frozen and hash-verified; only read-only bundles deploy.
2. **Python 3.12.** Vercel's Python runtime offers 3.12 (default), 3.13, 3.14; the version comes from `pyproject.toml` / `.python-version`, not from a `vercel.json` `runtime` field. (The starter's `python3.11` setting was wrong.)
3. **Layout.** Preferred: Vercel *Services* (beta) with `web/` (Next.js) + a thin backend under `deploy/vercel/api/`; fallback: two projects. Draft config and open questions in `deploy/vercel/`.
4. **Bundle budget.** Python limit is 500 MB uncompressed; the lean serving stack alone measures ≈377 MB. Keep `requirements-serve.txt` minimal, exclude `data/`, `notebooks/`, `reports/`, `tests/`, `docs/`, `web/` via `excludeFiles`, and measure the real bundle.
5. **Stateless rollback.** The active-bundle pointer lives in Supabase `bundle_registry`; `POST /bundles/activate` updates it so later invocations load the rolled-back bundle.
6. **Secrets.** Service-role key server-side only; the browser talks only to FastAPI.

## 5. Phased Implementation Plan (Antigravity Execution Map)

| Phase | Week | Primary modules | Exit gate / automated proof |
| :---: | :---: | :--- | :--- |
| **1** | 1 | `config.py`, `data.py`, `validation.py`, manifests, sealing, Makefile, CI skeleton | Hash-verified acquire; immutable `split_manifest.json`; final-test lock test; `test_data_contract.py` green |
| **2** | 2 | `features.py`, `shift.py`, EDA + shift notebook, leakage demo | Quality report; Population Shift Audit; fold-1 all-NaN test; 4 ablations logged; `LEAKAGE DEMO` stamped |
| **3** | 3 | `train.py`, `signal.py`, `evaluate.py` | 6 classifiers × 3 folds; null + verdicts; capacity & learning curves; failure capture |
| **4** | 4 | `calibrate.py`, `policy.py`, imbalance + bounded tuning | ≤ 72 fits logged; calibration comparison; hand-checked policy tests; binding-constraint report |
| **5** | 5 | `regression.py`, `unsupervised.py` | Lab A MAE + workload bias; Lab B stability, SVD ablation, IsolationForest drills |
| **6** | 6–7 | `predict.py`, `api.py`, `cli.py`, `monitor.py`, `chaos.py`, `storage/local_sqlite.py` | Parity ≤ 1e-6; all test groups green; 16 drills; drift + rollback verified |
| **7** | 8 | `reporting.py`, `release.py`, freeze, single-touch final test | Freeze committed; test evaluated once; CIs; model card; release decision; clean Colab repro; handover ZIP incl. binaries |
| **8** | post | `supabase_store.py`, `api/`, `web/`, CI polish | Only after 1–7 are green; verified deploy; `v1.0.0` tag |

---

## Implementation Reconciliation Addendum (`v1.0.2` / Post-Sweep `P0–P2`)

> Preserves historical `v1.3` module blueprint verbatim while documenting implemented `v1.0.2` engineering design:

- **Active Bundle & Versioning:** `ACTIVE_BUNDLE` (`"v1.0.2"`) is resolved centrally from `configs/trusted_bundles.json` (`src/rankguard/config.py`). Bundles `v1.0.0`, `v1.0.1`, and `v1.0.2` share identical `9/9` trained/calibrated/policy/schema/lab files; `v0.9.0` carries `C=0.5` weights marked `bundle_role="drill_only"` (`allow_drill_only=True` required).
- **Security & Trust Boundaries (`docs/THREAT_MODEL.md`):** `BundleManager.load` performs single-read `BytesIO` SHA-256 verification before `joblib.load` (`P1-3`) and exposes read-only `reference_stats` (`P2-2`); `reports/monitoring_reference_stats.json` is SHA-256 pinned (`1f074b0c…`); webhook alerts enforce `https://` (`P2-1`); `/bundles/activate` verifies Bearer auth ahead of failure-only IP rate limiting (`P0-6`); `load_final_test()` enforces `final_test_authorization.json` + dual consumed lock receipts (`P1-5`).
- **Diagnostics, Packaging & Chaos:** `requirements-serve.txt` isolates fast serving without `typer`/`pyarrow` (`rankguard[train]` `ImportError` diagnostics on missing extras, `P2-3`); `chaos.py` runs **`22`** drills (`D01–D22`, `P2-6`); `EXPERIMENT_CSV_COLUMNS` adds `"provenance"` (`P1-11`); `docs/decision_log.md` records accepted `ADR-001–ADR-023`.
