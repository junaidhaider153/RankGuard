# Technical Requirements Document (TRD) — RankGuard

**Project:** RankGuard (`Campaign Intelligence` Blueprint)  
**Document Version:** 1.1.0 (revised 2026-11-20; evidence in `docs/DATASET_ANALYSIS.md`)  
**Scope:** Exact mathematical, statistical, data, API, testing, and infrastructure specifications required to satisfy both the InvoZone 100-mark rubric and open-source production standards.

---

## 0. Verified Runtime & Pinned Stack

Verified by installing into fresh virtualenvs (`pip check` clean) and running the spike scripts on **Python 3.12.3**:

| Package | Pin | Package | Pin |
| :--- | :--- | :--- | :--- |
| numpy | 2.5.4 | pandas | 3.0.6 |
| scipy | 1.18.1 | scikit-learn | 1.9.1 |
| imbalanced-learn | 0.14.2 | joblib | 1.6.0 |
| pydantic | 2.14.4 | fastapi | 0.165.0 |
| httpx | 0.28.1 | typer | 0.29.2 |
| pytest | 9.2.0 | ruff / mypy | 0.17.6 / 2.4.1 |

- Python `>=3.12,<3.14`. **Python 3.11 is not used** (the earlier starter assumed it; Vercel's Python runtime offers 3.12, 3.13, 3.14).
- Verified API behaviours on this stack: `sklearn.frozen.FrozenEstimator` + `CalibratedClassifierCV(method="sigmoid")`; `imblearn.pipeline.Pipeline` with `RandomOverSampler` after a `ColumnTransformer`; `OrdinalEncoder(handle_unknown="use_encoded_value")` feeding HistGradientBoosting native categoricals. `cv="prefit"` is **not** used.
- pandas 3 uses a dedicated string dtype and copy-on-write: never rely on object-dtype string behaviour or chained assignment; add a CI job that runs the suite on the pinned stack.
- **Pandera is not part of the contract gate.** Validation is Pydantic (envelope/row) + vectorised pandas checks, one implementation shared by CLI, API and tests. Pandera may be used only in the offline audit notebook.
- **Artifact/runtime compatibility.** `freeze_manifest.json` records Python, scikit-learn, numpy, pandas, scipy and joblib versions; `BundleManager.load()` compares them with the installed ones and marks the service **not ready** on a scikit-learn/numpy/pandas mismatch (`bundle.verify_runtime_versions: true`). `requirements.txt` includes `requirements-serve.txt`, so train and serve pins cannot diverge.
- Colab: `notebooks/00_colab_bootstrap.ipynb` installs `requirements.txt`, prints versions and asks for a runtime restart; if the resolved versions differ from the pins, the notebook fails fast rather than continuing.

## 1. Authentic Dataset & Provenance Specification

| Property | Exact Specification |
| :--- | :--- |
| **Dataset** | UCI Bank Marketing (`bank-additional-full.csv`) |
| **Official Archive URL** | `https://archive.ics.uci.edu/static/public/222/bank+marketing.zip` |
| **Nested Archive Path** | `bank-additional.zip` -> `bank-additional/bank-additional-full.csv` |
| **DOI & License** | `10.24432/C5K306` — CC BY 4.0 (Moro, Rita, & Cortez, 2014) |
| **Format** | Semicolon-delimited (`sep=";"`), quoted text fields |
| **Verified Shape** | `41,188` rows x `21` raw columns (`20` inputs + target `y`) |
| **Label totals** | Published in the assignment (p.3); **deliberately not restated in this repo** — whole-file totals combined with development-block counts would let anyone derive final-test aggregates by subtraction. Validate the label *set* `{yes,no}` only. |
| **Verified Raw SHA-256** | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| **Metadata Column** | `record_id = 0..41187` inserted at index 0 after load; **never a model feature** |

**Ingestion Requirements:**
- Implement HTTP timeout (`60s`), exponential backoff retry (`3` attempts), and clear human-readable errors on network failure.
- Support manual CSV upload fallback running the exact same schema and SHA-256 verification.
- Persist `data/manifests/data_manifest.json` with `source_url`, `downloaded_utc`, `outer_archive`, `inner_archive`, `member`, `byte_size`, `sha256`, `rows`, `raw_columns`, and installed Python/library versions.

---

**Sealing (v1.1).** Immediately after hash verification, `data.py` writes development rows `[0, 32950)` to `data/interim/dev.parquet` and the final-test rows to `data/sealed/final_test.parquet` (both git-ignored). Only the whole-file provenance check (hash, shape, label set) reads all bytes; every other function receives the development frame. `load_final_test()` raises `FinalTestLockError` unless a valid `freeze_manifest.json` exists **and** `allow_final_test=True` is passed explicitly. This protects against agents and accidents; it cannot stop a human with the raw CSV — an instructor-held test file remains the stronger option (assignment p.7).

## 2. Canonical Temporal Split & Fold Specification

All splits preserve exact raw CSV row ordering via half-open intervals `[start, end)`:

| Partition | Row Range `[start, end)` | Row Count | Share | Permitted Operations |
| :--- | :--- | :---: | :---: | :--- |
| **Training** | `[0, 24712)` | 24,712 | 60% | EDA, quality audit, feature decisions, forward CV, tuning, base model & unsupervised fitting |
| **Calibration** | `[24712, 28831)` | 4,119 | 10% | Fit post-hoc probability calibrator on frozen base classifier only (unused in Regression Lab) |
| **Policy Validation** | `[28831, 32950)` | 4,119 | 10% | Choose raw vs. calibrated output; select thresholds & policy; select Regression Lab winner; error/slice analysis |
| **Final Test** | `[32950, 41188)` | 8,238 | 20% | **Single evaluation strictly after `freeze_manifest.json` commit.** Zero fitting or tuning permitted. |

### Expanding Forward Folds (Within Training Block Only)
- **Fold 1:** Train `[0, 10000)` -> Validate `[10000, 14904)`
- **Fold 2:** Train `[0, 14904)` -> Validate `[14904, 19808)`
- **Fold 3:** Train `[0, 19808)` -> Validate `[19808, 24712)`

**Invariants:**
- Disjoint row IDs across all 4 canonical partitions (`intersection == empty`, `union == 0..41187`).
- Every learned transformer fits strictly on the active training fold indices.
- Base model is NEVER refit on `train + calibration + policy_validation` prior to final test.

---

## 3. Feature Contracts & Preprocessing Requirements

### 3.1 Feature Sets
- **Set A (Conservative Core — Default Served):**
  - Numeric (`3`): `age`, `pdays` (transformed), `previous`
  - Categorical (`10`): `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, `poutcome`
- **Set B (Timing-Dependent Lab — Ablation Only):**
  - All Set A features + `prior_attempts = campaign - 1` + 5 macroeconomic indicators (`emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`).
- **Always Excluded from Production Inputs:** `duration`, `y`, `record_id`, raw `campaign`.

### 3.2 Mandatory Preprocessing Transformations
1. **Structural Gate (Pre-Pipeline):** Reject missing required columns, forbidden columns (`duration`, `y`), unexpected extra columns (configurable strict mode), invalid types (e.g., `age="forty"`), `NaN`/`Inf` where disallowed, and impossible domains (`age < 17` or `age > 120`, `previous < 0`, `pdays < 0`).
2. **Sentinel Handling (`pdays == 999`):**
   - Derive binary indicator `has_prior_contact = (pdays != 999).astype(int)`.
   - Replace `pdays == 999` with `np.nan` in `pdays_clean`, then impute using training-fitted median (or pass natively to `HistGradientBoosting`) so `999` is never treated as 999 elapsed days.
3. **Categorical Encoding:**
   - Compare keeping `"unknown"` as an explicit category vs. converting to missing + imputing.
   - Use `OneHotEncoder(handle_unknown="ignore")` for linear/tree/KNN branches; track unseen-category counts explicitly per batch/row.
   - Provide a documented dense or native-categorical branch for `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`, verifying memory before any densification.
4. **Required Feature Ablations (Evaluated on Training Forward Folds):**
   - Raw numeric vs. `log1p` on non-negative right-skewed count/recency features (never `log1p` signed economic indicators).
   - Valid extremes retained vs. training-only percentile clipping (never drop validation/test rows).
   - Ungrouped categories vs. training-frequency rare-category pooling.
   - Feature-family ablation: History removed vs. Customer attributes removed vs. Set A vs. Set B.

---

### 3.3 v1.1 Feature-Governance Additions

1. **All-NaN / constant columns.** Forward fold 1 trains on rows `[0, 10000)` in which no customer has `pdays != 999`, so `pdays_clean` is entirely NaN; `HistGradientBoosting*` raises `ValueError: window shape cannot be larger than input array shape`. Every numeric branch uses `SimpleImputer(strategy="median", keep_empty_features=True)`. Required test: `test_fold1_all_sentinel_column` fits both HGB pipelines on `[0, 10000)`.
2. **Cross-field warnings (never deletions):** `previous==0 & poutcome!="nonexistent"`; `previous>0 & poutcome=="nonexistent"`; `previous==0 & pdays!=999`; and the *informational* `previous>0 & pdays==999` (measured in 91–95% of previously-contacted rows — `has_prior_contact` flags only a minority; `previous` and `poutcome` carry the history).
3. **Regime-feature variants (pre-registered):** `A_full`, `A_no_month`, `A_no_regime` (drops `month`, `day_of_week`, `contact`). Served = `A_no_regime` unless `A_full` beats it by more than 2 × the null SD in mean forward-fold AP and in ≥ 2 of 3 folds (`configs/bank_marketing.yaml`).
4. **Unseen-category telemetry:** `month` in the training block has 6 levels; 28% / 39% of the calibration / policy rows carry months never seen in training. Row-level warnings `unseen_category: month=apr` plus a batch unseen-rate are mandatory, because the encoder silently neutralises them.
5. **Age support:** training age 18–61 vs 88–95 later. The percentile-clipping ablation must report behaviour for ages above the training maximum; trees saturate, linear models extrapolate.
6. **Rare levels:** `default=yes` (2 rows), `education=illiterate` (9), `poutcome=success` (6) in train — define the grouping/unseen behaviour explicitly.

## 4. Modeling, Imbalance, Calibration & Policy Mathematics

### 4.1 Classification Candidates & Tuning Budget
- **Required Candidates:** `DummyClassifier(strategy="prior")` / `most_frequent`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier` (start 100 trees, max 2 workers, cap `<= 300`), `HistGradientBoostingClassifier` (start 100 iters, cap `200`), `KNeighborsClassifier` (fixed dev subsample max `8,000` train / `2,000` val — marked non-comparable).
- **Imbalance Comparisons:** `none` vs. `class_weight="balanced"` vs. pipeline-isolated `RandomOverSampler` (optional: `SMOTENC` before one-hot encoding with explicit categorical mask).
- **Bounded Search:** Top 2 shortlisted candidates x max `12` configs x `3` forward folds = **`<= 72` total fits**.
- **Primary Selection Metric:** Mean forward-fold **Average Precision** (`sklearn.metrics.average_precision_score` — never silently substitute trapezoidal PR AUC). Tie-breakers: fold spread, inference speed, calibration evidence.
- **Experiment Log Columns (`reports/experiments.csv`):**
  `run_id`, `git_commit`, `dataset_hash`, `split_version`, `feature_set`, `preprocessing_config`, `algorithm`, `hyperparameters`, `imbalance_method`, `seed`, `fold_scores`, `mean_score`, `score_spread`, `fit_seconds`, `predict_seconds`, `peak_memory_mb`, `warnings`, `status`, `artifact_path`, `decision`.

### 4.1a Signal Gate G0 and Noise-Aware Selection (pre-registered)
- **Null:** mean forward-fold AP of random scores (equivalent in distribution to permuting labels within each validation fold): 300 draws, seed 2026. Preview on the training folds: mean 0.0595, **sd 0.0022**, 95th percentile 0.0631. Recompute in Phase 3 on the final fold definitions.
- **Verdict per candidate:** `SIGNAL` if mean forward AP > null p95, else `NO_DETECTABLE_SIGNAL`.
- **Tie rule:** candidates within 1 null-SD of the best mean AP are tied; choose the simplest / fastest / best-calibrated. Always report per-fold values and paired fold differences.
- **On `NO_DETECTABLE_SIGNAL`:** freeze the simplest tied candidate, mark ranking claims "unsupported", and continue every other deliverable. **Never** search seeds, folds or features to clear the gate.

### 4.2 Held-Out Probability Calibration
- Fit base pipeline on Training `[0, 24712)` only.
- Wrap frozen base pipeline using `sklearn.frozen.FrozenEstimator` (pinned `scikit-learn>=1.6`) inside `CalibratedClassifierCV(method="sigmoid")` fitted exclusively on Calibration `[24712, 28831)`.
- Compare raw vs. sigmoid-calibrated probabilities on Policy Validation `[28831, 32950)` using **Brier score**, **log loss**, and **reliability diagrams with bin counts**. (Isotonic calibration optional; document small-sample overfitting risk.)

**Calibration notes (v1.1).** Prevalence is 4.81% (train), 10.15% (calibration), 11.99% (policy validation), so the sigmoid calibrator mainly corrects an intercept (prior shift). With `cost/value = 0.05`, expect most calibrated scores to clear the EV break-even, leaving **capacity** as the binding constraint — measure and report the share of rows with `EV_i > 0` (inference to verify, not yet measured). Report raw vs calibrated mean prediction against observed rate on every block.

### 4.3 Decision Policy & Metrics Formulas
For a scored batch of `N` **valid** records with calibrated probabilities `p_i`:
- **Capacity Cap:** `C = floor(capacity_fraction * N)` (default `capacity_fraction = 0.20`). If `N < 5`, `C = 0` and zero records are selected.
- **Expected Value:** `EV_i = 100 * p_i - 5`.
- **EV + Capacity Policy:** Filter to records with `EV_i > 0`, sort by `(-p_i, record_id)` ascending, and select top `min(count(EV_i > 0), C)`.
- **Batch Evaluation Formulas** (`K = selected count`, `TP = observed yes among selected`, `P = total observed yes in batch`):
  - `precision_at_capacity = TP / K` if `K > 0` else `None` (`N/A`)
  - `recall_at_capacity = TP / P` if `P > 0` else `None` (`N/A`)
  - `lift_at_capacity = (TP / K) / (P / N)` if `K > 0 and P > 0` else `None` (`N/A`)
  - `offline_value = 100 * TP - 5 * K`
  - `expected_value = sum(100 * p_i - 5 for i in selected)`
- **Moving-Block Bootstrap (Final Test):** Block length `200`, `200` resamples over contiguous record positions for descriptive 95% CI on AP and `offline_value`.

---

### 4.4 Release Gates (formal)
Computed once by `release.py` from `final_metrics.json`, using the moving-block bootstrap and a random-selection baseline at the **test** prevalence: `GO` = AP lower bound > baseline AP ∧ lift@20% lower bound > 1 ∧ offline_value@20% > 0 ∧ relative Brier deterioration ≤ 0.25 ∧ zero hard failures; `LIMITED PILOT` = lift lower bound > 1 but value or calibration gate fails; else `NO-GO`. Gate values are committed in `freeze_manifest.json` before the test is opened.

## 5. Required Labs Technical Specifications

### 5.1 Required Lab A — Workload Duration Regression
- **Target:** `duration` (seconds). **Inputs:** Set A only (strictly exclude `y`).
- **Models:** `DummyRegressor(strategy="median")`, `Ridge`, `HistGradientBoostingRegressor`.
- **Target Transform:** Compare direct seconds vs. `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` evaluated strictly on original seconds scale.
- **Metrics:** Primary = **MAE (seconds)**; secondary = RMSE, R-squared, MedAE, total workload bias (`sum(pred) - sum(actual)`). Clip negative predictions to `0` prior to freeze.
- **Planning Output:** `handling_minutes = sum(max(predicted_seconds, 0) + 30) / 60`.
- **Diagnostics:** Document Jensen's inequality / Duan smearing bias explaining why `exp(pred_log) - 1` systematically underpredicts conditional mean total workload.

**Lab A additions (v1.1).** Add `HistGradientBoostingRegressor(loss="absolute_error")`. Preview on forward folds (Set A, un-tuned): median baseline MAE 159.2 s; Ridge 184.0; HGBR squared-error 185.5; HGBR absolute-error 158.7; log1p variants ≈160. MAE-optimal models under-forecast total workload by roughly 17–31%, mean-loss models by less (−1% to +19%) but with worse MAE. Therefore: select on MAE, report `total_workload_bias_pct` for every candidate, and choose the planning bias handling (`none` / scale factor fitted on training residuals / Duan smearing) on policy validation by absolute bias.

### 5.2 Required Lab B — Unsupervised Learning
- **Customer Segmentation:** Features = Set A customer/history subset (`age`, `job`, `marital`, `education`, `default`, `housing`, `loan`, `pdays_clean`, `has_prior_contact`, `previous`, `poutcome` — exclude `contact`, `month`, `day_of_week`, `y`, `duration`, `record_id`). Fit `MiniBatchKMeans` for `k = 2..6` on training only; compute silhouette on a fixed seeded sample `<= 3,000` rows; test 3 fixed seeds on shortlisted `k`. Inspect development subscription rates only *after* clusters are frozen.
- **Dimensionality Reduction:** Fit `PCA` (dense standardized) or `TruncatedSVD` (sparse one-hot) on training; record cumulative explained variance, plot 2 components, run 1 supervised ablation comparing AP, fit/predict runtime, and RAM.
- **Anomaly Detection:** Fit `IsolationForest` on training Set A inputs without `y`/`duration`. Tune alert percentile cutoff on development data only. Validate detection rates on seeded synthetic defect copies. At inference, attach `anomaly_flag: bool` and `anomaly_score: float` as warnings without blocking valid rows.

---

**Lab B additions (v1.1).** In the training block `pdays_clean` is NaN for 99.98% of rows and `previous == 0` for 99.5%; after excluding contact/month/day, segments are driven by age/job/marital/education/defaults. Report constant/near-constant columns, scale dominance of one-hot blocks, and silhouette stability over the 3 seeds; do not present clusters as personas. Add **adversarial validation** (FR-13): domain-classifier AUC between development blocks, with and without regime features (preview: ≈1.00 with, 0.68–0.76 without; control 0.51).

## 6. Service API, CLI & Bundle Specifications

### 6.1 FastAPI Endpoints (`src/rankguard/api.py`)
1. `GET /health`
   - Returns `200 OK` when bundle hashes match and artifacts are loaded: `{status: "ready", model_version, schema_version, policy_version, storage_backend, bundle_sha256_verified: true}`.
   - Returns `503 Service Unavailable` if any artifact is missing, corrupt, or fails SHA-256 verification.
2. `POST /predict`
   - Input: Single customer record JSON (optional `record_id`; auto-generates request-local key if omitted).
   - Output: `{record_id, prediction_id, subscription_probability, threshold_positive, predicted_duration_seconds, anomaly_warning, warnings: [...], model_version, schema_version, policy_version}`.
   - Note: Explicitly omits `selected` capacity flag because capacity selection is a batch-only decision.
3. `POST /predict-batch`
   - Input: `{records: [...], capacity_override?: float}` — hard limit **`<= 1,000` rows** (reject `> 1,000` with HTTP `422` / `413`).
   - Validation: Reject duplicate `record_id` within a batch; validate each row independently without dropping valid rows.
   - Output: `{batch_id, total_rows, valid_count, rejected_count, capacity_limit, selected_count, estimated_handling_minutes, policy_version, model_version, results: [...], errors: [...]}`.

### 6.1a Validation Contract Details (v1.1)
- Unknown payload fields are **rejected** (`strict_extra_fields: true`) — Drill 3 requires clear rejection; `y`, `duration`, `record_id`-as-feature and `campaign` are rejected with machine-readable codes.
- Stable error codes: `missing_field`, `forbidden_field`, `unexpected_field`, `invalid_type`, `out_of_range`, `non_finite`, `duplicate_record_id`, `invalid_shape`. Each error carries `row_index`, `record_id`, `field`, `code`, `message`.
- `capacity_override` must lie in `[0.0, 0.5]`; otherwise HTTP 422.
- Warnings (non-blocking): `unseen_category`, `anomaly_flag`, `small_batch_floor_zero`, `cross_field_note`.
- No raw payload logging; log `prediction_id`, `batch_id`, versions and counts only.

### 6.2 CLI Commands (`src/rankguard/cli.py`)
- `rankguard acquire` — Fetch & SHA-256 verify UCI dataset.
- `rankguard score-batch --input <in.csv> --output <preds.csv> --errors <errors.csv>` — Batch scoring with zero silent row loss.
- `rankguard monitor --batch <batch.csv>` — Run 3-layer telemetry & drift checks.
- `rankguard chaos-run --output <report.md>` — Execute all 16 seeded failure drills.
- `rankguard rollback --to-version <vX.Y.Z>` — Switch active bundle pointer and verify `/health`.

---

## 7. Failure Drills (16 Mandatory Scenarios) & Monitoring Specs

### 7.1 Controlled Failure Drills (`src/rankguard/chaos.py`)
- **Part 1 — Dirty Inputs (Drills 1–8):** (1) 5% injected missing values, (2) unseen/later job categories, (3) broken schema (dropped/renamed/extra/forbidden `y` or `duration`), (4) wrong types/ranges (`age="forty"`, negative age/previous, `NaN`/`Inf`, wrong shape), (5) `pdays=999` sentinel mistake ablation, (6) duplicate `record_id` in batch & batch replay, (7) shuffled input column order, (8) extreme valid inputs (old ages, high history counts, rare categories).
- **Part 2 — Modeling & Runtime (Drills 9–16):** (9) 5% training label flip (clean val), (10) seeded prevalence/imbalance shift, (11) covariate shift (20% `job` -> `"unknown"`), (12) `duration` leakage trap + exclusion test, (13) overfitting deep tree vs. regularized tree, (14) invalid hyperparameter + missing/corrupt artifact readiness failure, (15) CPU resource pressure & bounded compromise, (16) delayed-label replay (data/score monitoring first, outcome metrics after valid join).

**Natural drift replay (v1.1).** Replay the calibration and policy-validation blocks as 1,000-row batches against the frozen training reference. They drift genuinely (unseen `month`, channel mix 45% → 92–94% cellular, `default=unknown` 27.7% → 11–17%, age tail), so alerts fire on real development data — use them as the demonstration alert, and keep seeded corruptions for the drills. Delayed-label metrics need ≥ 200 positives per evaluated cohort (≈2 batches at 10–12% prevalence).

### 7.2 Drift Formulas & Alert Rules (`src/rankguard/monitor.py`)
- **Population Stability Index (PSI — Numeric):** Compute using frozen training quantile bin edges (`B = 10` bins) with Laplace smoothing `eps = 1e-6`:
  `PSI = sum((actual_i - expected_i) * ln(actual_i / expected_i))`
- **Categorical Drift (Jensen-Shannon Divergence & Total Variation Distance):** Explicit `"unknown"` + `"__unseen__"` buckets with smoothing `eps = 1e-6`:
  `TVD = 0.5 * sum(|p_i - q_i|)`, `JSD = 0.5 * KL(P || M) + 0.5 * KL(Q || M)` where `M = 0.5 * (P + Q)`.
- **Default Alert Triggers (Validated on 1,000-Row Replay):**
  - Any schema/artifact hash failure -> **HARD FAIL** (reject input / mark service not-ready).
  - Missing or `"unknown"` rate increase `> +5 percentage points` vs. reference for `2` consecutive batches (`>= 500` valid rows) -> **INVESTIGATE**.
  - Numeric `PSI > 0.20` for `2` consecutive batches -> **INVESTIGATE** (never auto-retrain on drift alone).
  - Labeled AP or lift drop `> 20%` relative to reference with `>= 200` observed positives -> **RETRAIN REVIEW**.

---

## 8. Mandatory Automated Test Groups (`pytest`)

1. `tests/unit/test_data_contract.py` — CSV hash/shape, target labels, `pdays=999` transform, domain bounds, permitted nulls, missing/forbidden columns, unseen categories.
2. `tests/integration/test_leakage_and_splits.py` — Disjoint partition IDs, chronological order preservation, forbidden-field guards, fold-isolated transformer fit verification.
3. `tests/unit/test_metrics_and_policy.py` — Positive class orientation, hand-checked 5-row toy example (`y=[1,0,1,0,0]`, `p=[0.9,0.8,0.7,0.3,0.1]`, 40% cap -> `K=2, TP=1, prec=0.5, rec=0.5, lift=1.25, value=90`), `P=0`, `K=0`, `N<5`, tie-breaking, duplicate IDs, all-invalid batch.
4. `tests/integration/test_model_parity.py` — Reloaded artifact parity (`<= 1e-6`), shuffled column alignment by name, notebook == CLI == API single == API batch parity.
5. `tests/integration/test_api_and_operational.py` — No target needed at inference, missing/corrupt artifact -> `503`, `>1,000` row rejection, rollback pointer test.
6. `tests/integration/test_chaos_drills.py` — Automated regression verification of seeded chaos scenarios.
7. `tests/unit/test_feature_pipeline.py` — fold-1 all-NaN `pdays_clean` fits for LogReg *and* HGB pipelines, sentinel decomposition, cross-field warnings, unseen-category warnings, batch-vs-single-row transform parity, age above training maximum.
8. `tests/unit/test_signal_gate_and_release.py` — null distribution reproducibility (seeded), verdict logic, tie rule, release gates on hand-built metric dictionaries, refusal to run before freeze, gate-hash mismatch rejection.
9. `tests/integration/test_final_test_lock.py` — `load_final_test()` raises before freeze; sealed file never read by development loaders; `@pytest.mark.final_test` tests are skipped by default.

---

## Implementation Reconciliation Addendum (`v1.0.2` / Post-Sweep `P0–P2`)

> Preserves historical `v1.3` technical contracts verbatim; authoritative executable values live in `configs/*.yaml` (`AGENTS.md` §0):

- **§4.1 Experiment Log Schema (`21` columns):** `EXPERIMENT_CSV_COLUMNS` in `src/rankguard/features.py` appends `"provenance"` (`"retroactive"` for the `55` pre-git `086f699` rows, `"live_git"` for newly executed runs) to the original `20` columns listed above.
- **§4.3 / §4.4 MBB & Release Gates (`ADR-019`, `ADR-020`):** Moving-block bootstrap uses **`2,000`** resamples (`block_length = 200`). Active candidate `v1.0.2` gates `GO` on `ap_ci_lower > random_ap` AND `chunked_lift_at_20pct_ci_lower > 1.0` (`1,000`-row batches) AND `chunked_value_uplift_over_random > 0.0` AND `brier_skill_score > 0.0` AND `hard_failures == 0` / contract & slice audits passed (`LIMITED PILOT` if ranking & ops gates pass while value uplift or `BSS` fails; else `NO-GO`). Relative-Brier `<= 0.25` from `v1.0.0` is superseded.
- **§6 CLI & Test Suite Layout:** `rankguard chaos-run` executes **`22`** drills (`D01–D22`). Planned test item #8 is implemented across [tests/unit/test_signal_gate.py](file:///d:/RankGuard/tests/unit/test_signal_gate.py) and [tests/unit/test_release_and_reporting.py](file:///d:/RankGuard/tests/unit/test_release_and_reporting.py), alongside `test_monitoring_and_storage.py`, `test_api_bounds.py`, `test_api_concurrency.py`, and `test_model_parity.py`. Missing `typer`/`pyarrow` raise explicit `rankguard[train]` `ImportError` diagnostics while keeping `requirements-serve.txt` lean.
