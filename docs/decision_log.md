# Architecture & Modeling Decision Log — RankGuard

> **Ownership note.** ADR-001–004 originated from the starter blueprint; ADR-005–018 were drafted from measured evidence and transitioned from `Proposed` to **`Accepted`** under `D-3` (`S-13`) with standardized UTC ISO-8601 timestamps and `S-01` Git provenance (`14c4583`, baseline tag `pre-final-test` at `086f699`). Pre-registered ADR-009 and ADR-010 retain their exact original body text untouched. Entries ADR-019+ record post-freeze measurement (`v1.0.1`) and final holdout decisions.

> **Rubric Standard:** Maintain at least **12 documented entries** across Weeks 1–8. Every entry MUST record: **Evidence**, **Alternatives Considered**, **Decision**, **Consequence**, and **Reconsideration Trigger**.

---

## ADR-001: Project Naming & Two-Layer Open-Source Architecture
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Git Commit:** `086f699` | **Phase:** 1 (Scope)
- **Evidence:** Public UCI Bank Marketing repositories overwhelmingly stop at leaky notebooks. Meanwhile, the InvoZone capstone specifies a complete CPU-only decision system (calibration, capacity policy, workload regression, 16 failure drills, drift monitoring) that generalizes cleanly to any capacity-constrained tabular workflow.
- **Alternatives Considered:**
  1. Build a narrow, single-purpose assignment repo named `invozone-bank-capstone`.
  2. Build an overly abstract AutoML framework from Week 1.
- **Decision:** Brand the project **RankGuard** with a two-layer layout: a clean reusable Python core (`src/rankguard/`) driven by YAML contracts, paired with **Campaign Intelligence** as its canonical flagship blueprint. Defer optional Next.js showcase UI (`web/`) strictly to Phase 8.
- **Consequence:** Delivers 100% rubric compliance during Weeks 1–8 without scope creep, while producing a cohesive, portfolio-grade open-source library.
- **Reconsideration Trigger:** If generic config abstractions add friction or delay any Weeks 1–7 rubric milestone, hardcode blueprint defaults inside `configs/bank_marketing.yaml` and refactor only in Phase 8.

---

## ADR-002: Immutable Chronological Splits & Single-Touch Final Test
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Git Commit:** `086f699` | **Phase:** 1 (Validation Protocol)
- **Evidence:** `bank-additional-full.csv` is supplied in chronological order spanning May 2008–November 2010 across a major macroeconomic shift. Random or stratified splitting leaks future regime structure into training and inflates metrics artificially.
- **Alternatives Considered:**
  1. Standard 80/20 random stratified train-test split.
  2. Refitting the winning model on `train + calibration + policy_validation` before scoring `final_test`.
- **Decision:** Freeze half-open canonical ranges in `split_manifest.json` (`train [0, 24712)`, `calibration [24712, 28831)`, `policy_validation [28831, 32950)`, `final_test [32950, 41188)`), enforce 3 expanding forward folds inside `train`, and block programmatic access to `final_test` until `freeze_manifest.json` is committed.
- **Consequence:** Development and final-test scores will likely look worse than random-split tutorials—and may even justify a `LIMITED PILOT` or `NO-GO` decision—but the evaluation evidence is scientifically honest.
- **Reconsideration Trigger:** Never altered for `v1.0.0`. Any refit on expanded historical rows must be versioned as `v2.0.0` and evaluated on a new future holdout.

---

## ADR-003: Serving Set A (Conservative Core) by Default Over Set B
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Git Commit:** `086f699` | **Phase:** 1 (Feature Governance)
- **Evidence:** Five macroeconomic indicators and `campaign` count carry unproven as-of availability timing and strongly correlate with the 2008–2010 calendar period. `duration` is strictly post-call target leakage.
- **Alternatives Considered:**
  1. Serve all 19 non-duration columns (Set B) by default to maximize training-fold AP.
  2. Drop all timing columns (`contact`, `month`, `day_of_week`) completely.
- **Decision:** Serve **Set A** (customer attributes, prior-campaign history with `pdays=999` decomposition, and planned `contact`/`month`/`day_of_week` under a documented scheduling assumption) by default. Run **Set B** strictly as a versioned sensitivity ablation, and quarantine `duration` inside `LEAKAGE DEMO - DO NOT DEPLOY`.
- **Consequence:** Lower apparent validation AP than Set B, but higher temporal robustness and transparent feature governance.
- **Reconsideration Trigger:** Promote specific Set B features to `v2.0.0` only if real upstream banking systems can guarantee as-of timestamps and publication lags, and forward-fold ablations confirm stable lift under regime change.

---

## ADR-004: Swappable `TelemetryStore` (Local SQLite Default + Optional Supabase Cloud Showcase)
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Git Commit:** `086f699` | **Phase:** 1 (Architecture)
- **Superseded in part by:** `ADR-023` (2026-12-09) — the optional Supabase cloud showcase adapter is superseded by local/self-hosted Docker + SQLite deployment (`STORAGE_BACKEND=local` remains active).
- **Evidence:** The InvoZone handover strictly mandates zero secret keys, zero paid accounts, and full offline/Colab CPU reproducibility. Simultaneously, deploying a live portfolio showcase on Vercel (stateless Python serverless + Next.js) requires durable persistence for prediction logs, delayed-label joins, drift history, and rollback pointers.
- **Alternatives Considered:**
  1. Hardcode Supabase everywhere (violates zero-secret Colab requirement).
  2. Use local JSON files only (breaks live rollback & telemetry persistence on stateless Vercel functions).
- **Decision:** Implement a `TelemetryStore` protocol in `src/rankguard/storage/` defaulting to `STORAGE_BACKEND=local` (`LocalSQLiteStore`) with zero secrets required, and add `SupabaseStore` (`STORAGE_BACKEND=supabase`, implemented over `httpx`/PostgREST rather than `supabase-py`) strictly as an opt-in adapter for Vercel deployment in Phase 8.
- **Consequence:** Single codebase satisfies both 100% offline Colab grading and stateful cloud demo deployment cleanly.
- **Reconsideration Trigger:** Reconsider adding `supabase-py` only if Phase 8 ever needs Auth/Storage SDK features beyond simple PostgREST queries and the measured Vercel Python bundle stays safely below the 500 MB limit.

---

## ADR-005: Python 3.12 and an exactly pinned, verified stack
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 1
- **Evidence:** Vercel's Python runtime offers 3.12/3.13/3.14 only; the starter assumed 3.11. A fresh venv with the pins in `requirements.txt` passes `pip check`; the spike scripts run on scikit-learn 1.9.1 / pandas 3.0.6 / numpy 2.5.4.
- **Alternatives:** Python 3.11 + older libraries; floating `>=` versions.
- **Decision:** `requires-python >=3.12,<3.14`, `.python-version = 3.12`, exact pins.
- **Consequence:** Reproducible parity within 1e-6; Colab bootstrap must check versions and fail fast; `BundleManager` refuses a bundle whose recorded scikit-learn/numpy/pandas versions differ from the runtime (SVC-011). Note: Python 3.11 was proposed in review as "aligned with Vercel" — Vercel's docs list only 3.12/3.13/3.14, so it was rejected.
- **Reconsider if:** Colab's default Python/libraries cannot install the pins.

## ADR-006: One validation implementation (Pydantic + pandas); Pandera offline only
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 1
- **Evidence:** The starter put Pandera in the contract gate but excluded it from `requirements-serve.txt`; bundle headroom on Vercel is ≈120 MB.
- **Alternatives:** Pandera everywhere; two validators (offline/online).
- **Decision:** Single contract in `validation.py`; Pandera allowed only in the audit notebook.
- **Consequence:** No train/serve validation drift; smaller serving bundle.
- **Reconsider if:** Pandera's expressiveness is needed for the audit report — keep it optional.

## ADR-007: `keep_empty_features=True` on every numeric imputer
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 2
- **Evidence:** In fold 1 (`[0,10000)`) no row has `pdays != 999`, so `pdays_clean` is all-NaN; HistGradientBoosting raised `ValueError: window shape cannot be larger than input array shape` (reproduced; constant and single-level categorical columns do not fail).
- **Alternatives:** Pass NaN natively to HGB (the starter's plan); drop empty columns per fold.
- **Decision:** Median imputer with `keep_empty_features=True`; regression test `test_fold1_all_sentinel_column`.
- **Consequence:** Identical feature layout in every fold and at inference.
- **Reconsider if:** a future scikit-learn release handles all-NaN columns natively.

## ADR-008: Keep the mandated `pdays=999` decomposition; add an informational cross-field note
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 2
- **Evidence:** `previous>0 & pdays==999` in 124/130 (train), 825/872 (calibration), 1152/1273 (policy) rows; other cross-field rules clean in train.
- **Alternatives:** Define `has_prior_contact` as `previous>0`; ignore.
- **Decision:** Keep `has_prior_contact = pdays != 999` (assignment p.8); rely on `previous`/`poutcome` for history; warn informationally.
- **Consequence:** Drill 5 will likely show little gain — report it honestly.
- **Reconsider if:** the mentor accepts a `previous>0` flag as an extra feature.

## ADR-009: Regime-feature policy — serve `A_no_regime` by default
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 2–3 (pre-registered)
- **Evidence:** Adversarial AUC train↔calibration 1.000 with calendar/channel features, 0.733 without; 28%/39% of later rows have unseen months; cellular share 45% → 92–94%.
- **Alternatives:** Serve all of Set A; drop only `month`.
- **Decision:** Run `A_full`, `A_no_month`, `A_no_regime`; keep regime features only if the gain exceeds 2 × null SD in mean forward AP and appears in ≥ 2 of 3 folds.
- **Consequence:** Less period memorisation; possibly lower forward-fold AP.
- **Reconsider if:** the mentor confirms the planned-contact assumption makes channel/month legitimately predictive and stable.

## ADR-010: Signal Gate G0 and noise-aware selection
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 3 (pre-registered)
- **Evidence:** Forward-fold mean AP for Set A models 0.053–0.061 vs random-null mean 0.0595 (sd 0.0022, p95 0.0631); LogReg fold AUCs 0.567/0.524/0.411.
- **Alternatives:** Pick the highest mean AP; add more tuning.
- **Decision:** Null from random scores; verdict `SIGNAL`/`NO_DETECTABLE_SIGNAL`; candidates within 1 null-SD are tied → prefer simpler/faster/better-calibrated.
- **Consequence:** Prevents selecting noise; negative results become defensible.
- **Reconsider if:** the null SD recomputed in Phase 3 differs materially from 0.0022.

## ADR-011: Workload regression — MAE selection with a total-bias co-gate
- **Status:** Accepted | **Originated:** 2026-12-01T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 5
- **Evidence:** On `A_no_regime` forward folds (`train [0, 24712)`), `ridge_log1p` achieves the lowest mean forward-fold MAE (`158.7156 s`), ahead of `hgb_log1p` (`158.9196 s`), `dummy_median` (`159.1861 s`), `hgb_absolute_error` (`159.3639 s`), `ridge` (`181.1368 s`, `36` negative predictions clipped on `policy_validation`), and `hgb_squared_error` (`181.6872 s`). On `policy_validation [28831, 32950)` (`calibration` unused), unadjusted `ridge_log1p` under-forecasts total workload by **`-33.78%`** (`14,390.14` vs `20,681.22` actual handling minutes) due to Jensen's inequality / retransformation bias, whereas training-fitted `duan_smearing` (`factor = 1.47103`) gives **`-2.42%`** (`20,230.58` handling minutes vs `-2.43%` for `scale_factor` and `-33.78%` for `none`). Because `duan_smearing` was chosen on `policy_validation`, `-2.42%` is **selected on policy validation** (not validated out-of-sample on this block).
- **Alternatives:** Select on RMSE; ignore workload bias; use unadjusted `expm1` predictions.
- **Decision:** Freeze `ridge_log1p` (`artifacts/v1.0.0/reg_pipeline.joblib`) selected by forward-fold MAE, clip negatives to `0`, and apply training-fitted `duan_smearing` (`artifacts/v1.0.0/reg_metadata.json`) chosen on `policy_validation` by `abs(total_workload_bias_pct)`.
- **Consequence:** `-2.42%` (`MAE 185.73 s` vs `176.57 s` unadjusted) is reported strictly as **"selected on policy validation"** while reserving true out-of-sample validation for `final_test [32950, 41188)` (`S-18`).
- **Reconsider if:** Policy-validation bias exceeds `10%` under a new campaign regime or call-duration distribution shifts sharply.

## ADR-012: Sealed development/final-test frames
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 1
- **Evidence:** The starter's lock was a code check; the raw CSV still contains the test rows.
- **Alternatives:** Lock only in code; instructor-held file.
- **Decision:** Write dev rows and test rows to separate files after hash verification; loaders see dev only; pursue an instructor-held file (mentor Q2).
- **Consequence:** Agents and accidents cannot leak test rows; a human still could.
- **Reconsider if:** the instructor supplies the test file.

## ADR-013: Vercel/Supabase showcase is optional, unverified, and deferred
- **Status:** Accepted | **Originated:** 2026-11-20T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 8
- **Superseded by:** `ADR-023` (2026-12-09) — Vercel/Supabase cloud showcase is retired in favor of local/self-hosted Docker + SQLite deployment.
- **Evidence:** 500 MB Python limit vs ≈377 MB measured serving stack; Services is beta; no deployment has been attempted.
- **Alternatives:** Streamlit; local-only demo.
- **Decision:** Phase 8 only after Phases 1–7 pass; validate with `vercel dev`; `httpx` for Supabase; two-project fallback.
- **Consequence:** Rubric work is never blocked by deployment risk.
- **Reconsider if:** the bundle exceeds the limit — then ship a local demo plus recorded walkthrough.
- **Addendum (2026-12-06T17:37Z, P0-5):** After converting `src/rankguard/__init__.py` to lazy exports and moving `matplotlib`/`seaborn`/`imblearn` imports inside training/plotting functions, an isolated `requirements-serve.txt` + `rankguard` (`--no-deps`) virtual environment imports `rankguard.api`, boots `create_app()` against `v1.0.1`, and measures **`317.37 MB`** in `site-packages` (well under Vercel's `500 MB` limit).

---

## Phase 2 Testable Hypotheses (Training EDA & Development Shift Audit)

> **Provenance:** Measured on training `[0, 24712)` and development shift comparisons `[0, 32950)` in [`reports/data_quality_report.json`](../reports/data_quality_report.json), [`reports/shift_audit.json`](../reports/shift_audit.json), [`reports/experiments.csv`](../reports/experiments.csv), and [`reports/leakage_demo.json`](../reports/leakage_demo.json).

### H1 — Calendar and channel features memorize temporal regime rather than generalizable propensity
- **Observation:** `month` has only 6 levels in `train` (`may`–`nov`), while `calibration` has 1,151 unseen-month rows (27.94%: `apr`, `dec`, `mar`) and `policy_validation` has 1,599 unseen-month rows (38.82%: `apr`). `contact=cellular` jumps from 45.54% in `train` to 91.87% (`calibration`) and 93.74% (`policy_validation`). Adversarial AUC for `A_full` is `0.9998` (`train~calibration`) and `0.9972` (`train~policy_validation`) vs `0.4955` on random training halves.
- **Explanation:** Contact schedule and channel mix reflect campaign-level operations across calendar waves rather than stable individual customer preferences.
- **Risk:** Models including `month`, `day_of_week`, and `contact` overfit to period boundaries and receive silently zeroed one-hot columns on unseen future months.
- **Action:** Pre-register `A_no_regime` as the default served feature variant (ADR-009), keeping regime features only if `A_full` beats `A_no_regime` by `> 2 × null_sd` in mean forward AP and in `>= 2/3` folds; emit mandatory `unseen_category` warnings at inference.
- **Validation:** Forward-fold HGB ablation in [`reports/experiments.csv`](../reports/experiments.csv) confirms `A_no_regime` (`0.060506` mean AP) outperforms `A_full` (`0.052929`) and `A_no_month` (`0.054050`).

### H2 — Prior-campaign history is unlearnable from `[0, 24712)` despite strong post-training signal
- **Observation:** Only `130` of `24,712` training rows (`0.526%`) have `previous > 0` (`poutcome=success`: `6` rows), whereas `calibration` has `21.17%` (`872` rows) and `policy_validation` has `30.91%` (`1,273` rows). Dropping all history features (`pdays`, `previous`, `poutcome`) on `A_no_regime` HGB leaves mean forward-fold AP identical to 6 decimals (`0.060506` vs `0.060506`).
- **Explanation:** The frozen chronological cut places the first campaign wave (predominantly cold contacts) in training and repeat-campaign waves in later blocks.
- **Risk:** Expecting high ranking lift under `v1.0.0` would invite illegal peeking or temporal leakage; forward-fold Set A models remain near the random-score floor.
- **Action:** Preserve the immutable split, evaluate Signal Gate G0 honestly in Phase 3 (ADR-010), and defer any expanded-window retraining study strictly to post-freeze `EXP-001`.
- **Validation:** Feature-family ablation (`no_history` vs `A_no_regime` HGB) in [`reports/experiments.csv`](../reports/experiments.csv) and `vocab_coverage` / `block_summary_table` in [`reports/shift_audit.json`](../reports/shift_audit.json).

### H3 — `pdays == 999` co-occurs with `previous > 0` in >90% of previously contacted rows
- **Observation:** In `train`, `124` of `130` rows with `previous > 0` still carry `pdays == 999` (95.4%), as do `825 / 872` in `calibration` (94.6%) and `1,152 / 1,273` in `policy_validation` (90.5%). Meanwhile, fold 1 (`[0, 10000)`) has zero rows with `pdays != 999`, leaving `pdays_clean` 100% NaN.
- **Explanation:** `pdays=999` encodes "no recent recency recorded / never contacted within recency window" rather than strictly `previous == 0`, while fold-1 emptiness is an artifact of early chronological rows.
- **Risk:** Treating `999` as numeric days distorts linear/tree splits, whereas naive median imputation without `keep_empty_features=True` crashes `HistGradientBoostingClassifier` on fold 1.
- **Action:** Enforce `PdaysSentinelTransformer` (`has_prior_contact`, `pdays_clean` with `999 -> NaN`), `SimpleImputer(strategy="median", keep_empty_features=True)`, and log `previous > 0 and pdays == 999` as an `INFORMATIONAL` cross-field check (never deleting rows).
- **Validation:** `test_fold1_all_sentinel_column_synthetic`, `test_fold1_all_sentinel_column_real_train_slice`, and `test_cross_field_warnings_never_delete_rows` pass in [`tests/unit/test_feature_pipeline.py`](../tests/unit/test_feature_pipeline.py).

### H4 — `"unknown"` levels carry informative signal and heavy-tailed / out-of-range ages shift post-training
- **Observation:** `default="unknown"` occurs in `27.70%` (`6,845` rows) of `train` (dropping to `11.09%` in `calibration` and `17.36%` in `policy_validation`), with `default="yes"` appearing in only `2` train rows and `education="illiterate"` in `9`. Training `age` spans `18–61` (`p99 = 59`), while `calibration` reaches `95` (`p99 = 68`) and `policy_validation` reaches `88` (`p99 = 66`).
- **Explanation:** Imputing `"unknown"` to the mode collapses a large non-random missingness indicator, while linear models extrapolate linearly for ages `> 61` unless clipped.
- **Risk:** Replacing `"unknown"` with the mode increases fold spread (`0.00564` vs `0.003689` on LogReg) and lowers mean AP (`0.059439` vs `0.059736`); unclipped linear models extrapolate on elderly out-of-range callers.
- **Action:** Keep `"unknown"` distinct (`unknown_strategy="keep"`), preserve training-only `QuantileClipper` as a documented ablation, and enforce domain bounds `[17, 120]` at the validation gate.
- **Validation:** Ablations in [`reports/experiments.csv`](../reports/experiments.csv) (`unknown="impute"`, `clip=0.99`, `rare=20`, `log1p=True`) and `test_age_above_training_max_raw_vs_clipped`.

### H5 — `duration` creates ~9.3× artificial AP inflation via post-call leakage, while Set B macro indicators fail cross-block transfer
- **Observation:** Including post-call `duration` boosts HGB mean forward-fold AP from `0.052929` to `0.491294` (mean ROC-AUC `0.933857`), a `9.28×` jump. Meanwhile, Set B's `euribor3m` (`4.191–5.045` in `train` vs `1.410–4.191` in `calibration` and `1.299–1.410` in `policy_validation`) and `emp.var.rate` / `nr.employed` are nearly disjoint across blocks and yield higher spread (`0.007036`) and lower AP (`0.058077`) than `A_no_regime` (`0.060506`).
- **Explanation:** Call duration is determined by the conversation outcome itself, and macro indicators act as deterministic timestamp proxies for 2008–2010 crisis waves.
- **Risk:** Shipping either `duration` or unverified macro indicators causes catastrophic offline-to-online degradation when regimes or call workflows shift.
- **Action:** Enforce `validate_no_forbidden_columns` to reject `duration`, `y`, `record_id`, and raw `campaign` in production pipelines, stamp every leakage diagnostic `LEAKAGE DEMO - DO NOT DEPLOY`, and keep Set B strictly as an ablation.
- **Validation:** `test_production_excludes_forbidden_columns_and_leakage_demo_stamped` and [`reports/leakage_demo.json`](../reports/leakage_demo.json).

---

## ADR-014: Base Classifier Shortlist & Bounded-Tuning Winner (`LogisticRegression(C=0.1)`)
- **Status:** Accepted | **Originated:** 2026-12-01T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 3–4
- **Evidence:** In Phase 3 forward-fold baselines (`A_no_regime`), all 5 comparable models fell below Signal Gate G0 `null_p95 = 0.063681` (`null_sd = 0.002324`), yielding `NO_DETECTABLE_SIGNAL`. Four comparable learners (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier`) lay within `1 × null_sd` of the best (`0.060506`), so `LogisticRegression` and `DecisionTreeClassifier` were shortlisted. In Phase 4 bounded tuning (`72 / 72` fits across `12` configs × `2` candidates × `3` folds), all 24 configs remained below `null_p95` (`best = 0.062765`), and 9 LogReg configs tied within `1 × null_sd`. Across fixed seeds `[42, 101, 2026]`, `LogisticRegression(C=0.1, class_weight=None)` produced `mean_ap = 0.061392` with `sd_across_seeds = 0.0`.
- **Alternatives Considered:**
  1. Pick the highest noisy point estimate (`LogisticRegression(C=0.01, class_weight="balanced")`, `0.062765`).
  2. Pick a deeper tree (`DecisionTreeClassifier`) or higher-capacity nonlinear ensemble (`HGB`).
- **Decision:** Select **`LogisticRegression(C=0.1, class_weight=None)`** on `A_no_regime` via the pre-registered ADR-010 noise-aware tie-break, while labelling forward-fold ranking claims `"unsupported"`.
- **Consequence:** Avoids overfitting fold noise, keeps inference fast and deterministic, and preserves native training-prevalence log-odds before held-out calibration.
- **Reconsider if:** Additional pre-call historical features become available in a future `v2.0.0` dataset where Signal Gate G0 clears `null_p95` cleanly.

## ADR-015: Imbalance Handling — Retain Native Prevalence (`imbalance_method="none"`)
- **Status:** Accepted | **Originated:** 2026-12-01T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 4
- **Evidence:** On forward folds (`A_no_regime`, validation prevalences untouched at `[0.054445, 0.060563, 0.059135]`), `LogisticRegression` achieved `0.059736` (`none`, sd `0.003689`) vs `0.062114` (`class_weight="balanced"`, sd `0.005405`) vs `0.062665` (`RandomOverSampler`, sd `0.005542`); `DecisionTreeClassifier` achieved `0.058639` (`none`) vs `0.059451` (`class_weight`) vs `0.059400` (`RandomOverSampler`). Differences are within ~1.2 `null_sd` (`0.002324`), remain below `null_p95`, and both balancing methods inflate fold spread while distorting uncalibrated probabilities away from true prevalence.
- **Alternatives Considered:**
  1. `class_weight="balanced"` (higher fold spread, distorts base log-odds prior).
  2. Pipeline-isolated `RandomOverSampler` (adds resampling variance without clearing Signal Gate G0).
- **Decision:** Retain `imbalance_method="none"` for the `v1.0.0` base classifier and rely on held-out sigmoid calibration (`ADR-016`) + capacity/EV ranking (`ADR-017`) rather than synthetic oversampling.
- **Consequence:** Cleaner probability calibration and lower fold-to-fold variance (`reports/phase4_calibration_policy_report.json`).
- **Reconsider if:** A future model family with severe minority-collapse shows statistically significant AP gain (> `2 × null_sd`) under pipeline-isolated oversampling.

## ADR-016: Held-Out Sigmoid Calibration on `FrozenEstimator` Over Raw Probabilities
- **Status:** Accepted | **Originated:** 2026-12-01T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 4
- **Evidence:** Base `LogisticRegression(C=0.1)` fitted on `train [0, 24712)` (`observed_rate = 0.048074`) outputs `raw_mean_pred = 0.051013` on `calibration [24712, 28831)` (`observed = 0.101481`) and `0.057094` on `policy_validation [28831, 32950)` (`observed = 0.119932`). Wrapping the frozen base model in `FrozenEstimator` and fitting `CalibratedClassifierCV(method="sigmoid")` strictly on `calibration` adjusts the intercept (`calibrated_mean_pred = 0.101482` on `calibration`, `0.105326` on `policy_validation`), reducing `policy_validation` Brier score from `0.112520` → **`0.106312`** and log-loss from `0.417830` → **`0.368972`** while preserving rank order (`AP = 0.180146`, `ROC-AUC = 0.576686`).
- **Alternatives Considered:**
  1. Serve raw probabilities (under-predicts by > 6 percentage points due to 4.8% → 12.0% prior shift, causing EV threshold `p > 0.05` to misfire).
  2. Fit `isotonic` calibration on 4,119 rows (higher overfitting risk on binned small counts).
- **Decision:** Serve **sigmoid-calibrated probabilities** fitted on `FrozenEstimator(base)` using `calibration [24712, 28831)` only.
- **Consequence:** Corrects the train-to-calibration prior shift cleanly, though the intercept remains exposed if future blocks (`final_test` or production) shift prevalence further.
- **Reconsider if:** Post-freeze monitoring detects > 5 pp prevalence drift requiring recalibration in `v2.0.0`.

## ADR-017: Frozen EV + Capacity Policy (`20%` Cap Binds; EV `p > 0.05` Is Vacuous)
- **Status:** Accepted | **Originated:** 2026-12-01T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 4
- **Evidence:** On `policy_validation` (`N = 4,119`, `P = 494`, `11.99%` prevalence) with calibrated probabilities (`sigmoid` on `calibration`) and teaching unit economics (`value = 100`, `cost = 5`, break-even `p > 0.05`), `4,112 / 4,119` rows (**`99.83%`**) clear `EV_i > 0`, while `20%` capacity allows `C = floor(0.20 × 4119) = 823` calls. Consequently **EV contributes nothing under current economics (`expected_value_capped_20pct == capacity_only_20pct` identically)**; **capacity—not EV—is the operative constraint**. Break-even sensitivity (`reports/phase4_calibration_policy_report.json` + Chart 14) shows EV only becomes binding at `p_breakeven >= 0.12` (`call_cost >= 12` at `value = 100`). In addition, because the serving API caps batches at `1,000` rows and applies the `20%` cap **per batch**, contiguous `1,000`-row chunk evaluation yields `5` batches with `lift mean = 1.5934` (`std = 0.4565`, range `1.0348–2.1429`) and pooled per-batch `offline_value = 10,985.0` (`lift = 1.5298`) vs single-shot global pooled `policy_validation` (`11,985.0`, `lift = 1.6311`). Under single-shot `policy_validation`, `expected_value_capped` at `20%` achieves `TP = 161`, `precision = 0.1956`, `recall = 0.3259`, vs random `5,755.41` and call-none `0.0` (vs `fixed_threshold = 0.50`: `K = 34`, `TP = 12`, `offline_value = 1,030.0`).
- **Alternatives Considered:**
  1. `fixed_threshold = 0.50` (selects only 34 calls, sacrificing > 91% of available value).
  2. `capacity_only` without EV floor (currently identical in outputs, though retaining the EV floor protects against extreme low-probability batches if unit economics change).
- **Decision:** Document explicitly that **`20%` capacity (not `EV > 0`) is the operative constraint** and that served `1,000`-row batches slightly underperform single-shot pooled offline metrics (`10,985.0` vs `11,985.0`); freeze `expected_value_capped` (`capacity_fraction = 0.20`, `value = 100`, `cost = 5`, deterministic tie-break by ascending `record_id`, `N < 5 -> 0` + `small_batch_floor_zero` warning) in [`artifacts/v1.0.0/policy.json`](../artifacts/v1.0.0/policy.json).
- **Consequence:** Transparent, auditable call-queue selection; downstream reports compare served per-batch behaviour alongside global block totals, and probability reliability bins merge any bin with `< 30` rows (`cal_counts = [2103, 1958, 58]`, avoiding 3–12 row overconfidence spikes).
- **Reconsider if:** Real unit economics increase `cost / value` to `>= 0.12` (where EV actively filters) or calibrated base-rate drift drops probability mass below break-even (triggering the monitored intercept-recalibration procedure in `docs/RUNBOOK.md`).

## ADR-018: Unsupervised Anomaly Threshold & Lab B Choices (`OrdinalEncoder` + `0.02` Quantile, Warn-Only)
- **Status:** Accepted | **Originated:** 2026-12-01T00:00:00Z | **Accepted:** 2026-12-06T13:22:05Z | **Git Commit:** `14c4583` (baseline `086f699`) | **Phase:** 5
- **Evidence:**
  1. *Segmentation (`MiniBatchKMeans`, `y` unused):* In `train [0, 24712)`, `99.47%` of rows have `previous == 0` and `99.98%` have `pdays == 999`. `k = 2` maximizes the 3,000-row training silhouette (`0.15114`) with 3-seed stability (`mean_ari = 0.7565` across `[42, 101, 2026]`); clusters are driven by demographics/defaults and one-hot scale dominance, not personas.
  2. *SVD Ablation:* 20 `TruncatedSVD` components explain `96.94%` of sparse variance; `svd_15 + LogReg` yields `0.062863` mean forward AP (`2.23s` fit, `13.37 MB`) vs `0.061392` baseline (`1.77s` fit, `10.19 MB`) — still below `null_p95`, so full sparse `LogReg` is retained.
  3. *IsolationForest:* Using `OneHotEncoder(handle_unknown="ignore")` silently zeroed unseen categories, yielding `0.0%` detection on seeded synthetic corruptions at the `0.02` quantile. Switching to the `OrdinalEncoder(unknown_value=-1)` branch preserves unseen codes (`11` dense features) and achieves `38.5%` synthetic-defect detection at `0.02` (`69.5%` at `0.05`) while flagging `2.0%` of `train`, `12.14%` of `calibration`, and `16.85%` of `policy_validation` natural drift.
- **Alternatives Considered:**
  1. `IsolationForest` on `OneHotEncoder(handle_unknown="ignore")` (blind to unseen categories).
  2. Blocking or dropping flagged rows at inference, or setting cutoff at `0.05` (`26.85%` false alarms on `policy_validation`).
- **Decision:** Freeze `IsolationForest(n_estimators=100)` on `OrdinalEncoder(unknown_value=-1)` Set A inputs (`no y / no duration`) at the **`0.02` training quantile** (`score_samples <= -0.61672`) in `artifacts/v1.0.0/anomaly_detector.joblib`, strictly as a non-blocking `anomaly_flag` warning.
- **Consequence:** Unseen-category and extreme-feature anomalies trigger transparent telemetry without ever dropping valid customer records.
- **Reconsider if:** Natural drift alert rate on stationary batches exceeds `10%` or Phase 6 chaos drills show missed defect classes requiring a higher quantile or univariate bounds check.

<!-- Add ADR-019 onward during Phases 6–7:
  ADR-021 final GO/LIMITED PILOT/NO-GO -->

## ADR-019: Measurement-Only `v1.0.1` Re-Freeze (`2,000` Bootstrap Resamples, Realigned Gate Wording & Full `no_go_criteria`)
- **Status:** Accepted | **Date:** 2026-12-06T12:21:26Z | **Git Commit:** `8ef052b` | **Phase:** 7 (`S-03` / `D-2`)
- **Evidence:** In `v1.0.0`, `release_gates.bootstrap.n_resamples = 200` left the 95% lower CI bound (`2.5th` percentile) resting on ~5 draws; `v1.0.0` `limited_pilot.rule` text omitted `ap_ci_lower > random_ap` even though `PRD §7` and `release.py` treat unrescued `NO_DETECTABLE_SIGNAL` as `NO-GO`; and two `no_go_criteria` (`severe unmitigated slice collapse` and `leaky feature contract violation`) were prose-only. Under human-lead sign-off (`D-2`), a measurement-only re-freeze `v1.0.1` was created (`freeze_manifest_sha256 = 26fd0a8e3efe5bf2e3aa13b4d029464390fb1bbd392fd97476f4ed5b06f0907a`, `release_gates_sha256 = 352eff8f75f1143af46e22ccbb643b2094c1ce4dc681f19c188af949aa03271f`), keeping all nine frozen `v1.0.0` model/policy/lab files and `artifacts/v1.0.0/` byte-identical and passing full rehearsal on `policy_validation [28831, 32950)` (`4,119` rows, `2,000` resamples, `hard_failures = 0`, `feature_contract_passed = True`, `slice_collapse_passed = True`).
- **Alternatives Considered:**
  1. Mutate `artifacts/v1.0.0/freeze_manifest.json` in place (forbidden post-freeze mutation).
  2. Refit model weights on `[0, 32950)` (`Option B`, rejected by human lead under `D-1`).
- **Decision:** Freeze measurement-only bundle **`v1.0.1`** with `n_resamples = 2,000`, aligned `LIMITED PILOT` wording requiring **both** `ap_ci_lower > random_ap` and `lift@20% lower CI > 1.0`, live computation of `hard_operational_or_parity_failures` and `feature_contract_audit`, and measurable slice-collapse check (`!weak_evidence` with `selected_count >= 20` and `within_slice_lift < 0.5`).
- **Consequence:** Tightens bootstrap tail precision, removes `release.py` vs freeze-text ambiguity, enforces all four pre-registered `no_go_criteria`, and keeps `artifacts/v1.0.0/` untouched.

## ADR-020: Measurement-Only `v1.0.2` Re-Freeze (`D-5` Gates `G-1` Through `G-4`)
- **Status:** Accepted | **Date:** 2026-12-06T18:26:25.722593+00:00 | **Git Commit:** `9f5c861` | **Phase:** 7 (`D-5` / `G-1..G-4`)
- **Evidence:** On `policy_validation [28831, 32950)` (`4,119` rows, `494` positives, `11.9932%` prevalence), the previous `v1.0.1` release gates had four methodological gaps identified in Gap Sweep v2 and signed off under `D-5`: (a) `offline_value_at_20pct_gt: 0.0` rewarded positive cash flow even when a random `20%` policy already earns `5,755.41` under teaching unit economics (`value = 100`, `cost = 5`); (b) pooled global ranking over `4,119` rows achieved `11,985.0` (`1.6311x` lift) whereas the deployed `/predict-batch` service caps requests at `1,000` rows per chunk (`10,985.0` offline value, `1.529826x` pooled chunked lift, `95%` MBB CI `[1.363698, 1.861788]`, `+5,229.59` value uplift over `5,755.41` random); (c) the raw `+25%` Brier deterioration ratio ignored prevalence shift while `v1.0.2` calibrated Brier (`0.106312`) actually had `Brier Skill Score = -0.007232` against the prevalence-only baseline (`0.105548`, logistic calibration `intercept = -0.977239`, `slope = 0.470976`); and (d) non-random heuristics needed explicit reporting alongside the model (`poutcome == "success"` pooled `1.154968x` / chunked `0.992867x`, `success > failure` `1.124574x`, `previous > 0` `1.063786x` pooled / `1.073917x` chunked), while `v1.0.2` misses `56 / 118` (**`47.46%`**) of `poutcome == "success"` rows in top-20% selection. Under `D-5`, `v1.0.2` was created with all nine trained/calibrated/policy/schema/lab files verified byte-identical to `v1.0.0` and `v1.0.1` (`freeze_manifest_sha256 = afe4cdeeb76756d6c6725c0b7572634b4a460ab5f9ae8215a59252996b39fd58`, `freeze_manifest_file_sha256 = 576849ff69233a359ec274479f85f529c1abb907713411990f55604cc524bc45`, `bundle_manifest_file_sha256 = 424502ac43c5c6a2e9bf244aa7329083bbd2c130248afee5f76e69292ab3fbe4`, `release_gates_sha256 = 2a6712f855adcf21f7d640f16b0891457ec84502f5e2a2e4db6474cc7620ea33`), and verified cleanly on `policy_validation` rehearsal (`reports/rehearsal_metrics.json`, `hard_failures = 0`, `feature_contract_passed = True`, `slice_collapse_passed = True`, `final_test [32950, 41188)` untouched).
- **Alternatives Considered:**
  1. Mutate `v1.0.1` manifests or gate thresholds in place (rejected: violates post-freeze immutability).
  2. Re-weight or override `poutcome == "success"` inside classifier/policy weights to eliminate the `47.46%` prior-success miss rate (rejected by human lead `D-5` `G-4`: measurement-only re-freeze without modifying the frozen model).
- **Decision:** Freeze and activate **`v1.0.2`** as `active_bundle` in [`configs/trusted_bundles.json`](../configs/trusted_bundles.json), replacing legacy pooled-value/relative-Brier gates with pre-registered `D-5` gates: **G-1** (`chunked_value_uplift_over_random_gt = 0.0`), **G-2** (`chunked_lift_at_20pct_ci_lower_gt = 1.0` over `1,000`-row chunks), **G-3** (`min_brier_skill_score_gt = 0.0` + logistic slope/intercept diagnostics), and **G-4** (reporting non-random heuristic comparators + documenting the `47.46%` prior-success miss rate in `docs/MODEL_CARD.md`). `artifacts/v0.9.0/`, `artifacts/v1.0.0/`, and `artifacts/v1.0.1/` remain untouched.
- **Consequence:** Aligns release gating strictly with deployed `1,000`-row chunked serving behavior, prevalence-normalized calibration skill, and economic uplift over random selection ahead of `P1` hardening and single-touch final testing.
- **Reconsider if:** Only via a clean, pre-registered future major version prior to opening `[32950, 41188)`. Never alter `v1.0.2` gates or weights after single-touch final evaluation.
- **Reconsider if:** Never altered before the single `final_test` touch under `v1.0.1`. Any model weight change requires a future `v2.0.0` with a new holdout.

## ADR-021: Single-Touch Frozen Final Evaluation Outcome (`LIMITED PILOT` on `v1.0.2`)
- **Status:** Accepted | **Date:** 2026-12-08T19:42:08.795500+00:00 | **Baseline Git Commit Evaluated:** `453665d` | **Phase:** 7 (`Single-Touch Final Evaluation`)
- **Evidence:** Authorized explicitly by human-lead sign-off via [`artifacts/v1.0.2/final_test_authorization.json`](../artifacts/v1.0.2/final_test_authorization.json) (`approved_by = "Junaid (Human Lead)"`, `freeze_manifest_sha256 = afe4cdeeb76756d6c6725c0b7572634b4a460ab5f9ae8215a59252996b39fd58`), `evaluate_frozen_split(..., split="final_test", allow_final_test=True)` and `compute_release_decision(...)` scored all `8,238` sealed holdout rows (`[32950, 41188)`, `first_access_utc = 2026-12-08T19:41:55.189241+00:00`, `access_count = 1`) cleanly (`rejected_count = 0`, `record_id_aligned = True`) into [`reports/final_metrics.json`](../reports/final_metrics.json) and [`reports/release_decision.json`](../reports/release_decision.json):
  - **Operational, Contract & Slice Audits (`PASS`):** `hard_operational_or_parity_failures = 0` (`max_parity_diff = 0.0` under `independent_offline_vs_fresh_api`, `22/22` chaos drills `D01–D22` pass), `feature_contract_audit.passed = True` (`forbidden_hits = []`), and `slice_collapse_audit.passed = True` (`collapsed_slices = []` across `11` well-supported slices).
  - **Prevalence Shift & Calibration Skill (`G-3` `FAIL`):** Observed prevalence surged `+18.84 pp` from `11.9932%` (`policy_validation`) to **`30.8327%`** (`2,540 / 8,238` positives), whereas `mean_calibrated_probability = 0.133313` (sigmoid intercept fitted on `calibration [24712, 28831)` at `10.15%`). Consequently, `brier_score = 0.239192` exceeded `brier_reference_prevalence_only = 0.213262` (`Brier Skill Score = -0.12159`, `95%` MBB CI `[-0.200556, -0.063413] <= 0.0`; `calibration_intercept = 0.18575`, `calibration_slope = 0.500578`; `log_loss = 0.728823`).
  - **Signal, Ranking Lift & Value Uplift (`G-1` / `G-2` `PASS`):** `AP = 0.437344` (`95%` MBB CI `[0.375468, 0.492154]` > `0.308327` random AP; `ROC-AUC = 0.587042`); pooled `20%` capacity selected `1,647` rows with `812` positives (`precision = 49.30%`, `lift = 1.599008x`, `offline_value = 72,965.0`, `+30,418.50` uplift over `42,546.50` random); `1,000`-row chunked evaluation (`9` chunks) achieved `663` positives (`precision = 40.255%`, point `chunked_lift = 1.305594x`, `95%` MBB `chunked_lift_at_20pct` CI `[1.43493, 1.666486]` *(bootstrap statistic mis-specified; see ADR-022)* > `1.0`) and `chunked_value_uplift_over_random = +15,518.50` (`58,065.0` vs `42,546.50` random > `0.0`).
  - **Domain Heuristic Comparators (`G-4`) & Lab A Out-of-Sample Check (`S-18`):** `poutcome == "success"` (`1,205` rows, `68.96%` conversion) achieved `1.687622x` pooled / `1.437531x` chunked (`+34,918.50` / `+22,218.50` uplift), exceeding frozen `v1.0.2` because zero-history training regularization still causes `v1.0.2` to miss `412 / 1,205` (`34.19%` pooled) / `539 / 1,205` (`44.73%` chunked) of prior-success contacts. Out-of-sample Lab A (`duan_smearing`) yielded `MAE = 665.1115 s` (`MedAE = 129.3399 s`, `predicted_handling_minutes = 107,266.07` vs `40,861.22` actual min, `+180.7318%` bias), empirically validating the `S-18` caveat against treating `-2.42%` (`policy_validation` selection block) as out-of-sample proof.
- **Alternatives Considered:**
  1. Override `Brier Skill Score` or recalibrate weights on `policy_validation` / `final_test` after seeing holdout prevalence (`30.83%`) to force `GO` (strictly forbidden post-test tuning).
  2. Ignore chunked/heuristic gaps without structured pilot gating (unsafe given `BSS = -0.12159` and prior-success under-selection).
- **Decision:** Accept the automated pre-registered **`LIMITED PILOT`** decision verbatim under Decision `D-6`:
  > *"RankGuard evaluated the frozen `v1.0.2` model on the single-touch sealed holdout and issued a `LIMITED PILOT` decision. While ranking lift exceeded random with zero hard failures, value uplift or calibration stability did not clear full-release thresholds; deployment is restricted to a time-boxed pilot with recalibration monitoring."*
- **Consequence:** Frozen `v1.0.2` weights, calibrator, policy, and `[32950, 41188)` lock receipts remain immutable (`single-touch` spent). Any controlled pilot operates with shadow probability recalibration monitoring per [`docs/RUNBOOK.md`](../docs/RUNBOOK.md); fixing probability calibration and prior-success weighting requires a clean **`v2.0.0`** re-design validated on a future holdout.
- **Reconsider if:** Only under a brand-new `v2.0.0` lifecycle with new training/calibration windows and a new holdout dataset; `v1.0.2` artifacts must never be modified.

## ADR-022: Post-Hoc Statistical Audit of the Chunked Moving-Block Bootstrap (`S3-01`)
- **Status:** Accepted | **Date:** 2026-12-09T01:27:00+00:00 | **Phase:** 7 (Post-Final-Test Audit)
- **Evidence:** Post-evaluation audit of [`reports/final_metrics.json`](../reports/final_metrics.json) identified a statistical mis-specification in the legacy `moving_block_bootstrap_ci` (`src/rankguard/reporting.py`):
  - **Published (mis-specified legacy MBB):** Point `chunked_lift = 1.305594`, whereas the bootstrap returned `mean = 1.550311` and `95%` CI **`[1.43493, 1.666486]`** *(lower bound strictly above the point estimate)*.
  - **Root cause:** `moving_block_bootstrap_ci` concatenated random `200`-row blocks first and then applied `1,000`-row `chunk_slices` to the scrambled concatenation, causing each simulated chunk to mix five chronological regimes and behave like pooled selection (`1.599008x`) rather than sequential `1,000`-row campaign batches (`1.305594x`).
  - **Descriptive post-hoc sensitivity (stored chunk outputs only; zero sealed-data re-access):** Across the `8` full `1,000`-row batches (`[1.554054, 1.337209, 0.756303, 1.168224, 1.384840, 1.227064, 1.346516, 1.452242]`; tail `238`-row chunk `1.298418`), batch mean is **`1.278307`** (`sd = 0.242897`), giving a descriptive `95%` t-interval (`df = 7`, `n = 8`, thin) of **`[1.075239, 1.481374]`** — lower bound still `> 1.0`, though with much smaller margin than the mis-specified `[1.43493, 1.666486]` and one batch (`batch 2`: `0.756303`) falling below `1.0`.
- **Alternatives Considered:**
  1. Re-run `evaluate_frozen_split(split="final_test")` or overwrite `reports/final_metrics.json` / `reports/release_decision.json` with corrected CIs (strictly forbidden: violates single-touch immutability).
  2. Leave the defect undisclosed (rejected: compromises scientific honesty).
- **Decision:** Keep [`reports/final_metrics.json`](../reports/final_metrics.json), [`reports/release_decision.json`](../reports/release_decision.json), and the issued **`LIMITED PILOT`** decision byte-identical (pre-registered Gate `G-2` was evaluated exactly as frozen, the descriptive lower bound `1.075239` still exceeds `1.0`, and `G-3` `BSS = -0.12159` independently governs `LIMITED PILOT`). Disclose and footnote every appearance of the mis-specified `[1.43493, 1.666486]` across docs, and add a forward-looking `chunk_mode="chunk_preserving"` default to `moving_block_bootstrap_ci()` (retaining `chunk_mode="legacy_resampled_chunks"` for exact historical reproducibility).
- **Consequence:** Preserves immutable single-touch audit provenance while ensuring any future `v2.0.0` evaluation computes chunk-preserving CIs that validly bound the sequential chunked point estimate.
- **Reconsider if:** Never retroactively alters `v1.0.2` outputs; applies automatically to any future `v2.0.0` evaluation on a new holdout.

## ADR-023: Local/Self-Hosted Dockerized FastAPI + SQLite Deployment (Supersedes `ADR-013` and Supabase Adapter in `ADR-004`)
- **Status:** Accepted | **Date:** 2026-12-09T20:30:00Z | **Phase:** 8A (Packaging & Local Runtime Direction)
- **Evidence:** Following single-touch final evaluation (`LIMITED PILOT`, `ADR-021`) and Gap Sweep v3 §8/§8.6, the human lead directed RankGuard to operate as a self-contained local/self-hosted application with zero cloud credentials, no Vercel runtime, and no Supabase dependency. Lean serving verification (`P0-5`, `317.37 MB` `site-packages`) and multi-process testing (§8.6 B) demonstrated that: (1) `rankguard.api:create_app` boots cleanly under `requirements-serve.txt` + `uvicorn==0.54.0` with zero `.git` and zero cloud secrets; (2) `BundleManager` caches active bundle state in process memory and reads SQLite `bundle_registry` on load/activation, so running multiple Uvicorn workers against a shared SQLite file causes stale-bundle divergence across workers; and (3) model `.joblib` binaries are git-ignored and must be mounted read-only (`./artifacts:/app/artifacts:ro`) or built from the extracted handover archive.
- **Alternatives Considered:**
  1. Proceed with optional Vercel Functions + Supabase PostgREST showcase (`ADR-013`, unverified, adds cloud credentials and 500 MB serverless constraints).
  2. Run multi-worker Uvicorn (`--workers > 1`) behind a single SQLite file (rejected: reproduced in-memory active-bundle drift between workers after `POST /bundles/activate`).
  3. Build a greenfield web UI (`8B`) in the same step (deferred to keep closure focused and avoid unapproved Node/UI dependencies).
- **Decision:** Adopt Docker + Docker Compose (`Dockerfile`, `docker-compose.yml`, `.dockerignore`) as the primary local/self-hosted deployment path (`8A`), superseding `ADR-013` and the optional Supabase cloud adapter in `ADR-004`:
  - Digest-pinned `python:3.12-slim` base image installing only `requirements-serve.txt` + `uvicorn==0.54.0` and `pip install --no-deps .`.
  - Non-root `rankguard` user, read-only root filesystem and read-only `./artifacts:/app/artifacts:ro` bundle mount, writable named volume `/data` with absolute `LOCAL_SQLITE_PATH=/data/telemetry.db` (`STORAGE_BACKEND=local`).
  - Strictly `--workers 1` for Uvicorn, localhost-only default binding (`127.0.0.1:8000:8000`), and Python stdlib `urllib` `HEALTHCHECK` against `http://127.0.0.1:8000/health`.
  - Retain `deploy/vercel/` in place marked `DEPRECATED / NOT SUPPORTED`; leave all frozen bundles (`v0.9.0`–`v1.0.2`), release gates, and `LIMITED PILOT` status unchanged; defer optional local UI (`8B`).
- **Consequence:** Zero-secret self-hosted operation with persistent SQLite telemetry and bundle state across `docker compose down` / `up` restarts (`down -v` deletes data). Any future non-localhost / LAN bind requires an authenticating reverse proxy or API-key gateway in front of `/predict`, `/predict-batch`, and `/health`.
- **Reconsider if:** Multi-worker horizontal scaling is required in a future major version (requires externalizing per-request bundle version checks or shared state synchronization), or if the human lead explicitly approves a local read-only UI (`8B`) or cloud target.
