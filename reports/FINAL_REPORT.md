# RankGuard Technical Handover Report — Campaign Intelligence (`v1.0.2`)

**Project:** RankGuard (`Campaign Intelligence` Blueprint — InvoZone ML Engineering Capstone)  
**Dataset:** UCI Bank Marketing (`bank-additional/bank-additional-full.csv`, Moro, Rita & Cortez, 2014, DOI `10.24432/C5K306`, CC BY 4.0)  
**Active Frozen Candidate:** `v1.0.2` (measurement-only re-freeze of `v1.0.0`/`v1.0.1`, `ADR-020`)  
**Git Provenance Baseline:** Tag `pre-final-test` (`086f699`) | Freeze SHA-256 (`v1.0.2`): `afe4cdeeb76756d6c6725c0b7572634b4a460ab5f9ae8215a59252996b39fd58`  
**Sealed Final Test Status:** **`EVALUATED ONCE — LIMITED PILOT`** (`single-touch` consumed `2026-12-08T19:41:55Z`; see `reports/final_metrics.json`, `reports/release_decision.json`, and `ADR-021`).

---

## Executive Summary

RankGuard is a CPU-only, policy-aware tabular decision system anchored by pre-registered rules (`v1.3` planning kit & unchanged `ADR-009`/`ADR-010`, per `PROVENANCE.md` — Phases 1–6 and Stage 7A predated `.git` init at `086f699`, while `.git` immutably precedes any `final_test` evaluation), chronological split integrity, and fail-closed operational governance. Rather than chasing inflated benchmark scores through random shuffling, calendar/channel proxy memorization, or post-call `duration` leakage, RankGuard enforces an immutable four-block chronological split over the `41,188`-row UCI Bank Marketing sequence:

- `train [0, 24712)` (`4.81%` prevalence) for preprocessing fit, forward-fold model selection, Lab A workload fitting, and Lab B anomaly thresholding;
- `calibration [24712, 28831)` (`10.15%` prevalence) exclusively for sigmoid probability calibration (`FrozenEstimator` + `CalibratedClassifierCV`);
- `policy_validation [28831, 32950)` (`11.99%` prevalence) for EV/capacity policy evaluation, `v1.0.2` pre-flight rehearsal, and monitoring replay; and
- `final_test [32950, 41188)` (`30.83%` prevalence; **`LIMITED PILOT`** under single-touch evaluation, Section 7 & `ADR-021`).

Across three chronological forward folds inside `train`, all Set `A_no_regime` learners fall inside the random-score null band (`null_mean = 0.059657`, `null_sd = 0.002324`, `null_p95 = 0.063681`), causing **Signal Gate G0** to issue **`NO_DETECTABLE_SIGNAL`**. Under `ADR-010`, bounded tuning (`72 / 72` fits) selects the simplest deterministic tied model: **`LogisticRegression(C=0.1, class_weight=None)`** (`mean_ap = 0.061392`, zero seed variance). After held-out sigmoid calibration (`calibration` block) corrects the `4.81% -> 10.15%` prior shift, `v1.0.2` achieves `AP = 0.180146` (`95%` MBB CI `[0.133117, 0.239373]` vs `0.119932` random baseline), `Brier = 0.106312` (`BSS = -0.007232` vs `0.105548` prevalence reference), pooled `Lift@20% = 1.6311x` (`95%` CI `[1.3935, 1.8782]`), and **`1,000`-row chunked `Lift@20% = 1.5298x`** (`95%` CI `[1.3637, 1.8618]`, `value_uplift = +5,229.59` over `5,755.41` random) on `policy_validation`. All `22/22` chaos engineering drills (`D01–D22`) pass and service parity holds cleanly.

---

## 1. Problem Framing, Provenance & Chronological Split Architecture

### 1.1 Business & Engineering Objective
Telemarketing capacity is finite. At `20%` call capacity (`K = floor(0.20 * N)`), outbound dialing teams need:
1. Calibrated conversion propensities under non-stationary macro/campaign waves (`SVC-001`, `CAL-001..004`),
2. Deterministic capacity-constrained ranking with fail-closed validation and zero silent drops (`POL-001..007`),
3. Pre-call workload estimation in call-center staff minutes (`REG-001..005`, Lab A),
4. Unsupervised segmentation & non-blocking anomaly telemetry (`UNS-001..003`, Lab B), and
5. Auditable release gates (`GO` / `LIMITED PILOT` / `NO-GO`) evaluated **once** on a sealed holdout (`GOV-001..005`).

### 1.2 Data Provenance & Split Lock (`DATA-001..005`, `SPLIT-001..004`)
- **Source:** `bank-additional/bank-additional-full.csv` (`41,188 x 21`, `;`-delimited), verified against SHA-256 `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` (`data/manifests/data_manifest.json`).
- **Sealed Isolation (`S-02`):** `rankguard acquire` writes `[0, 32950)` to `data/interim/dev.parquet` (`sha256` tracked in `data/manifests/split_manifest.json`) and moves `[32950, 41188)` outside the workspace (`RANKGUARD_SEALED_TEST_PATH`), enforced by `FrozenError` on post-freeze re-acquisition, `.agents/rules/sealed-data-lock.md`, and two-phase single-touch access logging + external receipt verification (`load_final_test()`).

| Partition / Fold | Half-Open Row Span | Rows | Positives | Prevalence | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `train` | `[0, 24712)` | `24,712` | `1,188` | `4.81%` | Feature fit, CV, Lab A/B fit |
| `calibration` | `[24712, 28831)` | `4,119` | `418` | `10.15%` | Frozen sigmoid calibrator fit (unused by Lab A) |
| `policy_validation` | `[28831, 32950)` | `4,119` | `494` | `11.99%` | Policy/EV check, error audit, rehearsal, replay |
| `final_test` | `[32950, 41188)` | `8,238` | `2,540` | `30.83%` | Single-touch sealed holdout (**`LIMITED PILOT`**, `ADR-021`) |
| Fold 1 | `[0, 10000)` -> `[10000, 14904)` | `10,000 -> 4,904` | — | `5.44%` val | Forward CV 1 (`pdays_clean` 100% NaN in train) |
| Fold 2 | `[0, 14904)` -> `[14904, 19808)` | `14,904 -> 4,904` | — | `6.06%` val | Forward CV 2 |
| Fold 3 | `[0, 19808)` -> `[19808, 24712)` | `19,808 -> 4,904` | — | `5.91%` val | Forward CV 3 |

---

## 2. Development Quality Audit, Shift Forensics & Feature Contract

### 2.1 Measured Structural Findings (`reports/data_quality_report.json`, `reports/shift_audit.json`)
1. **Regime & Vocabulary Shift (`H1`):** `month` in `train` contains only 6 levels (`may`–`nov`), leaving **`27.94%`** (`1,151` rows: `apr`, `dec`, `mar`) unseen in `calibration` and **`38.82%`** (`1,599` rows: `apr`) unseen in `policy_validation`. `contact="cellular"` surges from `45.54%` (`train`) to `91.87%` (`calibration`) and `93.74%` (`policy_validation`).
2. **History Scarcity vs Wave Transition (`H2`, `H3`):** Only `130 / 24,712` (`0.526%`) training rows have `previous > 0` (`poutcome="success"`: `6` rows), jumping to `21.17%` in `calibration` (`872` rows) and `30.91%` in `policy_validation` (`1,273` rows). Moreover, `pdays == 999` co-occurs with `previous > 0` in `95.4%` (`124/130`) of training, `94.6%` (`825/872`) of calibration, and `90.5%` (`1,152/1,273`) of policy-validation previously-contacted rows. Because Fold 1 (`[0, 10000)`) has zero `pdays != 999` rows, `PdaysSentinelTransformer` emits `has_prior_contact` + `pdays_clean` followed by `SimpleImputer(strategy="median", keep_empty_features=True)` so `HistGradientBoostingClassifier` never crashes.
3. **Informative `"unknown"` Levels & Age Tail (`H4`):** `default="unknown"` comprises `27.70%` (`6,845`) of `train` rows (`11.09%` `cal`, `17.36%` `pol`), and imputing `"unknown"` to the mode hurts AP (`0.059439` vs `0.059736`) and inflates spread (`0.00564` vs `0.003689`). Training ages span `18–61` (`p99 = 59`) vs `95` (`calibration`) and `88` (`policy_validation`).
4. **Adversarial Validation & Leakage Quarantine (`H5`, `reports/leakage_demo.json`):** Separating `train` from `calibration`/`policy_validation` via `A_full` yields `0.9998` and `0.9972` ROC-AUC vs `0.4955` on random training halves; dropping regime proxies (`month`, `day_of_week`, `contact`) reduces AUC to `0.68–0.76`. Including post-call `duration` inflates HGB forward-fold AP **`9.28x`** (`0.052929` -> `0.491294`, `ROC-AUC = 0.933857`) and is hard-blocked in production (`LEAKAGE DEMO - DO NOT DEPLOY`). Set B macro series (`euribor3m` `4.191–5.045` in `train` vs `1.299–1.410` in `policy_validation`) fail regime transfer (`AP = 0.058077`, `spread = 0.007036` vs `A_no_regime` `0.060506`).

### 2.2 Frozen Feature Contract (`schema_v1.0.0`)
Production serves **Set `A_no_regime`** (`ADR-009`), verified by runtime schema checks (`check_feature_contract_audit`):
- **Allowed inputs (`10`):** `age`, `pdays`, `previous`, `job`, `marital`, `education`, `default`, `housing`, `loan`, `poutcome`.
- **Pipeline-derived:** `has_prior_contact`, `pdays_clean` (via `PdaysSentinelTransformer`, zero fit leakage).
- **Hard-forbidden:** `y`, `record_id`, `duration`, `campaign`, Set B macro columns (`emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`, `campaign_gt_1`).

---

## 3. Forward-Fold Baselines, Signal Gate G0 & Bounded Tuning

### 3.1 Phase 3 Forward-Fold Comparison (`reports/phase3_baseline_report.json`, `A_no_regime`)
- **ADR-009 Regime Check:** `LogReg A_full - A_no_regime` mean AP diff is `+0.001254` (`< 2 * null_sd = 0.004647`); `HGB A_full - A_no_regime` is `-0.007578` (`0/3` fold wins). `keep_regime_features = False`.
- **Null Reference (300 uniform random permutations, seed `2026`):** `null_mean = 0.059657`, `null_sd = 0.002324`, `null_p95 = 0.063681`.

| Candidate (`A_no_regime`) | Fold 1 AP | Fold 2 AP | Fold 3 AP | Mean AP | Spread | Fit Time | Signal Gate G0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `DummyClassifier` | `0.054445` | `0.060563` | `0.059135` | `0.058048` | `0.002613` | `1.58 s` | `NO_DETECTABLE_SIGNAL` |
| `LogisticRegression` | `0.055141` | `0.064174` | `0.059895` | `0.059736` | `0.003689` | `1.69 s` | `NO_DETECTABLE_SIGNAL` |
| `DecisionTreeClassifier` | `0.056592` | `0.059661` | `0.059665` | `0.058639` | `0.001448` | `1.63 s` | `NO_DETECTABLE_SIGNAL` |
| `RandomForestClassifier` | `0.052951` | `0.064214` | `0.061690` | `0.059618` | `0.004826` | `7.12 s` | `NO_DETECTABLE_SIGNAL` |
| `HistGradientBoostingClassifier` | `0.055154` | `0.064836` | `0.061529` | `0.060506` | `0.004018` | `2.83 s` | `NO_DETECTABLE_SIGNAL` |
| `KNeighborsClassifier` (subsample, non-comparable) | `0.069623` | `0.057122` | `0.061614` | `0.062786` | `0.005171` | `0.95 s` | `NO_DETECTABLE_SIGNAL` |

### 3.2 Phase 4 Imbalance Comparison & Bounded Tuning (`reports/phase4_calibration_policy_report.json`)
- **Imbalance Ablation (`18` fits):** `none` vs `class_weight="balanced"` vs `RandomOverSampler` yielded `0.059736` / `0.062114` / `0.062665` mean AP for `LogisticRegression` and `0.058639` / `0.059451` / `0.059400` for `DecisionTreeClassifier`. Differences sit inside ~`1.2 * null_sd` while balancing inflates fold spread (`0.003689 -> 0.005542`) and distorts base log-odds, so **`imbalance_method = "none"`** was retained (`ADR-015`).
- **Bounded Tuning (`72 / 72` fits across `12` configs x `2` models x `3` folds):** Every configuration scored below `null_p95` (`max = 0.062765`). Under `ADR-010`, `9` LogisticRegression configs tied within `1 * null_sd`; the simplest deterministic config **`LogisticRegression(C=0.1, class_weight=None)`** (`mean_ap = 0.061392`, seed `sd = 0.0` across `[42, 101, 2026]`) was selected and fitted on `train [0, 24712)` (`ADR-014`). Failure logging was explicitly verified with intentional bad parameter run `895d3c4135b8` (`C=-1.0`).

---

## 4. Held-Out Calibration & Policy Performance (`policy_validation`)

### 4.1 Sigmoid Calibration Corrects Prior Shift (`ADR-016`)
Because observed prevalence doubles from `4.81%` (`train`) to `10.15%` (`calibration`), uncalibrated `LogisticRegression` outputs `raw_mean_pred = 0.051013` on `calibration` and `0.057094` on `policy_validation` (`11.99%` observed). Wrapping the frozen model in `FrozenEstimator` and fitting `CalibratedClassifierCV(method="sigmoid")` solely on `calibration [24712, 28831)` shifts `mean_pred` to `0.101482` (`calibration`) and `0.105326` (`policy_validation`), cutting `policy_validation` **Brier score** from `0.112520 -> 0.106312` and **log-loss** from `0.417830 -> 0.368972` while keeping rank ordering exact (`AP = 0.180146`, `ROC-AUC = 0.576686`). Merged reliability bins (`min_bin_count = 30` via `S-09`) yield `[2103, 1958, 58]` rows, eliminating 3-to-19-row high-bin noise spikes.

### 4.2 Policy Selection & Vacuous EV Finding (`ADR-017`, `reports/phase4_calibration_policy_report.json`)
Under teaching unit economics (`positive_value = 100`, `call_cost = 5`, `p_breakeven = 0.05`), **`4,112 / 4,119` (`99.83%`)** of `policy_validation` rows clear `EV > 0`, whereas `20%` capacity permits only `K = 823` calls. Thus **`expected_value_capped_20pct == capacity_only_20pct` identically**—capacity, not EV filtering, binds (`EV` first binds only when `cost >= 12` / `p_breakeven >= 0.12`).

| Rule on `policy_validation` (`N=4,119`, `P=494`) | Selected `K` | True Positives | Precision | Recall | Lift | Offline Value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`expected_value_capped @ 20%`** (`v1.0.2`) | **`823`** | **`161`** | **`19.56%`** | **`32.59%`** | **`1.6311x`** | **`11,985.0`** |
| `capacity_only @ 20%` | `823` | `161` | `19.56%` | `32.59%` | `1.6311x` | `11,985.0` |
| `expected_value_capped @ 10%` | `411` | `90` | `21.90%` | `18.22%` | `1.8259x` | `6,945.0` |
| `fixed_threshold (p >= 0.50)` | `34` | `12` | `35.29%` | `2.43%` | `2.9428x` | `1,030.0` |
| `random_baseline @ 20%` | `823` | `98.70` | `11.99%` | `19.98%` | `1.0000x` | `5,755.41` |
| `call_none` | `0` | `0` | `N/A` | `0.00%` | `N/A` | `0.0` |
| **Served API `1,000`-row chunks (`5` batches)** | `823` | `151` | `18.35%` | `30.57%` | `1.5298x` | `10,985.0` |

> **Operational Gap Note:** Because `/predict-batch` caps requests at `1,000` rows (`max_batch_rows = 1000`) and applies the `20%` cap per request, sequential batch scoring yields `10,985.0` (`1.5298x` pooled lift; chunk lift range `1.0348–2.1429x`) vs `11,985.0` (`1.6311x`) on pooled offline evaluation.

---

## 5. Companion Modeling Labs (Lab A Workload & Lab B Unsupervised)

### 5.1 Lab A — Call-Duration Workload Regression (`reports/phase5_labs_report.json`)
- **Contract:** Predicts `duration` strictly from Set `A_no_regime` pre-call inputs without using `y` or `calibration [24712, 28831)`.
- **Forward-Fold Model Selection:** `ridge_log1p` achieved lowest forward mean MAE (**`158.7156 s`**) vs `hgb_log1p` (`158.9196 s`), `dummy_median` (`159.1861 s`), `hgb_absolute_error` (`159.3639 s`), `ridge` (`181.1368 s`), and `hgb_squared_error` (`181.6872 s`).
- **Retransformation Bias Fix (`ADR-011`, `S-18`):** Inverting `log1p(duration)` via `expm1` estimates the geometric mean (`E[log Y]`), under-forecasting `policy_validation` total handling minutes by **`-33.78%`** (`14,390.14` vs `20,681.22` actual minutes). Selecting training-residual **Duan smearing** (`E[exp(eps)] = 1.47103`) gives **`-2.42%`** (`20,230.58` vs `20,681.22` actual min; MAE rises from `176.5703 s` to `185.7315 s`). Because `chosen_bias_handling` was chosen by minimum `abs(total_workload_bias_pct)` on `policy_validation`, **`-2.42%` is strictly reported as *"selected on policy validation"* (not validated out-of-sample)**; the single `final_test` run provides the sole out-of-sample workload validation.

### 5.2 Lab B — Segmentation, SVD & Anomaly Detection (`ADR-018`)
- **`MiniBatchKMeans` (`y` unused):** `k = 2` maximizes 3,000-row training silhouette (`0.15114`; 3-seed `mean_ari = 0.7565`), reflecting demographic/one-hot scaling rather than behavioral personas (due to `99.47%` zero-history `train`).
- **`TruncatedSVD` Ablation:** `20` components capture `96.94%` sparse variance; `svd_15 + LogReg` (`mean_ap = 0.062863`) stays below `null_p95` and adds memory (`13.37` vs `10.19 MB`), so full sparse `LogReg` is kept.
- **`IsolationForest` (`OrdinalEncoder(unknown_value=-1)`):** Replacing `OneHotEncoder(handle_unknown="ignore")` (which had `0.0%` unseen-corruption recall) with `OrdinalEncoder` reaches `38.5%` synthetic defect detection at the frozen **`0.02` quantile** (`score_samples <= -0.61672`) while flagging `2.0%` (`train`), `12.14%` (`calibration`), and `16.85%` (`policy_validation`) natural drift—strictly as non-blocking `anomaly_flag` warnings.

---

## 6. Interpretability, Proxy Review, Operational Engineering & Chaos Drills

### 6.1 Permutation Importance & Proxy Review (`reports/rehearsal_metrics.json`)
- **Permutation vs Native L2 (`spearman_rank_corr = -0.20`):** On `policy_validation`, permuting `pdays` (`+0.033805` AP drop) and `previous` (`+0.016266`) ranks highest despite low native L2 norms (`0.020576` / `0.013747`) in zero-history `train`.
- **Proxy Audit (`age`, `marital`):** Zero well-supported slices (`!weak_evidence`, `selected_count >= 20`) collapse (`collapsed_slices = []` under `within_slice_lift >= 0.5`). Selection rates vary across `age` (`<30`: `56.15%`, `30-50`: `15.55%`, `>50`: `11.26%`) and `marital` (`single`: `35.73%`, `married`: `14.20%`, `divorced`: `7.12%`, `unknown` flagged `weak_evidence=True`), warranting human review before automated policy expansion.

### 6.2 Service Bounds, Bundle Atomicity, Latency & Chaos (`reports/chaos_scorecard.md`, `reports/latency_benchmarks.json`)
- **Latency & Footprint (`SVC-001..011`, `v1.0.2` benchmark in `reports/latency_benchmarks.json`):** Warm batch inference takes **`80.35 ms` median** (`83.20 ms` p95, `0.0803 ms/row`) at `1,000` rows, `50.35 ms` at `100` rows, and `45.10 ms` single-row API path; Chaos D15 measures OS process RSS **`217.45 MB`** (Python `tracemalloc` batch allocation delta `1.25 MB`, `<< 8 GB`).
- **Hardening Waves (`S-01..S-15`):** Atomic RLock bundle swaps (`BundleManager`), external trusted root/hash pinning (`configs/trusted_bundles.json`), strict bounds & 1 MiB body-limit middleware (`MAX_RECORD_ID`, `allow_capacity_override=false`), SQLite WAL/FK/retention CLI (`cleanup-telemetry`), manual-only monitoring (`auto_retrain_policy="disabled_by_design"` in `docs/RUNBOOK.md`), `87/87` SRS IDs mapped (`docs/traceability_matrix.md`), and cross-OS Windows/Ubuntu CI (`--cov-fail-under=80` fast / `--cov-fail-under=85` nightly full-dev coverage gates + `pip-audit`).
- **Chaos Scorecard (`22 / 22 PASS`, seed `42`):** Verified all `D01–D16` dirty-input/runtime drills plus `D17–D22` gap-sweep security & governance drills (`rate_limit_starvation`, `fail_open_release_inputs`, `toctou_bundle_swap`, `lock_file_deletion`, `wrong_default_bundle`, `install_no_git`), explicitly preserving `fix_helped=False` on `D05` (`pdays=999` vs decomposition unchanged within noise) and `D11` (mode imputation degraded Brier vs keeping `'unknown'`).

---

## 7. Sealed Final Test Evaluation & Release Decision (`v1.0.2`)

> **SINGLE-TOUCH FINAL EVALUATION COMPLETE — ISSUED `LIMITED PILOT` (`ADR-021`)**  
> Explicitly authorized by human lead (`Junaid (Human Lead)`) via `artifacts/v1.0.2/final_test_authorization.json` (`freeze_manifest_sha256 = afe4cdeeb76756d6c6725c0b7572634b4a460ab5f9ae8215a59252996b39fd58`). Single-touch evaluation ran once on `final_test [32950, 41188)` (`8,238` rows, `2,540` positives, `30.8327%` prevalence; `first_access_utc = 2026-12-08T19:41:55.189241+00:00`, `access_count = 1`) via `evaluate_frozen_split(..., split="final_test", allow_final_test=True)` + `compute_release_decision(...)`, leaving all frozen `v1.0.2` artifacts completely unmodified.
>
> - **`reports/final_metrics.json`:** Recorded (`AP = 0.437344`, `95%` MBB CI `[0.375468, 0.492154]`, `BSS = -0.12159`, `chunked_lift = 1.305594x`, `chunked_value_uplift = +15,518.50`).
> - **`reports/release_decision.json`:** Issued **`LIMITED PILOT`** (`2026-12-08T19:42:08.795500+00:00`).
> - **`docs/decision_log.md` `ADR-021`:** Accepted and recorded verbatim.

### Observed Sealed Holdout Metrics & Gate Summary (`final_test`, `N = 8,238`, `P = 2,540`)

| Gate / Diagnostic | Observed on `final_test` | Threshold / Baseline | Status |
| :--- | :---: | :---: | :---: |
| **Operational & Parity Audits** | `hard_failures = 0`, `parity = 0.0`, `22/22` chaos pass | `0` hard failures | **PASS** |
| **Feature Contract & Slice Collapse** | `forbidden_hits = []`, `collapsed_slices = []` (`11` slices) | Strict contract & `>= 0.5x` lift | **PASS** |
| **Signal / AP (`G-2`)** | **`AP = 0.437344`** (`95%` MBB CI: `[0.375468, 0.492154]`) | Random AP `0.308327` | **PASS** |
| **Chunked Lift @ 20% (`1,000`-row, `G-2`)** | Point `1.305594x`, **`95%` MBB CI `[1.43493, 1.666486]`** *(bootstrap statistic mis-specified; see `ADR-022`)* (`TP=663`) | Lower CI `> 1.0` | **PASS** *(pre-registered)* |
| **Chunked Value Uplift (`1,000`-row, `G-1`)** | **`+15,518.50`** (`58,065.0` vs `42,546.50` random) | `> 0.0` | **PASS** |
| **Pooled Policy @ 20% (`K = 1,647`)** | `TP = 812`, `Precision = 49.30%`, `Lift = 1.599008x` | Offline value `72,965.0` (`+30,418.50`) | Diagnostic |
| **Brier Skill Score (`G-3`)** | **`BSS = -0.12159`** (`95%` CI `[-0.200556, -0.063413]`; `Brier = 0.239192`) | Ref Brier `0.213262` (`BSS > 0.0`) | **FAIL** |
| **Calibration Intercept / Slope** | `intercept = 0.18575`, `slope = 0.500578` (`mean_pred = 0.1333` vs `0.3083`) | `+18.84 pp` prior shift vs `pol_val` | Diagnostic |
| **Heuristic Comparators (`G-4`)** | `poutcome==success`: `1.6876x` pooled / `1.4375x` chunked (`+34,918.5` / `+22,218.5`) | `v1.0.2` misses `34.19%` pooled / `44.73%` chunked prior-success | Diagnostic |
| **Lab A Workload Out-of-Sample (`S-18`)** | `MAE = 665.1115 s`, `MedAE = 129.3399 s`, **`Bias = +180.7318%`** | Actual `40,861.22` vs `107,266.07` min pred | Confirms `S-18` caveat |

### Issued Decision (`LIMITED PILOT` — Match to Pre-Committed `D-6`)
Per pre-committed Decision `D-6` (`reports/release_decision.json`, `2026-12-08T19:42:08.795500+00:00`, `ADR-021`):
> RankGuard evaluated the frozen `v1.0.2` model on the single-touch sealed holdout and issued a `LIMITED PILOT` decision. While ranking lift exceeded random with zero hard failures, value uplift or calibration stability did not clear full-release thresholds; deployment is restricted to a time-boxed pilot with recalibration monitoring.

*(Note: No post-hoc weight, threshold, or gate changes were performed; see [`reports/release_decision_addendum.md`](release_decision_addendum.md) for the factual addendum clarifying that only `G-3` failed, `poutcome == "success"` outperformed `v1.0.2`, and Lab A over-forecasted workload by `+180.73%`.)*

### Pilot Design & Pre-Pilot Success Criteria (`S3-02`)
- **Randomized Three-Arm Structure:** Any time-boxed `LIMITED PILOT` must run randomized allocation across: (1) **Treatment** (frozen `v1.0.2` at `20%` per-1,000-row batch), (2) **Control Arm A** (uniform random `20%` selection), and (3) **Control Arm B** (the `poutcome == "success"` rule, which outperformed `v1.0.2` on `final_test` at `1.438x` vs `1.306x` chunked lift and `+22,218.5` vs `+15,518.5` value uplift).
- **Pre-Pilot Exit Criteria:** Written before launch, the pilot requires (a) positive chunk-preserving `95%` lower CI lift (`> 1.0`, `ADR-022`) over Control A, (b) non-inferiority or superiority over Control B (`poutcome == "success"`), (c) zero hard operational/contract/slice failures, and (d) shadow-only logging of Lab A duration predictions (**not** used for staffing/capacity planning).
- **Recalibration Governance:** Intercept recalibration cannot mutate `v1.0.2`; it requires a new labelled calibration window and a new frozen bundle version (`v2.0.0`) evaluated on a new holdout.

### Post-Hoc Statistical Audit Note (`ADR-022`, `S3-01`)
In the frozen `v1.0.2` evaluation, `moving_block_bootstrap_ci` concatenated random `200`-row blocks before slicing `1,000`-row chunks, mixing temporal regimes so the published bootstrap CI **`[1.43493, 1.666486]`** *(bootstrap statistic mis-specified; see `ADR-022`)* centered near pooled lift (`1.550311` vs `1.599008`) instead of the sequential chunked point estimate (`1.305594`). Across the `8` full stored `1,000`-row batches (`mean = 1.278307`, `min = 0.756303`, tail `238`-row chunk `1.298418`), a descriptive `95%` t-interval (`df = 7`) is **`[1.075239, 1.481374]`**—still above `1.0`, though with narrower margin and one batch below `1.0`. The issued **`LIMITED PILOT`** decision and frozen result files remain unchanged; forward-looking code adds `chunk_mode="chunk_preserving"` while retaining `legacy_resampled_chunks` for reproducibility.

### Pre-Committed Decision D-6 (Conditional Outcome Templates)
Recorded verbatim **prior to opening `[32950, 41188)`** (`LIMITED PILOT` branch triggered above):

- **If `GO`:**
  > RankGuard evaluated the frozen `v1.0.2` model against pre-registered release gates on the single-touch sealed holdout and issued a `GO` decision. The model cleared chunked lift, value uplift over random, Brier skill score, and zero hard operational/parity/contract failures, and is approved for controlled rollout under active drift monitoring.

- **If `LIMITED PILOT`:** *(ISSUED)*
  > RankGuard evaluated the frozen `v1.0.2` model on the single-touch sealed holdout and issued a `LIMITED PILOT` decision. While ranking lift exceeded random with zero hard failures, value uplift or calibration stability did not clear full-release thresholds; deployment is restricted to a time-boxed pilot with recalibration monitoring.

- **If `NO-GO`:**
  > RankGuard evaluated the frozen `v1.0.2` model on the single-touch sealed holdout and issued a `NO-GO` decision. Consistent with development Signal Gate G0 (`NO_DETECTABLE_SIGNAL`) and documented temporal regime shift in prior contacts, the model failed pre-registered release gates; the release-gating pipeline worked as designed by blocking unverified deployment.
