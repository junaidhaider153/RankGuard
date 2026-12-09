# RankGuard Model Card — Campaign Intelligence (`v1.0.2`)

> **Governance Standard:** SRS `GOV-005` | **Candidate Bundle:** `v1.0.2` (measurement-only re-freeze of `v1.0.0`/`v1.0.1`, `ADR-020`) | **Baseline Tag:** `pre-final-test` (`086f699`)  
> **Sealed Final Test Status:** **`EVALUATED ONCE — LIMITED PILOT`** (`single-touch` consumed `2026-12-08T19:41:55Z`; see `reports/final_metrics.json`, `reports/release_decision.json`, and `ADR-021`). Model artifacts remain frozen and unmodified.

---

## 1. Model Details

| Field | Specification |
| :--- | :--- |
| **System / Blueprint** | RankGuard / Campaign Intelligence (UCI Bank Marketing term-deposit outreach) |
| **Active Candidate Version** | `v1.0.2` (`freeze_manifest_sha256`: `afe4cdeeb76756d6c6725c0b7572634b4a460ab5f9ae8215a59252996b39fd58`) |
| **Primary Classifier** | `LogisticRegression(C=0.1, class_weight=None)` wrapped in `SimpleImputer(median, keep_empty_features=True)` + `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")` (`ADR-014`, `ADR-015`) |
| **Probability Calibrator** | `CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid")` fitted strictly on `calibration [24712, 28831)` (`ADR-016`) |
| **Feature Contract** | `schema_v1.0.0` — Set **`A_no_regime`** (`10` raw inputs: `age`, `pdays`, `previous`, `job`, `marital`, `education`, `default`, `housing`, `loan`, `poutcome`; `derived`: `has_prior_contact`, `pdays_clean`). Forbidden: `y`, `record_id`, `duration`, `campaign`, and Set B macro series (`ADR-009`) |
| **Decision Policy** | `policy_v1.0.0` — `expected_value_capped` at `20%` capacity (`value = 100`, `cost = 5`, deterministic ascending `record_id` tie-break, `N < 5 -> 0` calls) (`ADR-017`) |
| **Companion Lab A (Workload)** | `Ridge` on `log1p(duration)` using Set `A_no_regime` inputs + training-fitted `duan_smearing` (`factor = 1.47103`) + `30.0 s` post-call handling constant (`ADR-011`) |
| **Companion Lab B (Anomalies)** | Non-blocking `IsolationForest(n_estimators=100)` over `OrdinalEncoder(unknown_value=-1)` Set A inputs at `0.02` training quantile (`score_samples <= -0.61672`) (`ADR-018`) |
| **Runtime Environment** | CPU-only (`n_jobs <= 2`), Python `3.12.14`, `scikit-learn==1.9.1`, `numpy==2.5.4`, `pandas==3.0.6`, `scipy==1.18.1`, `joblib==1.6.0` |

---

## 2. Intended Use & Out-of-Scope Boundaries

- **Intended Use:** Prioritize top-20% outbound telemarketing call queues per campaign batch under constrained call-center capacity, estimate aggregate handling-time workload in staff minutes, and surface non-blocking drift/anomaly warnings.
- **Out-of-Scope / Prohibited Uses:**
  - Not a **causal uplift model** (ranks estimated subscription propensity under historical contact policies, not treatment effect `P(y|contact) - P(y|no_contact)`).
  - Never includes post-call `duration` (`LEAKAGE DEMO - DO NOT DEPLOY` quarantined only; inflates forward-fold AP `9.28x` from `0.052929` to `0.491294`).
  - Never intended for automated credit rejection, pricing discrimination, or decisions on sensitive demographics without human review (`age` and `marital` show selection-rate disparity under campaign shift; see Section 6).

---

## 3. Training & Development Data (`[0, 32950)`)

- **Dataset:** UCI Bank Marketing (`bank-additional/bank-additional-full.csv`, SHA-256 `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`, `41,188 x 21` rows total; Moro, Rita & Cortez, 2014, DOI `10.24432/C5K306`, CC BY 4.0).
- **Immutable Chronological Partitions (zero shuffling/stratification):**
  - `train [0, 24712)`: `24,712` rows, `1,188` positives (**`4.81%`** prevalence), only `130` rows (`0.526%`) with `previous > 0`.
  - `calibration [24712, 28831)`: `4,119` rows, `418` positives (**`10.15%`** prevalence), `21.17%` (`872`) with `previous > 0`.
  - `policy_validation [28831, 32950)`: `4,119` rows, `494` positives (**`11.99%`** prevalence), `30.91%` (`1,273`) with `previous > 0`.
  - `final_test [32950, 41188)`: `8,238` rows, `2,540` positives (**`30.83%`** prevalence), `40.67%` (`3,350`) with `previous > 0` (`1,205` with `poutcome="success"`), evaluated **once** under committed attestation lock (`LIMITED PILOT`).
- **Severe Non-Stationarity:** Adversarial AUC separating `train` vs later blocks reaches `0.9998` / `0.9972` with regime features (`month`, `day_of_week`, `contact`) and `0.68-0.76` on Set `A_no_regime`.

---

## 4. Quantitative Performance (Development & Rehearsal Artifacts Only)

### 4.1 Training Forward-Fold Signal Gate G0 (`reports/phase3_baseline_report.json`)
- **Random Null Reference (300 draws, seed `2026`):** `null_mean = 0.059657`, `null_sd = 0.002324`, `null_p95 = 0.063681`.
- **Fold Prevalences:** `[0.054445, 0.060563, 0.059135]`.
- **Verdict Across All Candidates (72 bounded tuning fits + 6 baselines):** **`NO_DETECTABLE_SIGNAL` (`ranking_claims_label = "unsupported"`)**. Selected `LogisticRegression(C=0.1, class_weight=None)` via ADR-010 simplicity tie-break (`mean_ap = 0.061392`, fold APs `[0.055450, 0.065911, 0.062817]`, `sd_across_seeds = 0.0`).

### 4.2 Calibration & Policy Rehearsal on `v1.0.2` (`reports/rehearsal_metrics.json`, `policy_validation [28831, 32950)`)

| Metric | Value on `policy_validation` (`4,119` rows) | Baseline / Note |
| :--- | :---: | :--- |
| **Average Precision (AP)** | `0.180146` (`95%` MBB CI: `[0.133117, 0.239373]`) | Random AP at `11.99%` prevalence: `0.119932` |
| **ROC-AUC** | `0.576686` | `0.500` random |
| **Brier Score & Skill (G-3)** | **`0.106312`** vs `0.105548` ref (`BSS = -0.007232`) | Logistic `slope = 0.470976`, `intercept = -0.977239`; raw Brier `0.112520` |
| **Log-Loss (Calibrated vs Raw)** | **`0.368972`** vs `0.417830` raw | Sigmoid intercept shift from `4.81%` to `10.15%` cal rate |
| **Chunked Policy @ 20% (`1,000`-row, G-2)** | `TP = 151`, `Precision = 18.35%`, **`Lift = 1.529826x`** (`95%` CI: `[1.363698, 1.861788]`) | Chunked `offline_value = 10,985.0`; **`value_uplift = +5,229.59`** vs `5,755.41` random (G-1) |
| **Pooled Policy @ 20% (`K = 823`)** | `TP = 161`, `Precision = 19.56%`, `Recall = 32.59%`, **`Lift = 1.6311x`** (`95%` CI: `[1.3935, 1.8782]`) | Pooled `offline_value = 11,985.0` (`+6,229.59` vs random); `p >= 0.50`: `1,030.0` (`K = 34`) |
| **Domain Heuristic Comparators (G-4 @ 20%)** | `poutcome==success`: `1.1550x` pooled / `0.9929x` chunked; `success>failure`: `1.1246x`; `previous>0`: `1.0638x` / `1.0739x` | `v1.0.2` beats all 3 heuristics; misses `56 / 118` (**`47.46%`**) `poutcome==success` rows |
| **Lab A Workload (`policy_validation`, selection block)** | MAE `185.7315 s` (`176.5703 s` raw), **`Total Bias = -2.42%` *(selected on policy validation, not validated)*** (`20,230.58` vs `20,681.22` actual min) | Unadjusted `ridge_log1p` bias: `-33.78%`; `final_test` is the sole validation (`S-18`) |
| **Pre-Flight Audits (`rehearsal`)** | `hard_failures = 0`, `parity_ok = True`, `feature_contract = True`, `slice_collapse = True` | Moving-block bootstrap (`block=200`, **`2,000` resamples**) |

### 4.3 Sealed Final Test (`final_test [32950, 41188)`, `N = 8,238`, `P = 2,540`)
- **`reports/final_metrics.json`:** `AP = 0.437344` (`95%` MBB CI `[0.375468, 0.492154]` vs `0.308327` random AP), `ROC-AUC = 0.587042`, `pooled_lift@20% = 1.599008x` (`TP = 812`, `offline_value = 72,965.0`, `+30,418.50` uplift), `chunked_lift@20% = 1.305594x` (`95%` MBB CI `[1.43493, 1.666486]` *(bootstrap statistic mis-specified; see `ADR-022`)*, `chunked_value_uplift = +15,518.50`), **`Brier = 0.239192`** vs `0.213262` ref (**`BSS = -0.12159` FAIL**, `mean_pred = 0.1333` vs `0.3083`, `intercept = 0.18575`, `slope = 0.500578`), `hard_failures = 0`, `collapsed_slices = []` (`11` checked slices), `poutcome=="success"` miss rate `34.19%` pooled / `44.73%` chunked, and Lab A out-of-sample `MAE = 665.1115 s` (`+180.7318%` total workload bias).
- **Bootstrap Caveat (`ADR-022` / `S3-01`):** Because the legacy MBB re-sliced `1,000`-row chunks after scrambling `200`-row blocks, `[1.43493, 1.666486]` overstates chunked lift (`mean = 1.550311` vs `1.305594` point). A descriptive `95%` t-interval over the `8` full `1,000`-row batches (`mean = 1.278307`, `min = 0.756303`) is **`[1.075239, 1.481374]`** (still `> 1.0`, thinner margin); `LIMITED PILOT` stands unaltered.
- **`reports/release_decision.json`:** Issued **`LIMITED PILOT`** (`2026-12-08T19:42:08.795500+00:00`).

---

## 5. Key Limitations, Caveats & Operational Risks

1. **EV Gate Is Vacuous Under Default Unit Economics (`ADR-017`):** With `value = 100`, `cost = 5` (`p > 0.05` break-even), `4,112 / 4,119` rows (`99.83%`) clear `EV > 0`, making `expected_value_capped_20pct == capacity_only_20pct` (`823` rows). EV filtering only binds when `cost / value >= 0.12`.
2. **History Blindness in Training Weights:** Because `previous > 0` occurs in only `0.526%` (`130 / 24,712`) of training rows, L2-regularized weights rely heavily on demographics/job/unknowns; permutation importance vs native L2 rank correlation on `policy_validation` is `-0.20` as post-training campaign waves shift toward prior contacts (`30.91%`).
3. **Calibrator Intercept Drift Risk:** Sigmoid calibration corrects `4.81% -> 10.15%`, leaving `mean_calibrated_probability = 0.1053` vs `0.1199` observed in `policy_validation`. Any larger prevalence swing in `final_test` or production triggers `docs/RUNBOOK.md` Brier/drift escalation.
4. **Lab A Temporal & Selection Caveat (`S-18`, `S3-02`):** `duan_smearing` (`factor = 1.47103`) yielded `-2.42%` total workload bias (`MAE 185.7315 s` vs `176.5703 s` unadjusted) because `chosen_bias_handling` was **selected on `policy_validation`** (the same block, with `calibration` unused). On the single-touch `final_test` holdout, out-of-sample Lab A deteriorated to **`MAE = 665.1115 s`** and **`+180.7318%` total workload bias** (`107,266.07` predicted vs `40,861.22` actual minutes). **Lab A workload forecasts are not fit for staffing or capacity planning under regime shift.**
5. **Serving Batch Cap Effect:** Because `/predict-batch` enforces `<= 1,000` rows per request and applies the `20%` quota per batch, sequential API scoring yields `10,985.0` offline value (`lift = 1.5298x`, `95%` CI `[1.363698, 1.861788]`) vs `11,985.0` (`lift = 1.6311x`) when pooled across all `4,119` rows.
6. **Prior-Success Miss Rate (`47.46%` on `policy_validation`, G-4):** Because `poutcome="success"` appears in only `6 / 24,712` training rows (`0.024%`), L2 regularization shrinks its coefficient so strongly that demographic/unknown covariates override prior-success status in top-20% selection. On `policy_validation`, `v1.0.2` selects `62 / 118` prior-success rows and misses `56 / 118` (**`47.46%` miss rate** in both pooled and `1,000`-row chunked queues, even though `poutcome="success"` converts at `47.46%` = `56 / 118`). Per `D-5` G-4, weights are kept frozen without post-hoc rescue rules and this limitation is reported alongside simple domain heuristic comparators.

---

## 6. Ethical, Proxy & Fairness Review (`reports/rehearsal_metrics.json`)

- **No PII:** Dataset contains zero names, IDs, addresses, phone numbers, or synthetic PII (`record_id` is row index only).
- **Proxy / Slice Behavior on `policy_validation`:** Zero well-supported (`!weak_evidence`, `selected_count >= 20`) slices collapsed below `within_slice_lift = 0.5`. However, `age` (`<30`: selection rate `56.15%`, observed rate `19.25%`; `30-50`: `15.55%` / `9.42%`; `>50`: `11.26%` / `20.39%`) and `marital` (`single`: `35.73%`; `married`: `14.20%`; `divorced`: `7.12%`) show material selection-rate variation correlated with retiree/student job tags and temporal waves. `marital=unknown` (`n=13`, `0` positives) is flagged `weak_evidence=True`. Human governance is required before expanding scope beyond benign campaign contact prioritization.

---

## 7. Issued Decision (`LIMITED PILOT`) & Pre-Committed Decision D-6 (Conditional Outcome Templates)

> **Final Decision Issued (`2026-12-08T19:42:08.795500+00:00`, `ADR-021`):**  
> RankGuard evaluated the frozen `v1.0.2` model on the single-touch sealed holdout and issued a `LIMITED PILOT` decision. While ranking lift exceeded random with zero hard failures, value uplift or calibration stability did not clear full-release thresholds; deployment is restricted to a time-boxed pilot with recalibration monitoring.

*(Ranking lift and value uplift passed `G-1`/`G-2` with zero hard/contract/slice failures, while calibration skill `BSS = -0.12159` failed `G-3`, triggering the pre-committed **`LIMITED PILOT`** branch below with zero post-hoc model or threshold modifications. See [`reports/release_decision_addendum.md`](../reports/release_decision_addendum.md) for the exact gate breakdown, heuristic comparison, and Lab A out-of-sample failure.)*

### Pilot Design & Pre-Pilot Success Criteria (`S3-02`)
Before any live pilot is launched under `LIMITED PILOT`:
- **Randomized Three-Arm Design:** Allocate eligible outbound batches randomly across three arms at the operational `20%` capacity cap (`<= 1,000` rows per batch):
  1. **Treatment Arm:** Frozen `v1.0.2` model ranking (`expected_value_capped_20pct`),
  2. **Control Arm A (Random):** Uniform random `20%` selection, and
  3. **Control Arm B (Domain Rule):** Simple `poutcome == "success"` heuristic (which beat `v1.0.2` on `final_test`: `1.438x` vs `1.306x` chunked lift; `+22,218.5` vs `+15,518.5` value uplift).
- **Pre-Defined Success Criteria (written prior to launch):** Treatment must (a) achieve `95%` lower CI lift `> 1.0` over Control A using chunk-preserving bootstrap (`ADR-022`), (b) match or outperform Control B (`poutcome == "success"`) in conversion rate and net value uplift without missing `> 15%` of `poutcome == "success"` contacts, (c) maintain `0` hard operational/contract/slice failures, and (d) restrict Lab A outputs to shadow telemetry only (**not** staffing or capacity planning).
- **Recalibration & Versioning Rule:** `v1.0.2` artifacts remain permanently frozen; any sigmoid intercept recalibration or feature re-weighting requires a **new labelled calibration window** and a **new bundle version (`v2.0.0`)** validated on a fresh future holdout.

### Pre-Committed Decision D-6 (Conditional Outcome Templates)
Recorded verbatim **prior to opening `[32950, 41188)`** (`LIMITED PILOT` branch triggered above):

- **If `GO`:**
  > RankGuard evaluated the frozen `v1.0.2` model against pre-registered release gates on the single-touch sealed holdout and issued a `GO` decision. The model cleared chunked lift, value uplift over random, Brier skill score, and zero hard operational/parity/contract failures, and is approved for controlled rollout under active drift monitoring.

- **If `LIMITED PILOT`:** *(ISSUED)*
  > RankGuard evaluated the frozen `v1.0.2` model on the single-touch sealed holdout and issued a `LIMITED PILOT` decision. While ranking lift exceeded random with zero hard failures, value uplift or calibration stability did not clear full-release thresholds; deployment is restricted to a time-boxed pilot with recalibration monitoring.

- **If `NO-GO`:**
  > RankGuard evaluated the frozen `v1.0.2` model on the single-touch sealed holdout and issued a `NO-GO` decision. Consistent with development Signal Gate G0 (`NO_DETECTABLE_SIGNAL`) and documented temporal regime shift in prior contacts, the model failed pre-registered release gates; the release-gating pipeline worked as designed by blocking unverified deployment.
