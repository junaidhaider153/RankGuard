# Release Decision Factual Addendum (`v1.0.2` — `LIMITED PILOT`, `S3-02`)

> **Additive governance addendum:** [`reports/release_decision.json`](release_decision.json) and the pre-committed Decision `D-6` communication template remain **unmodified** byte-for-byte (`SHA-256 = 2784d6ca2d3892783c3d4d3afe2177427290ceef3aae3b666c5f62d6aea93e6e`). This addendum supplies exact gate-level attribution and headline findings omitted by the generic `LIMITED PILOT` template wording (*"value uplift or calibration stability did not clear full-release thresholds"*).

---

## 1. Exact Gate-by-Gate Pass / Fail Breakdown (`final_test [32950, 41188)`, `N = 8,238`)

| Gate | Criterion (`v1.0.2` / `ADR-020`) | Observed on `final_test` | Result |
| :--- | :--- | :--- | :---: |
| **Operational & Parity** | `hard_failures == 0`, parity `<= 1e-6`, `22/22` chaos drills | `0` failures, `max_parity_diff = 0.0`, `22/22` pass | **PASS** |
| **Feature Contract** | `schema_matches_freeze == True`, zero forbidden inputs | `True`, `forbidden_hits = []` | **PASS** |
| **Slice Collapse** | No well-supported slice `< 0.5x` within-slice lift | `collapsed_slices = []` (`11` checked slices) | **PASS** |
| **Signal / AP (`G-2`)** | `ap_ci_lower > random_ap` (`0.308327`) | `AP = 0.437344`, `95%` MBB CI `[0.375468, 0.492154]` | **PASS** |
| **Chunked Lift @ 20% (`G-2`)** | `chunked_lift_at_20pct_ci_lower > 1.0` (`1,000`-row batches) | Point `1.305594x`; legacy MBB CI `[1.43493, 1.666486]` *(mis-specified; see `ADR-022`)*; descriptive `8`-batch t-CI `[1.075239, 1.481374]` (`1` batch at `0.7563x < 1.0`) | **PASS** *(pre-registered)* |
| **Chunked Value Uplift (`G-1`)** | `chunked_value_uplift_over_random > 0.0` | **`+15,518.50`** (`58,065.0` vs `42,546.50` random) | **PASS** |
| **Calibration Skill (`G-3`)** | `brier_skill_score > 0.0` | **`BSS = -0.12159`** (`Brier = 0.239192` vs `0.213262` prevalence ref; `95%` CI `[-0.200556, -0.063413]`) | **FAIL (sole failed gate)** |

- **Clarification vs template wording:** Gate **G-1 (value uplift)** **passed** (`+15,518.50` chunked; `+30,418.50` pooled). **Only Gate G-3 (Brier Skill Score)** failed.

---

## 2. Main Competitive Finding: A One-Line Rule Outperformed `v1.0.2`

| Scorer (`@ 20%` capacity, `K = 1,647`) | Chunked `Lift@20%` (`1,000`-row) | Chunked Value Uplift vs Random | Pooled `Lift@20%` |
| :--- | :---: | :---: | :---: |
| **Frozen Model `v1.0.2`** | `1.305594x` (`1.306x`) | `+15,518.5` | `1.599008x` (`1.599x`) |
| **Rule: `poutcome == "success"`** | **`1.437531x` (`1.438x`)** | **`+22,218.5`** | **`1.687622x` (`1.688x`)** |
| **Rule: `poutcome == "success" > "failure"`** | `1.415870x` (`1.416x`) | `+21,118.5` | `1.679746x` (`1.680x`) |
| **Rule: `previous > 0`** | `1.083072x` (`1.083x`) | `+4,218.5` | `0.712858x` (`0.713x`) |

- **Regime reversal:** On `policy_validation` (`11.99%` prevalence), the ordering was reversed (`v1.0.2` `1.631x` pooled / `1.530x` chunked vs `poutcome == "success"` `1.155x` pooled / `0.993x` chunked), confirming non-stationary regime reversal rather than a stable model advantage.
- **Prior-success miss rate:** On `final_test`, `1,205` contacts have `poutcome == "success"` converting at **`68.96%`** (`831 / 1,205`), yet `v1.0.2` misses **`34.19%`** (`412 / 1,205` pooled) and **`44.73%`** (`539 / 1,205` chunked) of them due to L2 weight shrinkage from `6 / 24,712` (`0.024%`) training examples.

---

## 3. Prevalence Shift & Calibration Breakdown

- **Prevalence surge:** Observed subscription rate rose **`+18.84 pp`** from **`11.9932%`** (`policy_validation`) to **`30.8327%`** (`2,540 / 8,238`, `final_test`), over `6.4x` the training rate (`4.81%`).
- **Probability under-prediction:** Because the sigmoid calibrator was frozen on `calibration [24712, 28831)` (`10.15%` prevalence), `v1.0.2` outputs `mean_calibrated_probability = 0.133313` against `0.308327` observed (`calibration_intercept = 0.18575`, `calibration_slope = 0.500578`, `log_loss = 0.728823`, `BSS = -0.12159`).

---

## 4. Lab A Out-of-Sample Workload Result (`S-18`)

- **Severe out-of-sample over-forecasting:** On `final_test`, `ridge_log1p` + `duan_smearing` (`factor = 1.47103`) produced **`MAE = 665.1115 s`** (`MedAE = 129.3399 s`, vs `185.7315 s` MAE on `policy_validation`) and **`total_workload_bias_pct = +180.7318%`** (`107,266.07` predicted vs `40,861.22` actual handling minutes).
- **Operational conclusion:** **Lab A workload forecasts are not fit for staffing or capacity planning under regime shift.** This empirically validates the `S-18` caveat against treating `-2.42%` (selected on `policy_validation`) as out-of-sample validation.
