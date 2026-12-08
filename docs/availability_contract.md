# Feature Availability Contract & Data Dictionary — RankGuard (Campaign Intelligence)

**Dataset:** UCI Bank Marketing (`bank-additional/bank-additional-full.csv`)  
**Decision Point:** Immediately before a scheduled outbound telemarketing call.  
**Default Production Feature Set:** **Set A (Conservative Core)**  
**Ablation-Only Feature Set:** **Set B (Timing-Dependent Lab)**

---

## 1. Column-by-Column Contract

| # | Column | Raw Type | Role | Set A | Set B | Domain / Semantics / Handling Rules |
| :-: | :--- | :--- | :--- | :-: | :-: | :--- |
| 0 | `record_id` | `int` | Metadata | NO | NO | Synthetic 0-indexed CSV row position (`0..41187`). Used strictly for request tracking, splits, and deterministic tie-breaking. **NEVER a model feature; NOT a customer ID.** |
| 1 | `age` | `int` | Input | YES | YES | Client age in years. Check extremes; reject `< 17` or `> 120` as invalid domain. Sensitive/proxy candidate — audit in Phase 10. |
| 2 | `job` | `str` | Input | YES | YES | Nominal occupation (`admin.`, `blue-collar`, `entrepreneur`, `housemaid`, `management`, `retired`, `self-employed`, `services`, `student`, `technician`, `unemployed`, `unknown`). Keep `"unknown"` distinct or compare vs. imputation. |
| 3 | `marital` | `str` | Input | YES | YES | Nominal (`divorced`, `married`, `single`, `unknown`). Proxy candidate — review in error/slice audit. |
| 4 | `education` | `str` | Input | YES | YES | Treat as nominal unless ordering is empirically justified (`basic.4y`, `basic.6y`, `basic.9y`, `high.school`, `illiterate`, `professional.course`, `university.degree`, `unknown`). |
| 5 | `default` | `str` | Input | YES | YES | Credit in default (`no`, `yes`, `unknown`). `"unknown"` is semantically distinct from `"no"`. |
| 6 | `housing` | `str` | Input | YES | YES | Housing loan (`no`, `yes`, `unknown`). |
| 7 | `loan` | `str` | Input | YES | YES | Personal loan (`no`, `yes`, `unknown`). |
| 8 | `contact` | `str` | Input | YES | YES | Planned communication channel (`cellular`, `telephone`). Included under stated scheduling assumption (actual recorded channel == planned channel). Excluded in Lab B clustering. |
| 9 | `month` | `str` | Input | YES | YES | Planned contact month (`jan`–`dec`, no year). Scheduling assumption applies. Potential period shortcut — diagnose across ordered folds. Excluded in Lab B clustering. |
| 10 | `day_of_week` | `str` | Input | YES | YES | Planned weekday (`mon`–`fri`). Scheduling assumption applies. Excluded in Lab B clustering. |
| 11 | `duration` | `int` | **Forbidden Input / Lab A Target** | **NO** | **NO** | Recorded call duration in seconds. Only known **after** call ends. **FORBIDDEN** in all production models. Permitted ONLY as (a) quarantined `LEAKAGE DEMO - DO NOT DEPLOY` classification diagnostic, and (b) target `y_reg` in Required Lab A. |
| 12 | `campaign` | `int` | Excluded (Set A) / Derived (Set B) | NO | Derived (`prior_attempts = campaign - 1`) | Total contacts in current campaign *including* the recorded call. Subtracting 1 yields prior attempts in current campaign, but exact as-of timing within the campaign cannot be independently proven. |
| 13 | `pdays` | `int` | Input (Transformed) | YES | YES | Days since contact in a previous campaign. **`999` is a sentinel meaning "never previously contacted."** MUST be decomposed into `has_prior_contact` (binary) + `pdays_clean` (`999 -> NaN`). Never feed `999` as continuous days. |
| 14 | `previous` | `int` | Input | YES | YES | Number of contacts performed before this campaign for this client (`>= 0`). |
| 15 | `poutcome` | `str` | Input | YES | YES | Outcome of previous marketing campaign (`failure`, `nonexistent`, `success`). Valid historical feature (distinct from current target `y`). Cross-check warning if `previous == 0` and `poutcome != "nonexistent"`. |
| 16 | `emp.var.rate` | `float` | Input (Set B only) | NO | YES | Quarterly employment variation rate. Signed float (never apply `log1p`). Contemporaneous macro snapshot; excluded from Set A because exact as-of publication lag is unproven. |
| 17 | `cons.price.idx` | `float` | Input (Set B only) | NO | YES | Monthly consumer price index. Strong collinearity with other macro indicators and time period. |
| 18 | `cons.conf.idx` | `float` | Input (Set B only) | NO | YES | Monthly consumer confidence index (negative signed float). |
| 19 | `euribor3m` | `float` | Input (Set B only) | NO | YES | Daily 3-month Euribor rate. Heavily reflects 2008–2010 financial crisis regime shift; acts as a strong period proxy. |
| 20 | `nr.employed` | `float` | Input (Set B only) | NO | YES | Quarterly number of employees indicator. Strongly correlated with `emp.var.rate` and `euribor3m`. |
| 21 | `y` | `str` | **Classification Target** | **NO** | **NO** | Binary subscription outcome (`no -> 0`, `yes -> 1`). Forbidden as input to all models including Lab A regression and Lab B unsupervised models. |

---

## 2. Explicit Timing Subtleties & Provenance Limitations

1. **Scheduling Assumption (`contact`, `month`, `day_of_week`):** The UCI CSV records the *actual* channel and calendar month/weekday of the call, not the originally scheduled plan. Set A explicitly assumes the bank knows its planned dialer channel and schedule immediately before calling.
2. **Macroeconomic Regime Shortcut (Why Set B Is Not Served by Default):** The five economic indicators (`emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`) move monotonically or sharply across the 2008–2010 financial crisis. While they improve within-period discrimination, their exact as-of publication lag is undocumented, and models over-relying on them can fail sharply when macroeconomic regimes change.
3. **Missing Identifiers & Timestamps:** The dataset contains no `customer_id`, no full `YYYY-MM-DD` call timestamp, and no label-maturity timestamp. Consequently:
   - Exact calendar gaps between consecutive rows are unknown.
   - Repeated calls to the same person across partitions cannot be proven absent.
   - Exact label-maturity embargoes cannot be reconstructed.

---

## 3. Measured Addenda (v1.1 — training block unless stated; see `docs/DATASET_ANALYSIS.md`)

| Column(s) | Measured fact | Contract consequence |
| :--- | :--- | :--- |
| `month` | 6 levels in train (may–nov); 28% of calibration and 39% of policy rows use months unseen in training | Regime feature: dropped from the served set unless it earns its place (ADR-009); `unseen_category` warning mandatory |
| `contact` | 45.5% cellular in train; 91.9% / 93.7% in calibration / policy | Regime feature (same rule). Still valid operationally *if* the dialer plan is known pre-call |
| `pdays`, `previous`, `poutcome` | `previous>0` in 0.5% of train rows (21% / 31% later); `previous>0 & pdays==999` in 124/130 train rows | Keep mandated decomposition; `has_prior_contact` flags a minority; rely on `previous`/`poutcome`; informational cross-field note |
| `age` | train 18–61; calibration up to 95; policy up to 88 | Domain bound 17–120 stays; report behaviour above training max |
| `default` | `unknown` 27.7% in train (11.1% / 17.4% later); `yes` has 2 train rows | Keep `unknown` distinct; rare-level handling defined |
| `education` | `illiterate` 9 rows; `unknown` 4.3% | Rare-category grouping ablation |
| Economic indicators | Disjoint ranges across blocks; policy block constant (`emp.var.rate` −1.8, `nr.employed` 5099.1) | Set B only; never served |
| `duration` | Mean 253 s, median 172 s, max 4,918 s; leakage demo AP 0.49 vs baseline 0.058 | Forbidden input; Lab A target only |

## 4. Served-Set Variants (pre-registered)

| Variant | Drops | Status |
| :--- | :--- | :--- |
| `A_full` | — | Candidate |
| `A_no_month` | `month` | Candidate |
| `A_no_regime` | `month`, `day_of_week`, `contact` | **Default served** unless `A_full` beats it by > 2 × null SD in mean forward AP and in ≥ 2 of 3 folds |

---

## Implementation Reconciliation Addendum (`v1.0.2` / Post-Sweep `P0–P2`)

- **Served Feature Variant (`ADR-009`, `schema_v1.0.0`):** `A_full` did not beat `A_no_regime` by `> 2 * null_sd` across `>= 2` of `3` forward folds (`LogReg` `+0.001254 < 0.004647`, `HGB` `-0.007578`, `0/3` wins). Production bundles `v1.0.0`–`v1.0.2` therefore freeze and serve **`A_no_regime`** (`10` raw inputs + pipeline-derived `has_prior_contact` and `pdays_clean` via `PdaysSentinelTransformer` + `SimpleImputer(strategy="median", keep_empty_features=True)`).
- **Hard Contract Audit:** `duration` is strictly restricted to Lab A's target and the quarantined leakage demo (`LEAKAGE DEMO - DO NOT DEPLOY`), while `check_feature_contract_audit()` and API schema validation enforce zero forbidden or extra fields at inference and release gating.
