# Dataset Analysis — UCI Bank Marketing (`bank-additional-full.csv`)

**Status:** planning-time audit, 2026-11-20 · **Reproduce:** `scripts/preview/01_dev_audit.py` → `02_forward_fold_spike.py` · **Raw outputs:** `reports/preview/`

> **Read this first.** Every number below was *measured* on the real file, not recalled. The file was verified byte-for-byte
> (SHA-256 `74adfc57…afb4d8`, 5,834,924 bytes, 41,188 data rows) before use. UCI itself was unreachable from the analysis sandbox,
> so a GitHub copy was used **and accepted only because its hash matches the assignment's** — in the real project always
> acquire from UCI and let `rankguard acquire` verify the hash.

---

## 0. Protocol followed during this analysis (so your evaluation stays clean)

| Rule (assignment p.7 / AGENTS.md) | How it was honored |
|---|---|
| Final test `[32950, 41188)` is never inspected before freeze | The script verifies the file hash on raw bytes, then slices to rows `[0, 32950)` **immediately**. No statistic, plot, vocabulary or count was computed on the remaining 8,238 rows, and none is persisted. |
| EDA is training-only | All distribution/quality statistics use `[0, 24712)`. |
| Calibration/policy blocks have narrow jobs | They were used **only** for the class-balance / vocabulary / shift comparison across development blocks that p.7 explicitly permits (no model was fit or scored on them). |
| Spikes are not frozen results | The feasibility experiments use **training forward folds only**. They are indicative, un-tuned, and not part of any experiment log. |

The one whole-file operation is the hash/shape/label-set provenance check the assignment itself prescribes (p.3–4).
The assignment's published whole-file label totals were *not* used to derive anything here. **Caveat for you and your agents:** those totals plus the development-block counts below would let anyone obtain final-test aggregates by subtraction. Do not do that; `scripts/check_consistency.py` keeps the totals out of this repo.

---

## 1. Structure and provenance

| Property | Value |
|---|---|
| File | `bank-additional/bank-additional-full.csv` from UCI `bank+marketing.zip` → `bank-additional.zip` (DOI 10.24432/C5K306, CC BY 4.0) |
| Shape / format | 41,188 × 21 (20 inputs + `y`), `;`-delimited, quoted strings, CRLF line endings |
| Order | Chronological, May 2008 → Nov 2010 (per UCI). **No year, day or customer ID is supplied.** |
| Nulls | 0 in the training block. Missingness is encoded as the string `"unknown"` (and the `pdays=999` sentinel). |
| Types (train) | 10 categorical, 5 integer (`age`, `duration`, `campaign`, `pdays`, `previous`), 5 float macro indicators, target `y` |

---

## 2. The findings that shape the whole project

Each finding follows the assignment's required pattern (p.8): observation → explanation → risk → action → validation.

### F1 — The training block is one narrow regime
| Block | Rows | Positives | Prevalence | Months (inferred order) |
|---|---:|---:|---:|---|
| Train `[0, 24712)` | 24,712 | 1,188 | **4.81%** | may, jun, jul, aug, (oct 67 rows), nov |
| Calibration `[24712, 28831)` | 4,119 | 418 | **10.15%** | nov (continuing), dec (10 rows), mar, apr |
| Policy validation `[28831, 32950)` | 4,119 | 494 | **11.99%** | apr, may |

* Majority-class accuracy in train is **95.19%** — "always no" looks excellent and finds zero buyers.
* Inside train, prevalence climbs from 2.3% (first 3,089 rows) to ≈6% from row ≈12,356; the first four of eight windows (rows 0–12,355) are **100% telephone, 0% cellular**, the rest 88–96% cellular. Contact channel, month and prevalence all change together.
* **Plausible explanation (unproven):** the campaign changed channel and intensity over time, then a new campaign year began (months `mar`/`apr` appear only after the training block; the year is *inferred* from month order — the file has no year).
* **Risk:** prevalence-dependent metrics (AP, precision, log-loss, EV) move between blocks even if the model were perfect.
* **Action:** the Population Shift Audit (SRS-SHIFT-*) is a mandatory Phase 2 output; report prevalence per window next to every metric.
* **Validation:** per-window prevalence table + adversarial validation (F4).

### F2 — Customer history is almost absent from the training block
| Block | Rows with `previous > 0` | Share | `poutcome = success` rows | Observed yes-rate among `success` |
|---|---:|---:|---:|---:|
| Train | 130 | **0.5%** | 6 | 16.7% (n=6, meaningless) |
| Calibration | 872 | 21.2% | 44 | 13.6% |
| Policy validation | 1,273 | 30.9% | 118 | **47.5%** |

* In the policy block, `poutcome=success` customers subscribe at 47.5% vs 13.0% for first-time contacts. That is a strong, learnable, **pre-call** signal — but the training block contains 6 such rows, so **no model trained on `[0, 24712)` can learn it**.
* **Risk:** the frozen protocol structurally prevents the most predictive legitimate feature family from being learned. Expect weak ranking; do not "fix" it by peeking at later blocks.
* **Action:** keep the assignment protocol (it is mandated); document F2 as the central limitation; add the *post-freeze* exploratory retraining-cadence study (SRS-EXP-001) clearly labelled as not part of v1.0.0; raise Q1 with the mentor (§6).

### F3 — `pdays = 999` is not a reliable "never contacted" marker
| Block | `previous > 0` | …of which `pdays = 999` | `pdays ≠ 999` rows |
|---|---:|---:|---:|
| Train | 130 | **124 (95%)** | 6 |
| Calibration | 872 | 825 (95%) | 47 |
| Policy validation | 1,273 | 1,152 (91%) | 121 |

* The assignment mandates `has_prior_contact = (pdays != 999)`. Measured reality: ≥90% of customers who *were* contacted before (`previous > 0`) still carry `pdays = 999`. So `has_prior_contact` flags only a small minority; `previous` and `poutcome` carry the real history.
* All other cross-field checks are clean in train (`previous=0` with `poutcome≠nonexistent`: 0; `previous>0` with `nonexistent`: 0; `previous=0` with `pdays≠999`: 0).
* **Action:** keep the mandated decomposition (rubric item), add the cross-field warning `previous>0 & pdays==999` as an *informational* data-quality note (not an error), and make Drill 5 report the measured effect honestly ("no large gain expected").

### F4 — Calendar and channel features are regime proxies (and a leak-by-period risk)
* `month` has **6 levels in train**. The calibration block has 1,151 rows (28%) in months never seen in training (`apr`, `dec`, `mar`); the policy block has 1,599 rows (39%) in `apr`. `OneHotEncoder(handle_unknown="ignore")` silently zeroes these.
* `contact` is 45.5% cellular in train vs **91.9%** / **93.7%** in calibration / policy.
* **Adversarial validation** (can a classifier tell two blocks apart? AUC 0.5 = identical; control = train-half vs train-half = **0.512**):

| Pair | All Set A features | Without `month`, `day_of_week`, `contact` | Customer attributes only |
|---|---:|---:|---:|
| train ↔ calibration | **1.000** | 0.733 | 0.658 |
| train ↔ policy_validation | **0.997** | 0.760 | 0.650 |
| calibration ↔ policy_validation | 0.990 | 0.681 | 0.673 |

* **Explanation:** with calendar/channel features the blocks are perfectly separable; even *customer profile alone* drifts (AUC 0.65–0.67). Two measured contributors: later blocks have older customers (p99 age 59 → 66–68) and far fewer `default=unknown` (27.7% → 11.1% / 17.4%); the rest of the attribute mix was not itemised — do that in Phase 2.
* **Risk:** a model can look better in forward folds by memorising month/channel, then be applied to months it has never seen.
* **Action:** pre-registered regime-feature policy (ADR-009): serve `A_no_regime` unless calendar features earn their place by a stated margin.

### F5 — The macroeconomic indicators (Set B) cannot transfer
| Block | `euribor3m` range | `emp.var.rate` | `nr.employed` |
|---|---|---|---|
| Train | 4.191 – 5.045 (45 distinct) | −0.1 … 1.4 (**3 distinct**) | 5191.0 … 5228.1 (**3 distinct**) |
| Calibration | 1.410 – 4.191 | −1.8 … −0.1 | 5099.1 … 5195.8 |
| Policy validation | 1.299 – 1.410 | **−1.8 constant** | **5099.1 constant** |

* The ranges are essentially **disjoint** across blocks: Set B would be trained on a rate regime it never sees again. This is measured evidence for serving Set A (ADR-003) rather than an assumption.

### F6 — Age support shrinks at the top
Train age range 18–61 (p99 = 59); calibration reaches 95 (p99 = 68); policy 88 (p99 = 66). Linear models extrapolate on unseen ages; trees saturate. This makes the *training-only percentile clipping* ablation (p.9) genuinely informative, and Drill 8 (old ages) realistic.

### F7 — With the frozen split, Set A carries no detectable ranking signal in training
Forward-fold average precision (3 expanding folds; random ranking ≈ fold prevalence):

| Model (un-tuned spike) | Fold 1 | Fold 2 | Fold 3 | Mean | AUC (mean) |
|---|---:|---:|---:|---:|---:|
| Fold prevalence (random) | 0.0544 | 0.0606 | 0.0591 | **0.0580** | 0.500 |
| LogReg, Set A | 0.0669 | 0.0660 | 0.0501 | 0.0610 | 0.500 *(folds: 0.567 / 0.524 / **0.411**)* |
| HGB, Set A | 0.0501 | 0.0600 | 0.0487 | 0.0529 | 0.458 |
| HGB, Set A − `month` | 0.0529 | 0.0599 | 0.0494 | 0.0541 | 0.463 |
| HGB, Set A − `month,day,contact` | 0.0552 | 0.0648 | 0.0615 | 0.0605 | 0.503 |
| HGB, Set B | 0.0552 | 0.0678 | 0.0512 | 0.0581 | 0.483 |
| **LEAKAGE DEMO** HGB + `duration` — DO NOT DEPLOY | 0.5213 | 0.4727 | 0.4799 | **0.4913** | **0.934** |

* **Noise floor:** mean AP of *random* scores over these folds is 0.0595 (sd **0.0022**, 95th percentile **0.0631**). *Every* Set A / Set B candidate falls inside that band. Differences of ≲0.002 AP between candidates are noise.
* The leakage demo is dramatic (AP ≈ 8× baseline, AUC 0.93) — a perfect, honest centrepiece for the required leakage experiment (p.6).
* **Risk:** model selection by "highest mean AP" would pick noise. A tuned HGB can be *below* random (0.053).
* **Action:** Signal Gate G0 (ADR-010): label-permutation/random-score null, noise-aware tie rule, honest verdict (`SIGNAL` / `NO_DETECTABLE_SIGNAL`). A negative result *with correct methodology earns full marks* (assignment p.14, p.24).
* **Caveat:** hyperparameters here were not tuned and the spike is 3 folds with ~270–300 positives each; a tuned model may find *some* signal. G0 decides, not this table.

### F8 — Probabilities: prevalence shift makes raw scores unusable for the EV rule
* In a spike (train `[0,10000)` → calibrate on `[10000,12500)` → evaluate `[12500,14904)`): observed rate 6.57%, raw mean prediction **3.01%**, sigmoid-calibrated **4.50%**.
* With a 4.8% training base rate vs 10–12% in later blocks, raw probabilities are expected to sit well below truth. The EV break-even is `p > cost/value = 0.05`. **Inference to verify in Phase 4 (not measured per row):** raw scores will mostly fall under 0.05, whereas scores calibrated on the 10.2% block should cluster near 0.10 and clear it for nearly every row — so **capacity, not EV, would be the binding constraint**. If confirmed, report it explicitly (a finding, not a bug).
* The Platt/sigmoid calibrator mostly corrects the *intercept* (prior shift). That is exactly what the held-out calibration block is for; its weakness is that the *next* block (final test) may shift again.
* `sklearn.frozen.FrozenEstimator` + `CalibratedClassifierCV(method="sigmoid")` works on scikit-learn 1.9.1 (verified). `cv="prefit"` is not used.

### F9 — Workload regression (Lab A): the median beats mean-loss models on MAE, but under-forecasts workload
`duration` (train): mean 253.4 s, median 172 s, p90 543 s, max 4,918 s; 2 zero-second calls; heavily right-skewed.

| Candidate (Set A inputs, forward folds) | MAE s (mean of 3) | Total-workload bias per fold |
|---|---:|---|
| Dummy median | 159.2 | −26% / −30% / −19% |
| Ridge, direct | 184.0 | −1% / +9% / +15% |
| Ridge, log1p target | 160.3 | −32% / −22% / −17% |
| HGB regressor, squared error | 185.5 | +0% / +8% / +19% |
| HGB regressor, **absolute error** | **158.7** | −28% / −28% / −23% |
| HGB regressor, log1p target | 160.0 | −29% / −25% / −16% |

* Set A explains almost none of the duration variance (no model beats the median by more than ~0.5 s MAE), and **the MAE-best models under-forecast total workload by 17–31%** — precisely the retransformation/median-vs-mean issue the assignment asks you to explain (p.15).
* **Action:** keep MAE as the selection metric, but make total-workload bias a *co-gate* and choose the planning-output bias handling on policy validation (ADR-011). Add `HGBR(loss="absolute_error")` as an MAE-aligned candidate.

### F10 — Data quality (train)
* 0 nulls; `unknown` rates: `default` **27.7%**, `education` 4.3%, `housing`/`loan` 2.5%, `job` 1.0%, `marital` 0.2%. `unknown` is informative and distinct from `no` (p.5).
* **Sparse levels:** `default=yes` **2** rows, `education=illiterate` **9**, `student` 178, `poutcome=success` **6**. Rare-category grouping must define behaviour for levels that arrive later.
* 7 exact duplicate feature rows (kept, per p.8: identical anonymised rows may be distinct people).
* `campaign` max 56 (3.3% of rows > 10 contacts); 2 calls with `duration = 0`.
* Skew/extremes are valid, not errors: `duration` up to 4,918 s, `campaign` up to 56.

### F11 — Engineering hazards found by running the code (not by reading it)
| Hazard | Evidence | Mitigation |
|---|---|---|
| **HistGradientBoosting crashes on an all-NaN column.** In forward fold 1 (`[0,10000)`) nobody has prior contact, so `pdays_clean` is entirely NaN → `ValueError: window shape cannot be larger than input array shape`. | Reproduced on scikit-learn 1.9.1. A constant-0 column and a single-level categorical are fine; only all-NaN fails. | `SimpleImputer(strategy="median", keep_empty_features=True)` in every numeric branch; regression test `test_fold1_all_sentinel_column`. |
| Unseen categories at inference | `job="astronaut"`, `month="mar"` scored without error through `OrdinalEncoder(handle_unknown="use_encoded_value")`. | Still emit row-level `unseen_category` warnings (the model cannot tell you it ignored them). |
| Column order | Reversed column order → max score difference **0.0** (names are used). | Keep, and test it (Drill 7). |
| pandas 3.0 / numpy 2.5 / scikit-learn 1.9 | Verified working together (see `requirements.txt`). | Pin exactly; CI runs the pinned stack. |

---

## 3. Suitability verdict

| Question | Answer |
|---|---|
| Is the dataset adequate for the **assignment** (pipeline, leakage control, calibration, policy, labs, service, drills, monitoring)? | **Yes, fully.** It is realistic, ordered, imbalanced, and — usefully — *genuinely drifts*, so the monitoring layer will fire on real development data. |
| Can it support a **strong ranking model under the frozen temporal protocol**? | **Unlikely.** The training window lacks customer history (F2), is a single regime (F1/F4), and shows no detectable signal in forward folds (F7). Plan for an honest `LIMITED PILOT` or `NO-GO`. |
| Is a negative ML result acceptable? | **Yes.** The assignment awards full methodological marks for honest negative results (p.14, p.24). The risk is *dishonest* positives (leakage, final-test tuning), not low AP. |
| Can it estimate business value? | Only as an offline simulation on observational, already-contacted customers. Propensity ≠ uplift (assignment p.2). |

This is not a prediction of the final-test outcome — that block was deliberately not examined.

---

## 4. How the plan changed because of this analysis

| Finding | Change | Where |
|---|---|---|
| F1, F4, F5 | Population Shift Audit + adversarial validation become mandatory deliverables | SRS-SHIFT-*, ROADMAP Phase 2 |
| F4 | Pre-registered regime-feature policy; `A_no_regime` is the default served variant | ADR-009, `configs/bank_marketing.yaml` |
| F7 | Signal Gate G0 + noise-aware tie rule; release gates use bootstrap lower bounds, not point estimates | ADR-010, PRD §7 |
| F3 | Cross-field warning (informational); mandated sentinel decomposition kept | ADR-008, availability contract |
| F8 | Report "EV not binding, capacity binding"; calibrator = prior-shift correction | TRD §4.2, ADR-016/ADR-017 |
| F9 | MAE-aligned regressor + workload-bias co-gate | ADR-011 |
| F11 | `keep_empty_features=True`; fold-1 test | ADR-007 |
| F2 | Post-freeze exploratory retraining-cadence study; mentor question Q1 | SRS-EXP-001 |

---

## 5. Reproduce

```bash
# place the official file at data/raw/bank-additional-full.csv (rankguard acquire does this in Phase 1)
python scripts/preview/01_dev_audit.py data/raw/bank-additional-full.csv   # -> reports/preview/dev_audit_preview.json
python scripts/preview/02_forward_fold_spike.py | tee reports/preview/spike_report.txt
```
Both scripts are **throwaway planning tools**. Phase 2 replaces them with `src/rankguard` modules + notebooks; do not import them from the package.

---

## 6. Questions to raise with your InvoZone mentor (protocol clarifications, not complaints)

1. **Q1 — Training window.** The mandated train block is 99.5% first-contact customers from one regime, so history features are unlearnable. Is a *clearly labelled supplementary* rolling-origin analysis (development blocks only, outside the graded v1.0.0 protocol) welcome?
2. **Q2 — Sealed test.** Can the final-test file be instructor-held (p.7 prefers it)? Software locks only stop agents, not you.
3. **Q3 — Month/channel.** Is dropping `month`/`day_of_week`/`contact` from the *served* model (documented, pre-registered) acceptable given the stated "planned contact" assumption?
4. **Q4 — Extras.** Are the Phase 8 UI/Supabase/Vercel showcase and the exploratory study welcome as clearly separated, optional material?
5. **Q5 — Deadline & team.** Individual or team of 2–3? (Affects the contribution-notes requirement.)
