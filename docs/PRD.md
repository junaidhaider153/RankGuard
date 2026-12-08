# Product Requirements Document (PRD) — RankGuard

**Project Name:** RankGuard  
**Flagship Blueprint:** Campaign Intelligence (InvoZone Practical ML Engineering Capstone)  
**Document Version:** 1.1.0 (revised 2026-11-20 after development-data audit) · **Bundle Version:** v1.0.0  
**Status:** Approved for Phase 1 Kickoff — requirements revised by measured evidence (see §1.1)  
**Owner:** Junaid Haider (AI/ML Intern, InvoZone)

---

## 1. Executive Summary & Vision

Most open-source tabular ML repositories stop at notebook accuracy scores, frequently suffering from target leakage, random splits on time-ordered data, uncalibrated probabilities, and zero operational resilience.

**RankGuard** is a CPU-first, open-source **Policy-Aware Tabular ML & Chaos-Testing Engine** designed to bridge the "last mile" between a trained `scikit-learn` estimator and a reliable, capacity-constrained decision service.

RankGuard is architected in two cleanly separated layers:
1. **Layer 1 — Reusable Core Engine (`src/rankguard/`):** A config-driven Python package implementing leakage-safe temporal splits, held-out probability calibration, capacity- and expected-value-constrained batch ranking, workload estimation, 16 standardized ML chaos drills, 3-layer drift monitoring, and atomic versioned artifact bundles.
2. **Layer 2 — Reference Blueprint (`Campaign Intelligence`):** A complete, rubric-verified implementation of the InvoZone bank telemarketing decision-support system built on the UCI Bank Marketing dataset (`bank-additional-full.csv`).

---

### 1.1 What the development-data audit changed (v1.1)

The data was profiled (training block only; final test untouched) before this revision — see `docs/DATASET_ANALYSIS.md`. The headline results:

| Measured fact | Consequence for this PRD |
| :--- | :--- |
| Training block `[0, 24712)` is one regime (May–Nov of the first campaign year, prevalence **4.81%**); later development blocks run **10.2% / 12.0%** | Every metric is reported next to per-block prevalence; Population Shift Audit is mandatory (FR-13). |
| Only **0.5%** of training rows have prior-campaign history (later blocks: 21% / 31%); `poutcome=success` converts at 47.5% in the policy block but has 6 training rows | The most predictive legitimate feature family is unlearnable under the frozen split → expect weak ranking; honest `LIMITED PILOT`/`NO-GO` is a first-class outcome (FR-12). |
| Forward-fold AP of Set A models sits **inside the random-ranking noise band** (null sd 0.0022); the `duration` leakage demo reaches AP 0.49 | Signal Gate G0 + noise-aware selection (FR-12); the leakage lesson is vivid and graded. |
| Calendar/channel features separate train from later blocks with domain-classifier AUC ≈ **1.00** (0.73–0.76 without them) | Pre-registered regime-feature policy; `A_no_regime` served by default (FR-02). |
| Macro indicators have disjoint ranges across blocks | Set B stays an ablation, now with measured justification. |
| `pdays=999` co-occurs with `previous>0` for ≥90% of previously-contacted customers | Keep the mandated sentinel decomposition; add an informational cross-field note; temper Drill 5 expectations. |
| HistGradientBoosting **crashes** on an all-NaN column, which forward fold 1 produces | `keep_empty_features=True` + dedicated regression test (FR-02). |
| MAE-optimal duration models under-forecast total workload by 17–31% | Workload bias becomes a co-gate for the planning output (FR-05). |

### 1.2 What makes RankGuard stand out (beyond the assignment)

1. **Evidence-first release engine.** Gates are pre-registered; the decision (`GO` / `LIMITED PILOT` / `NO-GO`) is computed from block-bootstrap *lower bounds* against a random-ranking null — not from a headline score.
2. **Population Shift Audit with adversarial validation** — quantifies, per block, *how different* the data is and which features carry the difference.
3. **Chaos scorecard.** Sixteen seeded drills run by one command (`rankguard chaos-run`) and rendered as a Markdown resilience scorecard.
4. **Natural drift on real data.** The monitoring layer fires on genuinely drifting development blocks, not only on synthetic corruptions.
5. **Atomic, hash-verified bundles with a tested rollback**, and prediction parity (≤1e-6) across notebook, CLI, API-single and API-batch.
6. **Honest economics.** Policy simulator with cost/capacity sensitivity, explicit "propensity ≠ uplift" limits, and a designed randomized pilot.

## 2. Business Problem & Target Users

### 2.1 The Flagship Business Problem
A retail bank marketing team runs outbound telemarketing campaigns for term-deposit subscriptions. Because call-center agent hours are strictly limited, the bank cannot contact every eligible customer. Before scheduled calls begin, the team requires:
- An honest, pre-call **subscription probability** for each candidate contact.
- A transparent, capacity-constrained **ranked call queue** maximizing expected value within daily call limits.
- A **workload duration estimate** in seconds and total handling minutes to support queue staffing.
- An **operational monitoring & reliability layer** capable of rejecting broken inputs, detecting distribution shift before labels arrive, and safely rolling back degraded models.

### 2.2 Target Personas
- **ML Engineers & Data Scientists (Open-Source Community):** Developers seeking a clean, production-grade reference template for classical tabular ML governance, calibration, decision policies, and chaos testing on CPU hardware.
- **Marketing Operations Managers (Blueprint Stakeholders):** Decision-makers who need ranked outreach lists, explicit trade-off curves (capacity vs. lift vs. workload), and clear Go/No-Go risk transparency.
- **Technical Evaluators / Hiring Reviewers (InvoZone):** Reviewers evaluating end-to-end engineering discipline, methodological honesty, reproducibility, and live incident defense.

---

## 3. Frozen Teaching & Operational Assumptions

These assumptions are frozen prior to model evaluation and encoded declaratively in `configs/policy_default.yaml`:

| Parameter | Frozen Default Setting | Notes / Boundaries |
| :--- | :--- | :--- |
| **Decision Point** | Immediately before a scheduled recorded call | Retrospective approximation; no full historical feature store exists in UCI data. |
| **Positive Label** | `y == "yes"` mapped to `1`; `y == "no"` mapped to `0` | Dataset lacks an explicit outcome maturity timestamp. |
| **Call Capacity Cap** | `<= floor(0.20 * N)` valid records per scored batch | Also report ranking metrics at `10%` and `20%` capacity. For `N < 5`, selects `0` rows (explicitly exposed). |
| **Unit Economics** | Value per observed positive = `100` units; Cost per selected call = `5` units | Invented teaching assumptions; sensitivity tested at costs `{2, 5, 10}` and capacities `{10%, 20%, 30%}`. |
| **Expected Value Rule** | `EV_i = 100 * p_i - 5 > 0` (i.e., `p_i > 0.05`), capped by capacity | Deterministic tie-breaking via `record_id` outside the model. |
| **Workload Constant** | Fixed `+30` seconds handling time per selected call | `handling_minutes = sum(max(predicted_seconds, 0) + 30) / 60`. |
| **Eligible Population** | Historical contacted population from `bank-additional-full.csv` | No consent, do-not-call, customer ID, or eligibility fields are supplied. |

---

## 4. Functional Requirements

### 4.1 Tier 1 — Core MVP (Weeks 1–8 | 100% Capstone Rubric Coverage)

#### FR-01: Verified Data Acquisition & Immutable Temporal Partitioning
- Download official UCI archive (`bank+marketing.zip` -> `bank-additional.zip` -> `bank-additional/bank-additional-full.csv`) with timeout/retry logic and manual-fallback verification.
- Verify exact shape `(41188, 21)`, semicolon delimiter, target values `{"yes", "no"}`, and SHA-256 checksum (`74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`).
- Persist `data_manifest.json` (source URL, UTC download timestamp, archive member, byte size, SHA-256, dependency versions).
- Generate and freeze chronological, non-overlapping `split_manifest.json` prior to any EDA or modeling.

#### FR-02: Feature Governance, Data Quality Audit & Preprocessing
- Maintain explicit `docs/availability_contract.md` defining **Set A** (conservative core, served by default) and **Set B** (timing-dependent lab).
- Execute a quarantined leakage proof (`duration` included) explicitly stamped `LEAKAGE DEMO - DO NOT DEPLOY`.
- Produce `reports/data_quality_report.json`, training-only EDA (minimum 8 purposeful annotated charts), and 5 testable hypotheses in `docs/decision_log.md`.
- Implement a single deterministic, serializable preprocessing `Pipeline` handling `pdays == 999` (`has_prior_contact` flag + missing recency), numeric imputation/scaling, categorical `"unknown"` handling, unseen categories (`handle_unknown="ignore"` + tracking), sparse vs. dense routing for `HistGradientBoosting`, and four documented feature ablations.

**v1.1 additions to FR-02**
- *Regime-feature policy (pre-registered, ADR-009):* run variants `A_full`, `A_no_month`, `A_no_regime`; serve `A_no_regime` unless `A_full` beats it by > 2× the null SD in mean forward-fold AP **and** in ≥ 2 of 3 folds.
- *Robust numeric branch:* `SimpleImputer(median, keep_empty_features=True)` everywhere (all-NaN `pdays_clean` in fold 1); regression test required.
- *Cross-field warnings (never deletions):* four rules including the informational `previous>0 & pdays==999` (measured 124/130 train rows).
- *Row-level `unseen_category` warnings* — the model cannot report that it ignored an unseen level (e.g. `month` values absent from training).

#### FR-03: Fair Model Benchmarking, Imbalance & Bounded Tuning
- Evaluate 6 required classifiers (`DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, and subsampled `KNeighborsClassifier` marked non-comparable) across 3 expanding forward folds.
- Log fold variability, fit/predict wall time, peak memory estimate, capacity/complexity curves, and prefix learning curves.
- Benchmark imbalance methods (`None`, class/sample weighting, fold-isolated `RandomOverSampler`, optional `SMOTENC`).
- Tune top-2 shortlisted candidates within a strict budget (`<= 72` total fits) optimizing mean forward-fold **Average Precision (AP)**, logging every run (including an intentional failure test) to `reports/experiments.csv`.

**v1.1 additions to FR-03**
- *Noise-aware selection (ADR-010):* candidates within 1× null SD of the best mean AP are *tied*; prefer the simpler / faster / better-calibrated one. Report paired per-fold differences, not just means.
- Document that KNN subsample results are non-comparable and that forest OOB is optional and optimistic for ordered data.

#### FR-04: Held-Out Probability Calibration & Decision Policy Engine
- Fit a post-hoc sigmoid calibrator strictly on the Calibration block `[24712, 28831)` wrapping the frozen training-fitted classifier (`FrozenEstimator` or version-verified equivalent).
- Compare raw vs. calibrated outputs on Policy Validation `[28831, 32950)` using Brier score, log loss, and reliability diagrams with bin counts.
- Implement fixed threshold, capacity-only (`floor(0.20 * N)`), and expected-value + capacity (`EV_i > 0` capped at `20%`) policies with sensitivity sweeps (`cost in {2, 5, 10}`, `capacity in {10%, 20%, 30%}`).
- Output a ranked queue CSV (`record_id`, `probability`, `rank`, `selected`, `policy_version`, `predicted_duration`) and compare against random-selection and call-none baselines.

**v1.1 additions to FR-04**
- Report which constraint binds (`EV_i > 0` vs capacity) and the share of rows above the EV break-even probability `cost/value = 0.05`.
- Treat the sigmoid calibrator explicitly as a *prior-shift correction* (training 4.8% → calibration 10.2%) and discuss why it may fail on the next block.

#### FR-05: Required Lab A — Call Workload Regression
- Forecast `duration` (seconds) using Set A pre-call features only (never `y`), using identical canonical splits (Calibration unused; Policy Validation for selection).
- Compare `DummyRegressor(strategy="median")`, `Ridge`, and `HistGradientBoostingRegressor`, plus direct vs. `TransformedTargetRegressor(log1p)`.
- Optimize primary metric **MAE (seconds)**; report RMSE, R-squared, MedAE, residual/heteroscedasticity plots, and document retransformation bias (`exp(log_hat) - 1` underpredicting conditional mean total workload).

**v1.1 additions to FR-05**
- Add `HistGradientBoostingRegressor(loss="absolute_error")` (MAE-aligned) beside the required candidates.
- *Co-gate:* report total-workload bias for every candidate; choose the bias-handling option (`none` / scale factor / Duan smearing) for the planning output on policy validation (ADR-011).

#### FR-06: Required Lab B — Unsupervised Structure & Anomaly Detection
- **Segmentation:** `MiniBatchKMeans` (`k = 2..6`) on training-only Set A customer/history features (excluding `y`, `duration`, `record_id`, `contact`, `month`, `day_of_week`); silhouette on fixed sample `<= 3,000` rows; stability check across 3 seeds for shortlisted `k`.
- **Dimensionality Reduction:** `PCA` (dense standardized) or `TruncatedSVD` (sparse one-hot), explained variance, 2-component plot, and supervised ablation (AP, runtime, memory).
- **Anomaly Detection:** `IsolationForest` on training inputs (without `y`/`duration`), threshold tuned on development data only, evaluated on synthetic injected corruptions; emit non-blocking warnings for unusual valid rows (never equate anomaly with fraud or delete held-out rows).

**v1.1 additions to FR-06**
- Disclose that in the training block history features are ≈ constant, so segments are driven by age/job/education/marital; do not present clusters as personas.

#### FR-07: Production Service, CLI & Atomic Artifact Bundles
- Package reusable Python library (`src/rankguard/`), FastAPI service (`GET /health`, `POST /predict`, `POST /predict-batch` max 1,000 rows), and CLI CSV batch scorer (writing predictions + separate validation-errors file with zero silent row loss).
- Persist all artifacts together in versioned bundles (`artifacts/vX.Y.Z/`) verified by SHA-256 checksums on startup; fail readiness (`503`) on missing/corrupt artifacts.
- Guarantee prediction parity within `1e-6` across notebook, CLI, FastAPI single/batch, and reloaded artifacts.

#### FR-08: Chaos Engineering (16 Failure Drills), Monitoring & Rollback
- Execute and document all 16 seeded failure drills (Drills 1–8: dirty inputs; Drills 9–16: modeling/runtime faults) on copies of development data, including at least one attempted fix that did not help and 2 detailed postmortems.
- Implement 3-layer batch monitoring replaying 1,000-row simulated batches against frozen training references:
  - Layer 1 (Inputs): schema failures, null/unknown/unseen rates, **PSI** (numeric), **TVD/JSD** (categorical), anomaly rates.
  - Layer 2 (Outputs): score histogram, threshold-positive rate, selected fraction, predicted workload, latency, error rate.
  - Layer 3 (Delayed Outcomes): cohort join via `prediction_id`/`record_id` + version + timestamp to compute delayed AP, calibration, lift, value, and regression MAE.
- Implement alert rules and execute a verified rollback drill to a prior versioned bundle.

#### FR-09: Freeze Governance, Single-Touch Final Test & Handover Artifacts
- Commit `freeze_manifest.json` locking data/split/artifact hashes, policy, labs, library versions, and Go/No-Go gates before opening `[32950, 41188)`.
- Evaluate `[32950, 41188)` once with descriptive 95% moving-block bootstrap CIs (block length `200`, `200` resamples), slice audits (`<100` rows or `<20` positives flagged as weak evidence), permutation importance vs. native importance, and proxy review.
- Deliver Model Card, Decision Log (`>= 12` entries), Retraining & Rollback Runbook, Final Report (8–12 pages), Release Decision (`GO`, `LIMITED PILOT`, or `NO-GO`), clean Colab CPU reproduction proof, and 10-minute live defense demo.

---

#### FR-12: Signal Gate & Release Decision Engine (Tier 1 — small, high value)
- `signal.py`: compute the null distribution of mean forward-fold AP for random rankings (300 draws, fixed seed); emit per-candidate verdict `SIGNAL` / `NO_DETECTABLE_SIGNAL` (observed mean AP > null 95th percentile) and the tie set used by ADR-010.
- `release.py`: evaluate the pre-registered gates (§7) from `final_metrics.json` and write `reports/release_decision.json` + a plain-language paragraph. It may only run after `freeze_manifest.json` exists, and it must be impossible to re-run with different gates (gates are hashed into the freeze manifest).
- If the verdict is `NO_DETECTABLE_SIGNAL`: freeze the simplest tied candidate, label ranking claims "unsupported", and complete every other deliverable.

#### FR-13: Population Shift Audit (Tier 1 — Phase 2)
- Per-window and per-block table: prevalence, history share, channel mix, month vocabulary coverage, age/macro ranges, `unknown` rates.
- Adversarial validation between development blocks (5-fold domain classifier AUC, with and without regime features; control = random halves of train).
- Output feeds monitoring references and the model card. **Development blocks only — never the final test.**

#### FR-14: Post-Freeze Exploratory Study (Tier 1X — optional, clearly non-graded)
- "Retraining cadence" study on development blocks: how performance and calibration respond to rolling or recent-window refits. It **must not** alter any v1.0.0 artifact, and it is presented only as the motivation for a `v2.0.0` proposal with a new future holdout (assignment p.7, p.14).

### 4.2 Tier 2 — Open-Source & Cloud Showcase Extensions (Phase 8 | Post-Rubric)

#### FR-10: Interactive Next.js Dashboard (`web/`) on Vercel + Supabase
- Zero-auth, read-only/interactive explorer reusing clean shell primitives (`AppShell`, `Sidebar`, `TopBar`, `Tabs`, `Card`, `Badge`, `Toast`) talking exclusively to FastAPI (`/api/*`).
- **Policy Simulator View:** Adjust capacity (`5%–40%`), positive value, and call cost sliders to inspect live queue rankings, lift, expected value, and handling minutes.
- **Chaos Console View:** Trigger seeded failure drills interactively and inspect row-level Pydantic contract rejection payloads.
- **Drift & Rollback View:** Replay 1,000-row batches persisted in Supabase Postgres, visualize PSI/JSD gauges, and execute version rollbacks across stateless serverless requests.

#### FR-11: Open-Source Developer Experience
- Config-driven engine supporting custom tabular CSVs via YAML contracts.
- `rankguard chaos-run` CLI emitting a Markdown resilience scorecard.
- GitHub Actions CI (`ruff`, `mypy`, `pytest`), `Makefile`, optional slim `Dockerfile`, `CONTRIBUTING.md`, MIT license + CC BY 4.0 data attribution.

---

## 5. Non-Functional Requirements

| Category | Requirement |
| :--- | :--- |
| **Runtime** | Python **3.12** (verified; Vercel's Python runtime offers 3.12–3.14, not 3.11); exact pins in `requirements.txt`; pandas 3 / numpy 2 / scikit-learn 1.9. |
| **Compute & Memory** | Runs 100% on CPU (Google Colab CPU or standard laptop); peak RAM `< 8 GB`; `n_jobs <= 2`. |
| **Reproducibility** | Clean Colab CPU runtime reproduces probabilities within `1e-6` using pinned dependencies and fixed seeds. |
| **Zero-Secret Default** | Local/Colab execution requires zero environment secrets, zero paid APIs, and zero cloud accounts (`STORAGE_BACKEND=local`). |
| **Inference Safety** | Strict input contract enforcement; zero PII/raw payload logging; trusted hash-verified artifact loading only. |
| **Serverless Bundle Limit** | Vercel's Python limit is 500 MB uncompressed. The lean serving stack measured **≈377 MB** installed, leaving ≈120 MB headroom — re-measure the real bundle; never add `supabase-py`, plotting libs or `imbalanced-learn` to the serving path. |
| **Latency Benchmarking** | Measure warm-up model-only and end-to-end median/p95 latency for batch sizes `1`, `100`, and `1,000` (no fabricated SLA). |

---

## 6. Explicit Scope Limits & Causal Disclaimers

1. **Propensity != Causal Uplift:** Observational records only reflect contacted customers. Predicted subscription probability does not measure incremental treatment effect of making a call. Offline profit and workload calculations are simulations, not proven incremental revenue. A randomized control pilot is required before claiming causal gain.
2. **No Customer Independence Guarantee:** Lack of customer IDs and exact calendar timestamps prevents proving customer independence across splits or exact label-maturity embargoes.
3. **Not Production Banking Compliance:** Deep learning, NLP, RL, GDPR/fair-lending legal certification, and core banking CRM integration are explicitly out of scope.

---

## 7. Release Gate Criteria (pre-registered; hashed into `freeze_manifest.json` before `[32950, 41188)` is opened)

Point estimates are not enough on 8,238 rows with ~10% positives. Gates use the descriptive 95% moving-block bootstrap (block 200, 200 resamples) and a random-selection baseline computed at the **test** prevalence.

| Decision | Criteria on Final Test `[32950, 41188)` |
| :--- | :--- |
| **GO** | AP lower 95% bound > random-selection AP; lift@20% lower bound > 1.0; offline value@20% > 0 under the frozen policy; relative Brier deterioration vs policy-validation ≤ 0.25 (default tolerance); zero hard operational/parity failures. |
| **LIMITED PILOT** | lift@20% lower bound > 1.0, **but** the value gate or the calibration/prevalence tolerance fails (requires shadow scoring + recalibration on recent data and a randomized pilot before any business claim). |
| **NO-GO** | Anything else — including `NO_DETECTABLE_SIGNAL` on training forward folds that is not rescued on the frozen policy/test, negative offline value, severe unmitigated slice failures, or parity/readiness failures. |

Tolerances may be adjusted by the owner **before** freeze and never after. A `NO-GO` produced by correct methodology is a successful deliverable.

---

## 8. Prioritised Enhancement Backlog (scope control)

| # | Enhancement | Value | Effort | Decision |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Signal Gate + release engine (FR-12) | High — turns an honest negative into a defensible conclusion | Low | **In scope (Tier 1)** |
| 2 | Population Shift Audit (FR-13) | High — explains *why* results look as they do | Low–Med | **In scope (Tier 1)** |
| 3 | `rankguard chaos-run` scorecard | High — makes the 16 drills one command | Med | **In scope (Tier 1)** |
| 4 | Human-review fallback for unsupported/uncertain rows (assignment stretch) | Med | Med | Stretch, after Phase 7 |
| 5 | Randomized-pilot design doc (assignment stretch) | Med — answers "propensity ≠ uplift" | Low | Stretch, doc only |
| 6 | Post-freeze retraining-cadence study (FR-14) | Med — motivates v2 | Med | Optional, labelled exploratory |
| 7 | Next.js dashboard + Supabase + Vercel (FR-10) | Med (portfolio) / 0 (rubric) | High | Phase 8, only after Phases 1–7 are green |
| 8 | SHAP, MLflow, Streamlit, Docker | Low–Med | Med | Optional; CSV/JSON log + permutation importance already satisfy the rubric |
| — | Deep learning, AutoML, GPU libraries, real banking compliance | — | — | **Out of scope** (assignment p.1; adds complexity without adding evidence) |

---

## Implementation Reconciliation Addendum (`v1.0.2` / Post-Sweep `P0–P2`)

> Preserves historical `v1.3` product scope verbatim while recording implemented `v1.0.2` updates:

- **Active Freeze Candidate (`v1.0.2`):** `v1.0.0` (`2026-11-30`) was succeeded by measurement-only re-freezes `v1.0.1` (`ADR-019`, `2,000` MBB resamples) and **`v1.0.2`** (`ADR-020` / `D-5`), keeping all `9/9` trained model, calibrator, schema, policy, and lab binaries byte-identical while updating release gates to `1,000`-row chunked `lift@20%` (`G-2`), chunked value uplift over random (`G-1`), `Brier Skill Score > 0` (`G-3`), non-random heuristic comparators (`G-4`), and pre-committed `D-6` conditional outcome templates. `v0.9.0` is locked as `drill_only` (`D-7`).
- **Experiments & Provenance (`P1-11`):** `reports/experiments.csv` carries `21` columns (`provenance` added) with `55` deduplicated baseline rows from commit `086f699` tagged `provenance=retroactive` (`64 -> 55` duplicate Phase 3 removal in `14c4583`) and new live runs tagged `provenance=live_git`; external `v1.3` archive digest `a320a3f4…ab22` anchors pre-registration (`PROVENANCE.md`).
- **Operational Scope & Phase 8 Separation:** Implemented **`22/22`** chaos drills (`D01–D22`, `P2-6`), `https://`-only alert webhooks (`P2-1`), SHA-256-pinned `monitoring_reference_stats.json` (`P2-2`), explicit `rankguard[train]` `ImportError` guards for lean serving (`P2-3`), and verified cross-OS CI/handover (`make handover` including `.github/`). `deploy/vercel/` remains an unverified Phase 8 draft (`ADR-013`).
