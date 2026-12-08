# Software Requirements Specification (SRS) — RankGuard

**Version:** 1.0 · **Date:** 2026-11-20 · **Owner:** Junaid Haider · **Companions:** `PRD.md` (why/what), `TRD.md` (math, contracts), `TDD.md` (design), `DATASET_ANALYSIS.md` (evidence)

Priority: **M** = mandatory for the InvoZone rubric · **E** = enhancement · **X** = exploratory/optional.
Verification: **T** automated test · **I** inspection of an artifact · **D** demo in the live defense · **A** analysis in a report.
Wording: "shall" = binding. Numeric values come from `configs/*.yaml`; this document never overrides them.

---

## 1. Purpose, scope, definitions

RankGuard is a CPU-only decision-support system for a bank telemarketing team. For a batch of candidate contacts it returns a pre-call subscription probability, a capacity-constrained call queue under a versioned policy, and a workload estimate; it also detects broken inputs and drift, and it can roll back to a prior model version.

**Out of scope:** deep learning/NLP/RL, GPU use, consent/do-not-call/eligibility logic, banking compliance, causal uplift claims.

| Term | Meaning |
| :--- | :--- |
| Partition | One of `train`, `calibration`, `policy_validation`, `final_test` (half-open row ranges in `split_manifest.json`) |
| Sealed block | `final_test`, inaccessible before `freeze_manifest.json` |
| Set A / Set B | Conservative served features / timing-dependent ablation features (availability contract) |
| Variant | `A_full`, `A_no_month`, `A_no_regime` |
| Bundle | Versioned directory of artifacts + manifest + checksums |
| G0 | Signal Gate: random-score null for forward-fold AP |
| Valid row | A scoring row that passes the contract gate |

---

## 2. Functional requirements

### 2.1 Data & splits (DATA)
| ID | Requirement | P | V |
| :--- | :--- | :-: | :-: |
| DATA-001 | The system shall download the official UCI archive (outer → inner zip → member) with a 60 s timeout, 3 retries with backoff, and a readable error when unavailable. | M | T/D |
| DATA-002 | The system shall accept a manually supplied CSV and apply identical validation. | M | T |
| DATA-003 | The system shall verify shape (41,188 × 21), delimiter, label set `{yes,no}` and SHA-256 `74adfc57…afb4d8`, and fail loudly on mismatch. | M | T |
| DATA-004 | The system shall write `data_manifest.json` (URL, UTC timestamp, member, bytes, SHA-256, rows, columns, library versions). | M | I |
| DATA-005 | The system shall insert `record_id = 0..41187` as metadata only. | M | T |
| DATA-006 | After verification the system shall write development rows `[0,32950)` and sealed rows `[32950,41188)` to separate files and expose only the development frame to loaders. | E | T |
| SPLIT-001 | The system shall generate and hash an immutable `split_manifest.json` for the four partitions and three expanding forward folds. | M | T |
| SPLIT-002 | Partition row IDs shall be disjoint, ordered, and their union shall equal `0..41187`. | M | T |
| SPLIT-003 | `load_final_test()` shall raise `FinalTestLockError` unless a valid `freeze_manifest.json` exists and `allow_final_test=True`. | M | T |
| SPLIT-004 | The system shall never shuffle, stratify the final test, or sort by month name before partitioning. | M | T |

### 2.2 Audit, shift, features (FEAT)
| ID | Requirement | P | V |
| :--- | :--- | :-: | :-: |
| FEAT-001 | The system shall produce `data_quality_report.json` (types, nulls, unknown rates, ranges, constants, category frequencies, duplicates, cross-field warnings). | M | I |
| FEAT-002 | The system shall produce ≥ 8 captioned training-only charts and a decision log with ≥ 5 testable hypotheses. | M | I |
| FEAT-003 | The system shall split `pdays` into `has_prior_contact` and `pdays_clean` (999 → NaN); 999 shall never be used as elapsed days. | M | T |
| FEAT-004 | Numeric imputation shall use `SimpleImputer(median, keep_empty_features=True)`; fitting HGB and LogReg pipelines on `[0,10000)` shall succeed. | M | T |
| FEAT-005 | One serialisable raw-input → prediction pipeline shall be the only preprocessing path for notebooks, CLI and API. | M | T |
| FEAT-006 | The system shall reject `duration`, `y`, `record_id`-as-feature and `campaign` in Set A inputs (forbidden-column test). | M | T |
| FEAT-007 | The system shall run the four ablations (log1p, clipping, rare grouping, feature-family incl. Set A vs B) and the three regime variants, logging each. | M | I |
| FEAT-008 | Cross-field rules shall produce warnings, never deletions. | M | T |
| FEAT-009 | Unseen categories shall be encoded without failure and shall emit row-level `unseen_category` warnings and a batch unseen-rate. | M | T |
| FEAT-010 | A quarantined model with `duration` shall be trained and every output labelled `LEAKAGE DEMO - DO NOT DEPLOY`. | M | I |
| SHIFT-001 | The system shall emit a per-window/per-block table (prevalence, history share, channel mix, month coverage, age/macro ranges, unknown rates). | E | I |
| SHIFT-002 | The system shall compute adversarial-validation AUC between development blocks with and without regime features, including a random-halves control. | E | I |
| SHIFT-003 | Shift tooling shall refuse any frame containing `record_id ≥ 32950`. | E | T |

### 2.3 Modelling & signal (MODEL)
| ID | Requirement | P | V |
| :--- | :--- | :-: | :-: |
| MODEL-001 | The system shall evaluate Dummy, LogReg, Tree, RandomForest (≤ 300 trees, ≤ 2 workers), HGB (≤ 200 iters) and KNN (≤ 8,000/2,000 rows, marked non-comparable) on the three forward folds with identical preprocessing. | M | I |
| MODEL-002 | Every run shall be logged with the experiment-record columns (TRD §4.1), including failures with `status="failed"`. | M | T |
| MODEL-003 | The runner shall resume from `run_id` only when data, split, config and code hashes match. | M | T |
| MODEL-004 | The system shall produce a capacity (depth/regularisation) curve and a prefix learning curve, with the stated confounding of data volume and period. | M | I |
| MODEL-005 | The system shall compare no balancing, class weights, and pipeline-isolated `RandomOverSampler`; validation prevalence shall be untouched. | M | T |
| MODEL-006 | Tuning shall be bounded: ≤ 2 candidates × ≤ 12 configs × 3 folds = ≤ 72 fits; per-fit timeout; timeouts logged. | M | T |
| MODEL-007 | Primary selection metric shall be `average_precision_score` (mean forward-fold AP). | M | T |
| SIG-001 | The system shall compute a random-score null of mean forward-fold AP (300 draws, fixed seed) and a verdict per candidate. | E | T |
| SIG-002 | Candidates within 1 null-SD of the best shall be tied; the tie-break shall prefer simpler/faster/better-calibrated and be written to the decision log. | E | I |
| SIG-003 | On `NO_DETECTABLE_SIGNAL` the system shall freeze the simplest tied candidate and label ranking claims "unsupported". | E | A |

### 2.4 Calibration & policy (CAL / POL)
| ID | Requirement | P | V |
| :--- | :--- | :-: | :-: |
| CAL-001 | The base pipeline shall be fitted on `train` only and wrapped in `FrozenEstimator`. | M | T |
| CAL-002 | A sigmoid calibrator shall be fitted only on the calibration block; the base model shall not be refit. | M | T |
| CAL-003 | Raw vs calibrated output shall be compared on policy validation by Brier, log-loss and a reliability diagram with bin counts. | M | I |
| CAL-004 | The report shall state mean prediction vs observed rate per block and discuss prior-shift correction. | E | A |
| POL-001 | The system shall implement fixed-threshold, capacity-only and EV+capacity policies. | M | T |
| POL-002 | Capacity shall equal `floor(fraction × N_valid)`; for N < 5 it selects none and exposes a `small_batch_floor_zero` warning. | M | T |
| POL-003 | Ties shall break by ascending `record_id`, outside the model. | M | T |
| POL-004 | Metrics shall use the TRD formulas; undefined ratios shall be `null`/N/A. The 5-row hand-check (K=2, TP=1, precision 0.5, recall 0.5, lift 1.25, value 90) shall pass. | M | T |
| POL-005 | The system shall report random-selection and call-none baselines, and sensitivity over costs {2,5,10} × capacities {10%,20%,30%}. | M | I |
| POL-006 | The system shall report which constraint binds (EV vs capacity) and the share of rows above the EV break-even probability. | E | A |
| POL-007 | The queue CSV shall contain `record_id, probability, rank, selected, policy_version, predicted_duration` and distinguish threshold-positive from capacity-selected. | M | I |

### 2.5 Regression & unsupervised labs (REG / UNS)
| ID | Requirement | P | V |
| :--- | :--- | :-: | :-: |
| REG-001 | Duration shall be modelled from Set A inputs only (never `y`), on canonical partitions, calibration block unused. | M | T |
| REG-002 | Candidates: median dummy, Ridge, HGBR, plus log1p-target variants and absolute-error HGBR; primary metric MAE seconds; also RMSE, R², MedAE. | M | I |
| REG-003 | Negative predictions shall be clipped to 0 before freeze and the effect reported. | M | T |
| REG-004 | The system shall report total-workload bias for every candidate and choose the planning bias handling on policy validation. | E | A |
| REG-005 | Handling minutes shall equal `sum(max(pred,0)+30)/60`. | M | T |
| UNS-001 | MiniBatchKMeans k=2–6 on training-fitted Set A customer/history features; silhouette on ≤ 3,000 rows; 3-seed stability; `y` shall not choose k. | M | I |
| UNS-002 | PCA or TruncatedSVD fitted on training; explained variance, 2-D plot, and one supervised ablation (AP, runtime, memory). | M | I |
| UNS-003 | IsolationForest on training inputs without `y`/`duration`; evaluation on seeded corruptions; anomalies shall warn, never delete or block. | M | T |

### 2.6 Service (SVC)
| ID | Requirement | P | V |
| :--- | :--- | :-: | :-: |
| SVC-001 | `GET /health` shall return 200 with versions and `bundle_sha256_verified` when ready, and 503 on missing/corrupt artifacts. | M | T/D |
| SVC-002 | `POST /predict` shall return probability, threshold-positive, predicted duration, warnings and versions, and no `selected` flag. | M | T |
| SVC-003 | `POST /predict-batch` shall accept ≤ 1,000 rows, validate rows independently, preserve valid-row order, and compute capacity over valid rows only. | M | T |
| SVC-004 | Invalid rows shall return structured errors (`row_index, record_id, field, code, message`) and shall never become negative predictions or vanish. | M | T |
| SVC-005 | An all-invalid batch shall return 200 with `valid_count=0, selected_count=0`; duplicate `record_id` in a batch shall be rejected. | M | T |
| SVC-006 | Unexpected extra fields shall be rejected (strict mode) with `unexpected_field`. | M | T |
| SVC-007 | The CLI `score-batch` shall write predictions and a separate validation-errors file with zero silent row loss. | M | T |
| SVC-008 | Notebook, CLI, API-single and API-batch probabilities shall agree within 1e-6; reordered columns shall give identical output. | M | T |
| SVC-009 | The service shall load only hash-verified artifacts; a corrupt artifact shall make readiness fail with a readable reason. | M | T |
| SVC-010 | Model-only and end-to-end latency (median/p95) shall be benchmarked for batch sizes 1, 100, 1,000 after warm-up. | M | I |
| SVC-011 | At load, the installed Python minor, scikit-learn, numpy, pandas, scipy and joblib versions shall be compared with `freeze_manifest.json`; a scikit-learn/numpy/pandas mismatch shall make readiness fail with a readable reason (configurable via `bundle.verify_runtime_versions`). | E | T |

### 2.7 Reliability, monitoring, governance (OPS / GOV)
| ID | Requirement | P | V |
| :--- | :--- | :-: | :-: |
| OPS-001 | The system shall implement the 16 failure drills as seeded, reproducible scripts with an incident log (template columns per assignment p.19) and 2 postmortems. | M | I/D |
| OPS-002 | At least one attempted fix shall be recorded that did not help. | M | I |
| OPS-003 | Monitoring shall cover inputs (schema, null/unknown/unseen, quantiles, anomaly rate), outputs (score histogram, selected fraction, workload, latency, errors, versions) and delayed outcomes (AP, calibration, lift, value, MAE). | M | T |
| OPS-004 | PSI (training-quantile bins, smoothing) and TVD or JSD (explicit unknown/unseen buckets) shall be implemented with the formulas recorded. | M | T |
| OPS-005 | Alert rules shall follow the configured defaults and be validated on replay; drift alone shall never trigger automatic retraining. | M | T |
| OPS-006 | Calibration/policy blocks shall be replayed as 1,000-row batches to show natural drift. | E | D |
| OPS-007 | A rollback to a prior bundle shall be tested and visible in `/health`. | M | T/D |
| OPS-008 | `rankguard chaos-run` shall execute all drills and write a Markdown scorecard. | E | T |
| GOV-001 | A freeze manifest (data/split hashes, artifact hashes, policy, labs, library versions, metrics, gates) shall be committed before the test opens. | M | I |
| GOV-002 | The final test shall be evaluated once; first access and every later access shall be recorded. | M | I |
| GOV-003 | Reporting shall include the full metric suite, baselines, slices (weak-evidence flags < 100 rows or < 20 positives), permutation importance vs native importance, proxy review, and the moving-block bootstrap CI (block 200, 200 resamples) with assumptions. | M | I |
| GOV-004 | `release.py` shall compute GO / LIMITED PILOT / NO-GO from the pre-registered gates and refuse to run before freeze. | E | T |
| GOV-005 | The handover shall include model card, ≥ 12 decision-log entries, runbook, 8–12-page report and the artifacts (binaries inside the submission ZIP), built by the cross-platform `scripts/make_handover.py` (also exposed as `make handover` and, in Phase 1, `rankguard handover`). | M | I |

### 2.8 Optional (UI / EXP)
| ID | Requirement | P | V |
| :--- | :--- | :-: | :-: |
| UI-001 | A read-only Next.js dashboard shall talk only to the FastAPI service (policy simulator, chaos console, drift/rollback view). | X | D |
| UI-002 | Cloud mode shall store rollback state and telemetry in Supabase, never on local disk. | X | T |
| EXP-001 | A post-freeze retraining-cadence study on development blocks shall be labelled exploratory and shall not modify any v1.0.0 artifact. | X | A |

---

## 3. Non-functional requirements

| ID | Requirement | V |
| :--- | :--- | :-: |
| NFR-001 | CPU only; `n_jobs ≤ 2`; no nested parallelism; peak RAM target < 8 GB (measured, reported). | I |
| NFR-002 | No API keys, paid services or GPU for any rubric deliverable (`STORAGE_BACKEND=local`). | T |
| NFR-003 | A fresh Colab CPU runtime reproduces probabilities within 1e-6 under the pinned stack. | D |
| NFR-004 | `ruff check`, `ruff format --check`, `mypy --strict src`, and the fast `pytest` suite shall pass on every change to `src/`. | T |
| NFR-005 | No raw payload logging; no PII fields exist in the data and none shall be invented. | I |
| NFR-006 | Only trusted joblib artifacts are loaded, after checksum verification. | T |
| NFR-007 | Another trainee shall be able to run the handover from the README alone. | D |
| NFR-008 | `python scripts/check_consistency.py` shall pass in CI: Python/pin agreement, partition and fold bounds in configs vs `AGENTS.md`, tuning arithmetic, notebook families, no whole-file label totals, contiguous ADR numbers. | T |

---

## 4. External interfaces
- **Data:** UCI HTTPS archive; local CSV fallback.
- **HTTP:** FastAPI JSON (`/health`, `/predict`, `/predict-batch`, optional `/bundles/*`).
- **CLI:** `rankguard acquire | score-batch | monitor | chaos-run | rollback`.
- **Storage:** `TelemetryStore` protocol (SQLite default, Supabase optional).

## 5. Constraints and assumptions
Assignment constants (20% capacity, 100/5 economics, 30 s handling) are invented teaching assumptions. The file has no customer ID, full timestamp or label-maturity date, so customer independence and exact embargoes cannot be proven. Propensity is not uplift.

---

## 6. Traceability — rubric → requirements → evidence

| Rubric area (marks) | Requirements | Primary evidence path | Phase |
| :--- | :--- | :--- | :-: |
| Problem & provenance (6) | DATA-001..005 | `data_manifest.json`, `docs/availability_contract.md`, `docs/PRD.md` | 1 |
| Audit & EDA (8) | FEAT-001, FEAT-002, SHIFT-001/002 | `reports/data_quality_report.json`, charts, decision log | 2 |
| Leakage & validation (12) | SPLIT-001..004, FEAT-006, FEAT-010, GOV-001/002 | `split_manifest.json`, leakage report, freeze manifest | 1–2, 7 |
| Pipelines & features (10) | FEAT-003..009, SVC-008 | `src/rankguard/features.py`, ablation records | 2 |
| Models & tuning (12) | MODEL-001..007, SIG-001..003 | `reports/experiments.csv`, curves, comparison table | 3–4 |
| Probabilities & policy (10) | CAL-001..004, POL-001..007 | `policy.json`, reliability plot, capacity/value table | 4 |
| Regression lab (6) | REG-001..005 | regression artifact + residual report | 5 |
| Unsupervised lab (6) | UNS-001..003 | cluster/SVD/anomaly reports | 5 |
| Engineering & tests (10) | SVC-001..010, NFR-004/006 | CLI/API, pytest, benchmark table | 6 |
| Incidents & monitoring (10) | OPS-001..008 | incident log, monitoring report, rollback drill | 6–7 |
| Interpretation & handover (10) | GOV-003..005 | model card, report, decision log, live defense | 7 |

---

## Implementation Reconciliation Addendum (`v1.0.2` / Post-Sweep `P0–P2`)

> Normative `v1.3` requirement definitions and all `87` SRS ID table rows above are preserved verbatim as pre-registration evidence (`PROVENANCE.md`). Post-freeze hardening and gap-sweep reconciliations map directly to those IDs as follows:

- **Bundle & Freeze State (`GOV-001`, `GOV-002`, `GOV-004`):** Active candidate freeze is **`v1.0.2`** (`ADR-020`; `2,000`-resample MBB and chunked `G-1..G-4` gates over unchanged `9/9` `v1.0.0` binaries); `v0.9.0` is classified `drill_only` (`D-7`). Sealed `[32950, 41188)` access requires committed `final_test_authorization.json` plus dual single-touch lock receipts (`P1-5`). Provenance rests on the external `v1.3` planning kit (`a320a3f4…ab22`) and unchanged `ADR-009`/`ADR-010`, as Phases 1–6 / Stage 7A predated `.git` init at `086f699`.
- **Chaos & Hardening (`OPS-001`, `OPS-008`):** Chaos suite (`src/rankguard/chaos.py`) grew from `16` (`D01–D16`) to **`22`** seeded drills (`D01–D22`), adding `D17–D22` (`rate_limit_starvation`, `fail_open_release_inputs`, `toctou_bundle_swap`, `lock_file_deletion`, `wrong_default_bundle`, `install_no_git`), backed by SHA-256-verified `reports/chaos_scorecard.json`.
- **Security, Telemetry & Packaging (`OPS-005`, `SVC-011`, `NFR-001`, `NFR-003`, `NFR-006`):** Single-read `BytesIO` artifact hashing precedes `joblib.load`; `reports/monitoring_reference_stats.json` is SHA-256 pinned in `configs/trusted_bundles.json` (`P2-2`); `BundleManager.reference_stats` is read-only; alert webhooks reject non-`https://` schemes (`P2-1`); `POST /bundles/activate` authenticates prior to per-IP failure rate limiting (`P0-6`); `requirements-serve.txt` (`317.37 MB` measured) excludes `typer`/`pyarrow`, which emit explicit `rankguard[train]` `ImportError` diagnostics when absent (`P2-3`).
- **Traceability & Deferred Scope (`NFR-007`, `EXP-001`):** Automated `@pytest.mark.req` + waiver coverage (`87/87`) is maintained in `docs/traceability_matrix.md`; `EXP-001` and optional Phase 8 (`deploy/vercel/`) remain deferred without altering `v1.0.0`–`v1.0.2`.
