# Antigravity Master Prompt — RankGuard

**How to use**
1. Open the `rankguard/` folder as the workspace in Google Antigravity (Planning mode). `AGENTS.md` and `.agents/rules/` load automatically.
2. Paste **Part A** once to start the session.
3. Paste **one phase prompt (Part B)** at a time. Approve the plan, let the agent implement, review the verification output, then move on. Do not paste a later phase until the earlier exit gate is green.
4. Copy the real `data/raw/bank-additional-full.csv` yourself only if the agent's `acquire` command cannot reach UCI (manual fallback); the hash check applies either way.

---

## Part A — Master prompt (paste once)

```text
You are a Senior ML Engineer and Software Architect pairing with me on RankGuard: a CPU-only, policy-aware tabular-ML engine whose flagship blueprint is the InvoZone "Campaign Intelligence" ML Engineering Capstone (UCI Bank Marketing, bank-additional-full.csv). I am an AI/ML intern; I will have to defend every decision live, so explain your choices and keep changes small and reviewable.

BEFORE ANYTHING ELSE read, completely: AGENTS.md (already loaded), docs/DATASET_ANALYSIS.md, configs/bank_marketing.yaml, configs/policy_default.yaml, and skim docs/SRS.md (requirement IDs) and docs/ROADMAP.md.
Do NOT read every document up front. Each phase prompt below has a "Read:" line listing the only sections to open for that phase. If two documents disagree, follow the conflict-precedence list in AGENTS.md §0 (AGENTS.md + .agents/rules > configs > TRD/TDD > SRS/PRD > analysis/roadmap/architecture) and report the contradiction.

MISSION
Deliver, phase by phase, a production-quality system that (a) satisfies every mandatory requirement of the InvoZone assignment (SRS "M" items; rubric traceability in SRS §6) and (b) goes beyond it with the enhancements marked "E" (signal gate, population-shift audit, release-decision engine, chaos scorecard). Optional "X" items and the Phase 8 web showcase come last and only after I approve.

THE SITUATION YOU MUST UNDERSTAND
- The frozen temporal split makes the training block a single regime (4.81% positives, 0.5% customers with history). A spike showed Set A models are statistically indistinguishable from random ranking on forward folds, while a `duration` leakage demo reaches AP ≈ 0.49. A weak or negative ranking result is therefore LIKELY and ACCEPTABLE. What is NOT acceptable: leakage, peeking at the sealed final test, tuning to rescue a score, or unreproducible claims.
- Your job is rigorous methodology, honest reporting, and robust engineering — not a high score.

OPERATING RULES
- Work on ONE phase at a time. For each phase: (1) restate the phase goal and the SRS IDs it covers, (2) propose a plan with file list and tests, (3) WAIT for my approval, (4) implement in small commits, (5) run `ruff check src tests`, `ruff format --check src tests`, `mypy src`, `pytest tests/unit tests/integration` and paste the real output, (6) summarise what changed, what evidence was produced, what is still open, and propose ADR entries, (7) STOP.
- Never read, print, summarise or evaluate rows [32950, 41188). Never fit anything outside its permitted partition/fold. Never put logic in notebooks.
- Ask before: adding a dependency, long sweeps, overwriting any manifest, or touching freeze/final-test code paths.
- If a result looks too good, suspect leakage first. If a rule conflicts with the task, stop and ask.
- Numbers in docs/reports must come from saved artifacts. Do not invent metrics, and do not claim tests passed unless you ran them.
- Keep every pre-registered rule (ADR-009, ADR-010, release gates) exactly as committed.

DEFINITION OF A GOOD RESPONSE
A concise plan, correct code with tests, verbatim command output, an honest list of limitations, and no scope creep.

Acknowledge by listing (a) the five most important constraints you will obey, (b) the three measured data facts that most affect design, and (c) any contradiction or ambiguity you found in the documents. Then wait for my Phase 1 prompt.
```

---

## Part B — Phase prompts (paste one at a time)

### Phase 1 — Bootstrap, verified acquisition, sealed splits, contract tests
```text
Execute ONLY Phase 1 (SRS DATA-001..006, SPLIT-001..004; TDD §5 Phase 1). Present the plan first.
Read (only these): docs/SRS.md DATA-*, SPLIT-*; docs/TRD.md §0-§2; docs/TDD.md §2, §3.2; docs/availability_contract.md; deploy/ is out of scope.
Boundary: create files only for THIS phase — no stubs or placeholders for later phases.

Deliver:
1. Verify and finalise pyproject.toml, .python-version (3.12), requirements*.txt, Makefile, and .github/workflows/ci.yml by installing dependencies in a FRESH venv (`pip check` must be clean); report any drift.
2. src/rankguard/config.py — Pydantic v2 models loading configs/bank_marketing.yaml and policy_default.yaml; reject unknown keys; verify partition continuity (train end == calibration start, etc.).
3. src/rankguard/data.py — UCI download (outer zip -> bank-additional.zip -> member) with 60 s timeout, 3 retries with exponential backoff, readable errors, and manual-CSV fallback; verify shape (41188,21), sep=";", labels {yes,no}, bytes 5,834,924 and SHA-256 74adfc57…afb4d8; write data/manifests/data_manifest.json (UTC timestamp, URL, member, bytes, hash, rows, columns, library versions); insert record_id 0..41187 as metadata; SEAL: write rows [0,32950) to data/interim/dev.parquet and [32950,41188) to data/sealed/final_test.parquet; every other function receives only the dev frame. Do not compute any statistic on the sealed rows.
4. src/rankguard/validation.py — split_manifest.json generator/verifier (partitions + 3 forward folds, hashed, immutable), FinalTestLockError, Set A / Set B column lists, forbidden-column validators.
5. CLI `rankguard acquire` (Typer).
6. Tests: tests/unit/test_data_contract.py and tests/integration/test_leakage_and_splits.py and tests/integration/test_final_test_lock.py (disjoint ids, union = 0..41187, order preserved, lock raises before freeze, forbidden columns rejected, wrong hash rejected). Tests that need the CSV use @pytest.mark.needs_data.
7. notebooks/00_colab_bootstrap.ipynb (install pins, print versions, fail fast on mismatch) and notebooks/01_acquire_and_audit.ipynb (imports only). Canonical notebook numbering is in docs/TDD.md §2 (00 bootstrap · 01 acquire/audit · 02 modeling/calibration/policy · 03 regression · 04 unsupervised · 05 incidents · 06 monitoring · 07 frozen final evaluation).
8. Add a `rankguard handover` CLI command that calls scripts/make_handover.py (cross-platform; do not depend on the `zip` binary). Do NOT record whole-file label counts in data_manifest.json (validate the label SET only).
9. Replace the scaffold in src/rankguard/__init__.py and keep tests/unit/test_repo_scaffold.py passing (it runs scripts/check_consistency.py).
Exit gate: `python scripts/check_consistency.py` plus all quality commands green with real output pasted; split_manifest.json committed; lock test green.
```

### Phase 2 — Audit, population shift, features, leakage demo
```text
Execute ONLY Phase 2 (SRS FEAT-*, SHIFT-*). Training block [0,24712) only for EDA; calibration/policy used only for the class-balance/vocabulary/shift comparison.
Read (only these): docs/SRS.md FEAT-*, SHIFT-*; docs/TRD.md §3, §3.3; docs/availability_contract.md; docs/DATASET_ANALYSIS.md F1-F7, F10-F11; reports/preview/ (read-only).
Boundary: create files only for THIS phase — no stubs or placeholders for later phases.
1. Data-quality report (reports/data_quality_report.json) incl. the four cross-field warnings (previous>0 & pdays==999 is INFORMATIONAL), unknown rates, duplicates, sentinels.
2. src/rankguard/shift.py + notebook: per-window/per-block table, vocabulary coverage (unseen months), adversarial validation with/without regime features and a random-halves control. Compare your numbers with reports/preview/ and explain any difference.
3. ≥ 8 captioned charts; 5 testable hypotheses in docs/decision_log.md (observation, explanation, risk, action, validation).
4. src/rankguard/features.py: PdaysSentinelTransformer, RareCategoryGrouper, sparse and HGB branches, numeric imputer keep_empty_features=True, variants A_full/A_no_month/A_no_regime from config, row-level unseen_category warnings.
5. Four feature ablations + regime variants logged in reports/experiments.csv (training forward folds only).
6. Quarantined leakage experiment with duration, every output stamped "LEAKAGE DEMO - DO NOT DEPLOY", plus the production exclusion test.
7. Tests: fold-1 all-NaN fit for LogReg and HGB, sentinel decomposition, batch-vs-single parity, age above training max.
Exit gate: quality commands green; ablation records present; parity test green; propose ADR-005..009 for my confirmation.
```

### Phase 3 — Baselines, capacity diagnostics, Signal Gate
```text
Execute ONLY Phase 3 (SRS MODEL-001..004, SIG-001..003).
Read (only these): docs/SRS.md MODEL-001..004, SIG-*; docs/TRD.md §4.1, §4.1a; docs/decision_log.md ADR-009, ADR-010.
Boundary: create files only for THIS phase — no stubs or placeholders for later phases.
1. train.py checkpointed runner (run_id from data/split/config/code hashes; per-fit timeout; failures logged). evaluate.py metric functions (positive class = yes).
2. Dummy, LogReg, DecisionTree, RandomForest (100 trees, ≤2 workers), HGB (100 iters), KNN (fixed subsample, marked non-comparable) × 3 forward folds, same preprocessing; fit/score time and peak memory.
3. signal.py: random-score null (300 draws, seed 2026) recomputed on the final folds; verdicts; tie set. Do NOT change the pre-registered rules.
4. Capacity curve (depth/regularisation) and prefix learning curve with the confounding caveat; OOB only as optional diagnostic.
5. Comparison table with fold variability, paired fold differences, ≤ 2 shortlisted candidates chosen with the tie rule.
Exit gate: tests green; experiments.csv complete incl. one intentional failed run; ADR-010 verdict recorded honestly even if NO_DETECTABLE_SIGNAL.
```

### Phase 4 — Imbalance, bounded tuning, calibration, policy
```text
Execute ONLY Phase 4 (SRS MODEL-005..007, CAL-*, POL-*).
Read (only these): docs/SRS.md MODEL-005..007, CAL-*, POL-*; docs/TRD.md §4.2-§4.3; configs/policy_default.yaml; docs/DATASET_ANALYSIS.md F8.
Boundary: create files only for THIS phase — no stubs or placeholders for later phases.
1. Imbalance comparison: none vs class weights vs RandomOverSampler inside imblearn Pipeline (validation prevalence untouched).
2. Bounded tuning of the top-2: ≤ 12 configs × 3 folds × 2 candidates = ≤ 72 fits; search spaces in config; seed-stability check (no seed hunting).
3. Freeze the base model fitted on train ONLY. calibrate.py: FrozenEstimator + sigmoid fitted on the calibration block only. Compare raw vs calibrated on policy validation (Brier, log-loss, reliability diagram with bin counts); report mean prediction vs observed rate per block.
4. policy.py: fixed threshold, capacity-only, EV+capacity; deterministic ties; sensitivity grid (costs 2/5/10 × capacities 10/20/30%); random and call-none baselines; report which constraint binds and the share of rows above p=0.05. Hand-checked unit test (K=2, TP=1, 0.5, 0.5, 1.25, value 90), plus P=0, K=0, N<5, ties, duplicates, all-invalid.
5. policy.json, example ranked queue CSV (development provenance clearly marked).
Exit gate: quality green; ADR-014..017 drafted; request approval before any step that would touch freeze logic.
```

### Phase 5 — Lab A (regression) and Lab B (unsupervised)
```text
Execute ONLY Phase 5 (SRS REG-*, UNS-*).
Read (only these): docs/SRS.md REG-*, UNS-*; docs/TRD.md §5; docs/DATASET_ANALYSIS.md F9; docs/decision_log.md ADR-011.
Boundary: create files only for THIS phase — no stubs or placeholders for later phases.
Lab A: duration from Set A only on canonical partitions (calibration unused); Dummy median, Ridge, HGBR (squared and absolute error), log1p variants via TransformedTargetRegressor; MAE primary; also RMSE, R², MedAE, total-workload bias per candidate; clip negatives to 0; choose bias handling on policy validation; residual plots; handling minutes formula; explain retransformation bias.
Lab B: MiniBatchKMeans k=2..6 (silhouette ≤3000 rows, 3 seeds, y never used to choose k), PCA or TruncatedSVD + one supervised ablation (AP, runtime, memory), IsolationForest on training inputs (no y/duration) with seeded corruptions; warnings only, never delete. Report that history features are near-constant in train.
Save artifacts and freeze the lab choices. Exit gate: quality green; ADR-011, ADR-018 drafted.
```

### Phase 6 — Service, CLI, parity, drills, monitoring, rollback
```text
Execute ONLY Phase 6 (SRS SVC-*, OPS-*).
Read (only these): docs/SRS.md SVC-*, OPS-*; docs/TRD.md §6-§8; docs/TDD.md §3.1-§3.6; docs/ARCHITECTURE.md §4.
Boundary: create files only for THIS phase — no stubs or placeholders for later phases.
1. predict.py BundleManager: atomic versioned bundle, SHA-256 verification, MockBundle for tests. api.py endpoints per TRD §6 incl. strict extra-field rejection, stable error codes, capacity over valid rows only, small-batch warning. cli.py score-batch writing predictions and a separate errors file.
2. Parity tests: notebook = CLI = API single = API batch within 1e-6; reordered columns identical; missing/corrupt artifact → 503.
3. Benchmarks for batch sizes 1/100/1000 (model-only vs end-to-end, median/p95).
4. monitor.py: 3 layers, PSI + TVD/JSD with formulas, alert rules, delayed-label cohort join; replay calibration/policy blocks as 1,000-row batches (natural drift).
5. chaos.py: all 16 drills, seeded, with the incident template; at least one fix that did not help; 2 postmortems; `rankguard chaos-run` → Markdown scorecard.
6. Rollback to a prior bundle, tested. Add runtime-version verification of the bundle (SRS SVC-011). Notebooks 05_incident_drills and 06_monitoring_and_rollback import the package only.
Exit gate: all 9 test groups green; incident log complete. Ask for approval before Phase 7.
```

### Phase 7 — Freeze, single final test, release, handover
```text
Execute ONLY Phase 7 (SRS GOV-*). STOP and ask for my explicit sign-off before running the final test.
Read (only these): docs/SRS.md GOV-*; docs/PRD.md §7; docs/TRD.md §4.4; docs/ARCHITECTURE.md §5.
Boundary: create files only for THIS phase — no stubs or placeholders for later phases.
1. Development error analysis on policy validation (≥10 FP/FN, slices with counts and weak-evidence flags, permutation vs native importance, proxy review for age/marital).
2. freeze_manifest.json: data/split hashes, feature contract, pipeline/calibrator hashes, policy, lab choices, library versions, dev metrics, release gates (hashed), no-go criteria. I commit it; then request sign-off.
3. After sign-off ONLY: evaluate frozen artifacts on [32950,41188) exactly once; full metric suite, baselines at TEST prevalence, workload errors, latency, moving-block bootstrap (block 200, 200 resamples), predefined slices; record first access. No training, tuning or preprocessing fitting.
4. release.py computes GO / LIMITED PILOT / NO-GO from the pre-registered gates. Diagnose dev-vs-test differences without editing the model.
5. reports/, model card, runbook, 8–12 page report outline, decision log ≥ 12 entries, clean Colab CPU reproduction log, `make handover` (scripts/make_handover.py) ZIP that includes artifact binaries and checksums; notebook 07_frozen_final_evaluation.
Exit gate: decision issued; another trainee can reproduce from README.
```

### Phase 8 — Optional showcase (only after approval)
```text
Boundary: nothing from Phases 1-7 may be changed. Execute ONLY Phase 8, and only if Phases 1–7 are green and I approve. Read .agents/rules/web-ui.md and deploy/vercel/README.md (UNVERIFIED draft). Implement the httpx-based SupabaseStore, supabase/migrations, a thin serverless entrypoint, then the Next.js UI (policy simulator, chaos console, drift & rollback). Validate with `vercel dev` before any deployment claim; measure the real bundle against the 500 MB Python limit; keep the graded local/Colab path untouched.
```

---

## Part C — Guardrail prompts (use when needed)

**Before any sweep:** `State the exact number of fits, expected wall time, memory risk and which partition each fit uses. Wait for approval.`

**If a score looks great:** `Assume leakage until disproven. List every feature, its availability time, and show the forbidden-column test and fold-isolation test passing before reporting the number.`

**If the Signal Gate says NO_DETECTABLE_SIGNAL:** `Do not tune further. Freeze the simplest tied candidate, label ranking claims unsupported, and continue with the remaining deliverables.`

**Before the final test:** `Print the freeze manifest hash, confirm gates are hashed, confirm no process has read final_test, and wait for my explicit "approved to evaluate".`
