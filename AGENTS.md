# AGENTS.md — RankGuard Engineering Constitution

Always-on rules for every AI agent and human contributor (Google Antigravity loads this file automatically; it has no frontmatter by design).
RankGuard = reusable CPU-only policy-aware tabular-ML engine + the **Campaign Intelligence** blueprint (InvoZone ML Engineering Capstone, UCI Bank Marketing).

## 0. Read first & source-of-truth precedence
Read in order: `docs/DATASET_ANALYSIS.md` → `docs/SRS.md` → `docs/PRD.md` → `docs/TRD.md` → `docs/TDD.md` → `docs/availability_contract.md` → `docs/decision_log.md` → `configs/*.yaml`. Detail rules live in `.agents/rules/`. Present a plan and wait for approval before editing.

**Conflict Precedence (if two files ever disagree, higher wins and report the drift):**
1. `AGENTS.md` + `.agents/rules/*.md` (non-negotiable protocol, leakage, and quality rules)
2. `configs/bank_marketing.yaml` & `configs/policy_default.yaml` (single executable source of truth for numbers, column lists, split bounds, and pre-registered thresholds)
3. `docs/TRD.md` & `docs/TDD.md` (exact contracts, schemas, formulas, module design)
4. `docs/SRS.md` & `docs/PRD.md` (requirements traceability & product scope)
5. `docs/DATASET_ANALYSIS.md`, `docs/ROADMAP.md`, `docs/ARCHITECTURE.md` (measured planning findings & schedule)

**Read-only planning artifacts:** `scripts/preview/` and `reports/preview/` are throwaway historical diagnostics. Never import from `scripts/preview/` in `src/rankguard/` or treat preview outputs as frozen production evidence.

## 1. Zero-tolerance scientific rules
1. **Sealed final test `[32950, 41188)`.** Never load, inspect, summarise, plot, tune against or evaluate it until `artifacts/<version>/freeze_manifest.json` is committed and the human lead has signed off. Only the whole-file provenance check (hash, shape, label set) touches those bytes. Do not derive final-test aggregates indirectly either (e.g. whole-file label totals minus development counts) and never record whole-file label counts in manifests or docs. Loaders return the development frame; `load_final_test()` raises `FinalTestLockError` before freeze. Repeated use of the test invalidates the project: if results disappoint, preserve them and issue `LIMITED PILOT` or `NO-GO`.
2. **Order is sacred.** Never shuffle, stratify the final split, or sort by month name. Partitions (half-open): train `[0,24712)`, calibration `[24712,28831)`, policy_validation `[28831,32950)`, final_test `[32950,41188)`. Forward folds: train `[0,10000)`→val `[10000,14904)`; `[0,14904)`→`[14904,19808)`; `[0,19808)`→`[19808,24712)`.
3. **Forbidden inputs.** `y`, `record_id`, `duration`, raw `campaign` never enter production classifiers or Lab A. `duration` is only (a) Lab A's target and (b) the quarantined leakage demo, whose every output is stamped `LEAKAGE DEMO - DO NOT DEPLOY`. Lab A never uses `y`. Serve Set A (variant per ADR-009); Set B is ablation only.
4. **Fit only on the right rows.** No imputer, scaler, encoder, rare-category grouper, PCA/SVD, selector, sampler or calibrator is fitted outside its permitted block/fold (use `Pipeline`). Never resample validation/test data. Never refit the base model on train+calibration+policy before the test.
5. **One source of truth.** No preprocessing, validation or policy logic in notebooks. Everything lives in `src/rankguard/` and is imported by notebooks, CLI and API (parity ≤ 1e-6).
6. **Do not rescue weak results.** Never search seeds, folds, features or thresholds to clear the Signal Gate or improve a score. Report `NO_DETECTABLE_SIGNAL` honestly. Pre-registered rules (ADR-009/010, release gates) are anchored in the v1.3 planning kit (`PROVENANCE.md`) prior to model selection, frozen cleanly in Git before `final_test` opens, and are never edited afterwards to rescue weak results (Phases 1–6 and Stage 7A predated `.git` initialization at `086f699`).
7. **Development-only diagnostics.** Shift audits, adversarial validation and any exploratory study use development blocks only and must not alter a frozen artifact.

## 2. Measured facts you must not "rediscover" wrongly (from `docs/DATASET_ANALYSIS.md`)
- Train prevalence 4.81%; calibration 10.15%; policy 11.99%. History features are almost absent in train (0.5% `previous>0`). `pdays==999` co-occurs with `previous>0` in ≥ 90% of previously-contacted rows.
- HistGradientBoosting **crashes on an all-NaN column** (fold 1 `pdays_clean`): always use `SimpleImputer(median, keep_empty_features=True)`.
- Set A forward-fold AP is inside the random noise band (null sd ≈ 0.0022). Treat differences below ~0.002 as noise.

## 3. Compute, runtime, secrets
- Python **3.12**; exact pins in `requirements.txt` (verified). No GPU libraries. `n_jobs ≤ 2`, no nested parallelism, peak RAM < 8 GB (measure it).
- Random Forest ≤ 300 trees (start 100); HGB ≤ 200 iterations (start 100); KNN on fixed dev subsamples ≤ 8,000/2,000. Tuning ≤ 2 candidates × 12 configs × 3 folds = 72 fits, with per-fit timeout; log timeouts/failures, never drop them.
- Core package, CLI, API, notebooks and `pytest` run with **zero secrets and zero paid services** (`STORAGE_BACKEND=local`). Supabase/Vercel/`web/` are optional Phase 8 adapters and must never break local or Colab execution. Never commit `.env`, keys, `*.db`, raw/sealed data.
- Dataset: only `bank-additional/bank-additional-full.csv`, SHA-256 `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` (41,188 × 21, `;`-delimited). Commit manifests, not CSVs. Cite Moro, Rita & Cortez (2014), DOI 10.24432/C5K306.

## 4. Engineering standards
- **Phase-gated.** One phase at a time (`docs/ROADMAP.md`). No `web/` before Phases 1–7 are green.
- **Human approval gates:** long training sweeps, overwriting `split_manifest.json`, touching `freeze_manifest.json`, running the final test, adding dependencies.
- **Verify before claiming done:** `python scripts/check_consistency.py` · `ruff check src tests` · `ruff format --check src tests` · `mypy src` · `pytest tests/unit tests/integration`. Paste real output; never claim a pass you did not run.
- **Honest edge cases.** Invalid rows never become a negative prediction and never vanish: return structured errors, compute capacity over valid rows only; `N_valid < 5` selects 0 and warns; undefined ratios are `null`/N/A.
- **Evidence over assertion.** Every decision gets an ADR (evidence, alternatives, decision, consequence, reconsideration trigger). Numbers in reports must come from saved artifacts, not memory.
- **Hygiene.** Test files are named by capability (`test_policy.py`), not by sprint. `.agents/` is committed. Artifact binaries are git-ignored but **must** be inside the handover ZIP (`make handover`).
- **Stop and ask** if: a rule here conflicts with a task; a result looks too good (suspect leakage first); a hash/split manifest changes; or you are about to read `final_test`.
