# RankGuard — Logical Gap Sweep

**For:** Google Antigravity (agent) + Junaid (human lead)
**Reviewed:** `RankGuard.rar` (implemented repo, Phases 1–7) and `rankguard-antigravity-v1_3.zip` (v1.3 planning kit)
**Review date:** 2026-12-01

---

## 0. Rules for the agent reading this file

1. `AGENTS.md` still wins. Present a plan, wait for approval, then work **one item at a time**.
2. **Never** read, load, plot or evaluate `data/sealed/final_test.parquet` or rows `[32950, 41188)`. Nothing in this file requires it.
3. **Never** modify anything listed in `artifacts/v1.0.0/freeze_manifest.json` (the nine hashed files), the manifest itself, or `release_gates`. Changing any of them is a new freeze (new version, new ADR, human sign-off), not a fix.
4. Items marked **DECISION** need the human lead's answer before any code is written.
5. After each item run and paste real output of: `python scripts/check_consistency.py`, `ruff check src tests`, `ruff format --check src tests`, `mypy src`, `pytest tests/unit tests/integration -m "not final_test"`.
6. Every item below has **Evidence** (what was actually observed), **Fix**, and **Done when**. If you cannot reproduce the evidence, stop and report instead of fixing.

---

## 1. Snapshot (verified, not assumed)

| Check | Result |
| :--- | :--- |
| Env (py 3.12.3, pins from `requirements.txt`) | `pip check` clean |
| `check_consistency.py` / `ruff` / `ruff format` / `mypy --strict` | all pass |
| `pytest tests/unit tests/integration -m "not final_test"` | 67 passed |
| Coverage (`--cov=rankguard`) | 77% total. Weak spots: `shift.py` 25%, `policy.py` 63%, `reporting.py` 64%, `train.py` 65%, `predict.py` 68%, `cli.py` 67% |
| Freeze | `v1.0.0` frozen 2026-11-30T21:02Z |
| Final test | **Not yet run** (`reports/final_metrics.json`, `reports/release_decision.json`, access log all absent) |
| Signal Gate G0 | `NO_DETECTABLE_SIGNAL` for every candidate, forward folds, null mean 0.0597, sd 0.0023 |
| Policy-validation behaviour | AP 0.180 vs prevalence 0.120, ROC-AUC 0.577, lift@20% 1.63 |
| Chaos drills | 16/16 pass (D05, D11 recorded as "fix did not help", which is fine) |

The engineering is clearly strong: typed, pure-function core, pre-registration discipline, honest negative results, structured validation errors, parametrised SQL, `yaml.safe_load`, no PII. The gaps below are mostly **process integrity, operational hardening, and unfinished deliverables**, not modelling mistakes.

---

## 2. Decisions the human lead must make BEFORE the final test

These cannot be delegated to the agent. Once the final test is touched they are closed forever.

**D-1. Which model gets the single final-test touch?**
The base model is trained on `[0, 24712)` only, where just 0.5% of rows have `previous > 0`. Calibration and policy blocks have 21–31%. Roughly 25% of labelled development rows are never used to fit the classifier, and the model cannot learn the regime it will be tested in. The "never refit on train+cal+policy before the test" rule makes this deliberate, but it caps what the model can show.
- Option A: evaluate `v1.0.0` exactly as frozen. Expected honest outcome is `NO-GO` or `LIMITED PILOT`. This is a valid, defensible result.
- Option B: create `v1.1.0` (refit on `[0, 32950)` with hyperparameters already chosen, calibration/policy handled by a pre-registered scheme), write a new ADR, new freeze manifest, new release-gates hash, then evaluate that.
- Not allowed: running A, disliking it, then building B. Pick before touching the test.

**D-2. Bootstrap size in the release gates.** `release_gates.bootstrap.n_resamples = 200`. The GO decision depends on a 95% *lower* CI bound, which at 200 resamples rests on about five draws. Raising it to 2,000+ changes `release_gates_sha256`, so it is a re-freeze. Decide now.

**D-3. Accept or reject ADR-005 to ADR-018.** All fourteen are still `Proposed`. See S-13.

**D-4. How the result will be communicated if it is `NO-GO`.** Write the sentence now (rubric-facing and recruiter-facing), so there is no temptation to rescue it later.

---

## 3. Sweep items

Severity: **P0** = fix before final test or before sharing the repo. **P1** = fix before handover. **P2** = polish.

### Wave 0 — Integrity of the process (P0)

#### S-01 — No version-control provenance (P0)
- **Evidence:** all 64 rows in `reports/experiments.csv` have `git_commit = "uninitialized"`. No `.git` directory in the archive. `freeze_manifest.json` has no `git_commit`.
- **Risk:** the project's central claim is "pre-registered rules were committed before the experiment they govern" (AGENTS §1.6, ADR-009/010). Right now that cannot be demonstrated to anyone, including the InvoZone reviewer.
- **Fix:**
  1. `git init`, commit current state, tag `pre-final-test`.
  2. Put the commit hash and `freeze_manifest_sha256` in a new `PROVENANCE.md` and in the tag annotation. Do **not** edit `freeze_manifest.json`.
  3. In `reporting`/`train`, fail loudly (not silently write `"uninitialized"`) when git is unavailable, unless `RANKGUARD_ALLOW_NO_GIT=1`.
  4. Add a CI step that asserts no row in a committed `experiments.csv` is `uninitialized`.
- **Done when:** a reviewer can run `git log` and see ADR-009/010 and the Signal Gate code committed before the Phase 3 results.

#### S-02 — The sealed test is on disk next to the agent, and the lock is honour-system (P0)
- **Evidence:**
  - `data/sealed/final_test.parquet` and `data/raw/bank-additional-full.csv` (all 41,188 labels) both sit in the workspace Antigravity can read. The archive you shared contains both.
  - `load_final_test(allow_final_test=True)` is a plain boolean (`data.py`, `validation.py:317`). Any code can pass it.
  - `load_final_test()` itself does not enforce single touch. The only enforcement is the access-log JSON in `evaluate_frozen_final_test` (`reporting.py`, around L742), which can be deleted.
  - `acquire_dataset()` re-seals the parquet files and overwrites `split_manifest.json` without checking whether a freeze exists. AGENTS §4 lists overwriting the split manifest as a human-approval gate; the code does not enforce it.
- **Fix:**
  1. Move the sealed block out of the agent workspace, or encrypt it at rest (e.g. `cryptography.Fernet`, key held by the human, supplied via env var only at the final-evaluation command).
  2. Move or delete `data/raw/*.csv` from the agent workspace after acquisition; keep the SHA-256 and the `acquire` command.
  3. Add `FrozenError` in `acquire_dataset()` when `artifacts/*/freeze_manifest.json` exists, unless `--i-understand-this-invalidates-the-freeze`.
  4. Make `load_final_test()` itself check the access log and refuse a second load, not only the caller.
  5. Add Antigravity deny rules for `data/sealed/**` and `data/raw/**` in `.agents/`.
  6. Do not share the `.rar` outside your team as is.
- **Done when:** a test proves that `acquire_dataset()` raises after freeze, and that a second `load_final_test()` raises even with the access-log file deleted.

#### S-03 — The final-evaluation path can burn the single touch, or silently misalign (P0)
- **Evidence (`reporting.py`, `evaluate_frozen_final_test`):**
  - The access log is written (`_record_final_test_access`) **before** scoring. Any crash after that point permanently consumes the test with no result.
  - `probs` comes from `scored["results"]` (valid rows only) but `y_true`, `rids`, `act_durs` and `final_df` come from the full frame. If even one final-test row is rejected by validation, shapes diverge: crash at best, misaligned metrics at worst. `row_index` is returned but never used to realign.
  - `hard_operational_or_parity_failures` is a caller-supplied argument defaulting to `0` (`reporting.py` ~L725). The "zero hard failures" GO gate is therefore self-reported.
  - Pre-registered `no_go_criteria` lists four items; `release.py` evaluates only the hard-failure count and the AP/lift/value/Brier checks. "Severe unmitigated slice collapse" and "leaky feature contract violation" are never evaluated.
  - **Text vs code mismatch:** the freeze manifest says LIMITED PILOT = `lift CI lower > 1.0 AND (value <= 0 OR Brier deterioration > 0.25) AND zero hard failures`. `release.py` also requires `ap_ok`. When AP CI lower <= random but lift CI lower > 1 and value fails, the pre-registered text gives LIMITED PILOT and the code gives NO-GO.
- **Fix (none of this needs the final test to implement or test):**
  1. Refactor into `evaluate_frozen_split(split=...)` used for both the final test and a **rehearsal on `policy_validation`**, byte-for-byte the same code path. Run the rehearsal first, including a synthetic rejected-row case.
  2. Realign by `record_id` (join), assert `len(probs) == len(y_true)`, and treat any rejected row as a hard stop before the log is written.
  3. Two-phase access log: `started` before scoring, `completed` after metrics are written. A crash leaves `started` and requires a human-approved, logged retry that proves no metric file was emitted.
  4. Compute `hard_operational_or_parity_failures` from real checks (artifact hash re-verification, parity ≤ 1e-6 on a fixed probe set, chaos scorecard status), not a parameter.
  5. Align `release.py` to the pre-registered wording **exactly**. If the wording is the wrong one, that is a D-2-style re-freeze decision, not a code edit. Either way, add a test that enumerates all 2^3 gate combinations against the text.
  6. Implement or explicitly drop the two unevaluated no-go criteria (drop = documented in a new ADR before the test).
- **Done when:** the rehearsal produces a `final_metrics`-shaped JSON from `policy_validation` through the identical function, and the gate-combination test passes.

#### S-04 — Hash-verified artifacts are fragile across OS, and CI never loads a real bundle (P0)
- **Evidence:** five of the nine hashed JSON artifacts (`feature_schema`, `policy`, `reference_stats`, `reg_metadata`, `signal_gate_report`) were written with Windows CRLF line endings. Converting them to LF (what `core.autocrlf=true` + a Linux checkout does) changes all five hashes. There is no `.gitattributes`. Result on Colab / CI / Vercel: `checksum_mismatch` and the service reports `503 not_ready`. Also, `*.joblib` is git-ignored, so CI can never verify or load the real `v1.0.0` bundle.
- **Fix:**
  1. Add `.gitattributes`: `artifacts/** -text` (bytes untouched; do **not** rewrite the frozen files), `*.joblib binary`, `*.py text eol=lf`, `*.md text eol=lf`.
  2. For all future JSON the package writes, use `open(path, "w", newline="\n", encoding="utf-8")`.
  3. Publish the binaries as a GitHub Release asset with a SHA-256, and add a CI job that downloads it and runs `BundleManager.load("v1.0.0")`.
  4. Add a CI step that runs `sha256sum -c artifacts/v1.0.0/checksums.sha256` after checkout on Linux.
- **Done when:** a fresh Linux checkout loads `v1.0.0` with `ready` in CI.

#### S-05 — `/bundles/activate` is unauthenticated and accepts path traversal (P0)
- **Evidence (reproduced on a copy of `artifacts/`):**
  - `POST /bundles/activate {"version":"v0.9.0"}` returned `200` and switched the live model with no credentials.
  - `POST /bundles/activate {"version":"../art_copy/v1.0.0"}` returned `200`. `BundleManager.load` builds `bundles_root / version` with no validation, so any directory the process can read can be loaded.
  - `joblib.load` is pickle: loading a hostile directory is arbitrary code execution.
- **Fix:**
  1. `version` must match `^v\d+\.\d+\.\d+$`; after resolving, assert the path is inside `bundles_root`.
  2. Require a bearer token (`RANKGUARD_ADMIN_TOKEN`, `hmac.compare_digest`). If unset, the endpoint returns `404` (disabled by default, and always disabled in serverless mode).
  3. Only allow versions present in `bundle_registry` / on disk **with** a `freeze_manifest.json`.
  4. Record who and why in the registry row; add a short rate limit.
  5. Tests: traversal strings (`../`, absolute paths, URL-encoded, backslashes), missing token, wrong token.
- **Done when:** all five test cases return 401/403/404/422 and the original happy-path rollback test still passes with a token.

#### S-06 — The hash trust root is self-referential (P0 for any shared deployment, P1 otherwise)
- **Evidence:** `BundleManager.load` checks artifact hashes against the manifest sitting in the same directory. Anyone who can write the directory can replace both. `bundle_manifest.json` itself is not checked against `freeze_manifest.json`. NFR-006 says "only trusted artifacts are loaded", but nothing defines trusted.
- **Fix:** pin the expected `freeze_manifest_sha256` outside the bundle (committed in git, or env var `RANKGUARD_TRUSTED_FREEZE_SHA256`) and verify it first; verify `bundle_manifest.json` against the freeze map; optionally sign with minisign/Sigstore. Write a 10-line threat model in `docs/` stating what is and is not defended.
- **Done when:** swapping a joblib **and** editing the sibling manifest still fails to load.

---

### Wave 1 — Correctness and serving (P1)

#### S-07 — Input bounds and error handling in the API (P1)
- **Evidence (reproduced):**
  - `POST /predict` with `record_id = 2**70` returns **HTTP 500**. Validation has no upper bound; SQLite raises `OverflowError` when logging telemetry.
  - A 1 MB string in `job` is accepted (`unseen_category` path). There is no request-body size limit.
  - `capacity_override` can raise capacity to 50% from any caller, regardless of the frozen policy.
  - `/predict` returns `422` on invalid input; `/predict-batch` returns `200` with an `errors` list, including for an all-invalid batch. Both are documented choices (D04) but should be stated in the OpenAPI description.
- **Fix:** cap `record_id` at `2**63 - 1` in `validate_inference_records`; cap string length for categoricals (e.g. 64); add a body-size middleware; make `capacity_override` opt-in via config (`allow_capacity_override: false` by default) and log use; add a global exception handler that returns a structured 5xx without stack traces; document both status-code conventions in the OpenAPI schema.
- **Done when:** property-based tests (Hypothesis) over `record_id`, strings, floats and bools find no 500.

#### S-08 — `BundleManager` is not safe under concurrent use (P1)
- **Evidence:** FastAPI sync endpoints run in a thread pool. `load()` mutates `self.feature_schema`, `self.clf_pipeline`, `self.calibrator` etc. one by one while other threads score. `rollback()` loads the candidate fully, discards it, then loads again (double joblib load). If the second load fails, the registry already points at the new version and the service is `not_ready`. `app = create_app()` at import time (`api.py`, last line) loads the bundle and creates `.rankguard/telemetry.db` relative to the CWD as a side effect of `import rankguard.api`. `/health` reports `model_version` as the raw requested string because `freeze_manifest.json` has no `model_version` key.
- **Fix:** build an immutable `LoadedBundle` object, then swap one reference atomically under a lock; use the already verified candidate in `rollback()`; update the registry only after the swap succeeds; move `app = create_app()` behind a factory (`uvicorn --factory`); resolve the DB path from the repo root, not the CWD; read `model_version` from `bundle_manifest.json`.
- **Done when:** a stress test hammers `/predict-batch` from 8 threads while rolling back 50 times and never sees a mixed-version response.

#### S-09 — The "expected-value" policy is vacuous, and offline policy value is not what the API serves (P1)
- **Evidence (`reports/phase4_calibration_policy_report.json`):**
  - EV break-even is `p > 0.05`. On policy validation, 99.83% of rows clear it (4,112 of 4,119), so capacity always binds. `expected_value_capped_20pct` and `capacity_only_20pct` produce identical numbers. The "EV rule" currently contributes nothing.
  - The calibrator is effectively a prior-shift correction fitted on one 4,119-row block (prevalence 10.15%). On `train` the calibrated mean prediction is 0.0999 against an observed rate of 0.048; on policy validation 0.105 against 0.120. With ROC-AUC around 0.58, a sigmoid on near-uninformative scores is mostly an intercept.
  - Offline policy metrics use one global top-20% over 4,119 (and later 8,238) rows. The API caps batches at 1,000 rows and applies 20% **per batch**, so the served behaviour differs from what was validated.
  - Raw probabilities above 0.85 are strongly overconfident (31 rows at mean 0.97 against 32% observed). Check the calibrated bins show the same bin counts and are not relying on 3 to 12-row bins.
- **Fix:** (a) say in ADR-017 and the README that capacity, not EV, is the operative constraint, and add a sensitivity chart of break-even vs base rate showing when EV would bind; (b) add an offline evaluation that chunks policy validation into time-ordered 1,000-row batches and reports mean and spread of lift/value; (c) add a monitored "base-rate drift → recalibrate intercept" procedure to the runbook with a human approval step; (d) report reliability with bin counts and merge bins under 30 rows.
- **Done when:** the policy report contains the per-batch evaluation and ADR-017 states the vacuous-EV finding plainly.

#### S-10 — Drift monitor will alert permanently on the features that matter most (P1)
- **Evidence:** reference stats come from `train`, where `previous` is 0 in 99.5% of rows. Quantile bins on a near-constant column are degenerate, and the later blocks legitimately have 21–31% prior contact. D16 ("natural drift alerts fired") is the symptom. `auto_retrain_triggered` is hard-coded `False` in every return of `monitor.py`, so the field carries no information. There is no alert sink and no runbook for what an operator does when an alert fires.
- **Fix:** define reference-window policy (e.g. reference = train + calibration for monitoring only, documented as monitoring, not training); for near-constant numeric columns use a categorical/binary drift test instead of quantile PSI; remove or rename `auto_retrain_triggered` to `auto_retrain_policy = "disabled_by_design"`; add alert routing (log + file + optional webhook) and a short runbook with severity and owner.
- **Done when:** replaying policy validation against the reference produces alerts only for explained, documented shifts.

#### S-11 — Telemetry store hardening and advertised-but-missing backends (P1)
- **Evidence:** `LocalSQLiteStore` opens a new connection per call with no `busy_timeout`, no WAL, and `PRAGMA foreign_keys` is off, so the `delayed_outcomes → prediction_logs` foreign key is not enforced. `.env.example` advertises `STORAGE_BACKEND=supabase`, but `get_telemetry_store()` raises `ValueError` for anything except `local`. `supabase/migrations/` is empty. `.rankguard/telemetry.db` (5.6 MB of drill output) is inside the archive.
- **Fix:** enable WAL, `busy_timeout=5000`, `foreign_keys=ON`; add a retention/cleanup command; mark the Supabase variables in `.env.example` as "not implemented, Phase 8"; exclude `.rankguard/` from archives and from `make handover` (confirm the handover zip does not contain it; currently it does not).

---

### Wave 2 — Governance, deliverables, tests (P1/P2)

#### S-12 — Required deliverables are missing, and the front-door docs are stale (P1)
- **Missing:** `notebooks/07_frozen_final_evaluation.ipynb` (README map, TDD and master prompt all list it; it does not exist), model card, runbook, 8–12 page report, clean Colab reproduction log (NFR-003), `reports/final_metrics.json`, `reports/release_decision.json`. GOV-005 requires the first four.
- **Stale:** `README.md` still says "planning complete, implementation not started" and describes Phase 1 as future. `CHANGELOG.md` ends at the v1.3 planning release with no implementation entries. Three version namespaces coexist (docs v1.3, package/model `1.0.0`, `v0.9.0` rollback bundle) with no explanation.
- **Also:** `artifacts/v0.9.0` has a different classifier and calibrator and was created 0.5 s after v1.0.0. Document what it is (a deliberate rollback target?) and how it was produced, or the rollback drill reads as theatre.
- **Fix:** write the missing docs; notebook 07 must be a thin caller of the single rehearsed function from S-03 and must not execute until D-1 to D-4 are closed; refresh README status and add implementation entries to the CHANGELOG; add `docs/VERSIONING.md` (doc version vs package vs bundle vs policy vs schema).

#### S-13 — Decision records never reached `Accepted` (P1)
- **Evidence:** ADR-005 to ADR-018 are all `Status: Proposed`, including ADR-009 and ADR-010, which the freeze depends on. The README says "confirm, then Accept". ADR-011 and ADR-014 to ADR-018 are dated 2026-12-01 and contain measured results; ADR dates mix local and UTC and the freeze is 2026-11-30T21:02Z.
- **Fix:** after D-3, flip statuses with the date and the git commit (S-01); use UTC ISO timestamps in ADR headers; keep ADRs 009/010 text unchanged (pre-registered).

#### S-14 — Requirements traceability is almost entirely unverifiable (P1)
- **Evidence:** of 88 requirement IDs in `docs/SRS.md`, only 6 appear anywhere in `src/`, `tests/` or `scripts/`. AGENTS.md asks for tests named by capability, which is fine, but nothing maps capability to requirement.
- **Fix:** add `@pytest.mark.req("CAL-001", ...)` (register the marker), generate `docs/traceability_matrix.md` from markers in `check_consistency.py`, and fail CI when an SRS ID has no test or an explicit `waived: <reason>` entry.

#### S-15 — CI scope and test depth (P1)
- **Evidence:** CI runs `-m "not slow and not needs_data and not final_test"` = 58 of 67 tests. The nine skipped ones are the data-dependent leakage/split/parity checks, so the core scientific guarantees never run in CI. No coverage gate. CI is Ubuntu-only while development is on Windows (`Makefile clean` uses `rm -rf`). Actions are pinned to tags, not SHAs. No dependency audit.
- **Fix:** add a nightly/manual CI job that runs `rankguard acquire` (SHA-256 is already verified) and the full suite; add a Windows leg for `pytest -m "not slow"`; add `--cov-fail-under` starting at the current 77% and raise it per release; first targets are `shift.py` (25%), `policy.py` (63%), `reporting.py` final path (64%); pin actions to commit SHAs; add `pip-audit` and Dependabot; make `Makefile clean` portable.

#### S-16 — Notebooks carry almost no analysis (P1)
- **Evidence:** notebooks 01–06 have 1–2 markdown cells each (250–660 characters). They call package code and show outputs. Fine for "no logic in notebooks", but a reviewer reading them gets numbers with no interpretation.
- **Fix:** add per-section interpretation (what the number means, what it does not, link to the ADR) and a short "limits" cell. Keep logic in `src/`.

#### S-17 — Hygiene (P2)
- Absolute Windows paths (`D:\RankGuard\...`) are baked into `reports/phase4_calibration_policy_report.json`, `reports/phase5_labs_report.json`, `reports/chaos_scorecard.md` and `notebooks/05_incident_drills.ipynb`. Write repo-relative POSIX paths.
- The archive carries a Windows `.venv` (~200 MB, `cp312-win_amd64` binaries), `.mypy_cache`, `.ruff_cache`, `.pytest_cache`, `telemetry.db`, a stale `src/rankguard.egg-info`, and the sealed parquet. Provide `make package` that builds a clean source archive.
- `release.py` and `reporting.py` each define `DEFAULT_FINAL_METRICS_PATH`; keep one.
- `pyproject.toml` has `ipykernel`, `nbformat`, `nbclient` unpinned in extras while `requirements.txt` pins them; make extras and pins agree or add them to `check_consistency.py`.

#### S-18 — Lab A reporting caveat (P2)
- **Evidence:** ADR-011 selects Duan smearing (factor 1.471) on `policy_validation` by smallest absolute workload bias (-2.42%), and MAE rises from 176.6 s to 185.7 s. That is a selection made on the same block it is then reported on.
- **Fix:** label the -2.42% as "selected on policy validation", not "validated". The final-test number is the validation. Say so in the report.

---

## 4. Suggested order of work

1. **Human first:** answer D-1 to D-4.
2. **Wave 0 (before any final-test discussion):** S-01, S-02, S-04, S-05, then S-03 (with rehearsal on `policy_validation`), then S-06.
3. **Wave 1:** S-07, S-08, S-09, S-10, S-11.
4. **Wave 2:** S-13, S-14, S-15, S-12 (notebook 07 last), S-16, S-17, S-18.
5. **Only then:** human runs the single final evaluation, then `compute_release_decision`, then write the report around whatever the answer is.

---

## 5. What this review did not cover

- I did **not** open, load or summarise the sealed final-test data. Test runs executed the repo's own tests (which include the lock tests) with `-m "not final_test"`.
- `features.py` (1,132 lines), `train.py` (1,158), `shift.py` (724), `chaos.py` (711) and `unsupervised.py` (535) were reviewed through their tests, coverage, reports and spot reads, **not** line by line. Leakage-in-features and fit-scope checks deserve a dedicated pass by a second reader.
- Notebooks were inspected for structure and outputs, not re-executed.
- `deploy/vercel/` and the Phase 8 UI were not evaluated; they are already labelled unverified.
- No load or security testing beyond the API probes listed above.
- Dependency licences were not audited.

## 6. What is already good (keep it)

Pre-registered gates with a hashed `release_gates` block; honest `NO_DETECTABLE_SIGNAL` reporting and refusal to rescue it; development-only diagnostics; structured, typed validation errors with stable codes; deterministic tie-breaking by `record_id`; `small_batch_floor_zero` handling; no raw-payload logging; parametrised SQL; `yaml.safe_load`; pinned stack with runtime-version verification; 16 seeded drills that include two fixes that did not help; a consistency script wired into CI.
