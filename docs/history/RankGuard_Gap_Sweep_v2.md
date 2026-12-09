## RankGuard Gap Sweep v2 (for Antigravity)

### 0. Rules for the agent

1. `AGENTS.md` wins. Present a plan, then work one item at a time.
2. Never touch `[32950, 41188)` or any `data/sealed/**` or `data/raw/**` file.
3. Never edit the nine hashed files or the freeze manifests of `v0.9.0`, `v1.0.0` or `v1.0.1`. Items tagged **RE-FREEZE** change a pre-registered gate, so they need a new version, a new ADR and human sign-off before the final-test touch.
4. After each item, paste real output of `check_consistency.py`, `ruff check`, `ruff format --check`, `mypy src` and `pytest -m "not final_test"`.

### 1. Previous sweep (S-01 to S-18): what holds up

- **Confirmed closed:**&#x20;
  - Bundle activation has bearer auth and rejects path traversal.
  - About 30 hostile inputs produced no 5xx, and the 1 MiB body cap works.
  - The atomic bundle swap and factory-only `create_app` work.
  - SQLite has WAL, foreign keys and a busy timeout.
  - Trust pins match for all three bundles, and trust is enforced by default.
  - `acquire` is refused after a freeze.
  - ADR-009 and ADR-010 bodies are byte-identical to the v1.3 planning kit.
- **Not actually closed:** several items below were claimed done but fail when run.

### 2. Decisions for the human lead (before the final touch)

- **D-5, gates (RE-FREEZE to v1.0.2):** decide on G-1 to G-4 below.
- **D-6, D-4 wording:** make the contingency statements conditional (see P1-4).
- **D-7, v0.9.0:** decide whether it stays a trusted rollback target.

### 3. P0 items

**P0-1. The release engine fails open and accepts the wrong evidence [R]**

- **Evidence:**&#x20;
  - `compute_release_decision` returned **GO** when fed `rehearsal_metrics.json` (`split=policy_validation`).
  - It returned GO again with `feature_contract_audit`, `slice_collapse_audit` and `hard_operational_or_parity_failures` deleted, because the code defaults to `{"passed": True}` or 0.
  - It returned GO with a forged `freeze_manifest_sha256`, `bundle_version` and `split`.
- **Fix:**&#x20;
  - Require `split == "final_test"`, `freeze_manifest_sha256` equal to the manifest being evaluated, and `bundle_version` equal to the freeze version.
  - Require every audit key to be present and raise on absence.
  - Treat `checked_slices == []` as inconclusive, not as a pass.
  - Add a negative test for each case.
- **Done when:** all three probes above raise `FinalTestLockError`.

**P0-2. Defaults still point at the superseded bundle [R]**

- **Evidence:**&#x20;
  - A fresh service reports `model_version: v1.0.0`, but the docs say v1.0.1 is the default.
  - `validation.DEFAULT_FREEZE_MANIFEST_PATH`, `calibrate.DEFAULT_ARTIFACTS_DIR`, `policy.DEFAULT_POLICY_ARTIFACT_PATH` and `.env.example` all say v1.0.0.
  - `compute_release_decision()` called without a path would use the v1.0.0 gates (200 resamples).
- **Fix:** derive one `ACTIVE_BUNDLE` constant from the trusted registry and remove the hard-coded defaults.
- **Done when:** `/health` shows `v1.0.1`, and a test fails if any default differs from `ACTIVE_BUNDLE`.

**P0-3. The quality gate you require before handover is red [R]**

- **Evidence:**&#x20;
  - `ruff check` fails with E501 at `tests/unit/test_labs.py:120`.
  - `ruff format --check` also fails.
  - Lines 119 and 121 of that file are the same assertion.
- **Done when:** both commands pass.

**P0-4. A clean install fails the README quickstart [R]**

- **Evidence:**&#x20;
  - `hypothesis` is imported by `tests/integration/test_api_bounds.py` but is missing from `requirements.txt`, so test collection errors on a fresh install.
  - Without `.git` (a handover ZIP or Colab), 9 of 92 tests fail because the S-01 guard raises.
  - `rankguard acquire` is refused in the shipped state, and `data/interim/` is git-ignored, so a fresh clone cannot rebuild `dev.parquet`.
- **Fix:**&#x20;
  - Pin `hypothesis` and add a check so `check_consistency` verifies every test import against the pins.
  - Add `rankguard acquire --verify-only` that rebuilds `dev.parquet` and compares hashes without touching manifests.
  - Make the git guard testable without `.git`.
- **Done when:** a clean venv plus an extracted ZIP runs the documented commands green.

**P0-5. The lean serving stack cannot import the API [R]**

- **Evidence:** in a venv built from `requirements-serve.txt` only, `import rankguard.api` raises `ModuleNotFoundError: matplotlib`. `policy.py` imports it at module top, and `import rankguard.api` pulls in imblearn, matplotlib, seaborn and pyarrow.
- **Fix:** lazy-import the plotting and training modules, slim `__init__.py`, and add a CI job that installs only the serve pins and imports the API.
- **Done when:** that job passes. The "377 MB lean" claim in the rules should then be re-measured.

**P0-6. Admin rate limit runs before authentication [R]**

- **Evidence:** 10 unauthenticated bad requests make the legitimate admin rollback return **429**. An attacker can lock out rollback during an incident.
- **Fix:** authenticate first, rate-limit failures per client IP, and never count failed attempts against the admin budget.

### 4. Gate design (RE-FREEZE candidates, decide before the touch)

- **G-1. The value gate is vacuous [R].** `offline_value_at_20pct_gt: 0.0`, but a random 20% queue earns 5,755 on `policy_validation`. Any model passes. Gate on value uplift over the random baseline instead.
- **G-2. The gate tests a policy the service can't run [C].** The gates use a pooled top-20% over 8,238 rows. The API caps batches at 1,000 and selects per batch, and your own README shows 1.63 vs 1.53 lift. Add a 1,000-row chunked evaluation and gate on it.
- **G-3. The Brier gate moves with the base rate [C].** The `+25%` threshold will trip on prevalence change alone. Use Brier skill score against a prevalence-only baseline, or calibration slope and intercept.
- **G-4. No non-random comparator [R].** On `policy_validation` the model's lift\@20% is 1.63, against 1.06 to 1.16 for the obvious rules (`poutcome==success`, `success>failure`, `previous>0`). The model wins, so reporting a baseline strengthens your case, but nothing reports or gates one. Also, 47% of prior-success customers (118 rows, 4× base conversion) miss the top-20% queue. State this in the model card as a limitation. It is **not** a pre-test fix.

### 5. P1 items

1. **v0.9.0 is a synthetic, trusted rollback target [R].** Its freeze manifest was regenerated on 12-06 with v1.0.0's `dev_metrics` and `release_gates` copied verbatim, though it ships a different classifier. Mark it `drill_only`, give it its own truthful metadata and block it from production activation.
2. **Parity audit is circular [C].** It compares `manager.score_batch` against an API built from the same `manager`, so the 0.0 diff is true by construction. Compare against the offline training pipeline instead. The chaos check is `"16/16" in text` on a static file, so re-run or hash it.
3. **Time-of-check/time-of-use on bundles [C].** Hashes are checked, then `joblib.load` re-opens the files. Read the bytes once, hash them, then load from `BytesIO`. Add this to `THREAT_MODEL.md`.
4. **D-4 statements are verdicts, not contingencies [C].** The "pre-committed" text declares NO-GO and a cause before the test. Meanwhile the same gates return GO on `policy_validation`. Rewrite them as one conditional template per outcome (GO, LIMITED PILOT, NO-GO).
5. **Final-test sign-off is a boolean [C].** `ALLOW_FINAL_TEST = True` in a notebook, with lock files inside the workspace that can be deleted. Require a committed `final_test_authorization.json` (freeze SHA, approver, UTC time) checked by `load_final_test`. Keep the sealed file outside the agent workspace.
6. **Information leak [R].** `/health` and the 503 `detail` return absolute filesystem paths to unauthenticated callers. Return a stable reason code and log the detail server-side.
7. **Docs contradict reality [R].**&#x20;
   - `REPRODUCTION_LOG` lists `fastapi 0.135.3`, `pydantic 2.13.2` and `uvicorn 0.44.0`, but `requirements.txt` pins 0.165.0, 2.14.4 and 0.54.0.
   - VERSIONING and the CHANGELOG say "LF-normalized" checksums, but 5 to 7 hashed JSON files per bundle still contain CRLF bytes. `-text` preserves them, which works, but the wording is wrong.
   - Test counts are stale: 92 collected here, versus 91 in the log.
   - `latency_benchmarks.json` is for v1.0.0, generated 11-30.
   - The "peak traced RAM 1.28 MB" figure is `tracemalloc`. Real process RSS is about 305 MB, still far under 8 GB, but record RSS.
8. **Traceability overstates coverage [R].**&#x20;
   - NFR-007 is "Covered" in the matrix but waived in `srs_waivers.json`, and the README quickstart fails (P0-4).
   - One test (`test_committed_deliverables…`) is the evidence for 14 requirements and the only evidence for 5 (DATA-004, MODEL-001, MODEL-004, CAL-004, SVC-010). It checks that files exist, not behaviour.
   - NFR-003's waiver cites a Colab log that is still `[PENDING]`.
9. **Handover ZIP is incomplete and stale [R].** It omits `scripts/`, `AGENTS.md`, `.agents/`, `PROVENANCE.md`, `.gitattributes` and `.gitignore`. Its own `Makefile check` target and the REPRODUCTION_LOG step 3 call a script that isn't inside. `reports/incident_log.csv` differs from the tree. It ships the stale `rankguard.egg-info`, and has no `dev.parquet`. Fix the include list and add a test that unzips and runs `check_consistency`.
10. **CI is absent from the archive.** There is no `.github/` anywhere, but the CHANGELOG claims a Windows and Ubuntu matrix, SHA-pinned actions, `pip-audit`, Dependabot and a nightly job. Restore it, or correct the claims. The original scaffold CI would also fail on the `hypothesis` import. Raise `--cov-fail-under` from 77 to about 85, since measured coverage is 88%.
11. **Provenance wording.**&#x20;
    - Git can't prove pre-registration, because the baseline commit post-dates the Phase 3 results. `PROVENANCE.md` admits this honestly, but README and AGENTS still say "committed before".
    - Record the SHA-256 of the v1.3 planning kit as the anchor (I computed `a320a3f4…ab22` on my copy). That anchor plus the ADR-009/010 diff is your real evidence.
    - `experiments.csv` has 55 rows, versus 64 in the last sweep. Explain the difference, and mark pre-git rows `provenance: retroactive`, since all carry `086f699`.

### 6. P2 items

- Restrict the alert webhook to `https://`. `urllib.urlopen` also accepts `file://`.
- Pin `reports/monitoring_reference_stats.json` by hash. It drives alerts but sits outside the freeze and trust roots, and `reference_stats` has a runtime setter.
- `typer` and `pyarrow` are optional extras but the console script and the data code need them. Declare them as core, or fail with a clear message.
- Replace the personal Gmail in `PROVENANCE.md` with a noreply address.
- Fill the notebook interpretation cells (README says S-16 is pending). Re-label the Duan smearing result (S-18) consistently.
- Add chaos drills D17 to D22 for the real defects found: rate-limit starvation, fail-open release inputs, the TOCTOU swap, lock-file deletion, a wrong default bundle, and an install with no `.git`.
- The planning docs (SRS, PRD, TRD, TDD and others) are byte-identical to the v1.3 kit, so nothing in them has been reconciled with the implementation.

### 7. Suggested order

Human decisions (D-5 to D-7) → P0-1, P0-2, P0-3 → P0-4 to P0-6 → gate re-freeze if chosen → P1 → final-test sign-off → run → report.