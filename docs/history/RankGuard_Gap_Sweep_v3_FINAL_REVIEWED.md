# RankGuard — Gap Sweep v3 (FINAL)

**For:** Google Antigravity (agent) + Junaid (human lead)
**Reviewed:** `RankGuard_1.zip` (post-final-test state, bundle `v1.0.2`)
**Goal of this sweep:** close the project. Nothing here changes the model, the gates or the decision.

Legend: **[R]** = reproduced by running code or recomputing from stored files. **[C]** = from reading code or files.

---

## 0. Where the project stands

The single-touch final test ran **once** (`access_count = 1`, started 19:41:55Z, completed 19:42:08Z, 2026-12-08). Decision: **LIMITED PILOT**. I re-computed it from the stored metrics and the `v1.0.2` freeze manifest and got the same decision [R].

The engineering is done. What is left is **honest reporting and packaging**: four documentation and provenance items, plus two small mechanical ones.

## 1. Rules for the agent (read first)

1. `AGENTS.md` wins. Present a plan, wait for approval, work one item at a time.
2. **The sealed final test is consumed. Never call `evaluate_frozen_split(split="final_test")` again, and never load the sealed file.** A second touch invalidates the project.
3. **Do not modify, regenerate or re-save any of these:**
   - `reports/final_metrics.json`
   - `reports/release_decision.json`
   - `reports/final_test_access_log.json`
   - `data/manifests/.final_test_consumed.json`
   - `artifacts/v0.9.0` through `artifacts/v1.0.2`
   - `configs/trusted_bundles.json` pins for those bundles
4. Do not change gates, thresholds, weights, calibrators or the issued decision. Any fix to the model (recalibration, up-weighting `poutcome=success`) means a **new major version on a new holdout**. That is out of scope for this capstone.
5. After each item, paste real output of: `python scripts/check_consistency.py`, `ruff check src tests`, `ruff format --check src tests`, `mypy src`, `pytest tests/unit tests/integration -m "not final_test"`.

---

## 2. Ship-blockers (do these, then stop)

### S3-01 — The chunked-lift confidence interval is invalid, and it is published as PASS evidence **(P0, [R])**

**Evidence**
- `final_metrics.json` gives point estimate `chunked_lift = 1.305594`. The bootstrap for the same statistic has mean **1.550311** and CI **[1.43493, 1.666486]**. The CI lower bound is **above** the point estimate it is supposed to bound.
- Cause, from `reporting.moving_block_bootstrap_ci`: the 1,000-row chunk slices are applied to the **resampled concatenation** of random 200-row blocks. Each "chunk" then mixes five regimes and behaves like pooled selection. Pooled lift is 1.599, which is why the bootstrap mean sits near 1.55 instead of 1.31.
- Gate G-2 (`chunked_lift_at_20pct_ci_lower_gt = 1.0`) passed on that bound.
- The same number is printed beside the point estimate in `README.md` (via CHANGELOG), `CHANGELOG.md`, `reports/FINAL_REPORT.md` §7, and `docs/decision_log.md` ADR-021.

**Descriptive sensitivity from stored outputs only** (no sealed data touched, post-hoc, not a gate):
- The 8 full 1,000-row batches have lifts 1.554, 1.337, **0.756**, 1.168, 1.385, 1.227, 1.347, 1.452.
- Mean 1.278, t-interval about **[1.075, 1.481]**, n = 8, so it is thin.
- The final 238-row batch has lift 1.298.
- Conclusion: the lower bound still exceeds 1.0, so `LIMITED PILOT` is not overturned, but the margin is much smaller than the published CI suggests, and one batch fell below 1.0.

**Fix (disclosure plus a forward-looking code fix, no re-decision)**
1. Add **ADR-022 "Post-hoc statistical audit of the chunked bootstrap"**. It should state the defect, show both numbers (published CI and descriptive interval), and say the decision stands because the gate was evaluated exactly as pre-registered.
2. Add the same short note to `FINAL_REPORT.md` §7 and `MODEL_CARD.md`. Footnote every place `[1.43493, 1.666486]` appears: "bootstrap statistic mis-specified; see ADR-022".
3. In code, add a chunk-preserving mode (resample at the batch/chunk level, or compute chunk statistics on the original order first). Keep the legacy mode available so frozen evidence stays reproducible.
4. Add a unit test on synthetic regime-shifting data asserting the CI contains the point estimate.

**Done when:** ADR-022 exists, no document shows the CI without the caveat, the new test passes, and the SHA-256 of `final_metrics.json` and `release_decision.json` is unchanged.

---

### S3-02 — The issued statement is imprecise and omits the main finding **(P0, [R])**

**Evidence (all from `final_metrics.json` and `release_decision.json`)**
- The LIMITED PILOT template says "**value uplift or calibration stability** did not clear full-release thresholds". In fact G-1 (value uplift, +15,518.5) **passed**. Only **G-3 (Brier Skill Score = −0.12159)** failed.
- A one-line rule **beat the model** on the sealed holdout:

| Scorer | Chunked lift@20% | Chunked value uplift | Pooled lift |
| :--- | :---: | :---: | :---: |
| Model `v1.0.2` | 1.306 | +15,518.5 | 1.599 |
| `poutcome == success` | **1.438** | **+22,218.5** | **1.688** |

  On `policy_validation` the ordering was reversed (model 1.63 vs rule 1.15 pooled), so this is a regime reversal, not a stable ranking.
- The model misses **34.2%** (pooled) and **44.7%** (chunked) of prior-success contacts, a segment with 69.0% conversion.
- Lab A out of sample: MAE **665 s** (186 s on dev) and total workload bias **+180.7%**.
- Calibration: slope 0.50, intercept 0.186, mean prediction 0.133 against 30.8% prevalence.
- ADR-021 and the report table disclose most of this. The headline statement and the pilot recommendation do not.

**Fix (additive only; do not edit the verbatim D-6 text or `release_decision.json`)**
1. Create `reports/release_decision_addendum.md` with a **Factual addendum**:
   - Which gates passed and failed, exactly.
   - The heuristic comparison above.
   - The Lab A out-of-sample result.
   - The prevalence shift (12.0% to 30.8%).
2. Write a **pilot design** into `MODEL_CARD.md` §7 and `FINAL_REPORT.md` §7, with at least two control arms: random selection and the `poutcome == success` rule. Define success criteria in writing before any pilot. State that an intercept recalibration needs a new labelled window and a new bundle version.
3. State in `MODEL_CARD.md` that **Lab A workload forecasts are not fit for staffing or capacity planning** under regime shift.
4. Add a **"Result in one line"** to `README.md`, for example: *"LIMITED PILOT: ranking beat random, calibration skill failed, and a simple prior-outcome rule outperformed the model on the sealed holdout."*

**Done when:** the addendum exists and is linked from README, FINAL_REPORT and MODEL_CARD.

---

### S3-03 — The CI workflow is missing from the archive and your own test fails because of it **(P0, [R])**

**Evidence**
- There is no `.github/` in `RankGuard_1.zip`, in the working tree, or in `handover/rankguard-handover.zip`.
- `tests/unit/test_repo_scaffold.py::test_p19_handover_zip_complete_clean_and_passes_consistency` fails with `Missing from handover ZIP: .github/workflows/ci.yml`.
- `CHANGELOG.md`, `REPRODUCTION_LOG.md` and `ROADMAP.md` still claim a Windows + Ubuntu matrix, SHA-pinned actions, `pip-audit`, Dependabot and a nightly job. I cannot verify any of it.

**Fix:** if the folder exists in your repo, it was dropped when zipping (hidden folder). Re-zip including dot-folders, confirm both `.github/workflows/ci.yml` and `.github/dependabot.yml`, then re-run `make handover`. If it truly does not exist, recreate it and correct the claims.

**Done when:** that test passes and the CI badge or run link is in the README.

---

### S3-04 — The final run is not anchored in `PROVENANCE.md` **(P0, [R])**

**Evidence**
- `PROVENANCE.md` contains no mention of the evaluated commit (`453665d`) and no hashes for `final_metrics.json`, `release_decision.json`, the access log, the consumed receipt or the authorization file.
- `final_test_authorization.json` is inside the frozen directory `artifacts/v1.0.2/`. The code default is `configs/final_test_authorization.json`, which does not exist, so the run must have passed `authorization_path` explicitly.
- The authorization's `approved_utc` (19:41:53.7) is **1.4 s** before the first data access (19:41:55.2). That pattern looks like a file written by tooling immediately before the run, not a prior, deliberate approval. Please confirm what actually happened.
- `notebooks/07_frozen_final_evaluation.ipynb` is **unexecuted** (no outputs), yet the README names it as the evaluation path. There is no CLI command for the final evaluation, so the actual invocation is unrecorded.
- `validate_final_test_authorization` only checks JSON fields (`authorized`, SHA, version, `approved_by`). It is a plain file, not a signature, although the docstring and ADR wording say "signed".

**Fix (append to `PROVENANCE.md`; do not rewrite history)** a **"Final Evaluation Record"** table:
- Evaluated commit and freeze SHA.
- Authorization file path and SHA-256.
- SHA-256 of `final_metrics.json`, `release_decision.json`, the access log and the consumed receipt.
- The exact command or cell used, the operator, and one honest sentence on how and when the sign-off was given.
- Create git tag `final-evaluated` at the commit containing the results.
- Reword "signed" to "committed attestation" in docs and docstring.

**Done when:** the recorded hashes match the files byte for byte (`sha256sum`), and the tag exists.

---

### S3-05 — The NFR-007 evidence fails in the scenario it describes; NFR-003 is still pending **(P0 to close, [R])**

**Evidence**
- In an extracted copy with no `.git`, I ran the suite after a clean `pip install -r requirements.txt`: **113 passed, 2 failed, 1 skipped, coverage 91%**.
- The 2 failures are exactly the tests the traceability matrix lists as evidence for **NFR-007** ("run from README alone"):
  - `test_git_commit_provenance_in_extracted_archive_without_git` fails because the package builder needs `.git` to write `REVISION`.
  - The handover test fails on S3-03.
- `NFR-003` (clean Colab/VM reproduction) is still `[PENDING CLEAN COLAB RE-RUN ON v1.0.2]` and waived.

**Fix**
1. Make the builder accept an explicit `revision=` argument, falling back to an existing `REVISION` file. Make the two tests pass in an extracted tree with no `.git`.
2. Do **one** clean-room run on the handover ZIP (fresh VM or Colab): unzip, venv, `pip install -r requirements.txt && pip install -e .`, `pytest tests/unit tests/integration -m "not final_test and not needs_data"`, plus `sha256sum -c` on each bundle. Paste the real output and date into `docs/REPRODUCTION_LOG.md` §4.
3. Then either flip NFR-003 to covered-by-evidence or keep the waiver with the log attached.

**Done when:** the clean-room run is green with no `.git`, and the log slot is filled with real output.

---

## 3. Should-fix (quick, low risk)

**S3-06 — Wrong commit stamp in no-.git trees [R].** With no `.git` and no `REVISION`, `get_git_commit_short` returns the **baseline `086f699`** for any code revision (verified: it stamps `086f699` on this tree). Ship `REVISION` (the evaluated commit) in every package. Make the fallback return `<baseline>+unverified` instead of a plain hash.

**S3-07 — Documentation leftovers [R].**
- `docs/TRD.md` line 245 has two absolute Windows links (`file:///d:/RankGuard/...`).
- `ROADMAP.md` and `TDD.md` say "ADR-001–ADR-020", but ADR-021 exists (and ADR-022 will after S3-01).
- `AGENTS.md` §1.6 was **reworded after the freeze**. It's an honesty correction, but log it as one line in the CHANGELOG or an ADR ("wording only; no rule weakened").
- Move `RANKGUARD_GAP_SWEEP.md` and `RankGuard_Gap_Sweep_v2.md` into `docs/history/`.

**S3-08 — Archive hygiene [R].** `.coverage` is shipped in the archive root; exclude it in `make package`. FastAPI's test client warns that `httpx` usage is deprecated in favour of `httpx2`; pin or migrate before the next dependency bump.

---

## 4. Sweep v2 items: verified status

| Item | Status | How checked |
| :--- | :---: | :--- |
| P0-1 release engine fail-open / wrong evidence | **Closed** | Rehearsal metrics, deleted audit keys, forged SHA and bundle are all rejected; empty slice list returns NO-GO; stored decision reproduces |
| P0-2 stale default bundle | **Closed** | Fresh `/health` reports `v1.0.2`; all `DEFAULT_*` paths point to `v1.0.2` |
| P0-3 ruff/format failing | **Closed** | `ruff check`, `ruff format --check`, `mypy --strict` all clean in a fresh venv |
| P0-4 clean install breaks | **Mostly closed** | `hypothesis` pinned, `--verify-only` exists, 113 tests pass with no `.git`; 2 tests remain (S3-03, S3-05) |
| P0-5 lean-serve import | **Closed** | Venv from `requirements-serve.txt` only: API imports and `/health` is `ready` |
| P0-6 rate limit before auth | **Closed** | Admin succeeds after 12 bad attempts |
| G-1 to G-4 gates | **Closed in design**, with the S3-01 bootstrap defect |
| P1-1 v0.9.0 trusted rollback | **Closed** | `drill_only`; API activation returns 403; chaos drill blocks it |
| P1-2/3 circular parity, TOCTOU | **Closed** | Independent offline vs fresh-API parity; single-read `BytesIO` hashing |
| P1-6 path leak | **Closed** | Real failure returns only `missing_artifact` |
| P1-7 pin and wording errors in docs | **Closed** | Reproduction-log pins now match; "LF-normalized" wording removed |
| P1-9 handover completeness | **Closed** | 195 files, includes `scripts/`, `AGENTS.md`, `.agents/`, `PROVENANCE.md`, `dev.parquet`; not stale vs tree |
| P1-11 provenance column | **Closed** | 55 rows tagged `retroactive` |
| P2 chaos drills D17–D22 | **Closed** | `rankguard chaos-run` reports 22/22 live |
| P1-10 CI file | **Open** | See S3-03 |

---

## 5. Definition of done

1. S3-01 to S3-05 complete; S3-06 to S3-08 optional but quick.
2. All five checks green: `check_consistency`, `ruff check`, `ruff format --check`, `mypy src`, `pytest -m "not final_test"` (including in an extracted tree with no `.git`).
3. `sha256sum` of the four frozen result files unchanged from the values recorded in `PROVENANCE.md`.
4. `make handover` rebuilt **after** all edits (the handover currently matches the tree, but docs will change).
5. Git tag `final-evaluated` exists.

## 6. Not covered by this review

- No `.git` in the archive, so I could not verify any commit hash, the `pre-final-test` tag, or whether the authorization was committed before the run.
- I did not run the Windows leg, the CI jobs or Colab.
- The raw CSV and sealed file are absent by design, so the `needs_data` test, `acquire --verify-only` and a re-run of the final evaluation were not executed (and the last must not be).
- `features.py`, `train.py` and `unsupervised.py` were reviewed through tests and coverage, not line by line.

## 7. What is genuinely good (keep it)

Pre-registration discipline with the v1.3 planning kit as an external anchor (ADR-009/010 bodies verified identical); weights byte-identical across `v1.0.0`, `v1.0.1` and `v1.0.2`; one clean single-touch evaluation with a two-phase log; a fail-closed release engine; independent parity checks; 22 live chaos drills; honest negative results in ADR-021; and no post-hoc rescue of the outcome.

---

## 8. Deployment direction change — local/self-hosted, SendShield-style (NEW)

**Decision from Junaid:** RankGuard must run like the attached SendShield project. Do **not** deploy RankGuard to Vercel and do **not** use Supabase. The optional Vercel + Supabase showcase is no longer the target deployment direction.

### 8.1 Target operating model

Build and run RankGuard as a self-contained application on the user's own computer or server, using the same general operating pattern as SendShield:

- **Backend:** existing RankGuard FastAPI inference service, served with Uvicorn.
- **Frontend:** a locally served web interface for the RankGuard workflows. Reuse the existing API contracts; do not invent a second scoring implementation in the browser.
- **Persistence:** local SQLite for operational telemetry and bundle activation state. RankGuard already has `LocalSQLiteStore`; keep `STORAGE_BACKEND=local` and persist its database on a mounted host volume.
- **Packaging/runtime:** Dockerfile + Docker Compose, with a persistent named volume for SQLite and any other runtime-writable state that is genuinely required.
- **Access:** expose the service on localhost by default (for example, `127.0.0.1:8000:8000`), following SendShield's safe local-first default. Document how an operator can deliberately bind to a LAN interface if remote access is later required; do not expose it publicly by default.
- **Configuration:** `.env.example` plus environment-variable configuration. The normal local run must work with zero cloud credentials and no Supabase account.
- **Health:** Docker health check must call RankGuard's actual `/health` endpoint and report unhealthy/not-ready when the active bundle fails its existing readiness checks.
- **Restart and persistence:** container restarts must not erase telemetry, drift history, or the active bundle pointer. Use a named volume or explicit host bind mount for the SQLite directory.

### 8.2 Explicitly out of scope

- No Vercel frontend, Vercel Functions, Vercel Services, or Vercel deployment configuration as the supported runtime.
- No Supabase project, Supabase client, hosted Postgres, or Supabase `bundle_registry`.
- No cloud database or cloud storage dependency for ordinary local operation.
- No automatic retraining, recalibration, gate changes, policy/threshold/weight changes, or new final-test evaluation.
- Do not change the `LIMITED PILOT` decision or present the project as approved for unrestricted production use.
- Do not silently remove or rewrite the existing `deploy/vercel/` historical draft; mark it deprecated/not supported for the chosen deployment direction, or move it to clearly labelled historical documentation if appropriate.

### 8.3 Implementation requirements for the agent

1. First inspect the current RankGuard API, `LocalSQLiteStore`, configuration, CLI, and any existing UI assets. Reuse existing functionality rather than duplicating model or policy logic.
2. Add a production-oriented `Dockerfile` and `docker-compose.yml` comparable in simplicity to SendShield's. Use a pinned Python runtime compatible with the frozen bundle manifest and existing dependency pins. Do not upgrade scientific Python dependencies merely to make the container build.
3. The container must run the existing FastAPI app factory with Uvicorn (currently documented as `uvicorn rankguard.api:create_app --factory --port 8000`; bind to `0.0.0.0` inside the container).
4. Set `STORAGE_BACKEND=local` and configure `LOCAL_SQLITE_PATH` to a path inside the persistent volume. Confirm that the existing `bundle_registry` state, prediction logs, delayed outcomes, and drift reports survive container recreation.
5. Keep model bundles read-only inside the runtime container where practical. Preserve the existing SHA-256 verification, trusted-bundle rules, activation safeguards, and rollback behavior. Do not make the SQLite volume a substitute for model artifact integrity checks.
6. Serve the UI from the same local application/container where feasible, or document a separate local frontend service if the existing UI architecture requires it. The browser must call the local FastAPI API; no Vercel hosting or Supabase data path.
7. Provide `.env.example`, `.dockerignore`, startup instructions, stop/restart instructions, volume backup/restore guidance, and a clear note that deleting the persistent volume deletes operational telemetry and bundle-state records.
8. Add smoke/integration tests for container configuration and the local deployment path where practical. Verify `/health`, one valid `/predict` request, one `/predict-batch` request, and persistence across an application/container restart using safe non-final-test fixtures only.
9. Ensure the deployment path does not acquire or open the sealed final-test data and does not call `evaluate_frozen_split(split="final_test")`.
10. Update README Quickstart and RUNBOOK to make the local Docker Compose path the primary run/deployment method. Keep a direct Python/Uvicorn development path as an alternative.

### 8.4 Suggested operator workflow

```bash
# Configure (no cloud credentials required)
cp .env.example .env

# Build and start locally
docker compose up --build -d

# Check service readiness
# Open http://127.0.0.1:8000/health in a browser

# View logs
docker compose logs -f

# Stop without deleting persistent data
docker compose down
```

The exact frontend URL and any additional UI routes must be documented after they are implemented and tested. Do not claim a working dashboard exists until it has been verified.

### 8.5 Acceptance criteria

- `docker compose up --build` starts RankGuard successfully on a clean machine with Docker installed and no Vercel/Supabase credentials.
- The API health endpoint reports the expected active bundle and readiness state.
- A safe sample prediction and batch prediction work through the containerized API.
- Telemetry and active-bundle state persist after `docker compose down` followed by `docker compose up`.
- The default port binding is localhost-only.
- No runtime code path imports or requires Supabase or Vercel services.
- Existing unit/integration checks remain green, and all frozen result files and bundle artifacts retain their original SHA-256 hashes.
- The final-test access count remains exactly one; no sealed final-test file is opened.

**Priority:** Treat this as a packaging/runtime direction change, not a model-development phase. Complete S3-01 through S3-05 and the existing definition of done without weakening any freeze rule; implement this deployment direction as a separate, additive workstream after the agent presents a plan and receives approval under `AGENTS.md`.


---

### 8.6 Reviewer amendments to §8 (required corrections — added by Claude, tested against the current code)

Legend: **[R]** = reproduced by running code. **[C]** = from reading code or files. I could **not** run Docker (not available in my environment), so nothing about image builds, Compose or health checks has been verified. Every Docker claim the agent makes must come with pasted real output.

**A. Split §8 so the project can actually finish.**
- **8A (do this):** Dockerfile, `docker-compose.yml`, `.dockerignore`, health check, persistence test, README/RUNBOOK update. API only.
- **8B (optional, only if time remains):** the web UI. **There is no existing UI to reuse**: no `web/` folder exists and `deploy/vercel/` is only a README plus a draft JSON [C]. So §8.3(1) "inspect existing UI assets" finds nothing, and 8B is greenfield work.
- If 8B is built, keep it a minimal read-only page. It **must** show the `LIMITED PILOT` status and the S3-02 limitations (propensity ≠ uplift, offline simulation, invented economics, rule beat the model, Lab A not for staffing), as `.agents/rules/web-ui.md` requires. It must not read as an approval for production.
- Adding a UI framework or Node toolchain is a new dependency, so it needs human approval under `AGENTS.md` §4.

**B. Run exactly one Uvicorn worker (`--workers 1`) [R].**
- I ran two app instances sharing one SQLite file, which is what two workers are. After `POST /bundles/activate v1.0.1` on worker A: A served `v1.0.1`, **worker B kept serving `v1.0.2`**, and the registry said `v1.0.1`. Bundle state lives in each process's memory; the registry is only read at load.
- Set `--workers 1` in the container command, document why, and add a test. (A restart then correctly picks up the registry pointer: a new process served `v1.0.1` [R].)

**C. Model binaries are not in git, so a fresh clone cannot build the image [C].** `*.joblib` is git-ignored.
- Either bind-mount `artifacts/` **read-only** from the handover ZIP, or build from the extracted handover ZIP.
- `.dockerignore` must **not** exclude `artifacts/`.
- `.dockerignore` **must** exclude: `data/` (including `data/interim/dev.parquet`, `data/raw`, `data/sealed`), `.git`, `.env`, `handover/`, `.rankguard/`, `*.db`, `reports/figures`, caches. Leave `RANKGUARD_SEALED_TEST_PATH` unset in the container. The serving image needs none of the development or sealed data.

**D. Install only the serving stack, with the exact pins.**
- Use `requirements-serve.txt` plus `uvicorn==0.54.0` (the same pin as `requirements.txt`; the serve file has no ASGI server), then `pip install --no-deps .`. Do **not** use `requirements.txt`; it pulls matplotlib, seaborn, imbalanced-learn and pyarrow.
- Any Python **3.12.x** base image is fine. The runtime check compares only `python = "3.12"` (the full patch version is informational), and I loaded the bundle under 3.12.3 although it records 3.12.14 [C/R]. Pin the base image by digest.
- Verified: the serve-only venv starts, reports `ready`, and answers `/predict` with **no `.git` and no `RANKGUARD_ALLOW_NO_GIT`** [R], so the container needs neither.

**E. Container hardening.** Run as a non-root user. Only the SQLite directory is writable. Set an **absolute** `LOCAL_SQLITE_PATH` (for example `/data/telemetry.db`) on the named volume. `down` then `up` must keep the volume; **`down -v` deletes it**, so say so in the README.

**F. Health check.** `python:3.12-slim` has no `curl`. Use a Python one-liner with `urllib` against `http://127.0.0.1:8000/health`. `/health` returns 503 when the bundle is not ready, so the check goes unhealthy as required.

**G. Security before any non-localhost bind.** `/predict`, `/predict-batch` and `/health` have **no authentication** [C]. `/bundles/activate` is correctly disabled (404) unless `RANKGUARD_ADMIN_TOKEN` is set. Keep the default `127.0.0.1:8000:8000`. Before documenting a LAN bind, require a reverse proxy with authentication or an API key, and decide on CORS if a UI is served from another origin.

**H. Governance and cleanup (needed to keep the repo consistent).**
- Add **ADR-023: local self-hosted deployment supersedes ADR-013 (Vercel/Supabase showcase) and the Supabase part of ADR-004.** Do not edit the old ADR bodies; add a superseded-by status line only.
- Update `.agents/rules/web-ui.md`. It is Vercel/Supabase-specific today ("rollback state lives in Supabase", Vercel runtime limits).
- Update `configs/srs_waivers.json` reasons for `UI-001` and `UI-002`, which cite Vercel/Supabase, and regenerate `docs/traceability_matrix.md`.
- Remove the Supabase placeholders from `.env.example`. Mark `deploy/vercel/` deprecated.
- About 25 files mention Vercel or Supabase. Update README, RUNBOOK and ARCHITECTURE; leave historical docs as they are, with an addendum.
- Adjust anything that checks the Vercel draft: `scripts/check_consistency.py` and the test in `tests/integration/test_api_and_operational.py` reference it.
- Add `Dockerfile`, `docker-compose.yml` and `.dockerignore` to the `make_handover.py` include list and to the required-files list in `test_p19_handover_zip_complete_clean_and_passes_consistency`.
- Acceptance criterion "no runtime code path requires Supabase or Vercel" is **already true today** [C]. `api.py` only reads a `VERCEL` or serverless env var to disable activation; keep it or rename it to something generic.

**I. Combine with S3-05.** Run the clean-room reproduction (S3-05) on the Docker path as well, from the extracted handover ZIP, and paste the real output into `docs/REPRODUCTION_LOG.md`.

**J. SendShield.** It was not attached to this review, so I have not seen it. Tell the agent to read it for conventions only (structure, compose layout, health-check style), not to copy code or secrets, and to confirm its licence if anything is reused.

**Revised order of work:** S3-01 → S3-05 first, then 8A, then 8B only if time allows.
