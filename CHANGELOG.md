# Changelog

## v1.0.2 / Pre-Final-Test Gap Sweep v2 (`D-5`–`D-7`, `P0-1`–`P0-6`, `P1-1`–`P1-7`)
- **Measurement-only candidate freeze `v1.0.2` (`D-5`, `ADR-020`):** Kept all `9/9` trained/calibrated/policy/schema/lab files byte-identical to `v1.0.0`/`v1.0.1` and replaced vacuous pooled/relative-Brier gates with `1,000`-row chunked `lift@20%` (`G-2`), chunked value uplift over random (`G-1`), `Brier Skill Score > 0` + slope/intercept diagnostics (`G-3`), and non-random heuristic comparators + documented `47.46%` prior-success limitation (`G-4`).
- **Operational, security & governance fixes (`P0-1`–`P0-6`, `P1-1`–`P1-7`):** Preserved historical `ADR-009`/`ADR-010`/`ADR-013` body text, centralized `ACTIVE_BUNDLE`, cleaned clean-install `hypothesis`/`.git`/verify-only quickstart blockers, slimmed serving imports (lean serve `317.37 MB` measured), moved admin auth checks ahead of IP-scoped failure rate limits, downgraded `v0.9.0` to `drill_only` with truthful `C=0.5` metadata (`D-7`), eliminated circular parity & static chaos checks (`reports/chaos_scorecard.json`), switched bundle loading to single-read `BytesIO` verification (`docs/THREAT_MODEL.md`), replaced D-4 with `D-6` conditional outcome templates, enforced signed `final_test_authorization.json` + external sealed lock (`P1-5`), removed filesystem paths from unauthenticated `/health` / `503` responses, and reconciled doc pins, `v1.0.2` latency benchmarks, and OS process RSS (`217.45 MB`).

## v1.0.1 / Wave 0–2 Hardening (`S-01`–`S-15`, pre-final-test)
- **Frozen candidate `v1.0.1` (`D-1`/`D-2`/`ADR-019`):** Measurement-only re-freeze keeping all 9 `v1.0.0` model, schema, policy, and reference binaries byte-identical while tightening `release_gates.bootstrap.n_resamples` (`200 -> 2,000`), aligning `LIMITED PILOT` gate wording (`ap_ci_lower > random_ap` AND `lift@20% CI lower > 1.0`), adding automated slice-collapse & feature-contract audits, and verifying `evaluate_frozen_split` via full rehearsal on `policy_validation [28831, 32950)` (`reports/rehearsal_metrics.json`).
- **Process & lock integrity (`S-01`, `S-02`, `S-04`, `S-06`):** Established Git baseline (`pre-final-test` at `086f699`, `PROVENANCE.md`), sealed final-test relocation + two-phase single-touch lock + `.agents/rules/sealed-data-lock.md`, exact-byte preservation via `.gitattributes` (`artifacts/** -text`) alongside `write_json_lf()` for generated JSONs, external trusted-root SHA-256 pinning (`configs/trusted_bundles.json`), and `docs/THREAT_MODEL.md`.
- **Service, monitoring & persistence hardening (`S-07`–`S-11`):** Added API payload bounds + `1 MiB` streaming body middleware + `allow_capacity_override=false`, atomic `BundleManager` swap & factory-only `create_app()`, merged `< 30`-row reliability bins, `train+cal` monitoring reference + disabled auto-retraining (`docs/RUNBOOK.md`), and SQLite WAL/FK/retention cleanup CLI (`cleanup-telemetry`).
- **Governance & CI (`S-13`–`S-15`, `S-12`):** Accepted `ADR-005`–`ADR-018` with UTC timestamps (`ADR-009`/`ADR-010` bodies verbatim), mapped `87/87` SRS IDs (`docs/traceability_matrix.md`), added Windows + Ubuntu CI matrix (`--cov-fail-under=77`, `pip-audit`, SHA-pinned actions, `.github/dependabot.yml`, portable `Makefile clean`), and added `docs/VERSIONING.md`, `docs/MODEL_CARD.md`, `docs/REPRODUCTION_LOG.md`, `reports/FINAL_REPORT.md` (with pre-committed D-4 statements), and unexecuted `notebooks/07_frozen_final_evaluation.ipynb`.

## v1.0.0 (Phases 1–7 Implementation & Initial Freeze, `2026-11-30`)
- **Implemented `src/rankguard/` package:** Data acquisition & contract verification (`data.py`, `validation.py`), leakage-free Set A/B pipelines (`features.py`), forward-fold Signal Gate & bounded tuning (`signal.py`, `train.py`), held-out sigmoid calibration & 20% EV/capacity policy (`calibrate.py`, `policy.py`), Lab A `ridge_log1p` + Duan smearing (`regression.py`), Lab B `MiniBatchKMeans`/`TruncatedSVD`/`IsolationForest` (`unsupervised.py`), FastAPI + Typer CLI (`api.py`, `cli.py`, `predict.py`), SQLite telemetry (`storage/local_sqlite.py`), 16 chaos drills (`chaos.py`), 3-layer drift monitoring (`monitor.py`), reporting & release gates (`reporting.py`, `release.py`).
- **Executed Phases 1–7A:** Produced development reports, 16-row chaos scorecard (`16/16 pass`), rollback drill (`v1.0.0 <-> v0.9.0`), notebooks `00`–`06`, and immutable `artifacts/v1.0.0/` freeze.

## v1.3 (verification pass on v1.2 — planning kit)
- **Fixed:** notebook numbering — v1.2 left five slots for six required notebook families; canonical 00–07 list now in `docs/TDD.md` and `README.md`.
- **Fixed:** whole-file label totals removed from the TRD/analysis (final-test aggregates were derivable by subtraction); AGENTS rule added.
- **Fixed:** CI was red on an empty repo (`mypy src` exit 2, `pytest` exit 5): scaffold package + `tests/unit/test_repo_scaffold.py`.
- **Fixed:** deprecated `license = {file=...}` (setuptools removes support 2027-02-18) → SPDX `MIT` + `license-files`; removed retired ruff rule `PD901`.
- **Added:** `scripts/check_consistency.py` (pins, Python window, partition/fold bounds, tuning arithmetic, notebooks, totals hygiene, ADR numbering) wired into CI/Makefile/tests.
- **Added:** cross-platform `scripts/make_handover.py` (no `zip` binary; includes git-ignored binaries + checksums); Makefile `PYTHON` no longer assumes `python3.12`.
- **Added:** runtime-version verification of bundles (SRS SVC-011, config `bundle:`); phase-scoped "Read:" lines and no-stub boundaries in the master prompt; READMEs marking `reports/preview/` and `scripts/preview/` read-only.
- **Verified, unchanged:** LICENSE (MIT) and CC BY citation; pins identical across `requirements*.txt`/TRD/pyproject; preview outputs independent of rows ≥ 32950.
- **Rejected:** pinning Python 3.11 "for Vercel" (Vercel offers 3.12/3.13/3.14 only).

## v1.2 (reviewer changes)
Precedence hierarchy, LICENSE, Makefile, CI workflow, handover map, cross-reference fixes.

## v1.1
Measured dataset analysis, SRS/ARCHITECTURE/ROADMAP/RESEARCH_NOTES, pre-registered signal gate and regime policy, verified pinned stack.
