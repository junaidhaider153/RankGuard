# Development Roadmap — RankGuard

Weeks are relative to your start date; map them to the real InvoZone deadline (the brief suggests 8 weeks, ≈110–130 h). Marks are the assignment rubric (100). Each phase ends with an **exit gate** that must be green before the next phase starts (AGENTS.md).

| Phase | Week | Hours | Deliverables | Exit gate | Marks it feeds |
| :---: | :---: | :---: | :--- | :--- | :--- |
| 1 Bootstrap & sealed splits | 1 | 10–12 | `pyproject`, config, `data.py`, `validation.py`, manifests, sealing, Makefile, CI, availability contract | Verified acquire; `split_manifest.json`; final-test lock test; `test_data_contract.py` green | Provenance 6, Leakage 12 |
| 2 Audit, shift, features | 2 | 14–16 | Quality report, ≥ 8 charts, Population Shift Audit, `features.py`, 4 ablations + regime variants, leakage demo | fold-1 all-NaN test; batch-vs-single parity; hypotheses logged | EDA 8, Pipelines 10, Leakage |
| 3 Baselines & signal | 3 | 16–18 | 6 classifiers × 3 folds, curves, G0 null + verdicts, experiment log | Comparison table, ≤ 2 shortlisted, noise-aware tie rule applied | Models 12 |
| 4 Imbalance, tuning, calibration, policy | 4 | 16–18 | ≤ 72 tuning fits, imbalance comparison, calibrator, policy + sensitivity, queue CSV | Hand-checked policy tests; raw-vs-cal decision; binding-constraint note | Probabilities & policy 10, Models |
| 5 Labs A & B | 5 | 14–16 | Regression (incl. bias co-gate), clustering, SVD ablation, IsolationForest | Both labs frozen with artifacts | Regression 6, Unsupervised 6 |
| 6 Service, tests, drills | 6–7 | 30–34 | `predict/api/cli`, parity tests, benchmarks, 16 drills, monitoring, delayed labels, rollback | All 9 test groups green; parity ≤ 1e-6; incident log complete | Engineering 10, Incidents 10 |
| 7 Freeze, test once, handover | 8 | 10–16 | Freeze manifest, single final test, bootstrap CIs, slices, release decision, model card, report, ZIP with binaries, Colab repro | Test evaluated once; decision issued; another trainee reproduces | Interpretation 10 |
| 8 Showcase (optional) | post | 20+ | Supabase store, Vercel deploy, Next.js UI | Only if 1–7 green; deploy verified | — (portfolio) |

## Critical path & parallelism
`1 → 2 → 3 → 4 → freeze → 7`. Labs (5) and service skeleton (6) can start once Phase 2 pipelines are stable. Drills depend on `predict.py` and `monitor.py`.

## If you fall behind — cut in this order
1. Phase 8 entirely. 2. Optional comparison labs (GaussianNB, SVM), SMOTENC, quantile stretch, EXP-001. 3. Chart polish beyond the 8 required. **Never cut:** leakage experiment, freeze discipline, 16 drills (even if minimal), tests, honest report.

## Risk register
| Risk | Likelihood | Impact | Mitigation |
| :--- | :-: | :-: | :--- |
| No detectable ranking signal under the frozen split (measured preview) | **High** | Medium | G0 + honest `LIMITED PILOT`/`NO-GO`; full marks remain available; mentor Q1 |
| Temptation to peek at / tune against final test | Medium | **Critical** | Sealed files, lock, freeze manifest, AGENTS.md |
| Colab version drift breaks parity | Medium | High | Pins, bootstrap notebook that fails fast, clean-runtime reproduction in Week 8 |
| HGB all-NaN crash in fold 1 | Certain unless handled | High | ADR-007, dedicated test |
| Scope creep into UI before rubric work is done | Medium | High | Phase gating |
| Artifact binaries missing from submission (`.gitignore`) | Medium | High | `make handover` ZIP with binaries + checksums |
| Vercel bundle > 500 MB (serving stack ≈ 377 MB measured) | Medium | Low (optional) | Lean requirements, measure, fall back to local demo |

## Definition of done (v1.0.0)
All required phases and both labs complete; 16 drills reproduced; forbidden fields excluded by test; final test evaluated once and recorded; clean Colab CPU reproduction verified; dataset credited (Moro, Rita & Cortez, 2014, DOI 10.24432/C5K306); ≥ 12 decision-log entries; model card and release decision written; handover ZIP runs from the README.

---

## Implementation Reconciliation Addendum (`v1.0.2` / Post-Sweep `P0–P2`)

- **Pre-Final-Test Completion Status:** Phases 1–7 (`v1.0.0` -> `v1.0.1` -> **`v1.0.2`**) and Gap Sweep v2 items (`D-5`–`D-7`, `P0-1`–`P0-6`, `P1-1`–`P1-11`, `P2-1`–`P2-7`) are complete with **`22/22`** chaos drills (`D01–D22`), **`23`** decision-log entries (`ADR-001–ADR-023`), `87/87` SRS traceability, `317.37 MB` lean serving stack, `217.45 MB` OS RSS, signed `reports/chaos_scorecard.json`, and self-verifying `handover/rankguard-handover.zip` (`.github/`, `scripts/check_consistency.py`, `PROVENANCE.md`, binaries).
- **Final Evaluation Outcome (`ADR-021`):** Single-touch `final_test [32950, 41188)` evaluated cleanly (`reports/final_metrics.json` & `reports/release_decision.json` -> **`LIMITED PILOT`** under Decision `D-6`; `v1.0.2` locked unmodified; clean Colab `v1.0.2` capture optional); optional Phase 8 UI remains deferred (`ADR-013`).
