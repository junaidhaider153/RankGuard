# RankGuard Versioning Policy (`docs/VERSIONING.md`)

RankGuard intentionally separates **five independent version namespaces** so documentation updates, Python library releases, immutable model freezes, schema changes, and policy economics changes never silently conflate incompatible contracts.

---

## 1. Version Namespace Registry

| Namespace | Current Value(s) | Authority / Location | When Incremented |
| :--- | :--- | :--- | :--- |
| **Package Version** (`rankguard`) | `1.0.0` | `pyproject.toml`, `src/rankguard/__init__.py` | SemVer release of Python package CLI, FastAPI service, and training/evaluation primitives |
| **Bundle / Freeze Version** | `v0.9.0` (`drill_only`), `v1.0.0`, `v1.0.1`, **`v1.0.2`** | `artifacts/<version>/bundle_manifest.json`, `freeze_manifest.json`, `configs/trusted_bundles.json` | Immutable snapshot of trained weights, schema, policy, reference stats, and pre-registered gates |
| **Feature Schema Version** | `schema_v1.0.0` | `configs/bank_marketing.yaml`, `artifacts/*/feature_schema.json` | Breaking or additive change to required/forbidden inputs or transformed column semantics |
| **Decision Policy Version** | `policy_v1.0.0` | `configs/policy_default.yaml`, `artifacts/*/policy.json` | Change to selection rule, capacity fraction, unit economics, tie-breaker, or handling-time constant |
| **Planning Docs Kit** | `v1.3` (archived at baseline `086f699`) | Historical header in `CHANGELOG.md` / planning docs | Frozen pre-implementation specification kit version (`v1.1` -> `v1.2` -> `v1.3`) |

---

## 2. Bundle Inventory (`artifacts/`)

All bundles under `artifacts/` are immutable once written and guarded by exact byte-for-byte SHA-256 checksums (`checksums.sha256` and `configs/trusted_bundles.json`). Notice that `.gitattributes` applies `artifacts/** -text` so Git preserves original bytes verbatim across OSes (including historical CRLF JSON files in `v0.9.0`/`v1.0.0`, while newly generated JSON files use `write_json_lf()`). Only manifests, checksums, and JSON metadata are committed to Git; `*.joblib` binaries are distributed inside `handover/rankguard-handover.zip` (`make handover`).

| Bundle | Created (UTC) | Purpose & Lineage | Status & Usage |
| :--- | :--- | :--- | :--- |
| **`v0.9.0`** | `2026-11-30T20:39:45Z` | **Drill-Only Bundle (`D-7` / `P1-1`).** Ships `LogisticRegression(C=0.5, max_iter=500, random_state=42)` (`8c3e92...`) + sigmoid calibrator (`52a8ee...`) with truthful `policy_validation` metrics (`AP = 0.180645`, `BSS = -0.009781`, `Lift@20% = 1.6615x`), sharing `schema_v1.0.0` and `policy_v1.0.0`. Marked `bundle_role = "drill_only"` and `production_eligible = false`. | **Blocked from production activation** (only usable when `allow_drill_only=True`) |
| **`v1.0.0`** | `2026-11-30T20:39:44Z` | **Original Candidate Freeze (Phases 1–6).** Frozen `LogisticRegression(C=0.1, class_weight=None)` on Set `A_no_regime` (`train [0, 24712)`), sigmoid calibrator (`calibration [24712, 28831)`), `ridge_log1p` + Duan smearing (`Lab A`), `IsolationForest` at `0.02` quantile (`Lab B`), and `expected_value_capped` policy (`capacity=0.20`), with `bootstrap.n_resamples = 200`. Held completely unmodified after initial freeze. | **Historical immutable baseline** (untouched after creation) |
| **`v1.0.1`** | `2026-12-06T12:21:15Z` | **Measurement-Only Re-Freeze (`D-1` / `D-2` / `ADR-019`).** All 9 model, schema, policy, and reference artifacts are byte-identical to `v1.0.0`; updates `release_gates` (`n_resamples = 2,000`, aligned `LIMITED PILOT` rule, live `no_go_criteria`). Held completely unmodified after `v1.0.2`. | **Prior immutable baseline** (untouched) |
| **`v1.0.2`** | `2026-12-06T18:25:24Z` | **Active Candidate Freeze (`D-5` `G-1..G-4` / `ADR-020`).** Measurement-only re-freeze of `v1.0.0`/`v1.0.1` (`9/9` artifacts byte-identical); gates on `1,000`-row chunked `lift@20% CI > 1.0`, chunked `value_uplift > 0`, `Brier Skill Score > 0`, and reports non-random heuristic comparators + `47.46%` prior-success limitation. | **Active target for final evaluation** and default `BundleManager` serving bundle |

---

## 3. Lifecycle Rules

1. **No in-place mutation:** Once `artifacts/<ver>/freeze_manifest.json` exists, neither the 9 hashed files nor `release_gates` may be modified.
2. **Measurement-only bump (`MINOR` / `PATCH`, e.g., `v1.0.0` -> `v1.0.1`):** Allowed strictly before touching `final_test [32950, 41188)`, with a new ADR (`ADR-019`) and human-lead sign-off, keeping weights and splits identical.
3. **Model/split change (`MAJOR`, e.g., `v2.0.0`):** Any refit across additional data blocks (`EXP-001`), hyperparameter change, or feature-contract revision requires a new major version (`v2.0.0`) and may not re-evaluate a previously consumed `final_test` holdout as an unbiased test.
