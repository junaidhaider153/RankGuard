# RankGuard Provenance & Freeze Audit Record

> **Rule:** Never alter `artifacts/v1.0.0/freeze_manifest.json` or any of the nine frozen bundle artifacts after freeze. Any release-gate or re-freeze change (`v1.0.1`) requires a new ADR, a new freeze manifest, and explicit human-lead sign-off before opening the sealed holdout split `[32950, 41188)`.

## Baseline Tag & Commit (`S-01`)

| Field | Value |
| :--- | :--- |
| **Annotated Tag** | `pre-final-test` |
| **Baseline Commit (full)** | `086f699aaed861230c52f451400866cc8232e3ba` |
| **Baseline Commit (short)** | `086f699` |
| **Author** | `Junaid Haider <junaidhaiderofficial1@gmail.com>` |
| **Freeze Manifest Version** | `v1.0.0` (`2026-11-30T21:02:25.393066+00:00`) |
| **Freeze Manifest SHA-256** | `a984afbff28ae66f2091d9140f608a56f374aba7e80924d8dee685c2f66ea88b` |
| **Dataset SHA-256** | `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8` |
| **Split Manifest SHA-256** | `7f2755147a1611f5fe8c8fe241c7de9c60da9aed183f1196b0053844a59bbca2` |
| **Release Gates SHA-256 (`v1.0.0`)** | `96d482f67238f8c8872512336b7f1335aaedd282de4cac1044c7706b93afa972` |

## Pre-Registration Anchor (`v1.3` Planning Kit)

Because `.git` was initialized after Phases 1–6 and Stage 7A ran, Git history alone cannot establish that `ADR-009`, `ADR-010`, and the Signal Gate specification preceded Phase 3 execution. Pre-registration evidence rests on the immutable external v1.3 planning kit combined with the unchanged `ADR-009` / `ADR-010` rule text:

| Artifact | Status / Digest |
| :--- | :--- |
| **Planning Kit Archive** | `rankguard-antigravity-v1_3.zip` *(not stored inside this repository archive)* |
| **Planning Kit SHA-256 (Gap Sweep v2 ref)** | `a320a3f4…ab22` *(full 64-hex SHA-256 pending external archive verification; combined with the `ADR-009` / `ADR-010` diff, this serves as the pre-registration anchor)* |

## Chronological Provenance Note

1. Phases 1–6 and Stage 7A (`dev_error_analysis.json`, `freeze_manifest.json`) were initially executed prior to `.git` initialization, so Commit `086f699` (`pre-final-test`) snapshots `ADR-009` / `ADR-010`, the Signal Gate implementation, frozen `v1.0.0` artifacts, and `RANKGUARD_GAP_SWEEP.md` together under a single immutable baseline **post-dating** those Phase 2–4 development runs (while strictly **pre-dating** any `final_test [32950, 41188)` evaluation).
2. Under gap sweep item `S-01`, `get_git_commit_short()` fails loudly if `.git` is absent (unless `RANKGUARD_ALLOW_NO_GIT=1`), `reports/experiments.csv` carries real commit hashes (zero `"uninitialized"` rows enforced in CI and `scripts/check_consistency.py`), and `artifacts/v1.0.0/*` remains byte-identical to its frozen checksums.

## `reports/experiments.csv` Reconciliation (`55` vs `64` Rows & `provenance` Column)

1. **Why `55` rows vs `64` in baseline `086f699`:** Commit `086f699` (`086f699:reports/experiments.csv`) contained **`64`** rows (with `git_commit=uninitialized`). During `S-01` (`14c4583`), re-running and deduplicating by deterministic `run_id` removed **`9`** exact duplicate Phase 3 runs (`phase3_baseline`: `10 -> 5` `[-5]`; `phase3_adr009_check`: `4 -> 2` `[-2]`; `non_comparable_knn_subsample`: `2 -> 1` `[-1]`; `failed: InvalidParameterError`: `2 -> 1` `[-1]`), leaving **`55`** unique rows with `git_commit=086f699`.
2. **`provenance` column (`P1-11`):** Every row in `reports/experiments.csv` now carries `provenance`. All `55` pre-git `086f699` rows are marked `provenance=retroactive` (since `086f699` was assigned retroactively during `S-01`), whereas newly executed runs emitted by `src/rankguard/` record `provenance=live_git`.
