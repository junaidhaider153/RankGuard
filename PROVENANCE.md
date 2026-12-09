# RankGuard Provenance & Freeze Audit Record

> **Rule:** Never alter `artifacts/v1.0.0/freeze_manifest.json` or any of the nine frozen bundle artifacts after freeze. Any release-gate or re-freeze change (`v1.0.1`) requires a new ADR, a new freeze manifest, and explicit human-lead sign-off before opening the sealed holdout split `[32950, 41188)`.

## Baseline Tag & Commit (`S-01`)

| Field | Value |
| :--- | :--- |
| **Annotated Tag** | `pre-final-test` |
| **Baseline Commit (full)** | `086f699aaed861230c52f451400866cc8232e3ba` |
| **Baseline Commit (short)** | `086f699` |
| **Author** | `Junaid Haider <junaid@users.noreply.github.com>` |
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

## Final Evaluation Record (Single-Touch `v1.0.2`, `S3-04`)

| Field | Value |
| :--- | :--- |
| **Evaluated Baseline Commit** | `453665d` (`453665d124f6d43e887059333cff0c703435fa29`) |
| **Final-Evaluation Results Commit** | `7897a6a` (`7897a6ad424761edd3bf07b570ceb258f0051712`) |
| **Frozen Bundle Version** | `v1.0.2` (`ADR-020`) |
| **Freeze Manifest SHA-256 (`v1.0.2`)** | `afe4cdeeb76756d6c6725c0b7572634b4a460ab5f9ae8215a59252996b39fd58` |
| **Release Gates SHA-256 (`v1.0.2`)** | `2a6712f855adcf21f7d640f16b0891457ec84502f5e2a2e4db6474cc7620ea33` |
| **Committed Attestation Path** | `artifacts/v1.0.2/final_test_authorization.json` *(passed explicitly via `authorization_path=`)* |
| **Attestation SHA-256** | `724e7da533195f6b1176d7c29e43a243463ab9800331ea1409561b289d6e05ff` |
| **`reports/final_metrics.json` SHA-256** | `a2c3ff0d85b1d388b9c64843c1abdbe6518dba5ecd7f8b695aef26d8c5a165ab` |
| **`reports/release_decision.json` SHA-256** | `2784d6ca2d3892783c3d4d3afe2177427290ceef3aae3b666c5f62d6aea93e6e` |
| **`reports/final_test_access_log.json` SHA-256** | `26445fb722c5f3660f4a71ea9a81d6cbb453f0e1658c4f6a8e4013553f1d66d0` |
| **`data/manifests/.final_test_consumed.json` SHA-256** | `680cf52f4b26b030589b955d3985133afb4d0e999b25ec129f355c801156bee5` |
| **Operator / Approver** | `Junaid (Human Lead)` |
| **Single-Touch Decision** | `LIMITED PILOT` (`ADR-021`, `ADR-022`, `reports/release_decision_addendum.md`) |

- **Exact Invocation Used:** Executed via a single PowerShell + `.venv\Scripts\python.exe` script with `$env:RANKGUARD_SEALED_TEST_PATH` pointing to the external sealed `final_test.parquet` outside the workspace, writing `artifacts/v1.0.2/final_test_authorization.json` and immediately calling `evaluate_frozen_split(mgr, cfg, split="final_test", allow_final_test=True, freeze_manifest_path=Path("artifacts/v1.0.2/freeze_manifest.json"), authorization_path=Path("artifacts/v1.0.2/final_test_authorization.json"), purpose="single_frozen_final_evaluation_v1_0_2")` followed by `compute_release_decision(...)`. `notebooks/07_frozen_final_evaluation.ipynb` remains an unexecuted thin wrapper template for that same package path.
- **Sign-Off & Timing Disclosure (`1.4 s` gap between `19:41:53.7Z` and `19:41:55.2Z`):** After reviewing the pre-flight checks, the human lead (`Junaid`) manually approved and triggered a single execution script that wrote the committed attestation file (`artifacts/v1.0.2/final_test_authorization.json`) immediately prior to invoking the frozen single-touch evaluation. `final_test_authorization.json` is a plain JSON committed attestation (not a cryptographic signature).
