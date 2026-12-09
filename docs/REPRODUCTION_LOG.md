# RankGuard Clean CPU Reproduction Log (`NFR-003`)

> **Requirement (`SRS NFR-003` / `NFR-007`):** A clean CPU runtime (fresh local venv or Google Colab CPU instance, `STORAGE_BACKEND=local`, zero secrets/paid services) installs the pinned stack from `requirements.txt`, passes bundle integrity and parity checks within `<= 1e-6`, and reproduces development scoring identically.

---

## 1. Exact Pinned Stack (Verified Against `requirements.txt` & `.python-version`)

- **Python:** `3.12` (`.python-version`: `3.12`)
- **Core Stack:** `scikit-learn==1.9.1`, `numpy==2.5.4`, `pandas==3.0.6`, `scipy==1.18.1`, `joblib==1.6.0`, `imbalanced-learn==0.14.2`, `fastapi==0.165.0`, `pydantic==2.14.4`, `uvicorn==0.54.0`
- **Active Bundle:** `artifacts/v1.0.2/` (manifests & `checksums.sha256` committed in Git with `.gitattributes` `artifacts/** -text` preserving byte-exact CRLF/LF bytes across OSes; binaries included in `handover/rankguard-handover.zip` via `make handover`)

---

## 2. Automated Verification Evidence Currently On Record

| Environment / Check | Command / Test | Result | Tolerance / Detail |
| :--- | :--- | :--- | :--- |
| **Bundle Parity (Offline Disk Pipeline vs Fresh API)** | `pytest tests/integration/test_model_parity.py` + `policy_validation` rehearsal | **PASS (`0.0` diff)** | `reports/rehearsal_metrics.json`: `parity_mode = "independent_offline_vs_fresh_api"`, `max_parity_diff = 0.0` (`<= 1e-6`), `hard_failures = 0` |
| **Cross-OS Byte Preservation Check** | `test_write_json_lf_and_gitattributes_and_frozen_checksums` (`tests/unit/test_repo_scaffold.py`) | **PASS** | `.gitattributes` `artifacts/** -text` preserves verbatim bundle bytes (including historical CRLF JSONs in `v0.9.0`/`v1.0.0`); new manifests/JSONs use `write_json_lf()` |
| **Clean Acquisition & Split Check** | `rankguard acquire` + `pytest tests/unit tests/integration -m "not final_test"` | **PASS (`106 passed, 1 skipped` non-raw-CSV unit & integration tests)** | Raw UCI CSV absent post-sealing (`test_data_contract.py` raw test skipped); zero secrets (`STORAGE_BACKEND=local`), D15 OS process RSS `217.45 MB` (traced batch delta `1.25 MB`, `<< 8 GB`) |

---

## 3. Clean Colab / Fresh VM Reproduction Procedure

Execute inside a fresh Google Colab CPU runtime or clean local clone + handover archive extraction:

```bash
# 1. Extract handover bundle binaries (if running from clean Git checkout without artifacts/*.joblib)
# unzip rankguard-handover.zip -d /content/RankGuard
cd RankGuard

# 2. Verify Python 3.12 and install exact pinned stack
python --version
pip install -r requirements.txt
pip install -e .
pip check

# 3. Verify repo & frozen manifest integrity
python scripts/check_consistency.py
(cd artifacts/v1.0.2 && sha256sum -c checksums.sha256)

# 4. Run non-final-test parity & fast verification suite (development scope only)
export STORAGE_BACKEND=local
pytest tests/integration/test_model_parity.py
pytest tests/unit tests/integration -m "not slow and not needs_data and not final_test"

# 5. Re-run CLI vs BundleManager parity probe against policy_validation [28831, 32950)
python -c "
from rankguard.config import get_repo_root, load_configs
from rankguard.predict import BundleManager
from rankguard.reporting import evaluate_frozen_split
root = get_repo_root()
cfg, pol = load_configs()
mgr = BundleManager(bundles_root=root / 'artifacts', bank_cfg=cfg, policy_cfg=pol)
assert mgr.load('v1.0.2'), mgr.status_reason
res = evaluate_frozen_split(
    mgr, cfg,
    split='policy_validation',
    freeze_manifest_path=root / 'artifacts' / 'v1.0.2' / 'freeze_manifest.json',
    output_path=root / 'handover' / 'colab_repro_rehearsal.json',
)
assert res['operational_parity_audit']['max_parity_diff'] <= 1e-6
assert abs(res['classification']['average_precision'] - 0.1801459475739408) <= 1e-6
print('Colab parity PASS:', res['classification']['average_precision'], res['operational_parity_audit'])
"
```

---

## 4. Clean-Room Reproduction Capture (`S3-05` — No-`.git` Handover Archive)

- **Clean-Room Execution Date:** `2026-12-09T03:14:16Z` (local Windows 11, CPU-only Python `3.12.14`, fresh `.venv` outside workspace, zero `.git`)
- **Archive & Revision:** `handover/rankguard-handover.zip` (`198` files, `16` artifact binaries, `REVISION = e551fc9`, `.git exists: False`)
- **Recorded Verbatim Output:**
  ```text
  No broken requirements found.
  consistency OK
  v0.9.0: 10/10 OK
  v1.0.0: 10/10 OK
  v1.0.1: 10/10 OK
  v1.0.2: 10/10 OK
  96 passed, 22 deselected, 7 warnings in 93.77s (0:01:33)
  ```
- **Hosted Colab Note (`NFR-003`):** Local clean-room CPU reproduction from the `.git`-free handover archive is verified above (and local host-process serving persistence is recorded in §5 below); external hosted Google Colab execution remains waived in `configs/srs_waivers.json` with this real clean-room log attached.

---

## 5. Local Serving Persistence Drill (`8A` / `ADR-023`)

### 5.1 Host-Process Verification (`uvicorn --workers 1`, Executed `2026-12-09`)
> **Honest Scope Disclosure:** Docker Desktop / `docker` CLI / WSL is not installed on this Windows development host. The run below is a **host-process verification** of the exact container command (`uvicorn rankguard.api:create_app --factory --host 127.0.0.1 --port 8018 --workers 1`, `STORAGE_BACKEND=local`, persistent `LOCAL_SQLITE_PATH`, `RANKGUARD_SEALED_TEST_PATH` unset) — **not** a local Docker container build.

```text
Boot 1 /health: {"status": "ready", "model_version": "v1.0.2", "bundle_role": "production", "schema_version": "schema_v1.0.0", "policy_version": "policy_v1.0.0", "storage_backend": "local", "bundle_sha256_verified": true, "trusted_root_verified": true, "runtime_verified": true}
Boot 1 /predict: {"record_id": 0, "prediction_id": "bd2eaf09-d896-4762-a117-269a972c7c34", "subscription_probability": 0.10280516, "threshold_positive": false, "predicted_duration_seconds": 240.1072, "anomaly_warning": false, "warnings": [], "model_version": "v1.0.2", "schema_version": "schema_v1.0.0", "policy_version": "policy_v1.0.0"}
Boot 1 /predict-batch: {"valid_count": 5, "rejected_count": 0, "selected_count": 1, "capacity_limit": 1, "model_version": "v1.0.2"}
Boot 1 /bundles/activate: {"status": "ready", "model_version": "v1.0.1", "bundle_role": "production", "schema_version": "schema_v1.0.0", "policy_version": "policy_v1.0.0", "storage_backend": "local", "bundle_sha256_verified": true, "trusted_root_verified": true, "runtime_verified": true}
Boot 2 (post-restart) /health: {"status": "ready", "model_version": "v1.0.1", "bundle_role": "production", "schema_version": "schema_v1.0.0", "policy_version": "policy_v1.0.0", "storage_backend": "local", "bundle_sha256_verified": true, "trusted_root_verified": true, "runtime_verified": true}
Post-restart SQLite verified: prediction_logs=6, bundle_registry=2
```

### 5.2 Docker Compose Build & Persistence Verification (CI / Docker Host Slot)
- **Status:** `[PENDING EXECUTION ON UBUNTU CI / DOCKER HOST]` — Automated in `.github/workflows/ci.yml` (`docker-smoke` job on `ubuntu-latest`: `docker compose build`, `docker compose up -d`, `/health`, `/predict`, `/predict-batch`, `docker compose down` -> `docker compose up -d`, SQLite `/data/telemetry.db` persistence assertion). Paste verbatim CI / Docker host output below once executed on a Docker-enabled host.
