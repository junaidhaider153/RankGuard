# RankGuard Clean CPU Reproduction Log (`NFR-003`)

> **Requirement (`SRS NFR-003` / `NFR-007`):** A clean CPU runtime (fresh local venv or Google Colab CPU instance, `STORAGE_BACKEND=local`, zero secrets/paid services) installs the pinned stack from `requirements.txt`, passes bundle integrity and parity checks within `<= 1e-6`, and reproduces development scoring identically.

---

## 1. Exact Pinned Stack (Verified Against `requirements.txt` & `.python-version`)

- **Python:** `3.12` (`.python-version`: `3.12`)
- **Core Stack:** `scikit-learn==1.9.1`, `numpy==2.5.4`, `pandas==3.0.6`, `scipy==1.18.1`, `joblib==1.6.0`, `imbalanced-learn==0.14.2`, `fastapi==0.135.3`, `pydantic==2.13.2`, `uvicorn==0.44.0`
- **Active Bundle:** `artifacts/v1.0.1/` (manifests & LF-normalized `checksums.sha256` committed in Git; binaries included in `handover/rankguard-handover.zip` via `make handover`)

---

## 2. Automated Verification Evidence Currently On Record

| Environment / Check | Command / Test | Result | Tolerance / Detail |
| :--- | :--- | :--- | :--- |
| **Bundle Parity (`BundleManager` vs offline pipeline)** | `pytest tests/integration/test_model_parity.py` + `policy_validation` rehearsal | **PASS (`0.0` diff)** | `reports/rehearsal_metrics.json`: `max_parity_diff = 0.0` (`<= 1e-6`), `hard_failures = 0` |
| **Cross-OS Manifest SHA-256 Check** | `.github/workflows/ci.yml` (`ubuntu-latest` + `windows-latest`) & `test_write_json_lf_and_gitattributes_and_frozen_checksums` | **PASS** | LF line-endings (`S-04`) enforced by `.gitattributes` and `write_json_lf()` |
| **Clean Acquisition & Split Check** | `rankguard acquire` + `pytest tests/unit tests/integration -m "not final_test"` | **90 passed, 1 skipped** (local without `bank-additional-full.csv` cached in `data/raw/`; `nightly-full-data` runs full acquire) | Zero secrets (`STORAGE_BACKEND=local`), Peak traced RAM `1.28 MB` (`<< 8 GB`) |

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
(cd artifacts/v1.0.1 && sha256sum -c checksums.sha256)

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
assert mgr.load('v1.0.1'), mgr.status_reason
res = evaluate_frozen_split(
    mgr, cfg,
    split='policy_validation',
    freeze_manifest_path=root / 'artifacts' / 'v1.0.1' / 'freeze_manifest.json',
    output_path=root / 'handover' / 'colab_repro_rehearsal.json',
)
assert res['operational_parity_audit']['max_parity_diff'] <= 1e-6
assert abs(res['classification']['average_precision'] - 0.1801459475739408) <= 1e-6
print('Colab parity PASS:', res['classification']['average_precision'], res['operational_parity_audit'])
"
```

---

## 4. Clean Colab Capture Slot (Post-Sweep Final Handover)

- **Clean Colab CPU Execution Date:** `[PENDING FINAL HANDOVER PACKAGING AFTER S-16..S-18]`
- **Expected Assertion Targets:** `pip check` clean, `sha256sum -c checksums.sha256` `9/9 OK`, `max_parity_diff <= 1e-6`, `policy_validation` `AP == 0.180146`, `lift@20% == 1.631139`.
