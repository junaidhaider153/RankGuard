# RankGuard Postmortems (Phase 6 Chaos & Reliability Drills)

## Postmortem 1: Readiness Outage (HTTP 503) Under Corrupt Bundle Artifact (Drill 14)
- **Severity:** SEV-1 (Service Refuses Traffic Safely) | **Detection:** `GET /health` returned `503 Service Unavailable`.
- **Root Cause:** `calibrator.joblib` failed SHA-256 verification against `bundle_manifest.json` (`checksum_mismatch`).
- **Impact:** Zero corrupt probabilities served; `/predict` and `/predict-batch` blocked cleanly with HTTP 503.
- **Resolution & Prevention:** Rolled back active pointer via `rankguard rollback --to-version <prior>` after verifying target bundle checksums and runtime package compatibility (`SVC-011`). Added automated corrupt-artifact readiness test in `test_api_and_operational.py`.

## Postmortem 2: Temporal Regime Shift, Non-Helpful `unknown` Imputation & `duration` Leakage Trap (Drills 5, 11, 12)
- **Severity:** SEV-2 (Model Validity Risk) | **Detection:** Natural drift replay (`D16`), covariate shift (`D11`), and `D12` exclusion gate.
- **Root Cause:** Including post-call `duration` inflated forward AP by 9.3x (`0.491` vs `0.053`), while an attempted mode-imputation fix for `unknown` (`D11`) and `pdays=999` adjustment (`D05`) failed to improve AP/calibration on shifted blocks.
- **Impact:** Had `duration` shipped, production performance would collapse completely; mode-imputing `unknown` would erase an informative missingness signal.
- **Resolution & Prevention:** Enforced `FeatureContractError` in `PdaysSentinelTransformer` and `validate_inference_records` (`forbidden_field`), kept `unknown` distinct (`ADR-008`/Phase 2), and mandated consecutive-batch PSI/unknown alerts without automatic retraining (`OPS-005`).
