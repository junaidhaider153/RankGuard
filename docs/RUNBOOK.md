# RankGuard Operational Runbook

## 1. Monitored Base-Rate Drift -> Intercept Recalibration Procedure (`S-09`)

RankGuard deliberately keeps **`auto_retrain_triggered` disabled** (`S-10` / ADR-016) so natural macro or seasonal prevalence shifts never silently mutate production probabilities without review.

### When to Trigger
Initiate a candidate intercept recalibration review **only when all of the following hold**:
1. Layer 3 delayed-outcome join has matured with `positives >= 200` (`monitoring.alerts.labeled_min_positives`).
2. Observed cohort prevalence diverges from `mean_calibrated_probability` by more than `3.0` percentage points (or Brier score degrades > `25%` relative to `policy_validation` `0.106312`), **without** severe covariate-rank inversion that warrants full feature/model retraining.
3. Layer 1/Layer 2 drift alerts on `job`/`education`/`previous` are verified as legitimate regime evolution rather than an upstream ETL defect.

### Step-by-Step Procedure (Human-Approved Gate)
1. **Audit cohort labels & parity:** Inspect `evaluate_delayed_outcomes` and `replay_natural_drift` outputs; confirm zero validation rejections or schema drift.
2. **Fit candidate calibrator offline (frozen base model):** Wrap the frozen `clf_pipeline` in `FrozenEstimator` (`CalibratedClassifierCV(method="sigmoid")`) strictly on a newly designated labeled calibration window (never mutating `artifacts/v1.0.0/` or `artifacts/v1.0.1/`).
3. **Evaluate merged reliability (`n >= 30` bins) & batched policy:** Verify Brier/log-loss improvement, confirm reliability bins have `n >= 30`, and run `evaluate_batched_policy_validation(..., batch_size=1000)` to inspect per-1,000-batch lift and EV break-even headroom.
4. **Human-Lead Approval Gate:** Document the shift evidence, before/after Brier, and new bundle SHA-256 hashes in `docs/decision_log.md` (new ADR) and update `configs/trusted_bundles.json`; obtain explicit human-lead sign-off before activation.
5. **Staged Activation:** Roll out via `POST /bundles/activate` (or `rankguard rollback`) with bearer auth (`RANKGUARD_ADMIN_TOKEN`) and monitor initial batches via `/health` and Layer 3 alerts.
