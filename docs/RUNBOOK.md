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

## 2. Monitoring Reference Policy & Alert Severity/Owner Matrix (`S-10`)

- **Reference window separation & hash pinning (`P2-2`):** Drift monitoring uses `reports/monitoring_reference_stats.json` (`train + calibration [0, 28831)`, labeled `monitoring_only_not_for_training`) pinned by SHA-256 in `configs/trusted_bundles.json` (`load_verified_monitoring_reference_stats`), and `BundleManager.reference_stats` is read-only after bundle verification so `2009` prior-contact ramp-up is represented without touching `artifacts/v1.0.0/` or mutating reference baselines at runtime.
- **Near-constant numeric columns:** Columns with reference mode share `>= 0.90` (`previous == 0`, `pdays == 999`) use a binary `mode` vs `non_mode` JSD/TVD test (`near_constant_consecutive_batches`) instead of degenerate quantile PSI.
- **Auto-retrain policy:** `auto_retrain_policy = "disabled_by_design"` in every monitor and delayed-outcome report.
- **Alert sinks:** Structured warnings via Python logger `rankguard.monitor`, JSONL file sink (`reports/monitoring_alerts.jsonl` or `RANKGUARD_ALERT_LOG_PATH`), and best-effort HTTPS POST (`https://` only; non-HTTPS / `file://` schemes rejected) via `RANKGUARD_ALERT_WEBHOOK_URL`.

| Rule | Severity | Owner | Trigger | Operator Action & SLA |
| :--- | :--- | :--- | :--- | :--- |
| `bundle_integrity` | `HARD_FAIL` | `ml_oncall` | Bundle fails SHA-256 / external trust root | Service returns `503`; rollback to verified prior freeze immediately (< 15 min) |
| `schema_row_rejections` | `WARN` | `data_eng` | Valid-envelope batch has rejected rows | Inspect `errors` breakdown; fix upstream schema/NaN/range feed (< 4 hr) |
| `missing_unknown_consecutive_batches` | `INVESTIGATE` | `data_eng` | Unknown delta `> +5 pp` for 2 batches (`>= 500` rows) | Audit upstream ETL category mapping before assuming genuine population shift (< 1 day) |
| `psi_consecutive_batches` | `INVESTIGATE` | `ml_oncall` | Continuous PSI `> 0.20` for 2 batches | Inspect feature quantiles & output score histogram; track cohort performance (< 1 day) |
| `near_constant_consecutive_batches` | `INFO` | `ml_oncall` | Binary mode JSD `> 0.05` on `previous`/`pdays` for 2 batches | Confirm whether prior-contact campaign cadence intentionally shifted; non-paging unless accompanied by Layer 3 drop |
| `labeled_ap_drop` / `labeled_lift_drop` | `RETRAIN_REVIEW` | `ml_lead` | `>= 200` delayed positives and `> 20%` drop vs baseline | Run offline diagnosis on dev/labeled cohort; initiate Section 1 recalibration or new candidate review (< 3 days) |

