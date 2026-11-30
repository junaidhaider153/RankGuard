---
trigger: model_decision
description: "Apply when writing or running splits, features, training, tuning, calibration, policy, evaluation, regression or unsupervised code, or when logging experiments and ADRs."
---
# ML experiment protocol

1. **Log every run** to `reports/experiments.csv` with the columns in `docs/TRD.md` §4.1 (run_id, git_commit, dataset_hash, split_version, feature_set/variant, preprocessing config, algorithm, hyperparameters, imbalance method, seed, fold scores, mean, spread, fit/predict seconds, peak memory, warnings, status, artifact path, decision). Failures are rows with `status=failed`, never omissions.
2. **Resume safely:** reuse a completed run only if data, split, config and code hashes all match (`run_id` = sha256 prefix).
3. **Metric orientation:** positive class is `y == "yes"` → 1. Primary ranking metric is `average_precision_score` (never trapezoidal PR-AUC). Always report per-fold values, not just means.
4. **Signal Gate G0 (ADR-010):** compute the random-score null for mean forward-fold AP; mark candidates `SIGNAL` / `NO_DETECTABLE_SIGNAL`; treat candidates within 1 null-SD of the best as tied and prefer simpler/faster/better-calibrated. Never chase the gate.
5. **Regime variants (ADR-009):** run `A_full`, `A_no_month`, `A_no_regime`; serve `A_no_regime` unless `A_full` wins by > 2 null-SD in mean AP and in ≥ 2 of 3 folds.
6. **Calibration:** base pipeline fitted on train only, wrapped in `sklearn.frozen.FrozenEstimator`; `CalibratedClassifierCV(method="sigmoid")` fitted on the calibration block only. Do not use `cv="prefit"`. Compare raw vs calibrated on policy validation (Brier, log-loss, reliability with bin counts) and report mean prediction vs observed rate per block.
7. **Policy:** capacity = `floor(fraction × N_valid)`; EV rule `100p − 5 > 0`; ties by ascending `record_id`; report which constraint binds.
8. **Lab A:** select on MAE; report total-workload bias for all candidates; choose bias handling on policy validation.
9. **Seeds:** fixed in config; a seed-sensitivity check is allowed, seed-hunting is not.
10. **Report prevalence** of every evaluated block beside every prevalence-dependent metric.
