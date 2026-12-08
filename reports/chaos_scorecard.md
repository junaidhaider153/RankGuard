# RankGuard Chaos Scorecard (22 Seeded Failure Drills)

- **Seed:** `42` | **Total Drills:** `22` | **Passed:** `22/22`
- **Non-helpful attempted fixes (`fix_helped=False`):** `D05, D11`
- **Incident Log:** `reports/incident_log.csv` | **Postmortems:** `reports/postmortems.md`

| ID | Drill | Category | Fix Helped | Outcome | Impact Summary |
| :---: | :--- | :--- | :---: | :---: | :--- |
| D01 | 5% injected missing values | dirty_inputs | Yes | **PASS** | capacity=19 (floor(0.20*95)=19), 0 silent drops |
| D02 | Unseen categorical levels | dirty_inputs | Yes | **PASS** | 2/10 rows flagged unseen_category; probabilities finite |
| D03 | Broken schema (missing, extra, forbidden) | dirty_inputs | Yes | **PASS** | valid_count=0, rejected_count=3, 0 leaky scores served |
| D04 | Wrong types, ranges, non-finite, and invalid shape | dirty_inputs | Yes | **PASS** | 4/4 bad rows isolated; HTTP 200 returned with 0 valid rows |
| D05 | pdays=999 sentinel mistake vs decomposition | dirty_inputs | **No** | **PASS** | Did not materially lift AP (~0.000 within noise) — confirms ADR-008 honestly |
| D06 | Duplicate record_id in batch | dirty_inputs | Yes | **PASS** | Deterministic tie-break preserved; zero silent overwrite |
| D07 | Shuffled input column order | dirty_inputs | Yes | **PASS** | Parity diff 0.00e+00 <= 1e-6 |
| D08 | Extreme valid inputs (old age, rare levels, high history) | dirty_inputs | Yes | **PASS** | 0 valid rows dropped; anomaly warnings surfaced |
| D09 | 5% training label noise (clean policy_validation) | modeling_runtime | Yes | **PASS** | Delta AP = -0.0063 |
| D10 | Seeded prevalence shift (20% positive batch) | modeling_runtime | Yes | **PASS** | Brier reduction = +0.0130 |
| D11 | Covariate shift (20% job -> unknown) | modeling_runtime | **No** | **PASS** | Mode imputation worsened calibration/Brier; keeping 'unknown' distinct wins |
| D12 | Duration leakage trap + production exclusion | modeling_runtime | Yes | **PASS** | Zero production leakage possible; demo stamped |
| D13 | Overfitting deep tree vs regularized tree | modeling_runtime | Yes | **PASS** | Deep tree memorized train (gap=0.4361) |
| D14 | Invalid hyperparameter + corrupt artifact readiness 503 | modeling_runtime | Yes | **PASS** | Prevented serving corrupted probabilities |
| D15 | CPU resource pressure (max 1,000-row batch) | modeling_runtime | Yes | **PASS** | Process RSS 218.66 MB (traced delta 1.25 MB) << 8 GB budget |
| D16 | Delayed-label replay & natural drift | modeling_runtime | Yes | **PASS** | Natural drift alerts fired without triggering auto-retrain |
| D17 | rate_limit_starvation | security_governance | Yes | **PASS** | Attacker blocked with 429; admin succeeded (200) |
| D18 | fail_open_release_inputs | security_governance | Yes | **PASS** | Incomplete release metrics rejected before decision issue |
| D19 | toctou_bundle_swap | security_governance | Yes | **PASS** | Swapped artifact rejected prior to joblib deserialization |
| D20 | lock_file_deletion | security_governance | Yes | **PASS** | Synthetic re-access attempt blocked cleanly by FinalTestLockError |
| D21 | wrong_default_bundle | security_governance | Yes | **PASS** | Production load of v0.9.0 blocked; only allow_drill_only=True allowed |
| D22 | install_no_git | security_governance | Yes | **PASS** | Clean fail-loud RuntimeError when provenance metadata is absent |
