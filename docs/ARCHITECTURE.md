# System Architecture — RankGuard

Diagrams use Mermaid (rendered by GitHub / most IDEs). Component-level design is in `TDD.md`; contracts and formulas in `TRD.md`.

## 1. Context
```mermaid
flowchart LR
  UCI[(UCI Bank Marketing archive)] -->|HTTPS + SHA-256| ACQ[rankguard acquire]
  ACQ --> CORE[RankGuard core<br/>src/rankguard]
  CORE --> BUNDLE[(Versioned artifact bundle<br/>hash-verified)]
  BUNDLE --> API[FastAPI service]
  BUNDLE --> CLI[CLI batch scorer]
  MKT[Marketing ops] -->|batch of candidate contacts| API
  API -->|ranked queue + workload + warnings| MKT
  API --> TEL[(TelemetryStore<br/>SQLite default / Supabase optional)]
  TEL --> MON[Monitoring & drift]
  MON -->|alerts, rollback| BUNDLE
```

## 2. Row-position timeline and the sealed block
```mermaid
flowchart LR
  A["train  [0, 24712)<br/>EDA, folds, tuning, base fit, unsupervised"] --> B["calibration  [24712, 28831)<br/>sigmoid calibrator only"]
  B --> C["policy_validation  [28831, 32950)<br/>raw vs calibrated, threshold, policy, Lab A choice"]
  C --> F{{"freeze_manifest.json<br/>committed + gates hashed"}}
  F --> D["final_test  [32950, 41188)<br/>evaluated ONCE"]
  style D fill:#fdd,stroke:#a33
```
Forward folds inside train: `[0,10000)→[10000,14904)`, `[0,14904)→[14904,19808)`, `[0,19808)→[19808,24712)`. Month order (inferred): train ≈ May–Nov, calibration ≈ Nov–Apr, policy ≈ Apr–May.

## 3. Module view
```mermaid
flowchart TB
  subgraph Offline[Offline: local CPU / Colab]
    data --> validation --> features
    features --> shift & signal & train
    train --> calibrate --> policy
    features --> regression & unsupervised
    policy & regression & unsupervised --> evaluate --> reporting
    evaluate --> release
  end
  subgraph Runtime[Runtime]
    predict --> api & cli
    predict --> monitor
    chaos --> predict
    storage --> monitor
  end
  Offline -->|freeze| bundle[(artifacts/vX.Y.Z)]
  bundle --> predict
```

## 4. Batch scoring flow
```mermaid
sequenceDiagram
  participant C as Client
  participant A as api.py
  participant V as validation.py (contract gate)
  participant P as predict.py
  participant L as policy.py
  C->>A: POST /predict-batch (≤1000 rows)
  A->>V: envelope + per-row validation
  V-->>A: valid rows, errors[]
  A->>P: score valid rows (schema-name aligned)
  P-->>A: probability, duration, warnings
  A->>L: capacity = floor(f × N_valid); EV filter; tie by record_id
  L-->>A: rank, selected, policy_version
  A-->>C: results[], errors[], counts, capacity_limit, handling minutes
```

## 5. Freeze → single test → release
```mermaid
stateDiagram-v2
  [*] --> Development
  Development --> Frozen: freeze_manifest.json committed + human sign-off
  Frozen --> Evaluated: final test run once
  Evaluated --> Decided: release.py applies pre-registered gates
  Decided --> [*]: GO / LIMITED PILOT / NO-GO
  Evaluated --> Development: NOT ALLOWED (new version needs a new holdout)
```

## 6. Deployment views
| Mode | Components | Secrets |
| :--- | :--- | :--- |
| **Graded path** (local / Colab CPU) | package, CLI, FastAPI via TestClient or uvicorn, SQLite | none |
| **Showcase** (optional, Phase 8, unverified) | Next.js `web/` + FastAPI (Vercel, Python 3.12) + Supabase Postgres | server-side Supabase key only |

Bundle layout: `clf_pipeline.joblib · calibrator.joblib · reg_pipeline.joblib · anomaly_detector.joblib · feature_schema.json · policy.json · reference_stats.json · signal_gate_report.json · freeze_manifest.json · checksums.sha256`.

---

## Implementation Reconciliation Addendum (`v1.0.2` / Post-Sweep `P0–P2`)

> Preserves original `v1.3` architecture overview while reflecting the frozen `v1.0.2` runtime topology:

- **Bundle Layout & Trust Root:** Active default bundle directory is `artifacts/v1.0.2/` (resolved via `ACTIVE_BUNDLE` in `configs/trusted_bundles.json`), including `reg_metadata.json` alongside the 9 core artifacts above, with single-read `BytesIO` SHA-256 verification prior to deserialization (`docs/THREAT_MODEL.md`) and `v0.9.0` gated `drill_only`.
- **Monitoring & Sealed Test Boundaries:** Drift monitoring verifies SHA-256-pinned `reports/monitoring_reference_stats.json`, enforces read-only `BundleManager.reference_stats`, and restricts webhooks to `https://`. Sealed holdout `[32950, 41188)` requires `final_test_authorization.json` plus dual single-touch lock receipts (`load_final_test()`).
- **CI & Packaging Boundaries:** Cross-OS GitHub Actions (`.github/workflows/ci.yml`, packaged in `handover/rankguard-handover.zip`) runs `--cov-fail-under=80` fast / `--cov-fail-under=85` nightly full-dev gates, `lean-serve-smoke` on `requirements-serve.txt`, and verifies `v0.9.0`–`v1.0.2` manifest checksums plus `21`-column `experiments.csv` (`provenance`) integrity.
- **Local/Self-Hosted Deployment (`ADR-023`, `8A`):** The optional Vercel + Supabase cloud showcase in §6 above is **retired** (`deploy/vercel/` marked deprecated). Primary deployment is local/self-hosted Docker Compose (`Dockerfile`, `docker-compose.yml`, `.dockerignore`) running `uvicorn rankguard.api:create_app --factory --host 0.0.0.0 --port 8000 --workers 1` on `127.0.0.1:8000` with `STORAGE_BACKEND=local`, `LOCAL_SQLITE_PATH=/data/telemetry.db` on a persistent volume, read-only `./artifacts:/app/artifacts:ro`, non-root user, and zero cloud credentials.
