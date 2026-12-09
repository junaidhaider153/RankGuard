# Security Policy — RankGuard

## Model Artifact Trust Boundary (Pickle / Joblib Deserialization)

RankGuard model bundles (`artifacts/v*/clf_pipeline.joblib`, `calibrator.joblib`, `reg_pipeline.joblib`, `anomaly_detector.joblib`) use Python pickle/joblib serialization. **Deserializing untrusted pickle/joblib files executes arbitrary code.**

- **Never** load a bundle from an unverified source.
- Always verify every bundle against the pinned SHA-256 digests in [`configs/trusted_bundles.json`](configs/trusted_bundles.json) and `artifacts/<version>/checksums.sha256`.
- `BundleManager` enforces single-read `BytesIO` SHA-256 verification against the external trust root before deserialization and refuses runtime version mismatches (`docs/THREAT_MODEL.md`).

## Network & API Exposure

- Default Docker Compose deployment binds strictly to `127.0.0.1:8000:8000` (localhost only), runs as a non-root user (`rankguard`), mounts `./artifacts` read-only, and runs with `--workers 1`.
- `/health`, `/predict`, and `/predict-batch` are **unauthenticated** by design. `POST /bundles/activate` is disabled (`HTTP 404`) unless `RANKGUARD_ADMIN_TOKEN` is set, and uses constant-time bearer comparison with per-IP failure rate limiting.
- Before binding RankGuard to any non-localhost or LAN interface, place an authenticating reverse proxy (TLS + API key / bearer authentication) in front of the service.
- Outbound monitoring alert webhooks (`RANKGUARD_ALERT_WEBHOOK_URL`) are restricted strictly to `https://`.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories at <https://github.com/junaidhaider153/RankGuard/security/advisories/new> rather than opening a public issue. Include reproduction steps and affected commit/bundle versions.
