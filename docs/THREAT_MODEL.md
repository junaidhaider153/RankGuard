# RankGuard Artifact & Serving Threat Model

1. **Trust boundary:** Deployed binaries and manifests in `artifacts/<version>/` sit on writable runtime/volume storage, whereas `configs/trusted_bundles.json` (in git) and `RANKGUARD_TRUSTED_FREEZE_SHA256` (process environment) serve as external trust roots.
2. **Defended threats:**
   - **Corrupted or swapped `.joblib` / JSON artifacts** (blocked by SHA-256 verification before `joblib.load` unpickling).
   - **Time-of-check/time-of-use (TOCTOU) disk races during bundle loading (`P1-3`)** (defended in `BundleManager._build_loaded_bundle` via `read_and_hash_bytes`: each manifest and artifact is read **once** into memory, its SHA-256 digest is verified over that exact immutable `bytes` buffer, and `json.loads` / `joblib.load(io.BytesIO(raw_bytes))` deserializes strictly from memory without re-opening disk paths).
   - **Coordinated artifact + sibling manifest forgery** where an attacker replaces a `.joblib` pickle *and* updates `freeze_manifest.json` / `bundle_manifest.json` / `checksums.sha256` inside `artifacts/<version>/` (blocked because `BundleManager.load()` pins `freeze_manifest.json` against external hashes first and requires `bundle_manifest.json` to match `freeze_manifest.json`).
   - **Unauthenticated model swaps & path traversal** on `/bundles/activate` (blocked by constant-time bearer auth `RANKGUARD_ADMIN_TOKEN`, `^v\d+\.\d+\.\d+$`, containment check, and `freeze_manifest.json` allowlist).
3. **Not defended (out of scope):**
   - Full host or container root compromise where an attacker can alter both `configs/trusted_bundles.json` / environment variables (`RANKGUARD_TRUSTED_FREEZE_SHA256`) and running memory.
   - Asymmetric cryptographic provenance outside git/env (no runtime Sigstore/minisign enforcement without external KMS/HSM key custody).
   - Upstream PyPI supply-chain attacks or physical side-channel attacks on host CPU/RAM.
