"""Atomic versioned bundle builder/loader, SHA-256 & runtime verification, and unified scorer."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from rankguard.config import (
    ACTIVE_BUNDLE,
    BankMarketingConfig,
    PolicyConfig,
    get_repo_root,
    load_configs,
    load_trusted_bundles,
    write_json_lf,
    write_text_lf,
)
from rankguard.features import (
    extract_categorical_vocab,
    inspect_cross_field_warnings,
    inspect_unseen_categories,
    resolve_feature_columns,
)
from rankguard.policy import PolicyRule, select_batch
from rankguard.regression import apply_bias_handling, compute_handling_minutes
from rankguard.storage.base import TelemetryStore
from rankguard.unsupervised import score_anomalies
from rankguard.validation import validate_inference_records

DEFAULT_BUNDLES_ROOT = Path("artifacts")
BUNDLE_VERSION_RE = re.compile(r"^v\d+\.\d+\.\d+$")
logger = logging.getLogger(__name__)

REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    "clf_pipeline.joblib",
    "calibrator.joblib",
    "reg_pipeline.joblib",
    "reg_metadata.json",
    "anomaly_detector.joblib",
    "feature_schema.json",
    "policy.json",
    "reference_stats.json",
    "signal_gate_report.json",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_and_hash_bytes(path: Path) -> tuple[bytes, str]:
    """Read `path` once into memory and return `(raw_bytes, sha256_hex)` to prevent TOCTOU."""
    raw = path.read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


def canonical_freeze_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 of a freeze manifest excluding self-hash field."""
    body = {k: v for k, v in manifest.items() if k != "freeze_manifest_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def collect_runtime_versions(packages: Sequence[str]) -> dict[str, str]:
    """Collect Python major.minor, full Python version, and runtime package versions."""
    v = sys.version_info
    versions: dict[str, str] = {
        "python": f"{v.major}.{v.minor}",
        "python_full": f"{v.major}.{v.minor}.{v.micro}",
    }
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def build_feature_schema(
    train_df: pd.DataFrame,
    cfg: BankMarketingConfig,
    *,
    variant: str = "A_no_regime",
    schema_version: str = "schema_v1.0.0",
) -> dict[str, Any]:
    """Build `feature_schema.json` from config and training `[0, 24712)` vocabularies."""
    resolved = resolve_feature_columns(cfg, feature_set="set_a", variant=variant)
    train_vocab = extract_categorical_vocab(train_df, resolved.categorical_columns)
    optional_regime = [c for c in cfg.features.regime_features if c not in resolved.input_columns]
    return {
        "schema_version": schema_version,
        "feature_set": cfg.features.default_served_set,
        "variant": variant,
        "required_columns": list(resolved.input_columns),
        "numeric_columns": [c for c in cfg.features.set_a.numeric if c in resolved.input_columns],
        "categorical_columns": list(resolved.categorical_columns),
        "optional_regime_columns": optional_regime,
        "forbidden_columns": sorted(set(cfg.features.forbidden_columns) | {"campaign"}),
        "strict_extra_fields": cfg.features.strict_extra_fields,
        "numeric_bounds": {k: list(v) for k, v in cfg.features.numeric_bounds.items()},
        "categorical_vocabularies": {col: sorted(levels) for col, levels in train_vocab.items()},
    }


def build_reference_stats(
    train_df: pd.DataFrame,
    cfg: BankMarketingConfig,
    *,
    variant: str = "A_no_regime",
    baseline_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build `reference_stats.json` strictly from training `[0, 24712)` data + dev baselines."""
    resolved = resolve_feature_columns(cfg, feature_set="set_a", variant=variant)
    n_bins = cfg.monitoring.psi_num_bins
    quantile_probs = np.linspace(0.0, 1.0, n_bins + 1)

    numeric_refs: dict[str, Any] = {}
    for col in ("age", "previous", "pdays"):
        vals = pd.to_numeric(train_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        edges = np.quantile(vals, quantile_probs).tolist()
        numeric_refs[col] = {
            "bin_edges": [float(x) for x in edges],
            "min": float(np.min(vals)),
            "median": float(np.median(vals)),
            "p95": float(np.quantile(vals, 0.95)),
            "max": float(np.max(vals)),
        }

    categorical_refs: dict[str, Any] = {}
    for col in resolved.categorical_columns:
        vc = train_df[col].astype(str).value_counts(normalize=True)
        categorical_refs[col] = {
            "distribution": {str(k): round(float(v), 6) for k, v in vc.items()},
            "unknown_rate": round(float(vc.get("unknown", 0.0)), 6),
            "null_rate": round(float(train_df[col].isna().mean()), 6),
        }

    y_bin = (train_df[cfg.dataset.target_column].astype(str) == cfg.dataset.positive_label).astype(
        int
    )
    return {
        "reference_partition": "train_[0,24712)",
        "rows": int(len(train_df)),
        "prevalence": round(float(y_bin.mean()), 6),
        "psi_num_bins": n_bins,
        "smoothing_epsilon": cfg.monitoring.smoothing_epsilon,
        "numeric_quantiles": numeric_refs,
        "categorical_distributions": categorical_refs,
        "baseline_performance": baseline_metrics or {},
    }


def finalize_bundle_directory(
    bundle_dir: Path,
    *,
    model_version: str,
    cfg: BankMarketingConfig,
    train_df: pd.DataFrame,
    policy_cfg: PolicyConfig,
    signal_report: dict[str, Any] | None = None,
    baseline_metrics: dict[str, Any] | None = None,
    variant: str = "A_no_regime",
) -> Path:
    """Write schema, reference stats, signal gate report, manifest, and SHA-256 checksums."""
    bundle_dir.mkdir(parents=True, exist_ok=True)

    schema = build_feature_schema(train_df, cfg, variant=variant)
    write_json_lf(bundle_dir / "feature_schema.json", schema)

    ref_stats = build_reference_stats(
        train_df, cfg, variant=variant, baseline_metrics=baseline_metrics
    )
    write_json_lf(bundle_dir / "reference_stats.json", ref_stats)

    if signal_report is None:
        p3_path = get_repo_root() / "reports" / "phase3_baseline_report.json"
        if p3_path.is_file():
            p3 = json.loads(p3_path.read_text(encoding="utf-8"))
            signal_report = {
                "signal_gate_g0": p3["signal_gate_g0"],
                "shortlist_decision": p3["shortlist_decision"],
                "served_variant": p3["served_variant"],
            }
        else:
            signal_report = {"status": "not_run"}
    write_json_lf(bundle_dir / "signal_gate_report.json", signal_report)

    artifact_hashes: dict[str, str] = {}
    checksum_lines: list[str] = []
    for fname in REQUIRED_BUNDLE_FILES:
        fpath = bundle_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Cannot finalize bundle: missing {fpath}.")
        digest = sha256_file(fpath)
        artifact_hashes[fname] = digest
        checksum_lines.append(f"{digest}  {fname}")

    manifest = {
        "model_version": model_version,
        "schema_version": schema["schema_version"],
        "policy_version": policy_cfg.policy.version,
        "created_utc": datetime.now(UTC).isoformat(),
        "runtime_versions": collect_runtime_versions(cfg.bundle.runtime_packages),
        "artifacts": artifact_hashes,
    }
    manifest_path = bundle_dir / "bundle_manifest.json"
    write_json_lf(manifest_path, manifest)
    checksum_lines.append(f"{sha256_file(manifest_path)}  bundle_manifest.json")
    write_text_lf(bundle_dir / "checksums.sha256", "\n".join(checksum_lines) + "\n")
    return bundle_dir


@dataclass(frozen=True)
class LoadedBundle:
    """Immutable, verified model/policy/schema snapshot for atomic swaps (S-08)."""

    active_version: str
    model_version: str
    manifest: dict[str, Any]
    clf_pipeline: Any
    calibrator: Any
    reg_pipeline: Any
    reg_metadata: dict[str, Any]
    anomaly_detector: dict[str, Any]
    feature_schema: dict[str, Any]
    policy_spec: dict[str, Any]
    reference_stats: dict[str, Any]
    vocab_sets: dict[str, set[str]]
    bundle_sha256_verified: bool
    trusted_root_verified: bool
    runtime_verified: bool
    bundle_manifest_sha256: str
    bundle_role: str = "production"


@dataclass(frozen=True)
class _BundleLoadError:
    reason: str
    active_version: str
    detail: str = ""
    bundle_sha256_verified: bool = False
    trusted_root_verified: bool = False
    runtime_verified: bool = False


class BundleManager:
    """Hash-verified, runtime-checked artifact loader and unified inference engine."""

    def __init__(
        self,
        *,
        bundles_root: Path | None = None,
        store: TelemetryStore | None = None,
        bank_cfg: BankMarketingConfig | None = None,
        policy_cfg: PolicyConfig | None = None,
        trusted_bundles: dict[str, dict[str, str]] | None = None,
        require_trusted_root: bool = True,
        allow_drill_only: bool = False,
    ) -> None:
        b_def, p_def = load_configs()
        self.bank_cfg = bank_cfg or b_def
        self.policy_cfg = policy_cfg or p_def
        self.bundles_root = bundles_root or (get_repo_root() / DEFAULT_BUNDLES_ROOT)
        self.store = store
        self.trusted_bundles = (
            trusted_bundles if trusted_bundles is not None else load_trusted_bundles()
        )
        self.require_trusted_root = require_trusted_root
        self.allow_drill_only = allow_drill_only

        self._swap_lock = threading.Lock()
        self._bundle: LoadedBundle | None = None
        self._status_reason: str = "not_loaded"
        self._fail_state = _BundleLoadError(reason="not_loaded", active_version="unknown")

    @property
    def ready(self) -> bool:
        return self._bundle is not None

    @property
    def status_reason(self) -> str:
        return "ready" if self._bundle is not None else self._status_reason

    @property
    def active_version(self) -> str:
        snap = self._bundle
        return snap.active_version if snap is not None else self._fail_state.active_version

    @property
    def bundle_sha256_verified(self) -> bool:
        snap = self._bundle
        return (
            snap.bundle_sha256_verified
            if snap is not None
            else self._fail_state.bundle_sha256_verified
        )

    @property
    def trusted_root_verified(self) -> bool:
        snap = self._bundle
        return (
            snap.trusted_root_verified
            if snap is not None
            else self._fail_state.trusted_root_verified
        )

    @property
    def runtime_verified(self) -> bool:
        snap = self._bundle
        return snap.runtime_verified if snap is not None else self._fail_state.runtime_verified

    @property
    def manifest(self) -> dict[str, Any]:
        snap = self._bundle
        return snap.manifest if snap is not None else {}

    @property
    def clf_pipeline(self) -> Any:
        snap = self._bundle
        return snap.clf_pipeline if snap is not None else None

    @property
    def calibrator(self) -> Any:
        snap = self._bundle
        return snap.calibrator if snap is not None else None

    @property
    def reg_pipeline(self) -> Any:
        snap = self._bundle
        return snap.reg_pipeline if snap is not None else None

    @property
    def reg_metadata(self) -> dict[str, Any]:
        snap = self._bundle
        return snap.reg_metadata if snap is not None else {}

    @property
    def anomaly_detector(self) -> dict[str, Any]:
        snap = self._bundle
        return snap.anomaly_detector if snap is not None else {}

    @property
    def feature_schema(self) -> dict[str, Any]:
        snap = self._bundle
        return snap.feature_schema if snap is not None else {}

    @property
    def policy_spec(self) -> dict[str, Any]:
        snap = self._bundle
        return snap.policy_spec if snap is not None else {}

    @property
    def reference_stats(self) -> dict[str, Any]:
        snap = self._bundle
        return snap.reference_stats if snap is not None else {}

    @reference_stats.setter
    def reference_stats(self, value: dict[str, Any]) -> None:
        with self._swap_lock:
            if self._bundle is not None:
                self._bundle = replace(self._bundle, reference_stats=value)

    @property
    def _vocab_sets(self) -> dict[str, set[str]]:
        snap = self._bundle
        return snap.vocab_sets if snap is not None else {}

    def _record_failure(self, err: _BundleLoadError) -> bool:
        logger.warning(
            "Bundle readiness failure version=%s reason=%s detail=%s",
            err.active_version,
            err.reason,
            err.detail or err.reason,
        )
        self._bundle = None
        self._status_reason = err.reason
        self._fail_state = err
        return False

    def _resolve_bundle_dir(self, version: str) -> Path:
        if not BUNDLE_VERSION_RE.fullmatch(version):
            raise ValueError(
                f"invalid_bundle_version: '{version}' must match ^v\\d+\\.\\d+\\.\\d+$"
            )
        root_resolved = self.bundles_root.resolve()
        candidate = (root_resolved / version).resolve()
        if candidate == root_resolved or not candidate.is_relative_to(root_resolved):
            raise ValueError(f"path_traversal_rejected: '{version}' escapes bundles_root")
        return candidate

    def _build_loaded_bundle(
        self,
        version: str | None = None,
        *,
        bundle_dir: Path | None = None,
        expected_freeze_sha256: str | None = None,
        require_trusted_root: bool | None = None,
        allow_drill_only: bool | None = None,
    ) -> tuple[LoadedBundle | None, _BundleLoadError | None]:
        """Verify manifests, checksums, and runtime, returning an immutable `LoadedBundle`."""
        chosen_version = version or (
            self.store.get_active_bundle_version() if self.store is not None else ACTIVE_BUNDLE
        )
        if bundle_dir is None:
            try:
                target_dir = self._resolve_bundle_dir(chosen_version)
            except ValueError as exc:
                msg = str(exc)
                code = msg.split(":", 1)[0].strip() if ":" in msg else "invalid_bundle_version"
                return None, _BundleLoadError(
                    reason=code,
                    detail=msg,
                    active_version=chosen_version,
                )
        else:
            target_dir = bundle_dir

        def _err(
            reason: str,
            *,
            detail: str = "",
            sha_ok: bool = False,
            trust_ok: bool = False,
            rt_ok: bool = False,
        ) -> tuple[None, _BundleLoadError]:
            return None, _BundleLoadError(
                reason=reason,
                detail=detail,
                active_version=chosen_version,
                bundle_sha256_verified=sha_ok,
                trusted_root_verified=trust_ok,
                runtime_verified=rt_ok,
            )

        freeze_path = target_dir / "freeze_manifest.json"
        bundle_manifest_path = target_dir / "bundle_manifest.json"
        enforce_trust = (
            self.require_trusted_root if require_trusted_root is None else require_trusted_root
        )
        env_freeze_sha = os.environ.get("RANKGUARD_TRUSTED_FREEZE_SHA256", "").strip()
        pinned_sha = (expected_freeze_sha256 or "").strip() or env_freeze_sha
        trusted_entry = self.trusted_bundles.get(chosen_version)

        if enforce_trust and not pinned_sha and trusted_entry is None:
            return _err(
                "untrusted_bundle_version",
                detail=f"no external trust root for '{chosen_version}'",
            )

        if enforce_trust and not freeze_path.is_file():
            return _err(
                "missing_trusted_freeze_manifest",
                detail=f"{freeze_path} required to verify trust root",
            )

        manifest_path = freeze_path if freeze_path.is_file() else bundle_manifest_path
        if not manifest_path.is_file():
            return _err("missing_manifest", detail=f"{manifest_path} not found")

        try:
            manifest_raw, manifest_file_sha = read_and_hash_bytes(manifest_path)
            manifest = json.loads(manifest_raw.decode("utf-8"))
        except Exception as exc:
            return _err("corrupt_manifest", detail=str(exc))

        trusted_ok = False
        if freeze_path.is_file() and (enforce_trust or pinned_sha or trusted_entry is not None):
            actual_canon_sha = canonical_freeze_sha256(manifest)
            if manifest.get("freeze_manifest_sha256") != actual_canon_sha:
                return _err(
                    "trusted_freeze_mismatch",
                    detail="freeze_manifest internal canonical digest mismatch",
                )
            freeze_file_sha = manifest_file_sha
            if pinned_sha:
                if pinned_sha not in (freeze_file_sha, actual_canon_sha):
                    return _err(
                        "trusted_freeze_mismatch",
                        detail=(
                            f"expected {pinned_sha[:12]} "
                            f"got file={freeze_file_sha[:12]} canon={actual_canon_sha[:12]}"
                        ),
                    )
            elif trusted_entry is not None:
                exp_file_sha = trusted_entry.get("freeze_manifest_file_sha256", "")
                exp_canon_sha = trusted_entry.get("freeze_manifest_sha256", "")
                if freeze_file_sha != exp_file_sha or actual_canon_sha != exp_canon_sha:
                    return _err(
                        "trusted_freeze_mismatch",
                        detail=(
                            f"'{chosen_version}' freeze_manifest "
                            "does not match committed trust root"
                        ),
                    )
            trusted_ok = True

        artifacts = manifest.get("artifacts", {})
        if not isinstance(artifacts, dict) or not artifacts:
            return _err(
                "corrupt_manifest",
                detail="missing 'artifacts' SHA-256 map",
                trust_ok=trusted_ok,
            )

        bm_data: dict[str, Any] | None = None
        bm_file_sha: str | None = None
        if manifest_path == bundle_manifest_path:
            if not isinstance(manifest, dict):
                return _err(
                    "corrupt_manifest",
                    detail="bundle_manifest must be an object",
                    trust_ok=trusted_ok,
                )
            bm_data = manifest
            bm_file_sha = manifest_file_sha
        elif bundle_manifest_path.is_file():
            try:
                bm_raw, bm_file_sha = read_and_hash_bytes(bundle_manifest_path)
                loaded_bm = json.loads(bm_raw.decode("utf-8"))
                if not isinstance(loaded_bm, dict):
                    return _err(
                        "corrupt_manifest",
                        detail="bundle_manifest must be an object",
                        trust_ok=trusted_ok,
                    )
                bm_data = loaded_bm
            except Exception as exc:
                return _err("corrupt_manifest", detail=str(exc), trust_ok=trusted_ok)
            if freeze_path.is_file() and bm_data.get("artifacts") != artifacts:
                return _err(
                    "bundle_freeze_manifest_mismatch",
                    detail="bundle_manifest artifacts differ from freeze_manifest",
                    trust_ok=trusted_ok,
                )

        is_drill_only = (
            manifest.get("bundle_role") == "drill_only"
            or manifest.get("production_eligible") is False
            or (bm_data or {}).get("bundle_role") == "drill_only"
            or (bm_data or {}).get("production_eligible") is False
            or (trusted_entry or {}).get("bundle_role") == "drill_only"
        )
        permit_drill = self.allow_drill_only if allow_drill_only is None else allow_drill_only
        if is_drill_only and not permit_drill:
            return _err(
                "drill_only_blocked",
                detail=f"bundle '{chosen_version}' is marked 'drill_only' and blocked in prod",
                trust_ok=trusted_ok,
            )

        for fname in REQUIRED_BUNDLE_FILES:
            if fname not in artifacts:
                return _err(
                    "missing_artifact_hash",
                    detail=f"'{fname}' absent from manifest",
                    trust_ok=trusted_ok,
                )

        verified_bytes: dict[str, bytes] = {}
        for fname, expected_sha in artifacts.items():
            fpath = target_dir / fname
            if not fpath.is_file():
                return _err(
                    "missing_artifact",
                    detail=f"{fpath} not found",
                    trust_ok=trusted_ok,
                )
            raw_bytes, actual_sha = read_and_hash_bytes(fpath)
            if actual_sha != expected_sha:
                return _err(
                    "checksum_mismatch",
                    detail=f"{fname} expected {expected_sha[:12]} got {actual_sha[:12]}",
                    trust_ok=trusted_ok,
                )
            verified_bytes[fname] = raw_bytes

        if self.bank_cfg.bundle.verify_runtime_versions:
            recorded: dict[str, Any] = dict(
                manifest.get("runtime_versions") or manifest.get("library_versions", {})
            )
            if freeze_path.is_file() and bm_data is not None:
                bm_versions = bm_data.get("runtime_versions") or bm_data.get("library_versions", {})
                if isinstance(bm_versions, dict):
                    recorded = {**recorded, **bm_versions}
            installed = collect_runtime_versions(self.bank_cfg.bundle.runtime_packages)
            critical_keys = ("python", "scikit-learn", "numpy", "pandas", "scipy", "joblib")
            mismatches = [
                f"{k} (bundle={recorded.get(k)}, runtime={installed.get(k)})"
                for k in critical_keys
                if k in recorded and recorded.get(k) != installed.get(k)
            ]
            if mismatches:
                return _err(
                    "runtime_version_mismatch",
                    detail=", ".join(mismatches),
                    sha_ok=True,
                    trust_ok=trusted_ok,
                    rt_ok=False,
                )

        try:
            feature_schema = json.loads(verified_bytes["feature_schema.json"].decode("utf-8"))
            policy_spec = json.loads(verified_bytes["policy.json"].decode("utf-8"))
            reg_metadata = json.loads(verified_bytes["reg_metadata.json"].decode("utf-8"))
            reference_stats = json.loads(verified_bytes["reference_stats.json"].decode("utf-8"))
            clf_pipeline = joblib.load(io.BytesIO(verified_bytes["clf_pipeline.joblib"]))
            calibrator = joblib.load(io.BytesIO(verified_bytes["calibrator.joblib"]))
            reg_pipeline = joblib.load(io.BytesIO(verified_bytes["reg_pipeline.joblib"]))
            anomaly_detector = joblib.load(io.BytesIO(verified_bytes["anomaly_detector.joblib"]))
        except Exception as exc:
            return _err(
                "corrupt_artifact",
                detail=f"failed loading bundle files ({exc})",
                sha_ok=True,
                trust_ok=trusted_ok,
                rt_ok=True,
            )

        model_version = str(
            (bm_data or {}).get("model_version")
            or manifest.get("model_version")
            or manifest.get("freeze_version")
            or chosen_version
        )
        vocab_sets = {
            col: set(levels)
            for col, levels in feature_schema.get("categorical_vocabularies", {}).items()
        }
        bm_hash = bm_file_sha if bm_file_sha is not None else manifest_file_sha
        snapshot = LoadedBundle(
            active_version=chosen_version,
            model_version=model_version,
            manifest=manifest,
            clf_pipeline=clf_pipeline,
            calibrator=calibrator,
            reg_pipeline=reg_pipeline,
            reg_metadata=reg_metadata,
            anomaly_detector=anomaly_detector,
            feature_schema=feature_schema,
            policy_spec=policy_spec,
            reference_stats=reference_stats,
            vocab_sets=vocab_sets,
            bundle_sha256_verified=True,
            trusted_root_verified=trusted_ok,
            runtime_verified=True,
            bundle_manifest_sha256=bm_hash,
            bundle_role="drill_only" if is_drill_only else "production",
        )
        return snapshot, None

    def load(
        self,
        version: str | None = None,
        *,
        bundle_dir: Path | None = None,
        expected_freeze_sha256: str | None = None,
        require_trusted_root: bool | None = None,
        allow_drill_only: bool | None = None,
    ) -> bool:
        """Load, verify, and atomically swap an immutable bundle snapshot (S-08)."""
        with self._swap_lock:
            snapshot, err = self._build_loaded_bundle(
                version,
                bundle_dir=bundle_dir,
                expected_freeze_sha256=expected_freeze_sha256,
                require_trusted_root=require_trusted_root,
                allow_drill_only=allow_drill_only,
            )
            if snapshot is None:
                assert err is not None
                return self._record_failure(err)
            self._bundle = snapshot
            self._status_reason = "ready"
            return True

    def rollback(
        self,
        target_version: str,
        reason: str,
        *,
        activated_by: str = "system",
        require_freeze: bool = True,
        allow_drill_only: bool | None = None,
    ) -> bool:
        """Verify target once, swap atomically, and update registry only on success (S-08)."""
        target_dir = self._resolve_bundle_dir(target_version)
        if require_freeze:
            freeze_p = target_dir / "freeze_manifest.json"
            if not freeze_p.is_file():
                raise RuntimeError(
                    f"Rollback aborted: bundle '{target_version}' lacks freeze_manifest.json."
                )
        with self._swap_lock:
            snapshot, err = self._build_loaded_bundle(
                target_version,
                allow_drill_only=allow_drill_only,
            )
            if snapshot is None:
                assert err is not None
                logger.warning(
                    "Rollback failed version=%s reason=%s detail=%s",
                    target_version,
                    err.reason,
                    err.detail or err.reason,
                )
                raise RuntimeError(
                    f"Rollback aborted: bundle '{target_version}' failed verification "
                    f"({err.reason})."
                )
            prev_bundle, prev_reason = self._bundle, self._status_reason
            self._bundle = snapshot
            self._status_reason = "ready"
            if self.store is not None:
                try:
                    self.store.set_active_bundle_version(
                        target_version,
                        reason,
                        sha256_manifest=snapshot.bundle_manifest_sha256,
                        activated_by=activated_by,
                    )
                except Exception:
                    self._bundle = prev_bundle
                    self._status_reason = prev_reason
                    raise
            return True

    def health_payload(self) -> dict[str, Any]:
        """Return `/health` status payload."""
        bundle = self._bundle
        if bundle is None:
            return {
                "status": "not_ready",
                "reason": self._status_reason,
                "model_version": self._fail_state.active_version,
                "bundle_sha256_verified": self._fail_state.bundle_sha256_verified,
                "runtime_verified": self._fail_state.runtime_verified,
            }
        return {
            "status": "ready",
            "model_version": bundle.model_version,
            "bundle_role": bundle.bundle_role,
            "schema_version": str(bundle.feature_schema.get("schema_version", "unknown")),
            "policy_version": str(bundle.policy_spec.get("policy_version", "unknown")),
            "storage_backend": "local" if self.store is not None else "none",
            "bundle_sha256_verified": bundle.bundle_sha256_verified,
            "trusted_root_verified": bundle.trusted_root_verified,
            "runtime_verified": bundle.runtime_verified,
        }

    def _score_valid_dataframe(
        self, valid_df: pd.DataFrame, *, bundle: LoadedBundle | None = None
    ) -> dict[str, Any]:
        """Score an already-validated, schema-aligned DataFrame."""
        snap = bundle or self._bundle
        if snap is None:
            raise RuntimeError(f"BundleManager is not ready: {self.status_reason}")
        req_cols: list[str] = list(snap.feature_schema["required_columns"])
        X = valid_df[req_cols].copy()

        probs = np.asarray(snap.calibrator.predict_proba(X)[:, 1], dtype=float)
        raw_dur = np.asarray(snap.reg_pipeline.predict(X), dtype=float)
        adj_dur = apply_bias_handling(
            raw_dur,
            method=snap.reg_metadata.get("chosen_bias_handling", "none"),
            scale_factor=float(snap.reg_metadata.get("scale_factor_fit_on_train_residuals", 1.0)),
            duan_smear_factor=float(snap.reg_metadata.get("duan_smear_factor_fit_on_train", 1.0)),
        )

        unseen_row_warns, unseen_summary = inspect_unseen_categories(X, snap.vocab_sets)
        cf_summary = inspect_cross_field_warnings(X)
        anom_res = score_anomalies(X, snap.anomaly_detector)

        return {
            "probabilities": probs,
            "durations_seconds": adj_dur,
            "unseen_row_warnings": unseen_row_warns,
            "unseen_summary": unseen_summary,
            "cross_field_row_warnings": cf_summary["row_warnings"],
            "anomaly_flags": anom_res["anomaly_flags"],
            "anomaly_scores": anom_res["anomaly_scores"],
        }

    def score_single(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and score a single contact (no `selected` capacity flag)."""
        bundle = self._bundle
        if bundle is None:
            raise RuntimeError(f"BundleManager is not ready: {self.status_reason}")

        valid_df, _, valid_ids, errors = validate_inference_records(
            [record],
            bundle.feature_schema,
            strict_extra_fields=bool(bundle.feature_schema.get("strict_extra_fields", True)),
        )
        if errors or len(valid_df) != 1:
            raise ValueError("; ".join(f"{e.field}: {e.message} ({e.code})" for e in errors))

        scored = self._score_valid_dataframe(valid_df, bundle=bundle)
        prob = float(scored["probabilities"][0])
        dur = float(scored["durations_seconds"][0])
        threshold = float(bundle.policy_spec.get("decision_threshold", 0.50))
        anom_flag = bool(scored["anomaly_flags"][0])
        warnings: list[str] = [
            *scored["unseen_row_warnings"][0],
            *scored["cross_field_row_warnings"][0],
        ]
        if anom_flag:
            warnings.append("anomaly_flag")

        pred_id = str(uuid.uuid4())
        model_ver = bundle.model_version
        pol_ver = str(bundle.policy_spec.get("policy_version", "policy_v1.0.0"))
        schema_ver = str(bundle.feature_schema.get("schema_version", "schema_v1.0.0"))

        if self.store is not None:
            self.store.log_predictions(
                f"single_{pred_id[:8]}",
                [
                    {
                        "prediction_id": pred_id,
                        "record_id": valid_ids[0],
                        "model_version": model_ver,
                        "policy_version": pol_ver,
                        "probability": prob,
                        "threshold_positive": prob >= threshold,
                        "selected": False,
                        "predicted_duration_sec": dur,
                        "anomaly_warning": anom_flag,
                    }
                ],
            )

        return {
            "record_id": valid_ids[0],
            "prediction_id": pred_id,
            "subscription_probability": round(prob, 8),
            "threshold_positive": bool(prob >= threshold),
            "predicted_duration_seconds": round(dur, 4),
            "anomaly_warning": anom_flag,
            "warnings": warnings,
            "model_version": model_ver,
            "schema_version": schema_ver,
            "policy_version": pol_ver,
        }

    def score_batch(
        self,
        records: Sequence[Mapping[str, Any]] | pd.DataFrame,
        *,
        capacity_override: float | None = None,
        log_telemetry: bool = True,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate rows independently, score valid rows, and apply policy over valid rows only."""
        bundle = self._bundle
        if bundle is None:
            raise RuntimeError(f"BundleManager is not ready: {self.status_reason}")

        n_total = len(records)
        cap_frac = (
            float(capacity_override)
            if capacity_override is not None
            else float(bundle.policy_spec.get("capacity_fraction", 0.20))
        )
        model_ver = bundle.model_version
        pol_ver = str(bundle.policy_spec.get("policy_version", "policy_v1.0.0"))
        bid = batch_id or f"batch_{uuid.uuid4().hex[:12]}"

        valid_df, valid_row_indices, valid_ids, errors = validate_inference_records(
            records,
            bundle.feature_schema,
            strict_extra_fields=bool(bundle.feature_schema.get("strict_extra_fields", True)),
        )
        err_dicts = [e.model_dump() for e in errors]

        if len(valid_df) == 0:
            return {
                "batch_id": bid,
                "total_rows": n_total,
                "valid_count": 0,
                "rejected_count": n_total,
                "capacity_limit": 0,
                "selected_count": 0,
                "estimated_handling_minutes": 0.0,
                "policy_version": pol_ver,
                "model_version": model_ver,
                "warnings": [],
                "results": [],
                "errors": err_dicts,
            }

        scored = self._score_valid_dataframe(valid_df, bundle=bundle)
        probs = scored["probabilities"]
        durs = scored["durations_seconds"]
        rule: PolicyRule = bundle.policy_spec.get("default_rule", "expected_value_capped")
        threshold = float(bundle.policy_spec.get("decision_threshold", 0.50))
        pos_val = float(bundle.policy_spec.get("positive_value", 100.0))
        call_cost = float(bundle.policy_spec.get("call_cost", 5.0))
        handling_sec = float(bundle.policy_spec.get("handling_time_seconds", 30.0))

        sel = select_batch(
            valid_ids,
            probs,
            rule=rule,
            capacity_fraction=cap_frac,
            fixed_threshold=threshold,
            value_per_positive=pos_val,
            cost_per_selected_call=call_cost,
            policy_version=pol_ver,
            predicted_durations=durs,
        )

        # Map ranked queue decisions back onto original valid row order
        queue_map: dict[int, tuple[int, bool]] = {
            int(rid): (int(rk), bool(is_sel))
            for rid, rk, is_sel in zip(
                sel.queue["record_id"],
                sel.queue["rank"],
                sel.queue["selected"],
                strict=True,
            )
        }

        results: list[dict[str, Any]] = []
        telemetry_rows: list[dict[str, Any]] = []
        selected_durations: list[float] = []

        for i in range(len(valid_df)):
            rid = valid_ids[i]
            rk, is_sel = queue_map[rid]
            prob = float(probs[i])
            dur = float(durs[i])
            anom_flag = bool(scored["anomaly_flags"][i])
            row_warns: list[str] = [
                *scored["unseen_row_warnings"][i],
                *scored["cross_field_row_warnings"][i],
            ]
            if anom_flag:
                row_warns.append("anomaly_flag")
            row_warns.extend(sel.warnings)

            pred_id = str(uuid.uuid4())
            if is_sel:
                selected_durations.append(dur)

            results.append(
                {
                    "row_index": valid_row_indices[i],
                    "record_id": rid,
                    "prediction_id": pred_id,
                    "subscription_probability": round(prob, 8),
                    "threshold_positive": bool(prob >= threshold),
                    "rank": rk,
                    "selected": is_sel,
                    "predicted_duration_seconds": round(dur, 4),
                    "anomaly_warning": anom_flag,
                    "warnings": row_warns,
                }
            )
            telemetry_rows.append(
                {
                    "prediction_id": pred_id,
                    "record_id": rid,
                    "model_version": model_ver,
                    "policy_version": pol_ver,
                    "probability": prob,
                    "threshold_positive": prob >= threshold,
                    "selected": is_sel,
                    "predicted_duration_sec": dur,
                    "anomaly_warning": anom_flag,
                }
            )

        est_minutes = (
            round(
                compute_handling_minutes(selected_durations, fixed_handling_seconds=handling_sec), 4
            )
            if selected_durations
            else 0.0
        )

        if log_telemetry and self.store is not None:
            self.store.log_predictions(bid, telemetry_rows)

        return {
            "batch_id": bid,
            "total_rows": n_total,
            "valid_count": len(valid_df),
            "rejected_count": n_total - len(valid_df),
            "capacity_limit": sel.capacity_limit,
            "selected_count": sel.selected_count,
            "estimated_handling_minutes": est_minutes,
            "policy_version": pol_ver,
            "model_version": model_ver,
            "warnings": list(sel.warnings),
            "results": results,
            "errors": err_dicts,
        }


class MockBundle(BundleManager):
    """Deterministic lightweight in-memory BundleManager for fast unit/smoke tests."""

    def __init__(self, *, version: str = "v1.0.0-mock") -> None:
        super().__init__(bundles_root=Path("."))
        schema = {
            "schema_version": "schema_v1.0.0",
            "required_columns": list(
                resolve_feature_columns(self.bank_cfg, variant="A_no_regime").input_columns
            ),
            "numeric_columns": list(self.bank_cfg.features.set_a.numeric),
            "categorical_columns": [
                c
                for c in self.bank_cfg.features.set_a.categorical
                if c not in self.bank_cfg.features.regime_features
            ],
            "optional_regime_columns": list(self.bank_cfg.features.regime_features),
            "forbidden_columns": sorted(
                set(self.bank_cfg.features.forbidden_columns) | {"campaign"}
            ),
            "strict_extra_fields": True,
            "numeric_bounds": {
                k: list(v) for k, v in self.bank_cfg.features.numeric_bounds.items()
            },
            "categorical_vocabularies": {},
        }
        policy_spec = {
            "policy_version": self.policy_cfg.policy.version,
            "default_rule": self.policy_cfg.policy.default_rule,
            "capacity_fraction": self.policy_cfg.policy.capacity_fraction,
            "positive_value": self.policy_cfg.policy.unit_economics.value_per_positive,
            "call_cost": self.policy_cfg.policy.unit_economics.cost_per_selected_call,
            "decision_threshold": self.policy_cfg.policy.fixed_threshold_baseline,
            "handling_time_seconds": self.policy_cfg.policy.workload.fixed_handling_seconds,
        }
        self._bundle = LoadedBundle(
            active_version=version,
            model_version=version,
            manifest={"model_version": version},
            clf_pipeline=None,
            calibrator=None,
            reg_pipeline=None,
            reg_metadata={},
            anomaly_detector={},
            feature_schema=schema,
            policy_spec=policy_spec,
            reference_stats={},
            vocab_sets={},
            bundle_sha256_verified=True,
            trusted_root_verified=True,
            runtime_verified=True,
            bundle_manifest_sha256="mock",
        )
        self._status_reason = "ready"

    def load(
        self,
        version: str | None = None,
        *,
        bundle_dir: Path | None = None,
        expected_freeze_sha256: str | None = None,
        require_trusted_root: bool | None = None,
        allow_drill_only: bool | None = None,
    ) -> bool:
        del version, bundle_dir, expected_freeze_sha256, require_trusted_root, allow_drill_only
        return self.ready

    def _score_valid_dataframe(
        self, valid_df: pd.DataFrame, *, bundle: LoadedBundle | None = None
    ) -> dict[str, Any]:
        del bundle
        n = len(valid_df)
        ages = pd.to_numeric(valid_df["age"], errors="coerce").to_numpy(dtype=float)
        probs = np.clip(0.05 + (ages - 18.0) / 150.0, 0.01, 0.99)
        durs = np.full(n, 180.0, dtype=float)
        return {
            "probabilities": probs,
            "durations_seconds": durs,
            "unseen_row_warnings": [[] for _ in range(n)],
            "unseen_summary": {"rows_with_unseen_category": 0, "batch_unseen_rate": 0.0},
            "cross_field_row_warnings": inspect_cross_field_warnings(valid_df)["row_warnings"],
            "anomaly_flags": [False] * n,
            "anomaly_scores": [0.0] * n,
        }


def benchmark_inference_latency(
    manager: BundleManager,
    dev_df: pd.DataFrame,
    *,
    batch_sizes: tuple[int, ...] = (1, 100, 1000),
    n_repeats: int = 15,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Measure warm-up + model-only vs end-to-end median and p95 latency (ms) by batch size."""
    if not manager.ready:
        raise RuntimeError(
            f"BundleManager must be ready before benchmarking: {manager.status_reason}"
        )

    p0, _p1 = manager.bank_cfg.splits.partitions.policy_validation
    req_cols = list(manager.feature_schema["required_columns"])
    slice_df = dev_df.iloc[p0 : p0 + max(batch_sizes)].copy()
    raw_records = [
        {"record_id": int(r["record_id"]), **{c: r[c] for c in req_cols}}
        for _, r in slice_df.iterrows()
    ]
    for rec in raw_records:
        for k, v in list(rec.items()):
            if hasattr(v, "item"):
                rec[k] = v.item()

    # Warm-up call (excluded from statistics)
    _ = manager.score_batch(raw_records[:10], log_telemetry=False)

    results: dict[str, dict[str, Any]] = {}
    for bsz in batch_sizes:
        batch_recs = raw_records[:bsz]
        valid_df, _, _, errors = validate_inference_records(batch_recs, manager.feature_schema)
        if errors:
            raise RuntimeError(f"Unexpected validation errors during benchmark slice: {errors}")

        repeats = n_repeats if bsz >= 100 else max(n_repeats, 25)
        model_times_ms: list[float] = []
        e2e_times_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = manager._score_valid_dataframe(valid_df)
            model_times_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            if bsz == 1:
                _ = manager.score_single(batch_recs[0])
            else:
                _ = manager.score_batch(batch_recs, log_telemetry=False)
            e2e_times_ms.append((time.perf_counter() - t1) * 1000.0)

        m_arr = np.asarray(model_times_ms, dtype=float)
        e_arr = np.asarray(e2e_times_ms, dtype=float)
        results[str(bsz)] = {
            "batch_size": int(bsz),
            "repeats": int(repeats),
            "e2e_mode": "score_single" if bsz == 1 else "score_batch",
            "model_only_median_ms": round(float(np.median(m_arr)), 3),
            "model_only_p95_ms": round(float(np.percentile(m_arr, 95)), 3),
            "end_to_end_median_ms": round(float(np.median(e_arr)), 3),
            "end_to_end_p95_ms": round(float(np.percentile(e_arr, 95)), 3),
            "end_to_end_per_row_median_ms": round(float(np.median(e_arr) / bsz), 4),
        }

    payload: dict[str, Any] = {
        "bundle_version": manager.active_version,
        "warmed_up": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmarks": results,
    }
    out_p = output_path or (get_repo_root() / "reports" / "latency_benchmarks.json")
    write_json_lf(out_p, payload)
    return payload
