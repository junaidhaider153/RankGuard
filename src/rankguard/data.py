"""Dataset acquisition, SHA-256 verification, manifest generation, and dev/sealed partitioning."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from rankguard.config import BankMarketingConfig, get_repo_root, load_bank_marketing_config
from rankguard.validation import (
    DEFAULT_FREEZE_MANIFEST_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    DataContractError,
    FinalTestLockError,
    FrozenError,
    assert_no_final_test_rows,
    validate_freeze_for_final_test,
    validate_raw_columns,
    validate_record_id_order,
    write_split_manifest,
)

DEFAULT_DATA_MANIFEST_PATH = Path("data/manifests/data_manifest.json")
DEFAULT_FINAL_TEST_ACCESS_LOG_PATH = Path("reports/final_test_access_log.json")
DEFAULT_FINAL_TEST_CONSUMED_RECEIPT_PATH = Path("data/manifests/.final_test_consumed.json")
DEFAULT_FINAL_METRICS_PATH = Path("reports/final_metrics.json")

_MANIFEST_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "pydantic",
    "PyYAML",
    "pyarrow",
)


@dataclass(frozen=True)
class AcquisitionResult:
    """Outputs produced by verified dataset acquisition and sealing."""

    raw_csv_path: Path
    data_manifest_path: Path
    split_manifest_path: Path
    dev_parquet_path: Path
    sealed_parquet_path: Path
    sha256: str
    byte_size: int
    total_rows: int
    dev_rows: int
    acquisition_mode: Literal["uci_download", "manual_local_csv"]


def compute_file_digest(path: Path) -> tuple[int, str]:
    """Return `(byte_size, sha256_hex)` for a file on disk."""
    hasher = hashlib.sha256()
    byte_size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            byte_size += len(chunk)
            hasher.update(chunk)
    return byte_size, hasher.hexdigest()


def collect_library_versions(packages: tuple[str, ...] = _MANIFEST_PACKAGES) -> dict[str, str]:
    """Collect installed Python and package versions for provenance manifests."""
    versions: dict[str, str] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    }
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _download_bytes_with_retries(
    url: str,
    *,
    timeout_seconds: int,
    max_retries: int,
    base_backoff_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bytes:
    """Download URL bytes with timeout and exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "RankGuard/1.0 (+https://archive.ics.uci.edu)"},
            )
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                return bytes(resp.read())
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < max_retries:
                sleep_fn(base_backoff_seconds * (2 ** (attempt - 1)))
    raise DataContractError(
        f"Failed to download UCI dataset from {url} after {max_retries} attempt(s) "
        f"(timeout={timeout_seconds}s): {last_error}. "
        "Manual fallback: download bank-additional-full.csv and place it at "
        "data/raw/bank-additional-full.csv, then re-run `rankguard acquire`."
    ) from last_error


def extract_member_from_nested_zip(
    outer_zip_bytes: bytes,
    *,
    inner_archive: str,
    member_path: str,
) -> bytes:
    """Extract CSV bytes from `outer.zip -> inner.zip -> member_path`."""
    try:
        with zipfile.ZipFile(io.BytesIO(outer_zip_bytes)) as outer_zf:
            inner_candidates = [
                name for name in outer_zf.namelist() if Path(name).name == Path(inner_archive).name
            ]
            if not inner_candidates:
                raise DataContractError(
                    f"Inner archive '{inner_archive}' not found in outer zip: "
                    f"{outer_zf.namelist()}."
                )
            inner_bytes = outer_zf.read(inner_candidates[0])
    except zipfile.BadZipFile as exc:
        raise DataContractError(f"Downloaded outer archive is not a valid zip file: {exc}") from exc

    try:
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zf:
            if member_path in inner_zf.namelist():
                return inner_zf.read(member_path)
            fallback = [
                name for name in inner_zf.namelist() if name.endswith(Path(member_path).name)
            ]
            if fallback:
                return inner_zf.read(fallback[0])
            raise DataContractError(
                f"Member '{member_path}' not found in '{inner_archive}': {inner_zf.namelist()}."
            )
    except zipfile.BadZipFile as exc:
        raise DataContractError(
            f"Inner archive '{inner_archive}' is not a valid zip: {exc}"
        ) from exc


def verify_and_load_raw_csv(
    raw_csv_path: Path, cfg: BankMarketingConfig
) -> tuple[pd.DataFrame, int, str]:
    """Verify exact byte size, SHA-256, shape, columns, and label set, then add `record_id`."""
    if not raw_csv_path.is_file():
        raise DataContractError(
            f"Raw dataset CSV not found at {raw_csv_path}. "
            "Run `rankguard acquire` or place bank-additional-full.csv at that path."
        )

    byte_size, sha256 = compute_file_digest(raw_csv_path)
    if byte_size != cfg.dataset.expected_bytes:
        raise DataContractError(
            f"Raw CSV byte size mismatch for {raw_csv_path}: "
            f"expected {cfg.dataset.expected_bytes}, got {byte_size}."
        )
    if sha256 != cfg.dataset.expected_sha256:
        raise DataContractError(
            f"Raw CSV SHA-256 mismatch for {raw_csv_path}: "
            f"expected {cfg.dataset.expected_sha256}, got {sha256}."
        )

    df = pd.read_csv(raw_csv_path, sep=cfg.dataset.delimiter)
    if df.shape != (cfg.dataset.expected_rows, cfg.dataset.expected_raw_columns):
        raise DataContractError(
            f"Raw CSV shape mismatch: expected ({cfg.dataset.expected_rows}, "
            f"{cfg.dataset.expected_raw_columns}), got {df.shape}."
        )
    validate_raw_columns(df.columns, cfg)

    target_col = cfg.dataset.target_column
    expected_labels = {cfg.dataset.negative_label, cfg.dataset.positive_label}
    observed_labels = set(df[target_col].dropna().astype(str).unique().tolist())
    if df[target_col].isna().any() or observed_labels != expected_labels:
        raise DataContractError(
            f"Target column '{target_col}' label set mismatch: "
            f"expected {sorted(expected_labels)}, got {sorted(observed_labels)}."
        )

    id_col = cfg.dataset.metadata_id_column
    if id_col in df.columns:
        raise DataContractError(f"Unexpected pre-existing '{id_col}' column in raw CSV.")
    df.insert(0, id_col, np.arange(len(df), dtype=np.int64))
    return df, byte_size, sha256


def _write_data_manifest(
    manifest_path: Path,
    *,
    cfg: BankMarketingConfig,
    byte_size: int,
    sha256: str,
    acquisition_mode: Literal["uci_download", "manual_local_csv"],
    raw_column_names: list[str],
) -> Path:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    # Intentionally validate and record only the label SET, never whole-file label counts.
    payload: dict[str, Any] = {
        "dataset_name": cfg.dataset.name,
        "source_url": cfg.dataset.source_url,
        "downloaded_utc": datetime.now(UTC).isoformat(),
        "acquisition_mode": acquisition_mode,
        "outer_archive": cfg.dataset.outer_archive,
        "inner_archive": cfg.dataset.inner_archive,
        "member": cfg.dataset.member_path,
        "byte_size": byte_size,
        "sha256": sha256,
        "rows": cfg.dataset.expected_rows,
        "raw_columns": cfg.dataset.expected_raw_columns,
        "column_names": raw_column_names,
        "metadata_id_column": cfg.dataset.metadata_id_column,
        "label_set_verified": sorted([cfg.dataset.negative_label, cfg.dataset.positive_label]),
        "doi": cfg.dataset.doi,
        "license": cfg.dataset.license,
        "library_versions": collect_library_versions(),
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _seal_partitions(
    df: pd.DataFrame,
    *,
    cfg: BankMarketingConfig,
    dev_path: Path,
    sealed_path: Path,
) -> int:
    """Split verified whole frame into development and sealed final-test parquet files."""
    final_start, final_end = cfg.splits.partitions.final_test
    dev_df = df.iloc[0:final_start].copy()
    sealed_df = df.iloc[final_start:final_end].copy()

    dev_path.parent.mkdir(parents=True, exist_ok=True)
    sealed_path.parent.mkdir(parents=True, exist_ok=True)
    dev_df.to_parquet(dev_path, index=False, engine="pyarrow")
    sealed_df.to_parquet(sealed_path, index=False, engine="pyarrow")
    del sealed_df
    return len(dev_df)


def acquire_dataset(
    cfg: BankMarketingConfig | None = None,
    *,
    root: Path | None = None,
    raw_csv_path: Path | None = None,
    data_manifest_path: Path | None = None,
    split_manifest_path: Path | None = None,
    force_download: bool = False,
    allow_invalidate_freeze: bool = False,
    base_backoff_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> AcquisitionResult:
    """Acquire (download or manual fallback), verify, manifest, and seal the dataset."""
    config = cfg or load_bank_marketing_config()
    repo_root = root or get_repo_root()

    artifacts_dir = repo_root / "artifacts"
    if not allow_invalidate_freeze and artifacts_dir.is_dir():
        existing_freezes = sorted(artifacts_dir.glob("*/freeze_manifest.json"))
        if existing_freezes:
            raise FrozenError(
                f"Dataset acquisition refused after model freeze ({existing_freezes[0]} exists). "
                "Re-acquiring overwrites split_manifest.json and sealed partitions; pass "
                "allow_invalidate_freeze=True (--i-understand-this-invalidates-the-freeze) "
                "only when starting a new holdout."
            )

    csv_target = raw_csv_path or (repo_root / config.dataset.raw_local_path)
    manifest_target = data_manifest_path or (repo_root / DEFAULT_DATA_MANIFEST_PATH)
    split_target = split_manifest_path or (repo_root / DEFAULT_SPLIT_MANIFEST_PATH)
    dev_target = repo_root / config.dataset.dev_frame_path
    sealed_target = repo_root / config.dataset.sealed_test_path

    if raw_csv_path is not None or (csv_target.is_file() and not force_download):
        mode: Literal["uci_download", "manual_local_csv"] = "manual_local_csv"
    else:
        outer_bytes = _download_bytes_with_retries(
            config.dataset.source_url,
            timeout_seconds=config.dataset.download_timeout_seconds,
            max_retries=config.dataset.download_max_retries,
            base_backoff_seconds=base_backoff_seconds,
            sleep_fn=sleep_fn,
        )
        csv_bytes = extract_member_from_nested_zip(
            outer_bytes,
            inner_archive=config.dataset.inner_archive,
            member_path=config.dataset.member_path,
        )
        csv_target.parent.mkdir(parents=True, exist_ok=True)
        csv_target.write_bytes(csv_bytes)
        mode = "uci_download"

    df, byte_size, sha256 = verify_and_load_raw_csv(csv_target, config)
    raw_cols = [c for c in df.columns if c != config.dataset.metadata_id_column]

    _write_data_manifest(
        manifest_target,
        cfg=config,
        byte_size=byte_size,
        sha256=sha256,
        acquisition_mode=mode,
        raw_column_names=raw_cols,
    )
    write_split_manifest(config, split_target, data_sha256=sha256)
    dev_rows = _seal_partitions(df, cfg=config, dev_path=dev_target, sealed_path=sealed_target)

    return AcquisitionResult(
        raw_csv_path=csv_target,
        data_manifest_path=manifest_target,
        split_manifest_path=split_target,
        dev_parquet_path=dev_target,
        sealed_parquet_path=sealed_target,
        sha256=sha256,
        byte_size=byte_size,
        total_rows=len(df),
        dev_rows=dev_rows,
        acquisition_mode=mode,
    )


def load_dev_data(
    cfg: BankMarketingConfig | None = None,
    *,
    dev_path: Path | None = None,
) -> pd.DataFrame:
    """Load the sealed development dataset (`[0, 32950)`), verifying no final-test leakage."""
    config = cfg or load_bank_marketing_config()
    resolved = dev_path or (get_repo_root() / config.dataset.dev_frame_path)
    if not resolved.is_file():
        raise DataContractError(
            f"Development dataset not found at {resolved}. Run `rankguard acquire` first."
        )
    df = pd.read_parquet(resolved, engine="pyarrow")
    assert_no_final_test_rows(df, config)
    validate_record_id_order(df[config.dataset.metadata_id_column], expected_start=0)
    expected_dev_rows = config.splits.partitions.final_test[0]
    if len(df) != expected_dev_rows:
        raise DataContractError(
            f"Development frame row mismatch: expected {expected_dev_rows}, got {len(df)}."
        )
    return df


def load_partition(
    partition: Literal["train", "calibration", "policy_validation"],
    cfg: BankMarketingConfig | None = None,
    *,
    dev_path: Path | None = None,
) -> pd.DataFrame:
    """Load one development partition (`train`, `calibration`, or `policy_validation`)."""
    if partition == "final_test":  # type: ignore[comparison-overlap]
        raise FinalTestLockError(
            "Partition 'final_test' cannot be loaded via load_partition(); "
            "use load_final_test() after freeze."
        )
    config = cfg or load_bank_marketing_config()
    bounds: dict[str, tuple[int, int]] = {
        "train": config.splits.partitions.train,
        "calibration": config.splits.partitions.calibration,
        "policy_validation": config.splits.partitions.policy_validation,
    }
    if partition not in bounds:
        raise ValueError(f"Unknown partition '{partition}'.")
    start, end = bounds[partition]
    dev_df = load_dev_data(config, dev_path=dev_path)
    return dev_df.iloc[start:end].copy()


def load_final_test(
    cfg: BankMarketingConfig | None = None,
    *,
    freeze_manifest_path: Path | None = None,
    sealed_path: Path | None = None,
    allow_final_test: bool = False,
    access_log_path: Path | None = None,
    consumed_receipt_path: Path | None = None,
    final_metrics_path: Path | None = None,
    record_access: bool = True,
) -> pd.DataFrame:
    """Load sealed `[32950, 41188)` once strictly after freeze sign-off (S-02 / GOV-002)."""
    config = cfg or load_bank_marketing_config()
    repo_root = get_repo_root()
    freeze_path = freeze_manifest_path or (repo_root / DEFAULT_FREEZE_MANIFEST_PATH)
    freeze_manifest = validate_freeze_for_final_test(freeze_path, allow_final_test=allow_final_test)

    if sealed_path is not None:
        resolved_sealed = sealed_path
    elif os.environ.get("RANKGUARD_SEALED_TEST_PATH"):
        resolved_sealed = Path(os.environ["RANKGUARD_SEALED_TEST_PATH"])
    else:
        resolved_sealed = repo_root / config.dataset.sealed_test_path

    log_p = access_log_path or (
        (sealed_path.parent / "final_test_access_log.json")
        if sealed_path is not None
        else (repo_root / DEFAULT_FINAL_TEST_ACCESS_LOG_PATH)
    )
    receipt_p = consumed_receipt_path or (
        (sealed_path.parent / ".final_test_consumed.json")
        if sealed_path is not None
        else (repo_root / DEFAULT_FINAL_TEST_CONSUMED_RECEIPT_PATH)
    )
    metrics_p = final_metrics_path or (
        (sealed_path.parent / "final_metrics.json")
        if sealed_path is not None
        else (repo_root / DEFAULT_FINAL_METRICS_PATH)
    )

    if log_p.is_file():
        try:
            prev_log = json.loads(log_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev_log = {"access_count": 1}
        if int(prev_log.get("access_count", 0)) >= 1:
            raise FinalTestLockError(
                f"Final test access denied: already loaded ({log_p}); "
                "single-touch discipline forbids a second read."
            )
    if receipt_p.is_file():
        raise FinalTestLockError(
            f"Final test access denied: consumed lock receipt exists at {receipt_p} "
            "(even if access log was removed)."
        )
    if metrics_p.is_file():
        raise FinalTestLockError(
            f"Final test access denied: evaluation metrics already exist at {metrics_p}."
        )

    if not resolved_sealed.is_file():
        raise DataContractError(
            f"Sealed final-test parquet not found at {resolved_sealed}. "
            "Set RANKGUARD_SEALED_TEST_PATH to the relocated sealed file after freeze sign-off."
        )
    df = pd.read_parquet(resolved_sealed, engine="pyarrow")
    start, end = config.splits.partitions.final_test
    validate_record_id_order(df[config.dataset.metadata_id_column], expected_start=start)
    if len(df) != end - start:
        raise DataContractError(f"Final test row mismatch: expected {end - start}, got {len(df)}.")

    if record_access:
        now = datetime.now(UTC).isoformat()
        fm_sha = str(freeze_manifest.get("freeze_manifest_sha256", ""))
        receipt_p.parent.mkdir(parents=True, exist_ok=True)
        receipt_p.write_text(
            json.dumps(
                {
                    "consumed_utc": now,
                    "freeze_manifest_sha256": fm_sha,
                    "rows_loaded": len(df),
                    "sealed_path": str(resolved_sealed.name),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        log_p.parent.mkdir(parents=True, exist_ok=True)
        log_p.write_text(
            json.dumps(
                {
                    "first_access_utc": now,
                    "access_count": 1,
                    "status": "started",
                    "events": [
                        {
                            "access_number": 1,
                            "timestamp_utc": now,
                            "freeze_manifest_sha256": fm_sha,
                            "rows_loaded": len(df),
                            "purpose": "load_final_test",
                        }
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return df
