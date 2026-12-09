"""Split manifest generation/verification, feature contracts, and final-test lock guards."""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from rankguard.config import (
    DEFAULT_ACTIVE_ARTIFACTS_DIR,
    BankMarketingConfig,
    write_json_lf,
)

DEFAULT_SPLIT_MANIFEST_PATH = Path("data/manifests/split_manifest.json")
DEFAULT_FREEZE_MANIFEST_PATH = DEFAULT_ACTIVE_ARTIFACTS_DIR / "freeze_manifest.json"
DEFAULT_FINAL_TEST_AUTHORIZATION_PATH = Path("configs/final_test_authorization.json")
MAX_RECORD_ID = 2**63 - 1
MAX_CATEGORICAL_LENGTH = 64

ErrorCode = Literal[
    "missing_field",
    "forbidden_field",
    "unexpected_field",
    "invalid_type",
    "out_of_range",
    "non_finite",
    "duplicate_record_id",
    "invalid_shape",
]

RAW_EXPECTED_COLUMNS: tuple[str, ...] = (
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "y",
)

REQUIRED_FREEZE_KEYS: tuple[str, ...] = (
    "data_sha256",
    "split_sha256",
    "release_gates_sha256",
    "artifacts",
)


class FinalTestLockError(RuntimeError):
    """Raised whenever code attempts to access the sealed final test before freeze sign-off."""


class FrozenError(FinalTestLockError):
    """Raised when an operation attempts to modify splits, raw data, or bundles after freeze."""


class SplitContractError(ValueError):
    """Raised when temporal split invariants or manifest hashes fail verification."""


class DataContractError(ValueError):
    """Raised when raw dataset provenance, schema, or bounds fail verification."""


class FeatureContractError(ValueError):
    """Raised when forbidden columns or invalid feature variants enter a model contract."""


class ValidationIssue(BaseModel):
    """Structured validation error/issue record with stable codes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_index: int | None = None
    record_id: int | None = None
    field: str
    code: ErrorCode
    message: str


class ForwardFoldManifest(BaseModel):
    """Serialized forward-chaining fold entry inside `split_manifest.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    train: tuple[int, int]
    val: tuple[int, int]


class SplitManifest(BaseModel):
    """Immutable temporal split manifest schema."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    preserve_order: Literal[True]
    expected_rows: int = Field(gt=0)
    data_sha256: str | None = None
    partitions: dict[str, tuple[int, int]]
    forward_folds: list[ForwardFoldManifest]
    manifest_sha256: str = Field(min_length=64, max_length=64)


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_partition_invariants(
    partitions: dict[str, tuple[int, int]],
    expected_rows: int,
) -> None:
    """Verify partitions are ordered, disjoint, contiguous, and cover `0..expected_rows-1`."""
    required_order = ("train", "calibration", "policy_validation", "final_test")
    if tuple(partitions.keys()) != required_order:
        raise SplitContractError(
            f"Partitions must be ordered {required_order}, got {tuple(partitions.keys())}."
        )
    cursor = 0
    for name in required_order:
        start, end = partitions[name]
        if start != cursor or end <= start:
            raise SplitContractError(
                f"Partition '{name}' [{start}, {end}) breaks continuity at expected start {cursor}."
            )
        cursor = end
    if cursor != expected_rows:
        raise SplitContractError(
            f"Partition union ends at {cursor}, expected {expected_rows} (0..{expected_rows - 1})."
        )


def validate_record_id_order(
    record_ids: Sequence[int] | pd.Series,
    *,
    expected_start: int = 0,
) -> None:
    """Verify `record_id` values are strictly sequential without shuffling or gaps."""
    series = pd.Series(record_ids) if not isinstance(record_ids, pd.Series) else record_ids
    n = len(series)
    if n == 0:
        raise SplitContractError("Cannot validate order on empty record_id sequence.")
    if series.isna().any():
        raise SplitContractError("record_id contains missing values.")
    if not series.is_unique:
        raise SplitContractError("record_id values must be unique (duplicate IDs found).")
    expected = pd.RangeIndex(start=expected_start, stop=expected_start + n)
    if not (series.to_numpy() == expected.to_numpy()).all():
        raise SplitContractError(
            f"record_id order violated: expected contiguous "
            f"[{expected_start}, {expected_start + n})."
        )


def assert_no_final_test_rows(df: pd.DataFrame, cfg: BankMarketingConfig) -> None:
    """Refuse any frame containing rows from the sealed final-test partition."""
    id_col = cfg.dataset.metadata_id_column
    final_start = cfg.splits.partitions.final_test[0]
    if id_col not in df.columns:
        raise SplitContractError(f"Development frame must include metadata column '{id_col}'.")
    if df[id_col].isna().any():
        raise SplitContractError(f"Metadata column '{id_col}' contains nulls.")
    if bool((df[id_col] >= final_start).any()):
        raise FinalTestLockError(
            f"Frame contains sealed final-test rows (record_id >= {final_start})."
        )


def build_split_manifest_payload(
    cfg: BankMarketingConfig,
    *,
    data_sha256: str | None = None,
) -> dict[str, Any]:
    """Construct deterministic split manifest payload and compute `manifest_sha256`."""
    partitions: dict[str, tuple[int, int]] = {
        "train": cfg.splits.partitions.train,
        "calibration": cfg.splits.partitions.calibration,
        "policy_validation": cfg.splits.partitions.policy_validation,
        "final_test": cfg.splits.partitions.final_test,
    }
    validate_partition_invariants(partitions, cfg.dataset.expected_rows)
    payload: dict[str, Any] = {
        "version": cfg.splits.version,
        "preserve_order": cfg.splits.preserve_order,
        "expected_rows": cfg.dataset.expected_rows,
        "data_sha256": data_sha256 or cfg.dataset.expected_sha256,
        "partitions": {k: list(v) for k, v in partitions.items()},
        "forward_folds": [
            {"name": f.name, "train": list(f.train), "val": list(f.val)}
            for f in cfg.splits.forward_folds
        ],
    }
    payload["manifest_sha256"] = _canonical_json_sha256(payload)
    return payload


def write_split_manifest(
    cfg: BankMarketingConfig,
    output_path: Path,
    *,
    data_sha256: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Write `split_manifest.json`, refusing to overwrite differing immutable splits."""
    payload = build_split_manifest_payload(cfg, data_sha256=data_sha256)
    manifest = SplitManifest.model_validate(payload)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        existing = SplitManifest.model_validate_json(output_path.read_text(encoding="utf-8"))
        if existing.manifest_sha256 != manifest.manifest_sha256:
            raise SplitContractError(
                f"Refusing to overwrite immutable split manifest at {output_path}: "
                f"existing hash {existing.manifest_sha256} != {manifest.manifest_sha256}."
            )
        return output_path
    write_json_lf(output_path, payload)
    return output_path


def verify_split_manifest(path: Path, cfg: BankMarketingConfig) -> SplitManifest:
    """Load and verify `split_manifest.json` integrity and alignment with config."""
    if not path.is_file():
        raise SplitContractError(f"Split manifest not found at {path}.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    manifest = SplitManifest.model_validate(raw)

    body = {k: v for k, v in raw.items() if k != "manifest_sha256"}
    recomputed = _canonical_json_sha256(body)
    if recomputed != manifest.manifest_sha256:
        raise SplitContractError(
            f"Split manifest hash mismatch: stored {manifest.manifest_sha256}, "
            f"computed {recomputed}."
        )

    validate_partition_invariants(manifest.partitions, cfg.dataset.expected_rows)
    expected_payload = build_split_manifest_payload(cfg, data_sha256=manifest.data_sha256)
    if manifest.manifest_sha256 != expected_payload["manifest_sha256"]:
        raise SplitContractError(
            "Split manifest does not match configured bounds in bank_marketing.yaml."
        )
    return manifest


def get_set_a_columns(cfg: BankMarketingConfig, variant: str | None = None) -> list[str]:
    """Return ordered Set A input columns for the requested regime variant."""
    chosen = variant or cfg.features.served_variant_rule.default
    if chosen not in cfg.features.variants:
        raise FeatureContractError(
            f"Unknown Set A variant '{chosen}'. Allowed: {sorted(cfg.features.variants)}."
        )
    drop = set(cfg.features.variants[chosen].drop)
    ordered = [*cfg.features.set_a.numeric, *cfg.features.set_a.categorical]
    return [col for col in ordered if col not in drop]


def get_set_b_columns(cfg: BankMarketingConfig, *, raw_input: bool = False) -> list[str]:
    """Return ordered Set B ablation columns (derived `prior_attempts` or raw `campaign`)."""
    campaign_col = "campaign" if raw_input else cfg.features.set_b_additions.derived_from_campaign
    return [
        *get_set_a_columns(cfg, variant="A_full"),
        campaign_col,
        *cfg.features.set_b_additions.economic_indicators,
    ]


def validate_no_forbidden_columns(
    columns: Iterable[str],
    cfg: BankMarketingConfig,
    *,
    feature_set: Literal["set_a", "set_b"] = "set_a",
) -> None:
    """Reject forbidden columns (`duration`, `y`, `record_id`, raw `campaign`) in model inputs."""
    col_set = set(columns)
    forbidden = set(cfg.features.forbidden_columns) | {"campaign"}
    hits = sorted(col_set & forbidden)
    if hits:
        raise FeatureContractError(
            f"Forbidden columns present for {feature_set}: {hits} (code=forbidden_field)."
        )
    if feature_set == "set_a":
        set_b_only = set(cfg.features.set_b_additions.economic_indicators) | {
            cfg.features.set_b_additions.derived_from_campaign
        }
        leak_b = sorted(col_set & set_b_only)
        if leak_b:
            raise FeatureContractError(
                f"Set B columns not permitted in Set A input: {leak_b} (code=forbidden_field)."
            )


def validate_raw_columns(columns: Iterable[str], cfg: BankMarketingConfig) -> None:
    """Verify raw CSV columns match the 21 expected UCI Bank Marketing fields."""
    cols = tuple(columns)
    if len(cols) != cfg.dataset.expected_raw_columns:
        raise DataContractError(
            f"Expected {cfg.dataset.expected_raw_columns} raw columns, got {len(cols)}."
        )
    if cols != RAW_EXPECTED_COLUMNS:
        raise DataContractError(
            f"Raw column mismatch.\nExpected: {RAW_EXPECTED_COLUMNS}\nGot:      {cols}"
        )


def validate_freeze_for_final_test(
    freeze_manifest_path: Path,
    *,
    allow_final_test: bool,
) -> dict[str, Any]:
    """Enforce freeze-before-test gate; raises `FinalTestLockError` if locked."""
    if not allow_final_test:
        raise FinalTestLockError(
            "Final test access denied: pass allow_final_test=True only after freeze sign-off."
        )
    if not freeze_manifest_path.is_file():
        raise FinalTestLockError(
            f"Final test is locked: freeze manifest not found at {freeze_manifest_path}."
        )
    try:
        manifest = json.loads(freeze_manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FinalTestLockError(
            f"Invalid freeze manifest JSON at {freeze_manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise FinalTestLockError("Freeze manifest must be a JSON object.")
    missing = [key for key in REQUIRED_FREEZE_KEYS if not manifest.get(key)]
    if missing:
        raise FinalTestLockError(
            f"Freeze manifest at {freeze_manifest_path} is incomplete; missing {missing}."
        )
    return manifest


def validate_final_test_authorization(
    authorization_path: Path,
    freeze_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Require committed human-lead authorization matching freeze SHA before final-test access."""
    if not authorization_path.is_file():
        raise FinalTestLockError(
            f"Final test authorization missing at {authorization_path}; a committed attestation "
            "final_test_authorization.json matching freeze_manifest_sha256 is required."
        )
    try:
        auth = json.loads(authorization_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FinalTestLockError(
            f"Invalid final test authorization JSON at {authorization_path}: {exc}"
        ) from exc
    if not isinstance(auth, dict):
        raise FinalTestLockError("Final test authorization must be a JSON object.")
    if auth.get("authorized") is not True:
        raise FinalTestLockError("Final test authorization has authorized != true.")

    expected_sha = str(freeze_manifest.get("freeze_manifest_sha256") or "").strip()
    auth_sha = str(auth.get("freeze_manifest_sha256") or "").strip()
    if not expected_sha or auth_sha != expected_sha:
        raise FinalTestLockError(
            f"Final test authorization freeze_manifest_sha256 mismatch "
            f"(auth={auth_sha!r} != freeze={expected_sha!r})."
        )

    freeze_ver = str(freeze_manifest.get("freeze_version") or "").strip()
    auth_ver = str(auth.get("freeze_version") or "").strip()
    if freeze_ver and auth_ver != freeze_ver:
        raise FinalTestLockError(
            f"Final test authorization freeze_version mismatch "
            f"(auth={auth_ver!r} != freeze={freeze_ver!r})."
        )

    approved_by = str(auth.get("approved_by") or "").strip()
    if not approved_by:
        raise FinalTestLockError("Final test authorization missing non-empty 'approved_by'.")

    approved_utc = str(auth.get("approved_utc") or "").strip()
    if not approved_utc:
        raise FinalTestLockError("Final test authorization missing 'approved_utc' UTC timestamp.")
    try:
        datetime.fromisoformat(approved_utc.replace("Z", "+00:00"))
    except ValueError as exc:
        raise FinalTestLockError(
            f"Final test authorization has invalid ISO 'approved_utc'={approved_utc!r}."
        ) from exc

    return auth


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def validate_inference_records(
    records: Sequence[Mapping[str, Any]] | pd.DataFrame,
    schema: Mapping[str, Any],
    *,
    strict_extra_fields: bool = True,
) -> tuple[pd.DataFrame, list[int], list[int], list[ValidationIssue]]:
    """Validate inference rows independently, returning valid aligned DataFrame + typed errors."""
    row_list: list[Any]
    if isinstance(records, pd.DataFrame):
        row_list = records.to_dict(orient="records")
    else:
        row_list = list(records)

    required_cols: list[str] = list(schema["required_columns"])
    numeric_cols: set[str] = set(schema["numeric_columns"])
    categorical_cols: set[str] = set(schema["categorical_columns"])
    optional_regime_cols: set[str] = set(schema.get("optional_regime_columns", []))
    allowed_fields = set(required_cols) | optional_regime_cols | {"record_id"}
    forbidden_fields: set[str] = (set(schema.get("forbidden_columns", [])) | {"campaign"}) - {
        "record_id"
    }
    bounds: dict[str, tuple[float, float]] = {
        k: (float(v[0]), float(v[1])) for k, v in schema.get("numeric_bounds", {}).items()
    }

    valid_rows: list[dict[str, Any]] = []
    valid_row_indices: list[int] = []
    valid_record_ids: list[int] = []
    errors: list[ValidationIssue] = []
    seen_record_ids: set[int] = set()

    for idx, row in enumerate(row_list):
        if not isinstance(row, Mapping):
            errors.append(
                ValidationIssue(
                    row_index=idx,
                    record_id=None,
                    field="__row__",
                    code="invalid_shape",
                    message=f"Expected mapping/object row, got {type(row).__name__}.",
                )
            )
            continue

        # Parse optional record_id first for error attribution
        raw_rid = row.get("record_id", idx)
        parsed_rid: int | None = None
        rid_error: ValidationIssue | None = None
        if _is_missing_scalar(raw_rid):
            parsed_rid = idx
        elif isinstance(raw_rid, (bool, np.bool_)):
            rid_error = ValidationIssue(
                row_index=idx,
                record_id=None,
                field="record_id",
                code="invalid_type",
                message=f"record_id must be an integer, got {raw_rid!r}.",
            )
        elif isinstance(raw_rid, (int, np.integer)):
            parsed_rid = int(raw_rid)
        elif isinstance(raw_rid, (float, np.floating, numbers.Real)):
            try:
                f_rid = float(raw_rid)
            except OverflowError:
                rid_error = ValidationIssue(
                    row_index=idx,
                    record_id=None,
                    field="record_id",
                    code="out_of_range",
                    message=f"record_id must be <= {MAX_RECORD_ID}.",
                )
            else:
                if not math.isfinite(f_rid) or not f_rid.is_integer():
                    rid_error = ValidationIssue(
                        row_index=idx,
                        record_id=None,
                        field="record_id",
                        code="invalid_type",
                        message=f"record_id must be a finite integer, got {raw_rid!r}.",
                    )
                elif f_rid < 0 or f_rid > float(MAX_RECORD_ID):
                    rid_error = ValidationIssue(
                        row_index=idx,
                        record_id=None,
                        field="record_id",
                        code="out_of_range",
                        message=f"record_id must be in [0, {MAX_RECORD_ID}].",
                    )
                else:
                    parsed_rid = int(f_rid)
        else:
            rid_error = ValidationIssue(
                row_index=idx,
                record_id=None,
                field="record_id",
                code="invalid_type",
                message=f"record_id must be an integer, got {raw_rid!r}.",
            )

        if rid_error is None and parsed_rid is not None:
            if parsed_rid < 0 or parsed_rid > MAX_RECORD_ID:
                rid_error = ValidationIssue(
                    row_index=idx,
                    record_id=None,
                    field="record_id",
                    code="out_of_range",
                    message=f"record_id must be in [0, {MAX_RECORD_ID}], got {parsed_rid}.",
                )
            elif parsed_rid in seen_record_ids:
                rid_error = ValidationIssue(
                    row_index=idx,
                    record_id=parsed_rid,
                    field="record_id",
                    code="duplicate_record_id",
                    message=f"Duplicate record_id {parsed_rid} in batch.",
                )

        if rid_error is not None:
            errors.append(rid_error)
            continue
        assert parsed_rid is not None

        row_issues: list[ValidationIssue] = []
        keys = set(row.keys())

        forbidden_hits = sorted(keys & forbidden_fields)
        for field in forbidden_hits:
            row_issues.append(
                ValidationIssue(
                    row_index=idx,
                    record_id=parsed_rid,
                    field=field,
                    code="forbidden_field",
                    message=f"Forbidden field '{field}' is not allowed in inference input.",
                )
            )

        if strict_extra_fields:
            extra_hits = sorted((keys - allowed_fields) - forbidden_fields)
            for field in extra_hits:
                row_issues.append(
                    ValidationIssue(
                        row_index=idx,
                        record_id=parsed_rid,
                        field=field,
                        code="unexpected_field",
                        message=f"Unexpected field '{field}' rejected by strict schema.",
                    )
                )

        cleaned: dict[str, Any] = {}
        for col in required_cols:
            if col not in row or _is_missing_scalar(row[col]):
                row_issues.append(
                    ValidationIssue(
                        row_index=idx,
                        record_id=parsed_rid,
                        field=col,
                        code="missing_field",
                        message=f"Required field '{col}' is missing or null.",
                    )
                )
                continue

            val = row[col]
            if col in numeric_cols:
                if isinstance(val, (bool, np.bool_)) or not isinstance(
                    val, (int, float, np.integer, np.floating, numbers.Real)
                ):
                    row_issues.append(
                        ValidationIssue(
                            row_index=idx,
                            record_id=parsed_rid,
                            field=col,
                            code="invalid_type",
                            message=f"Numeric field '{col}' expected number, got {val!r}.",
                        )
                    )
                    continue
                try:
                    fval = float(val)
                except OverflowError:
                    row_issues.append(
                        ValidationIssue(
                            row_index=idx,
                            record_id=parsed_rid,
                            field=col,
                            code="out_of_range",
                            message=f"Field '{col}' exceeds finite float range.",
                        )
                    )
                    continue
                if not math.isfinite(fval):
                    row_issues.append(
                        ValidationIssue(
                            row_index=idx,
                            record_id=parsed_rid,
                            field=col,
                            code="non_finite",
                            message=f"Numeric field '{col}' must be finite, got {val!r}.",
                        )
                    )
                    continue
                if col in bounds:
                    lo, hi = bounds[col]
                    if fval < lo or fval > hi:
                        row_issues.append(
                            ValidationIssue(
                                row_index=idx,
                                record_id=parsed_rid,
                                field=col,
                                code="out_of_range",
                                message=f"Field '{col}'={fval} outside bounds [{lo}, {hi}].",
                            )
                        )
                        continue
                cleaned[col] = fval
            elif col in categorical_cols:
                if not isinstance(val, str):
                    row_issues.append(
                        ValidationIssue(
                            row_index=idx,
                            record_id=parsed_rid,
                            field=col,
                            code="invalid_type",
                            message=f"Categorical field '{col}' expected string, got {val!r}.",
                        )
                    )
                    continue
                if len(val) > MAX_CATEGORICAL_LENGTH:
                    row_issues.append(
                        ValidationIssue(
                            row_index=idx,
                            record_id=parsed_rid,
                            field=col,
                            code="out_of_range",
                            message=(
                                f"Categorical field '{col}' length {len(val)} "
                                f"exceeds maximum {MAX_CATEGORICAL_LENGTH}."
                            ),
                        )
                    )
                    continue
                stripped = val.strip()
                if not stripped:
                    row_issues.append(
                        ValidationIssue(
                            row_index=idx,
                            record_id=parsed_rid,
                            field=col,
                            code="invalid_shape",
                            message=f"Categorical field '{col}' must be a non-empty string.",
                        )
                    )
                    continue
                cleaned[col] = stripped

        if row_issues:
            errors.extend(row_issues)
            continue

        seen_record_ids.add(parsed_rid)
        valid_rows.append(cleaned)
        valid_row_indices.append(idx)
        valid_record_ids.append(parsed_rid)

    valid_df = (
        pd.DataFrame(valid_rows, columns=required_cols)
        if valid_rows
        else pd.DataFrame(columns=required_cols)
    )
    return valid_df, valid_row_indices, valid_record_ids, errors
