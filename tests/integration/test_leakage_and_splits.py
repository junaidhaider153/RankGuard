"""Integration tests for immutable temporal splits, order preservation, and leakage guards."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from rankguard.config import get_repo_root, load_bank_marketing_config
from rankguard.data import load_dev_data, load_partition
from rankguard.validation import (
    FeatureContractError,
    SplitContractError,
    assert_no_final_test_rows,
    validate_no_forbidden_columns,
    validate_partition_invariants,
    validate_record_id_order,
    verify_split_manifest,
    write_split_manifest,
)


@pytest.mark.req("DATA-005", "SPLIT-001")
def test_split_manifest_roundtrip_and_invariants(tmp_path: Path) -> None:
    cfg = load_bank_marketing_config()
    manifest_path = tmp_path / "split_manifest.json"
    write_split_manifest(cfg, manifest_path)
    manifest = verify_split_manifest(manifest_path, cfg)

    # Disjointness and union == 0..41187
    seen_ids: set[int] = set()
    for name, (start, end) in manifest.partitions.items():
        part_ids = set(range(start, end))
        assert seen_ids.isdisjoint(part_ids), f"Partition {name} overlaps prior partitions."
        seen_ids |= part_ids
    assert seen_ids == set(range(cfg.dataset.expected_rows))
    validate_partition_invariants(manifest.partitions, cfg.dataset.expected_rows)


@pytest.mark.req("SPLIT-001")
def test_split_manifest_immutability_and_tamper_detection(tmp_path: Path) -> None:
    cfg = load_bank_marketing_config()
    manifest_path = tmp_path / "split_manifest.json"
    write_split_manifest(cfg, manifest_path)

    # Writing identical manifest is idempotent
    write_split_manifest(cfg, manifest_path)

    # Writing different data_sha256 without overwrite=True fails
    with pytest.raises(SplitContractError, match="immutable"):
        write_split_manifest(cfg, manifest_path, data_sha256="0" * 64)

    # Tampering with partition bounds breaks hash verification
    tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered["partitions"]["train"] = [0, 24000]
    manifest_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(SplitContractError, match="hash mismatch"):
        verify_split_manifest(manifest_path, cfg)


@pytest.mark.req("SPLIT-004")
def test_order_preservation_rejects_shuffled_ids() -> None:
    validate_record_id_order([0, 1, 2, 3, 4], expected_start=0)
    with pytest.raises(SplitContractError, match="order violated"):
        validate_record_id_order([0, 2, 1, 3, 4], expected_start=0)
    with pytest.raises(SplitContractError, match="unique"):
        validate_record_id_order([0, 1, 1, 3, 4], expected_start=0)


def test_assert_no_final_test_rows_blocks_sealed_ids() -> None:
    cfg = load_bank_marketing_config()
    ok_df = pd.DataFrame({"record_id": [0, 100, 32949], "age": [30, 40, 50]})
    assert_no_final_test_rows(ok_df, cfg)

    with pytest.raises(FeatureContractError):
        validate_no_forbidden_columns(["age", "duration"], cfg, feature_set="set_a")


@pytest.mark.req("DATA-005", "SPLIT-002")
@pytest.mark.needs_data
def test_dev_partitions_disjoint_ordered_and_cover_dev_range() -> None:
    root = get_repo_root()
    cfg = load_bank_marketing_config()
    dev_path = root / cfg.dataset.dev_frame_path
    if not dev_path.is_file():
        pytest.skip("Development parquet not present locally.")

    dev_df = load_dev_data(cfg, dev_path=dev_path)
    assert len(dev_df) == cfg.splits.partitions.final_test[0]

    train_df = load_partition("train", cfg, dev_path=dev_path)
    cal_df = load_partition("calibration", cfg, dev_path=dev_path)
    pol_df = load_partition("policy_validation", cfg, dev_path=dev_path)

    train_ids = set(train_df["record_id"].tolist())
    cal_ids = set(cal_df["record_id"].tolist())
    pol_ids = set(pol_df["record_id"].tolist())

    assert train_ids.isdisjoint(cal_ids)
    assert train_ids.isdisjoint(pol_ids)
    assert cal_ids.isdisjoint(pol_ids)
    assert train_ids | cal_ids | pol_ids == set(range(cfg.splits.partitions.final_test[0]))

    validate_record_id_order(train_df["record_id"], expected_start=0)
    validate_record_id_order(
        cal_df["record_id"], expected_start=cfg.splits.partitions.calibration[0]
    )
    validate_record_id_order(
        pol_df["record_id"], expected_start=cfg.splits.partitions.policy_validation[0]
    )
