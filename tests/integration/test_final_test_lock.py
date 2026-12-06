"""Integration tests enforcing the sealed final-test lock before freeze sign-off."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from rankguard.config import get_repo_root, load_bank_marketing_config
from rankguard.data import load_final_test, load_partition
from rankguard.validation import FinalTestLockError, assert_no_final_test_rows


@pytest.mark.req("SPLIT-003")
def test_load_final_test_raises_before_freeze(tmp_path: Path) -> None:
    cfg = load_bank_marketing_config()
    missing_freeze = tmp_path / "freeze_manifest.json"
    sealed_dummy = tmp_path / "final_test.parquet"

    with pytest.raises(FinalTestLockError):
        load_final_test(
            cfg,
            freeze_manifest_path=missing_freeze,
            sealed_path=sealed_dummy,
            allow_final_test=False,
        )

    with pytest.raises(FinalTestLockError):
        load_final_test(
            cfg,
            freeze_manifest_path=missing_freeze,
            sealed_path=sealed_dummy,
            allow_final_test=True,
        )


@pytest.mark.req("SPLIT-003")
def test_load_final_test_rejects_incomplete_freeze_manifest(tmp_path: Path) -> None:
    cfg = load_bank_marketing_config()
    bad_freeze = tmp_path / "freeze_manifest.json"
    bad_freeze.write_text(json.dumps({"data_sha256": "abc"}), encoding="utf-8")

    with pytest.raises(FinalTestLockError, match="incomplete"):
        load_final_test(
            cfg,
            freeze_manifest_path=bad_freeze,
            sealed_path=tmp_path / "final_test.parquet",
            allow_final_test=True,
        )


@pytest.mark.req("DATA-006", "SPLIT-003")
def test_load_partition_refuses_final_test() -> None:
    cfg = load_bank_marketing_config()
    with pytest.raises(FinalTestLockError):
        load_partition("final_test", cfg)  # type: ignore[arg-type]


def test_assert_no_final_test_rows_rejects_boundary_id() -> None:
    cfg = load_bank_marketing_config()
    leaky_df = pd.DataFrame({"record_id": [32949, 32950]})
    with pytest.raises(FinalTestLockError):
        assert_no_final_test_rows(leaky_df, cfg)


@pytest.mark.req("DATA-006", "SPLIT-003")
def test_repo_default_final_test_is_locked() -> None:
    root = get_repo_root()
    cfg = load_bank_marketing_config()
    with pytest.raises(FinalTestLockError):
        load_final_test(cfg, freeze_manifest_path=root / "artifacts/v1.0.0/freeze_manifest.json")


@pytest.mark.req("GOV-002")
def test_load_final_test_single_touch_survives_deleted_access_log(tmp_path: Path) -> None:
    cfg = load_bank_marketing_config()
    start, end = cfg.splits.partitions.final_test
    n = end - start
    sealed_p = tmp_path / "final_test.parquet"
    pd.DataFrame({"record_id": list(range(start, end)), "age": [40] * n}).to_parquet(
        sealed_p, index=False, engine="pyarrow"
    )

    freeze_p = tmp_path / "freeze_manifest.json"
    freeze_p.write_text(
        json.dumps(
            {
                "data_sha256": "d" * 64,
                "split_sha256": "s" * 64,
                "release_gates_sha256": "r" * 64,
                "freeze_manifest_sha256": "f" * 64,
                "artifacts": {"clf_pipeline.joblib": "a" * 64},
            }
        ),
        encoding="utf-8",
    )

    loaded = load_final_test(
        cfg,
        freeze_manifest_path=freeze_p,
        sealed_path=sealed_p,
        allow_final_test=True,
    )
    assert len(loaded) == n

    access_log = tmp_path / "final_test_access_log.json"
    assert access_log.is_file()
    access_log.unlink()

    with pytest.raises(FinalTestLockError, match="consumed lock receipt"):
        load_final_test(
            cfg,
            freeze_manifest_path=freeze_p,
            sealed_path=sealed_p,
            allow_final_test=True,
        )
