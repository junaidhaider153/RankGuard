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
    sealed_dir = tmp_path / "external_sealed"
    sealed_dir.mkdir(parents=True, exist_ok=True)
    sealed_p = sealed_dir / "final_test.parquet"
    pd.DataFrame({"record_id": list(range(start, end)), "age": [40] * n}).to_parquet(
        sealed_p, index=False, engine="pyarrow"
    )

    freeze_p = tmp_path / "freeze_manifest.json"
    freeze_p.write_text(
        json.dumps(
            {
                "freeze_version": "v1.0.2",
                "data_sha256": "d" * 64,
                "split_sha256": "s" * 64,
                "release_gates_sha256": "r" * 64,
                "freeze_manifest_sha256": "f" * 64,
                "artifacts": {"clf_pipeline.joblib": "a" * 64},
            }
        ),
        encoding="utf-8",
    )
    auth_p = tmp_path / "final_test_authorization.json"
    auth_p.write_text(
        json.dumps(
            {
                "authorized": True,
                "freeze_version": "v1.0.2",
                "freeze_manifest_sha256": "f" * 64,
                "approved_by": "human_lead",
                "approved_utc": "2026-12-07T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    # P1-5: Missing authorization fails closed even when allow_final_test=True
    with pytest.raises(FinalTestLockError, match="authorization"):
        load_final_test(
            cfg,
            freeze_manifest_path=freeze_p,
            sealed_path=sealed_p,
            allow_final_test=True,
            authorization_path=tmp_path / "missing_auth.json",
        )

    # P1-5: Sealed path inside agent workspace fails closed even with valid authorization
    with pytest.raises(FinalTestLockError, match="inside agent workspace"):
        load_final_test(
            cfg,
            freeze_manifest_path=freeze_p,
            sealed_path=get_repo_root() / "data" / "sealed" / "final_test.parquet",
            allow_final_test=True,
            authorization_path=auth_p,
        )

    loaded = load_final_test(
        cfg,
        freeze_manifest_path=freeze_p,
        sealed_path=sealed_p,
        allow_final_test=True,
        authorization_path=auth_p,
    )
    assert len(loaded) == n

    access_log = sealed_dir / "final_test_access_log.json"
    ws_receipt = sealed_dir / ".final_test_consumed.json"
    ext_receipt = sealed_dir / ".final_test.consumed.json"
    assert access_log.is_file()
    assert ext_receipt.is_file()
    access_log.unlink()
    ws_receipt.unlink()

    # External sidecar receipt stays locked even if access_log + workspace receipt are deleted
    with pytest.raises(FinalTestLockError, match="consumed lock receipt"):
        load_final_test(
            cfg,
            freeze_manifest_path=freeze_p,
            sealed_path=sealed_p,
            allow_final_test=True,
            authorization_path=auth_p,
        )


@pytest.mark.req("GOV-002", "SPLIT-003")
def test_p15_authorization_manifest_rejects_mismatch_false_and_missing_approver(
    tmp_path: Path,
) -> None:
    """P1-5: validate_final_test_authorization enforces schema, freeze SHA match, and approver."""
    from rankguard.validation import validate_final_test_authorization

    fm = {"freeze_version": "v1.0.2", "freeze_manifest_sha256": "abc123"}
    auth_p = tmp_path / "final_test_authorization.json"

    for bad_payload, msg in (
        ({"authorized": False, "freeze_manifest_sha256": "abc123"}, "authorized != true"),
        (
            {
                "authorized": True,
                "freeze_version": "v1.0.2",
                "freeze_manifest_sha256": "wrong",
                "approved_by": "lead",
                "approved_utc": "2026-12-07T00:00:00Z",
            },
            "mismatch",
        ),
        (
            {
                "authorized": True,
                "freeze_version": "v1.0.1",
                "freeze_manifest_sha256": "abc123",
                "approved_by": "lead",
                "approved_utc": "2026-12-07T00:00:00Z",
            },
            "freeze_version",
        ),
        (
            {
                "authorized": True,
                "freeze_version": "v1.0.2",
                "freeze_manifest_sha256": "abc123",
                "approved_by": "  ",
                "approved_utc": "2026-12-07T00:00:00Z",
            },
            "approved_by",
        ),
    ):
        auth_p.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(FinalTestLockError, match=msg):
            validate_final_test_authorization(auth_p, fm)
