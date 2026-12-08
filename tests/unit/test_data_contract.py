"""Unit tests for config loading, raw CSV provenance/hash checks, and acquisition contracts."""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from rankguard.cli import app
from rankguard.config import (
    BankMarketingConfig,
    get_repo_root,
    load_bank_marketing_config,
    load_configs,
    load_policy_config,
)
from rankguard.data import (
    acquire_dataset,
    extract_member_from_nested_zip,
    load_dev_data,
    verify_and_load_raw_csv,
)
from rankguard.validation import (
    RAW_EXPECTED_COLUMNS,
    DataContractError,
    FeatureContractError,
    FrozenError,
    SplitContractError,
    get_set_a_columns,
    get_set_b_columns,
    validate_no_forbidden_columns,
)


@pytest.mark.req("NFR-002")
def test_load_configs_valid() -> None:
    bank_cfg, policy_cfg = load_configs()
    assert bank_cfg.dataset.expected_rows == 41188
    assert bank_cfg.dataset.expected_raw_columns == 21
    assert policy_cfg.policy.capacity_fraction == pytest.approx(0.20)


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    root = get_repo_root()
    bank_yaml = (root / "configs" / "bank_marketing.yaml").read_text(encoding="utf-8")
    raw_bank = yaml.safe_load(bank_yaml)
    raw_bank["unexpected_section"] = {"foo": "bar"}
    bad_bank = tmp_path / "bad_bank.yaml"
    bad_bank.write_text(yaml.safe_dump(raw_bank), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_bank_marketing_config(bad_bank)

    pol_yaml = (root / "configs" / "policy_default.yaml").read_text(encoding="utf-8")
    raw_pol = yaml.safe_load(pol_yaml)
    raw_pol["policy"]["extra_field"] = 123
    bad_pol = tmp_path / "bad_policy.yaml"
    bad_pol.write_text(yaml.safe_dump(raw_pol), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_policy_config(bad_pol)


def test_config_rejects_non_contiguous_partitions(tmp_path: Path) -> None:
    root = get_repo_root()
    bank_yaml = (root / "configs" / "bank_marketing.yaml").read_text(encoding="utf-8")
    raw_bank = yaml.safe_load(bank_yaml)
    raw_bank["splits"]["partitions"]["calibration"] = [24715, 28831]
    bad_bank = tmp_path / "gap_bank.yaml"
    bad_bank.write_text(yaml.safe_dump(raw_bank), encoding="utf-8")

    with pytest.raises(ValidationError, match="Partition discontinuity"):
        load_bank_marketing_config(bad_bank)


@pytest.mark.req("DATA-002", "DATA-003")
def test_wrong_hash_rejected(tmp_path: Path) -> None:
    cfg = load_bank_marketing_config()
    bad_csv = tmp_path / "fake.csv"
    header = ";".join(RAW_EXPECTED_COLUMNS)
    fields = [
        "30",
        *(["unknown"] * 9),
        "100",
        "1",
        "999",
        "0",
        "nonexistent",
        *(["1.1"] * 5),
        "no",
    ]
    row = ";".join(fields)
    bad_csv.write_text(f"{header}\n{row}\n", encoding="utf-8")

    with pytest.raises(DataContractError, match="byte size mismatch|SHA-256 mismatch"):
        verify_and_load_raw_csv(bad_csv, cfg)


@pytest.mark.req("DATA-002", "DATA-003")
def test_wrong_sha256_on_same_byte_size_rejected(tmp_path: Path) -> None:
    cfg = load_bank_marketing_config()
    bad_csv = tmp_path / "tampered.csv"
    bad_csv.write_bytes(b"x" * cfg.dataset.expected_bytes)

    with pytest.raises(DataContractError, match="SHA-256 mismatch"):
        verify_and_load_raw_csv(bad_csv, cfg)


@pytest.mark.req("DATA-001")
def test_extract_member_from_nested_zip() -> None:
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as izf:
        izf.writestr("bank-additional/bank-additional-full.csv", b"age;y\n30;no\n")
    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, "w") as ozf:
        ozf.writestr("bank-additional.zip", inner_buf.getvalue())

    extracted = extract_member_from_nested_zip(
        outer_buf.getvalue(),
        inner_archive="bank-additional.zip",
        member_path="bank-additional/bank-additional-full.csv",
    )
    assert extracted == b"age;y\n30;no\n"


@pytest.mark.req("DATA-001")
def test_download_failure_retries_and_gives_readable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_bank_marketing_config()
    sleep_calls: list[float] = []

    def fail_urlopen(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("offline test")

    monkeypatch.setattr("urllib.request.urlopen", fail_urlopen)

    with pytest.raises(DataContractError, match="Manual fallback"):
        acquire_dataset(
            cfg,
            root=tmp_path,
            force_download=True,
            base_backoff_seconds=0.5,
            sleep_fn=sleep_calls.append,
        )
    assert sleep_calls == [0.5, 1.0]


@pytest.mark.req("FEAT-006")
def test_forbidden_columns_rejected() -> None:
    cfg = load_bank_marketing_config()
    set_a_cols = get_set_a_columns(cfg, variant="A_no_regime")
    assert "duration" not in set_a_cols
    assert "y" not in set_a_cols
    assert "record_id" not in set_a_cols
    assert "campaign" not in set_a_cols
    validate_no_forbidden_columns(set_a_cols, cfg, feature_set="set_a")

    for forbidden in ("duration", "y", "record_id", "campaign", "euribor3m"):
        with pytest.raises(FeatureContractError):
            validate_no_forbidden_columns([*set_a_cols, forbidden], cfg, feature_set="set_a")

    set_b_cols = get_set_b_columns(cfg)
    validate_no_forbidden_columns(set_b_cols, cfg, feature_set="set_b")
    for forbidden in ("duration", "y", "record_id", "campaign"):
        with pytest.raises(FeatureContractError):
            validate_no_forbidden_columns([*set_b_cols, forbidden], cfg, feature_set="set_b")


@pytest.mark.needs_data
def test_real_csv_provenance_and_manifest() -> None:
    root = get_repo_root()
    cfg = load_bank_marketing_config()
    csv_path = root / cfg.dataset.raw_local_path
    if not csv_path.is_file():
        pytest.skip("Raw CSV not present locally.")

    df, byte_size, sha256 = verify_and_load_raw_csv(csv_path, cfg)
    assert byte_size == cfg.dataset.expected_bytes
    assert sha256 == cfg.dataset.expected_sha256
    assert df.shape == (cfg.dataset.expected_rows, cfg.dataset.expected_raw_columns + 1)
    assert df["record_id"].iloc[0] == 0
    assert df["record_id"].iloc[-1] == cfg.dataset.expected_rows - 1

    manifest_path = root / "data" / "manifests" / "data_manifest.json"
    if manifest_path.is_file():
        manifest_text = manifest_path.read_text(encoding="utf-8")
        manifest = json.loads(manifest_text)
        assert manifest["sha256"] == cfg.dataset.expected_sha256
        assert manifest["label_set_verified"] == ["no", "yes"]
        assert "yes_count" not in manifest
        assert "no_count" not in manifest


@pytest.mark.req("DATA-002")
def test_cli_acquire_invalid_csv_exits_nonzero(tmp_path: Path) -> None:
    runner = CliRunner()
    bad_csv = tmp_path / "missing.csv"
    result = runner.invoke(app, ["acquire", "--csv-path", str(bad_csv)])
    assert result.exit_code == 1
    assert "ERROR:" in result.output


@pytest.mark.req("GOV-005")
def test_cli_handover_builds_archive() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["handover"])
    assert result.exit_code == 0, result.output
    assert "handover" in result.output.lower()
    assert (get_repo_root() / "handover" / "rankguard-handover.zip").is_file()


@pytest.mark.req("NFR-001", "DATA-001")
def test_p23_optional_typer_and_pyarrow_import_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P2-3: Missing optional typer/pyarrow emit actionable rankguard[train] ImportError."""
    import builtins
    import importlib.util

    real_find_spec = importlib.util.find_spec

    def _no_pyarrow_spec(name: str, package: str | None = None) -> object | None:
        if name == "pyarrow":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _no_pyarrow_spec)
    dummy_dev = tmp_path / "dev.parquet"
    dummy_dev.write_bytes(b"placeholder")
    with pytest.raises(ImportError, match=r"rankguard\[train\]"):
        load_dev_data(load_bank_marketing_config(), dev_path=dummy_dev)

    real_import = builtins.__import__

    def _no_typer_import(
        name: str,
        globals_: dict[str, object] | None = None,
        locals_: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "typer" or name.startswith("typer."):
            raise ImportError("simulated missing typer")
        return real_import(name, globals_, locals_, fromlist, level)

    cli_path = get_repo_root() / "src" / "rankguard" / "cli.py"
    spec = importlib.util.spec_from_file_location("_test_cli_no_typer", cli_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(builtins, "__import__", _no_typer_import)
    with pytest.raises(ImportError, match=r"rankguard\[train\]"):
        spec.loader.exec_module(mod)


@pytest.mark.req("DATA-006", "SPLIT-003")
def test_acquire_refuses_after_freeze(tmp_path: Path) -> None:
    cfg = load_bank_marketing_config()
    freeze_dir = tmp_path / "artifacts" / "v1.0.0"
    freeze_dir.mkdir(parents=True)
    (freeze_dir / "freeze_manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FrozenError, match="after model freeze"):
        acquire_dataset(cfg, root=tmp_path)


@pytest.mark.req("DATA-001", "DATA-004", "SPLIT-001")
def test_acquire_verify_only_rebuilds_dev_without_modifying_manifests_or_sealing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-4: --verify-only rebuilds dev.parquet while manifests & sealed stay untouched."""
    header = ";".join(RAW_EXPECTED_COLUMNS)
    row_no = ";".join(
        [
            "30",
            *(["unknown"] * 9),
            "100",
            "1",
            "999",
            "0",
            "nonexistent",
            *(["1.1"] * 5),
            "no",
        ]
    )
    row_yes = row_no[:-2] + "yes"
    csv_text = "\n".join([header, *([row_no, row_yes] * 10)]) + "\n"
    raw_csv = tmp_path / "raw_input.csv"
    raw_bytes = csv_text.encode("utf-8")
    raw_csv.write_bytes(raw_bytes)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()

    raw_cfg = load_bank_marketing_config().model_dump()
    raw_cfg["dataset"]["expected_rows"] = 20
    raw_cfg["dataset"]["expected_bytes"] = len(raw_bytes)
    raw_cfg["dataset"]["expected_sha256"] = raw_sha
    raw_cfg["splits"]["partitions"] = {
        "train": [0, 10],
        "calibration": [10, 13],
        "policy_validation": [13, 16],
        "final_test": [16, 20],
    }
    raw_cfg["splits"]["forward_folds"] = [
        {"name": "fold_1", "train": [0, 4], "val": [4, 6]},
        {"name": "fold_2", "train": [0, 6], "val": [6, 8]},
        {"name": "fold_3", "train": [0, 8], "val": [8, 10]},
    ]
    small_cfg = BankMarketingConfig.model_validate(raw_cfg)

    # Initial acquisition writes manifests and both parquets
    init_res = acquire_dataset(small_cfg, root=tmp_path, raw_csv_path=raw_csv)
    assert init_res.dev_rows == 16
    dm_bytes = init_res.data_manifest_path.read_bytes()
    sm_bytes = init_res.split_manifest_path.read_bytes()

    # Simulate frozen clean checkout: freeze exists, interim & sealed absent
    init_res.dev_parquet_path.unlink()
    init_res.sealed_parquet_path.unlink()
    freeze_dir = tmp_path / "artifacts" / "v1.0.1"
    freeze_dir.mkdir(parents=True)
    (freeze_dir / "freeze_manifest.json").write_text("{}", encoding="utf-8")

    # Normal acquire is refused post-freeze
    with pytest.raises(FrozenError, match="after model freeze"):
        acquire_dataset(small_cfg, root=tmp_path, raw_csv_path=raw_csv)

    # verify_only succeeds post-freeze, rebuilds dev.parquet, never touches manifests or sealed
    ver_res = acquire_dataset(small_cfg, root=tmp_path, raw_csv_path=raw_csv, verify_only=True)
    assert ver_res.acquisition_mode == "verify_only"
    assert ver_res.dev_rows == 16
    assert ver_res.dev_parquet_path.is_file()
    assert not ver_res.sealed_parquet_path.exists()
    assert ver_res.data_manifest_path.read_bytes() == dm_bytes
    assert ver_res.split_manifest_path.read_bytes() == sm_bytes
    dm_parsed = json.loads(dm_bytes.decode("utf-8"))
    assert dm_parsed["sha256"] == raw_sha
    assert dm_parsed["byte_size"] == len(raw_bytes)
    assert dm_parsed["rows"] == 20 and dm_parsed["raw_columns"] == 21
    assert dm_parsed["label_set_verified"] == ["no", "yes"]
    assert "yes_count" not in dm_parsed and "no_count" not in dm_parsed
    rebuilt_dev = pd.read_parquet(ver_res.dev_parquet_path)
    assert len(rebuilt_dev) == 16
    assert rebuilt_dev["record_id"].tolist() == list(range(16))

    # CLI wiring accepts --verify-only flag cleanly
    monkeypatch.setattr("rankguard.cli.get_repo_root", lambda: tmp_path)
    monkeypatch.setattr("rankguard.cli.load_bank_marketing_config", lambda: small_cfg)
    cli_res = CliRunner().invoke(app, ["acquire", "--verify-only", "--csv-path", str(raw_csv)])
    assert cli_res.exit_code == 0, cli_res.output
    assert "Acquisition mode : verify_only" in cli_res.output
    assert not ver_res.sealed_parquet_path.exists()

    # Manifest tampering fails loudly in verify_only mode
    bad_dm = json.loads(dm_bytes.decode("utf-8"))
    bad_dm["sha256"] = "0" * 64
    init_res.data_manifest_path.write_text(json.dumps(bad_dm), encoding="utf-8")
    with pytest.raises(DataContractError, match="data_manifest mismatch"):
        acquire_dataset(small_cfg, root=tmp_path, raw_csv_path=raw_csv, verify_only=True)

    init_res.data_manifest_path.write_bytes(dm_bytes)
    bad_sm = json.loads(sm_bytes.decode("utf-8"))
    bad_sm["manifest_sha256"] = "0" * 64
    init_res.split_manifest_path.write_text(json.dumps(bad_sm), encoding="utf-8")
    with pytest.raises(SplitContractError, match="hash mismatch"):
        acquire_dataset(small_cfg, root=tmp_path, raw_csv_path=raw_csv, verify_only=True)
