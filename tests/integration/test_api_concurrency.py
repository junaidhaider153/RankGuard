"""Concurrency, atomic swap, single-load rollback, and import-hygiene tests (S-08)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import pytest
from fastapi.testclient import TestClient

from rankguard.api import create_app
from rankguard.config import get_repo_root, load_configs
from rankguard.data import load_dev_data
from rankguard.predict import BundleManager
from rankguard.storage import LocalSQLiteStore


def test_import_rankguard_api_has_no_side_effects_and_default_db_uses_repo_root(
    tmp_path: Path,
) -> None:
    """S-08: importing rankguard.api from another CWD creates no .rankguard/telemetry.db."""
    repo_root = get_repo_root()
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    proc = subprocess.run(
        [sys.executable, "-c", "import rankguard.api as a; assert not hasattr(a, 'app')"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not (tmp_path / ".rankguard").exists()

    # Relative default SQLite path resolves to repo_root/.rankguard/telemetry.db, not CWD
    default_store = LocalSQLiteStore()
    assert default_store.db_path == repo_root / ".rankguard" / "telemetry.db"


@pytest.mark.needs_data
def test_rollback_single_load_and_registry_failure_restores_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-08: rollback loads joblibs once and never leaves registry diverging from active state."""
    root = get_repo_root()
    bundles_copy = tmp_path / "artifacts"
    shutil.copytree(root / "artifacts" / "v1.0.2", bundles_copy / "v1.0.2")
    shutil.copytree(root / "artifacts" / "v1.0.0", bundles_copy / "v1.0.0")
    shutil.copytree(root / "artifacts" / "v0.9.0", bundles_copy / "v0.9.0")
    shutil.copytree(root / "artifacts" / "v1.0.0", bundles_copy / "v0.8.0")
    (bundles_copy / "v0.8.0" / "freeze_manifest.json").unlink()

    cfg, pol_cfg = load_configs()
    store = LocalSQLiteStore(db_path=tmp_path / "rb.db", default_bundle_version="v1.0.2")
    mgr = BundleManager(bundles_root=bundles_copy, store=store, bank_cfg=cfg, policy_cfg=pol_cfg)
    assert mgr.load("v1.0.2"), mgr.status_reason
    assert mgr.health_payload()["model_version"] == "v1.0.2"

    # D-7 / P1-1: Production manager must refuse rollback to drill_only v0.9.0
    with pytest.raises(RuntimeError, match="drill_only_blocked"):
        mgr.rollback("v0.9.0", "blocked_in_production")
    assert mgr.active_version == "v1.0.2"

    # Count joblib.load calls during production rollback -> must be exactly 4 (no double load)
    orig_joblib_load = joblib.load
    load_count = 0

    def _counting_load(path: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal load_count
        load_count += 1
        return orig_joblib_load(path, *args, **kwargs)

    monkeypatch.setattr("rankguard.predict.joblib.load", _counting_load)
    assert mgr.rollback("v1.0.0", "single_load_check", activated_by="tester") is True
    assert load_count == 4
    assert mgr.health_payload()["model_version"] == "v1.0.0"
    assert store.get_active_bundle_version() == "v1.0.0"

    # Failed rollback (unfrozen bundle) keeps active bundle and registry untouched
    with pytest.raises(RuntimeError, match="lacks freeze_manifest"):
        mgr.rollback("v0.8.0", "bad_unfrozen")
    assert mgr.active_version == "v1.0.0"
    assert store.get_active_bundle_version() == "v1.0.0"

    # Store failure rolls back in-memory snapshot atomically so registry & memory never diverge
    def _failing_set(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("sqlite write failure")

    monkeypatch.setattr(store, "set_active_bundle_version", _failing_set)
    with pytest.raises(OSError, match="sqlite write failure"):
        mgr.rollback("v1.0.2", "should_revert")
    assert mgr.active_version == "v1.0.0"
    assert mgr.health_payload()["model_version"] == "v1.0.0"


@pytest.mark.req("OPS-007")
@pytest.mark.needs_data
def test_concurrent_predict_batch_and_50_rollbacks_no_mixed_version(tmp_path: Path) -> None:
    """S-08: 8 scoring threads x 50 rollbacks produce zero mixed-version or failed responses."""
    root = get_repo_root()
    bundles_copy = tmp_path / "artifacts"
    shutil.copytree(root / "artifacts" / "v1.0.2", bundles_copy / "v1.0.2")
    shutil.copytree(root / "artifacts" / "v0.9.0", bundles_copy / "v0.9.0")

    cfg, pol_cfg = load_configs()
    dev_df = load_dev_data(cfg)
    mgr_probe = BundleManager(
        bundles_root=bundles_copy,
        bank_cfg=cfg,
        policy_cfg=pol_cfg,
        allow_drill_only=True,
    )
    assert mgr_probe.load("v1.0.2")
    req_cols = list(mgr_probe.feature_schema["required_columns"])

    sample = dev_df.iloc[28831:28841].copy()
    records = [
        {
            "record_id": int(r["record_id"]),
            **{c: r[c].item() if hasattr(r[c], "item") else r[c] for c in req_cols},
        }
        for _, r in sample.iterrows()
    ]

    # Precompute exact signature probability per bundle version to detect any mixed-version response
    expected_probs: dict[str, list[float]] = {}
    for ver in ("v0.9.0", "v1.0.2"):
        m = BundleManager(
            bundles_root=bundles_copy,
            bank_cfg=cfg,
            policy_cfg=pol_cfg,
            allow_drill_only=True,
        )
        assert m.load(ver)
        out = m.score_batch(records, log_telemetry=False)
        expected_probs[ver] = [r["subscription_probability"] for r in out["results"]]

    store = LocalSQLiteStore(db_path=tmp_path / "stress.db", default_bundle_version="v1.0.2")
    mgr = BundleManager(
        bundles_root=bundles_copy,
        store=store,
        bank_cfg=cfg,
        policy_cfg=pol_cfg,
        allow_drill_only=True,
    )
    assert mgr.load("v1.0.2")
    client = TestClient(create_app(manager=mgr))

    stop_flag = False
    errors: list[str] = []

    def _worker(worker_id: int) -> int:
        served = 0
        while not stop_flag or served < 10:
            resp = client.post("/predict-batch", json={"records": records})
            if resp.status_code != 200:
                errors.append(f"worker={worker_id} status={resp.status_code} body={resp.text}")
                break
            body = resp.json()
            mv = body["model_version"]
            if mv not in expected_probs:
                errors.append(f"unexpected model_version={mv!r}")
                break
            got_probs = [r["subscription_probability"] for r in body["results"]]
            if got_probs != expected_probs[mv]:
                errors.append(f"mixed-version response for model_version={mv}: {got_probs[:2]}")
                break
            served += 1
        return served

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_worker, i) for i in range(8)]
        for step in range(50):
            target = "v0.9.0" if step % 2 == 0 else "v1.0.2"
            assert mgr.rollback(target, f"stress_{step}", activated_by="stress_test") is True
        stop_flag = True
        counts = [f.result() for f in futures]

    assert not errors, f"Concurrency errors detected: {errors}"
    assert all(c >= 10 for c in counts)


@pytest.mark.req("SVC-011")
def test_p13_bundle_load_is_single_read_bytesio_toctou_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-3: Bundle load reads each artifact once, hashes in RAM, and unpickles via BytesIO."""
    import io

    from rankguard import predict as rg_predict

    root = get_repo_root()
    bundles_copy = tmp_path / "artifacts"
    shutil.copytree(root / "artifacts" / "v1.0.2", bundles_copy / "v1.0.2")

    read_counts: dict[str, int] = {}
    orig_read_hash = rg_predict.read_and_hash_bytes
    orig_joblib_load = joblib.load
    joblib_sources: list[type[Any]] = []

    def _counting_read_hash(path: Path) -> tuple[bytes, str]:
        read_counts[path.name] = read_counts.get(path.name, 0) + 1
        return orig_read_hash(path)

    def _inspecting_joblib_load(src: Any, *args: Any, **kwargs: Any) -> Any:
        joblib_sources.append(type(src))
        # Simulate attacker corrupting disk bytes right before joblib.load runs:
        # BytesIO already holds verified buffer so load succeeds cleanly.
        (bundles_copy / "v1.0.2" / "calibrator.joblib").write_bytes(b"corrupted-after-check")
        return orig_joblib_load(src, *args, **kwargs)

    monkeypatch.setattr(rg_predict, "read_and_hash_bytes", _counting_read_hash)
    monkeypatch.setattr(rg_predict.joblib, "load", _inspecting_joblib_load)

    cfg, pol_cfg = load_configs()
    mgr = BundleManager(bundles_root=bundles_copy, bank_cfg=cfg, policy_cfg=pol_cfg)
    assert mgr.load("v1.0.2") is True, mgr.status_reason

    # Every manifest & verified artifact was read from disk at most once (zero second read)
    assert read_counts["freeze_manifest.json"] == 1
    assert read_counts["bundle_manifest.json"] == 1
    assert read_counts["calibrator.joblib"] == 1
    assert read_counts["clf_pipeline.joblib"] == 1
    # All 4 binary unpickles came from in-memory io.BytesIO buffers, not disk Paths
    assert len(joblib_sources) == 4
    assert all(issubclass(src_t, io.BytesIO) for src_t in joblib_sources)
