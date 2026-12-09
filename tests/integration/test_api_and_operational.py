"""Operational API, CLI, security-gate, readiness (503), and rollback tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rankguard.api import create_app
from rankguard.cli import app as cli_app
from rankguard.config import get_repo_root, load_configs
from rankguard.data import load_dev_data
from rankguard.features import resolve_feature_columns
from rankguard.predict import BundleManager
from rankguard.storage.local_sqlite import LocalSQLiteStore


def _sample_records(n: int = 20) -> list[dict]:
    cfg, _ = load_configs()
    dev_df = load_dev_data(cfg)
    p0, _ = cfg.splits.partitions.policy_validation
    cols = list(resolve_feature_columns(cfg, variant="A_no_regime").input_columns)
    out = []
    for _, row in dev_df.iloc[p0 : p0 + n].iterrows():
        rec = {"record_id": int(row["record_id"])}
        for c in cols:
            v = row[c]
            rec[c] = v.item() if hasattr(v, "item") else v
        out.append(rec)
    return out


@pytest.mark.req("SVC-001", "SVC-002", "SVC-003", "SVC-004", "SVC-005", "SVC-006")
@pytest.mark.needs_data
def test_api_health_predict_batch_contracts_and_small_batch(tmp_path) -> None:
    cfg, pol_cfg = load_configs()
    store = LocalSQLiteStore(db_path=tmp_path / "ops.db")
    mgr = BundleManager(
        bundles_root=get_repo_root() / "artifacts",
        store=store,
        bank_cfg=cfg,
        policy_cfg=pol_cfg,
    )
    assert mgr.load(version="v1.0.0")
    client = TestClient(create_app(manager=mgr))

    h = client.get("/health")
    assert h.status_code == 200
    h_json = h.json()
    assert h_json["status"] == "ready"
    assert h_json["model_version"] == "v1.0.0"
    assert h_json["bundle_sha256_verified"] is True
    assert h_json["runtime_verified"] is True

    recs = _sample_records(100)

    # Single predict: no `selected` field
    r_single = client.post("/predict", json=recs[0])
    assert r_single.status_code == 200
    assert "selected" not in r_single.json()
    assert 0.0 <= r_single.json()["subscription_probability"] <= 1.0

    # Single predict rejects forbidden column and unexpected field
    r_forbid = client.post("/predict", json={**recs[0], "duration": 200})
    assert r_forbid.status_code == 422
    assert r_forbid.json()["detail"]["errors"][0]["code"] == "forbidden_field"

    r_extra = client.post("/predict", json={**recs[0], "unknown_extra_col": 123})
    assert r_extra.status_code == 422
    assert r_extra.json()["detail"]["errors"][0]["code"] == "unexpected_field"

    # Mixed batch: 5 bad + 95 valid -> capacity = floor(0.20 * 95) = 19
    mixed = [dict(r) for r in recs]
    mixed[0]["age"] = None
    mixed[1]["duration"] = 50
    del mixed[2]["job"]
    mixed[3]["record_id"] = mixed[4]["record_id"]  # duplicate
    mixed[5]["unexpected_field"] = "bad"
    r_mix = client.post("/predict-batch", json={"records": mixed})
    assert r_mix.status_code == 200
    mj = r_mix.json()
    assert mj["valid_count"] == 95
    assert mj["rejected_count"] == 5
    assert mj["capacity_limit"] == 19
    assert mj["selected_count"] == 19

    # Small batch N < 5 -> selects 0 with warning
    r_small = client.post("/predict-batch", json={"records": recs[:4]})
    assert r_small.status_code == 200
    assert r_small.json()["selected_count"] == 0
    assert "small_batch_floor_zero" in r_small.json()["warnings"]

    # All invalid batch -> HTTP 200, valid_count=0
    bad_all = [{k: v for k, v in r.items() if k != "age"} for r in recs[:3]]
    r_zero = client.post("/predict-batch", json={"records": bad_all})
    assert r_zero.status_code == 200
    assert r_zero.json()["valid_count"] == 0
    assert r_zero.json()["selected_count"] == 0

    # > 1000 rows -> 422; invalid capacity_override -> 422
    too_big = [{**recs[0], "record_id": i + 90000} for i in range(1001)]
    assert client.post("/predict-batch", json={"records": too_big}).status_code == 422
    assert (
        client.post(
            "/predict-batch", json={"records": recs[:10], "capacity_override": 0.9}
        ).status_code
        == 422
    )


@pytest.mark.req("SVC-001", "SVC-009", "SVC-011", "NFR-006")
@pytest.mark.needs_data
def test_corrupt_missing_and_runtime_mismatch_return_503(tmp_path) -> None:
    src_dir = get_repo_root() / "artifacts" / "v1.0.0"

    # 1. Corrupt artifact
    d1 = tmp_path / "b1" / "v1.0.0"
    shutil.copytree(src_dir, d1)
    (d1 / "calibrator.joblib").write_bytes(b"corrupt")
    m1 = BundleManager(bundles_root=tmp_path / "b1")
    assert m1.load("v1.0.0") is False
    c1 = TestClient(create_app(manager=m1))
    assert c1.get("/health").status_code == 503
    assert c1.post("/predict", json=_sample_records(1)[0]).status_code == 503

    # 2. Missing artifact
    d2 = tmp_path / "b2" / "v1.0.0"
    shutil.copytree(src_dir, d2)
    (d2 / "policy.json").unlink()
    m2 = BundleManager(bundles_root=tmp_path / "b2")
    assert m2.load("v1.0.0") is False
    assert TestClient(create_app(manager=m2)).get("/health").status_code == 503

    # 3. Runtime version mismatch (SVC-011)
    d3 = tmp_path / "b3" / "v1.0.0"
    shutil.copytree(src_dir, d3)
    manifest_p = d3 / "bundle_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["runtime_versions"]["python"] = "3.99"
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Update manifest sha in checksums? Actually checksums.sha256 excludes manifest,
    # wait: let's check both runtime_verified=False -> 503
    m3 = BundleManager(bundles_root=tmp_path / "b3")
    assert m3.load("v1.0.0") is False
    assert m3.runtime_verified is False
    assert TestClient(create_app(manager=m3)).get("/health").status_code == 503


@pytest.mark.req("SVC-001", "SVC-009", "NFR-006")
@pytest.mark.needs_data
def test_p16_health_and_503_do_not_leak_filesystem_paths(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """P1-6: Unauthenticated /health and 503 responses return stable codes without paths."""
    import logging

    src_dir = get_repo_root() / "artifacts" / "v1.0.2"
    d_miss = tmp_path / "secret_host_dir" / "v1.0.2"
    shutil.copytree(src_dir, d_miss)
    (d_miss / "policy.json").unlink()

    caplog.set_level(logging.WARNING, logger="rankguard.predict")
    mgr = BundleManager(bundles_root=tmp_path / "secret_host_dir")
    assert mgr.load("v1.0.2") is False
    client = TestClient(create_app(manager=mgr))

    h = client.get("/health")
    p1 = client.post("/predict", json=_sample_records(1)[0])
    p2 = client.post("/predict-batch", json={"records": _sample_records(2)})
    assert h.status_code == 503 and p1.status_code == 503 and p2.status_code == 503

    assert h.json()["reason"] == "missing_artifact"
    assert p1.json()["detail"] == "missing_artifact"
    assert p2.json()["detail"] == "missing_artifact"

    for payload_text in (h.text, p1.text, p2.text):
        assert "secret_host_dir" not in payload_text
        assert "\\" not in payload_text
        assert ":/" not in payload_text

    # Full filesystem path IS logged server-side for operator diagnostics
    assert any("secret_host_dir" in rec.message for rec in caplog.records)

    # Also test missing manifest directory case (missing_trusted_freeze_manifest)
    mgr_empty = BundleManager(bundles_root=tmp_path / "nonexistent_dir")
    assert mgr_empty.load("v1.0.2") is False
    h2 = TestClient(create_app(manager=mgr_empty)).get("/health")
    assert h2.status_code == 503
    assert h2.json()["reason"] == "missing_trusted_freeze_manifest"
    assert "nonexistent_dir" not in h2.text
    assert "\\" not in h2.text and ":/" not in h2.text


@pytest.mark.req("SVC-010")
@pytest.mark.needs_data
def test_p18_benchmark_inference_latency_behavior(tmp_path: Path) -> None:
    """P1-8 / SVC-010: Behaviorally exercise benchmark_inference_latency across 1/100/1000."""
    from rankguard.predict import benchmark_inference_latency

    cfg, pol_cfg = load_configs()
    dev_df = load_dev_data(cfg)
    mgr = BundleManager(
        bundles_root=get_repo_root() / "artifacts",
        bank_cfg=cfg,
        policy_cfg=pol_cfg,
    )
    assert mgr.load("v1.0.2"), mgr.status_reason

    out_p = tmp_path / "latency_bench.json"
    res = benchmark_inference_latency(
        mgr, dev_df, batch_sizes=(1, 100, 1000), n_repeats=2, output_path=out_p
    )
    assert out_p.is_file()
    assert res["bundle_version"] == "v1.0.2" and res["warmed_up"] is True
    for bsz_key in ("1", "100", "1000"):
        b = res["benchmarks"][bsz_key]
        assert b["model_only_median_ms"] > 0.0
        assert b["end_to_end_p95_ms"] >= b["end_to_end_median_ms"] > 0.0


@pytest.mark.req("SVC-007", "OPS-007")
@pytest.mark.needs_data
def test_cli_score_batch_errors_and_rollback_to_prior_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, pol_cfg = load_configs()
    recs = _sample_records(12)
    recs[2]["age"] = "forty"  # bad type in one row only
    in_csv = tmp_path / "mix.csv"
    out_csv = tmp_path / "preds.csv"
    err_csv = tmp_path / "errors.csv"
    pd.DataFrame(recs).to_csv(in_csv, index=False)

    runner = CliRunner()
    cli_res = runner.invoke(
        cli_app,
        [
            "score-batch",
            "--input",
            str(in_csv),
            "--output",
            str(out_csv),
            "--errors",
            str(err_csv),
            "--bundle-version",
            "v1.0.0",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    preds_df = pd.read_csv(out_csv)
    errs_df = pd.read_csv(err_csv)
    assert len(preds_df) == 11
    assert len(errs_df) == 1
    assert errs_df.loc[0, "code"] == "invalid_type"

    # Production rollback test between production-eligible bundles (v1.0.2 -> v1.0.0 -> v1.0.2),
    # while v0.9.0 (drill_only) is explicitly blocked from production activation (D-7 / P1-1)
    bundles_copy = tmp_path / "bundles"
    shutil.copytree(get_repo_root() / "artifacts" / "v1.0.2", bundles_copy / "v1.0.2")
    shutil.copytree(get_repo_root() / "artifacts" / "v1.0.0", bundles_copy / "v1.0.0")
    shutil.copytree(get_repo_root() / "artifacts" / "v0.9.0", bundles_copy / "v0.9.0")
    store = LocalSQLiteStore(db_path=tmp_path / "rb.db", default_bundle_version="v1.0.2")
    mgr = BundleManager(bundles_root=bundles_copy, store=store, bank_cfg=cfg, policy_cfg=pol_cfg)
    assert mgr.load() is True
    client = TestClient(create_app(manager=mgr))
    assert client.get("/health").json()["model_version"] == "v1.0.2"
    assert client.get("/health").json()["bundle_role"] == "production"

    monkeypatch.setenv("RANKGUARD_ADMIN_TOKEN", "s05-secret-token")
    headers = {
        "Authorization": "Bearer s05-secret-token",
        "X-Admin-Actor": "release-lead",
    }
    # drill_only v0.9.0 must be blocked over HTTP (403)
    blocked_resp = client.post(
        "/bundles/activate",
        json={"version": "v0.9.0", "reason": "attempt_drill_in_prod"},
        headers=headers,
    )
    assert blocked_resp.status_code == 403
    assert "drill_only_blocked" in blocked_resp.json()["detail"]
    assert client.get("/health").json()["model_version"] == "v1.0.2"

    # Rollback to production-eligible prior bundle v1.0.0 succeeds and audits actor
    rb_resp = client.post(
        "/bundles/activate",
        json={"version": "v1.0.0", "reason": "canary_regression"},
        headers=headers,
    )
    assert rb_resp.status_code == 200
    assert rb_resp.json()["model_version"] == "v1.0.0"
    assert client.get("/health").json()["model_version"] == "v1.0.0"
    assert store.get_active_bundle_version() == "v1.0.0"

    # Verify actor audit recorded in bundle_registry
    with store._connect() as conn:
        row = conn.execute(
            "SELECT activated_by, rollback_reason FROM bundle_registry WHERE version='v1.0.0'"
        ).fetchone()
    assert row is not None
    assert row["activated_by"] == "release-lead"
    assert row["rollback_reason"] == "canary_regression"

    # Restore v1.0.2 cleanly
    assert (
        client.post(
            "/bundles/activate",
            json={"version": "v1.0.2", "reason": "restore"},
            headers=headers,
        ).status_code
        == 200
    )
    assert client.get("/health").json()["model_version"] == "v1.0.2"

    # Explicit drill mode can inspect/load v0.9.0 with bundle_role='drill_only'
    drill_mgr = BundleManager(
        bundles_root=bundles_copy,
        bank_cfg=cfg,
        policy_cfg=pol_cfg,
        allow_drill_only=True,
    )
    assert drill_mgr.load("v0.9.0") is True
    assert drill_mgr.health_payload()["bundle_role"] == "drill_only"


@pytest.mark.req("OPS-007")
@pytest.mark.needs_data
def test_activate_bundle_auth_traversal_freeze_and_rate_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, pol_cfg = load_configs()
    bundles_copy = tmp_path / "bundles"
    shutil.copytree(get_repo_root() / "artifacts" / "v1.0.2", bundles_copy / "v1.0.2")
    shutil.copytree(get_repo_root() / "artifacts" / "v1.0.0", bundles_copy / "v1.0.0")
    shutil.copytree(get_repo_root() / "artifacts" / "v0.9.0", bundles_copy / "v0.9.0")
    # Unfrozen bundle v0.8.0 (missing freeze_manifest.json)
    shutil.copytree(bundles_copy / "v1.0.0", bundles_copy / "v0.8.0")
    (bundles_copy / "v0.8.0" / "freeze_manifest.json").unlink()

    store = LocalSQLiteStore(db_path=tmp_path / "sec.db", default_bundle_version="v1.0.2")
    mgr = BundleManager(bundles_root=bundles_copy, store=store, bank_cfg=cfg, policy_cfg=pol_cfg)
    assert mgr.load() is True

    client = TestClient(create_app(manager=mgr, activate_rate_limit=12))

    # 1. Unset token -> 404 (disabled by default)
    monkeypatch.delenv("RANKGUARD_ADMIN_TOKEN", raising=False)
    assert client.post("/bundles/activate", json={"version": "v1.0.0"}).status_code == 404

    # 2. Serverless mode -> 404 even with token
    monkeypatch.setenv("RANKGUARD_ADMIN_TOKEN", "strong-admin-token")
    monkeypatch.setenv("VERCEL", "1")
    assert (
        client.post(
            "/bundles/activate",
            json={"version": "v1.0.0"},
            headers={"Authorization": "Bearer strong-admin-token"},
        ).status_code
        == 404
    )
    monkeypatch.delenv("VERCEL", raising=False)

    # 3. Missing header -> 401; wrong token -> 403
    assert client.post("/bundles/activate", json={"version": "v1.0.0"}).status_code == 401
    assert (
        client.post(
            "/bundles/activate",
            json={"version": "v1.0.0"},
            headers={"Authorization": "Bearer wrong-token"},
        ).status_code
        == 403
    )

    good_headers = {"Authorization": "Bearer strong-admin-token"}

    # 4. Path traversal & invalid version payloads -> 422
    for bad_ver in (
        "../art_copy/v1.0.0",
        r"..\v0.9.0",
        "D:/RankGuard/artifacts/v1.0.0",
        "..%2fv1.0.0",
        "v1.0",
    ):
        resp = client.post("/bundles/activate", json={"version": bad_ver}, headers=good_headers)
        assert resp.status_code == 422, f"Expected 422 for {bad_ver!r}, got {resp.status_code}"
        assert mgr.load(version=bad_ver) is False

    # 5. Bundle missing freeze_manifest.json -> 400; drill_only v0.9.0 -> 403
    assert mgr.load("v1.0.2") is True
    r_unfrozen = client.post("/bundles/activate", json={"version": "v0.8.0"}, headers=good_headers)
    assert r_unfrozen.status_code == 400
    assert "freeze_manifest.json" in r_unfrozen.json()["detail"]

    r_drill = client.post("/bundles/activate", json={"version": "v0.9.0"}, headers=good_headers)
    assert r_drill.status_code == 403
    assert "drill_only_blocked" in r_drill.json()["detail"]

    # 6. P0-6: Unauthenticated flood must never starve legitimate admin budget
    rl_app = create_app(manager=mgr, activate_rate_limit=2, auth_fail_rate_limit=10)
    attacker_c = TestClient(rl_app, client=("10.0.0.1", 50000))
    for i in range(10):
        bad_headers = {"Authorization": "Bearer wrong-token"} if i % 2 else {}
        bad_r = attacker_c.post(
            "/bundles/activate", json={"version": "v1.0.0"}, headers=bad_headers
        )
        assert bad_r.status_code == (403 if i % 2 else 401)
    # 11th bad attempt from attacker IP hits per-IP auth-failure cap (429)
    assert attacker_c.post("/bundles/activate", json={"version": "v1.0.0"}).status_code == 429

    # Different IP is unaffected by 10.0.0.1's failure rate limit
    other_ip_c = TestClient(rl_app, client=("10.0.0.2", 50000))
    assert other_ip_c.post("/bundles/activate", json={"version": "v1.0.0"}).status_code == 401

    # Legitimate authenticated admin (even from 10.0.0.1) keeps full budget (2 x 200, then 429)
    assert (
        attacker_c.post(
            "/bundles/activate", json={"version": "v1.0.0"}, headers=good_headers
        ).status_code
        == 200
    )
    assert (
        attacker_c.post(
            "/bundles/activate", json={"version": "v1.0.2"}, headers=good_headers
        ).status_code
        == 200
    )
    assert (
        attacker_c.post(
            "/bundles/activate", json={"version": "v1.0.0"}, headers=good_headers
        ).status_code
        == 429
    )


@pytest.mark.needs_data
def test_release_binary_archive_preserves_cross_os_bundle_load(tmp_path: Path) -> None:
    root = get_repo_root()
    dist_dir = tmp_path / "dist"
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "package_bundle_release.py"),
            "--version",
            "v1.0.0",
            "--output-dir",
            str(dist_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    archive_p = dist_dir / "rankguard-bundle-v1.0.0.tar.gz"
    sha_p = dist_dir / "rankguard-bundle-v1.0.0.tar.gz.sha256"
    assert archive_p.is_file() and sha_p.is_file()

    # Simulate Linux checkout containing committed manifests/checksums + downloaded release binaries
    sim_artifacts = tmp_path / "artifacts"
    sim_v1 = sim_artifacts / "v1.0.0"
    sim_v1.mkdir(parents=True)
    for manifest_file in (root / "artifacts" / "v1.0.0").glob("*.json"):
        sim_v1.joinpath(manifest_file.name).write_bytes(manifest_file.read_bytes())
    sim_v1.joinpath("checksums.sha256").write_bytes(
        (root / "artifacts" / "v1.0.0" / "checksums.sha256").read_bytes()
    )
    with tarfile.open(archive_p, "r:gz") as tf:
        tf.extractall(sim_artifacts, filter="data")

    mgr = BundleManager(bundles_root=sim_artifacts)
    assert mgr.load("v1.0.0"), mgr.status_reason
    payload = mgr.health_payload()
    assert payload["status"] == "ready"
    assert payload["bundle_sha256_verified"] is True
    assert payload["trusted_root_verified"] is True


@pytest.mark.req("SVC-009", "NFR-006")
@pytest.mark.needs_data
def test_external_trust_root_rejects_consistent_sibling_manifest_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S-06: swapping a joblib AND rewriting sibling manifests still fails external trust root."""
    import hashlib

    from rankguard.predict import canonical_freeze_sha256

    root = get_repo_root()
    tampered_root = tmp_path / "artifacts"
    tampered_v1 = tampered_root / "v1.0.1"
    shutil.copytree(root / "artifacts" / "v1.0.1", tampered_v1)

    # 1. Legitimate bundle passes external trust root
    ok_mgr = BundleManager(bundles_root=tampered_root)
    assert ok_mgr.load("v1.0.1") is True
    assert ok_mgr.trusted_root_verified is True

    # 2. Attacker swaps calibrator.joblib & updates sibling manifests consistently
    fake_payload = b"malicious-swapped-pickle-bytes"
    (tampered_v1 / "calibrator.joblib").write_bytes(fake_payload)
    fake_sha = hashlib.sha256(fake_payload).hexdigest()

    bm = json.loads((tampered_v1 / "bundle_manifest.json").read_text(encoding="utf-8"))
    bm["artifacts"]["calibrator.joblib"] = fake_sha
    (tampered_v1 / "bundle_manifest.json").write_text(json.dumps(bm, indent=2), encoding="utf-8")

    fm = json.loads((tampered_v1 / "freeze_manifest.json").read_text(encoding="utf-8"))
    fm["artifacts"]["calibrator.joblib"] = fake_sha
    fm["freeze_manifest_sha256"] = canonical_freeze_sha256(fm)
    (tampered_v1 / "freeze_manifest.json").write_text(json.dumps(fm, indent=2), encoding="utf-8")

    # Even with consistent internal manifests, external committed trust root rejects it
    bad_mgr = BundleManager(bundles_root=tampered_root)
    assert bad_mgr.load("v1.0.1") is False
    assert "trusted_freeze_mismatch" in bad_mgr.status_reason
    assert bad_mgr.trusted_root_verified is False

    # 3. Deleting freeze_manifest.json to fall back to bundle_manifest.json also fails
    (tampered_v1 / "freeze_manifest.json").unlink()
    no_freeze_mgr = BundleManager(bundles_root=tampered_root)
    assert no_freeze_mgr.load("v1.0.1") is False
    assert "missing_trusted_freeze_manifest" in no_freeze_mgr.status_reason

    # 4. Disagreement between bundle_manifest and freeze_manifest fails under env pin
    shutil.copy2(
        root / "artifacts" / "v1.0.1" / "freeze_manifest.json",
        tampered_v1 / "freeze_manifest.json",
    )
    shutil.copy2(
        root / "artifacts" / "v1.0.1" / "calibrator.joblib",
        tampered_v1 / "calibrator.joblib",
    )
    monkeypatch.setenv(
        "RANKGUARD_TRUSTED_FREEZE_SHA256",
        "26fd0a8e3efe5bf2e3aa13b4d029464390fb1bbd392fd97476f4ed5b06f0907a",
    )
    mismatch_mgr = BundleManager(bundles_root=tampered_root)
    assert mismatch_mgr.load("v1.0.1") is False
    assert "bundle_freeze_manifest_mismatch" in mismatch_mgr.status_reason

    # 5. Wrong RANKGUARD_TRUSTED_FREEZE_SHA256 env override rejects even genuine v1.0.1
    shutil.copy2(
        root / "artifacts" / "v1.0.1" / "bundle_manifest.json",
        tampered_v1 / "bundle_manifest.json",
    )
    monkeypatch.setenv("RANKGUARD_TRUSTED_FREEZE_SHA256", "0" * 64)
    wrong_env_mgr = BundleManager(bundles_root=tampered_root)
    assert wrong_env_mgr.load("v1.0.1") is False
    assert "trusted_freeze_mismatch" in wrong_env_mgr.status_reason


@pytest.mark.req("SVC-001", "SVC-003", "SVC-011")
def test_fresh_create_app_defaults_to_active_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-2: Fresh API service with empty telemetry store serves ACTIVE_BUNDLE."""
    from rankguard.config import ACTIVE_BUNDLE

    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_SQLITE_PATH", str(tmp_path / "fresh_telemetry.db"))
    app = create_app()
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ready"
    assert payload["model_version"] == ACTIVE_BUNDLE == "v1.0.2"


@pytest.mark.req("SVC-001", "NFR-004")
def test_api_import_excludes_heavy_training_and_plotting_modules() -> None:
    """P0-5: Importing rankguard.api must succeed without matplotlib/seaborn/pyarrow/imblearn."""
    code = (
        "import sys; "
        "banned = ('matplotlib', 'seaborn', 'pyarrow', 'imblearn', 'typer', 'uvicorn'); "
        "sys.meta_path.insert(0, type('Blocker', (), {'find_spec': classmethod("
        "lambda cls, name, *a: (_ for _ in ()).throw(ModuleNotFoundError(name)) "
        "if name.split('.')[0] in banned else None)})); "
        "import rankguard.api; "
        "assert hasattr(rankguard.api, 'create_app')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.req("SVC-001", "SVC-004", "SVC-006", "NFR-006")
def test_8a_single_worker_bundle_restart_persistence_and_no_cloud_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8A (§8.6 B/E/H): Telemetry + active bundle persist across restart; zero cloud imports."""
    import sqlite3

    db_path = tmp_path / "persistent_telemetry.db"
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_SQLITE_PATH", str(db_path))
    monkeypatch.setenv("RANKGUARD_ADMIN_TOKEN", "test-restart-token")

    # 1. Boot worker 1, score /predict + /predict-batch, and activate v1.0.1
    app1 = create_app()
    assert "supabase" not in sys.modules
    c1 = TestClient(app1)
    assert c1.get("/health").json()["model_version"] == "v1.0.2"

    sample = {
        "age": 38,
        "job": "admin.",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "day_of_week": "mon",
        "pdays": 999,
        "previous": 0,
        "poutcome": "nonexistent",
    }
    r1 = c1.post("/predict", json=sample)
    assert r1.status_code == 200
    r_batch = c1.post("/predict-batch", json={"records": [sample] * 5})
    assert r_batch.status_code == 200 and r_batch.json()["valid_count"] == 5

    # Demonstrate why --workers 1 is mandatory: a concurrent second process keeps v1.0.2 in RAM
    app_concurrent = create_app()
    c_concurrent = TestClient(app_concurrent)
    assert c_concurrent.get("/health").json()["model_version"] == "v1.0.2"

    r_act = c1.post(
        "/bundles/activate",
        json={"version": "v1.0.1", "reason": "restart_persistence_test"},
        headers={"Authorization": "Bearer test-restart-token"},
    )
    assert r_act.status_code == 200
    assert c1.get("/health").json()["model_version"] == "v1.0.1"
    assert c_concurrent.get("/health").json()["model_version"] == "v1.0.2"

    # 2. Simulate full process/container restart against the same persistent SQLite DB
    app_restarted = create_app()
    c_restarted = TestClient(app_restarted)
    h_restarted = c_restarted.get("/health").json()
    assert h_restarted["status"] == "ready"
    assert h_restarted["model_version"] == "v1.0.1"

    with sqlite3.connect(db_path) as con:
        pred_rows = con.execute("SELECT COUNT(*) FROM prediction_logs").fetchone()[0]
        reg_rows = con.execute("SELECT COUNT(*) FROM bundle_registry").fetchone()[0]
    assert pred_rows == 6
    assert reg_rows >= 2
