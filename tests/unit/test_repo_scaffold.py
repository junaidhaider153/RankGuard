"""Scaffold guard: keeps CI meaningful before Phase 1; enforces the AGENTS.md precedence."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from rankguard.config import get_git_commit_short, get_repo_root, write_json_lf

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.req("NFR-004")
def test_package_imports() -> None:
    import rankguard

    assert rankguard.__version__ == "1.0.0"


@pytest.mark.req("NFR-008")
def test_repo_consistency_checker_passes() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_consistency.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_git_commit_provenance_strict_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RANKGUARD_ALLOW_NO_GIT", raising=False)
    with pytest.raises(RuntimeError, match="Git commit provenance unavailable"):
        get_git_commit_short(tmp_path)

    monkeypatch.setenv("RANKGUARD_ALLOW_NO_GIT", "1")
    assert get_git_commit_short(tmp_path) == "uninitialized"

    monkeypatch.delenv("RANKGUARD_ALLOW_NO_GIT", raising=False)
    real_sha = get_git_commit_short(get_repo_root())
    assert len(real_sha) >= 7 and real_sha != "uninitialized"


@pytest.mark.req("NFR-007")
def test_git_commit_provenance_in_extracted_archive_without_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-4: Non-.git extracted archives with REVISION or PROVENANCE.md resolve without fail."""
    import importlib.util
    import zipfile

    monkeypatch.delenv("RANKGUARD_ALLOW_NO_GIT", raising=False)

    # 1. Bare tmp_path without .git/REVISION/PROVENANCE still fails loudly (S-01 preserved)
    with pytest.raises(RuntimeError, match="Git commit provenance unavailable"):
        get_git_commit_short(tmp_path)

    # 2. Packaged tree with PROVENANCE.md baseline falls back with +unverified suffix without .git
    pkg_dir = tmp_path / "pkg_tree"
    pkg_dir.mkdir()
    (pkg_dir / "pyproject.toml").write_text("[project]\nname='rankguard'\n", encoding="utf-8")
    (pkg_dir / "PROVENANCE.md").write_text(
        (ROOT / "PROVENANCE.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert get_git_commit_short(pkg_dir) == "086f699+unverified"

    # 3. REVISION file takes priority over PROVENANCE fallback when .git is absent
    (pkg_dir / "REVISION").write_text("abc1234\n", encoding="utf-8")
    assert get_git_commit_short(pkg_dir) == "abc1234"

    # 4. make_package archive embeds REVISION from git, existing REVISION file, or explicit arg
    spec = importlib.util.spec_from_file_location(
        "make_package", ROOT / "scripts" / "make_package.py"
    )
    assert spec is not None and spec.loader is not None
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    out_zip, _ = mp.build_source_package(ROOT, output_path=tmp_path / "src_pkg.zip")
    with zipfile.ZipFile(out_zip) as zf:
        assert "REVISION" in zf.namelist()

    # S3-05: Works inside an extracted no-.git directory via existing REVISION or explicit arg
    out_from_file, _ = mp.build_source_package(
        pkg_dir, output_path=tmp_path / "src_pkg_from_file.zip"
    )
    with zipfile.ZipFile(out_from_file) as zf:
        assert zf.read("REVISION").decode("utf-8").strip() == "abc1234"

    bare_dir = tmp_path / "bare_nogit"
    bare_dir.mkdir()
    (bare_dir / "README.md").write_text("# bare\n", encoding="utf-8")
    out_explicit, _ = mp.build_source_package(
        bare_dir, output_path=tmp_path / "src_pkg_explicit.zip", revision="def5678"
    )
    with zipfile.ZipFile(out_explicit) as zf:
        assert zf.read("REVISION").decode("utf-8").strip() == "def5678"


@pytest.mark.req("GOV-001")
def test_write_json_lf_and_gitattributes_and_frozen_checksums(tmp_path: Path) -> None:
    out_p = write_json_lf(tmp_path / "sample.json", {"a": 1, "b": "two"})
    raw = out_p.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")

    ga_text = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "artifacts/** -text" in ga_text
    assert "*.joblib binary" in ga_text

    # Verify committed manifests in artifacts/v1.0.0/checksums.sha256 still match disk byte-for-byte
    v1_dir = ROOT / "artifacts" / "v1.0.0"
    for line in (v1_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_sha, fname = line.split("  ", 1)
        fpath = v1_dir / fname
        if fpath.is_file():
            actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
            assert actual == expected_sha, f"Hash mismatch on {fname}"


@pytest.mark.req(
    "DATA-004",
    "FEAT-001",
    "FEAT-002",
    "FEAT-007",
    "SHIFT-001",
    "MODEL-001",
    "MODEL-004",
    "CAL-003",
    "CAL-004",
    "POL-005",
    "POL-006",
    "POL-007",
    "SVC-010",
    "GOV-001",
)
def test_committed_deliverables_and_reports_satisfy_srs_contracts() -> None:
    """S-14: Inspect committed Phase 1-7 manifests, reports, queues, and benchmarks."""
    import csv
    import json
    import re

    # DATA-004: data_manifest.json completeness
    dm = json.loads(
        (ROOT / "data" / "manifests" / "data_manifest.json").read_text(encoding="utf-8")
    )
    for k in (
        "source_url",
        "downloaded_utc",
        "member",
        "byte_size",
        "sha256",
        "rows",
        "raw_columns",
    ):
        assert k in dm
    assert dm["rows"] == 41188 and dm["raw_columns"] == 21

    # FEAT-001 / FEAT-002: data_quality_report, >= 8 charts, >= 5 hypotheses in decision_log
    dq = json.loads((ROOT / "reports" / "data_quality_report.json").read_text(encoding="utf-8"))
    assert dq["rows"] == 24712 and "null_counts" in dq
    captions = json.loads(
        (ROOT / "reports" / "figures" / "captions.json").read_text(encoding="utf-8")
    )
    assert len(captions) >= 8
    dl_text = (ROOT / "docs" / "decision_log.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^### H\d+\b", dl_text, re.M)) >= 5
    assert len(re.findall(r"^## ADR-\d+", dl_text, re.M)) >= 12

    # FEAT-007 & MODEL-001 & MODEL-004: experiments.csv + phase3_baseline_report + P1-11 provenance
    with (ROOT / "reports" / "experiments.csv").open("r", encoding="utf-8", newline="") as handle:
        exp_rows = list(csv.DictReader(handle))
    assert len(exp_rows) == 55
    assert all(r["git_commit"] == "086f699" and r["provenance"] == "retroactive" for r in exp_rows)
    prov_doc = (ROOT / "PROVENANCE.md").read_text(encoding="utf-8")
    assert all(tok in prov_doc for tok in ("a320a3f4", "14c4583", "64", "55"))
    assert "@gmail.com" not in prov_doc and "users.noreply.github.com" in prov_doc
    algos = {r["algorithm"] for r in exp_rows}
    assert {
        "DummyClassifier",
        "LogisticRegression",
        "DecisionTreeClassifier",
        "RandomForestClassifier",
        "HistGradientBoostingClassifier",
        "KNeighborsClassifier",
    } <= algos
    p3 = json.loads((ROOT / "reports" / "phase3_baseline_report.json").read_text(encoding="utf-8"))
    assert "curves" in p3 and "baseline_comparison_table" in p3

    # SHIFT-001: per-window and per-block summaries
    sa = json.loads((ROOT / "reports" / "shift_audit.json").read_text(encoding="utf-8"))
    assert len(sa["train_windows"]) >= 1 and len(sa["blocks"]) >= 3

    # CAL-003 / CAL-004 / POL-005 / POL-006 / POL-007: Phase 4 calibration, policy & queue CSV
    p4 = json.loads(
        (ROOT / "reports" / "phase4_calibration_policy_report.json").read_text(encoding="utf-8")
    )
    assert "block_summary" in p4["calibration"] and "prior_shift_note" in p4["calibration"]
    pol = p4["policy"]
    assert len(pol["sensitivity_grid"]) == 9 and "random_20pct" in pol["baselines"]
    assert pol["binding_constraint"] in {"capacity", "expected_value", "tied"}
    with (ROOT / "predictions" / "policy_val_ranked_queue.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        q_reader = csv.DictReader(handle)
        q_cols = set(q_reader.fieldnames or [])
    assert {
        "record_id",
        "probability",
        "rank",
        "selected",
        "threshold_positive",
        "policy_version",
        "predicted_duration",
    } <= q_cols

    # SVC-010: latency benchmarks for 1, 100, 1000
    lat = json.loads((ROOT / "reports" / "latency_benchmarks.json").read_text(encoding="utf-8"))
    assert {"1", "100", "1000"} <= set(lat["benchmarks"].keys())

    # GOV-001: v1.0.0 & v1.0.1 freeze manifests
    fm = json.loads(
        (ROOT / "artifacts" / "v1.0.1" / "freeze_manifest.json").read_text(encoding="utf-8")
    )
    assert "data_sha256" in fm and "split_sha256" in fm and "release_gates_sha256" in fm


@pytest.mark.req("NFR-004", "NFR-007", "GOV-005")
def test_s17_repo_hygiene_paths_single_default_and_clean_source_package(tmp_path: Path) -> None:
    """S-17: Verify POSIX paths, single default constant, and clean source packaging."""
    import importlib.util
    import re
    import zipfile

    from rankguard import data as rg_data
    from rankguard import release as rg_release
    from rankguard import reporting as rg_reporting

    assert rg_release.DEFAULT_FINAL_METRICS_PATH is rg_data.DEFAULT_FINAL_METRICS_PATH
    assert rg_reporting.DEFAULT_FINAL_METRICS_PATH is rg_data.DEFAULT_FINAL_METRICS_PATH

    bad_pat = re.compile(r"D:(?:\\|/)RankGuard", re.IGNORECASE)
    for folder in (ROOT / "reports", ROOT / "notebooks"):
        for fpath in sorted(folder.iterdir()):
            if fpath.is_file() and fpath.suffix in {".json", ".md", ".ipynb"}:
                assert not bad_pat.search(fpath.read_text(encoding="utf-8")), (
                    f"Host-specific path found in {fpath}"
                )

    spec = importlib.util.spec_from_file_location(
        "make_package", ROOT / "scripts" / "make_package.py"
    )
    assert spec is not None and spec.loader is not None
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)

    # Synthetic workspace containing banned artifacts/caches alongside clean source
    (tmp_path / "src" / "rankguard").mkdir(parents=True)
    (tmp_path / "src" / "rankguard" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "rankguard.egg-info").mkdir()
    (tmp_path / "src" / "rankguard.egg-info" / "PKG-INFO").write_text("stale", encoding="utf-8")
    (tmp_path / ".venv" / "Scripts").mkdir(parents=True)
    (tmp_path / ".venv" / "Scripts" / "python.exe").write_text("bin", encoding="utf-8")
    (tmp_path / "telemetry.db").write_text("sqlite", encoding="utf-8")
    (tmp_path / "data" / "sealed").mkdir(parents=True)
    (tmp_path / "data" / "sealed" / "final_test.parquet").write_text("sealed", encoding="utf-8")

    out_zip, count = mp.build_source_package(tmp_path, output_path=tmp_path / "pkg.zip")
    assert count == 1
    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
    assert "src/rankguard/__init__.py" in names
    assert all(".venv" not in n and ".egg-info" not in n for n in names)
    assert all("telemetry.db" not in n and "sealed" not in n for n in names)


@pytest.mark.req("GOV-004", "SVC-001", "SVC-011")
def test_p02_all_module_defaults_match_active_bundle() -> None:
    """P0-2: Zero stale v1.0.0 defaults; every default derives from ACTIVE_BUNDLE."""
    import inspect
    import json

    from rankguard import (
        calibrate,
        policy,
        regression,
        reporting,
        storage,
        unsupervised,
        validation,
    )
    from rankguard.config import ACTIVE_BUNDLE, DEFAULT_ACTIVE_ARTIFACTS_DIR
    from rankguard.storage.local_sqlite import LocalSQLiteStore

    trusted_raw = json.loads(
        (ROOT / "configs" / "trusted_bundles.json").read_text(encoding="utf-8")
    )
    expected_dir = Path("artifacts") / ACTIVE_BUNDLE
    assert ACTIVE_BUNDLE == trusted_raw["active_bundle"] == "v1.0.2"
    assert expected_dir == DEFAULT_ACTIVE_ARTIFACTS_DIR
    assert expected_dir / "freeze_manifest.json" == validation.DEFAULT_FREEZE_MANIFEST_PATH
    assert calibrate.DEFAULT_ARTIFACTS_DIR == DEFAULT_ACTIVE_ARTIFACTS_DIR
    assert policy.DEFAULT_POLICY_ARTIFACT_PATH == DEFAULT_ACTIVE_ARTIFACTS_DIR / "policy.json"
    assert regression.DEFAULT_ARTIFACTS_DIR == DEFAULT_ACTIVE_ARTIFACTS_DIR
    assert unsupervised.DEFAULT_ARTIFACTS_DIR == DEFAULT_ACTIVE_ARTIFACTS_DIR

    sig_cf = inspect.signature(reporting.create_freeze_manifest)
    assert sig_cf.parameters["version"].default == ACTIVE_BUNDLE
    sig_store = inspect.signature(LocalSQLiteStore.__init__)
    assert sig_store.parameters["default_bundle_version"].default == ACTIVE_BUNDLE
    sig_get_store = inspect.signature(storage.get_telemetry_store)
    assert sig_get_store.parameters["default_bundle_version"].default == ACTIVE_BUNDLE

    env_text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert f"RANKGUARD_BUNDLE_DIR=artifacts/{ACTIVE_BUNDLE}" in env_text


@pytest.mark.req("GOV-005", "NFR-007", "NFR-008")
def test_p19_handover_zip_complete_clean_and_passes_consistency(tmp_path: Path) -> None:
    """P1-9: Handover ZIP includes scripts/governance/dev.parquet & passes check_consistency."""
    import importlib.util
    import zipfile

    spec = importlib.util.spec_from_file_location(
        "make_handover", ROOT / "scripts" / "make_handover.py"
    )
    assert spec is not None and spec.loader is not None
    mh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mh)

    zip_path, sums = mh.build_handover_archive(
        ROOT, output_path=tmp_path / "rankguard-handover.zip"
    )
    assert zip_path.is_file() and len(sums) > 20

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for req_file in (
            "scripts/check_consistency.py",
            "AGENTS.md",
            ".agents/rules/ml-protocol.md",
            ".agents/rules/sealed-data-lock.md",
            ".github/workflows/ci.yml",
            ".github/dependabot.yml",
            "PROVENANCE.md",
            ".gitattributes",
            ".gitignore",
            "Dockerfile",
            "docker-compose.yml",
            ".dockerignore",
            "reports/incident_log.csv",
            "artifacts/v1.0.2/freeze_manifest.json",
            "REVISION",
            "checksums.sha256",
        ):
            assert req_file in names, f"Missing from handover ZIP: {req_file}"
        rev_text = zf.read("REVISION").decode("utf-8").strip()
        assert len(rev_text) >= 7 and all(c in "0123456789abcdefABCDEF" for c in rev_text)
        ci_text = zf.read(".github/workflows/ci.yml").decode("utf-8")
        for ver in ("v0.9.0", "v1.0.0", "v1.0.1", "v1.0.2"):
            assert ver in ci_text, f"CI missing frozen bundle verification for {ver}"
        assert "--cov-fail-under=80" in ci_text
        assert "--cov-fail-under=85" in ci_text
        assert all(".egg-info" not in n for n in names), "Stale egg-info bundled in handover ZIP"
        assert all(".venv/" not in n and ".git/" not in n for n in names)
        assert all(
            not n.startswith(("data/raw/", "data/sealed/", "reports/preview/", "scripts/preview/"))
            for n in names
        )
        if (ROOT / "data" / "interim" / "dev.parquet").is_file():
            assert "data/interim/dev.parquet" in names
        assert (
            zf.read("reports/incident_log.csv")
            == (ROOT / "reports" / "incident_log.csv").read_bytes()
        )
        extract_dir = tmp_path / "extracted_handover"
        zf.extractall(extract_dir)

    proc = subprocess.run(
        [sys.executable, "scripts/check_consistency.py"],
        cwd=extract_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "consistency OK" in proc.stdout


@pytest.mark.req("GOV-005", "NFR-008")
def test_p25_notebooks_interpretation_and_duan_smearing_labels() -> None:
    """P2-5: Dev notebooks 00..06 have Interpretation cells & consistent Duan smearing caveats."""
    import json

    for nb_name in (
        "00_colab_bootstrap.ipynb",
        "01_acquire_and_audit.ipynb",
        "02_modeling_calibration_policy.ipynb",
        "03_regression_lab.ipynb",
        "04_unsupervised_lab.ipynb",
        "05_incident_drills.ipynb",
        "06_monitoring_and_rollback.ipynb",
    ):
        nb = json.loads((ROOT / "notebooks" / nb_name).read_text(encoding="utf-8"))
        md_texts = [
            "".join(cell.get("source", []))
            for cell in nb["cells"]
            if cell.get("cell_type") == "markdown"
        ]
        assert any("### Interpretation" in t for t in md_texts), (
            f"Missing Interpretation: {nb_name}"
        )
        assert all("PENDING" not in t and "TODO" not in t for t in md_texts), nb_name

    nb03 = json.loads((ROOT / "notebooks" / "03_regression_lab.ipynb").read_text(encoding="utf-8"))
    nb03_md = "\n".join(
        "".join(c.get("source", [])) for c in nb03["cells"] if c.get("cell_type") == "markdown"
    )
    assert "selected on policy validation" in nb03_md
    for doc_path in (
        ROOT / "docs" / "MODEL_CARD.md",
        ROOT / "reports" / "FINAL_REPORT.md",
        ROOT / "docs" / "decision_log.md",
    ):
        assert "selected on policy validation" in doc_path.read_text(encoding="utf-8")

    assert "AFTER S-16..S-18" not in (ROOT / "docs" / "REPRODUCTION_LOG.md").read_text(
        encoding="utf-8"
    )
    assert "CLI scoring on v1.0.1" not in (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.mark.req("GOV-005", "NFR-007")
def test_p27_planning_docs_reconciliation_addenda_preserved_and_consistent() -> None:
    """P2-7: All 7 v1.3 planning docs keep historical anchors and append v1.0.2 addenda."""
    from rankguard.config import ACTIVE_BUNDLE
    from rankguard.features import EXPERIMENT_CSV_COLUMNS

    header = "## Implementation Reconciliation Addendum (`v1.0.2` / Post-Sweep `P0–P2`)"
    for doc_name in (
        "SRS.md",
        "PRD.md",
        "TRD.md",
        "TDD.md",
        "ARCHITECTURE.md",
        "ROADMAP.md",
        "availability_contract.md",
    ):
        text = (ROOT / "docs" / doc_name).read_text(encoding="utf-8")
        assert header in text, f"Missing reconciliation addendum in docs/{doc_name}"
        assert ACTIVE_BUNDLE in text

    trd = (ROOT / "docs" / "TRD.md").read_text(encoding="utf-8")
    assert str(len(EXPERIMENT_CSV_COLUMNS)) in trd
    assert '"provenance"' in trd
    assert "2,000" in trd
    assert "22" in trd


@pytest.mark.req("GOV-001", "GOV-002", "GOV-004")
def test_s304_provenance_final_evaluation_hashes_match_disk() -> None:
    """S3-04: PROVENANCE.md Final Evaluation Record hashes match stored files byte-for-byte."""
    import hashlib

    prov = (ROOT / "PROVENANCE.md").read_text(encoding="utf-8")
    assert "## Final Evaluation Record" in prov
    assert "453665d" in prov
    assert "committed attestation" in prov
    for rel in (
        "artifacts/v1.0.2/final_test_authorization.json",
        "reports/final_metrics.json",
        "reports/release_decision.json",
        "reports/final_test_access_log.json",
        "data/manifests/.final_test_consumed.json",
    ):
        digest = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert digest in prov, f"PROVENANCE.md missing exact SHA-256 for {rel}: {digest}"


@pytest.mark.req("GOV-005", "NFR-007")
def test_s308_archives_exclude_coverage_artifacts(tmp_path: Path) -> None:
    """S3-08: Source and handover archives never bundle .coverage, .coverage.*, or coverage.xml."""
    import importlib.util
    import zipfile

    tree = tmp_path / "cov_tree"
    (tree / "src").mkdir(parents=True)
    (tree / "README.md").write_text("# test\n", encoding="utf-8")
    (tree / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tree / ".coverage").write_bytes(b"sqlite-cov")
    (tree / ".coverage.worker1").write_bytes(b"sqlite-cov-shard")
    (tree / "coverage.xml").write_text("<coverage/>\n", encoding="utf-8")
    (tree / "src" / ".coverage").write_bytes(b"nested-cov")

    for script_name, fn_name, out_name in (
        ("make_package.py", "build_source_package", "pkg.zip"),
        ("make_handover.py", "build_handover_archive", "handover.zip"),
    ):
        spec = importlib.util.spec_from_file_location(script_name, ROOT / "scripts" / script_name)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        builder = getattr(mod, fn_name)
        zip_path, _ = builder(tree, output_path=tmp_path / out_name, revision="abc1234")
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
        assert "README.md" in names
        assert "REVISION" in names
        assert not any(
            Path(n).name == ".coverage"
            or Path(n).name.startswith(".coverage.")
            or Path(n).name == "coverage.xml"
            for n in names
        ), f"Coverage file leaked into {script_name}: {names}"


@pytest.mark.req("SVC-001", "NFR-007", "GOV-003")
def test_8a_docker_and_compose_hardening_contract() -> None:
    """8A (§8.6 A-H): Verify Dockerfile, Compose, .dockerignore, .env.example, and ADR-023."""
    import yaml

    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim@sha256:" in df
    assert "requirements-serve.txt uvicorn==0.54.0" in df
    assert "requirements.txt" not in df
    assert "--no-deps ." in df
    assert "USER rankguard" in df
    assert "LOCAL_SQLITE_PATH=/data/telemetry.db" in df
    assert "urllib.request.urlopen('http://127.0.0.1:8000/health'" in df
    assert '"--workers", "1"' in df

    dc_raw = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    dc = yaml.safe_load(dc_raw)
    svc = dc["services"]["rankguard"]
    assert "127.0.0.1:8000:8000" in svc["ports"]
    assert svc["environment"]["STORAGE_BACKEND"] == "local"
    assert svc["environment"]["LOCAL_SQLITE_PATH"] == "/data/telemetry.db"
    assert "RANKGUARD_SEALED_TEST_PATH" not in svc["environment"]
    assert "./artifacts:/app/artifacts:ro" in svc["volumes"]
    assert "rankguard_data:/data" in svc["volumes"]
    assert svc["read_only"] is True
    assert "rankguard_data" in dc["volumes"]

    di_lines = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "artifacts/" not in di_lines and "artifacts" not in di_lines
    for req_excl in ("data/", ".git/", ".env", "handover/", ".rankguard/", "*.db"):
        assert req_excl in di_lines, f".dockerignore missing exclusion: {req_excl}"

    env_text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "SUPABASE_URL" not in env_text
    assert "SUPABASE_SERVICE_ROLE_KEY" not in env_text
    assert "STORAGE_BACKEND=local" in env_text

    vercel_readme = (ROOT / "deploy" / "vercel" / "README.md").read_text(encoding="utf-8")
    assert "DEPRECATED" in vercel_readme and "ADR-023" in vercel_readme

    adrs = (ROOT / "docs" / "decision_log.md").read_text(encoding="utf-8")
    assert "## ADR-023:" in adrs
    assert "Superseded in part by:** `ADR-023`" in adrs
    assert "Superseded by:** `ADR-023`" in adrs
