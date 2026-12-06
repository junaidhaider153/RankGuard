"""Scaffold guard: keeps CI meaningful before Phase 1; enforces the AGENTS.md precedence."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from rankguard.config import get_git_commit_short, get_repo_root, write_json_lf

ROOT = Path(__file__).resolve().parents[2]


def test_package_imports() -> None:
    import rankguard

    assert rankguard.__version__ == "1.0.0"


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
