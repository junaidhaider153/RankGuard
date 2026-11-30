"""Scaffold guard: keeps CI meaningful before Phase 1; enforces the AGENTS.md precedence."""

import subprocess
import sys
from pathlib import Path

import pytest

from rankguard.config import get_git_commit_short, get_repo_root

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
