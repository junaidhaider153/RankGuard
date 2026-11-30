"""Scaffold guard: keeps CI meaningful before Phase 1; enforces the AGENTS.md precedence."""

import subprocess
import sys
from pathlib import Path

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
