"""Cross-platform handover builder (no `zip` binary needed; works on Windows/Colab/Linux).

Creates handover/rankguard-handover.zip containing everything the InvoZone brief (p.23) lists, INCLUDING git-ignored
artifact binaries, plus checksums.sha256 for every file. Excludes caches and the exploratory reports/preview/.
Usage: python scripts/make_handover.py
"""

from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_FILES = [
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "requirements.txt",
    "requirements-serve.txt",
    ".python-version",
    ".env.example",
    "Makefile",
    "CHANGELOG.md",
]
INCLUDE_DIRS = [
    "configs",
    "data/manifests",
    "src",
    "tests",
    "notebooks",
    "artifacts",
    "reports",
    "predictions",
    "docs",
]
EXCLUDE_PARTS = {
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".rankguard",
}
EXCLUDE_PREFIXES = ("reports/preview/", ".rankguard/")
EXCLUDE_SUFFIXES = (".pyc", ".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3")


def keep(rel: str) -> bool:
    parts = set(rel.split("/"))
    return (
        not (parts & EXCLUDE_PARTS)
        and not rel.endswith(EXCLUDE_SUFFIXES)
        and not rel.startswith(EXCLUDE_PREFIXES)
    )


def main() -> None:
    files: list[Path] = [ROOT / f for f in INCLUDE_FILES if (ROOT / f).is_file()]
    for d in INCLUDE_DIRS:
        files += [p for p in sorted((ROOT / d).rglob("*")) if p.is_file()]
    out_dir = ROOT / "handover"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "rankguard-handover.zip"
    sums: list[str] = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            if not keep(rel):
                continue
            z.write(p, rel)
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
        rev_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if rev_proc.returncode == 0 and rev_proc.stdout.strip():
            rev_bytes = (rev_proc.stdout.strip() + "\n").encode("utf-8")
            z.writestr("REVISION", rev_bytes)
            sums.append(f"{hashlib.sha256(rev_bytes).hexdigest()}  REVISION")
        z.writestr("checksums.sha256", "\n".join(sums) + "\n")
    binaries = [s for s in sums if s.endswith((".joblib", ".pkl"))]
    print(f"Created {out.relative_to(ROOT)}: {len(sums)} files ({len(binaries)} artifact binaries)")
    if not binaries:
        print("WARNING: no artifact binaries found under artifacts/ — expected after Phase 7.")


if __name__ == "__main__":
    main()
