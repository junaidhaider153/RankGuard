"""Cross-platform clean source packager (`make package`, S-17).

Builds `handover/rankguard-source.zip` with committed source, configs, docs, tests,
manifests, reports, and notebooks — excluding `.venv`, `*.egg-info`, caches, `.db*`,
`.env`, `data/raw/`, `data/sealed/`, `reports/preview/`, and binary `.joblib` weights
(which belong exclusively in `make handover`).
Usage: python scripts/make_package.py
"""

from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "handover",
    "htmlcov",
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".hypothesis",
    ".rankguard",
}
EXCLUDE_PREFIXES = ("data/raw/", "data/sealed/", "data/interim/", "reports/preview/")
EXCLUDE_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".pyd",
    ".db",
    ".db-wal",
    ".db-shm",
    ".sqlite",
    ".sqlite3",
    ".joblib",
    ".pkl",
    ".parquet",
)


def should_include(rel_posix: str) -> bool:
    """Return True if repo-relative POSIX path belongs in clean source package."""
    parts = rel_posix.split("/")
    if any(p in EXCLUDE_DIRS or p.endswith(".egg-info") for p in parts):
        return False
    name = parts[-1]
    if (name == ".coverage" or name == ".env" or name.startswith(".env.")) and (
        name != ".env.example"
    ):
        return False
    if rel_posix.startswith(EXCLUDE_PREFIXES):
        return False
    return not rel_posix.endswith(EXCLUDE_SUFFIXES)


def build_source_package(
    root: Path | None = None,
    *,
    output_path: Path | None = None,
) -> tuple[Path, int]:
    """Create `handover/rankguard-source.zip` and return `(archive_path, file_count)`."""
    base = (root or ROOT).resolve()
    out = output_path or (base / "handover" / "rankguard-source.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    sums: list[str] = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.resolve() == out.resolve():
                continue
            rel = path.relative_to(base).as_posix()
            if not should_include(rel):
                continue
            zf.write(path, rel)
            sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}")
        rev_proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=base,
            capture_output=True,
            text=True,
            check=False,
        )
        if rev_proc.returncode == 0 and rev_proc.stdout.strip():
            rev_bytes = (rev_proc.stdout.strip() + "\n").encode("utf-8")
            zf.writestr("REVISION", rev_bytes)
            sums.append(f"{hashlib.sha256(rev_bytes).hexdigest()}  REVISION")
        zf.writestr("source_checksums.sha256", "\n".join(sums) + "\n")
    return out, len(sums)


def main() -> None:
    out, count = build_source_package()
    print(f"Created {out.relative_to(ROOT).as_posix()}: {count} clean source files")


if __name__ == "__main__":
    main()
