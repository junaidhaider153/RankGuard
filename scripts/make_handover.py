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
    "AGENTS.md",
    "PROVENANCE.md",
    "LICENSE",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CITATION.cff",
    "pyproject.toml",
    "requirements.txt",
    "requirements-serve.txt",
    ".python-version",
    ".env.example",
    ".gitattributes",
    ".gitignore",
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    "Makefile",
    "CHANGELOG.md",
    "data/interim/dev.parquet",
]
INCLUDE_DIRS = [
    ".agents",
    ".github",
    "configs",
    "data/manifests",
    "deploy",
    "scripts",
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
    ".hypothesis",
    ".rankguard",
    ".git",
    ".venv",
    "venv",
    "htmlcov",
    "handover",
}
EXCLUDE_PREFIXES = ("reports/preview/", "scripts/preview/", ".rankguard/", "data/raw/", "data/sealed/")
EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".pyd", ".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3")


def keep(rel: str) -> bool:
    parts = rel.split("/")
    if any(p in EXCLUDE_PARTS or p.endswith(".egg-info") for p in parts):
        return False
    name = parts[-1]
    if (
        name == ".coverage"
        or name.startswith(".coverage.")
        or name == "coverage.xml"
        or name == ".env"
        or name.startswith(".env.")
    ) and (name != ".env.example"):
        return False
    return not rel.endswith(EXCLUDE_SUFFIXES) and not rel.startswith(EXCLUDE_PREFIXES)


def _resolve_revision(base: Path, revision: str | None = None) -> str | None:
    if revision is not None and revision.strip():
        return revision.strip()
    rev_proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=base,
        capture_output=True,
        text=True,
        check=False,
    )
    if rev_proc.returncode == 0 and rev_proc.stdout.strip():
        return rev_proc.stdout.strip()
    rev_file = base / "REVISION"
    if rev_file.is_file():
        rev_text = rev_file.read_text(encoding="utf-8").strip()
        if rev_text:
            return rev_text
    return None


def build_handover_archive(
    root: Path | None = None,
    *,
    output_path: Path | None = None,
    revision: str | None = None,
) -> tuple[Path, list[str]]:
    base = (root or ROOT).resolve()
    files: list[Path] = [base / f for f in INCLUDE_FILES if (base / f).is_file()]
    for d in INCLUDE_DIRS:
        d_path = base / d
        if d_path.is_dir():
            files += [p for p in sorted(d_path.rglob("*")) if p.is_file()]
    out = output_path or (base / "handover" / "rankguard-handover.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    sums: list[str] = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            rel = p.relative_to(base).as_posix()
            if rel == "REVISION" or not keep(rel):
                continue
            z.write(p, rel)
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
        resolved_rev = _resolve_revision(base, revision=revision)
        if resolved_rev is not None:
            rev_bytes = (resolved_rev + "\n").encode("utf-8")
            z.writestr("REVISION", rev_bytes)
            sums.append(f"{hashlib.sha256(rev_bytes).hexdigest()}  REVISION")
        z.writestr("checksums.sha256", "\n".join(sums) + "\n")
    return out, sums


def main() -> None:
    out, sums = build_handover_archive()
    binaries = [s for s in sums if s.endswith((".joblib", ".pkl"))]
    print(f"Created {out.relative_to(ROOT).as_posix()}: {len(sums)} files ({len(binaries)} artifact binaries)")
    if not binaries:
        print("WARNING: no artifact binaries found under artifacts/ — expected after Phase 7.")


if __name__ == "__main__":
    main()
