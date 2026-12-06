"""Package frozen artifact binaries for GitHub Releases alongside a SHA-256 checksum file.

Usage:
    python scripts/package_bundle_release.py --version v1.0.0 --output-dir handover
"""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def package_bundle_release(
    *,
    version: str = "v1.0.0",
    bundles_root: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Create `<output_dir>/rankguard-bundle-<version>.tar.gz` and `.sha256`."""
    b_dir = (bundles_root or (ROOT / "artifacts")) / version
    if not b_dir.is_dir():
        raise FileNotFoundError(f"Bundle directory not found: {b_dir}")

    out = output_dir or (ROOT / "handover")
    out.mkdir(parents=True, exist_ok=True)
    archive_path = out / f"rankguard-bundle-{version}.tar.gz"
    sha_path = out / f"rankguard-bundle-{version}.tar.gz.sha256"

    binaries = sorted(p for p in b_dir.iterdir() if p.is_file() and p.suffix in {".joblib", ".pkl"})
    if not binaries:
        raise FileNotFoundError(f"No model binaries (.joblib/.pkl) found in {b_dir}")

    with tarfile.open(archive_path, "w:gz") as tf:
        for p in binaries:
            tf.add(p, arcname=f"{version}/{p.name}")

    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    with sha_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{digest}  {archive_path.name}\n")
    return archive_path, sha_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Package RankGuard artifact binaries for release.")
    parser.add_argument("--version", default="v1.0.0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "handover")
    args = parser.parse_args()
    archive_p, sha_p = package_bundle_release(version=args.version, output_dir=args.output_dir)
    print(f"Packaged: {archive_p} ({sha_p})")


if __name__ == "__main__":
    main()
