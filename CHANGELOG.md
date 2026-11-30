# Changelog

## v1.3 (verification pass on v1.2)
- **Fixed:** notebook numbering — v1.2 left five slots for six required notebook families; canonical 00–07 list now in `docs/TDD.md` and `README.md`.
- **Fixed:** whole-file label totals removed from the TRD/analysis (final-test aggregates were derivable by subtraction); AGENTS rule added.
- **Fixed:** CI was red on an empty repo (`mypy src` exit 2, `pytest` exit 5): scaffold package + `tests/unit/test_repo_scaffold.py`.
- **Fixed:** deprecated `license = {file=...}` (setuptools removes support 2027-02-18) → SPDX `MIT` + `license-files`; removed retired ruff rule `PD901`.
- **Added:** `scripts/check_consistency.py` (pins, Python window, partition/fold bounds, tuning arithmetic, notebooks, totals hygiene, ADR numbering) wired into CI/Makefile/tests.
- **Added:** cross-platform `scripts/make_handover.py` (no `zip` binary; includes git-ignored binaries + checksums); Makefile `PYTHON` no longer assumes `python3.12`.
- **Added:** runtime-version verification of bundles (SRS SVC-011, config `bundle:`); phase-scoped "Read:" lines and no-stub boundaries in the master prompt; READMEs marking `reports/preview/` and `scripts/preview/` read-only.
- **Verified, unchanged:** LICENSE (MIT) and CC BY citation; pins identical across `requirements*.txt`/TRD/pyproject; preview outputs independent of rows ≥ 32950.
- **Rejected:** pinning Python 3.11 "for Vercel" (Vercel offers 3.12/3.13/3.14 only).

## v1.2 (reviewer changes)
Precedence hierarchy, LICENSE, Makefile, CI workflow, handover map, cross-reference fixes.

## v1.1
Measured dataset analysis, SRS/ARCHITECTURE/ROADMAP/RESEARCH_NOTES, pre-registered signal gate and regime policy, verified pinned stack.
