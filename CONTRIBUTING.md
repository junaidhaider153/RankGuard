# Contributing to RankGuard

Thank you for your interest in RankGuard. This project prioritizes scientific reproducibility, leakage prevention, and operational transparency.

## Local Development Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## Non-Negotiable Engineering & Scientific Rules

Before making changes, read [`AGENTS.md`](AGENTS.md) and `.agents/rules/`:

1. **Frozen artifacts & sealed holdout are immutable:** Never modify `artifacts/v0.9.0`–`artifacts/v1.0.2`, `configs/trusted_bundles.json` pins, `reports/final_metrics.json`, `reports/release_decision.json`, `reports/final_test_access_log.json`, or `data/manifests/.final_test_consumed.json`. Never re-evaluate `final_test [32950, 41188)` — any new modeling work requires a new major version (`v2.0.0`) and a new holdout.
2. **One source of truth:** All preprocessing, validation, scoring, policy, monitoring, and reporting logic lives in `src/rankguard/` (never duplicated in notebooks or scripts).
3. **Zero secrets & zero cloud lock-in:** Core package, CLI, API, Docker deployment (`STORAGE_BACKEND=local`), and `pytest` must run offline with zero secrets.
4. **Document architectural decisions:** Significant design changes require an ADR entry in `docs/decision_log.md` (evidence, alternatives, decision, consequence, reconsideration trigger).

## Required Pre-PR Verification

Every pull request must pass all five local checks:

```bash
python scripts/check_consistency.py
ruff check src tests
ruff format --check src tests
mypy src
pytest tests/unit tests/integration -m "not final_test"
```

Repository issues and pull requests: <https://github.com/junaidhaider153/RankGuard>.
