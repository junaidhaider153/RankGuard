.PHONY: install lint format type test test-fast check clean package handover

PYTHON ?= python   # inside the 3.12 venv (.python-version); `python3.12` does not exist on Windows

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff format src tests

type:
	mypy src

test:
	pytest tests/unit tests/integration -m "not final_test"

test-fast:
	pytest tests/unit tests/integration -m "not slow and not needs_data and not final_test"

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('.pytest_cache', '.mypy_cache', '.ruff_cache', '.hypothesis', 'htmlcov', 'handover')]; pathlib.Path('.coverage').unlink(missing_ok=True)"

check:
	$(PYTHON) scripts/check_consistency.py

# Clean source archive without .venv, *.egg-info, caches, SQLite DBs, or sealed/raw data (S-17).
package:
	$(PYTHON) scripts/make_package.py

# Cross-platform (pure-Python zipfile; no `zip` binary needed). Includes git-ignored artifact binaries + checksums.
handover:
	$(PYTHON) scripts/make_handover.py
