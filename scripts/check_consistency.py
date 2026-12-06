"""Repo consistency checker: configs are the executable source of truth (AGENTS.md precedence).
Verifies pins, runtime versions, split bounds, budgets and notebook names across files.
Run:  python scripts/check_consistency.py      (exit 1 on any drift; also run in CI and by tests/unit/test_repo_scaffold.py)
"""
from __future__ import annotations
import re, sys, tomllib
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
errors: list[str] = []
def err(msg: str) -> None: errors.append(msg)
def read(p: str) -> str: return (ROOT / p).read_text(encoding="utf-8")

# ---- 1. Python version: .python-version == pyproject requires-python window == docs
pyver = read(".python-version").strip()
pp = tomllib.loads(read("pyproject.toml"))
m = re.match(r">=(\d+\.\d+),<(\d+\.\d+)", pp["project"]["requires-python"])
lo, hi = (tuple(map(int, g.split("."))) for g in m.groups()) if m else ((0, 0), (0, 0))
pv = tuple(map(int, pyver.split(".")[:2]))
if not (lo <= pv < hi): err(f".python-version {pyver} outside pyproject requires-python {pp['project']['requires-python']}")
for f in ("docs/TRD.md", "docs/PRD.md", "AGENTS.md"):
    if f"3.{pv[1]}" not in read(f): err(f"{f} does not mention Python 3.{pv[1]}")
if "3.11" in read("deploy/vercel/vercel.services.draft.json"): err("Vercel draft references Python 3.11 (unsupported)")

# ---- 2. Pins: requirements.txt pulls requirements-serve.txt; TRD pin table equals actual pins
def pins(text: str) -> dict[str, str]:
    return {k.lower(): v for k, v in re.findall(r"^([A-Za-z0-9_.\-]+)==([\w.]+)", text, re.M)}
serve, full = pins(read("requirements-serve.txt")), pins(read("requirements.txt"))
if "-r requirements-serve.txt" not in read("requirements.txt"): err("requirements.txt must include -r requirements-serve.txt (identical scikit-learn/numpy/pandas pins)")
for banned in ("matplotlib", "seaborn", "pytest", "pandera", "imbalanced-learn", "ipykernel", "pyarrow", "supabase", "typer", "uvicorn"):
    if banned in serve: err(f"requirements-serve.txt must not contain {banned}")
trd = read("docs/TRD.md")
doc_pins = {}
for a, b in re.findall(r"\|\s*([A-Za-z\-]+)\s*\|\s*([\d.]+)\s*\|", trd.split("## 1.")[0]): doc_pins[a.lower()] = b
for k, v in doc_pins.items():
    allp = {**serve, **full}
    if k in allp and allp[k] != v: err(f"TRD §0 pins {k}=={v} but requirements pin {allp[k]}")
sk = serve.get("scikit-learn", "")
pp_deps = " ".join(pp["project"]["dependencies"])
if sk and f"scikit-learn>={'.'.join(sk.split('.')[:2])}" not in pp_deps: err(f"pyproject scikit-learn range does not match pinned {sk}")

# ---- 3. Splits and budgets: config vs docs/AGENTS
cfg = yaml.safe_load(read("configs/bank_marketing.yaml")); pol = yaml.safe_load(read("configs/policy_default.yaml"))
P = cfg["splits"]["partitions"]
names = list(P)
for a, b in zip(names, names[1:]):
    if P[a][1] != P[b][0]: err(f"partition gap/overlap between {a} and {b}")
if P["final_test"][1] != cfg["dataset"]["expected_rows"]: err("final_test end != expected_rows")
agents = read("AGENTS.md")
for n, (s, e) in P.items():
    if f"[{s},{e})" not in agents.replace(" ", ""): err(f"AGENTS.md missing partition {n} [{s},{e})")
for f in cfg["splits"]["forward_folds"]:
    for key in ("train", "val"):
        s, e = f[key]
        if f"[{s},{e})" not in agents.replace(" ", ""): err(f"AGENTS.md missing fold {f['name']} {key} [{s},{e})")
t = cfg["compute_budget"]["tuning"]
if t["max_shortlisted_candidates"] * t["max_configs_per_candidate"] * len(cfg["splits"]["forward_folds"]) != t["max_total_fits"]:
    err("tuning budget arithmetic: candidates x configs x folds != max_total_fits")
if cfg["dataset"]["expected_sha256"] not in agents: err("AGENTS.md SHA-256 differs from config")
cap = pol["policy"]["capacity_fraction"]; econ = pol["policy"]["unit_economics"]
if abs(econ["cost_per_selected_call"] / econ["value_per_positive"] - pol["policy"]["ev_breakeven_probability"]) > 1e-12: err("ev_breakeven_probability != cost/value")
if pol["service_limits"]["max_batch_rows"] != 1000: err("max_batch_rows != 1000 (assignment p.17)")

# ---- 4. Notebooks: each required family has a numbered home, same list in README and TDD
need = ["colab_bootstrap", "acquire_and_audit", "modeling", "regression", "unsupervised", "incident", "monitoring", "frozen_final_evaluation"]
for f in ("README.md", "docs/TDD.md"):
    txt = read(f)
    for n in need:
        if n not in txt: err(f"{f}: notebook family '{n}' not listed (assignment p.23 needs acquisition/audit, modeling, regression, unsupervised, incident, monitoring)")

# ---- 5. Final-test hygiene: no whole-file label totals in agent-facing docs (subtraction route)
for f in ("docs/TRD.md", "docs/PRD.md", "docs/SRS.md", "docs/DATASET_ANALYSIS.md", "AGENTS.md", "configs/bank_marketing.yaml"):
    if re.search(r"4,?640|36,?548", read(f)): err(f"{f} contains whole-file label totals (derive test aggregates by subtraction)")

# ---- 6. ADR numbering contiguous
adrs = [int(x) for x in re.findall(r"^## ADR-(\d+)", read("docs/decision_log.md"), re.M)]
if adrs != list(range(1, len(adrs) + 1)): err(f"ADR numbering not contiguous: {adrs}")

# ---- 7. Committed experiments.csv must have no 'uninitialized' git_commit rows (S-01)
exp_csv = ROOT / "reports" / "experiments.csv"
if exp_csv.is_file():
    import csv as _csv
    with exp_csv.open("r", encoding="utf-8", newline="") as _f:
        for idx, row in enumerate(_csv.DictReader(_f), start=2):
            gc = (row.get("git_commit") or "").strip()
            if not gc or gc == "uninitialized":
                err(f"reports/experiments.csv line {idx} has invalid git_commit={gc!r}")
                break

# ---- 8. External trusted-bundle hashes must match committed freeze manifests (S-06)
trusted_p = ROOT / "configs" / "trusted_bundles.json"
if not trusted_p.is_file():
    err("configs/trusted_bundles.json missing")
else:
    import hashlib as _hl, json as _json
    tb_data = _json.loads(trusted_p.read_text(encoding="utf-8")).get("trusted_bundles", {})
    for ver in ("v0.9.0", "v1.0.0", "v1.0.1"):
        if ver not in tb_data:
            err(f"configs/trusted_bundles.json missing '{ver}'")
            continue
        fm_p = ROOT / "artifacts" / ver / "freeze_manifest.json"
        if not fm_p.is_file():
            err(f"artifacts/{ver}/freeze_manifest.json missing")
            continue
        actual_file_sha = _hl.sha256(fm_p.read_bytes()).hexdigest()
        actual_canon_sha = _json.loads(fm_p.read_text(encoding="utf-8")).get("freeze_manifest_sha256")
        if tb_data[ver].get("freeze_manifest_file_sha256") != actual_file_sha:
            err(f"trusted_bundles[{ver}] file sha mismatch vs artifacts/{ver}/freeze_manifest.json")
        if tb_data[ver].get("freeze_manifest_sha256") != actual_canon_sha:
            err(f"trusted_bundles[{ver}] canonical sha mismatch vs artifacts/{ver}/freeze_manifest.json")

print("\n".join(f"DRIFT: {e}" for e in errors) if errors else "consistency OK")
sys.exit(1 if errors else 0)
