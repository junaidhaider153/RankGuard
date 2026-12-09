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
all_pinned = {**serve, **full}
for group, specs in pp["project"].get("optional-dependencies", {}).items():
    for spec in specs:
        pm = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", spec.strip())
        if not pm: continue
        pkg_name, constraint = pm.group(1).lower(), pm.group(2).strip()
        if pkg_name in all_pinned:
            if not constraint:
                err(f"pyproject optional-dependencies.{group} '{spec}' must pin a version floor matching requirements ({all_pinned[pkg_name]})")
            else:
                pin_v = all_pinned[pkg_name]
                maj_min = ".".join(pin_v.split(".")[:2])
                maj = pin_v.split(".")[0]
                if not (constraint.startswith(f">={maj_min}") or constraint.startswith(f">={maj}") or constraint.startswith(f"=={pin_v}")):
                    err(f"pyproject optional-dependencies.{group} '{spec}' does not align with pinned {pin_v}")
import ast as _ast_req
_req_pins_norm = {k.replace("_", "-"): v for k, v in all_pinned.items()}
_dist_aliases = {"yaml": "pyyaml", "sklearn": "scikit-learn", "imblearn": "imbalanced-learn"}
_test_ext_imports: set[str] = set()
for _tp in sorted((ROOT / "tests").rglob("*.py")):
    _tree = _ast_req.parse(_tp.read_text(encoding="utf-8"))
    for _node in _ast_req.walk(_tree):
        if isinstance(_node, _ast_req.Import):
            for _a in _node.names:
                _test_ext_imports.add(_a.name.split(".")[0])
        elif isinstance(_node, _ast_req.ImportFrom) and _node.level == 0 and _node.module:
            _test_ext_imports.add(_node.module.split(".")[0])
for _mod in sorted(_test_ext_imports):
    if _mod in sys.stdlib_module_names or _mod == "rankguard":
        continue
    _dist = _dist_aliases.get(_mod, _mod.lower().replace("_", "-"))
    if _dist not in _req_pins_norm:
        err(f"tests/ imports '{_mod}' ({_dist}) which is missing from requirements.txt / requirements-serve.txt")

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

# ---- 7. Committed experiments.csv must have valid git_commit and provenance (S-01 / P1-11)
exp_csv = ROOT / "reports" / "experiments.csv"
if exp_csv.is_file():
    import csv as _csv
    with exp_csv.open("r", encoding="utf-8", newline="") as _f:
        for idx, row in enumerate(_csv.DictReader(_f), start=2):
            gc = (row.get("git_commit") or "").strip()
            prov = (row.get("provenance") or "").strip()
            if not gc or gc == "uninitialized":
                err(f"reports/experiments.csv line {idx} has invalid git_commit={gc!r}")
                break
            if prov not in {"retroactive", "live_git"}:
                err(f"reports/experiments.csv line {idx} has invalid provenance={prov!r}")
                break
            if gc == "086f699" and prov != "retroactive":
                err(f"reports/experiments.csv line {idx} has pre-git baseline commit 086f699 without provenance='retroactive'")
                break

# ---- 8. External trusted-bundle hashes must match committed freeze manifests (S-06)
trusted_p = ROOT / "configs" / "trusted_bundles.json"
if not trusted_p.is_file():
    err("configs/trusted_bundles.json missing")
else:
    import hashlib as _hl, json as _json
    _tb_raw = _json.loads(trusted_p.read_text(encoding="utf-8"))
    tb_data = _tb_raw.get("trusted_bundles", {})
    _active = _tb_raw.get("active_bundle")
    if not _active or _active not in tb_data:
        err(f"configs/trusted_bundles.json active_bundle={_active!r} missing from trusted_bundles")
    for ver in ("v0.9.0", "v1.0.0", "v1.0.1", "v1.0.2"):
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
    mon_pin = _tb_raw.get("monitoring_reference_stats")
    if not isinstance(mon_pin, dict):
        err("configs/trusted_bundles.json missing 'monitoring_reference_stats' pin")
    else:
        mon_path = ROOT / str(mon_pin.get("path", ""))
        if not mon_path.is_file():
            err(f"monitoring_reference_stats target missing: {mon_pin.get('path')!r}")
        else:
            actual_mon_sha = _hl.sha256(mon_path.read_bytes()).hexdigest()
            if mon_pin.get("file_sha256") != actual_mon_sha:
                err(
                    f"trusted_bundles['monitoring_reference_stats'] sha mismatch vs {mon_pin.get('path')}"
                )

# ---- 9. SRS requirements traceability via @pytest.mark.req(...) + waivers (S-14)
import ast as _ast
import json as _json_trace

srs_matches = re.findall(r"^\| ([A-Z]+-\d{3}) \| (.+?) \|", read("docs/SRS.md"), re.M)
srs_catalog: dict[str, str] = {rid: desc.strip() for rid, desc in srs_matches}
req_to_tests: dict[str, list[str]] = {rid: [] for rid in srs_catalog}
unknown_req_refs: list[str] = []

for test_file in sorted((ROOT / "tests").rglob("test_*.py")):
    rel_test = test_file.relative_to(ROOT).as_posix()
    tree = _ast.parse(test_file.read_text(encoding="utf-8"), filename=rel_test)
    for node in tree.body:
        if not isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)) or not node.name.startswith("test_"):
            continue
        for dec in node.decorator_list:
            if (
                isinstance(dec, _ast.Call)
                and isinstance(dec.func, _ast.Attribute)
                and dec.func.attr == "req"
                and isinstance(dec.func.value, _ast.Attribute)
                and dec.func.value.attr == "mark"
            ):
                for arg in dec.args:
                    if isinstance(arg, _ast.Constant) and isinstance(arg.value, str):
                        rid = arg.value
                        if rid not in srs_catalog:
                            unknown_req_refs.append(f"{rel_test}::{node.name} -> {rid}")
                        else:
                            req_to_tests[rid].append(f"`{rel_test}::{node.name}`")

waiver_path = ROOT / "configs" / "srs_waivers.json"
waivers: dict[str, dict[str, str]] = (
    _json_trace.loads(waiver_path.read_text(encoding="utf-8")).get("waivers", {})
    if waiver_path.is_file()
    else {}
)
for bad_ref in unknown_req_refs:
    err(f"Unknown SRS requirement ID in test marker: {bad_ref}")
for w_id in sorted(set(waivers) - set(srs_catalog)):
    err(f"Unknown SRS requirement ID in configs/srs_waivers.json: {w_id}")

uncovered_ids: list[str] = []
covered_count = 0
waived_count = 0
matrix_lines = [
    "# RankGuard SRS Requirements Traceability Matrix",
    "",
    "> Auto-generated from `@pytest.mark.req(...)` markers across `tests/` and `configs/srs_waivers.json` via `python scripts/check_consistency.py --write-traceability` (`S-14`).",
    "",
]
table_rows: list[str] = [
    "| SRS ID | Status | Tests / Waiver Evidence | SRS Summary |",
    "| :--- | :--- | :--- | :--- |",
]
for rid, desc in srs_catalog.items():
    tests_for_id = sorted(dict.fromkeys(req_to_tests[rid]))
    waiver = waivers.get(rid)
    if tests_for_id and waiver:
        err(
            f"SRS ID {rid} conflict: both Covered by @pytest.mark.req ({tests_for_id[0]}) "
            "and listed in configs/srs_waivers.json"
        )
    if tests_for_id:
        covered_count += 1
        status = "Covered"
        evidence = "<br>".join(tests_for_id)
    elif waiver and str(waiver.get("reason", "")).strip():
        waived_count += 1
        status = "Waived"
        evidence = f"waived: {waiver['reason'].strip()}"
    else:
        uncovered_ids.append(rid)
        status = "UNCOVERED"
        evidence = "MISSING"
    clean_desc = desc.replace("|", "\\|")
    table_rows.append(f"| `{rid}` | {status} | {evidence} | {clean_desc} |")

matrix_lines.append(
    f"- **Total SRS Requirements:** {len(srs_catalog)} · "
    f"**Covered by `@pytest.mark.req`:** {covered_count} · "
    f"**Explicitly Waived:** {waived_count} · "
    f"**Uncovered:** {len(uncovered_ids)}"
)
matrix_lines.append("")
matrix_lines.extend(table_rows)
matrix_md = "\n".join(matrix_lines) + "\n"

if uncovered_ids:
    err(f"Uncovered SRS IDs (missing @pytest.mark.req and waiver): {', '.join(uncovered_ids)}")

# ---- 8. Local/self-hosted Docker packaging contract (ADR-023 / 8A)
for _df_name in ("Dockerfile", "docker-compose.yml", ".dockerignore"):
    if not (ROOT / _df_name).is_file():
        err(f"Missing required 8A deployment file: {_df_name}")
if (ROOT / "Dockerfile").is_file():
    _df_text = read("Dockerfile")
    _uv_pin = full.get("uvicorn", "")
    if _uv_pin and f"uvicorn=={_uv_pin}" not in _df_text:
        err(f"Dockerfile must pin uvicorn=={_uv_pin} matching requirements.txt")
    if '"--workers", "1"' not in _df_text:
        err("Dockerfile CMD must enforce --workers 1 (ADR-023 / §8.6 B)")
    if "python:3.12-slim@sha256:" not in _df_text:
        err("Dockerfile must pin python:3.12-slim by OCI digest (§8.6 D)")
if (ROOT / "docker-compose.yml").is_file():
    _dc_text = read("docker-compose.yml")
    if "127.0.0.1:8000:8000" not in _dc_text:
        err("docker-compose.yml must bind localhost-only 127.0.0.1:8000:8000 by default (§8.6 G)")
    if "./artifacts:/app/artifacts:ro" not in _dc_text:
        err("docker-compose.yml must mount ./artifacts read-only (§8.6 C/E)")

matrix_path = ROOT / "docs" / "traceability_matrix.md"
if "--write-traceability" in sys.argv:
    with matrix_path.open("w", encoding="utf-8", newline="\n") as _mf:
        _mf.write(matrix_md)
else:
    if not matrix_path.is_file():
        err("docs/traceability_matrix.md missing (run scripts/check_consistency.py --write-traceability)")
    else:
        existing_md = matrix_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing_md != matrix_md:
            err("docs/traceability_matrix.md out of sync (run scripts/check_consistency.py --write-traceability)")

print("\n".join(f"DRIFT: {e}" for e in errors) if errors else "consistency OK")
sys.exit(1 if errors else 0)
