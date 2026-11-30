"""RankGuard planning-time dataset audit (THROWAWAY; superseded by src/rankguard in Phase 2).

PROTOCOL (matches AGENTS.md):
  * The raw file's SHA-256 is verified on bytes (a permitted whole-file provenance check).
  * The frame is then sliced to DEVELOPMENT rows [0, 32950) immediately. Rows [32950, 41188)
    (final_test) are never profiled or persisted.
  * EDA-style statistics use the TRAIN block [0, 24712) only. Calibration/policy blocks are
    used only for the class-balance / vocabulary / shift comparison the assignment (p.7) allows.

Usage (repo root):  python scripts/preview/01_dev_audit.py data/raw/bank-additional-full.csv
"""
import hashlib, json, sys
from io import BytesIO
from pathlib import Path
import numpy as np, pandas as pd

EXPECTED = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
DEV_END, TRAIN_END, CAL_END = 32950, 24712, 28831
raw = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(raw).hexdigest() == EXPECTED, "SHA-256 mismatch: not the official file"
n_total = pd.read_csv(BytesIO(raw), sep=";", usecols=[0]).shape[0]
assert n_total == 41188
df = pd.read_csv(BytesIO(raw), sep=";").iloc[:DEV_END].copy()          # DEV ONLY from here
del raw
df.insert(0, "record_id", range(len(df)))
df["y_bin"] = (df["y"] == "yes").astype(int)
P = {"train": (0, TRAIN_END), "calibration": (TRAIN_END, CAL_END), "policy_validation": (CAL_END, DEV_END)}
tr = df.iloc[:TRAIN_END]
out: dict = {"protocol": "dev rows [0,32950) only; EDA stats on train [0,24712) only"}

out["blocks"] = {k: {"rows": b - a, "positives": int(df.iloc[a:b].y_bin.sum()),
                     "prevalence": round(float(df.iloc[a:b].y_bin.mean()), 4)} for k, (a, b) in P.items()}

def month_runs(s: pd.DataFrame, off: int):
    runs, prev, st = [], None, 0
    for i, m in enumerate(s.month.values):
        if m != prev:
            if prev is not None: runs.append((prev, off + st, off + i))
            prev, st = m, i
    runs.append((prev, off + st, off + len(s)))
    return [{"month": m, "start": a, "end": b} for m, a, b in runs if b - a >= 30]
out["month_runs"] = {k: month_runs(df.iloc[a:b], a) for k, (a, b) in P.items()}

out["train_windows"] = []
for idx in np.array_split(np.arange(TRAIN_END), 8):
    s = tr.iloc[idx]
    out["train_windows"].append({"rows": f"[{idx[0]},{idx[-1]+1})", "prevalence": round(float(s.y_bin.mean()), 4),
        "pct_pdays_999": round(float((s.pdays == 999).mean()), 4),
        "pct_cellular": round(float((s.contact == "cellular").mean()), 4),
        "euribor3m_median": float(s.euribor3m.median()),
        "months": s.month.value_counts(normalize=True).round(3).to_dict()})

cats = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]
out["train_nulls"] = int(tr.isna().sum().sum())
out["train_categories"] = {c: {"n_levels": int(tr[c].nunique()), "unknown_pct": round(float((tr[c] == "unknown").mean()), 4),
                               "counts": tr[c].value_counts().to_dict()} for c in cats}
voc = {c: set(tr[c].unique()) for c in cats}
out["unseen_vs_train"] = {}
for name in ("calibration", "policy_validation"):
    a, b = P[name]; s = df.iloc[a:b]
    out["unseen_vs_train"][name] = {
        "unseen_levels": {c: sorted(set(s[c].unique()) - voc[c]) for c in cats if set(s[c].unique()) - voc[c]},
        "rows_with_unseen_month": int((~s.month.isin(voc["month"])).sum()), "rows": len(s)}

num = ["age", "duration", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
out["train_numeric"] = {c: {"min": float(tr[c].min()), "p50": float(tr[c].median()), "p95": float(tr[c].quantile(.95)),
        "p99": float(tr[c].quantile(.99)), "max": float(tr[c].max()), "skew": round(float(tr[c].skew()), 2),
        "n_unique": int(tr[c].nunique())} for c in num}
out["age_range_by_block"] = {k: {"min": int(df.iloc[a:b].age.min()), "p99": float(df.iloc[a:b].age.quantile(.99)),
                                  "max": int(df.iloc[a:b].age.max())} for k, (a, b) in P.items()}
out["history_by_block"] = {}
for k, (a, b) in P.items():
    s = df.iloc[a:b]
    out["history_by_block"][k] = {
        "pct_previous_gt0": round(float((s.previous > 0).mean()), 4),
        "previous_gt0_rows": int((s.previous > 0).sum()),
        "previous_gt0_and_pdays_999": int(((s.previous > 0) & (s.pdays == 999)).sum()),
        "pdays_not_999_rows": int((s.pdays != 999).sum()),
        "poutcome_counts": s.poutcome.value_counts().to_dict(),
        "prevalence_by_poutcome": s.groupby("poutcome").y_bin.agg(["count", "mean"]).round(3).to_dict("index"),
        "pct_cellular": round(float((s.contact == "cellular").mean()), 4)}
out["train_cross_field_checks"] = {
    "previous0_but_poutcome_not_nonexistent": int(((tr.previous == 0) & (tr.poutcome != "nonexistent")).sum()),
    "previous_gt0_but_poutcome_nonexistent": int(((tr.previous > 0) & (tr.poutcome == "nonexistent")).sum()),
    "previous0_but_pdays_not_999": int(((tr.previous == 0) & (tr.pdays != 999)).sum())}
feat = [c for c in tr.columns if c not in ("record_id", "y", "y_bin")]
out["train_exact_duplicate_rows"] = int(tr[feat].duplicated().sum())
out["macro_ranges_by_block"] = {k: {c: [float(df.iloc[a:b][c].min()), float(df.iloc[a:b][c].max())]
        for c in ("emp.var.rate", "euribor3m", "nr.employed")} for k, (a, b) in P.items()}
out["train_duration"] = {"zero_sec_calls": int((tr.duration == 0).sum()), "mean": round(float(tr.duration.mean()), 1),
    "median": float(tr.duration.median()), "p90": float(tr.duration.quantile(.9)), "max": float(tr.duration.max())}
out["train_campaign"] = {"max": int(tr.campaign.max()), "pct_gt10": round(float((tr.campaign > 10).mean()), 4)}
out["train_majority_accuracy"] = round(1 - float(tr.y_bin.mean()), 4)
out["train_category_rates"] = {c: tr.groupby(c).y_bin.agg(["count", "sum", "mean"]).round(3)
        .rename(columns={"sum": "pos", "mean": "rate"}).to_dict("index") for c in ("job", "contact", "month", "poutcome", "default")}

root = Path(__file__).resolve().parents[2]
(root / "reports/preview").mkdir(parents=True, exist_ok=True)
(root / "data/processed").mkdir(parents=True, exist_ok=True)
(root / "reports/preview/dev_audit_preview.json").write_text(json.dumps(out, indent=1, default=str))
df.iloc[:TRAIN_END].to_pickle(root / "data/processed/preview_train.pkl")
df.iloc[TRAIN_END:DEV_END].to_pickle(root / "data/processed/preview_calpol.pkl")   # dev-only; no final-test rows exist here
print("wrote reports/preview/dev_audit_preview.json; dev rows:", len(df))
