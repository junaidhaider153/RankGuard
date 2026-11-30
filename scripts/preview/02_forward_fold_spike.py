"""RankGuard feasibility spike (THROWAWAY). TRAIN block forward folds + dev-block shift diagnostics only.
Validates (a) the scikit-learn APIs the TRD relies on, (b) how much signal Set A carries, (c) Lab A baselines,
(d) the AP noise floor, (e) adversarial validation between development blocks.
Nothing here is a frozen result. Run after 01_dev_audit.py:  python scripts/preview/02_forward_fold_spike.py
"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

root = Path(__file__).resolve().parents[2]
tr = pd.read_pickle(root / "data/processed/preview_train.pkl")
cp = pd.read_pickle(root / "data/processed/preview_calpol.pkl")
cal, pol = cp.iloc[:4119], cp.iloc[4119:]
CAT = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]
NUM = ["age", "has_prior_contact", "pdays_clean", "previous"]
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
NO_REGIME = [c for c in CAT if c not in ("month", "day_of_week", "contact")]
def prep(d):
    X = d.copy()
    X["has_prior_contact"] = (X.pdays != 999).astype(float)
    X["pdays_clean"] = X.pdays.where(X.pdays != 999, np.nan)
    X["prior_attempts"] = X.campaign - 1
    return X
X, y, yd = prep(tr), tr.y_bin.values, tr.duration.values.astype(float)
FOLDS = [((0, 10000), (10000, 14904)), ((0, 14904), (14904, 19808)), ((0, 19808), (19808, 24712))]
IMP = lambda: SimpleImputer(strategy="median", keep_empty_features=True)   # keep_empty_features: fold-1 pdays_clean is all-NaN
def lr(cats, nums):
    ct = ColumnTransformer([("n", Pipeline([("i", IMP()), ("s", StandardScaler())]), nums),
                            ("c", OneHotEncoder(handle_unknown="ignore"), cats)])
    return Pipeline([("ct", ct), ("m", LogisticRegression(C=0.5, max_iter=500))])
def hgb(cats, nums, reg=False, loss=None):
    ct = ColumnTransformer([("n", IMP(), nums), ("c", OrdinalEncoder(handle_unknown="use_encoded_value",
                            unknown_value=-1, encoded_missing_value=-2), cats)])
    kw = dict(max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
              categorical_features=[False] * len(nums) + [True] * len(cats), random_state=42)
    if reg: m = HistGradientBoostingRegressor(**({"loss": loss} if loss else {}), **kw)
    else:   m = HistGradientBoostingClassifier(**kw)
    return Pipeline([("ct", ct), ("m", m)])

print("=== 1. Classification, TRAIN forward folds (average precision) ===")
prev = [y[c:e].mean() for _, (c, e) in FOLDS]
print(f"{'fold prevalence (random-ranking AP ~)':46s}", *[f"{p:.4f}" for p in prev], f"mean {np.mean(prev):.4f}")
cfg = {"Dummy(prior)": None, "LR  Set A": lambda: lr(CAT, NUM), "HGB Set A": lambda: hgb(CAT, NUM),
       "HGB Set A - month": lambda: hgb([c for c in CAT if c != "month"], NUM),
       "HGB Set A - month,day,contact": lambda: hgb(NO_REGIME, NUM),
       "HGB Set B (+prior_attempts+macro)": lambda: hgb(CAT, NUM + ["prior_attempts"] + MACRO),
       "LEAKAGE DEMO HGB +duration - DO NOT DEPLOY": lambda: hgb(CAT, NUM + ["duration"])}
for name, mk in cfg.items():
    aps, aucs = [], []
    for (a, b), (c, e) in FOLDS:
        if mk is None:
            p = DummyClassifier(strategy="prior").fit(X.iloc[a:b][["age"]], y[a:b]).predict_proba(X.iloc[c:e][["age"]])[:, 1]
        else:
            p = mk().fit(X.iloc[a:b], y[a:b]).predict_proba(X.iloc[c:e])[:, 1]
        aps.append(average_precision_score(y[c:e], p)); aucs.append(roc_auc_score(y[c:e], p))
    print(f"{name:46s}", *[f"{v:.4f}" for v in aps], f"mean {np.mean(aps):.4f} sd {np.std(aps):.4f} | AUC {np.mean(aucs):.3f}")

print("\n=== 2. AP noise floor: mean forward-fold AP of RANDOM scores (300 draws) ===")
rng = np.random.default_rng(0)  # planning spike seed; Phase 3 signal.py uses configs/bank_marketing.yaml (null_seed=2026)
nulls = [np.mean([average_precision_score(y[c:e], rng.random(e - c)) for _, (c, e) in FOLDS]) for _ in range(300)]
print(f"null mean {np.mean(nulls):.4f} | sd {np.std(nulls):.4f} | p95 {np.quantile(nulls, .95):.4f}")

print("\n=== 3. API checks (scikit-learn FrozenEstimator calibration, unseen category, column order) ===")
base = hgb(CAT, NUM).fit(X.iloc[:10000], y[:10000])
calib = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(X.iloc[10000:12500], y[10000:12500])
ev = slice(12500, 14904); pr, pc = base.predict_proba(X.iloc[ev])[:, 1], calib.predict_proba(X.iloc[ev])[:, 1]
print(f"FrozenEstimator+sigmoid OK | mean y {y[ev].mean():.4f} raw {pr.mean():.4f} cal {pc.mean():.4f} | brier raw {brier_score_loss(y[ev], pr):.5f} cal {brier_score_loss(y[ev], pc):.5f}")
q = X.iloc[[0]].copy(); q["job"] = "astronaut"; q["month"] = "mar"
print("unseen category scores without error:", float(base.predict_proba(q)[0, 1]) >= 0)
sh = X.iloc[10000:10010][list(reversed(X.columns))]
print("column-shuffle parity max|diff|:", float(np.abs(base.predict_proba(X.iloc[10000:10010])[:, 1] - base.predict_proba(sh)[:, 1]).max()))
try:
    hgb(CAT, ["age", "pdays_clean_allnan"]).fit(X.iloc[:10000].assign(pdays_clean_allnan=np.nan), y[:10000]); print("all-NaN column + keep_empty_features: OK")
except Exception as ex: print("all-NaN FAIL", ex)

print("\n=== 4. Lab A feasibility: duration (s) from Set A, TRAIN forward folds ===")
def tt(m): return TransformedTargetRegressor(m, func=np.log1p, inverse_func=np.expm1)
def ridge_pipe():
    ct = ColumnTransformer([("n", Pipeline([("i", IMP()), ("s", StandardScaler())]), NUM), ("c", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("ct", ct), ("m", Ridge(alpha=10))])
reg = {"Dummy median": None, "Ridge direct": ridge_pipe, "Ridge log1p-target": lambda: tt(ridge_pipe()),
       "HGBR squared_error": lambda: hgb(CAT, NUM, reg=True), "HGBR absolute_error": lambda: hgb(CAT, NUM, reg=True, loss="absolute_error"),
       "HGBR log1p-target": lambda: tt(hgb(CAT, NUM, reg=True))}
for name, mk in reg.items():
    mae, bias = [], []
    for (a, b), (c, e) in FOLDS:
        p = np.full(e - c, np.median(yd[a:b])) if mk is None else np.clip(mk().fit(X.iloc[a:b], yd[a:b]).predict(X.iloc[c:e]), 0, None)
        mae.append(mean_absolute_error(yd[c:e], p)); bias.append(100 * (p.sum() - yd[c:e].sum()) / yd[c:e].sum())
    print(f"{name:22s} MAE {np.round(mae, 1)} mean {np.mean(mae):6.1f} | total-workload bias % {np.round(bias, 1)}")

print("\n=== 5. Adversarial validation between DEV blocks (domain-classifier AUC; 0.5 = no shift) ===")
def adv(a, b, cats, nums, seed=0):
    Z = pd.concat([prep(a), prep(b)]); t = np.r_[np.zeros(len(a)), np.ones(len(b))]
    m = hgb(cats, nums)
    p = cross_val_predict(m, Z, t, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return roc_auc_score(t, p)
sub = tr.sample(4119, random_state=0)
for nm, (a, b) in {"train(sample) vs calibration": (sub, cal), "train(sample) vs policy_validation": (sub, pol),
                   "calibration vs policy_validation": (cal, pol)}.items():
    print(f"{nm:36s} full Set A {adv(a, b, CAT, NUM):.3f} | no month/day/contact {adv(a, b, NO_REGIME, NUM):.3f} | customer attrs only {adv(a, b, [c for c in NO_REGIME if c != 'poutcome'], ['age']):.3f}")
h = tr.sample(frac=1, random_state=1)
print(f"control (train half vs train half)   full Set A {adv(h.iloc[:4119], h.iloc[4119:8238], CAT, NUM):.3f}")
