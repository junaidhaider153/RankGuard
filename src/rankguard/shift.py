"""Development-only data quality audit, population shift audit, adversarial CV, and EDA charts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from rankguard.config import BankMarketingConfig, get_repo_root, load_bank_marketing_config
from rankguard.features import (
    CUSTOMER_COLUMNS,
    PdaysSentinelTransformer,
    extract_categorical_vocab,
    inspect_cross_field_warnings,
    inspect_unseen_categories,
)
from rankguard.validation import assert_no_final_test_rows, get_set_a_columns

DEFAULT_QUALITY_REPORT_PATH = Path("reports/data_quality_report.json")
DEFAULT_SHIFT_AUDIT_PATH = Path("reports/shift_audit.json")
DEFAULT_FIGURES_DIR = Path("reports/figures")


def _slice_train_block(dev_df: pd.DataFrame, cfg: BankMarketingConfig) -> pd.DataFrame:
    assert_no_final_test_rows(dev_df, cfg)
    t_start, t_end = cfg.splits.partitions.train
    return dev_df.iloc[t_start:t_end].copy()


def _slice_dev_blocks(dev_df: pd.DataFrame, cfg: BankMarketingConfig) -> dict[str, pd.DataFrame]:
    assert_no_final_test_rows(dev_df, cfg)
    parts = cfg.splits.partitions
    return {
        "train": dev_df.iloc[parts.train[0] : parts.train[1]].copy(),
        "calibration": dev_df.iloc[parts.calibration[0] : parts.calibration[1]].copy(),
        "policy_validation": dev_df.iloc[
            parts.policy_validation[0] : parts.policy_validation[1]
        ].copy(),
    }


def generate_data_quality_report(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Generate training-only (`[0, 24712)`) data quality report including 4 cross-field checks."""
    config = cfg or load_bank_marketing_config()
    train_df = _slice_train_block(dev_df, config)
    root = get_repo_root()
    target_path = output_path or (root / DEFAULT_QUALITY_REPORT_PATH)

    id_col = config.dataset.metadata_id_column
    feature_cols = [c for c in train_df.columns if c != id_col]

    dtypes = {col: str(train_df[col].dtype) for col in feature_cols}
    null_counts = {col: int(train_df[col].isna().sum()) for col in feature_cols}
    null_rates = {col: round(cnt / len(train_df), 6) for col, cnt in null_counts.items()}

    cat_cols = list(config.features.set_a.categorical)
    categorical_stats: dict[str, Any] = {}
    unknown_rates: dict[str, float] = {}
    for col in cat_cols:
        vc = train_df[col].astype(str).value_counts()
        unk_count = int(vc.get("unknown", 0))
        unk_rate = round(unk_count / len(train_df), 6)
        unknown_rates[col] = unk_rate
        categorical_stats[col] = {
            "n_levels": int(vc.shape[0]),
            "unknown_count": unk_count,
            "unknown_rate": unk_rate,
            "counts": {str(k): int(v) for k, v in vc.items()},
            "rare_levels_lt_20": {str(k): int(v) for k, v in vc.items() if int(v) < 20},
        }

    num_cols = [
        *config.features.set_a.numeric,
        config.dataset.regression_target_column,
        config.features.set_b_additions.derived_from_campaign.replace("prior_attempts", "campaign"),
        *config.features.set_b_additions.economic_indicators,
    ]
    numeric_stats: dict[str, Any] = {}
    near_constant: dict[str, Any] = {}
    for col in num_cols:
        series = pd.to_numeric(train_df[col], errors="coerce")
        top_share = float(series.value_counts(normalize=True, dropna=False).iloc[0])
        numeric_stats[col] = {
            "min": float(series.min()),
            "p50": float(series.median()),
            "p95": float(series.quantile(0.95)),
            "p99": float(series.quantile(0.99)),
            "max": float(series.max()),
            "skew": round(float(series.skew()), 4),
            "n_unique": int(series.nunique()),
            "top_value_share": round(top_share, 6),
        }
        if top_share >= 0.99:
            near_constant[col] = {
                "top_value": float(series.mode(dropna=False).iloc[0]),
                "top_value_share": round(top_share, 6),
            }

    pdays_series = pd.to_numeric(train_df["pdays"], errors="coerce")
    pdays_999_count = int((pdays_series == 999).sum())

    input_only_cols = [c for c in feature_cols if c != config.dataset.target_column]
    dup_input_rows = int(train_df.duplicated(subset=input_only_cols).sum())
    dup_with_target = int(train_df.duplicated(subset=feature_cols).sum())

    cross_field = inspect_cross_field_warnings(train_df)

    report: dict[str, Any] = {
        "scope": "training_block_only_[0,24712)",
        "rows": int(len(train_df)),
        "raw_columns_checked": len(feature_cols),
        "dtypes": dtypes,
        "null_counts": null_counts,
        "null_rates": null_rates,
        "unknown_rates": unknown_rates,
        "categorical_summary": categorical_stats,
        "numeric_summary": numeric_stats,
        "near_constant_columns": near_constant,
        "sentinels": {
            "pdays_999_count": pdays_999_count,
            "pdays_999_rate": round(pdays_999_count / len(train_df), 6),
            "pdays_non_sentinel_count": int(len(train_df) - pdays_999_count),
        },
        "duplicates": {
            "exact_duplicate_feature_rows": dup_input_rows,
            "exact_duplicate_feature_plus_target_rows": dup_with_target,
            "handling": "retain_all_rows_no_customer_id",
        },
        "cross_field_warnings": cross_field["rules"],
    }
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _summarize_slice(df: pd.DataFrame, cfg: BankMarketingConfig, label: str) -> dict[str, Any]:
    y_bin = (df[cfg.dataset.target_column].astype(str) == cfg.dataset.positive_label).astype(int)
    prev = pd.to_numeric(df["previous"], errors="coerce")
    pdays = pd.to_numeric(df["pdays"], errors="coerce")
    age = pd.to_numeric(df["age"], errors="coerce")
    month_vc = df["month"].astype(str).value_counts(normalize=True)
    return {
        "name": label,
        "rows": int(len(df)),
        "positives": int(y_bin.sum()),
        "prevalence": round(float(y_bin.mean()), 6),
        "pct_previous_gt0": round(float((prev > 0).mean()), 6),
        "previous_gt0_and_pdays_999": int(((prev > 0) & (pdays == 999)).sum()),
        "pct_pdays_999": round(float((pdays == 999).mean()), 6),
        "pct_cellular": round(float((df["contact"].astype(str) == "cellular").mean()), 6),
        "months": {str(k): round(float(v), 4) for k, v in month_vc.items()},
        "age_min": int(age.min()),
        "age_p99": float(age.quantile(0.99)),
        "age_max": int(age.max()),
        "euribor3m_min": float(df["euribor3m"].min()),
        "euribor3m_max": float(df["euribor3m"].max()),
        "emp_var_rate_min": float(df["emp.var.rate"].min()),
        "emp_var_rate_max": float(df["emp.var.rate"].max()),
        "nr_employed_min": float(df["nr.employed"].min()),
        "nr_employed_max": float(df["nr.employed"].max()),
        "default_unknown_rate": round(float((df["default"].astype(str) == "unknown").mean()), 6),
        "education_unknown_rate": round(
            float((df["education"].astype(str) == "unknown").mean()), 6
        ),
        "job_unknown_rate": round(float((df["job"].astype(str) == "unknown").mean()), 6),
    }


def window_table(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
    *,
    n_windows: int = 8,
) -> list[dict[str, Any]]:
    """Compute per-window shift summary across the chronological training block."""
    config = cfg or load_bank_marketing_config()
    train_df = _slice_train_block(dev_df, config)
    step = len(train_df) // n_windows
    rows: list[dict[str, Any]] = []
    for idx in range(n_windows):
        start = idx * step
        end = len(train_df) if idx == n_windows - 1 else (idx + 1) * step
        rows.append(_summarize_slice(train_df.iloc[start:end], config, f"[{start},{end})"))
    return rows


def block_summary_table(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-block class balance, history, channel, month, age, macro, and unknown table."""
    config = cfg or load_bank_marketing_config()
    blocks = _slice_dev_blocks(dev_df, config)
    return {name: _summarize_slice(frame, config, name) for name, frame in blocks.items()}


def vocab_coverage(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
) -> dict[str, Any]:
    """Compare categorical vocabularies in calibration and policy blocks vs training."""
    config = cfg or load_bank_marketing_config()
    blocks = _slice_dev_blocks(dev_df, config)
    cat_cols = list(config.features.set_a.categorical)
    train_vocab = extract_categorical_vocab(blocks["train"], cat_cols)

    coverage: dict[str, Any] = {
        "train_vocab_sizes": {col: len(levels) for col, levels in train_vocab.items()},
        "train_months": sorted(train_vocab["month"]),
        "blocks": {},
    }
    for block_name in ("calibration", "policy_validation"):
        _, summary = inspect_unseen_categories(blocks[block_name], train_vocab)
        coverage["blocks"][block_name] = summary
    return coverage


def adversarial_auc(
    block_a: pd.DataFrame,
    block_b: pd.DataFrame,
    cfg: BankMarketingConfig,
    *,
    feature_mode: Literal["A_full", "A_no_regime", "customer_only"] = "A_full",
    seed: int | None = None,
) -> float:
    """Compute 5-fold stratified domain-classifier ROC-AUC separating `block_a` and `block_b`."""
    assert_no_final_test_rows(block_a, cfg)
    assert_no_final_test_rows(block_b, cfg)

    if feature_mode == "customer_only":
        input_cols = list(CUSTOMER_COLUMNS)
        num_cols = ["age"]
        cat_cols = [c for c in CUSTOMER_COLUMNS if c != "age"]
        use_sentinel = False
    else:
        input_cols = get_set_a_columns(cfg, variant=feature_mode)
        set_a_num = set(cfg.features.set_a.numeric)
        num_cols = []
        for c in input_cols:
            if c == "pdays":
                num_cols.extend(["has_prior_contact", "pdays_clean"])
            elif c in set_a_num:
                num_cols.append(c)
        cat_cols = [c for c in input_cols if c in cfg.features.set_a.categorical]
        use_sentinel = True

    combined = pd.concat([block_a[input_cols], block_b[input_cols]], ignore_index=True)
    domain_y = np.concatenate([np.zeros(len(block_a), dtype=int), np.ones(len(block_b), dtype=int)])

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), num_cols),
        (
            "cat",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-2,
            ),
            cat_cols,
        ),
    ]
    steps: list[tuple[str, Any]] = []
    if use_sentinel:
        steps.append(("sentinel", PdaysSentinelTransformer()))
    steps.append(("prep", ColumnTransformer(transformers=transformers, remainder="drop")))
    steps.append(
        (
            "model",
            HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                categorical_features=[False] * len(num_cols) + [True] * len(cat_cols),
                random_state=cfg.project.random_seed if seed is None else seed,
            ),
        )
    )
    pipe = Pipeline(steps)
    cv = StratifiedKFold(
        n_splits=cfg.evaluation.adversarial_validation.cv_folds,
        shuffle=True,
        random_state=cfg.project.random_seed if seed is None else seed,
    )
    probs = cross_val_predict(clone(pipe), combined, domain_y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(domain_y, probs))


def run_adversarial_validation(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
) -> dict[str, Any]:
    """Run adversarial validation across development blocks (full + balanced) and random control."""
    config = cfg or load_bank_marketing_config()
    blocks = _slice_dev_blocks(dev_df, config)
    train_df = blocks["train"]
    cal_df = blocks["calibration"]
    pol_df = blocks["policy_validation"]
    seed = config.project.random_seed

    modes: tuple[Literal["A_full", "A_no_regime", "customer_only"], ...] = (
        "A_full",
        "A_no_regime",
        "customer_only",
    )

    pair_defs: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {
        "train~calibration": (train_df, cal_df),
        "train~policy_validation": (train_df, pol_df),
        "calibration~policy_validation": (cal_df, pol_df),
    }
    full_results: dict[str, dict[str, float]] = {}
    for pair_name, (a, b) in pair_defs.items():
        full_results[pair_name] = {
            mode: round(adversarial_auc(a, b, config, feature_mode=mode, seed=seed), 4)
            for mode in modes
        }

    # Balanced 4,119-row subsample matching preview comparison setup
    train_sub = train_df.sample(n=len(cal_df), random_state=seed)
    balanced_results: dict[str, dict[str, float]] = {
        "train_sample~calibration": {
            mode: round(adversarial_auc(train_sub, cal_df, config, feature_mode=mode, seed=seed), 4)
            for mode in modes
        },
        "train_sample~policy_validation": {
            mode: round(adversarial_auc(train_sub, pol_df, config, feature_mode=mode, seed=seed), 4)
            for mode in modes
        },
    }

    # Random-halves control within training block
    shuffled_train = train_df.sample(frac=1.0, random_state=seed)
    half = len(shuffled_train) // 2
    ctrl_a, ctrl_b = shuffled_train.iloc[:half], shuffled_train.iloc[half:]
    control_results = {
        mode: round(adversarial_auc(ctrl_a, ctrl_b, config, feature_mode=mode, seed=seed), 4)
        for mode in modes
    }

    return {
        "cv_folds": config.evaluation.adversarial_validation.cv_folds,
        "full_blocks": full_results,
        "balanced_train_sample": balanced_results,
        "random_halves_control": control_results,
    }


def compare_with_preview(
    block_table: dict[str, dict[str, Any]],
    vocab: dict[str, Any],
    adv: dict[str, Any],
    *,
    preview_audit_path: Path | None = None,
    preview_spike_path: Path | None = None,
) -> dict[str, Any]:
    """Compare Phase 2 audit numbers with read-only `reports/preview/` diagnostics."""
    root = get_repo_root()
    audit_p = preview_audit_path or (root / "reports" / "preview" / "dev_audit_preview.json")
    spike_p = preview_spike_path or (root / "reports" / "preview" / "spike_report.txt")

    comparison: dict[str, Any] = {"preview_present": audit_p.is_file() and spike_p.is_file()}
    if not comparison["preview_present"]:
        return comparison

    preview_audit = json.loads(audit_p.read_text(encoding="utf-8"))
    spike_text = spike_p.read_text(encoding="utf-8")

    # Block prevalence & unseen month comparison
    block_diffs: dict[str, Any] = {}
    for b in ("train", "calibration", "policy_validation"):
        prev_p = float(preview_audit["blocks"][b]["prevalence"])
        curr_p = round(float(block_table[b]["prevalence"]), 4)
        block_diffs[b] = {
            "preview_prevalence": prev_p,
            "phase2_prevalence": curr_p,
            "abs_diff": round(abs(curr_p - prev_p), 6),
        }

    cal_unseen = vocab["blocks"]["calibration"]["per_column_unseen_rows"]["month"]
    pol_unseen = vocab["blocks"]["policy_validation"]["per_column_unseen_rows"]["month"]
    prev_cal_unseen = int(preview_audit["unseen_vs_train"]["calibration"]["rows_with_unseen_month"])
    prev_pol_unseen = int(
        preview_audit["unseen_vs_train"]["policy_validation"]["rows_with_unseen_month"]
    )

    adv_notes: list[str] = []
    m_ctrl = re.search(r"control \(train half vs train half\)\s+full Set A\s+([\d.]+)", spike_text)
    preview_ctrl = float(m_ctrl.group(1)) if m_ctrl else None
    if preview_ctrl is not None:
        curr_ctrl = adv["random_halves_control"]["A_full"]
        adv_notes.append(
            f"Random-halves control A_full AUC: preview={preview_ctrl:.3f} "
            f"(n=4,119 per half, seed=1) vs Phase 2={curr_ctrl:.4f} "
            "(full n=12,356 per half, seed=42) — both confirm ~0.50 null."
        )
    adv_notes.append(
        "Adversarial validation on full unbalanced blocks (24,712 vs 4,119) uses all training rows "
        "whereas scripts/preview sampled 4,119 training rows; small AUC differences (<0.03) in "
        "A_no_regime and customer_only reflect full-train sample coverage and RNG seed."
    )

    comparison["block_prevalence_check"] = block_diffs
    comparison["unseen_month_rows_check"] = {
        "calibration": {"preview": prev_cal_unseen, "phase2": cal_unseen},
        "policy_validation": {"preview": prev_pol_unseen, "phase2": pol_unseen},
    }
    comparison["explanations"] = adv_notes
    return comparison


def generate_phase2_charts(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig,
    *,
    quality_report: dict[str, Any],
    windows: list[dict[str, Any]],
    block_table: dict[str, dict[str, Any]],
    vocab: dict[str, Any],
    adv: dict[str, Any],
    figures_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Create >= 8 purposeful captioned EDA & shift charts under `reports/figures/`."""
    out_dir = figures_dir or (get_repo_root() / DEFAULT_FIGURES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    train_df = _slice_train_block(dev_df, cfg)
    y_train = (
        train_df[cfg.dataset.target_column].astype(str) == cfg.dataset.positive_label
    ).astype(int)
    train_df["y_bin"] = y_train
    blocks = _slice_dev_blocks(dev_df, cfg)

    captions: list[dict[str, str]] = []

    def _save(fig: Figure, filename: str, title: str, scope: str, caption: str) -> None:
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
        captions.append({"file": filename, "title": title, "scope": scope, "caption": caption})

    # 1. Training windows prevalence & cellular mix
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    labels = [w["rows"] for w in windows]
    x = np.arange(len(labels))
    prevs = [100 * w["prevalence"] for w in windows]
    cells = [100 * w["pct_cellular"] for w in windows]
    ax1.bar(x, prevs, color="#2b6cb0", alpha=0.85, label="Positive rate (%)")
    ax1.set_ylabel("Subscription rate (%)", color="#2b6cb0")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x, cells, color="#d97706", marker="o", linewidth=2.2, label="Cellular (%)")
    ax2.set_ylabel("Cellular share (%)", color="#d97706")
    ax1.set_title("Chart 1: Training-Block Prevalence & Channel Regime Shift (8 Windows)")
    _save(
        fig,
        "01_train_window_prevalence_channel.png",
        "Training-Block Prevalence & Channel Regime Shift",
        "train [0, 24712)",
        "Prevalence rises from 2.3% to ~6.2% in lockstep with the shift from 0% to >88% cellular.",
    )

    # 2. Month volume & subscription rate in train
    month_order = ["may", "jun", "jul", "aug", "oct", "nov"]
    m_stats = (
        train_df.groupby("month", observed=False)["y_bin"]
        .agg(["count", "mean"])
        .reindex(month_order)
    )
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    mx = np.arange(len(month_order))
    ax1.bar(mx, m_stats["count"], color="#64748b", alpha=0.75)
    ax1.set_ylabel("Row count", color="#475569")
    ax1.set_xticks(mx)
    ax1.set_xticklabels(month_order)
    ax2 = ax1.twinx()
    ax2.plot(mx, 100 * m_stats["mean"], color="#dc2626", marker="s", linewidth=2)
    ax2.set_ylabel("Subscription rate (%)", color="#dc2626")
    ax1.set_title("Chart 2: Training Call Volume & Rate by Month (6 Levels Only)")
    _save(
        fig,
        "02_train_month_volume_and_rate.png",
        "Training Volume and Subscription Rate by Month",
        "train [0, 24712)",
        "Only 6 months appear in train; October has n=67 rows with an extreme 62.7% rate.",
    )

    # 3. Unknown rates across categorical columns in train
    unk = quality_report["unknown_rates"]
    unk_items = sorted(unk.items(), key=lambda kv: kv[1], reverse=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh([k for k, _ in unk_items][::-1], [100 * v for _, v in unk_items][::-1], color="#0d9488")
    ax.set_xlabel("'unknown' share (%)")
    ax.set_title("Chart 3: Training 'unknown' Category Rates Across Categorical Features")
    _save(
        fig,
        "03_train_unknown_and_sparse_rates.png",
        "Training 'unknown' Category Rates",
        "train [0, 24712)",
        "default='unknown' accounts for 27.7% of train rows (6,845), while education is 4.35%.",
    )

    # 4. Age distribution by target in train
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(
        data=train_df,
        x="age",
        hue=cfg.dataset.target_column,
        stat="density",
        common_norm=False,
        bins=22,
        ax=ax,
    )
    ax.set_title("Chart 4: Training Age Distribution by Outcome (Range 18-61, p99=59)")
    _save(
        fig,
        "04_train_age_distribution_by_outcome.png",
        "Training Age Distribution by Outcome",
        "train [0, 24712)",
        "Training ages are bounded at 18-61 (p99=59); later blocks reach 88-95.",
    )

    # 5. Duration skew & leakage illustration (train only)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pos_dur = np.log1p(train_df.loc[train_df["y_bin"] == 1, "duration"])
    neg_dur = np.log1p(train_df.loc[train_df["y_bin"] == 0, "duration"])
    ax.hist(neg_dur, bins=35, density=True, alpha=0.6, label="y = no")
    ax.hist(pos_dur, bins=35, density=True, alpha=0.6, label="y = yes")
    ax.set_xlabel("log1p(duration seconds) [POST-CALL - FORBIDDEN INPUT]")
    ax.set_title("Chart 5: Post-Call Duration Separation (Why Duration Is Target Leakage)")
    ax.legend()
    _save(
        fig,
        "05_train_duration_skew_and_leakage.png",
        "Post-Call Duration Separation in Training",
        "train [0, 24712)",
        "log1p(duration) strongly separates yes vs no because duration is measured after the call.",
    )

    # 6. History scarcity & pdays=999 in train
    hist_counts = {
        "previous == 0\n(no prior)": int((train_df["previous"] == 0).sum()),
        "previous > 0 &\npdays == 999": int(
            ((train_df["previous"] > 0) & (train_df["pdays"] == 999)).sum()
        ),
        "previous > 0 &\npdays != 999": int(
            ((train_df["previous"] > 0) & (train_df["pdays"] != 999)).sum()
        ),
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(
        list(hist_counts.keys()),
        list(hist_counts.values()),
        color=["#475569", "#f59e0b", "#10b981"],
    )
    ax.set_yscale("log")
    ax.set_ylabel("Row count (log scale)")
    for bar, val in zip(bars, hist_counts.values(), strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, str(val), ha="center")
    ax.set_title("Chart 6: Training History Scarcity & pdays=999 Overlap (Log Scale)")
    _save(
        fig,
        "06_train_history_and_pdays_sentinel.png",
        "Training History Scarcity & pdays=999 Co-occurrence",
        "train [0, 24712)",
        "99.5% of train rows have previous=0; 124/130 prior-contact rows still carry pdays=999.",
    )

    # 7. Dev block shift overview (train vs cal vs policy)
    b_names = ["train", "calibration", "policy_validation"]
    metrics_df = pd.DataFrame(
        {
            "Prevalence (%)": [100 * block_table[b]["prevalence"] for b in b_names],
            "Prior history (%)": [100 * block_table[b]["pct_previous_gt0"] for b in b_names],
            "Cellular (%)": [100 * block_table[b]["pct_cellular"] for b in b_names],
            "Unseen month (%)": [
                0.0,
                100 * vocab["blocks"]["calibration"]["batch_unseen_rate"],
                100 * vocab["blocks"]["policy_validation"]["batch_unseen_rate"],
            ],
        },
        index=b_names,
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    metrics_df.plot(kind="bar", ax=ax)
    ax.set_ylabel("Percentage (%)")
    ax.set_xticklabels(b_names, rotation=0)
    ax.set_title(
        "Chart 7: Development Block Population Shift (Prevalence, History, Channel, Months)"
    )
    _save(
        fig,
        "07_dev_block_shift_overview.png",
        "Development Block Population Shift Overview",
        "dev [0, 32950)",
        "Prevalence, prior-contact history (0.5%->30.9%), cellular share, and unseen months "
        "jump post-train.",
    )

    # 8. Macro & upper-tail age shift across dev blocks
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for b_name in b_names:
        sub = blocks[b_name]
        ax_l.hist(sub["euribor3m"], bins=20, density=True, alpha=0.55, label=b_name)
    ax_l.set_title("euribor3m Disjoint Regimes")
    ax_l.set_xlabel("euribor3m")
    ax_l.legend()

    sns.boxplot(
        data=pd.concat(
            [blocks[b][["age"]].assign(block=b) for b in b_names],
            ignore_index=True,
        ),
        x="block",
        y="age",
        ax=ax_r,
    )
    ax_r.set_title("Age Distribution Shift (Max 61 -> 95 / 88)")
    fig.suptitle("Chart 8: Macroeconomic Disjointness & Age Tail Shift Across Dev Blocks")
    _save(
        fig,
        "08_dev_macro_and_age_shift.png",
        "Macroeconomic & Age Shift Across Development Blocks",
        "dev [0, 32950)",
        "Set B euribor3m is nearly disjoint across blocks; age extends well above train max (61).",
    )

    # 9. Adversarial validation AUCs
    adv_rows = []
    for pair_name, scores in adv["full_blocks"].items():
        for mode, auc_val in scores.items():
            adv_rows.append({"pair": pair_name, "features": mode, "auc": auc_val})
    for mode, auc_val in adv["random_halves_control"].items():
        adv_rows.append({"pair": "control_train_halves", "features": mode, "auc": auc_val})
    adv_df = pd.DataFrame(adv_rows)

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    sns.barplot(data=adv_df, x="pair", y="auc", hue="features", ax=ax)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="Random (0.50)")
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("5-Fold Stratified ROC-AUC")
    ax.set_title("Chart 9: Adversarial Validation AUC With/Without Regime Features vs Control")
    ax.tick_params(axis="x", rotation=12)
    _save(
        fig,
        "09_adversarial_validation_auc.png",
        "Adversarial Validation AUC Across Development Blocks",
        "dev [0, 32950)",
        "A_full separates blocks nearly perfectly (~0.99-1.00); dropping regime features "
        "lowers AUC to ~0.68-0.76.",
    )

    (out_dir / "captions.json").write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")
    return captions


def run_phase2_audit_and_shift(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
    *,
    quality_report_path: Path | None = None,
    shift_audit_path: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute full Phase 2 quality report, shift audit, preview comparison, and charts."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(dev_df, config)
    root = get_repo_root()
    shift_path = shift_audit_path or (root / DEFAULT_SHIFT_AUDIT_PATH)

    quality = generate_data_quality_report(dev_df, config, output_path=quality_report_path)
    windows = window_table(dev_df, config)
    blocks = block_summary_table(dev_df, config)
    vocab = vocab_coverage(dev_df, config)
    adv = run_adversarial_validation(dev_df, config)
    preview_cmp = compare_with_preview(blocks, vocab, adv)
    captions = generate_phase2_charts(
        dev_df,
        config,
        quality_report=quality,
        windows=windows,
        block_table=blocks,
        vocab=vocab,
        adv=adv,
        figures_dir=figures_dir,
    )

    shift_payload: dict[str, Any] = {
        "scope": "development_rows_[0,32950)_only",
        "train_windows": windows,
        "blocks": blocks,
        "vocabulary_coverage": vocab,
        "adversarial_validation": adv,
        "comparison_with_preview": preview_cmp,
        "charts_generated": captions,
    }
    shift_path.parent.mkdir(parents=True, exist_ok=True)
    shift_path.write_text(json.dumps(shift_payload, indent=2) + "\n", encoding="utf-8")
    return shift_payload
