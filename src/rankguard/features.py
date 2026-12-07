"""Feature governance, sentinel decomposition, rare grouping, pipelines, and Phase 2 ablations."""

from __future__ import annotations

import csv
import hashlib
import json
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from rankguard.config import (
    BankMarketingConfig,
    get_git_commit_short,
    get_repo_root,
    load_bank_marketing_config,
    write_json_lf,
)
from rankguard.validation import (
    FeatureContractError,
    assert_no_final_test_rows,
    get_set_a_columns,
    get_set_b_columns,
    validate_no_forbidden_columns,
)

LEAKAGE_STAMP = "LEAKAGE DEMO - DO NOT DEPLOY"

EXPERIMENT_CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "git_commit",
    "dataset_hash",
    "split_version",
    "feature_set",
    "preprocessing_config",
    "algorithm",
    "hyperparameters",
    "imbalance_method",
    "seed",
    "fold_scores",
    "mean_score",
    "score_spread",
    "fit_seconds",
    "predict_seconds",
    "peak_memory_mb",
    "warnings",
    "status",
    "artifact_path",
    "decision",
    "provenance",
)

CUSTOMER_COLUMNS: tuple[str, ...] = (
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
)
HISTORY_COLUMNS: tuple[str, ...] = ("pdays", "previous", "poutcome")
SKEWED_NONNEG_COLUMNS: tuple[str, ...] = ("age", "pdays_clean", "previous", "prior_attempts")


class PdaysSentinelTransformer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Decompose `pdays==999` sentinel, optionally derive `prior_attempts`, and guard inputs."""

    def __init__(
        self,
        sentinel_value: int = 999,
        indicator_column: str = "has_prior_contact",
        clean_column: str = "pdays_clean",
        *,
        derive_prior_attempts: bool = False,
        allow_duration_leakage_demo: bool = False,
        forbidden_columns: tuple[str, ...] = ("duration", "y", "record_id", "campaign"),
    ) -> None:
        self.sentinel_value = sentinel_value
        self.indicator_column = indicator_column
        self.clean_column = clean_column
        self.derive_prior_attempts = derive_prior_attempts
        self.allow_duration_leakage_demo = allow_duration_leakage_demo
        self.forbidden_columns = forbidden_columns

    def _validate_columns(self, df: pd.DataFrame) -> None:
        forbidden = set(self.forbidden_columns)
        if self.derive_prior_attempts:
            forbidden.discard("campaign")
        if self.allow_duration_leakage_demo:
            forbidden.discard("duration")
        hits = sorted(set(df.columns) & forbidden)
        if hits:
            raise FeatureContractError(
                f"Forbidden columns present in PdaysSentinelTransformer input: {hits}"
            )

    def fit(self, X: pd.DataFrame, y: Any = None) -> PdaysSentinelTransformer:
        """Validate schema contract without fitting state."""
        self._validate_columns(X)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform `pdays` sentinel and optional `campaign` -> `prior_attempts`."""
        self._validate_columns(X)
        out = X.copy()
        if "pdays" in out.columns:
            pdays_vals = pd.to_numeric(out["pdays"], errors="raise")
            out[self.indicator_column] = (pdays_vals != self.sentinel_value).astype(float)
            out[self.clean_column] = pdays_vals.where(
                pdays_vals != self.sentinel_value, np.nan
            ).astype(float)
            out = out.drop(columns=["pdays"])
        if self.derive_prior_attempts and "campaign" in out.columns:
            camp_vals = pd.to_numeric(out["campaign"], errors="raise")
            out["prior_attempts"] = (camp_vals - 1.0).astype(float)
            out = out.drop(columns=["campaign"])
        return out


class UnknownCategoryHandler(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Toggle between keeping `'unknown'` distinct and converting it to missing."""

    def __init__(
        self,
        categorical_columns: tuple[str, ...],
        strategy: Literal["keep", "impute"] = "keep",
        unknown_token: str = "unknown",
    ) -> None:
        self.categorical_columns = categorical_columns
        self.strategy = strategy
        self.unknown_token = unknown_token

    def fit(self, X: pd.DataFrame, y: Any = None) -> UnknownCategoryHandler:
        """Stateless fit recording active categorical columns."""
        self.active_columns_ = [c for c in self.categorical_columns if c in X.columns]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Leave `'unknown'` unchanged or convert to `np.nan` for downstream imputation."""
        if self.strategy == "keep":
            return X.copy()
        out = X.copy()
        for col in self.active_columns_:
            if col in out.columns:
                vals = out[col]
                is_unk = (vals.astype("string") == self.unknown_token).fillna(False).to_numpy()
                arr = vals.astype(object).to_numpy().copy()
                arr[is_unk] = np.nan
                out[col] = pd.Series(arr, index=out.index, dtype=object)
        return out


class RareCategoryGrouper(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Pool low-frequency categories strictly from training data into `rare_label`."""

    def __init__(
        self,
        categorical_columns: tuple[str, ...],
        min_frequency: int | float = 20,
        rare_label: str = "__rare__",
        keep_unknown_distinct: bool = True,
    ) -> None:
        self.categorical_columns = categorical_columns
        self.min_frequency = min_frequency
        self.rare_label = rare_label
        self.keep_unknown_distinct = keep_unknown_distinct

    def fit(self, X: pd.DataFrame, y: Any = None) -> RareCategoryGrouper:
        """Learn frequent category vocabularies from `X` only."""
        n_rows = len(X)
        threshold = (
            float(self.min_frequency) * n_rows
            if 0 < self.min_frequency < 1
            else float(self.min_frequency)
        )
        self.frequent_categories_: dict[str, set[str]] = {}
        for col in self.categorical_columns:
            if col not in X.columns:
                continue
            counts = X[col].dropna().astype(str).value_counts()
            kept = {str(val) for val, cnt in counts.items() if float(cnt) >= threshold}
            if self.keep_unknown_distinct and "unknown" in counts.index:
                kept.add("unknown")
            self.frequent_categories_[col] = kept
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Map non-frequent and unseen non-null categories to `rare_label`."""
        out = X.copy()
        for col, kept in self.frequent_categories_.items():
            if col not in out.columns:
                continue
            raw = out[col]
            is_missing = raw.isna()
            keep_mask = is_missing | raw.astype("string").isin(kept)
            out[col] = raw.where(keep_mask, self.rare_label)
        return out


class TrainingQuantileClipper(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Clip numeric features to training-only quantile bounds, tolerating all-NaN columns."""

    def __init__(self, lower_quantile: float = 0.0, upper_quantile: float = 0.99) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: np.ndarray[Any, Any] | pd.DataFrame, y: Any = None) -> TrainingQuantileClipper:
        """Compute per-column quantile bounds from training values only."""
        arr = np.asarray(X, dtype=float)
        bounds: list[tuple[float, float] | None] = []
        for idx in range(arr.shape[1]):
            col = arr[:, idx]
            valid = col[np.isfinite(col)]
            if valid.size == 0:
                bounds.append(None)
            else:
                lo = float(np.quantile(valid, self.lower_quantile))
                hi = float(np.quantile(valid, self.upper_quantile))
                bounds.append((lo, hi))
        self.bounds_ = bounds
        return self

    def transform(self, X: np.ndarray[Any, Any] | pd.DataFrame) -> np.ndarray[Any, Any]:
        """Clip array columns using fitted training bounds."""
        arr = np.asarray(X, dtype=float).copy()
        for idx, b in enumerate(self.bounds_):
            if b is None:
                continue
            lo, hi = b
            arr[:, idx] = np.clip(arr[:, idx], lo, hi)
        return arr


class NonNegativeLog1pTransformer(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Apply `log1p` only to specified non-negative skewed numeric column indices."""

    def __init__(self, indices: tuple[int, ...] = ()) -> None:
        self.indices = indices

    def fit(self, X: Any, y: Any = None) -> NonNegativeLog1pTransformer:
        """Stateless fit."""
        return self

    def transform(self, X: np.ndarray[Any, Any] | pd.DataFrame) -> np.ndarray[Any, Any]:
        """Apply `np.log1p` on non-negative indices, preserving NaNs."""
        arr = np.asarray(X, dtype=float).copy()
        for idx in self.indices:
            if idx < arr.shape[1]:
                col = arr[:, idx]
                mask = np.isfinite(col)
                arr[mask, idx] = np.log1p(np.clip(col[mask], 0.0, None))
        return arr


@dataclass(frozen=True)
class ResolvedFeatureColumns:
    """Resolved input and post-sentinel numeric/categorical column names."""

    input_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    derive_prior_attempts: bool


def resolve_feature_columns(
    cfg: BankMarketingConfig,
    *,
    feature_set: Literal["set_a", "set_b"] = "set_a",
    variant: str | None = None,
    drop_family: Literal["none", "history", "customer"] = "none",
    include_duration_leakage_demo: bool = False,
) -> ResolvedFeatureColumns:
    """Resolve input and post-sentinel columns from config without duplicating lists."""
    if feature_set == "set_b":
        chosen_cols = get_set_b_columns(cfg, raw_input=True)
        derive_prior = True
    else:
        chosen_cols = get_set_a_columns(cfg, variant=variant)
        derive_prior = False

    if drop_family == "history":
        chosen_cols = [c for c in chosen_cols if c not in HISTORY_COLUMNS]
    elif drop_family == "customer":
        chosen_cols = [c for c in chosen_cols if c not in CUSTOMER_COLUMNS]

    if include_duration_leakage_demo and "duration" not in chosen_cols:
        chosen_cols = [*chosen_cols, "duration"]

    set_a_num = set(cfg.features.set_a.numeric)
    set_a_cat = set(cfg.features.set_a.categorical)
    macro_cols = set(cfg.features.set_b_additions.economic_indicators)

    post_num: list[str] = []
    post_cat: list[str] = []
    for col in chosen_cols:
        if col == "pdays":
            rule = cfg.features.sentinel_rules["pdays"]
            post_num.extend([rule.indicator_column, rule.clean_column])
        elif col == "campaign":
            post_num.append(cfg.features.set_b_additions.derived_from_campaign)
        elif col in set_a_num or col in macro_cols or col == "duration":
            post_num.append(col)
        elif col in set_a_cat:
            post_cat.append(col)

    return ResolvedFeatureColumns(
        input_columns=tuple(chosen_cols),
        numeric_columns=tuple(post_num),
        categorical_columns=tuple(post_cat),
        derive_prior_attempts=derive_prior,
    )


def _validate_pipeline_inputs(
    columns: Sequence[str],
    cfg: BankMarketingConfig,
    *,
    feature_set: Literal["set_a", "set_b"],
    derive_prior_attempts: bool,
    quarantined_leakage_demo: bool,
) -> None:
    if quarantined_leakage_demo:
        forbidden = (set(cfg.features.forbidden_columns) | {"campaign"}) - {"duration"}
        hits = sorted(set(columns) & forbidden)
        if hits:
            raise FeatureContractError(f"Forbidden columns present in leakage demo: {hits}")
        return

    cols_to_check = list(columns)
    if feature_set == "set_b" and derive_prior_attempts and "campaign" in cols_to_check:
        cols_to_check = [
            cfg.features.set_b_additions.derived_from_campaign if c == "campaign" else c
            for c in cols_to_check
        ]
    validate_no_forbidden_columns(cols_to_check, cfg, feature_set=feature_set)


def _build_numeric_branch(
    numeric_columns: tuple[str, ...],
    *,
    use_log1p: bool,
    clip_upper_quantile: float | None,
    scale_numeric: bool,
) -> Pipeline:
    steps: list[tuple[str, Any]] = []
    if clip_upper_quantile is not None:
        steps.append(("clip", TrainingQuantileClipper(0.0, clip_upper_quantile)))
    if use_log1p:
        log_indices = tuple(
            i for i, col in enumerate(numeric_columns) if col in SKEWED_NONNEG_COLUMNS
        )
        if log_indices:
            steps.append(("log1p", NonNegativeLog1pTransformer(indices=log_indices)))
    # ADR-007: keep_empty_features=True prevents HGB crash on all-NaN fold-1 pdays_clean.
    steps.append(("imputer", SimpleImputer(strategy="median", keep_empty_features=True)))
    if scale_numeric:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def build_sparse_pipeline(
    cfg: BankMarketingConfig,
    estimator: BaseEstimator | None = None,
    *,
    feature_set: Literal["set_a", "set_b"] = "set_a",
    variant: str | None = None,
    drop_family: Literal["none", "history", "customer"] = "none",
    use_log1p: bool = False,
    clip_upper_quantile: float | None = None,
    rare_min_frequency: int | float | None = None,
    unknown_strategy: Literal["keep", "impute"] = "keep",
    scale_numeric: bool = True,
    quarantined_leakage_demo: bool = False,
) -> Pipeline:
    """Build canonical sparse preprocessing + estimator pipeline (LogReg / Tree / RF / KNN)."""
    resolved = resolve_feature_columns(
        cfg,
        feature_set=feature_set,
        variant=variant,
        drop_family=drop_family,
        include_duration_leakage_demo=quarantined_leakage_demo,
    )
    _validate_pipeline_inputs(
        resolved.input_columns,
        cfg,
        feature_set=feature_set,
        derive_prior_attempts=resolved.derive_prior_attempts,
        quarantined_leakage_demo=quarantined_leakage_demo,
    )

    num_pipe = _build_numeric_branch(
        resolved.numeric_columns,
        use_log1p=use_log1p,
        clip_upper_quantile=clip_upper_quantile,
        scale_numeric=scale_numeric,
    )
    cat_steps: list[tuple[str, Any]] = []
    if unknown_strategy == "impute":
        cat_steps.append(("cat_imputer", SimpleImputer(strategy="most_frequent")))
    cat_steps.append(("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True)))
    cat_pipe = Pipeline(cat_steps)

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", num_pipe, list(resolved.numeric_columns)),
    ]
    if resolved.categorical_columns:
        transformers.append(("cat", cat_pipe, list(resolved.categorical_columns)))

    steps: list[tuple[str, Any]] = [
        (
            "sentinel",
            PdaysSentinelTransformer(
                sentinel_value=cfg.features.sentinel_rules["pdays"].sentinel_value,
                indicator_column=cfg.features.sentinel_rules["pdays"].indicator_column,
                clean_column=cfg.features.sentinel_rules["pdays"].clean_column,
                derive_prior_attempts=resolved.derive_prior_attempts,
                allow_duration_leakage_demo=quarantined_leakage_demo,
            ),
        ),
        (
            "unknown_handler",
            UnknownCategoryHandler(resolved.categorical_columns, strategy=unknown_strategy),
        ),
    ]
    if rare_min_frequency is not None and resolved.categorical_columns:
        steps.append(
            (
                "rare_grouper",
                RareCategoryGrouper(
                    resolved.categorical_columns,
                    min_frequency=rare_min_frequency,
                    keep_unknown_distinct=(unknown_strategy == "keep"),
                ),
            )
        )
    steps.append(("prep", ColumnTransformer(transformers=transformers, remainder="drop")))
    model = (
        estimator
        if estimator is not None
        else LogisticRegression(C=0.5, max_iter=500, random_state=cfg.project.random_seed)
    )
    steps.append(("model", model))
    return Pipeline(steps)


def build_hgb_pipeline(
    cfg: BankMarketingConfig,
    estimator: BaseEstimator | None = None,
    *,
    feature_set: Literal["set_a", "set_b"] = "set_a",
    variant: str | None = None,
    drop_family: Literal["none", "history", "customer"] = "none",
    use_log1p: bool = False,
    clip_upper_quantile: float | None = None,
    rare_min_frequency: int | float | None = None,
    unknown_strategy: Literal["keep", "impute"] = "keep",
    quarantined_leakage_demo: bool = False,
) -> Pipeline:
    """Build canonical HistGradientBoosting native-categorical preprocessing pipeline."""
    resolved = resolve_feature_columns(
        cfg,
        feature_set=feature_set,
        variant=variant,
        drop_family=drop_family,
        include_duration_leakage_demo=quarantined_leakage_demo,
    )
    _validate_pipeline_inputs(
        resolved.input_columns,
        cfg,
        feature_set=feature_set,
        derive_prior_attempts=resolved.derive_prior_attempts,
        quarantined_leakage_demo=quarantined_leakage_demo,
    )

    num_pipe = _build_numeric_branch(
        resolved.numeric_columns,
        use_log1p=use_log1p,
        clip_upper_quantile=clip_upper_quantile,
        scale_numeric=False,
    )
    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", num_pipe, list(resolved.numeric_columns)),
    ]
    if resolved.categorical_columns:
        cat_steps: list[tuple[str, Any]] = []
        if unknown_strategy == "impute":
            cat_steps.append(("cat_imputer", SimpleImputer(strategy="most_frequent")))
        cat_steps.append(
            (
                "ord",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
            )
        )
        transformers.append(("cat", Pipeline(cat_steps), list(resolved.categorical_columns)))

    cat_mask: list[bool] | None = (
        [False] * len(resolved.numeric_columns) + [True] * len(resolved.categorical_columns)
        if resolved.categorical_columns
        else None
    )
    hgb_model = (
        estimator
        if estimator is not None
        else HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            categorical_features=cat_mask,
            random_state=cfg.project.random_seed,
        )
    )

    steps: list[tuple[str, Any]] = [
        (
            "sentinel",
            PdaysSentinelTransformer(
                sentinel_value=cfg.features.sentinel_rules["pdays"].sentinel_value,
                indicator_column=cfg.features.sentinel_rules["pdays"].indicator_column,
                clean_column=cfg.features.sentinel_rules["pdays"].clean_column,
                derive_prior_attempts=resolved.derive_prior_attempts,
                allow_duration_leakage_demo=quarantined_leakage_demo,
            ),
        ),
        (
            "unknown_handler",
            UnknownCategoryHandler(resolved.categorical_columns, strategy=unknown_strategy),
        ),
    ]
    if rare_min_frequency is not None and resolved.categorical_columns:
        steps.append(
            (
                "rare_grouper",
                RareCategoryGrouper(
                    resolved.categorical_columns,
                    min_frequency=rare_min_frequency,
                    keep_unknown_distinct=(unknown_strategy == "keep"),
                ),
            )
        )
    steps.append(("prep", ColumnTransformer(transformers=transformers, remainder="drop")))
    steps.append(("model", hgb_model))
    return Pipeline(steps)


def extract_categorical_vocab(
    df: pd.DataFrame,
    categorical_columns: Sequence[str],
) -> dict[str, set[str]]:
    """Extract reference category vocabularies from a training DataFrame."""
    vocab: dict[str, set[str]] = {}
    for col in categorical_columns:
        if col in df.columns:
            vocab[col] = set(df[col].dropna().astype(str).unique().tolist())
    return vocab


def inspect_unseen_categories(
    df: pd.DataFrame,
    reference_vocab: dict[str, set[str]],
) -> tuple[list[list[str]], dict[str, Any]]:
    """Emit non-blocking row-level `unseen_category: col=val` warnings and batch unseen rates."""
    n_rows = len(df)
    row_warnings: list[list[str]] = [[] for _ in range(n_rows)]
    per_column_counts: dict[str, int] = {}
    per_column_levels: dict[str, list[str]] = {}
    rows_with_any_unseen = np.zeros(n_rows, dtype=bool)

    for col, known in reference_vocab.items():
        if col not in df.columns:
            continue
        vals = df[col].astype("string")
        unseen_mask = vals.notna() & (~vals.isin(known))
        unseen_positions = np.flatnonzero(unseen_mask.to_numpy())
        per_column_counts[col] = int(len(unseen_positions))
        if len(unseen_positions) > 0:
            per_column_levels[col] = sorted(
                vals.iloc[unseen_positions].astype(str).unique().tolist()
            )
            rows_with_any_unseen[unseen_positions] = True
            for pos in unseen_positions:
                row_warnings[int(pos)].append(f"unseen_category: {col}={vals.iloc[int(pos)]}")
        else:
            per_column_levels[col] = []

    affected_rows = int(rows_with_any_unseen.sum())
    summary: dict[str, Any] = {
        "rows": n_rows,
        "rows_with_unseen_category": affected_rows,
        "batch_unseen_rate": (affected_rows / n_rows) if n_rows > 0 else 0.0,
        "per_column_unseen_rows": per_column_counts,
        "per_column_unseen_levels": per_column_levels,
    }
    return row_warnings, summary


def inspect_cross_field_warnings(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate the 4 cross-field checks without deleting any rows."""
    prev = pd.to_numeric(df["previous"], errors="coerce")
    pdays = pd.to_numeric(df["pdays"], errors="coerce")
    poutcome = df["poutcome"].astype(str)

    masks: dict[str, tuple[pd.Series, str]] = {
        "previous == 0 and poutcome != 'nonexistent'": (
            (prev == 0) & (poutcome != "nonexistent"),
            "WARNING",
        ),
        "previous > 0 and poutcome == 'nonexistent'": (
            (prev > 0) & (poutcome == "nonexistent"),
            "WARNING",
        ),
        "previous == 0 and pdays != 999": (
            (prev == 0) & (pdays != 999),
            "WARNING",
        ),
        "previous > 0 and pdays == 999": (
            (prev > 0) & (pdays == 999),
            "INFORMATIONAL",
        ),
    }

    rules_summary: dict[str, dict[str, Any]] = {}
    row_warnings: list[list[str]] = [[] for _ in range(len(df))]
    for rule_name, (mask, severity) in masks.items():
        positions = np.flatnonzero(mask.fillna(False).to_numpy())
        count = int(len(positions))
        rules_summary[rule_name] = {
            "count": count,
            "rate": (count / len(df)) if len(df) > 0 else 0.0,
            "severity": severity,
            "action": "warn_only_never_delete",
        }
        tag = f"cross_field_{severity.lower()}: {rule_name}"
        for pos in positions:
            row_warnings[int(pos)].append(tag)

    return {
        "rows_evaluated": len(df),
        "rules": rules_summary,
        "row_warnings": row_warnings,
    }


def _compute_run_id(parts: dict[str, Any]) -> str:
    encoded = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _evaluate_forward_folds(
    train_df: pd.DataFrame,
    cfg: BankMarketingConfig,
    *,
    run_name: str,
    feature_set_label: str,
    input_columns: tuple[str, ...],
    preprocessing_config: dict[str, Any],
    algorithm: str,
    hyperparameters: dict[str, Any],
    pipeline_factory: Any,
    decision: str,
    warnings_note: str = "",
    artifact_path: str = "",
    provenance: str = "live_git",
) -> dict[str, Any]:
    assert_no_final_test_rows(train_df, cfg)
    y_bin = (train_df[cfg.dataset.target_column].astype(str) == cfg.dataset.positive_label).astype(
        int
    )
    X_all = train_df[list(input_columns)]

    fold_aps: list[float] = []
    fold_aucs: list[float] = []
    fit_times: list[float] = []
    pred_times: list[float] = []
    peak_mems: list[float] = []

    for fold in cfg.splits.forward_folds:
        t0, t1 = fold.train
        v0, v1 = fold.val
        X_tr, y_tr = X_all.iloc[t0:t1], y_bin.iloc[t0:t1].to_numpy()
        X_va, y_va = X_all.iloc[v0:v1], y_bin.iloc[v0:v1].to_numpy()

        pipe = pipeline_factory()
        tracemalloc.start()
        start_fit = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_sec = time.perf_counter() - start_fit

        start_pred = time.perf_counter()
        proba = pipe.predict_proba(X_va)[:, 1]
        pred_sec = time.perf_counter() - start_pred
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        fold_aps.append(float(average_precision_score(y_va, proba)))
        fold_aucs.append(float(roc_auc_score(y_va, proba)))
        fit_times.append(fit_sec)
        pred_times.append(pred_sec)
        peak_mems.append(peak_bytes / (1024 * 1024))

    mean_ap = float(np.mean(fold_aps))
    spread_ap = float(np.std(fold_aps))
    run_id = _compute_run_id(
        {
            "dataset_hash": cfg.dataset.expected_sha256,
            "split_version": cfg.splits.version,
            "run_name": run_name,
            "feature_set": feature_set_label,
            "preprocessing": preprocessing_config,
            "algorithm": algorithm,
            "hyperparameters": hyperparameters,
            "seed": cfg.project.random_seed,
        }
    )

    return {
        "run_id": run_id,
        "git_commit": get_git_commit_short(get_repo_root()),
        "dataset_hash": cfg.dataset.expected_sha256,
        "split_version": cfg.splits.version,
        "feature_set": feature_set_label,
        "preprocessing_config": json.dumps(preprocessing_config, sort_keys=True),
        "algorithm": algorithm,
        "hyperparameters": json.dumps(hyperparameters, sort_keys=True),
        "imbalance_method": "none",
        "seed": cfg.project.random_seed,
        "fold_scores": json.dumps([round(x, 6) for x in fold_aps]),
        "mean_score": round(mean_ap, 6),
        "score_spread": round(spread_ap, 6),
        "fit_seconds": round(float(sum(fit_times)), 4),
        "predict_seconds": round(float(sum(pred_times)), 4),
        "peak_memory_mb": round(float(max(peak_mems)), 3),
        "warnings": warnings_note,
        "status": "completed",
        "artifact_path": artifact_path,
        "decision": decision,
        "provenance": provenance,
        "fold_aucs": [round(x, 6) for x in fold_aucs],
    }


def append_experiments_csv(rows: list[dict[str, Any]], csv_path: Path) -> Path:
    """Append or update Phase 2 experiment rows in `reports/experiments.csv`."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, str]] = {}
    ordered_ids: list[str] = []
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rid = row["run_id"]
                existing[rid] = row
                ordered_ids.append(rid)

    for row in rows:
        rid = str(row["run_id"])
        clean_row = {
            col: str(row.get(col, "live_git" if col == "provenance" else ""))
            for col in EXPERIMENT_CSV_COLUMNS
        }
        if not clean_row["provenance"].strip():
            clean_row["provenance"] = "live_git"
        if rid not in existing:
            ordered_ids.append(rid)
        existing[rid] = clean_row

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(EXPERIMENT_CSV_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for rid in ordered_ids:
            existing_row = {
                col: str(existing[rid].get(col, "live_git" if col == "provenance" else ""))
                for col in EXPERIMENT_CSV_COLUMNS
            }
            writer.writerow(existing_row)
    return csv_path


def run_phase2_ablations_and_leakage_demo(
    train_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
    *,
    experiments_csv_path: Path | None = None,
    leakage_report_path: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 2 regime variants, 4 feature ablations, and leakage demo on train folds."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(train_df, config)
    train_end = config.splits.partitions.train[1]
    train_only = train_df.iloc[:train_end].copy()
    root = get_repo_root()
    exp_path = experiments_csv_path or (root / "reports" / "experiments.csv")
    leak_path = leakage_report_path or (root / "reports" / "leakage_demo.json")

    specs: list[dict[str, Any]] = [
        # 3 regime variants (ADR-009) on HGB and LogReg
        {
            "run_name": "p2_regime_A_full_hgb",
            "feature_set": "set_a:A_full",
            "prep": {
                "variant": "A_full",
                "log1p": False,
                "clip": None,
                "rare": None,
                "unknown": "keep",
            },
            "algo": "HistGradientBoostingClassifier",
            "hparams": {
                "max_iter": 100,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
            },
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_full"
            ).input_columns,
            "factory": lambda: build_hgb_pipeline(config, variant="A_full"),
            "decision": "phase2_regime_variant",
        },
        {
            "run_name": "p2_regime_A_no_month_hgb",
            "feature_set": "set_a:A_no_month",
            "prep": {
                "variant": "A_no_month",
                "log1p": False,
                "clip": None,
                "rare": None,
                "unknown": "keep",
            },
            "algo": "HistGradientBoostingClassifier",
            "hparams": {
                "max_iter": 100,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
            },
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_no_month"
            ).input_columns,
            "factory": lambda: build_hgb_pipeline(config, variant="A_no_month"),
            "decision": "phase2_regime_variant",
        },
        {
            "run_name": "p2_regime_A_no_regime_hgb",
            "feature_set": "set_a:A_no_regime",
            "prep": {
                "variant": "A_no_regime",
                "log1p": False,
                "clip": None,
                "rare": None,
                "unknown": "keep",
            },
            "algo": "HistGradientBoostingClassifier",
            "hparams": {
                "max_iter": 100,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
            },
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_no_regime"
            ).input_columns,
            "factory": lambda: build_hgb_pipeline(config, variant="A_no_regime"),
            "decision": "phase2_regime_default_candidate",
        },
        {
            "run_name": "p2_regime_A_full_logreg",
            "feature_set": "set_a:A_full",
            "prep": {
                "variant": "A_full",
                "log1p": False,
                "clip": None,
                "rare": None,
                "unknown": "keep",
            },
            "algo": "LogisticRegression",
            "hparams": {"C": 0.5, "max_iter": 500},
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_full"
            ).input_columns,
            "factory": lambda: build_sparse_pipeline(config, variant="A_full"),
            "decision": "phase2_regime_variant",
        },
        {
            "run_name": "p2_regime_A_no_regime_logreg",
            "feature_set": "set_a:A_no_regime",
            "prep": {
                "variant": "A_no_regime",
                "log1p": False,
                "clip": None,
                "rare": None,
                "unknown": "keep",
            },
            "algo": "LogisticRegression",
            "hparams": {"C": 0.5, "max_iter": 500},
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_no_regime"
            ).input_columns,
            "factory": lambda: build_sparse_pipeline(config, variant="A_no_regime"),
            "decision": "phase2_regime_default_candidate",
        },
        # Ablation 1: log1p on non-negative skewed numerics
        {
            "run_name": "p2_ablation_log1p_logreg",
            "feature_set": "set_a:A_no_regime",
            "prep": {
                "variant": "A_no_regime",
                "log1p": True,
                "clip": None,
                "rare": None,
                "unknown": "keep",
            },
            "algo": "LogisticRegression",
            "hparams": {"C": 0.5, "max_iter": 500},
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_no_regime"
            ).input_columns,
            "factory": lambda: build_sparse_pipeline(config, variant="A_no_regime", use_log1p=True),
            "decision": "phase2_ablation_log1p",
        },
        # Ablation 2: training-only percentile clipping (p99)
        {
            "run_name": "p2_ablation_clip_p99_logreg",
            "feature_set": "set_a:A_no_regime",
            "prep": {
                "variant": "A_no_regime",
                "log1p": False,
                "clip": 0.99,
                "rare": None,
                "unknown": "keep",
            },
            "algo": "LogisticRegression",
            "hparams": {"C": 0.5, "max_iter": 500},
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_no_regime"
            ).input_columns,
            "factory": lambda: build_sparse_pipeline(
                config, variant="A_no_regime", clip_upper_quantile=0.99
            ),
            "decision": "phase2_ablation_clipping",
        },
        # Ablation 3: rare-category grouping + unknown handling
        {
            "run_name": "p2_ablation_rare_group_logreg",
            "feature_set": "set_a:A_no_regime",
            "prep": {
                "variant": "A_no_regime",
                "log1p": False,
                "clip": None,
                "rare": 20,
                "unknown": "keep",
            },
            "algo": "LogisticRegression",
            "hparams": {"C": 0.5, "max_iter": 500},
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_no_regime"
            ).input_columns,
            "factory": lambda: build_sparse_pipeline(
                config, variant="A_no_regime", rare_min_frequency=20
            ),
            "decision": "phase2_ablation_rare_grouping",
        },
        {
            "run_name": "p2_ablation_unknown_impute_logreg",
            "feature_set": "set_a:A_no_regime",
            "prep": {
                "variant": "A_no_regime",
                "log1p": False,
                "clip": None,
                "rare": None,
                "unknown": "impute",
            },
            "algo": "LogisticRegression",
            "hparams": {"C": 0.5, "max_iter": 500},
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_no_regime"
            ).input_columns,
            "factory": lambda: build_sparse_pipeline(
                config, variant="A_no_regime", unknown_strategy="impute"
            ),
            "decision": "phase2_ablation_unknown_impute",
        },
        # Ablation 4: feature-family (no_history, no_customer, Set B)
        {
            "run_name": "p2_ablation_no_history_hgb",
            "feature_set": "set_a:A_no_regime_no_history",
            "prep": {"variant": "A_no_regime", "drop_family": "history"},
            "algo": "HistGradientBoostingClassifier",
            "hparams": {
                "max_iter": 100,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
            },
            "cols": resolve_feature_columns(
                config, variant="A_no_regime", drop_family="history"
            ).input_columns,
            "factory": lambda: build_hgb_pipeline(
                config, variant="A_no_regime", drop_family="history"
            ),
            "decision": "phase2_ablation_family_no_history",
        },
        {
            "run_name": "p2_ablation_no_customer_hgb",
            "feature_set": "set_a:A_no_regime_no_customer",
            "prep": {"variant": "A_no_regime", "drop_family": "customer"},
            "algo": "HistGradientBoostingClassifier",
            "hparams": {
                "max_iter": 100,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
            },
            "cols": resolve_feature_columns(
                config, variant="A_no_regime", drop_family="customer"
            ).input_columns,
            "factory": lambda: build_hgb_pipeline(
                config, variant="A_no_regime", drop_family="customer"
            ),
            "decision": "phase2_ablation_family_no_customer",
        },
        {
            "run_name": "p2_ablation_set_b_hgb",
            "feature_set": "set_b",
            "prep": {"feature_set": "set_b", "prior_attempts": True, "macro": True},
            "algo": "HistGradientBoostingClassifier",
            "hparams": {
                "max_iter": 100,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
            },
            "cols": resolve_feature_columns(config, feature_set="set_b").input_columns,
            "factory": lambda: build_hgb_pipeline(config, feature_set="set_b"),
            "decision": "phase2_ablation_set_b",
        },
        # Quarantined leakage experiment (+duration)
        {
            "run_name": "p2_quarantined_leakage_duration_hgb",
            "feature_set": f"set_a+duration ({LEAKAGE_STAMP})",
            "prep": {"variant": "A_full", "duration_included": True, "stamp": LEAKAGE_STAMP},
            "algo": "HistGradientBoostingClassifier",
            "hparams": {
                "max_iter": 100,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
            },
            "cols": resolve_feature_columns(
                config, feature_set="set_a", variant="A_full", include_duration_leakage_demo=True
            ).input_columns,
            "factory": lambda: build_hgb_pipeline(
                config, variant="A_full", quarantined_leakage_demo=True
            ),
            "decision": LEAKAGE_STAMP,
            "warnings": LEAKAGE_STAMP,
            "artifact_path": str(leak_path.relative_to(root))
            if leak_path.is_relative_to(root)
            else str(leak_path),
        },
    ]

    results: list[dict[str, Any]] = []
    for spec in specs:
        res = _evaluate_forward_folds(
            train_only,
            config,
            run_name=spec["run_name"],
            feature_set_label=spec["feature_set"],
            input_columns=spec["cols"],
            preprocessing_config=spec["prep"],
            algorithm=spec["algo"],
            hyperparameters=spec["hparams"],
            pipeline_factory=spec["factory"],
            decision=spec["decision"],
            warnings_note=spec.get("warnings", ""),
            artifact_path=spec.get("artifact_path", ""),
        )
        res["run_name"] = spec["run_name"]
        results.append(res)

    append_experiments_csv(results, exp_path)

    leak_run = next(r for r in results if r["run_name"] == "p2_quarantined_leakage_duration_hgb")
    clean_run = next(r for r in results if r["run_name"] == "p2_regime_A_full_hgb")
    leak_payload: dict[str, Any] = {
        "banner": LEAKAGE_STAMP,
        "status": LEAKAGE_STAMP,
        "warning": f"{LEAKAGE_STAMP}: includes post-call `duration`, forbidden in production.",
        "folds": "training_forward_folds_only",
        "clean_a_full_hgb": {
            "fold_ap": json.loads(clean_run["fold_scores"]),
            "mean_ap": clean_run["mean_score"],
            "mean_roc_auc": round(float(np.mean(clean_run["fold_aucs"])), 6),
        },
        "leaky_plus_duration_hgb": {
            "banner": LEAKAGE_STAMP,
            "fold_ap": json.loads(leak_run["fold_scores"]),
            "mean_ap": leak_run["mean_score"],
            "mean_roc_auc": round(float(np.mean(leak_run["fold_aucs"])), 6),
        },
        "ap_inflation_ratio": round(
            float(leak_run["mean_score"]) / max(float(clean_run["mean_score"]), 1e-9), 2
        ),
    }
    write_json_lf(leak_path, leak_payload)
    return {
        "experiments_csv": str(exp_path),
        "leakage_demo_json": str(leak_path),
        "runs": results,
        "leakage_demo": leak_payload,
    }
