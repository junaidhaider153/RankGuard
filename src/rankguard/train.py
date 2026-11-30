"""Checkpointed forward-fold runner, Phase 3 baselines, capacity/learning curves, and G0 gate."""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import itertools
import json
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from rankguard.config import BankMarketingConfig, get_repo_root, load_bank_marketing_config
from rankguard.evaluate import (
    average_precision,
    binary_target,
    brier_score,
    paired_fold_differences,
    roc_auc,
)
from rankguard.features import (
    EXPERIMENT_CSV_COLUMNS,
    append_experiments_csv,
    build_hgb_pipeline,
    build_sparse_pipeline,
    resolve_feature_columns,
)
from rankguard.signal import null_distribution, select_shortlist, verdict
from rankguard.validation import DEFAULT_SPLIT_MANIFEST_PATH, assert_no_final_test_rows

DEFAULT_EXPERIMENTS_CSV_PATH = Path("reports/experiments.csv")
DEFAULT_PHASE3_REPORT_PATH = Path("reports/phase3_baseline_report.json")
DEFAULT_FIGURES_DIR = Path("reports/figures")

_CODE_HASH_FILES: tuple[str, ...] = (
    "src/rankguard/config.py",
    "src/rankguard/validation.py",
    "src/rankguard/features.py",
    "src/rankguard/evaluate.py",
    "src/rankguard/signal.py",
    "src/rankguard/train.py",
)


@dataclass(frozen=True)
class ExperimentSpec:
    """Specification for a single checkpointed forward-fold experiment."""

    name: str
    feature_set: str
    variant: str
    preprocessing_config: dict[str, Any]
    algorithm: str
    hyperparameters: dict[str, Any]
    pipeline_factory: Callable[[], Any]
    imbalance_method: str = "none"
    comparable: bool = True
    max_train_rows: int | None = None
    max_val_rows: int | None = None
    warnings_note: str = ""
    decision: str = "phase3_baseline"


def compute_code_hash(root: Path | None = None) -> str:
    """Compute SHA-256 over core ML pipeline modules so code edits invalidate checkpoints."""
    repo_root = root or get_repo_root()
    hasher = hashlib.sha256()
    for rel in _CODE_HASH_FILES:
        path = repo_root / rel
        if path.is_file():
            hasher.update(rel.encode("utf-8"))
            hasher.update(path.read_bytes())
    return hasher.hexdigest()[:16]


def compute_config_hash(cfg: BankMarketingConfig) -> str:
    """Compute SHA-256 over validated configuration."""
    encoded = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:16]


def compute_split_hash(cfg: BankMarketingConfig, split_manifest_path: Path | None = None) -> str:
    """Read `manifest_sha256` from `split_manifest.json` or derive from config splits."""
    target = split_manifest_path or (get_repo_root() / DEFAULT_SPLIT_MANIFEST_PATH)
    if target.is_file():
        data = json.loads(target.read_text(encoding="utf-8"))
        sha = data.get("manifest_sha256")
        if isinstance(sha, str) and sha:
            return sha[:16]
    encoded = json.dumps(
        cfg.splits.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def compute_run_id(
    *,
    dataset_hash: str,
    split_hash: str,
    config_hash: str,
    code_hash: str,
    spec: ExperimentSpec,
    seed: int,
) -> str:
    """Compute deterministic 12-char `run_id` from data, split, config, code, and spec."""
    payload = {
        "dataset_hash": dataset_hash,
        "split_hash": split_hash,
        "config_hash": config_hash,
        "code_hash": code_hash,
        "name": spec.name,
        "feature_set": spec.feature_set,
        "variant": spec.variant,
        "preprocessing": spec.preprocessing_config,
        "algorithm": spec.algorithm,
        "hyperparameters": spec.hyperparameters,
        "imbalance_method": spec.imbalance_method,
        "seed": seed,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _load_completed_runs(csv_path: Path) -> dict[str, dict[str, str]]:
    if not csv_path.is_file():
        return {}
    completed: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") == "completed" and row.get("run_id"):
                completed[row["run_id"]] = row
    return completed


def _git_commit_short(root: Path) -> str:
    import subprocess

    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return "uninitialized"


def _fit_with_timeout(
    pipe: Any,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray[Any, np.dtype[np.int64]],
    timeout_seconds: float,
) -> Any:
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(pipe.fit, X_tr, y_tr)
    try:
        fitted = future.result(timeout=timeout_seconds)
        executor.shutdown(wait=True)
        return fitted
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError(f"Model fit exceeded per-fit timeout of {timeout_seconds}s.") from exc
    except Exception:
        executor.shutdown(wait=True)
        raise


def _subsample_tail(
    X: pd.DataFrame,
    y: np.ndarray[Any, np.dtype[np.int64]],
    max_rows: int | None,
) -> tuple[pd.DataFrame, np.ndarray[Any, np.dtype[np.int64]]]:
    if max_rows is None or len(X) <= max_rows:
        return X, y
    # Chronological most-recent window within the fold (no shuffling)
    return X.iloc[-max_rows:], y[-max_rows:]


def run_forward_fold_experiment(
    train_df: pd.DataFrame,
    spec: ExperimentSpec,
    cfg: BankMarketingConfig,
    *,
    experiments_csv_path: Path | None = None,
    timeout_seconds: float | None = None,
    code_hash: str | None = None,
    config_hash: str | None = None,
    split_hash: str | None = None,
    seed_override: int | None = None,
    use_checkpoint: bool = True,
) -> dict[str, Any]:
    """Run one checkpointed forward-fold experiment, logging completed or failed runs."""
    assert_no_final_test_rows(train_df, cfg)
    root = get_repo_root()
    exp_path = experiments_csv_path or (root / DEFAULT_EXPERIMENTS_CSV_PATH)
    c_hash = code_hash or compute_code_hash(root)
    cfg_hash = config_hash or compute_config_hash(cfg)
    sp_hash = split_hash or compute_split_hash(cfg)
    seed = cfg.project.random_seed if seed_override is None else seed_override
    fit_timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else float(cfg.compute_budget.tuning.per_fit_timeout_seconds)
    )

    run_id = compute_run_id(
        dataset_hash=cfg.dataset.expected_sha256,
        split_hash=sp_hash,
        config_hash=cfg_hash,
        code_hash=c_hash,
        spec=spec,
        seed=seed,
    )

    if use_checkpoint:
        completed = _load_completed_runs(exp_path)
        if run_id in completed:
            cached = completed[run_id]
            cached_aps = json.loads(cached["fold_scores"]) if cached["fold_scores"] else []
            return {
                **cached,
                "name": spec.name,
                "comparable": spec.comparable,
                "fold_aps": cached_aps,
                "fold_aucs": None,
                "fold_briers": None,
                "oob_scores_diagnostic": None,
                "mean_ap": float(cached["mean_score"]),
                "mean_auc": None,
                "mean_brier": None,
                "score_spread": float(cached["score_spread"]),
                "fit_seconds": float(cached["fit_seconds"]),
                "predict_seconds": float(cached["predict_seconds"]),
                "peak_memory_mb": float(cached["peak_memory_mb"]),
                "resumed_from_checkpoint": True,
            }

    train_end = cfg.splits.partitions.train[1]
    train_only = train_df.iloc[:train_end]
    resolved = resolve_feature_columns(cfg, variant=spec.variant)
    X_all = train_only[list(resolved.input_columns)]
    y_all = binary_target(
        train_only[cfg.dataset.target_column],
        positive_label=cfg.dataset.positive_label,
        negative_label=cfg.dataset.negative_label,
    )

    fold_aps: list[float] = []
    fold_aucs: list[float | None] = []
    fold_briers: list[float] = []
    fold_oob: list[float] = []
    fit_times: list[float] = []
    pred_times: list[float] = []
    peak_mems: list[float] = []

    status = "completed"
    warnings_list: list[str] = [spec.warnings_note] if spec.warnings_note else []
    decision = spec.decision

    try:
        for fold in cfg.splits.forward_folds:
            t0, t1 = fold.train
            v0, v1 = fold.val
            X_tr, y_tr = _subsample_tail(X_all.iloc[t0:t1], y_all[t0:t1], spec.max_train_rows)
            X_va, y_va = _subsample_tail(X_all.iloc[v0:v1], y_all[v0:v1], spec.max_val_rows)

            pipe = spec.pipeline_factory()
            tracemalloc.start()
            t_start = time.perf_counter()
            fitted = _fit_with_timeout(pipe, X_tr, y_tr, fit_timeout)
            fit_sec = time.perf_counter() - t_start

            p_start = time.perf_counter()
            probs = fitted.predict_proba(X_va)[:, 1]
            pred_sec = time.perf_counter() - p_start
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            fold_aps.append(average_precision(y_va, probs))
            fold_aucs.append(roc_auc(y_va, probs))
            fold_briers.append(brier_score(y_va, probs))
            fit_times.append(fit_sec)
            pred_times.append(pred_sec)
            peak_mems.append(peak_bytes / (1024 * 1024))

            model_step = fitted.named_steps.get("model")
            if hasattr(model_step, "oob_score_"):
                fold_oob.append(float(model_step.oob_score_))
    except Exception as exc:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        status = "failed"
        decision = f"failed: {type(exc).__name__}"
        warnings_list.append(f"{type(exc).__name__}: {exc}")

    mean_ap = float(np.mean(fold_aps)) if fold_aps else None
    spread_ap = float(np.std(fold_aps)) if fold_aps else None
    row_dict: dict[str, Any] = {
        "run_id": run_id,
        "git_commit": _git_commit_short(root),
        "dataset_hash": cfg.dataset.expected_sha256,
        "split_version": cfg.splits.version,
        "feature_set": spec.feature_set,
        "preprocessing_config": json.dumps(
            {**spec.preprocessing_config, "code_hash": c_hash, "config_hash": cfg_hash},
            sort_keys=True,
        ),
        "algorithm": spec.algorithm,
        "hyperparameters": json.dumps(spec.hyperparameters, sort_keys=True),
        "imbalance_method": spec.imbalance_method,
        "seed": seed,
        "fold_scores": json.dumps([round(x, 6) for x in fold_aps]) if fold_aps else "[]",
        "mean_score": round(mean_ap, 6) if mean_ap is not None else "",
        "score_spread": round(spread_ap, 6) if spread_ap is not None else "",
        "fit_seconds": round(float(sum(fit_times)), 4) if fit_times else 0.0,
        "predict_seconds": round(float(sum(pred_times)), 4) if pred_times else 0.0,
        "peak_memory_mb": round(float(max(peak_mems)), 3) if peak_mems else 0.0,
        "warnings": " | ".join(w for w in warnings_list if w),
        "status": status,
        "artifact_path": "",
        "decision": decision,
    }
    clean_row = {col: row_dict[col] for col in EXPERIMENT_CSV_COLUMNS}
    append_experiments_csv([clean_row], exp_path)

    return {
        **clean_row,
        "name": spec.name,
        "comparable": spec.comparable,
        "fold_aps": [round(x, 6) for x in fold_aps],
        "fold_aucs": [round(x, 6) if x is not None else None for x in fold_aucs],
        "fold_briers": [round(x, 6) for x in fold_briers],
        "oob_scores_diagnostic": [round(x, 6) for x in fold_oob] if fold_oob else None,
        "mean_ap": round(mean_ap, 6) if mean_ap is not None else None,
        "mean_auc": (
            round(float(np.mean([a for a in fold_aucs if a is not None])), 6)
            if fold_aucs and all(a is not None for a in fold_aucs)
            else None
        ),
        "mean_brier": round(float(np.mean(fold_briers)), 6) if fold_briers else None,
        "score_spread": round(spread_ap, 6) if spread_ap is not None else None,
        "resumed_from_checkpoint": False,
    }


def _baseline_specs(cfg: BankMarketingConfig, variant: str = "A_no_regime") -> list[ExperimentSpec]:
    seed = cfg.project.random_seed
    n_jobs = min(2, cfg.compute_budget.max_workers)
    rf_trees = min(100, cfg.compute_budget.random_forest_max_trees)
    hgb_iters = min(100, cfg.compute_budget.hgb_max_iter)
    prep = {"variant": variant, "imputer": "median_keep_empty", "unknown": "keep"}

    return [
        ExperimentSpec(
            name=f"DummyClassifier({variant})",
            feature_set=f"set_a:{variant}",
            variant=variant,
            preprocessing_config=prep,
            algorithm="DummyClassifier",
            hyperparameters={"strategy": "prior"},
            pipeline_factory=lambda: build_sparse_pipeline(
                cfg, DummyClassifier(strategy="prior"), variant=variant
            ),
        ),
        ExperimentSpec(
            name=f"LogisticRegression({variant})",
            feature_set=f"set_a:{variant}",
            variant=variant,
            preprocessing_config=prep,
            algorithm="LogisticRegression",
            hyperparameters={"C": 0.5, "max_iter": 500},
            pipeline_factory=lambda: build_sparse_pipeline(
                cfg,
                LogisticRegression(C=0.5, max_iter=500, random_state=seed),
                variant=variant,
            ),
        ),
        ExperimentSpec(
            name=f"DecisionTreeClassifier({variant})",
            feature_set=f"set_a:{variant}",
            variant=variant,
            preprocessing_config=prep,
            algorithm="DecisionTreeClassifier",
            hyperparameters={"max_depth": 5, "min_samples_leaf": 40},
            pipeline_factory=lambda: build_sparse_pipeline(
                cfg,
                DecisionTreeClassifier(max_depth=5, min_samples_leaf=40, random_state=seed),
                variant=variant,
                scale_numeric=False,
            ),
        ),
        ExperimentSpec(
            name=f"RandomForestClassifier({variant})",
            feature_set=f"set_a:{variant}",
            variant=variant,
            preprocessing_config=prep,
            algorithm="RandomForestClassifier",
            hyperparameters={"n_estimators": rf_trees, "max_depth": 8, "min_samples_leaf": 20},
            pipeline_factory=lambda: build_sparse_pipeline(
                cfg,
                RandomForestClassifier(
                    n_estimators=rf_trees,
                    max_depth=8,
                    min_samples_leaf=20,
                    n_jobs=n_jobs,
                    oob_score=True,
                    random_state=seed,
                ),
                variant=variant,
                scale_numeric=False,
            ),
            warnings_note="OOB score recorded as optimistic ordered-data diagnostic only",
        ),
        ExperimentSpec(
            name=f"HistGradientBoostingClassifier({variant})",
            feature_set=f"set_a:{variant}",
            variant=variant,
            preprocessing_config=prep,
            algorithm="HistGradientBoostingClassifier",
            hyperparameters={
                "max_iter": hgb_iters,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
            },
            pipeline_factory=lambda: build_hgb_pipeline(cfg, variant=variant),
        ),
        ExperimentSpec(
            name=f"KNeighborsClassifier({variant}_subsample)",
            feature_set=f"set_a:{variant}_subsample",
            variant=variant,
            preprocessing_config={
                **prep,
                "knn_max_train": cfg.compute_budget.knn_max_train_rows,
                "knn_max_val": cfg.compute_budget.knn_max_val_rows,
            },
            algorithm="KNeighborsClassifier",
            hyperparameters={"n_neighbors": 15, "n_jobs": n_jobs},
            pipeline_factory=lambda: build_sparse_pipeline(
                cfg,
                KNeighborsClassifier(n_neighbors=15, n_jobs=n_jobs),
                variant=variant,
            ),
            comparable=False,
            max_train_rows=cfg.compute_budget.knn_max_train_rows,
            max_val_rows=cfg.compute_budget.knn_max_val_rows,
            warnings_note=(
                f"NON_COMPARABLE: fixed subsample <={cfg.compute_budget.knn_max_train_rows}/"
                f"{cfg.compute_budget.knn_max_val_rows}"
            ),
            decision="non_comparable_knn_subsample",
        ),
    ]


def compute_capacity_and_learning_curves(
    train_df: pd.DataFrame,
    cfg: BankMarketingConfig,
    *,
    variant: str = "A_no_regime",
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute depth/regularisation capacity curves and confounded prefix learning curves."""
    assert_no_final_test_rows(train_df, cfg)
    train_end = cfg.splits.partitions.train[1]
    train_only = train_df.iloc[:train_end]
    resolved = resolve_feature_columns(cfg, variant=variant)
    X_all = train_only[list(resolved.input_columns)]
    y_all = binary_target(
        train_only[cfg.dataset.target_column],
        positive_label=cfg.dataset.positive_label,
        negative_label=cfg.dataset.negative_label,
    )
    seed = cfg.project.random_seed

    # 1. Capacity curve: DecisionTree max_depth & LogisticRegression C across 3 forward folds
    tree_depths = [2, 4, 6, 8, 12, 20]
    tree_curve: list[dict[str, float | int]] = []
    for depth in tree_depths:
        tr_aps, va_aps = [], []
        for fold in cfg.splits.forward_folds:
            t0, t1 = fold.train
            v0, v1 = fold.val
            pipe = build_sparse_pipeline(
                cfg,
                DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=seed),
                variant=variant,
                scale_numeric=False,
            )
            pipe.fit(X_all.iloc[t0:t1], y_all[t0:t1])
            tr_aps.append(
                average_precision(y_all[t0:t1], pipe.predict_proba(X_all.iloc[t0:t1])[:, 1])
            )
            va_aps.append(
                average_precision(y_all[v0:v1], pipe.predict_proba(X_all.iloc[v0:v1])[:, 1])
            )
        tree_curve.append(
            {
                "max_depth": depth,
                "train_mean_ap": round(float(np.mean(tr_aps)), 6),
                "val_mean_ap": round(float(np.mean(va_aps)), 6),
            }
        )

    c_values = [0.01, 0.1, 0.5, 1.0, 5.0, 20.0]
    logreg_curve: list[dict[str, float]] = []
    for c_val in c_values:
        tr_aps, va_aps = [], []
        for fold in cfg.splits.forward_folds:
            t0, t1 = fold.train
            v0, v1 = fold.val
            pipe = build_sparse_pipeline(
                cfg,
                LogisticRegression(C=c_val, max_iter=500, random_state=seed),
                variant=variant,
            )
            pipe.fit(X_all.iloc[t0:t1], y_all[t0:t1])
            tr_aps.append(
                average_precision(y_all[t0:t1], pipe.predict_proba(X_all.iloc[t0:t1])[:, 1])
            )
            va_aps.append(
                average_precision(y_all[v0:v1], pipe.predict_proba(X_all.iloc[v0:v1])[:, 1])
            )
        logreg_curve.append(
            {
                "C": c_val,
                "train_mean_ap": round(float(np.mean(tr_aps)), 6),
                "val_mean_ap": round(float(np.mean(va_aps)), 6),
            }
        )

    # 2. Prefix learning curve on fold_3 validation [19808, 24712)
    v0, v1 = cfg.splits.forward_folds[-1].val
    X_val3, y_val3 = X_all.iloc[v0:v1], y_all[v0:v1]
    prefixes = [5000, 10000, 14904, 19808]
    learning_curve: list[dict[str, Any]] = []
    for end_idx in prefixes:
        X_p, y_p = X_all.iloc[:end_idx], y_all[:end_idx]
        lr = build_sparse_pipeline(
            cfg, LogisticRegression(C=0.5, max_iter=500, random_state=seed), variant=variant
        ).fit(X_p, y_p)
        hgb = build_hgb_pipeline(cfg, variant=variant).fit(X_p, y_p)
        learning_curve.append(
            {
                "prefix_rows": end_idx,
                "prefix_prevalence": round(float(np.mean(y_p)), 6),
                "logreg_val_ap": round(
                    average_precision(y_val3, lr.predict_proba(X_val3)[:, 1]), 6
                ),
                "hgb_val_ap": round(average_precision(y_val3, hgb.predict_proba(X_val3)[:, 1]), 6),
            }
        )

    # Save Charts 10 & 11
    out_dir = figures_dir or (get_repo_root() / DEFAULT_FIGURES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(
        [r["max_depth"] for r in tree_curve],
        [r["train_mean_ap"] for r in tree_curve],
        marker="o",
        label="Train AP",
    )
    ax1.plot(
        [r["max_depth"] for r in tree_curve],
        [r["val_mean_ap"] for r in tree_curve],
        marker="s",
        label="Forward Val AP",
    )
    ax1.set_xlabel("DecisionTree max_depth")
    ax1.set_ylabel("Mean AP")
    ax1.set_title("Tree Depth Capacity Curve")
    ax1.legend()

    ax2.plot(
        [r["C"] for r in logreg_curve],
        [r["train_mean_ap"] for r in logreg_curve],
        marker="o",
        label="Train AP",
    )
    ax2.plot(
        [r["C"] for r in logreg_curve],
        [r["val_mean_ap"] for r in logreg_curve],
        marker="s",
        label="Forward Val AP",
    )
    ax2.set_xscale("log")
    ax2.set_xlabel("LogisticRegression C (log scale)")
    ax2.set_ylabel("Mean AP")
    ax2.set_title("Regularisation Capacity Curve")
    ax2.legend()
    fig.suptitle(f"Chart 10: Capacity Curves ({variant}, 3 Forward Folds)")
    fig.tight_layout()
    fig.savefig(out_dir / "10_capacity_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    px = [r["prefix_rows"] for r in learning_curve]
    ax.plot(px, [r["logreg_val_ap"] for r in learning_curve], marker="o", label="LogReg Val AP")
    ax.plot(px, [r["hgb_val_ap"] for r in learning_curve], marker="s", label="HGB Val AP")
    ax.axhline(float(np.mean(y_val3)), color="gray", linestyle="--", label="Fold-3 Val Prevalence")
    ax.set_xlabel("Chronological Prefix Size (Rows — Confounded with Channel/Month Shift)")
    ax.set_ylabel("Fold-3 Validation AP [19808, 24712)")
    ax.set_title("Chart 11: Prefix Learning Curve (Volume & Regime Confounded)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "11_learning_curve_confounded.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    captions_path = out_dir / "captions.json"
    captions: list[dict[str, str]] = (
        json.loads(captions_path.read_text(encoding="utf-8")) if captions_path.is_file() else []
    )
    new_captions = [
        {
            "file": "10_capacity_curve.png",
            "title": "Model Capacity Curves (Tree Depth & LogReg C)",
            "scope": "train forward folds [0, 24712)",
            "caption": (
                "Train AP rises steeply with tree depth while forward validation AP "
                "remains flat near baseline."
            ),
        },
        {
            "file": "11_learning_curve_confounded.png",
            "title": "Prefix Learning Curve (Confounded Volume & Period)",
            "scope": "train prefixes -> [19808, 24712)",
            "caption": (
                "Prefix length is confounded with channel (0%->88% cellular) and month "
                "shift after row 12,356."
            ),
        },
    ]
    existing_files = {c["file"] for c in captions}
    for item in new_captions:
        if item["file"] not in existing_files:
            captions.append(item)
    captions_path.write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")

    return {
        "variant": variant,
        "tree_depth_curve": tree_curve,
        "logreg_c_curve": logreg_curve,
        "prefix_learning_curve": learning_curve,
        "confounding_caveat": (
            "Chronological prefixes confound training sample size with temporal regime "
            "(telephone-only May-Jun in [0, 10000) vs cellular Jul-Aug after row 12,356)."
        ),
    }


def run_phase3_baselines_and_signal_gate(
    train_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
    *,
    experiments_csv_path: Path | None = None,
    report_path: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Phase 3 baselines, intentional failure, Signal Gate G0, ADR-009, and curves."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(train_df, config)
    root = get_repo_root()
    exp_path = experiments_csv_path or (root / DEFAULT_EXPERIMENTS_CSV_PATH)
    out_report = report_path or (root / DEFAULT_PHASE3_REPORT_PATH)

    train_end = config.splits.partitions.train[1]
    train_only = train_df.iloc[:train_end]
    y_train = binary_target(
        train_only[config.dataset.target_column],
        positive_label=config.dataset.positive_label,
        negative_label=config.dataset.negative_label,
    )

    # 1. Recompute Signal Gate G0 random-score null on the canonical forward folds
    null_rep = null_distribution(
        y_train,
        config.splits.forward_folds,
        draws=config.signal_gate.null_draws,
        seed=config.signal_gate.null_seed,
    )

    # 2. ADR-009 check: A_full vs A_no_regime on HGB and LogReg
    regime_specs = [
        ExperimentSpec(
            name="LogisticRegression(A_full)",
            feature_set="set_a:A_full",
            variant="A_full",
            preprocessing_config={"variant": "A_full", "imputer": "median_keep_empty"},
            algorithm="LogisticRegression",
            hyperparameters={"C": 0.5, "max_iter": 500},
            pipeline_factory=lambda: build_sparse_pipeline(
                config,
                LogisticRegression(C=0.5, max_iter=500, random_state=config.project.random_seed),
                variant="A_full",
            ),
            decision="phase3_adr009_check",
        ),
        ExperimentSpec(
            name="HistGradientBoostingClassifier(A_full)",
            feature_set="set_a:A_full",
            variant="A_full",
            preprocessing_config={"variant": "A_full", "imputer": "median_keep_empty"},
            algorithm="HistGradientBoostingClassifier",
            hyperparameters={"max_iter": 100, "learning_rate": 0.05},
            pipeline_factory=lambda: build_hgb_pipeline(config, variant="A_full"),
            decision="phase3_adr009_check",
        ),
    ]
    regime_runs = {
        s.name: run_forward_fold_experiment(train_only, s, config, experiments_csv_path=exp_path)
        for s in regime_specs
    }

    # 3. 6 required baselines on default served variant (A_no_regime)
    served_variant: Literal["A_no_regime"] = "A_no_regime"
    baseline_results = [
        run_forward_fold_experiment(train_only, spec, config, experiments_csv_path=exp_path)
        for spec in _baseline_specs(config, variant=served_variant)
    ]

    # 4. One intentional failed run (MODEL-002 requirement)
    failed_spec = ExperimentSpec(
        name="IntentionalFailure_InvalidC",
        feature_set=f"set_a:{served_variant}",
        variant=served_variant,
        preprocessing_config={"variant": served_variant, "intentional_failure": True},
        algorithm="LogisticRegression",
        hyperparameters={"C": -1.0},
        pipeline_factory=lambda: build_sparse_pipeline(
            config, LogisticRegression(C=-1.0), variant=served_variant
        ),
        comparable=False,
        warnings_note="Intentional invalid hyperparameter run to verify failure logging",
        decision="intentional_failure_test",
    )
    failed_result = run_forward_fold_experiment(
        train_only,
        failed_spec,
        config,
        experiments_csv_path=exp_path,
        use_checkpoint=False,
    )

    # 5. ADR-009 verification using recomputed null_sd
    lr_no_reg = next(r for r in baseline_results if r["algorithm"] == "LogisticRegression")
    hgb_no_reg = next(
        r for r in baseline_results if r["algorithm"] == "HistGradientBoostingClassifier"
    )
    lr_full = regime_runs["LogisticRegression(A_full)"]
    hgb_full = regime_runs["HistGradientBoostingClassifier(A_full)"]

    lr_pair = paired_fold_differences(lr_full["fold_aps"], lr_no_reg["fold_aps"])
    hgb_pair = paired_fold_differences(hgb_full["fold_aps"], hgb_no_reg["fold_aps"])
    adr009_margin = 2.0 * null_rep.null_sd
    adr009_keep_regime = bool(
        (lr_pair["mean_diff"] > adr009_margin and lr_pair["a_wins"] >= 2)
        or (hgb_pair["mean_diff"] > adr009_margin and hgb_pair["a_wins"] >= 2)
    )

    # 6. Signal Gate G0 verdicts, paired diffs vs Dummy, and <=2 shortlist
    dummy_res = next(r for r in baseline_results if r["algorithm"] == "DummyClassifier")
    best_comp = max(
        (r for r in baseline_results if r["comparable"]),
        key=lambda r: float(r["mean_ap"]),
    )
    comparison_table: list[dict[str, Any]] = []
    for r in baseline_results:
        diff_dummy = paired_fold_differences(r["fold_aps"], dummy_res["fold_aps"])
        diff_best = paired_fold_differences(r["fold_aps"], best_comp["fold_aps"])
        comparison_table.append(
            {
                "name": r["name"],
                "algorithm": r["algorithm"],
                "comparable": r["comparable"],
                "fold_aps": r["fold_aps"],
                "mean_ap": r["mean_ap"],
                "score_spread": r["score_spread"],
                "mean_auc": r["mean_auc"],
                "mean_brier": r["mean_brier"],
                "fit_seconds": r["fit_seconds"],
                "predict_seconds": r["predict_seconds"],
                "peak_memory_mb": r["peak_memory_mb"],
                "oob_scores_diagnostic": r["oob_scores_diagnostic"],
                "g0_verdict": verdict(float(r["mean_ap"]), null_rep),
                "paired_diff_vs_dummy": diff_dummy,
                "paired_diff_vs_best": diff_best,
                "warnings": r["warnings"],
            }
        )

    shortlist = select_shortlist(
        comparison_table,
        null_rep,
        tie_margin_in_null_sd=config.signal_gate.tie_margin_in_null_sd,
        max_shortlist=config.compute_budget.tuning.max_shortlisted_candidates,
    )

    # 7. Capacity and prefix learning curves
    curves = compute_capacity_and_learning_curves(
        train_only, config, variant=served_variant, figures_dir=figures_dir
    )

    report: dict[str, Any] = {
        "scope": "training_forward_folds_only_[0,24712)",
        "served_variant": "A_full" if adr009_keep_regime else "A_no_regime",
        "adr009_regime_check": {
            "two_null_sd_threshold": round(adr009_margin, 6),
            "logreg_A_full_vs_A_no_regime": lr_pair,
            "hgb_A_full_vs_A_no_regime": hgb_pair,
            "keep_regime_features": adr009_keep_regime,
        },
        "signal_gate_g0": {
            "null_draws": null_rep.null_draws,
            "null_seed": null_rep.null_seed,
            "fold_prevalences": [round(x, 6) for x in null_rep.fold_prevalences],
            "null_mean": round(null_rep.null_mean, 6),
            "null_sd": round(null_rep.null_sd, 6),
            "null_p95": round(null_rep.null_p95, 6),
        },
        "baseline_comparison_table": comparison_table,
        "shortlist_decision": shortlist,
        "intentional_failed_run": {
            "run_id": failed_result["run_id"],
            "status": failed_result["status"],
            "warnings": failed_result["warnings"],
        },
        "curves": curves,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_candidate_pipeline(
    cfg: BankMarketingConfig,
    algorithm: str,
    hyperparameters: Mapping[str, Any] | None = None,
    *,
    imbalance_method: Literal["none", "class_weight", "random_oversampler"] = "none",
    variant: str = "A_no_regime",
    seed: int | None = None,
) -> Any:
    """Build a canonical preprocessing + classifier pipeline for Phase 4 tuning/calibration."""
    used_seed = cfg.project.random_seed if seed is None else seed
    params = dict(hyperparameters or {})

    if imbalance_method == "class_weight":
        params["class_weight"] = "balanced"

    if algorithm == "LogisticRegression":
        lr_params: dict[str, Any] = {"C": 0.5, "max_iter": 500, **params}
        estimator: Any = LogisticRegression(**lr_params, random_state=used_seed)
        base_pipe = build_sparse_pipeline(cfg, estimator, variant=variant)
    elif algorithm == "DecisionTreeClassifier":
        dt_params: dict[str, Any] = {"max_depth": 5, "min_samples_leaf": 40, **params}
        estimator = DecisionTreeClassifier(**dt_params, random_state=used_seed)
        base_pipe = build_sparse_pipeline(cfg, estimator, variant=variant, scale_numeric=False)
    elif algorithm == "HistGradientBoostingClassifier":
        hgb_params: dict[str, Any] = {
            "max_iter": 100,
            "learning_rate": 0.05,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 40,
            **params,
        }
        resolved = resolve_feature_columns(cfg, variant=variant)
        cat_mask: list[bool] | None = (
            [False] * len(resolved.numeric_columns) + [True] * len(resolved.categorical_columns)
            if resolved.categorical_columns
            else None
        )
        estimator = HistGradientBoostingClassifier(
            **hgb_params,
            categorical_features=cat_mask,
            random_state=used_seed,
        )
        base_pipe = build_hgb_pipeline(cfg, estimator, variant=variant)
    else:
        raise ValueError(f"Unsupported candidate algorithm '{algorithm}'.")

    if imbalance_method == "random_oversampler":
        prep_steps = list(base_pipe.steps[:-1])
        model_step = base_pipe.steps[-1]
        return ImbPipeline(
            [
                *prep_steps,
                ("oversampler", RandomOverSampler(random_state=used_seed)),
                model_step,
            ]
        )
    return base_pipe


def run_imbalance_comparison(
    train_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
    *,
    candidates: Sequence[str] = ("LogisticRegression", "DecisionTreeClassifier"),
    variant: str = "A_no_regime",
    experiments_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Compare none vs class_weight vs RandomOverSampler inside pipeline on forward folds."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(train_df, config)
    root = get_repo_root()
    exp_path = experiments_csv_path or (root / DEFAULT_EXPERIMENTS_CSV_PATH)
    train_end = config.splits.partitions.train[1]
    train_only = train_df.iloc[:train_end]
    y_all = binary_target(
        train_only[config.dataset.target_column],
        positive_label=config.dataset.positive_label,
        negative_label=config.dataset.negative_label,
    )
    val_prevalences = [
        round(float(np.mean(y_all[f.val[0] : f.val[1]])), 6) for f in config.splits.forward_folds
    ]

    methods: tuple[Literal["none", "class_weight", "random_oversampler"], ...] = (
        "none",
        "class_weight",
        "random_oversampler",
    )
    records: list[dict[str, Any]] = []
    for algo in candidates:
        for method in methods:
            hparams: dict[str, Any] = (
                {"C": 0.5, "max_iter": 500}
                if algo == "LogisticRegression"
                else {"max_depth": 5, "min_samples_leaf": 40}
            )
            if method == "class_weight":
                hparams["class_weight"] = "balanced"
            spec = ExperimentSpec(
                name=f"{algo}({variant},imb={method})",
                feature_set=f"set_a:{variant}",
                variant=variant,
                preprocessing_config={"variant": variant, "imbalance": method},
                algorithm=algo,
                hyperparameters=hparams,
                pipeline_factory=lambda a=algo, h=hparams, m=method: build_candidate_pipeline(  # type: ignore[misc]
                    config, a, h, imbalance_method=m, variant=variant
                ),
                imbalance_method=method,
                warnings_note="Validation fold prevalence untouched (sampler inside pipeline)",
                decision="phase4_imbalance_comparison",
            )
            res = run_forward_fold_experiment(
                train_only, spec, config, experiments_csv_path=exp_path
            )
            records.append(
                {
                    "algorithm": algo,
                    "imbalance_method": method,
                    "fold_aps": res["fold_aps"],
                    "mean_ap": res["mean_ap"],
                    "score_spread": res["score_spread"],
                    "mean_brier": res["mean_brier"],
                    "fit_seconds": res["fit_seconds"],
                    "run_id": res["run_id"],
                }
            )

    return {
        "variant": variant,
        "validation_fold_prevalences_untouched": val_prevalences,
        "total_fits": len(candidates) * len(methods) * len(config.splits.forward_folds),
        "records": records,
    }


def _expand_grid(grid: Mapping[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    if not keys:
        return [{}]
    combos = itertools.product(*(grid[k] for k in keys))
    return [dict(zip(keys, vals, strict=True)) for vals in combos]


def run_bounded_tuning(
    train_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
    *,
    candidates: Sequence[str] = ("LogisticRegression", "DecisionTreeClassifier"),
    variant: str = "A_no_regime",
    experiments_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Run bounded tuning (<=72 fits) from config search spaces + 3-seed stability check."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(train_df, config)
    budget = config.compute_budget.tuning
    if len(candidates) > budget.max_shortlisted_candidates:
        raise ValueError(
            f"Candidate count {len(candidates)} exceeds max_shortlisted_candidates="
            f"{budget.max_shortlisted_candidates}."
        )

    n_folds = len(config.splits.forward_folds)
    candidate_grids: dict[str, list[dict[str, Any]]] = {}
    total_configs = 0
    for algo in candidates:
        if algo not in budget.search_spaces:
            raise ValueError(f"Missing search space in config for candidate '{algo}'.")
        configs = _expand_grid(budget.search_spaces[algo])
        if len(configs) > budget.max_configs_per_candidate:
            raise ValueError(
                f"Candidate '{algo}' has {len(configs)} configs > "
                f"max_configs_per_candidate={budget.max_configs_per_candidate}."
            )
        candidate_grids[algo] = configs
        total_configs += len(configs)

    total_fits = total_configs * n_folds
    if total_fits > budget.max_total_fits:
        raise ValueError(
            f"Planned tuning sweep ({total_fits} fits) exceeds "
            f"max_total_fits={budget.max_total_fits}."
        )

    root = get_repo_root()
    exp_path = experiments_csv_path or (root / DEFAULT_EXPERIMENTS_CSV_PATH)
    train_end = config.splits.partitions.train[1]
    train_only = train_df.iloc[:train_end]
    y_train = binary_target(
        train_only[config.dataset.target_column],
        positive_label=config.dataset.positive_label,
        negative_label=config.dataset.negative_label,
    )
    null_rep = null_distribution(
        y_train,
        config.splits.forward_folds,
        draws=config.signal_gate.null_draws,
        seed=config.signal_gate.null_seed,
    )

    tuning_records: list[dict[str, Any]] = []
    for algo, configs in candidate_grids.items():
        for idx, hp in enumerate(configs):
            imb = "class_weight" if hp.get("class_weight") == "balanced" else "none"
            spec = ExperimentSpec(
                name=f"tune_{algo}_{idx}",
                feature_set=f"set_a:{variant}",
                variant=variant,
                preprocessing_config={"variant": variant, "tuning_idx": idx},
                algorithm=algo,
                hyperparameters=hp,
                pipeline_factory=lambda a=algo, p=hp: build_candidate_pipeline(  # type: ignore[misc]
                    config, a, p, imbalance_method="none", variant=variant
                ),
                imbalance_method=imb,
                decision="phase4_bounded_tuning",
            )
            res = run_forward_fold_experiment(
                train_only, spec, config, experiments_csv_path=exp_path
            )
            tuning_records.append(
                {
                    "name": spec.name,
                    "algorithm": algo,
                    "hyperparameters": hp,
                    "imbalance_method": imb,
                    "fold_aps": res["fold_aps"],
                    "mean_ap": float(res["mean_ap"]),
                    "score_spread": float(res["score_spread"]),
                    "mean_brier": res.get("mean_brier"),
                    "fit_seconds": float(res["fit_seconds"]),
                    "g0_verdict": verdict(float(res["mean_ap"]), null_rep),
                    "run_id": res["run_id"],
                }
            )

    selection = select_shortlist(
        tuning_records,
        null_rep,
        tie_margin_in_null_sd=config.signal_gate.tie_margin_in_null_sd,
        max_shortlist=1,
    )
    winner_name = selection["simplest_tied_candidate"]
    winner = next(r for r in tuning_records if r["name"] == winner_name)

    # Seed-stability check on the selected winner (no seed hunting)
    seed_results: list[dict[str, Any]] = []
    for s in budget.stability_seeds:
        seed_spec = ExperimentSpec(
            name=f"stability_{winner['algorithm']}_seed{s}",
            feature_set=f"set_a:{variant}",
            variant=variant,
            preprocessing_config={"variant": variant, "stability_check": True},
            algorithm=winner["algorithm"],
            hyperparameters=winner["hyperparameters"],
            pipeline_factory=lambda a=winner["algorithm"], p=winner["hyperparameters"], sv=s: (  # type: ignore[misc]
                build_candidate_pipeline(
                    config, a, p, imbalance_method="none", variant=variant, seed=sv
                )
            ),
            imbalance_method=winner["imbalance_method"],
            decision="phase4_seed_stability",
        )
        s_res = run_forward_fold_experiment(
            train_only,
            seed_spec,
            config,
            experiments_csv_path=exp_path,
            seed_override=s,
        )
        seed_results.append(
            {
                "seed": s,
                "fold_aps": s_res["fold_aps"],
                "mean_ap": float(s_res["mean_ap"]),
                "score_spread": float(s_res["score_spread"]),
            }
        )

    seed_means = [r["mean_ap"] for r in seed_results]
    return {
        "variant": variant,
        "total_tuning_fits": total_fits,
        "max_total_fits_budget": budget.max_total_fits,
        "null_sd": round(null_rep.null_sd, 6),
        "null_p95": round(null_rep.null_p95, 6),
        "tuning_records": tuning_records,
        "selection": selection,
        "winner": winner,
        "seed_stability": {
            "seeds": list(budget.stability_seeds),
            "runs": seed_results,
            "mean_across_seeds": round(float(np.mean(seed_means)), 6),
            "sd_across_seeds": round(float(np.std(seed_means)), 6),
        },
    }
