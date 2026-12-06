"""Lab B: Customer segmentation, TruncatedSVD ablation, and IsolationForest anomaly warnings."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline

from rankguard._plotting import load_pyplot
from rankguard.config import (
    DEFAULT_ACTIVE_ARTIFACTS_DIR,
    BankMarketingConfig,
    format_repo_path,
    get_repo_root,
    load_bank_marketing_config,
    write_json_lf,
)
from rankguard.evaluate import average_precision, binary_target
from rankguard.features import (
    build_hgb_pipeline,
    build_sparse_pipeline,
    resolve_feature_columns,
)
from rankguard.validation import assert_no_final_test_rows

DEFAULT_ARTIFACTS_DIR = DEFAULT_ACTIVE_ARTIFACTS_DIR
DEFAULT_FIGURES_DIR = Path("reports/figures")

CLUSTER_CUSTOMER_HISTORY_COLS: tuple[str, ...] = (
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "pdays",
    "previous",
    "poutcome",
)


def _build_clustering_preprocessor(cfg: BankMarketingConfig) -> Pipeline:
    """Build Set A customer+history preprocessor excluding contact/month/day_of_week/y/duration."""
    base_pipe = build_sparse_pipeline(
        cfg, estimator=None, variant="A_no_regime", scale_numeric=True
    )
    # Remove final supervised estimator; keep sentinel + unknown_handler + prep
    return Pipeline(base_pipe.steps[:-1])


def _run_clustering(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig,
) -> dict[str, Any]:
    t0, t1 = cfg.splits.partitions.train
    c0, c1 = cfg.splits.partitions.calibration
    p0, p1 = cfg.splits.partitions.policy_validation
    train_df = dev_df.iloc[t0:t1]
    cal_df = dev_df.iloc[c0:c1]
    pol_df = dev_df.iloc[p0:p1]

    # Verify excluded columns are strictly absent from clustering input
    excluded = set(cfg.features.unsupervised_clustering_exclude) | {
        cfg.dataset.target_column,
        cfg.dataset.regression_target_column,
        cfg.dataset.metadata_id_column,
        "campaign",
    }
    assert set(CLUSTER_CUSTOMER_HISTORY_COLS).isdisjoint(excluded)

    X_train_raw = train_df[list(CLUSTER_CUSTOMER_HISTORY_COLS)]
    prep = _build_clustering_preprocessor(cfg)
    X_train = prep.fit_transform(X_train_raw)

    # Report near-constant history features in train
    prev_zero_share = float((pd.to_numeric(train_df["previous"], errors="coerce") == 0).mean())
    pdays_999_share = float((pd.to_numeric(train_df["pdays"], errors="coerce") == 999).mean())

    # Fixed seeded subsample <= 3,000 rows for silhouette computation (y NEVER used)
    n_sample = min(cfg.unsupervised.silhouette_max_sample, len(train_df))
    rng = np.random.default_rng(cfg.project.random_seed)
    sample_idx = np.sort(rng.choice(len(train_df), size=n_sample, replace=False))
    X_sample = X_train[sample_idx]

    k_results: list[dict[str, Any]] = []
    fitted_models: dict[int, MiniBatchKMeans] = {}
    for k in cfg.unsupervised.kmeans_k_range:
        km = MiniBatchKMeans(
            n_clusters=k,
            random_state=cfg.project.random_seed,
            batch_size=1024,
            n_init=5,
        )
        km.fit(X_train)
        sample_labels = km.predict(X_sample)
        sil = float(silhouette_score(X_sample, sample_labels))
        fitted_models[k] = km
        k_results.append(
            {
                "k": k,
                "silhouette_sample": round(sil, 5),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_rows": n_sample,
            }
        )

    best_k_row = max(k_results, key=lambda r: float(r["silhouette_sample"]))
    best_k = int(best_k_row["k"])

    # 3-seed stability on chosen k
    seed_labels: list[np.ndarray[Any, Any]] = []
    seed_sils: list[float] = []
    for seed in cfg.unsupervised.stability_seeds:
        km_s = MiniBatchKMeans(
            n_clusters=best_k,
            random_state=seed,
            batch_size=1024,
            n_init=5,
        ).fit(X_train)
        lbls = km_s.predict(X_sample)
        seed_labels.append(lbls)
        seed_sils.append(round(float(silhouette_score(X_sample, lbls)), 5))

    pairwise_ari: list[float] = []
    for i in range(len(seed_labels)):
        for j in range(i + 1, len(seed_labels)):
            pairwise_ari.append(
                round(float(adjusted_rand_score(seed_labels[i], seed_labels[j])), 4)
            )

    # Clusters frozen -> now inspect development subscription rates post-hoc
    frozen_km = fitted_models[best_k]
    block_cluster_rates: dict[str, list[dict[str, Any]]] = {}
    for b_name, b_df in (
        ("train", train_df),
        ("calibration", cal_df),
        ("policy_validation", pol_df),
    ):
        Xb = prep.transform(b_df[list(CLUSTER_CUSTOMER_HISTORY_COLS)])
        c_ids = frozen_km.predict(Xb)
        yb = binary_target(
            b_df[cfg.dataset.target_column],
            positive_label=cfg.dataset.positive_label,
            negative_label=cfg.dataset.negative_label,
        )
        rows_b: list[dict[str, Any]] = []
        for cid in range(best_k):
            mask = c_ids == cid
            cnt = int(mask.sum())
            pos = int(yb[mask].sum()) if cnt > 0 else 0
            rows_b.append(
                {
                    "cluster": cid,
                    "count": cnt,
                    "share": round(cnt / len(b_df), 4),
                    "positives": pos,
                    "yes_rate": round(pos / cnt, 5) if cnt > 0 else None,
                }
            )
        block_cluster_rates[b_name] = rows_b

    return {
        "features_used": list(CLUSTER_CUSTOMER_HISTORY_COLS),
        "excluded_features": sorted(excluded),
        "near_constant_history_in_train": {
            "previous_eq_0_share": round(prev_zero_share, 6),
            "pdays_eq_999_share": round(pdays_999_share, 6),
            "note": (
                "History features are ~constant in training (99.5% previous==0, "
                "99.98% pdays==999), so segments are driven by age/job/marital/education/default "
                "and one-hot dummy scale dominance; do not interpret as customer personas."
            ),
        },
        "k_sweep": k_results,
        "chosen_k": best_k,
        "y_used_to_choose_k": False,
        "stability_3_seeds": {
            "seeds": list(cfg.unsupervised.stability_seeds),
            "silhouettes": seed_sils,
            "pairwise_ari": pairwise_ari,
            "mean_ari": round(float(np.mean(pairwise_ari)), 4) if pairwise_ari else None,
        },
        "post_freeze_cluster_rates": block_cluster_rates,
    }


def _run_svd_and_ablation(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig,
    *,
    fig_dir: Path,
) -> dict[str, Any]:
    t0, t1 = cfg.splits.partitions.train
    train_df = dev_df.iloc[t0:t1]
    resolved = resolve_feature_columns(cfg, feature_set="set_a", variant="A_no_regime")
    X_train_raw = train_df[list(resolved.input_columns)]
    y_train = binary_target(
        train_df[cfg.dataset.target_column],
        positive_label=cfg.dataset.positive_label,
        negative_label=cfg.dataset.negative_label,
    )

    prep_only = Pipeline(
        build_sparse_pipeline(cfg, estimator=None, variant="A_no_regime").steps[:-1]
    )
    X_sparse = prep_only.fit_transform(X_train_raw)
    n_features = X_sparse.shape[1]
    n_comp = min(20, max(2, n_features - 1))

    svd = TruncatedSVD(n_components=n_comp, random_state=cfg.project.random_seed)
    X_svd = svd.fit_transform(X_sparse)
    cum_var = np.cumsum(svd.explained_variance_ratio_)

    # 2D projection plot (Chart 15) on fixed seeded training sample <= 3000
    n_plot = min(3000, len(train_df))
    rng = np.random.default_rng(cfg.project.random_seed)
    plot_idx = np.sort(rng.choice(len(train_df), size=n_plot, replace=False))
    plt = load_pyplot()
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    neg_mask = y_train[plot_idx] == 0
    pos_mask = y_train[plot_idx] == 1
    ax.scatter(
        X_svd[plot_idx[neg_mask], 0],
        X_svd[plot_idx[neg_mask], 1],
        s=10,
        alpha=0.35,
        label="y = no",
    )
    ax.scatter(
        X_svd[plot_idx[pos_mask], 0],
        X_svd[plot_idx[pos_mask], 1],
        s=18,
        alpha=0.75,
        label="y = yes",
    )
    ax.set_xlabel(f"SVD Component 1 ({svd.explained_variance_ratio_[0] * 100:.1f}% var)")
    ax.set_ylabel(f"SVD Component 2 ({svd.explained_variance_ratio_[1] * 100:.1f}% var)")
    ax.set_title("Chart 15: Lab B TruncatedSVD 2D Projection (Training Sample)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "15_lab_b_svd_2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 1 Supervised ablation on forward folds: Baseline LogReg vs TruncatedSVD(15)+LogReg
    ablation_k = min(15, n_comp)
    ablation_results: dict[str, Any] = {}
    for label, use_svd in (("baseline_logreg", False), (f"svd_{ablation_k}_logreg", True)):
        fold_aps: list[float] = []
        fit_t = 0.0
        pred_t = 0.0
        peak_mb = 0.0
        for fold in cfg.splits.forward_folds:
            ft0, ft1 = fold.train
            fv0, fv1 = fold.val
            base_steps = list(
                build_sparse_pipeline(cfg, estimator=None, variant="A_no_regime").steps[:-1]
            )
            if use_svd:
                base_steps.append(
                    (
                        "svd",
                        TruncatedSVD(n_components=ablation_k, random_state=cfg.project.random_seed),
                    )
                )
            base_steps.append(
                (
                    "model",
                    LogisticRegression(C=0.1, max_iter=500, random_state=cfg.project.random_seed),
                )
            )
            pipe = Pipeline(base_steps)

            tracemalloc.start()
            s0 = time.perf_counter()
            pipe.fit(X_train_raw.iloc[ft0:ft1], y_train[ft0:ft1])
            fit_t += time.perf_counter() - s0
            p0 = time.perf_counter()
            probs = pipe.predict_proba(X_train_raw.iloc[fv0:fv1])[:, 1]
            pred_t += time.perf_counter() - p0
            _, pb = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = max(peak_mb, pb / (1024 * 1024))
            fold_aps.append(average_precision(y_train[fv0:fv1], probs))

        ablation_results[label] = {
            "fold_aps": [round(x, 6) for x in fold_aps],
            "mean_ap": round(float(np.mean(fold_aps)), 6),
            "fit_seconds": round(fit_t, 4),
            "predict_seconds": round(pred_t, 4),
            "peak_memory_mb": round(peak_mb, 3),
        }

    return {
        "n_sparse_features": int(n_features),
        "n_components_fit": int(n_comp),
        "cumulative_explained_variance_2": round(float(cum_var[1]), 4),
        "cumulative_explained_variance_10": round(float(cum_var[min(9, n_comp - 1)]), 4),
        "cumulative_explained_variance_all": round(float(cum_var[-1]), 4),
        "supervised_ablation": ablation_results,
    }


def make_seeded_synthetic_corruptions(
    clean_df: pd.DataFrame,
    *,
    n_corrupt: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Create seeded synthetic defect copies to validate IsolationForest warning rates."""
    rng = np.random.default_rng(seed)
    sample = clean_df.iloc[:n_corrupt].copy().reset_index(drop=True)
    # Inject extreme ages, unseen job/education categories, and unusual prior history
    sample["age"] = rng.integers(88, 118, size=len(sample))
    sample["job"] = "astronaut"
    sample["education"] = "postdoc_unseen"
    sample["pdays"] = rng.integers(1, 20, size=len(sample))
    sample["previous"] = rng.integers(15, 60, size=len(sample))
    sample["poutcome"] = "success"
    return sample


def score_anomalies(
    df: pd.DataFrame,
    detector_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Score inputs with frozen IsolationForest bundle; returns warnings only, never deletes."""
    input_cols: list[str] = list(detector_bundle["input_columns"])
    prep = detector_bundle["preprocessor"]
    iso: IsolationForest = detector_bundle["model"]
    cutoff = float(detector_bundle["threshold"])

    X = df[input_cols]
    X_t = prep.transform(X)
    # Higher anomaly_score = more anomalous (-decision_function)
    raw_normality = np.asarray(iso.score_samples(X_t), dtype=float)
    anomaly_scores = (-raw_normality).tolist()
    anomaly_flags = [bool(s <= cutoff) for s in raw_normality]

    return {
        "rows_scored": int(len(df)),
        "rows_deleted": 0,
        "flagged_count": int(sum(anomaly_flags)),
        "flagged_rate": float(sum(anomaly_flags) / len(df)) if len(df) > 0 else 0.0,
        "anomaly_flags": anomaly_flags,
        "anomaly_scores": [round(float(x), 6) for x in anomaly_scores],
    }


def _run_anomaly_detection(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig,
    *,
    artifacts_dir: Path,
) -> dict[str, Any]:
    t0, t1 = cfg.splits.partitions.train
    c0, c1 = cfg.splits.partitions.calibration
    p0, p1 = cfg.splits.partitions.policy_validation
    train_df = dev_df.iloc[t0:t1]
    cal_df = dev_df.iloc[c0:c1]
    pol_df = dev_df.iloc[p0:p1]

    resolved = resolve_feature_columns(cfg, feature_set="set_a", variant="A_no_regime")
    input_cols = list(resolved.input_columns)
    assert cfg.dataset.target_column not in input_cols
    assert cfg.dataset.regression_target_column not in input_cols

    # Use OrdinalEncoder branch (unknown_value=-1) so unseen categories remain detectable
    # rather than silently zeroed by OneHotEncoder(handle_unknown="ignore").
    prep = Pipeline(build_hgb_pipeline(cfg, estimator=None, variant="A_no_regime").steps[:-1])
    X_train_t = prep.fit_transform(train_df[input_cols])

    iso = IsolationForest(
        n_estimators=cfg.unsupervised.isolation_forest.n_estimators,
        contamination="auto",
        random_state=cfg.project.random_seed,
        n_jobs=min(2, cfg.compute_budget.max_workers),
    ).fit(X_train_t)

    train_normality = np.asarray(iso.score_samples(X_train_t), dtype=float)
    cal_normality = np.asarray(iso.score_samples(prep.transform(cal_df[input_cols])), dtype=float)
    pol_normality = np.asarray(iso.score_samples(prep.transform(pol_df[input_cols])), dtype=float)

    corrupt_df = make_seeded_synthetic_corruptions(
        train_df, n_corrupt=200, seed=cfg.project.random_seed
    )
    corrupt_normality = np.asarray(
        iso.score_samples(prep.transform(corrupt_df[input_cols])), dtype=float
    )

    grid_results: list[dict[str, Any]] = []
    for cont in cfg.unsupervised.isolation_forest.contamination_dev_grid:
        cutoff = float(np.quantile(train_normality, cont))
        grid_results.append(
            {
                "contamination_quantile": cont,
                "score_samples_cutoff": round(cutoff, 6),
                "train_flagged_rate": round(float(np.mean(train_normality <= cutoff)), 4),
                "calibration_flagged_rate": round(float(np.mean(cal_normality <= cutoff)), 4),
                "policy_val_flagged_rate": round(float(np.mean(pol_normality <= cutoff)), 4),
                "synthetic_corrupt_detection_rate": round(
                    float(np.mean(corrupt_normality <= cutoff)), 4
                ),
            }
        )

    # Freeze default 0.02 quantile alert cutoff (non-blocking warning only)
    chosen_cont = 0.02
    chosen_cutoff = float(np.quantile(train_normality, chosen_cont))
    bundle: dict[str, Any] = {
        "input_columns": input_cols,
        "preprocessor": prep,
        "model": iso,
        "contamination_quantile": chosen_cont,
        "threshold": chosen_cutoff,
        "y_or_duration_used": False,
        "action": "warn_only_never_delete_or_block",
    }
    detector_path = artifacts_dir / "anomaly_detector.joblib"
    joblib.dump(bundle, detector_path)

    return {
        "input_columns": input_cols,
        "y_or_duration_used": False,
        "contamination_grid": grid_results,
        "chosen_contamination_quantile": chosen_cont,
        "chosen_score_samples_cutoff": round(chosen_cutoff, 6),
        "artifact_path": format_repo_path(detector_path),
    }


def run_unsupervised_lab(
    dev_df: pd.DataFrame,
    cfg: BankMarketingConfig | None = None,
    *,
    artifacts_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Lab B (clustering, TruncatedSVD ablation, IsolationForest) on development rows only."""
    config = cfg or load_bank_marketing_config()
    assert_no_final_test_rows(dev_df, config)
    root = get_repo_root()
    art_dir = artifacts_dir or (root / DEFAULT_ARTIFACTS_DIR)
    fig_dir = figures_dir or (root / DEFAULT_FIGURES_DIR)
    art_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    clustering = _run_clustering(dev_df, config)
    svd_out = _run_svd_and_ablation(dev_df, config, fig_dir=fig_dir)
    anomaly_out = _run_anomaly_detection(dev_df, config, artifacts_dir=art_dir)

    # Chart 16: Silhouette curve + Anomaly flagged rates across dev blocks & seeded corruptions
    plt = load_pyplot()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ax1.plot(
        [r["k"] for r in clustering["k_sweep"]],
        [r["silhouette_sample"] for r in clustering["k_sweep"]],
        marker="o",
    )
    ax1.axvline(
        clustering["chosen_k"],
        color="#dc2626",
        linestyle="--",
        label=f"Chosen k={clustering['chosen_k']}",
    )
    ax1.set_xlabel("k (MiniBatchKMeans)")
    ax1.set_ylabel("Silhouette Score (3,000-row sample)")
    ax1.set_title("Unsupervised Segmentation (y Never Used)")
    ax1.legend()

    g = anomaly_out["contamination_grid"]
    qs = [str(r["contamination_quantile"]) for r in g]
    x = np.arange(len(qs))
    w = 0.25
    ax2.bar(x - w, [100 * r["train_flagged_rate"] for r in g], width=w, label="Train")
    ax2.bar(x, [100 * r["policy_val_flagged_rate"] for r in g], width=w, label="Policy Val")
    ax2.bar(
        x + w,
        [100 * r["synthetic_corrupt_detection_rate"] for r in g],
        width=w,
        label="Seeded Defects",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(qs)
    ax2.set_xlabel("Training Quantile Cutoff")
    ax2.set_ylabel("Flagged Rate (%)")
    ax2.set_title("IsolationForest Warning Rates (Warn Only)")
    ax2.legend()

    fig.suptitle("Chart 16: Lab B Clustering Silhouette & IsolationForest Warning Rates")
    fig.tight_layout()
    fig.savefig(fig_dir / "16_lab_b_clusters_and_anomalies.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    captions_path = fig_dir / "captions.json"
    captions: list[dict[str, str]] = (
        json.loads(captions_path.read_text(encoding="utf-8")) if captions_path.is_file() else []
    )
    new_items = [
        {
            "file": "15_lab_b_svd_2d.png",
            "title": "Lab B TruncatedSVD 2D Projection",
            "scope": "train [0, 24712) sample",
            "caption": (
                "2D TruncatedSVD projection of sparse Set A inputs shows heavy class overlap."
            ),
        },
        {
            "file": "16_lab_b_clusters_and_anomalies.png",
            "title": "Lab B Silhouette Sweep & IsolationForest Warning Rates",
            "scope": "dev [0, 32950) + seeded synthetic defects",
            "caption": (
                f"MiniBatchKMeans chooses k={clustering['chosen_k']} without y; "
                "IsolationForest flags drift and seeded synthetic defects without deleting rows."
            ),
        },
    ]
    existing = {c["file"] for c in captions}
    for item in new_items:
        if item["file"] not in existing:
            captions.append(item)
    write_json_lf(captions_path, captions)

    return {
        "scope": "development_rows_[0,32950)_only",
        "clustering": clustering,
        "dimensionality_reduction": svd_out,
        "anomaly_detection": anomaly_out,
    }
