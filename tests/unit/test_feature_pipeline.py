"""Unit tests for Phase 2 feature governance, pipelines, sentinel, warnings, and parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rankguard.config import get_repo_root, load_bank_marketing_config
from rankguard.data import load_partition
from rankguard.features import (
    LEAKAGE_STAMP,
    PdaysSentinelTransformer,
    RareCategoryGrouper,
    build_hgb_pipeline,
    build_sparse_pipeline,
    extract_categorical_vocab,
    inspect_cross_field_warnings,
    inspect_unseen_categories,
    resolve_feature_columns,
)
from rankguard.validation import FeatureContractError


def _make_synthetic_set_a_df(
    n: int = 80, *, all_sentinel: bool = True, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pdays = np.full(n, 999, dtype=int) if all_sentinel else rng.choice([3, 6, 999], size=n)
    return pd.DataFrame(
        {
            "age": rng.integers(20, 60, size=n),
            "job": rng.choice(["admin.", "blue-collar", "technician", "student"], size=n),
            "marital": rng.choice(["married", "single", "divorced"], size=n),
            "education": rng.choice(["university.degree", "high.school", "unknown"], size=n),
            "default": rng.choice(["no", "unknown"], size=n),
            "housing": rng.choice(["yes", "no", "unknown"], size=n),
            "loan": rng.choice(["no", "yes"], size=n),
            "contact": rng.choice(["telephone", "cellular"], size=n),
            "month": rng.choice(["may", "jun", "jul"], size=n),
            "day_of_week": rng.choice(["mon", "tue", "wed"], size=n),
            "pdays": pdays,
            "previous": np.zeros(n, dtype=int) if all_sentinel else rng.integers(0, 3, size=n),
            "poutcome": np.full(n, "nonexistent", dtype=object),
        }
    )


@pytest.mark.req("FEAT-003")
def test_pdays_sentinel_decomposition() -> None:
    df = pd.DataFrame({"age": [30, 45], "pdays": [999, 7], "previous": [0, 1]})
    out = PdaysSentinelTransformer().fit_transform(df)
    assert "pdays" not in out.columns
    assert out["has_prior_contact"].tolist() == [0.0, 1.0]
    assert np.isnan(out["pdays_clean"].iloc[0])
    assert out["pdays_clean"].iloc[1] == pytest.approx(7.0)


@pytest.mark.req("FEAT-004")
def test_fold1_all_sentinel_column_synthetic() -> None:
    cfg = load_bank_marketing_config()
    X = _make_synthetic_set_a_df(n=120, all_sentinel=True)
    y = np.tile([0, 0, 0, 1], 30)

    lr_pipe = build_sparse_pipeline(cfg, variant="A_full")
    hgb_pipe = build_hgb_pipeline(cfg, variant="A_full")

    lr_pipe.fit(X, y)
    hgb_pipe.fit(X, y)

    p_lr = lr_pipe.predict_proba(X.iloc[:10])[:, 1]
    p_hgb = hgb_pipe.predict_proba(X.iloc[:10])[:, 1]
    assert p_lr.shape == (10,)
    assert p_hgb.shape == (10,)
    assert np.all(np.isfinite(p_lr))
    assert np.all(np.isfinite(p_hgb))


@pytest.mark.req("FEAT-004")
@pytest.mark.needs_data
def test_fold1_all_sentinel_column_real_train_slice() -> None:
    root = get_repo_root()
    cfg = load_bank_marketing_config()
    if not (root / cfg.dataset.dev_frame_path).is_file():
        pytest.skip("Development parquet not present locally.")

    train_df = load_partition("train", cfg)
    t0, t1 = cfg.splits.forward_folds[0].train  # [0, 10000)
    fold1 = train_df.iloc[t0:t1]
    assert bool((fold1["pdays"] == 999).all())

    cols = list(resolve_feature_columns(cfg, variant="A_full").input_columns)
    X1 = fold1[cols]
    y1 = (fold1[cfg.dataset.target_column].astype(str) == cfg.dataset.positive_label).astype(int)

    lr_pipe = build_sparse_pipeline(cfg, variant="A_full")
    hgb_pipe = build_hgb_pipeline(cfg, variant="A_full")
    lr_pipe.fit(X1, y1)
    hgb_pipe.fit(X1, y1)

    assert np.all(np.isfinite(lr_pipe.predict_proba(X1.iloc[:5])[:, 1]))
    assert np.all(np.isfinite(hgb_pipe.predict_proba(X1.iloc[:5])[:, 1]))


@pytest.mark.req("FEAT-008")
def test_cross_field_warnings_never_delete_rows() -> None:
    df = pd.DataFrame(
        {
            "previous": [0, 1, 0, 2, 0],
            "pdays": [999, 999, 5, 999, 999],
            "poutcome": ["failure", "nonexistent", "nonexistent", "failure", "nonexistent"],
        }
    )
    res = inspect_cross_field_warnings(df)
    assert res["rows_evaluated"] == 5
    rules = res["rules"]
    assert rules["previous == 0 and poutcome != 'nonexistent'"]["count"] == 1
    assert rules["previous > 0 and poutcome == 'nonexistent'"]["count"] == 1
    assert rules["previous == 0 and pdays != 999"]["count"] == 1
    assert rules["previous > 0 and pdays == 999"]["count"] == 2
    assert rules["previous > 0 and pdays == 999"]["severity"] == "INFORMATIONAL"
    assert len(res["row_warnings"]) == 5


@pytest.mark.req("FEAT-009")
def test_unseen_category_warnings_and_clean_scoring() -> None:
    cfg = load_bank_marketing_config()
    X_tr = _make_synthetic_set_a_df(n=100, all_sentinel=False)
    y_tr = np.tile([0, 0, 0, 1], 25)
    vocab = extract_categorical_vocab(X_tr, cfg.features.set_a.categorical)

    X_test = X_tr.iloc[:3].copy()
    X_test.loc[X_test.index[0], "job"] = "astronaut"
    X_test.loc[X_test.index[1], "month"] = "apr"

    row_warnings, summary = inspect_unseen_categories(X_test, vocab)
    assert "unseen_category: job=astronaut" in row_warnings[0]
    assert "unseen_category: month=apr" in row_warnings[1]
    assert row_warnings[2] == []
    assert summary["rows_with_unseen_category"] == 2
    assert summary["batch_unseen_rate"] == pytest.approx(2 / 3)

    for pipe in (
        build_sparse_pipeline(cfg, variant="A_full"),
        build_sparse_pipeline(cfg, variant="A_full", unknown_strategy="impute"),
        build_hgb_pipeline(cfg, variant="A_full"),
        build_hgb_pipeline(cfg, variant="A_full", unknown_strategy="impute"),
    ):
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_test)[:, 1]
        assert np.all(np.isfinite(probs))


def test_rare_category_grouper_fold_isolated() -> None:
    X_tr = pd.DataFrame(
        {
            "job": ["admin."] * 5 + ["unknown"] * 3 + ["illiterate"],
            "marital": ["married"] * 8 + ["unknown"],
        }
    )
    grouper = RareCategoryGrouper(
        categorical_columns=("job", "marital"),
        min_frequency=3,
        keep_unknown_distinct=True,
    ).fit(X_tr)
    X_va = pd.DataFrame(
        {
            "job": ["admin.", "illiterate", "astronaut", "unknown"],
            "marital": ["married", "divorced", "unknown", "single"],
        }
    )
    out = grouper.transform(X_va)
    assert out["job"].tolist() == ["admin.", "__rare__", "__rare__", "unknown"]
    assert out["marital"].tolist() == ["married", "__rare__", "unknown", "__rare__"]


@pytest.mark.req("FEAT-005", "SVC-008")
def test_batch_vs_single_row_and_column_order_parity() -> None:
    cfg = load_bank_marketing_config()
    X_tr = _make_synthetic_set_a_df(n=120, all_sentinel=False)
    y_tr = np.tile([0, 0, 0, 1], 30)
    X_eval = _make_synthetic_set_a_df(n=8, all_sentinel=False, seed=99)
    X_reordered = X_eval[list(reversed(X_eval.columns))]

    for pipe in (
        build_sparse_pipeline(cfg, variant="A_no_regime", rare_min_frequency=10),
        build_hgb_pipeline(cfg, variant="A_no_regime", rare_min_frequency=10),
    ):
        pipe.fit(X_tr, y_tr)
        batch_probs = pipe.predict_proba(X_eval)[:, 1]
        reordered_probs = pipe.predict_proba(X_reordered)[:, 1]
        single_probs = np.array(
            [pipe.predict_proba(X_eval.iloc[[i]])[0, 1] for i in range(len(X_eval))]
        )
        assert np.max(np.abs(batch_probs - single_probs)) <= 1e-6
        assert np.max(np.abs(batch_probs - reordered_probs)) <= 1e-6


def test_age_above_training_max_raw_vs_clipped() -> None:
    cfg = load_bank_marketing_config()
    X_tr = _make_synthetic_set_a_df(n=150, all_sentinel=False)
    # Give positive target correlation with age in synthetic train (ages <= 59)
    y_tr = (X_tr["age"] > 42).astype(int).to_numpy()

    lr_raw = build_sparse_pipeline(cfg, variant="A_no_regime", clip_upper_quantile=None).fit(
        X_tr, y_tr
    )
    lr_clip = build_sparse_pipeline(cfg, variant="A_no_regime", clip_upper_quantile=0.95).fit(
        X_tr, y_tr
    )
    hgb_raw = build_hgb_pipeline(cfg, variant="A_no_regime", clip_upper_quantile=None).fit(
        X_tr, y_tr
    )

    probe_60 = X_tr.iloc[[0]].copy()
    probe_60["age"] = 60
    probe_90 = probe_60.copy()
    probe_90["age"] = 90

    # Clipped linear model clamps age=90 identically to age=60 (both above p95)
    assert lr_clip.predict_proba(probe_90)[0, 1] == pytest.approx(
        lr_clip.predict_proba(probe_60)[0, 1], abs=1e-9
    )
    # Unclipped linear model extrapolates above training max
    assert lr_raw.predict_proba(probe_90)[0, 1] > lr_raw.predict_proba(probe_60)[0, 1]
    # Tree-based HGB saturates above training max
    assert hgb_raw.predict_proba(probe_90)[0, 1] == pytest.approx(
        hgb_raw.predict_proba(probe_60)[0, 1], abs=1e-9
    )


@pytest.mark.req("FEAT-006", "FEAT-010")
def test_production_excludes_forbidden_columns_and_leakage_demo_stamped() -> None:
    cfg = load_bank_marketing_config()
    X = _make_synthetic_set_a_df(n=40, all_sentinel=False)

    for bad_col in ("duration", "y", "record_id", "campaign"):
        X_bad = X.copy()
        X_bad[bad_col] = 1
        with pytest.raises(FeatureContractError):
            PdaysSentinelTransformer().fit(X_bad)

    # Quarantined leakage demo explicitly allows duration ONLY when flagged
    pipe_leak = build_hgb_pipeline(cfg, variant="A_full", quarantined_leakage_demo=True)
    X_leak = X.copy()
    X_leak["duration"] = np.linspace(10, 800, len(X_leak))
    y_leak = (X_leak["duration"] > 400).astype(int).to_numpy()
    pipe_leak.fit(X_leak, y_leak)
    assert np.all(np.isfinite(pipe_leak.predict_proba(X_leak)[:, 1]))
    assert LEAKAGE_STAMP == "LEAKAGE DEMO - DO NOT DEPLOY"


@pytest.mark.req("FEAT-007")
def test_regime_variants_from_config() -> None:
    cfg = load_bank_marketing_config()
    a_full = resolve_feature_columns(cfg, variant="A_full")
    a_no_month = resolve_feature_columns(cfg, variant="A_no_month")
    a_no_regime = resolve_feature_columns(cfg, variant="A_no_regime")

    assert len(a_full.categorical_columns) == 10
    assert "month" not in a_no_month.categorical_columns
    assert len(a_no_month.categorical_columns) == 9
    for col in ("month", "day_of_week", "contact"):
        assert col not in a_no_regime.categorical_columns
    assert len(a_no_regime.categorical_columns) == 7


@pytest.mark.req("SVC-009", "SVC-011", "NFR-006")
def test_finalize_bundle_directory_and_load_roundtrip_synthetic(tmp_path: Path) -> None:
    """Fast-CI synthetic coverage of build_feature_schema, build_reference_stats & finalize."""
    import joblib
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import IsolationForest
    from sklearn.frozen import FrozenEstimator
    from sklearn.linear_model import LogisticRegression, Ridge

    from rankguard.config import load_configs, write_json_lf
    from rankguard.policy import write_policy_artifact
    from rankguard.predict import BundleManager, finalize_bundle_directory

    b_cfg, p_cfg = load_configs()
    df = _make_synthetic_set_a_df(60).copy()
    df["record_id"] = np.arange(60, dtype=np.int64)
    df["y"] = np.where(np.arange(60) % 5 == 0, "yes", "no")
    cols = list(resolve_feature_columns(b_cfg, variant="A_no_regime").input_columns)
    X = df[cols]
    y = (df["y"] == "yes").astype(int).to_numpy()

    clf = build_sparse_pipeline(
        b_cfg, estimator=LogisticRegression(max_iter=200), variant="A_no_regime"
    )
    clf.fit(X, y)
    cal = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid").fit(X, y)
    reg = build_sparse_pipeline(b_cfg, estimator=Ridge(alpha=1.0), variant="A_no_regime")
    reg.fit(X, np.linspace(1.0, 5.0, len(X)))
    prep_anom = reg[:-1]
    iso = IsolationForest(n_estimators=10, random_state=42).fit(prep_anom.transform(X))

    b_root = tmp_path / "artifacts"
    b_dir = b_root / "v9.9.9"
    b_dir.mkdir(parents=True)
    joblib.dump(clf, b_dir / "clf_pipeline.joblib")
    joblib.dump(cal, b_dir / "calibrator.joblib")
    joblib.dump(reg, b_dir / "reg_pipeline.joblib")
    joblib.dump(
        {"input_columns": cols, "preprocessor": prep_anom, "model": iso, "threshold": -10.0},
        b_dir / "anomaly_detector.joblib",
    )
    write_json_lf(
        b_dir / "reg_metadata.json",
        {
            "chosen_bias_handling": "none",
            "scale_factor_fit_on_train_residuals": 1.0,
            "duan_smear_factor_fit_on_train": 1.0,
        },
    )
    write_policy_artifact(p_cfg, output_path=b_dir / "policy.json")
    finalize_bundle_directory(
        b_dir,
        model_version="v9.9.9",
        cfg=b_cfg,
        train_df=df,
        policy_cfg=p_cfg,
        signal_report={"status": "synthetic"},
        baseline_metrics={"average_precision": 0.10},
    )

    mgr = BundleManager(
        bundles_root=b_root, bank_cfg=b_cfg, policy_cfg=p_cfg, require_trusted_root=False
    )
    assert mgr.load("v9.9.9"), mgr.status_reason
    assert (b_dir / "checksums.sha256").is_file()
    out = mgr.score_batch(df.iloc[:10][["record_id", *cols]], log_telemetry=False)
    assert out["valid_count"] == 10
