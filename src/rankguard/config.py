"""Strict configuration loaders and contract validators for RankGuard."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_BANK_CONFIG_PATH = Path("configs/bank_marketing.yaml")
DEFAULT_POLICY_CONFIG_PATH = Path("configs/policy_default.yaml")
DEFAULT_TRUSTED_BUNDLES_PATH = Path("configs/trusted_bundles.json")


class StrictBaseModel(BaseModel):
    """Base Pydantic model rejecting any unknown keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectConfig(StrictBaseModel):
    """Top-level project metadata."""

    name: str
    blueprint: str
    version: str
    random_seed: int
    python: str


class DatasetConfig(StrictBaseModel):
    """Dataset source, integrity checksum, schema, and sealing paths."""

    name: str
    source_url: str
    outer_archive: str
    inner_archive: str
    member_path: str
    raw_local_path: str
    delimiter: str
    expected_rows: int = Field(gt=0)
    expected_raw_columns: int = Field(gt=0)
    expected_bytes: int = Field(gt=0)
    expected_sha256: str = Field(min_length=64, max_length=64)
    license: str
    doi: str
    target_column: str
    positive_label: str
    negative_label: str
    regression_target_column: str
    metadata_id_column: str
    download_timeout_seconds: int = Field(gt=0)
    download_max_retries: int = Field(ge=1)
    dev_frame_path: str
    sealed_test_path: str


class PartitionsConfig(StrictBaseModel):
    """Half-open `[start, end)` row ranges for canonical temporal partitions."""

    train: tuple[int, int]
    calibration: tuple[int, int]
    policy_validation: tuple[int, int]
    final_test: tuple[int, int]

    @model_validator(mode="after")
    def validate_partition_continuity(self) -> PartitionsConfig:
        """Ensure partitions are non-empty, ordered, contiguous, and start at 0."""
        ordered = [
            ("train", self.train),
            ("calibration", self.calibration),
            ("policy_validation", self.policy_validation),
            ("final_test", self.final_test),
        ]
        for name, (start, end) in ordered:
            if start < 0 or end <= start:
                raise ValueError(f"Partition '{name}' has invalid bounds [{start}, {end}).")
        if self.train[0] != 0:
            raise ValueError(f"Partition 'train' must start at 0, got {self.train[0]}.")
        for (prev_name, (_, prev_end)), (next_name, (next_start, _)) in zip(
            ordered, ordered[1:], strict=False
        ):
            if prev_end != next_start:
                raise ValueError(
                    f"Partition discontinuity between '{prev_name}' end ({prev_end}) "
                    f"and '{next_name}' start ({next_start})."
                )
        return self


class ForwardFoldConfig(StrictBaseModel):
    """Expanding forward-chaining validation fold inside the training partition."""

    name: str
    train: tuple[int, int]
    val: tuple[int, int]

    @model_validator(mode="after")
    def validate_fold_bounds(self) -> ForwardFoldConfig:
        """Ensure forward-fold train precedes val contiguously."""
        t_start, t_end = self.train
        v_start, v_end = self.val
        if t_start != 0 or t_end <= t_start:
            raise ValueError(
                f"Fold '{self.name}' train bounds must start at 0: [{t_start}, {t_end})."
            )
        if v_start != t_end or v_end <= v_start:
            raise ValueError(
                f"Fold '{self.name}' val [{v_start}, {v_end}) must immediately follow "
                f"train end ({t_end})."
            )
        return self


class SplitsConfig(StrictBaseModel):
    """Temporal split configuration."""

    version: str
    preserve_order: Literal[True]
    partitions: PartitionsConfig
    forward_folds: list[ForwardFoldConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_folds_within_train(self) -> SplitsConfig:
        """Ensure all forward folds lie strictly inside the training partition."""
        train_start, train_end = self.partitions.train
        for fold in self.forward_folds:
            if fold.train[0] < train_start or fold.val[1] > train_end:
                raise ValueError(
                    f"Forward fold '{fold.name}' exceeds train partition "
                    f"[{train_start}, {train_end})."
                )
        return self


class SentinelRuleConfig(StrictBaseModel):
    """Sentinel decomposition configuration for a numeric column."""

    sentinel_value: int
    indicator_column: str
    clean_column: str


class NumericImputerConfig(StrictBaseModel):
    """Numeric imputer configuration."""

    strategy: str
    keep_empty_features: bool


class FeatureSetAConfig(StrictBaseModel):
    """Conservative served feature set columns."""

    numeric: list[str]
    categorical: list[str]


class FeatureSetBAdditionsConfig(StrictBaseModel):
    """Ablation-only timing-dependent additions."""

    derived_from_campaign: str
    economic_indicators: list[str]


class VariantConfig(StrictBaseModel):
    """Regime-feature drop configuration."""

    drop: list[str]


class ServedVariantRuleConfig(StrictBaseModel):
    """Pre-registered rule for selecting served regime variant."""

    default: str
    keep_regime_features_only_if: list[str]


class FeaturesConfig(StrictBaseModel):
    """Feature governance, sentinel rules, bounds, and variants."""

    default_served_set: str
    forbidden_columns: list[str]
    strict_extra_fields: bool
    sentinel_rules: dict[str, SentinelRuleConfig]
    numeric_imputer: NumericImputerConfig
    numeric_bounds: dict[str, tuple[float, float]]
    cross_field_warnings: list[str]
    set_a: FeatureSetAConfig
    set_b_additions: FeatureSetBAdditionsConfig
    regime_features: list[str]
    variants: dict[str, VariantConfig]
    served_variant_rule: ServedVariantRuleConfig
    unsupervised_clustering_exclude: list[str]


class TuningBudgetConfig(StrictBaseModel):
    """Bounded hyperparameter search budget."""

    max_shortlisted_candidates: int = Field(gt=0)
    max_configs_per_candidate: int = Field(gt=0)
    max_total_fits: int = Field(gt=0)
    per_fit_timeout_seconds: int = Field(gt=0)
    primary_metric: str
    stability_seeds: list[int] = Field(min_length=1)
    search_spaces: dict[str, dict[str, list[Any]]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_search_spaces_budget(self) -> TuningBudgetConfig:
        """Ensure each candidate search space has <= max_configs_per_candidate configs."""
        for algo, grid in self.search_spaces.items():
            n_combos = 1
            for values in grid.values():
                n_combos *= len(values)
            if n_combos > self.max_configs_per_candidate:
                raise ValueError(
                    f"Search space for '{algo}' has {n_combos} configs, "
                    f"exceeding max_configs_per_candidate={self.max_configs_per_candidate}."
                )
        return self


class ComputeBudgetConfig(StrictBaseModel):
    """CPU/memory and candidate budget bounds."""

    cpu_only: bool
    max_workers: int = Field(ge=1, le=2)
    allow_nested_parallelism: bool
    target_peak_ram_gb: float = Field(gt=0)
    smoke_slice_rows: int = Field(gt=0)
    knn_max_train_rows: int = Field(gt=0)
    knn_max_val_rows: int = Field(gt=0)
    random_forest_max_trees: int = Field(gt=0)
    hgb_max_iter: int = Field(gt=0)
    tuning: TuningBudgetConfig


class SignalGateConfig(StrictBaseModel):
    """Pre-registered Signal Gate G0 configuration."""

    null_method: str
    null_draws: int = Field(gt=0)
    null_seed: int
    verdict_rule: str
    null_sd_preview: float = Field(gt=0)
    tie_margin_in_null_sd: float = Field(gt=0)
    on_no_signal: str


class BootstrapConfig(StrictBaseModel):
    """Moving-block bootstrap configuration."""

    method: str
    block_length: int = Field(gt=0)
    n_resamples: int = Field(gt=0)
    confidence_level: float = Field(gt=0, lt=1)


class AdversarialValidationConfig(StrictBaseModel):
    """Development-only adversarial validation settings."""

    enabled: bool
    cv_folds: int = Field(gt=1)
    blocks: list[str]


class EvaluationConfig(StrictBaseModel):
    """Evaluation tolerances and bootstrap/slice thresholds."""

    parity_tolerance: float = Field(gt=0)
    bootstrap: BootstrapConfig
    slice_weak_evidence_min_rows: int = Field(gt=0)
    slice_weak_evidence_min_positives: int = Field(gt=0)
    adversarial_validation: AdversarialValidationConfig


class ReleaseGatesConfig(StrictBaseModel):
    """Pre-registered release decision gates."""

    go: list[str]
    limited_pilot: list[str]
    no_go: str


class RegressionLabConfig(StrictBaseModel):
    """Lab A duration regression settings."""

    candidates: list[str]
    primary_metric: str
    co_gate: str
    bias_handling_options: list[str]
    clip_negative_to_zero: bool


class IsolationForestConfig(StrictBaseModel):
    """Lab B anomaly detection settings."""

    n_estimators: int = Field(gt=0)
    contamination_dev_grid: list[float]


class UnsupervisedConfig(StrictBaseModel):
    """Lab B clustering and anomaly detection settings."""

    kmeans_k_range: list[int]
    silhouette_max_sample: int = Field(gt=0)
    stability_seeds: list[int]
    isolation_forest: IsolationForestConfig
    note: str


class AlertsConfig(StrictBaseModel):
    """Drift alert thresholds."""

    missing_unknown_delta_pp: float = Field(gt=0)
    missing_unknown_consecutive_batches: int = Field(gt=0)
    missing_unknown_min_valid_rows: int = Field(gt=0)
    psi_threshold: float = Field(gt=0)
    psi_consecutive_batches: int = Field(gt=0)
    near_constant_share_threshold: float = Field(default=0.90, gt=0.5, le=1.0)
    near_constant_jsd_threshold: float = Field(default=0.05, gt=0.0)
    labeled_relative_drop_pct: float = Field(gt=0)
    labeled_min_positives: int = Field(gt=0)


class MonitoringConfig(StrictBaseModel):
    """Three-layer drift monitoring settings."""

    replay_batch_size: int = Field(gt=0)
    psi_num_bins: int = Field(gt=1)
    smoothing_epsilon: float = Field(gt=0)
    reference_window: str = "train_plus_calibration"
    alert_log_path: str = "reports/monitoring_alerts.jsonl"
    natural_drift_replay_blocks: list[str]
    alerts: AlertsConfig


class BundleConfig(StrictBaseModel):
    """Artifact bundle verification settings."""

    verify_runtime_versions: bool
    runtime_packages: list[str]


class HandoverConfig(StrictBaseModel):
    """Handover archive settings."""

    bundle_binaries_in_zip: bool


class BankMarketingConfig(StrictBaseModel):
    """Root configuration schema for `configs/bank_marketing.yaml`."""

    project: ProjectConfig
    dataset: DatasetConfig
    splits: SplitsConfig
    features: FeaturesConfig
    compute_budget: ComputeBudgetConfig
    signal_gate: SignalGateConfig
    evaluation: EvaluationConfig
    release_gates: ReleaseGatesConfig
    regression_lab: RegressionLabConfig
    unsupervised: UnsupervisedConfig
    monitoring: MonitoringConfig
    bundle: BundleConfig
    handover: HandoverConfig

    @model_validator(mode="after")
    def validate_dataset_split_alignment(self) -> BankMarketingConfig:
        """Verify final partition ends exactly at `dataset.expected_rows`."""
        final_end = self.splits.partitions.final_test[1]
        if final_end != self.dataset.expected_rows:
            raise ValueError(
                f"final_test end ({final_end}) != dataset.expected_rows "
                f"({self.dataset.expected_rows})."
            )
        return self


class UnitEconomicsConfig(StrictBaseModel):
    """Unit economics parameters for expected-value selection."""

    value_per_positive: float = Field(gt=0)
    cost_per_selected_call: float = Field(gt=0)


class TieBreakerConfig(StrictBaseModel):
    """Deterministic tie-breaker specification."""

    column: str
    ascending: bool


class SmallBatchRuleConfig(StrictBaseModel):
    """Small-batch capacity formula and warning behaviour."""

    formula: str
    expose_zero_selection_warning: bool


class WorkloadConfig(StrictBaseModel):
    """Handling duration formula and bias settings."""

    fixed_handling_seconds: float = Field(ge=0)
    clip_negative_duration_to_zero: bool
    bias_handling: str


class PolicySpecConfig(StrictBaseModel):
    """Frozen business decision policy specification."""

    version: str
    default_rule: Literal["fixed_threshold", "capacity_only", "expected_value_capped"]
    fixed_threshold_baseline: float = Field(ge=0, le=1)
    capacity_fraction: float = Field(gt=0, le=1)
    reporting_capacities: list[float]
    unit_economics: UnitEconomicsConfig
    ev_breakeven_probability: float = Field(gt=0, lt=1)
    tie_breaker: TieBreakerConfig
    small_batch_rule: SmallBatchRuleConfig
    workload: WorkloadConfig

    @model_validator(mode="after")
    def validate_ev_breakeven(self) -> PolicySpecConfig:
        """Verify EV break-even matches cost / value."""
        expected = (
            self.unit_economics.cost_per_selected_call / self.unit_economics.value_per_positive
        )
        if abs(expected - self.ev_breakeven_probability) > 1e-12:
            raise ValueError(
                f"ev_breakeven_probability ({self.ev_breakeven_probability}) "
                f"must equal cost / value ({expected})."
            )
        return self


class SensitivityGridConfig(StrictBaseModel):
    """Policy sensitivity sweep grid."""

    call_costs: list[float]
    capacities: list[float]


class ServiceLimitsConfig(StrictBaseModel):
    """Serving endpoint payload limits."""

    max_batch_rows: int = Field(gt=0, le=1000)
    capacity_override_range: tuple[float, float]
    allow_capacity_override: bool = False
    max_request_body_bytes: int = Field(default=1048576, gt=0)


class PolicyConfig(StrictBaseModel):
    """Root configuration schema for `configs/policy_default.yaml`."""

    policy: PolicySpecConfig
    sensitivity_grid: SensitivityGridConfig
    service_limits: ServiceLimitsConfig


def get_repo_root(start: Path | None = None) -> Path:
    """Resolve the repository root containing `pyproject.toml` and `configs/`."""
    candidate = (start or Path.cwd()).resolve()
    for path in (candidate, *candidate.parents):
        if (path / "pyproject.toml").is_file() and (path / "configs").is_dir():
            return path
    return Path(__file__).resolve().parents[2]


def get_git_commit_short(
    root: Path | None = None,
    *,
    allow_no_git: bool | None = None,
) -> str:
    """Return short Git HEAD hash, failing loudly unless `RANKGUARD_ALLOW_NO_GIT=1`."""
    resolved = root or get_repo_root()
    allow_fallback = (
        os.environ.get("RANKGUARD_ALLOW_NO_GIT") == "1" if allow_no_git is None else allow_no_git
    )
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=resolved,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
        err_msg = proc.stderr.strip() or f"git rev-parse exited with code {proc.returncode}"
    except OSError as exc:
        err_msg = str(exc)

    rev_file = resolved / "REVISION"
    if rev_file.is_file():
        rev_text = rev_file.read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[0-9a-fA-F]{7,40}", rev_text):
            return rev_text

    prov_file = resolved / "PROVENANCE.md"
    if allow_no_git is None and (resolved / "pyproject.toml").is_file() and prov_file.is_file():
        prov_match = re.search(
            r"\*\*Baseline Commit \(short\)\*\*\s*\|\s*`([0-9a-fA-F]{7,40})`",
            prov_file.read_text(encoding="utf-8"),
        )
        if prov_match:
            return f"{prov_match.group(1)}+unverified"

    if allow_fallback:
        return "uninitialized"
    raise RuntimeError(
        f"Git commit provenance unavailable in '{resolved}': {err_msg}. "
        "Initialize git and commit, or set RANKGUARD_ALLOW_NO_GIT=1 only for non-git sandboxes."
    )


def write_text_lf(path: Path, text: str) -> Path:
    """Write UTF-8 text strictly with Unix LF line endings across all OSes (S-04)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text.replace("\r\n", "\n"))
    return path


def write_json_lf(path: Path, payload: Any, *, indent: int = 2) -> Path:
    """Serialize JSON with trailing newline and strict Unix LF endings (S-04)."""
    return write_text_lf(path, json.dumps(payload, indent=indent) + "\n")


def _load_yaml_dict(path: Path) -> dict[str, object]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at {path}, got {type(raw).__name__}.")
    return raw


def load_bank_marketing_config(path: Path | None = None) -> BankMarketingConfig:
    """Load and strictly validate `configs/bank_marketing.yaml`."""
    resolved = path if path is not None else get_repo_root() / DEFAULT_BANK_CONFIG_PATH
    return BankMarketingConfig.model_validate(_load_yaml_dict(resolved))


def load_policy_config(path: Path | None = None) -> PolicyConfig:
    """Load and strictly validate `configs/policy_default.yaml`."""
    resolved = path if path is not None else get_repo_root() / DEFAULT_POLICY_CONFIG_PATH
    return PolicyConfig.model_validate(_load_yaml_dict(resolved))


def load_configs(
    bank_config_path: Path | None = None,
    policy_config_path: Path | None = None,
) -> tuple[BankMarketingConfig, PolicyConfig]:
    """Load both blueprint and policy configurations."""
    return (
        load_bank_marketing_config(bank_config_path),
        load_policy_config(policy_config_path),
    )


def load_trusted_bundles(path: Path | None = None) -> dict[str, dict[str, str]]:
    """Load committed external trust-root hashes for frozen bundles (S-06)."""
    resolved = path if path is not None else get_repo_root() / DEFAULT_TRUSTED_BUNDLES_PATH
    if not resolved.is_file():
        return {}
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    bundles = raw.get("trusted_bundles", {})
    if not isinstance(bundles, dict):
        raise ValueError(f"Expected 'trusted_bundles' mapping at {resolved}.")
    return {
        str(ver): {str(k): str(v) for k, v in entry.items()}
        for ver, entry in bundles.items()
        if isinstance(entry, dict)
    }


def load_trusted_monitoring_reference(path: Path | None = None) -> dict[str, str]:
    """Load SHA-256 trust pin for `monitoring_reference_stats.json` (P2-2)."""
    resolved = path if path is not None else get_repo_root() / DEFAULT_TRUSTED_BUNDLES_PATH
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing external trust root at {resolved}.")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    entry = raw.get("monitoring_reference_stats")
    if not isinstance(entry, dict):
        raise ValueError(f"Missing 'monitoring_reference_stats' pin in {resolved}.")
    ref_path = str(entry.get("path", "")).strip()
    file_sha = str(entry.get("file_sha256", "")).strip()
    if not ref_path or not re.fullmatch(r"[0-9a-f]{64}", file_sha):
        raise ValueError(
            f"Invalid 'monitoring_reference_stats' pin in {resolved}: "
            "expected path and 64-hex file_sha256."
        )
    return {"path": ref_path, "file_sha256": file_sha}


def format_repo_path(path: Path, root: Path | None = None) -> str:
    """Format `path` as a repo-relative POSIX string when inside `root`, else POSIX."""
    resolved_root = (root or get_repo_root()).resolve()
    resolved_path = path.resolve()
    if resolved_path.is_relative_to(resolved_root):
        return resolved_path.relative_to(resolved_root).as_posix()
    return resolved_path.as_posix()


def resolve_active_bundle(path: Path | None = None) -> str:
    """Resolve the active default bundle version from `configs/trusted_bundles.json` (P0-2)."""
    resolved = path if path is not None else get_repo_root() / DEFAULT_TRUSTED_BUNDLES_PATH
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    bundles = raw.get("trusted_bundles", {})
    active = raw.get("active_bundle")
    if not isinstance(active, str) or not active.strip():
        raise ValueError(f"Missing non-empty 'active_bundle' in {resolved}.")
    if not isinstance(bundles, dict) or active not in bundles:
        raise ValueError(
            f"active_bundle '{active}' not registered in 'trusted_bundles' at {resolved}."
        )
    if isinstance(bundles[active], dict) and bundles[active].get("bundle_role") == "drill_only":
        raise ValueError(
            f"active_bundle '{active}' in {resolved} is marked 'drill_only' and cannot be active."
        )
    return active


ACTIVE_BUNDLE: str = resolve_active_bundle()
DEFAULT_ACTIVE_ARTIFACTS_DIR: Path = Path("artifacts") / ACTIVE_BUNDLE
