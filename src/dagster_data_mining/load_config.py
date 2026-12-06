# src/config.py
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.toml"


class PathsConfig(BaseModel):
    output_processed_tables: Path

    # Sales-forecasting workstream outputs; the debug directory keeps debug
    # runs separate from the regular outputs (see config.toml).
    sales_forecasting_output_dir: Path
    sales_forecasting_debug_output_dir: Path

    # Data-quality / availability workstream outputs (HTML dashboard + report).
    data_quality_output_dir: Path

    customer_path: Path
    pickup_path: Path
    product_reference_path: Path
    snapshot_path: Path
    product_top_path: Path | None = None

    @field_validator("*", mode="after")
    @classmethod
    def resolve_relative_paths(cls, path: Path | None) -> Path | None:
        return path if path is None or path.is_absolute() else PROJECT_ROOT / path


class ForecastingConfig(BaseModel):
    # Where the per-grain test-prediction Plotly charts are written, relative
    # to a run's output directory; an absolute path replaces it entirely.
    figures_dir: Path = Path("figures")

    max_rows_panel: int
    concept_lookback_days: int

    # Maximum temporal holdout (calendar days) for the train/test evaluation.
    holdout_days: int = Field(gt=0)

    # Days a DDM product may still sell past its expiry date (DLC: none).
    ddm_grace_days: int = Field(ge=0)

    # Rounds between xgboost's training-progress lines; see config.toml.
    log_every_n_rounds: int

    # What the model should produce: "point", "quantile", or "both".
    forecast_mode: Literal["point", "quantile", "both"] = "both"

    # Quantile levels used when forecast_mode is "quantile" or "both".
    # Predictions are emitted as xgboost_p10 / xgboost_p50 / xgboost_p90 ...
    quantiles: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_mode_quantiles(self) -> "ForecastingConfig":
        if self.forecast_mode in ("quantile", "both") and not self.quantiles:
            raise ValueError(
                f"forecast_mode={self.forecast_mode!r} requires a non-empty "
                "quantiles list"
            )
        for q in self.quantiles:
            if not 0 < q < 1:
                raise ValueError(f"quantile {q} must be strictly between 0 and 1")
        return self

    # Products with <= this many days to expiry are flagged "urgent".
    urgent_expiry_days: int = Field(default=3, ge=0)

    # Discount at or above this fraction is flagged a "hot deal".
    hot_deal_threshold: float = Field(default=0.6, ge=0, le=1)

    # Quick sanity-check mode: forces low n_estimators, disables early
    # stopping and quantiles for a fast end-to-end pipeline run.
    quick_mode: bool = False
    quick_n_estimators: int = Field(default=10, gt=0)

    # Each Dagster run writes to output_dir/runs/<run_id>/ so runs never
    # overwrite each other.
    per_run_output_dirs: bool = True

    # Grain labels carry the actual data columns they group on. The plain
    # "main_category" / "product_concept" labels are taxonomy-only grains
    # (all pickup points combined).
    forecast_grains: list[str] = Field(
        default_factory=lambda: [
            "pickup_point",
            "pickup_point_main_category",
            "pickup_point_product_concept",
            "main_category",
            "product_concept",
        ]
    )

    date_columns: list[str]
    pickup_columns: list[str]
    product_columns: list[str]
    quantity_columns: list[str]
    discount_bins: list[float]
    discount_labels: list[str]
    snapshot_columns: list[str]


class XGBoostParametersConfig(BaseModel):
    """XGBoost parameters for the forecasting models.

    ``extra="allow"`` so ANY XGBoost kwarg can be set (TOML or at runtime,
    e.g. from a notebook) and is passed through to ``XGBRegressor``.
    """

    model_config = SettingsConfigDict(extra="allow")

    objective: str
    eval_metric: str
    n_estimators: int = Field(gt=0)
    max_depth: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    subsample: float = Field(gt=0, le=1)
    colsample_bytree: float = Field(gt=0, le=1)
    reg_lambda: float = Field(ge=0)
    min_child_weight: float = Field(default=1.0, ge=0)
    tree_method: str
    enable_categorical: bool
    random_state: int
    n_jobs: int


class GrainConfig(BaseModel):
    """Per-grain run configuration.

    ``xgboost_parameters`` is a full, explicit parameter table per grain — no
    partial overrides — so each grain's table pydantic-validates completely
    and nothing ever runs half-configured. When absent, the grain runs with
    the default [model.xgboost_parameters] table. Grain labels carry the
    actual data columns they group on (validated against the parquet
    schemas): pickup_point_ean_code, pickup_point_product_concept,
    pickup_point_main_category.

    ``per_quantile`` holds per-quantile parameter overrides keyed by quantile
    level, e.g. in TOML::

        [model.per_grain.pickup_point_main_category.per_quantile."0.5"]
        max_depth = 9

    Values are plain dicts so any XGBoost kwarg can be set. They are merged
    over the grain's table when (and only when) building a quantile model for
    that grain; the builder always sets objective / quantile_alpha /
    eval_metric itself afterwards.
    """

    xgboost_parameters: XGBoostParametersConfig | None = None
    per_quantile: dict[float, dict[str, Any]] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    xgboost_parameters: XGBoostParametersConfig

    # Boosting-round patience for early stopping on the holdout; absent means
    # no early stopping.
    early_stopping_rounds: int | None = Field(default=None, gt=0)

    # Keyed by grain label; absent grains run with the default parameters
    # above. Shipped empty: add a table per grain when tuning a taxonomy.
    per_grain: dict[str, GrainConfig] = Field(default_factory=dict)


class FeatureEngineeringConfig(BaseModel):
    feature_lags: list[int]
    rolling_windows: list[int]
    numeric_features: list[str]


class AuditConfig(BaseModel):
    """Thresholds for auditing forecast result validity.

    Each failed check logs a WARNING and is recorded in run_summary.json
    under the "audit" key, so a run's health is visible without reading logs.
    """

    # WAPE above this value is flagged as suspicious (1.0 = 100% error).
    max_wape: float = Field(default=2.0, gt=0)

    # Minimum fraction of holdout actuals that must fall within
    # [min(quantiles), max(quantiles)] when quantiles are configured.
    min_coverage: float = Field(default=0.5, ge=0, le=1)

    # Fraction of prediction rows whose quantile spread is zero (all quantiles
    # identical) beyond which the grain is flagged as degenerate.
    # 0 disables the check.
    max_flat_ratio: float = Field(default=0.0, ge=0, le=1)


class DataQualityConfig(BaseModel):
    """Configurable rules for the data-quality cleaning assets."""

    dedup_strategy: Literal["max_quantity", "first"] = "max_quantity"
    max_reasonable_expiry_days: int = Field(default=365, gt=0)
    max_quantity: int = Field(default=100, gt=0)
    snapshot_agg_quantities: list[str] = Field(
        default_factory=lambda: [
            "quantity_sold",
            "quantity_end_sales",
            "quantity_put_on_sale_start_of_day",
            "origin_quantity",
        ]
    )
    snapshot_agg_prices: list[str] = Field(
        default_factory=lambda: ["new_price", "old_price", "unit_weight"]
    )
    max_unit_quantity: float = Field(default=1000.0, gt=0)
    prefer_snapshot_category: bool = True

    # Optional explicit canonical names for normalized name keys
    # (key = lowercase, accent-folded, non-alphanumeric collapsed to spaces).
    # When empty, the most frequent raw spelling is used as the canonical form.
    name_aliases: dict[str, str] = Field(default_factory=dict)

    # Daily-availability dashboard knobs (data_quality_dashboard asset).
    availability_sellthrough_top_n: int = Field(default=15, gt=0)
    availability_hotspot_top_n: int = Field(default=20, gt=0)
    availability_hotspot_min_product_days: int = Field(default=30, ge=0)
    availability_discount_top_categories: int = Field(default=10, gt=0)


class HyperparameterSearchConfig(BaseModel):
    """Configuration for the overnight hyperparameter search asset."""

    enabled: bool = False
    search_type: Literal["grid", "random"] = "random"
    n_trials: int = Field(default=50, gt=0)
    random_seed: int = 42
    scoring: Literal["wape", "mae", "pinball"] = "wape"
    cv_splits: int = Field(default=3, ge=1)
    holdout_days: int = Field(default=56, gt=0)
    grains: list[str] = Field(default_factory=list)
    modes: list[Literal["point", "quantile"]] = Field(default_factory=lambda: ["point"])
    quantile_levels: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])
    early_stopping_rounds: int | None = Field(default=50, gt=0)
    max_n_estimators: int = Field(default=5000, gt=0)
    params: dict[str, list[Any]] = Field(default_factory=dict)
    # Logging verbosity during the search: log every Nth trial (1 = every
    # trial); per-target/per-grain milestones and new best scores always log.
    log_every_n_trials: int = Field(default=1, ge=1)
    # Additionally log every fold's score and early-stopping best iteration.
    log_fold_details: bool = False
    # Optional run folder whose completed trials (trials.jsonl) should be
    # reused instead of refitted when this run starts (resume after
    # interruption). Empty = start fresh.
    resume_from_dir: str = ""

    @field_validator("quantile_levels")
    @classmethod
    def _quantiles_in_range(cls, v: list[float]) -> list[float]:
        for q in v:
            if not 0 < q < 1:
                raise ValueError(f"quantile {q} must be strictly between 0 and 1")
        return v


class Settings(BaseSettings):
    # Li indiquem quin és el fitxer TOML
    model_config = SettingsConfigDict(toml_file=CONFIG_PATH)

    paths: PathsConfig
    forecasting: ForecastingConfig
    feature_engineering: FeatureEngineeringConfig
    model: ModelConfig
    audit: AuditConfig = Field(default_factory=AuditConfig)
    data_quality: DataQualityConfig = Field(default_factory=DataQualityConfig)
    hyperparameter_search: HyperparameterSearchConfig = Field(
        default_factory=HyperparameterSearchConfig
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Ordre de prioritat: 1. arguments d'inicialització, 2. variables d'entorn, 3. config.toml
        return (
            init_settings,
            env_settings,
            TomlConfigSettingsSource(settings_cls),
        )


settings = Settings()
