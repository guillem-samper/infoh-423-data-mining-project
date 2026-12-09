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

# Canonical model names. Models are handled by name; each name is a forecast
# grain (the label carries the actual data columns it groups on). This is the
# default content of model.available_models / model.models_to_train.
AVAILABLE_MODEL_LABELS = [
    "pickup_point",
    "pickup_point_per_series",
    "pickup_point_main_category",
    "pickup_point_product_concept",
    "main_category",
    "main_category_per_series",
    "product_concept",
]


class PathsConfig(BaseModel):
    output_processed_tables: Path

    # Sales-forecasting workstream outputs; the debug directory keeps debug
    # runs separate from the regular outputs (see config.toml).
    sales_forecasting_output_dir: Path
    sales_forecasting_debug_output_dir: Path

    # Data-quality / availability workstream outputs (HTML dashboard + report).
    data_quality_output_dir: Path

    # Trained model versions (models/<model_name>/<version>__<model_name>.{joblib,json})
    # and inference outputs (inference/<model_name>/<period>/<run>/).
    model_storage_dir: Path
    inference_output_dir: Path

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

    # Feature-importance (SHAP) charts of the final models: how many top
    # features to show and on how many sampled rows the contributions are
    # computed (exact TreeSHAP via XGBoost pred_contribs).
    figures_top_features: int = Field(default=20, gt=0)
    figures_sample_rows: int = Field(default=2000, gt=0)

    max_rows_panel: int
    concept_lookback_days: int

    # Maximum temporal holdout (calendar days) for the train/test evaluation.
    holdout_days: int = Field(gt=0)

    # Days a DDM product may still sell past its expiry date (DLC: none).
    ddm_grace_days: int = Field(ge=0)

    # Rounds between xgboost's training-progress lines; see config.toml.
    log_every_n_rounds: int

    # Products with <= this many days to expiry are flagged "urgent".
    urgent_expiry_days: int = Field(default=3, ge=0)

    # Discount at or above this fraction is flagged a "hot deal".
    hot_deal_threshold: float = Field(default=0.6, ge=0, le=1)

    # Quick sanity-check mode: forces low n_estimators and disables early
    # stopping for a fast end-to-end pipeline run.
    quick_mode: bool = False
    quick_n_estimators: int = Field(default=10, gt=0)

    # Each Dagster run writes to output_dir/runs/<run_id>/ so runs never
    # overwrite each other.
    per_run_output_dirs: bool = True

    # Grains for which ONE time-series figure per individual series is also
    # written (in addition to the pooled/top-N panels), e.g. every pickup
    # point: ["pickup_point"]. Empty list disables per-series figures.
    per_series_figure_grains: list[str] = Field(
        default_factory=lambda: ["pickup_point"]
    )

    # Which models to train is configured under [model].models_to_train
    # (a subset of [model].available_models — validated at load time).

    date_columns: list[str]
    pickup_columns: list[str]
    product_columns: list[str]
    quantity_columns: list[str]
    discount_bins: list[float]
    discount_labels: list[str]
    snapshot_columns: list[str]

    # Human-readable label per raw pickup_point code (dashboards/figures show
    # these instead of the codes). Values must be unique and non-empty;
    # unmapped codes fall back to the raw code (see pickup_point_label).
    pickup_point_labels: dict[str, str] = Field(default_factory=dict)
    pickup_point_coordinates: dict[str, tuple[float, float]] = Field(default_factory=dict)
    pickup_point_location_names: dict[str, str] = Field(default_factory=dict)
    pickup_point_locations_simulated: bool = False

    @model_validator(mode="after")
    def _pickup_point_labels_must_be_unique_and_nonempty(self) -> "ForecastingConfig":
        for code, label in self.pickup_point_labels.items():
            if not code.strip() or not label.strip():
                raise ValueError(
                    "forecasting.pickup_point_labels: keys and values must be "
                    f"non-empty strings, got {code!r} -> {label!r}"
                )
        dupes = {
            l
            for l in self.pickup_point_labels.values()
            if list(self.pickup_point_labels.values()).count(l) > 1
        }
        if dupes:
            raise ValueError(
                f"forecasting.pickup_point_labels: duplicate label(s) {sorted(dupes)}; "
                "each label must map to exactly one pickup-point code"
            )
        for code, (latitude, longitude) in self.pickup_point_coordinates.items():
            if not code.strip() or not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                raise ValueError(f"forecasting.pickup_point_coordinates: invalid coordinates for {code!r}")
        return self

    def pickup_point_label(self, code: str) -> str:
        """Display label for a raw pickup-point code (raw code if unmapped)."""
        return self.pickup_point_labels.get(str(code), str(code))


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
    """Per-model run configuration.

    ``xgboost_parameters`` is a full, explicit parameter table per model — no
    partial overrides — so each model's table pydantic-validates completely
    and nothing ever runs half-configured. When absent, the model runs with
    the default [model.xgboost_parameters] table. Keys are the model names
    from [model].available_models (validated at load time).
    """

    xgboost_parameters: XGBoostParametersConfig | None = None


class ModelConfig(BaseModel):
    xgboost_parameters: XGBoostParametersConfig

    # Boosting-round patience for early stopping on the holdout; absent means
    # no early stopping.
    early_stopping_rounds: int | None = Field(default=None, gt=0)

    # Hybrid per-series rule: per-series grains (e.g. pickup_point_per_series)
    # train a dedicated model ONLY for series with at least this many training
    # days; shorter (e.g. newly opened) or unseen series fall back to the
    # pooled model at predict time. 0 disables the filter (every series gets
    # its own model, previous behavior).
    per_series_min_train_days: int = Field(default=180, ge=0)

    # Keyed by model name; a model WITH a table here runs with its own full
    # parameter table (it REPLACES the default table for that model — tables
    # are complete, they never merge with the default). A model without a
    # table runs with the default parameters above. Keys MUST be entries of
    # available_models (validated fail-fast below).
    per_grain: dict[str, GrainConfig] = Field(default_factory=dict)

    # Models are handled by name (the forecast grain labels). available_models
    # lists every model the pipeline can build; models_to_train selects the
    # subset trained in a run — the pipeline works with all models or any
    # subset of them. models_to_train MUST be a subset of available_models;
    # this is validated fail-fast when the configuration loads.
    available_models: list[str] = Field(
        default_factory=lambda: list(AVAILABLE_MODEL_LABELS)
    )
    models_to_train: list[str] = Field(
        default_factory=lambda: list(AVAILABLE_MODEL_LABELS)
    )

    @model_validator(mode="after")
    def _models_to_train_must_be_available(self) -> "ModelConfig":
        unknown = [m for m in self.models_to_train if m not in self.available_models]
        if unknown:
            raise ValueError(
                "model.models_to_train contains model(s) not listed in "
                f"model.available_models: {unknown}. "
                f"available_models = {self.available_models}"
            )
        return self

    @model_validator(mode="after")
    def _per_grain_keys_must_be_available(self) -> "ModelConfig":
        # Per-model parameter tables are keyed by model name; a table for a
        # name the pipeline cannot build is always a typo.
        unknown = [g for g in self.per_grain if g not in self.available_models]
        if unknown:
            raise ValueError(
                "model.per_grain contains table(s) for model(s) not listed in "
                f"model.available_models: {unknown}. "
                f"available_models = {self.available_models}"
            )
        return self


class FeatureEngineeringConfig(BaseModel):
    feature_lags: list[int]
    rolling_windows: list[int]
    numeric_features: list[str]
    # When true, every numeric feature also gets a 24h-lagged copy
    # (<name>_lag24h, shifted one day per series). Next-day forecasts assume
    # all of the present day's data is available at prediction time, so a
    # feature's value 24h ago is always known — these lags are NOT leakage.
    lag_24h_features: bool = True
    # Features removed from the model feature list (noise reduction); the
    # classification notebooks can suggest a list of low-value features.
    excluded_features: list[str] = Field(default_factory=list)


class AuditConfig(BaseModel):
    """Thresholds for auditing forecast result validity.

    Each failed check logs a WARNING and is recorded in run_summary.json
    under the "audit" key, so a run's health is visible without reading logs.
    """

    # WAPE above this value is flagged as suspicious (1.0 = 100% error).
    max_wape: float = Field(default=2.0, gt=0)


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


class ClassificationGrainConfig(BaseModel):
    """Per-grain class setup overriding the [classification] defaults."""

    n_classes: int = Field(ge=2, le=10)
    # Labels for classes 0..n_classes-1 (lowest demand first); when absent the
    # default class_names are used (or generic names if those are absent too).
    class_names: list[str] | None = None


class ClassificationConfig(BaseModel):
    """Demand-class classification (traffic-light demand bands).

    Each series' daily ``units_sold`` is labelled into ``n_classes`` demand
    bands. With ``binning = "quantile"`` the bin edges are computed PER SERIES
    from the TRAINING split only, so the holdout never leaks into the label
    definition. ``class_names`` labels classes 0..n_classes-1 (lowest demand
    first); when absent, generic names are generated.

    ``n_classes``/``class_names`` are the defaults for every grain in ``grains``;
    a ``[classification.per_grain.<grain>]`` table overrides them for one grain
    (e.g. 4 classes for main_category, 3 for pickup_point).

    ``xgboost_parameters`` is a complete XGBClassifier parameter table
    (objective ``multi:softprob``); ``num_class`` is set from the grain's
    ``n_classes`` when the model is built.
    """

    # Master switch for the demand-classification assets (training +
    # inference); false skips both.
    enabled: bool = True
    # Forecast grains the classifier runs on (dimensions = [grain] each).
    grains: list[str] = Field(default_factory=lambda: ["main_category"])
    n_classes: int = Field(default=4, ge=2, le=10)
    binning: Literal["quantile"] = "quantile"
    class_names: list[str] | None = None
    # Per-grain overrides of n_classes/class_names, keyed by grain.
    per_grain: dict[str, ClassificationGrainConfig] = Field(default_factory=dict)
    xgboost_parameters: XGBoostParametersConfig

    def classes_for(self, grain: str) -> tuple[int, list[str]]:
        """(n_classes, class_names) for one grain: per_grain override or default."""
        cfg = self.per_grain.get(grain)
        n = cfg.n_classes if cfg is not None else self.n_classes
        names = (
            cfg.class_names if cfg is not None and cfg.class_names else self.class_names
        )
        names = names or [f"class_{i}" for i in range(n)]
        if len(names) != n:
            src = (
                f"classification.per_grain.{grain}"
                if cfg is not None
                else "classification"
            )
            raise ValueError(
                f"{src}.class_names must list exactly n_classes={n} entries, got {names}"
            )
        return n, names

    @model_validator(mode="after")
    def _classification_grains_must_be_available(self) -> "ClassificationConfig":
        unknown = [g for g in self.grains if g not in AVAILABLE_MODEL_LABELS]
        if unknown:
            raise ValueError(
                "classification.grains contains grain(s) the pipeline cannot "
                f"build: {unknown}. available models = {AVAILABLE_MODEL_LABELS}"
            )
        unknown_pg = [g for g in self.per_grain if g not in AVAILABLE_MODEL_LABELS]
        if unknown_pg:
            raise ValueError(
                "classification.per_grain contains table(s) for grain(s) the "
                f"pipeline cannot build: {unknown_pg}. "
                f"available models = {AVAILABLE_MODEL_LABELS}"
            )
        return self


class HyperparameterSearchConfig(BaseModel):
    """Configuration for the overnight hyperparameter search asset."""

    enabled: bool = False
    search_type: Literal["grid", "random"] = "random"
    n_trials: int = Field(default=50, gt=0)
    random_seed: int = 42
    scoring: Literal["wape", "mae"] = "wape"
    cv_splits: int = Field(default=3, ge=1)
    holdout_days: int = Field(default=56, gt=0)
    grains: list[str] = Field(default_factory=list)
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
    # When resume_from_dir is empty, automatically resume the most recent
    # INTERRUPTED run (one with trials.jsonl but no best_hyperparameters.json)
    # whose stored config fingerprint matches the current config exactly
    # (search_type, n_trials, random_seed, scoring, cv_splits, holdout_days,
    # grains, early_stopping_rounds, max_n_estimators, params grid, quick_mode).
    # If nothing matches, the run starts fresh. Set false to always start fresh.
    auto_resume: bool = True


class InferenceConfig(BaseModel):
    """Configuration for the inference asset (serving saved models).

    Inference reuses the exact training preparation: the ``forecast_inference``
    asset consumes the same upstream assets (raw -> clean -> forecast_daily_sales
    -> features), so uploading new raw data at the configured [paths] and
    materializing is all that is needed — no separate prep code path exists.
    """

    enabled: bool = True
    # Which saved model version to serve per model name: "latest" (default) or
    # a version prefix such as "2026-12-02_14-42-26_99f6f4df".
    model_version: str = "latest"
    # Days ahead of the last observed date to predict (recursive forecasting).
    horizon_days: int = Field(default=7, ge=1)
    # Models to serve. None = [model].models_to_train. Every entry MUST be in
    # [model].available_models (validated at load time).
    models: list[str] | None = None


class Settings(BaseSettings):
    # Li indiquem quin és el fitxer TOML
    model_config = SettingsConfigDict(toml_file=CONFIG_PATH)

    paths: PathsConfig
    forecasting: ForecastingConfig
    feature_engineering: FeatureEngineeringConfig
    model: ModelConfig
    classification: ClassificationConfig
    audit: AuditConfig = Field(default_factory=AuditConfig)
    data_quality: DataQualityConfig = Field(default_factory=DataQualityConfig)
    hyperparameter_search: HyperparameterSearchConfig = Field(
        default_factory=HyperparameterSearchConfig
    )
    inference: InferenceConfig = Field(default_factory=InferenceConfig)

    @model_validator(mode="after")
    def _hpo_grains_must_be_available_models(self) -> "Settings":
        # The hyperparameter search also selects models by name; those names
        # must be models the pipeline can actually build.
        unknown = [
            g
            for g in self.hyperparameter_search.grains
            if g not in self.model.available_models
        ]
        if unknown:
            raise ValueError(
                "hyperparameter_search.grains contains model(s) not listed in "
                f"model.available_models: {unknown}. "
                f"available_models = {self.model.available_models}"
            )
        return self

    @model_validator(mode="after")
    def _inference_models_must_be_available(self) -> "Settings":
        # Inference serves models by name; those names must be models the
        # pipeline can actually build.
        if self.inference.models is None:
            return self
        unknown = [
            m for m in self.inference.models if m not in self.model.available_models
        ]
        if unknown:
            raise ValueError(
                "inference.models contains model(s) not listed in "
                f"model.available_models: {unknown}. "
                f"available_models = {self.model.available_models}"
            )
        return self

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
