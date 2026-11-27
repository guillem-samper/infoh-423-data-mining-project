# src/config.py
from pathlib import Path

from pydantic import BaseModel, Field, field_validator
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

    # Grain labels carry the actual data columns they group on.
    forecast_grains: list[str] = Field(
        default_factory=lambda: [
            "pickup_point",
            "pickup_point_main_category",
            "pickup_point_product_concept",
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
    objective: str
    eval_metric: str
    n_estimators: int = Field(gt=0)
    max_depth: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    subsample: float = Field(gt=0, le=1)
    colsample_bytree: float = Field(gt=0, le=1)
    reg_lambda: float = Field(ge=0)
    tree_method: str
    enable_categorical: bool
    random_state: int
    n_jobs: int


class GrainConfig(BaseModel):
    """Per-grain run configuration.

    A full, explicit parameter table per grain — no partial overrides — so
    each grain's table pydantic-validates completely and nothing ever runs
    half-configured. Grain labels carry the actual data columns they group
    on (validated against the parquet schemas): pickup_point_ean_code,
    pickup_point_product_concept, pickup_point_main_category.
    """

    xgboost_parameters: XGBoostParametersConfig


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


class Settings(BaseSettings):
    # Li indiquem quin és el fitxer TOML
    model_config = SettingsConfigDict(toml_file=CONFIG_PATH)

    paths: PathsConfig
    forecasting: ForecastingConfig
    feature_engineering: FeatureEngineeringConfig
    model: ModelConfig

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
