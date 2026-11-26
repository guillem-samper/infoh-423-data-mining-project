# src/config.py
from datetime import date
from pathlib import Path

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
    customer_path: Path
    pickup_path: Path
    product_reference_path: Path
    snapshot_path: Path

    @field_validator("*", mode="after")
    @classmethod
    def resolve_relative_paths(cls, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path


class ProductsBoughtTogetherConfig(BaseModel):
    snapshot_category_batch_size: int = Field(default=100000, gt=0)
    significance_alpha: float = Field(default=0.05, gt=0, lt=1)
    minimum_joint_count: int = Field(default=50, gt=0)
    minimum_confidence: float = Field(default=0.1, ge=0, le=1)
    minimum_lift: float = Field(default=1.0, ge=0)
    maximum_itemset_length: int = Field(default=4, ge=4, le=4)
    discovery_start: date = date(2024, 12, 2)
    validation_start: date = date(2026, 3, 1)
    validation_end_exclusive: date = date(2026, 9, 1)

    @model_validator(mode="after")
    def validate_analysis_windows(self):
        if not (
            self.discovery_start
            < self.validation_start
            < self.validation_end_exclusive
        ):
            raise ValueError("Association analysis windows must be increasing.")
        return self


class Settings(BaseSettings):
    # Li indiquem quin és el fitxer TOML
    model_config = SettingsConfigDict(toml_file=CONFIG_PATH)

    paths: PathsConfig
    products_bought_together: ProductsBoughtTogetherConfig = (
        ProductsBoughtTogetherConfig()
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
