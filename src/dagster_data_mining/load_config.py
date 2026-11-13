# src/config.py
from pathlib import Path

from pydantic import BaseModel, field_validator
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
    



class Settings(BaseSettings):
    # Li indiquem quin és el fitxer TOML
    model_config = SettingsConfigDict(toml_file=CONFIG_PATH)

    paths: PathsConfig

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
