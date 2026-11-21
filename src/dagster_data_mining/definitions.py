# src/dagster_data_mining/definitions.py
from pathlib import Path
from dagster import Definitions, definitions, load_from_defs_folder
from dagster_data_mining.defs.shared.raw_ingestion import DataPaths


@definitions
def defs():
    return Definitions.merge(
        load_from_defs_folder(path_within_project=Path(__file__).parent),
        Definitions(
            resources={
                "paths": DataPaths(),
            }
        ),
    )
