import pandas as pd
from dagster import asset, ConfigurableResource, Definitions

from dagster_data_mining.load_config import settings


class DataPaths(ConfigurableResource):
    customer_path: str = str(settings.paths.customer_path)
    pickup_path: str = str(settings.paths.pickup_path)
    product_reference_path: str = str(settings.paths.product_reference_path)
    snapshot_path: str = str(settings.paths.snapshot_path)


@asset
def raw_customers(paths: DataPaths) -> pd.DataFrame:
    """Load the raw customers data from a CSV file."""
    return pd.read_parquet(paths.customer_path)


@asset
def raw_pickup_orders(paths: DataPaths) -> pd.DataFrame:
    """Load the raw pickup orders data from a Parquet file."""
    return pd.read_parquet(paths.pickup_path)


@asset
def raw_product_reference(paths: DataPaths) -> pd.DataFrame:
    """Load the raw product reference data from a Parquet file."""
    return pd.read_parquet(paths.product_reference_path)


@asset
def raw_product_snapshots(paths: DataPaths) -> pd.DataFrame:
    """Load the raw product snapshots data from a Parquet file."""
    return pd.read_parquet(paths.snapshot_path)

