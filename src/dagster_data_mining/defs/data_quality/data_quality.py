import logging

import numpy as np
import pandas as pd
from dagster import Output, asset
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)


def save_dataset_in_disk(df: pd.DataFrame, file_name: str) -> None:
    output_path = settings.paths.output_processed_tables / file_name

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
    except (OSError, ValueError, TypeError) as exc:
        logger.exception("Failed to save dataset to %s", output_path)
        raise RuntimeError(f"Unable to save dataset '{file_name}' to disk.") from exc


@asset
def clean_customers(raw_customers: pd.DataFrame) -> Output[pd.DataFrame]:
    """
    Clean customer orders by normalizing dates and filtering out invalid business records.

    Applies expiration rules (DLC and DDM with a 90-day grace period) and ensures
    positive quantities and strictly discounted prices.

    Args:
        raw_customers (pd.DataFrame): Raw customer orders dataset.

    Returns:
        Output[pd.DataFrame]: Cleaned customer orders DataFrame along with data quality metadata.
    """
    df = raw_customers.copy()
    total_before = len(df)

    # Normalize timestamp columns to timezone-naive calendar dates (YYYY-MM-DD)
    df["order_date"] = (
        pd.to_datetime(df["order_datetime"]).dt.tz_localize(None).dt.floor("D")
    )
    df["pick_up_date"] = pd.to_datetime(df["pick_up_date"]).dt.floor("D")
    df["expiry_date"] = (
        pd.to_datetime(df["expiry_date"]).dt.tz_localize(None).dt.floor("D")
    )

    # Define business validation rules
    valid_dlc = ~((df["date_type"] == "DLC") & (df["order_date"] > df["expiry_date"]))
    valid_ddm = ~(
        (df["date_type"] == "DDM")
        & (df["order_date"] > df["expiry_date"] + pd.Timedelta(days=90))
    )
    valid_price_qty = (
        (df["new_price"] < df["old_price"])
        & (df["new_price"] > 0)
        & (df["quantity"] > 0)
    )

    # Filter dataset to keep only valid orders
    df_clean = df[valid_dlc & valid_ddm & valid_price_qty].copy()

    save_dataset_in_disk(df=df_clean, file_name="clean_customers.parquet")

    return Output(
        value=df_clean,
        metadata={
            "total_orders_before": int(total_before),
            "expired_dlc_removed": int((~valid_dlc).sum()),
            "expired_ddm_removed": int((~valid_ddm).sum()),
            "bad_price_qty_removed": int((~valid_price_qty).sum()),
            "clean_orders_left": int(len(df_clean)),
        },
    )


@asset
def clean_pickup_orders(raw_pickup_orders: pd.DataFrame) -> Output[pd.DataFrame]:
    """
    Clean aggregated pickup point orders by normalizing date formats.

    Args:
        raw_pickup_orders (pd.DataFrame): Raw pickup point orders dataset.

    Returns:
        Output[pd.DataFrame]: Cleaned pickup point orders DataFrame with row count metadata.
    """
    df = raw_pickup_orders.copy()

    # Floor order_date to calendar day
    df["order_date"] = pd.to_datetime(df["order_date"]).dt.floor("D")

    save_dataset_in_disk(df=df, file_name="clean_pickup_orders.parquet")

    return Output(
        value=df,
        metadata={
            "total_pickup_orders": len(df),
        },
    )


@asset
def clean_product_reference(
    raw_product_reference: pd.DataFrame,
    raw_product_snapshots: pd.DataFrame,
) -> Output[pd.DataFrame]:
    """
    Clean the product catalog and impute missing main categories using snapshot data.

    Maps each EAN code to its corresponding category from the product snapshots table
    to fill missing values in `main_category`.

    Args:
        raw_product_reference (pd.DataFrame): Raw product taxonomy catalog.
        raw_product_snapshots (pd.DataFrame): Raw product snapshots containing EAN-to-category mappings.

    Returns:
        Output[pd.DataFrame]: Cleaned product reference DataFrame with missing category metrics.
    """
    df = raw_product_reference.copy()
    missing_before = int(df["main_category"].isna().sum())

    # Build a lookup series mapping each unique EAN code to its category in snapshots
    ean_to_cat = (
        raw_product_snapshots[["ean_code", "category"]]
        .drop_duplicates("ean_code")
        .set_index("ean_code")["category"]
    )

    # Impute missing main categories using the EAN lookup
    df["main_category"] = df["main_category"].fillna(df["ean_code"].map(ean_to_cat))
    missing_after = int(df["main_category"].isna().sum())

    save_dataset_in_disk(df=df, file_name="clean_product_reference.parquet")

    return Output(
        value=df,
        metadata={
            "total_products": int(len(df)),
            "missing_categories_before": missing_before,
            "missing_categories_after": missing_after,
        },
    )


@asset
def clean_product_snapshots(
    raw_product_snapshots: pd.DataFrame,
) -> Output[pd.DataFrame]:
    """
    Clean daily product snapshots by normalizing dates and enforcing expiration and price rules.

    Also audits inventory balance consistency (`start_of_day == sold + end_sales`) for reporting.

    Args:
        raw_product_snapshots (pd.DataFrame): Raw daily product snapshots dataset.

    Returns:
        Output[pd.DataFrame]: Cleaned product snapshots DataFrame with audit metadata.
    """
    df = raw_product_snapshots.copy()
    total_before = len(df)

    # Normalize snapshot, expiry, and scan dates to calendar days
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"]).dt.floor("D")
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.floor("D")
    df["scan_date"] = pd.to_datetime(df["scan_date"]).dt.floor("D")

    # Define expiration and pricing validation rules
    snap_valid_dlc = ~(
        (df["date_type"] == "DLC") & (df["snapshot_date"] > df["expiry_date"])
    )
    snap_valid_ddm = ~(
        (df["date_type"] == "DDM")
        & (df["snapshot_date"] > df["expiry_date"] + pd.Timedelta(days=90))
    )
    snap_valid_price = (df["new_price"] < df["old_price"]) & (df["new_price"] > 0)

    # Audit inventory reconciliation: start stock vs. sold + remaining stock
    snap_balanced = df["quantity_put_on_sale_start_of_day"] == (
        df["quantity_sold"] + df["quantity_end_sales"]
    )

    # Filter out invalid snapshots
    df_clean = df[snap_valid_dlc & snap_valid_ddm & snap_valid_price].copy()

    save_dataset_in_disk(df=df, file_name="clean_product_snapshots.parquet")

    return Output(
        value=df_clean,
        metadata={
            "total_snapshots_before": int(total_before),
            "expired_dlc_removed": int((~snap_valid_dlc).sum()),
            "expired_ddm_removed": int((~snap_valid_ddm).sum()),
            "bad_price_removed": int((~snap_valid_price).sum()),
            "unbalanced_stock_rows": int((~snap_balanced).sum()),
            "clean_snapshots_left": len(df_clean),
        },
    )


@asset
def data_availability(
    clean_product_snapshots: pd.DataFrame,
    clean_product_reference: pd.DataFrame,
) -> Output[pd.DataFrame]:
    """
    Construct the daily product availability table to distinguish demand from stockouts.

    Aggregates daily stock and sales per EAN, classifies daily operational status
    (Missing Stock, Weak Demand, Sold Out, or Normal Sales), and enriches rows with
    product taxonomy attributes.

    Args:
        clean_product_snapshots (pd.DataFrame): Cleaned daily product snapshots.
        clean_product_reference (pd.DataFrame): Cleaned product catalog with taxonomy columns.

    Returns:
        Output[pd.DataFrame]: Daily availability DataFrame with status distribution metadata.
    """
    # Aggregate daily inventory and pricing metrics by date and product (EAN)
    daily_availability = clean_product_snapshots.groupby(
        ["snapshot_date", "ean_code"], as_index=False
    ).agg(
        start_stock=("quantity_put_on_sale_start_of_day", "sum"),
        units_sold=("quantity_sold", "sum"),
        end_stock=("quantity_end_sales", "sum"),
        avg_new_price=("new_price", "mean"),
        avg_old_price=("old_price", "mean"),
    )

    # Classify daily availability status to separate weak demand from censored demand
    conditions = [
        daily_availability["start_stock"] == 0,
        (daily_availability["units_sold"] == 0) & (daily_availability["end_stock"] > 0),
        (daily_availability["units_sold"] > 0) & (daily_availability["end_stock"] == 0),
    ]
    labels = ["Missing Stock", "Weak Demand", "Sold Out (Censored Demand)"]

    daily_availability["status"] = np.select(conditions, labels, default="Normal Sales")

    # Enrich with product concept and main category from the cleaned catalog
    daily_availability = daily_availability.merge(
        clean_product_reference[["ean_code", "product_concept", "main_category"]],
        on="ean_code",
        how="left",
    )

    # Convert status counts to a standard Python dictionary for Dagster metadata
    status_counts = {
        f"status_{k}": int(v)
        for k, v in daily_availability["status"].value_counts().items()
    }

    # Save table in disk
    save_dataset_in_disk(df=daily_availability, file_name="daily_availability.parquet")

    return Output(
        value=daily_availability,
        metadata={
            "total_daily_records": len(daily_availability),
            **status_counts,
        },
    )
