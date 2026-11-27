from pathlib import Path

import pandas as pd
import numpy as np
import pyarrow.parquet as pq

from dagster_data_mining.defs.sales_forecasting.forecasting_utils import calendar_dates
from dagster_data_mining.load_config import settings

DDM_GRACE_DAYS = settings.forecasting.ddm_grace_days


def make_snapshot_sellthrough_summary(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Summarize stock-weighted sales by discount band from product snapshots.

    Uses starting stock as the available quantity and includes valid product
    days with positive starting stock, including days with no sales. This is a
    descriptive comparison, not a causal discount analysis.

    Args:
        snapshots (pd.DataFrame): Daily inventory snapshots with stock,
            price, date, and product columns.

    Raises:
        ValueError: If required snapshot columns are missing.

    Returns:
        pd.DataFrame: Discount-band counts, stock totals, sell-through rates,
        mean product-day sell-through, and stockout share.
    """
    required = {
        "snapshot_date",
        "ean_code",
        "quantity_put_on_sale_start_of_day",
        "quantity_sold",
        "quantity_end_sales",
        "new_price",
        "old_price",
    }
    missing = required.difference(snapshots.columns)
    if missing:
        raise ValueError(
            "Product snapshots are missing required sell-through columns: "
            f"{sorted(missing)}"
        )

    daily = pd.DataFrame(
        {
            "date": calendar_dates(snapshots["snapshot_date"]),
            "ean_code": snapshots["ean_code"].astype("string"),
            "start_stock": pd.to_numeric(
                snapshots["quantity_put_on_sale_start_of_day"], errors="coerce"
            ),
            "units_sold": pd.to_numeric(snapshots["quantity_sold"], errors="coerce"),
            "end_stock": pd.to_numeric(
                snapshots["quantity_end_sales"], errors="coerce"
            ),
            "new_price": pd.to_numeric(snapshots["new_price"], errors="coerce"),
            "old_price": pd.to_numeric(snapshots["old_price"], errors="coerce"),
        }
    )
    valid = (
        daily["date"].notna()
        & daily["ean_code"].notna()
        & daily["start_stock"].ge(0)
        & daily["units_sold"].ge(0)
        & daily["end_stock"].ge(0)
        & daily["new_price"].gt(0)
        & daily["new_price"].lt(daily["old_price"])
    )

    if "date_type" in snapshots.columns and "expiry_date" in snapshots.columns:
        date_type = snapshots["date_type"].astype("string").str.upper()
        expiry_date = calendar_dates(snapshots["expiry_date"])
        valid &= ~(date_type.eq("DLC") & daily["date"].gt(expiry_date))
        valid &= ~(
            date_type.eq("DDM")
            & daily["date"].gt(expiry_date + pd.Timedelta(days=DDM_GRACE_DAYS))
        )

    daily = daily.loc[valid & daily["start_stock"].gt(0)].copy()
    if daily.empty:
        return pd.DataFrame(
            columns=[
                "discount_band",
                "product_days",
                "units_started",
                "units_sold",
                "sell_through_rate",
                "mean_product_day_sell_through",
                "stockout_share",
            ]
        )

    daily["discount_pct"] = 1 - daily["new_price"].div(daily["old_price"])
    daily["sell_through"] = daily["units_sold"].div(daily["start_stock"])
    daily["stockout"] = daily["units_sold"].gt(0) & daily["end_stock"].eq(0)
    daily["discount_band"] = pd.cut(
        daily["discount_pct"],
        bins=settings.forecasting.discount_bins,
        labels=settings.forecasting.discount_labels,
        include_lowest=True,
    )
    summary = (
        daily.groupby("discount_band", observed=False)
        .agg(
            product_days=("units_sold", "size"),
            units_started=("start_stock", "sum"),
            units_sold=("units_sold", "sum"),
            mean_product_day_sell_through=("sell_through", "mean"),
            stockout_share=("stockout", "mean"),
        )
        .reset_index()
    )
    summary["sell_through_rate"] = summary["units_sold"].div(
        summary["units_started"].replace(0, np.nan)
    )
    return summary[
        [
            "discount_band",
            "product_days",
            "units_started",
            "units_sold",
            "sell_through_rate",
            "mean_product_day_sell_through",
            "stockout_share",
        ]
    ]


def make_top_status_summary(
    snapshots: pd.DataFrame, product_top: pd.DataFrame
) -> pd.DataFrame:
    """Compare observed stock sell-through for top and non-top products.

    Snapshot rows are matched to ``is_top`` by calendar date and EAN. Conflicting
    top flags for the same date/product are rejected. The result is descriptive:
    it does not establish that product placement causes a change in sales.

    Args:
        snapshots (pd.DataFrame): Product-day stock and sales observations.
        product_top (pd.DataFrame): Product-day records containing ``is_top``.

    Raises:
        ValueError: If required columns are absent or top flags conflict.

    Returns:
        pd.DataFrame: Product-day counts, starting stock, sold units, weighted
        and unweighted sell-through, and stockout share grouped by top flag.
    """
    snapshot_keys = {"snapshot_date", "ean_code"}
    top_keys = {"snapshot_date", "ean_code", "is_top"}
    missing_top = top_keys.difference(product_top.columns)
    if missing_top:
        raise ValueError(
            f"Product-top data is missing required columns: {sorted(missing_top)}"
        )

    top = product_top[["snapshot_date", "ean_code", "is_top"]].copy()
    top["snapshot_date"] = calendar_dates(top["snapshot_date"])
    top["ean_code"] = top["ean_code"].astype("string")
    conflicts = top.groupby(["snapshot_date", "ean_code"], dropna=False)[
        "is_top"
    ].nunique(dropna=False)
    if conflicts.gt(1).any():
        raise ValueError(
            "Product-top data has conflicting is_top values for a date and EAN."
        )
    top = top.drop_duplicates(["snapshot_date", "ean_code"])

    missing_snapshot = snapshot_keys.difference(snapshots.columns)
    if missing_snapshot:
        raise ValueError(
            f"Snapshot data is missing required join columns: "
            f"{sorted(missing_snapshot)}"
        )
    required = {
        "quantity_put_on_sale_start_of_day",
        "quantity_sold",
        "quantity_end_sales",
    }
    missing_stock = required.difference(snapshots.columns)
    if missing_stock:
        raise ValueError(
            f"Snapshot data is missing required stock columns: {sorted(missing_stock)}"
        )

    daily = snapshots[
        [
            "snapshot_date",
            "ean_code",
            "quantity_put_on_sale_start_of_day",
            "quantity_sold",
            "quantity_end_sales",
        ]
    ].copy()
    daily["snapshot_date"] = calendar_dates(daily["snapshot_date"])
    daily["ean_code"] = daily["ean_code"].astype("string")
    for column in required:
        daily[column] = pd.to_numeric(daily[column], errors="coerce")

    joined = daily.merge(
        top, on=["snapshot_date", "ean_code"], how="inner", validate="many_to_one"
    )
    valid = (
        joined["is_top"].notna()
        & joined["quantity_put_on_sale_start_of_day"].gt(0)
        & joined["quantity_sold"].ge(0)
        & joined["quantity_end_sales"].ge(0)
    )
    joined = joined.loc[valid].copy()
    joined["sell_through"] = joined["quantity_sold"].div(
        joined["quantity_put_on_sale_start_of_day"]
    )
    joined["stockout"] = joined["quantity_sold"].gt(0) & joined[
        "quantity_end_sales"
    ].eq(0)
    summary = (
        joined.groupby("is_top", observed=True)
        .agg(
            product_days=("quantity_sold", "size"),
            units_started=("quantity_put_on_sale_start_of_day", "sum"),
            units_sold=("quantity_sold", "sum"),
            mean_product_day_sell_through=("sell_through", "mean"),
            stockout_share=("stockout", "mean"),
        )
        .reset_index()
        .rename(columns={"is_top": "top_flag"})
    )
    summary["weighted_sell_through"] = summary["units_sold"].div(
        summary["units_started"].replace(0, np.nan)
    )
    return summary[
        [
            "top_flag",
            "product_days",
            "units_started",
            "units_sold",
            "weighted_sell_through",
            "mean_product_day_sell_through",
            "stockout_share",
        ]
    ]


def write_snapshot_summaries(
    snapshots_path: Path,
    output_dir: Path,
    product_top_path: Path | None = None,
) -> None:
    """Load product snapshots and write the descriptive side-analysis CSVs.

    Reads only the columns that exist in the snapshot and product-top files,
    then writes ``availability_discount_summary.csv`` and, when a product-top
    file is available, ``top_status_summary.csv`` under ``output_dir``.
    These summaries are descriptive side analyses, not features in the forecast.

    Args:
        snapshots_path (Path): Parquet file with daily inventory snapshots.
        output_dir (Path): Directory where the CSV summaries are written.
        product_top_path (Path | None, optional): Optional Parquet file holding
            the ``is_top`` product-day flag. Defaults to None.

    Raises:
        ValueError: If required snapshot or product-top columns are missing.
    """
    snapshot_columns = settings.forecasting.snapshot_columns
    available_columns = set(pq.read_schema(snapshots_path).names)
    snapshots = pd.read_parquet(
        snapshots_path,
        columns=[column for column in snapshot_columns if column in available_columns],
    )
    make_snapshot_sellthrough_summary(snapshots).to_csv(
        output_dir / "availability_discount_summary.csv", index=False
    )
    if product_top_path is not None and product_top_path.exists():
        top_columns = ["snapshot_date", "ean_code", "is_top"]
        top_available = set(pq.read_schema(product_top_path).names)
        top_items = pd.read_parquet(
            product_top_path,
            columns=[column for column in top_columns if column in top_available],
        )
        make_top_status_summary(snapshots, top_items).to_csv(
            output_dir / "top_status_summary.csv", index=False
        )
