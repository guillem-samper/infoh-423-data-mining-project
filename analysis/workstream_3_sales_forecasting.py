"""Daily sales forecasting outside Dagster.

Run from the repository root:

    python analysis/workstream_3_sales_forecasting.py

The script reads customer-order Parquet data, creates daily sales panels by
pickup point and (when available) product concept/category, compares
time-based baselines with an optional XGBoost model, and writes results under
``data/processed/workstream_3``. Install the project's forecasting extra to
include XGBoost in the comparison. It is intentionally not a Dagster asset.

Rows absent from order data are treated as zero sales from the first observed
sale of a group onward. Without pickup-point-level availability data, those
zeros can also mean a product was not offered; forecasts therefore estimate
observed sales, not uncensored customer demand.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from dagster_data_mining.load_config import settings

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


LOGGER = logging.getLogger("workstream_3")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORDERS = (
    PROJECT_ROOT / "data" / "raw" / "customer_orders_2024-01_2026-08.parquet"
)
DEFAULT_REFERENCE = PROJECT_ROOT / "data" / "raw" / "product_reference.parquet"
DEFAULT_SNAPSHOTS = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "product_snapshots_bruxelles_2024-01_2026-08.parquet"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "workstream_3"
MAX_PANEL_ROWS = 5_000_000
CONCEPT_LOOKBACK_DAYS = 120

DATE_COLUMNS = ("order_datetime", "order_date")
PICKUP_COLUMNS = (
    "pickup_point",
    "pickup_point_id",
    "pickup_point_name",
    "pickup_id",
    "pickup_location",
)
PRODUCT_COLUMNS = ("ean_code", "product_id", "ean")
QUANTITY_COLUMNS = ("quantity", "units", "units_sold")
FEATURE_LAGS = (1, 7, 14, 28)
ROLLING_WINDOWS = (7, 28)
NUMERIC_FEATURES = (
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "history_days",
    "day_of_week",
    "is_weekend",
    "month",
    "day_of_year_sin",
    "day_of_year_cos",
)


class PanelSizeLimitError(ValueError):
    """Raised when a dense forecast panel exceeds its configured row budget."""


def _resolve_column(
    frame: pd.DataFrame,
    requested: str | None,
    candidates: tuple[str, ...],
    label: str,
) -> str:
    """Find a required input column, honoring an explicit choice first.

    Args:
        frame (pd.DataFrame): Table whose columns are inspected.
        requested (str | None): Explicit column name, or None to auto-detect.
        candidates (tuple[str, ...]): Candidate names checked in order.
        label (str): Human-readable field name used in error messages.

    Raises:
        ValueError: If the requested or any candidate column is unavailable.

    Returns:
        str: Name of the resolved column.
    """
    if requested is not None:
        if requested not in frame.columns:
            raise ValueError(
                f"Configured {label} column {requested!r} is missing. "
                f"Available columns: {list(frame.columns)}"
            )
        return requested

    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    raise ValueError(
        f"Could not identify the {label} column. Pass it explicitly. "
        f"Available columns: {list(frame.columns)}"
    )


def _calendar_dates(values: pd.Series) -> pd.Series:
    """Parse values as UTC timestamps and return timezone-naive calendar days.

    Invalid values become ``NaT`` so callers can filter or audit them.

    Args:
        values (pd.Series): Values to parse as timestamps.

    Returns:
        pd.Series: Parsed timestamps converted to day precision.
    """
    return (
        pd.to_datetime(values, errors="coerce", utc=True)
        .dt.tz_convert(None)
        .dt.floor("D")
    )


def prepare_order_lines(
    orders: pd.DataFrame,
    *,
    date_column: str | None = None,
    pickup_column: str | None = None,
    product_column: str | None = None,
    quantity_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize order records and retain valid lines for sales forecasting.

    Required columns are inferred from common names unless explicitly supplied.
    Rows need a valid date, pickup point, product, and positive quantity. When
    available, DLC/DDM expiry rules and strictly discounted positive prices
    are also applied. The audit dictionary counts input, valid, and removed
    rows and selected validation failures.

    Args:
        orders (pd.DataFrame): Raw customer-order records.
        date_column (str | None, optional): Date column override. Defaults to None.
        pickup_column (str | None, optional): Pickup-point column override.
            Defaults to None.
        product_column (str | None, optional): Product/EAN column override.
            Defaults to None.
        quantity_column (str | None, optional): Quantity column override.
            Defaults to None.

    Raises:
        ValueError: If a required column cannot be resolved.

    Returns:
        tuple[pd.DataFrame, dict[str, int]]: Canonical valid order lines and
        validation counts.
    """
    date_col = _resolve_column(orders, date_column, DATE_COLUMNS, "order date")
    pickup_col = _resolve_column(orders, pickup_column, PICKUP_COLUMNS, "pickup point")
    product_col = _resolve_column(orders, product_column, PRODUCT_COLUMNS, "product")
    quantity_col = _resolve_column(
        orders, quantity_column, QUANTITY_COLUMNS, "quantity"
    )

    lines = pd.DataFrame(
        {
            "date": _calendar_dates(orders[date_col]),
            "pickup_point": orders[pickup_col],
            "ean_code": orders[product_col].astype("string"),
            "quantity": pd.to_numeric(orders[quantity_col], errors="coerce"),
        }
    )
    lines["quantity"] = lines["quantity"].replace([np.inf, -np.inf], np.nan)

    valid = (
        lines["date"].notna()
        & lines["pickup_point"].notna()
        & lines["ean_code"].notna()
        & lines["quantity"].gt(0)
    )

    if "date_type" in orders.columns and "expiry_date" in orders.columns:
        date_type = orders["date_type"].astype("string").str.upper()
        expiry_date = _calendar_dates(orders["expiry_date"])
        valid_dlc = ~(date_type.eq("DLC") & lines["date"].gt(expiry_date))
        valid_ddm = ~(
            date_type.eq("DDM") & lines["date"].gt(expiry_date + pd.Timedelta(days=90))
        )
        valid &= valid_dlc & valid_ddm

    if "new_price" in orders.columns and "old_price" in orders.columns:
        new_price = pd.to_numeric(orders["new_price"], errors="coerce")
        old_price = pd.to_numeric(orders["old_price"], errors="coerce")
        valid &= new_price.gt(0) & new_price.lt(old_price)
        lines["new_price"] = new_price
        lines["old_price"] = old_price
        lines["discount_pct"] = 1 - new_price.div(old_price)

    audit = {
        "input_rows": int(len(orders)),
        "valid_rows": int(valid.sum()),
        "removed_rows": int((~valid).sum()),
        "missing_or_invalid_date": int(lines["date"].isna().sum()),
        "nonpositive_or_invalid_quantity": int(
            lines["quantity"].isna().sum() + lines["quantity"].le(0).sum()
        ),
    }

    lines = lines.loc[valid].copy()
    lines["pickup_point"] = lines["pickup_point"].astype("string")
    return lines, audit


def attach_taxonomy(
    daily_sales: pd.DataFrame, reference: pd.DataFrame | None
) -> pd.DataFrame:
    """Add product concept and category columns to daily sales when available.

    The reference table must map each product key to at most one distinct
    taxonomy record; conflicting mappings are rejected rather than chosen
    arbitrarily.

    Args:
        daily_sales (pd.DataFrame): Daily sales records containing ``ean_code``.
        reference (pd.DataFrame | None): Product reference table, if available.

    Raises:
        ValueError: If the reference has conflicting taxonomy for an EAN.

    Returns:
        pd.DataFrame: Sales records with available taxonomy columns attached.
    """
    if reference is None:
        return daily_sales

    reference_key = _resolve_column(
        reference, None, PRODUCT_COLUMNS, "product reference key"
    )
    taxonomy_columns = [
        column
        for column in ("product_concept", "main_category")
        if column in reference.columns
    ]
    if not taxonomy_columns:
        LOGGER.warning(
            "Product reference has no product_concept or main_category; "
            "taxonomy-level forecasts will be skipped."
        )
        return daily_sales

    taxonomy = reference[[reference_key, *taxonomy_columns]].copy()
    taxonomy = taxonomy.rename(columns={reference_key: "ean_code"})
    taxonomy["ean_code"] = taxonomy["ean_code"].astype("string")

    conflicting = taxonomy.groupby("ean_code", dropna=False)[taxonomy_columns].nunique(
        dropna=False
    )
    if conflicting.gt(1).any(axis=None):
        raise ValueError(
            "Product reference contains conflicting taxonomy values for an "
            "EAN; resolve duplicates before forecasting."
        )
    taxonomy = taxonomy.drop_duplicates("ean_code")
    return daily_sales.merge(
        taxonomy, on="ean_code", how="left", validate="many_to_one"
    )


def make_discount_summary(lines: pd.DataFrame) -> pd.DataFrame:
    """Summarize purchased order lines by discount band.

    This describes observed purchases only; without impression/exposure data it
    is not a conversion rate or an estimate of the causal effect of discounts.

    Args:
        lines (pd.DataFrame): Valid order lines, optionally with ``discount_pct``.

    Returns:
        pd.DataFrame: Discount bands with order-line counts, units sold, and
        mean discount. Returns an empty, correctly shaped table if discounts
        are unavailable.
    """
    if "discount_pct" not in lines.columns:
        return pd.DataFrame(
            columns=[
                "discount_band",
                "order_lines",
                "units_sold",
                "mean_discount_pct",
            ]
        )

    bins = [0, 0.10, 0.20, 0.30, 0.50, 1.01]
    labels = ["0-10%", "10-20%", "20-30%", "30-50%", "50%+"]
    priced = lines.copy()
    priced["discount_band"] = pd.cut(
        priced["discount_pct"], bins=bins, labels=labels, include_lowest=True
    )
    return (
        priced.groupby("discount_band", observed=False)
        .agg(
            order_lines=("quantity", "size"),
            units_sold=("quantity", "sum"),
            mean_discount_pct=("discount_pct", "mean"),
        )
        .reset_index()
    )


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
            "date": _calendar_dates(snapshots["snapshot_date"]),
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
        expiry_date = _calendar_dates(snapshots["expiry_date"])
        valid &= ~(date_type.eq("DLC") & daily["date"].gt(expiry_date))
        valid &= ~(
            date_type.eq("DDM") & daily["date"].gt(expiry_date + pd.Timedelta(days=90))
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
    bins = [0, 0.10, 0.20, 0.30, 0.50, 1.01]
    labels = ["0-10%", "10-20%", "20-30%", "30-50%", "50%+"]
    daily["discount_band"] = pd.cut(
        daily["discount_pct"], bins=bins, labels=labels, include_lowest=True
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
    top["snapshot_date"] = _calendar_dates(top["snapshot_date"])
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
    daily["snapshot_date"] = _calendar_dates(daily["snapshot_date"])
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


def aggregate_daily_sales(
    lines: pd.DataFrame, reference: pd.DataFrame | None
) -> pd.DataFrame:
    """Aggregate valid order lines to daily pickup-point/EAN sales.

    Adds mean discount when available and enriches the result with product
    taxonomy when a reference table is supplied.

    Args:
        lines (pd.DataFrame): Canonical valid lines from ``prepare_order_lines``.
        reference (pd.DataFrame | None): Optional product taxonomy table.

    Returns:
        pd.DataFrame: Sorted daily sales with units, line counts, optional
        discount and taxonomy fields.
    """
    aggregation: dict[str, tuple[str, str]] = {
        "units_sold": ("quantity", "sum"),
        "order_lines": ("quantity", "size"),
    }
    if "discount_pct" in lines.columns:
        aggregation["mean_discount_pct"] = ("discount_pct", "mean")

    daily_sales = (
        lines.groupby(
            ["date", "pickup_point", "ean_code"],
            as_index=False,
            observed=True,
            dropna=False,
        )
        .agg(**aggregation)
        .sort_values(["date", "pickup_point", "ean_code"])
        .reset_index(drop=True)
    )
    return attach_taxonomy(daily_sales, reference)


def build_daily_panel(
    daily_sales: pd.DataFrame,
    dimensions: list[str],
    *,
    max_rows: int = MAX_PANEL_ROWS,
    end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Create a dense daily series for each requested group of dimensions.

    Missing order dates are assigned zero sales from that group's first
    observed sale through ``end_date``. The prospective row count is checked
    before the panel is built to avoid unexpectedly large allocations.

    Args:
        daily_sales (pd.DataFrame): Aggregated rows with ``date``, dimensions,
            and ``units_sold`` columns.
        dimensions (list[str]): Columns that identify separate time series.
        max_rows (int, optional): Maximum permitted dense panel rows.
            Defaults to ``MAX_PANEL_ROWS``.
        end_date (pd.Timestamp | None, optional): Inclusive panel end date.
            Defaults to the latest date in the input.

    Raises:
        ValueError: If input is empty or the end date precedes observed data.
        PanelSizeLimitError: If the estimated panel exceeds ``max_rows``.

    Returns:
        pd.DataFrame: Sorted daily panel with missing sales dates filled with 0.
    """
    if daily_sales.empty:
        raise ValueError("No daily sales rows are available for this forecast level.")

    latest_observed_date = daily_sales["date"].max()
    end_date = end_date if end_date is not None else latest_observed_date
    if end_date < latest_observed_date:
        raise ValueError("Panel end date cannot precede an observed sales date.")
    series_starts = daily_sales.groupby(
        dimensions, sort=False, observed=True, dropna=False
    )["date"].min()
    estimated_rows = int((end_date - series_starts).dt.days.add(1).sum())
    if estimated_rows > max_rows:
        raise PanelSizeLimitError(
            f"Daily panel would require {estimated_rows:,} rows, exceeding the "
            f"{max_rows:,}-row safety limit."
        )

    panel_parts: list[pd.DataFrame] = []

    for _, group in daily_sales.groupby(
        dimensions, sort=False, observed=True, dropna=False
    ):
        start_date = group["date"].min()
        dates = pd.date_range(start_date, end_date, freq="D")
        series = pd.DataFrame({"date": dates})
        for dimension in dimensions:
            series[dimension] = group[dimension].iloc[0]
        series = series.merge(
            group[["date", "units_sold"]],
            on="date",
            how="left",
            validate="one_to_one",
        )
        series["units_sold"] = series["units_sold"].fillna(0.0)
        panel_parts.append(series)

    return (
        pd.concat(panel_parts, ignore_index=True)
        .sort_values([*dimensions, "date"])
        .reset_index(drop=True)
    )


def add_time_features(panel: pd.DataFrame, dimensions: list[str]) -> pd.DataFrame:
    """Add history and calendar predictors independently for each series.

    Lag and rolling features are shifted by one day, so a row's features only
    use sales observed before its target date. Calendar features include
    weekday, weekend, month, and cyclical day-of-year values.

    Args:
        panel (pd.DataFrame): Dense panel with date, dimension, and sales fields.
        dimensions (list[str]): Columns identifying each independent series.

    Returns:
        pd.DataFrame: Copy of the panel with lag, rolling, history, and calendar
        feature columns; unavailable early-history features are filled with 0.
    """
    result = panel.sort_values([*dimensions, "date"]).copy()
    groups = result.groupby(dimensions, sort=False, observed=True, dropna=False)[
        "units_sold"
    ]

    result["history_days"] = result.groupby(
        dimensions, sort=False, observed=True, dropna=False
    ).cumcount()
    for lag in FEATURE_LAGS:
        result[f"lag_{lag}"] = groups.shift(lag)
    for window in ROLLING_WINDOWS:
        result[f"rolling_mean_{window}"] = groups.transform(
            lambda values: values.shift(1).rolling(window, min_periods=1).mean()
        )

    day_of_year = result["date"].dt.dayofyear
    result["day_of_week"] = result["date"].dt.dayofweek
    result["is_weekend"] = result["day_of_week"].ge(5).astype("int8")
    result["month"] = result["date"].dt.month
    result["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    result["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    result[list(NUMERIC_FEATURES)] = result[list(NUMERIC_FEATURES)].fillna(0.0)
    return result


def _xgboost_features(
    train: pd.DataFrame, other: pd.DataFrame, dimensions: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select model features and align categorical dimensions for XGBoost.

    Args:
        train (pd.DataFrame): Training rows with numeric features and dimensions.
        other (pd.DataFrame): Rows to transform with the same feature schema
            (for example, test or next-day rows).
        dimensions (list[str]): Categorical grouping columns to include.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Feature matrices for ``train`` and
        ``other`` with matching categorical levels.
    """
    train_features = train[list(NUMERIC_FEATURES)].reset_index(drop=True).copy()
    other_features = other[list(NUMERIC_FEATURES)].reset_index(drop=True).copy()
    for dimension in dimensions:
        train_values = train[dimension].astype("string").fillna("Unknown")
        other_values = other[dimension].astype("string").fillna("Unknown")
        categories = pd.Index(pd.concat([train_values, other_values]).unique())
        category_type = pd.CategoricalDtype(categories=categories)
        train_features[dimension] = train_values.astype(category_type).reset_index(
            drop=True
        )
        other_features[dimension] = other_values.astype(category_type).reset_index(
            drop=True
        )
    return train_features, other_features


def _metric_values(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Calculate regression errors for a set of actual/predicted quantities.

    Bias is signed (prediction minus actual) and normalized by total absolute
    actual sales. WAPE and bias are NaN when the actual total is zero.

    Args:
        actual (pd.Series): Observed quantities.
        predicted (pd.Series): Corresponding predicted quantities.

    Returns:
        dict[str, float]: Mean absolute error (MAE), weighted absolute
        percentage error (WAPE), and normalized signed bias.
    """
    actual_values = actual.to_numpy(dtype="float64")
    predicted_values = predicted.to_numpy(dtype="float64")
    errors = predicted_values - actual_values
    denominator = np.abs(actual_values).sum()
    return {
        "mae": float(np.abs(errors).mean()),
        "wape": float(np.abs(errors).sum() / denominator)
        if denominator > 0
        else float("nan"),
        "bias": float(errors.sum() / denominator) if denominator > 0 else float("nan"),
    }


def _append_metrics(
    metrics: list[dict[str, Any]],
    predictions: pd.DataFrame,
    dimensions: list[str],
    grain: str,
) -> None:
    """Append overall and per-pickup-point metrics for available models.

    Negative predictions are clipped to zero before metric calculation.

    Args:
        metrics (list[dict[str, Any]]): Destination list for metric records.
        predictions (pd.DataFrame): Test rows containing actuals and model
            prediction columns.
        dimensions (list[str]): Forecast grouping columns.
        grain (str): Label identifying the forecast level.
    """
    methods = [
        column
        for column in ("lag_7", "rolling_mean_28", "xgboost")
        if column in predictions.columns
    ]
    for method in methods:
        overall = _metric_values(
            predictions["actual"], predictions[method].clip(lower=0)
        )
        metrics.append(
            {
                "grain": grain,
                "pickup_point": "ALL",
                "model": method,
                **overall,
            }
        )
        if "pickup_point" in dimensions:
            for pickup_point, group in predictions.groupby(
                "pickup_point", observed=True, dropna=False
            ):
                metrics.append(
                    {
                        "grain": grain,
                        "pickup_point": str(pickup_point),
                        "model": method,
                        **_metric_values(group["actual"], group[method].clip(lower=0)),
                    }
                )


def _new_xgboost_model() -> Any:
    """Construct the project's Poisson XGBoost regressor.

    Raises:
        RuntimeError: If the optional XGBoost dependency is not installed.

    Returns:
        XGBRegressor: Configured histogram-based regressor for nonnegative
        sales counts.
    """
    if XGBRegressor is None:
        raise RuntimeError(
            "XGBoost is not installed. Install it in the project environment "
            "to run the optional model comparison."
        )
    parameters = settings.model.xgboost_parameters.model_dump()
    return XGBRegressor(**parameters)


def _evaluate_level(
    featured: pd.DataFrame,
    dimensions: list[str],
    grain: str,
    *,
    holdout_days: int,
    require_xgboost: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate one forecast level and generate its next-day predictions.

    The test partition is the most recent portion of the series. Its length is
    the smaller of ``holdout_days`` and the larger of seven days or 20% of the
    available dates. Baseline and optional XGBoost predictions are scored on
    that holdout; the next-day XGBoost forecast is fitted again using all
    available history.

    Args:
        featured (pd.DataFrame): Daily panel with target and engineered features.
        dimensions (list[str]): Columns identifying forecast series.
        grain (str): Name of this aggregation level.
        holdout_days (int): Maximum number of dates in the temporal holdout.
        require_xgboost (bool): Whether absence of XGBoost should be an error.

    Raises:
        ValueError: If fewer than 28 dates are available or a valid temporal
            train/test split cannot be formed.
        RuntimeError: If XGBoost is required but unavailable.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]: Test
        predictions with actuals, next-day baseline/model forecasts, and
        overall/per-pickup-point metric records.
    """
    end_date = featured["date"].max()
    distinct_days = featured["date"].nunique()
    if distinct_days < 28:
        raise ValueError(
            f"{grain} has only {distinct_days} calendar days; at least 28 "
            "are required for a useful temporal evaluation."
        )

    test_days = min(holdout_days, max(7, int(np.ceil(distinct_days * 0.2))))
    cutoff = end_date - pd.Timedelta(days=test_days - 1)
    train = featured.loc[featured["date"] < cutoff].copy()
    test = featured.loc[featured["date"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError(f"Unable to create a time-based split for {grain}.")

    predictions = test[
        ["date", *dimensions, "units_sold", "lag_7", "rolling_mean_28"]
    ].rename(columns={"units_sold": "actual"})
    predictions = predictions.rename(
        columns={"lag_7": "lag_7", "rolling_mean_28": "rolling_mean_28"}
    )

    if XGBRegressor is not None:
        train_x, test_x = _xgboost_features(train, test, dimensions)
        model = _new_xgboost_model()
        model.fit(train_x, train["units_sold"].to_numpy(dtype="float64"))
        predictions["xgboost"] = np.maximum(0, model.predict(test_x))
    elif require_xgboost:
        _new_xgboost_model()

    metric_rows: list[dict[str, Any]] = []
    _append_metrics(metric_rows, predictions, dimensions, grain)

    future = (
        featured.groupby(dimensions, sort=False, observed=True, dropna=False)
        .tail(1)[dimensions]
        .copy()
    )
    future["date"] = end_date + pd.Timedelta(days=1)
    future["units_sold"] = np.nan
    history = featured[["date", *dimensions, "units_sold"]]
    future_features = add_time_features(
        pd.concat([history, future], ignore_index=True), dimensions
    )
    future_features = future_features.loc[
        future_features["date"] == end_date + pd.Timedelta(days=1)
    ].copy()
    forecasts = future_features[
        ["date", *dimensions, "lag_7", "rolling_mean_28"]
    ].copy()
    forecasts = forecasts.rename(
        columns={
            "lag_7": "forecast_lag_7",
            "rolling_mean_28": "forecast_rolling_mean_28",
        }
    )

    if XGBRegressor is not None:
        full_x, future_x = _xgboost_features(featured, future_features, dimensions)
        final_model = _new_xgboost_model()
        final_model.fit(full_x, featured["units_sold"].to_numpy(dtype="float64"))
        forecasts["forecast_xgboost"] = np.maximum(0, final_model.predict(future_x))

    return predictions, forecasts, metric_rows


def run_analysis(
    orders_path: Path,
    reference_path: Path | None,
    snapshots_path: Path | None,
    output_dir: Path,
    *,
    date_column: str | None = None,
    pickup_column: str | None = None,
    product_column: str | None = None,
    quantity_column: str | None = None,
    holdout_days: int = 56,
    include_products: bool = False,
    require_xgboost: bool = False,
    max_panel_rows: int = MAX_PANEL_ROWS,
    product_top_path: Path | None = None,
) -> dict[str, Any]:
    """Run validation, aggregation, temporal evaluation, and output writing.

    Reads customer orders and optional reference/snapshot inputs, evaluates
    each available forecast level, and writes sales, metrics, predictions,
    next-day forecasts, descriptive summaries, and an audit summary to
    ``output_dir``. Forecast levels that exceed the panel size limit are
    skipped and recorded in the run summary.

    Args:
        orders_path (Path): Parquet file containing customer-order lines.
        reference_path (Path | None): Optional product taxonomy Parquet file.
        snapshots_path (Path | None): Optional product inventory snapshots.
        output_dir (Path): Directory for generated tables and summaries.
        date_column (str | None, optional): Order-date column override.
            Defaults to None.
        pickup_column (str | None, optional): Pickup-point column override.
            Defaults to None.
        product_column (str | None, optional): Product/EAN column override.
            Defaults to None.
        quantity_column (str | None, optional): Quantity column override.
            Defaults to None.
        holdout_days (int, optional): Maximum holdout duration. Defaults to 56.
        include_products (bool, optional): Whether to evaluate pickup-point/EAN
            series. This can create a large panel. Defaults to False.
        require_xgboost (bool, optional): Whether to fail if XGBoost is missing.
            Defaults to False.
        max_panel_rows (int, optional): Maximum dense panel size per level.
            Defaults to 5_000_000.
        product_top_path (Path | None, optional): Optional product-top Parquet
            input for the top-status summary. Defaults to None.

    Raises:
        ValueError: If required input columns are missing or no valid order
            lines remain.
        RuntimeError: If no forecast levels can be evaluated or XGBoost is
            required but unavailable.

    Returns:
        dict[str, Any]: Audit information including row counts, date range,
        forecast levels, skipped levels, and XGBoost availability.
    """
    # Keep the optional taxonomy separate so forecasts can still run without it.
    orders = pd.read_parquet(orders_path)
    reference = (
        pd.read_parquet(reference_path)
        if reference_path is not None and reference_path.exists()
        else None
    )
    # Validate once up front; all downstream summaries and forecasts use these lines.
    lines, audit = prepare_order_lines(
        orders,
        date_column=date_column,
        pickup_column=pickup_column,
        product_column=product_column,
        quantity_column=quantity_column,
    )
    if lines.empty:
        raise ValueError("No valid order lines remain after validation.")

    output_dir.mkdir(parents=True, exist_ok=True)
    daily_sales = aggregate_daily_sales(lines, reference)
    daily_sales.to_parquet(
        output_dir / "daily_sales_by_pickup_product.parquet", index=False
    )
    make_discount_summary(lines).to_csv(
        output_dir / "discount_summary.csv", index=False
    )
    # Snapshot summaries are descriptive side analyses, not features in the forecast.
    if snapshots_path is not None and snapshots_path.exists():
        snapshot_columns = [
            "snapshot_date",
            "ean_code",
            "quantity_put_on_sale_start_of_day",
            "quantity_sold",
            "quantity_end_sales",
            "new_price",
            "old_price",
            "date_type",
            "expiry_date",
        ]
        available_columns = set(pq.read_schema(snapshots_path).names)
        snapshots = pd.read_parquet(
            snapshots_path,
            columns=[
                column for column in snapshot_columns if column in available_columns
            ],
        )
        make_snapshot_sellthrough_summary(snapshots).to_csv(
            output_dir / "availability_discount_summary.csv", index=False
        )
        if product_top_path is not None and product_top_path.exists():
            top_columns = ["snapshot_date", "ean_code", "is_top"]
            top_items = pd.read_parquet(
                product_top_path,
                columns=[
                    column
                    for column in top_columns
                    if column in pq.read_schema(product_top_path).names
                ],
            )
            make_top_status_summary(snapshots, top_items).to_csv(
                output_dir / "top_status_summary.csv", index=False
            )

    # Evaluate aggregate levels by default; product-level series are opt-in due to size.
    scopes: list[tuple[str, list[str]]] = [("pickup_point", ["pickup_point"])]
    if "main_category" in daily_sales.columns:
        scopes.append(("pickup_point_category", ["pickup_point", "main_category"]))
    if "product_concept" in daily_sales.columns:
        scopes.append(("pickup_point_concept", ["pickup_point", "product_concept"]))
    if include_products:
        scopes.append(("pickup_point_product", ["pickup_point", "ean_code"]))

    all_predictions: list[pd.DataFrame] = []
    all_forecasts: list[pd.DataFrame] = []
    all_metrics: list[dict[str, Any]] = []
    skipped_levels: list[dict[str, str]] = []
    for grain, dimensions in scopes:
        level_sales = daily_sales
        if grain == "pickup_point_concept":
            # Restrict concept panels to recent history to control their dense row count.
            recent_cutoff = daily_sales["date"].max() - pd.Timedelta(
                days=CONCEPT_LOOKBACK_DAYS - 1
            )
            level_sales = daily_sales.loc[daily_sales["date"] >= recent_cutoff]

        daily = level_sales.groupby(
            ["date", *dimensions],
            as_index=False,
            observed=True,
            dropna=False,
        ).agg(units_sold=("units_sold", "sum"))
        try:
            panel = build_daily_panel(daily, dimensions, max_rows=max_panel_rows)
        except PanelSizeLimitError as exc:
            # Skip only this grain and keep the reason in the final run summary.
            LOGGER.warning("Skipping %s forecasts: %s", grain, exc)
            skipped_levels.append({"grain": grain, "reason": str(exc)})
            continue
        featured = add_time_features(panel, dimensions)
        predictions, forecasts, metrics = _evaluate_level(
            featured,
            dimensions,
            grain,
            holdout_days=holdout_days,
            require_xgboost=require_xgboost,
        )
        predictions.insert(0, "grain", grain)
        forecasts.insert(0, "grain", grain)
        all_predictions.append(predictions)
        all_forecasts.append(forecasts)
        all_metrics.extend(metrics)

    if not all_predictions:
        raise RuntimeError("No forecast levels fit within the daily panel row limit.")

    # Keep detailed holdout predictions and aggregate scores in separate outputs.
    predictions_frame = pd.concat(all_predictions, ignore_index=True)
    forecasts_frame = pd.concat(all_forecasts, ignore_index=True)
    metrics_frame = pd.DataFrame(all_metrics)
    predictions_frame.to_parquet(output_dir / "test_predictions.parquet", index=False)
    forecasts_frame.to_parquet(output_dir / "next_day_forecasts.parquet", index=False)
    metrics_frame.to_csv(output_dir / "forecast_metrics.csv", index=False)

    # Record which requested levels actually ran so skipped levels are explicit.
    audit.update(
        {
            "first_order_date": lines["date"].min().date().isoformat(),
            "last_order_date": lines["date"].max().date().isoformat(),
            "forecast_levels": [
                grain
                for grain, _ in scopes
                if grain not in {item["grain"] for item in skipped_levels}
            ],
            "skipped_forecast_levels": skipped_levels,
            "concept_history_window_days": (
                CONCEPT_LOOKBACK_DAYS
                if "pickup_point_concept" in [grain for grain, _ in scopes]
                else None
            ),
            "xgboost_available": XGBRegressor is not None,
        }
    )
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as file:
        json.dump(audit, file, indent=2)

    LOGGER.info("Saved workstream 3 outputs to %s", output_dir)
    if XGBRegressor is None:
        LOGGER.warning(
            "XGBoost was unavailable. The run includes lag-7 and rolling-mean "
            "baselines only; install xgboost to compare the boosted model."
        )
    return audit


def _parse_args() -> argparse.Namespace:
    """Define and parse command-line options for the forecasting script.

    Returns:
        argparse.Namespace: Parsed paths, column overrides, and run options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE if DEFAULT_REFERENCE.exists() else None,
    )
    parser.add_argument(
        "--snapshots",
        type=Path,
        default=DEFAULT_SNAPSHOTS if DEFAULT_SNAPSHOTS.exists() else None,
    )
    parser.add_argument(
        "--product-top",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "raw"
        / "product_top_bruxelles_2024-01_2026-08.parquet",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--date-column")
    parser.add_argument("--pickup-column")
    parser.add_argument("--product-column")
    parser.add_argument("--quantity-column")
    parser.add_argument("--holdout-days", type=int, default=56)
    parser.add_argument("--max-panel-rows", type=int, default=MAX_PANEL_ROWS)
    parser.add_argument(
        "--include-products",
        action="store_true",
        help="Also evaluate pickup-point-by-EAN forecasts; may use much more memory.",
    )
    parser.add_argument(
        "--require-xgboost",
        action="store_true",
        help="Fail rather than run baselines if XGBoost is not installed.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the forecast workflow using command-line arguments."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args()
    run_analysis(
        args.orders,
        args.reference,
        args.snapshots,
        args.output,
        date_column=args.date_column,
        pickup_column=args.pickup_column,
        product_column=args.product_column,
        quantity_column=args.quantity_column,
        holdout_days=args.holdout_days,
        include_products=args.include_products,
        require_xgboost=args.require_xgboost,
        max_panel_rows=args.max_panel_rows,
        product_top_path=args.product_top,
    )


if __name__ == "__main__":
    main()
