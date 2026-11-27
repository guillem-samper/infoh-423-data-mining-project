import logging

import numpy as np
import pandas as pd

from dagster_data_mining.defs.sales_forecasting.forecasting_utils import (
    calendar_dates,
    resolve_column,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

DATE_COLUMNS = settings.forecasting.date_columns
PICKUP_COLUMNS = settings.forecasting.pickup_columns
PRODUCT_COLUMNS = settings.forecasting.product_columns
QUANTITY_COLUMNS = settings.forecasting.quantity_columns

MAX_PANEL_ROWS = settings.forecasting.max_rows_panel
DDM_GRACE_DAYS = settings.forecasting.ddm_grace_days


class PanelSizeLimitError(ValueError):
    """Raised when a dense forecast panel exceeds its configured row budget."""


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

    # Ensure correct column names
    date_col = resolve_column(orders, date_column, DATE_COLUMNS, "order date")
    pickup_col = resolve_column(orders, pickup_column, PICKUP_COLUMNS, "pickup point")
    product_col = resolve_column(orders, product_column, PRODUCT_COLUMNS, "product")
    quantity_col = resolve_column(orders, quantity_column, QUANTITY_COLUMNS, "quantity")

    lines = pd.DataFrame(
        {
            "date": calendar_dates(orders[date_col]),
            "pickup_point": orders[pickup_col],
            "ean_code": orders[product_col].astype("string"),
            "quantity": pd.to_numeric(orders[quantity_col], errors="coerce"),
        }
    )
    lines["quantity"] = lines["quantity"].replace([np.inf, -np.inf], np.nan)

    # Discard rows with nan values
    valid = (
        lines["date"].notna()
        & lines["pickup_point"].notna()
        & lines["ean_code"].notna()
        & lines["quantity"].gt(0)
    )

    if "date_type" in orders.columns and "expiry_date" in orders.columns:
        date_type = orders["date_type"].astype("string").str.upper()
        expiry_date = calendar_dates(orders["expiry_date"])
        valid_dlc = ~(date_type.eq("DLC") & lines["date"].gt(expiry_date))
        valid_ddm = ~(
            date_type.eq("DDM")
            & lines["date"].gt(expiry_date + pd.Timedelta(days=DDM_GRACE_DAYS))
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


def _attach_taxonomy(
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

    reference_key = resolve_column(
        reference, None, PRODUCT_COLUMNS, "product reference key"
    )
    taxonomy_columns = [
        column
        for column in ("product_concept", "main_category")
        if column in reference.columns
    ]
    if not taxonomy_columns:
        logger.warning(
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
    merged_taxanomies = daily_sales.merge(
        taxonomy, on="ean_code", how="left", validate="many_to_one"
    )
    return merged_taxanomies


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

    bins = settings.forecasting.discount_bins
    labels = settings.forecasting.discount_labels
    priced = lines.copy()
    priced["discount_band"] = pd.cut(
        priced["discount_pct"], bins=bins, labels=labels, include_lowest=True
    )
    discounts = (
        priced.groupby("discount_band", observed=False)
        .agg(
            order_lines=("quantity", "size"),
            units_sold=("quantity", "sum"),
            mean_discount_pct=("discount_pct", "mean"),
        )
        .reset_index()
    )
    return discounts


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
    merged_taxonomies = _attach_taxonomy(daily_sales, reference)
    return merged_taxonomies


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

    # Estimate one row per group per day before creating potentially large date ranges.
    series_starts = daily_sales.groupby(
        dimensions, sort=False, observed=True, dropna=False
    )["date"].min()
    # Add one because both the first sale date and end_date are included.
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
        # Start each group's series at its first sale; don't invent earlier zeros.
        dates = pd.date_range(start_date, end_date, freq="D")
        series = pd.DataFrame({"date": dates})
        for dimension in dimensions:
            series[dimension] = group[dimension].iloc[0]
        # Join observed sales onto every date; absent sale dates get NaN temporarily.
        series = series.merge(
            group[["date", "units_sold"]],
            on="date",
            how="left",
            validate="one_to_one",
        )
        # For forecasting, a missing daily record is treated as zero observed sales.
        series["units_sold"] = series["units_sold"].fillna(0.0)
        panel_parts.append(series)

    # Combine the per-group daily series into one consistently ordered panel.
    return (
        pd.concat(panel_parts, ignore_index=True)
        .sort_values([*dimensions, "date"])
        .reset_index(drop=True)
    )
