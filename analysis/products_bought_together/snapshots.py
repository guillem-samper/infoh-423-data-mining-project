"""Summarize observed stock and price context for association items.

Functions:
    summarize_snapshot_period(snapshot_rows, ean_taxonomy, period, window_start,
        window_end) -> (DataFrame, dict[str, int])
    combine_snapshot_periods(monthly_contexts) -> DataFrame
"""

import pandas as pd

from analysis.products_bought_together.baskets import normalize_calendar_day


# ---------------------------------------------------------------------------
# Snapshot eligibility and period-level context
# ---------------------------------------------------------------------------

SNAPSHOT_CONTEXT_COLUMNS = [
    "ean_code",
    "snapshot_date",
    "quantity_put_on_sale_start_of_day",
    "new_price",
    "old_price",
    "expiry_date",
    "date_type",
]


def summarize_snapshot_period(
    snapshot_rows: pd.DataFrame,
    ean_taxonomy: pd.DataFrame,
    period: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Summarize observed stock and price by taxonomy item for one period.

    Args:
        snapshot_rows: Snapshot records with the required context columns.
        ean_taxonomy: Unique EAN mappings to concept and category.
        period: Label assigned to the resulting item summaries.
        window_start: Inclusive start of the snapshot window.
        window_end: Exclusive end of the snapshot window.

    Returns:
        A context DataFrame for each observed taxonomy item and an aggregate
        input, eligibility and product-day audit dictionary.

    Raises:
        ValueError: If required fields are missing or an EAN has multiple mappings.
    """
    missing = set(SNAPSHOT_CONTEXT_COLUMNS).difference(snapshot_rows.columns)
    if missing:
        raise ValueError(f"Snapshot data is missing columns: {sorted(missing)}")

    taxonomy_columns = {"ean_code", "product_concept", "main_category"}
    if not taxonomy_columns.issubset(ean_taxonomy.columns):
        raise ValueError(
            "EAN taxonomy requires product_concept and main_category columns."
        )

    taxonomy = ean_taxonomy[
        ["ean_code", "product_concept", "main_category"]
    ].drop_duplicates()
    if taxonomy["ean_code"].duplicated().any():
        raise ValueError("EAN taxonomy must map each product to at most one row.")

    rows = snapshot_rows[SNAPSHOT_CONTEXT_COLUMNS].copy()
    rows["snapshot_date"] = normalize_calendar_day(rows["snapshot_date"])
    rows["expiry_date"] = normalize_calendar_day(rows["expiry_date"])
    date_type = rows["date_type"].astype("string").str.strip().str.upper()
    in_window = rows["snapshot_date"].ge(pd.Timestamp(window_start)) & rows[
        "snapshot_date"
    ].lt(pd.Timestamp(window_end))
    valid_dates = rows["snapshot_date"].notna() & rows["expiry_date"].notna()
    valid_keys = rows["ean_code"].notna()
    valid_dlc = ~(date_type.eq("DLC") & rows["snapshot_date"].gt(rows["expiry_date"]))
    valid_ddm = ~(
        date_type.eq("DDM")
        & rows["snapshot_date"].gt(rows["expiry_date"] + pd.Timedelta(days=90))
    )
    valid_price = rows["new_price"].gt(0) & rows["new_price"].lt(rows["old_price"])
    eligible = (
        in_window & valid_dates & valid_keys & valid_dlc & valid_ddm & valid_price
    )
    clean_rows = rows.loc[eligible]

    if clean_rows.empty:
        empty_columns = [
            "taxonomy_level",
            "period",
            "item",
            "snapshot_days",
            "in_stock_days",
            "in_stock_rate",
            "mean_new_price",
            "mean_discount_rate",
            "new_price_sum",
            "discount_rate_sum",
        ]
        return pd.DataFrame(columns=empty_columns), {
            "snapshot_input_rows": int(len(rows)),
            "snapshot_rows_in_window": int(in_window.sum()),
            "valid_snapshot_rows": 0,
            "distinct_product_days": 0,
            "unmatched_product_days": 0,
        }

    # Collapse duplicate observations to product-days before aggregating to
    # taxonomy item-days, so each observed day gets one summary contribution.
    daily = clean_rows.groupby(
        ["snapshot_date", "ean_code"], as_index=False, sort=False
    ).agg(
        start_stock=("quantity_put_on_sale_start_of_day", "sum"),
        new_price=("new_price", "mean"),
        old_price=("old_price", "mean"),
    )
    daily["discount_rate"] = 1 - daily["new_price"] / daily["old_price"]
    mapped = daily.merge(
        taxonomy, on="ean_code", how="left", validate="many_to_one", indicator=True
    )
    unmatched_product_days = int(mapped["_merge"].eq("left_only").sum())
    output = []
    for level, item_column in (
        ("product_ean", "ean_code"),
        ("product_concept", "product_concept"),
        ("main_category", "main_category"),
    ):
        item_days = (
            mapped.dropna(subset=[item_column])
            .groupby(["snapshot_date", item_column], as_index=False, sort=False)
            .agg(
                start_stock=("start_stock", "sum"),
                new_price=("new_price", "mean"),
                old_price=("old_price", "mean"),
            )
        )
        if item_days.empty:
            continue

        item_days["in_stock"] = item_days["start_stock"].gt(0)
        item_days["discount_rate"] = 1 - item_days["new_price"] / item_days["old_price"]
        summary = (
            item_days.groupby(item_column, as_index=False, sort=False)
            .agg(
                snapshot_days=("snapshot_date", "size"),
                in_stock_days=("in_stock", "sum"),
                new_price_sum=("new_price", "sum"),
                discount_rate_sum=("discount_rate", "sum"),
            )
            .rename(columns={item_column: "item"})
        )
        summary["taxonomy_level"] = level
        summary["period"] = period
        summary["in_stock_rate"] = summary["in_stock_days"] / summary["snapshot_days"]
        summary["mean_new_price"] = summary["new_price_sum"] / summary["snapshot_days"]
        summary["mean_discount_rate"] = (
            summary["discount_rate_sum"] / summary["snapshot_days"]
        )
        output.append(summary)

    context = pd.concat(output, ignore_index=True) if output else pd.DataFrame()
    report = {
        "snapshot_input_rows": int(len(rows)),
        "snapshot_rows_in_window": int(in_window.sum()),
        "valid_snapshot_rows": int(len(clean_rows)),
        "distinct_product_days": int(len(daily)),
        "unmatched_product_days": unmatched_product_days,
    }
    return context, report


# ---------------------------------------------------------------------------
# Pooled context across validation months
# ---------------------------------------------------------------------------


def combine_snapshot_periods(monthly_contexts: list[pd.DataFrame]) -> pd.DataFrame:
    """Add pooled validation summaries while retaining monthly context.

    Args:
        monthly_contexts: Period summaries containing counts and price sums.

    Returns:
        Monthly and pooled rows, weighted by observed item-days. An empty
        input or collection of empty summaries remains empty.
    """
    if not monthly_contexts:
        return pd.DataFrame()

    monthly = pd.concat(monthly_contexts, ignore_index=True)
    if monthly.empty:
        return monthly
    # Pool sums and day counts rather than averaging monthly averages.
    pooled = monthly.groupby(
        ["taxonomy_level", "item"], as_index=False, sort=False
    ).agg(
        snapshot_days=("snapshot_days", "sum"),
        in_stock_days=("in_stock_days", "sum"),
        new_price_sum=("new_price_sum", "sum"),
        discount_rate_sum=("discount_rate_sum", "sum"),
    )
    pooled["period"] = "validation"
    pooled["in_stock_rate"] = pooled["in_stock_days"] / pooled["snapshot_days"]
    pooled["mean_new_price"] = pooled["new_price_sum"] / pooled["snapshot_days"]
    pooled["mean_discount_rate"] = pooled["discount_rate_sum"] / pooled["snapshot_days"]
    context = pd.concat([monthly, pooled], ignore_index=True)
    return context.drop(columns=["new_price_sum", "discount_rate_sum"])
