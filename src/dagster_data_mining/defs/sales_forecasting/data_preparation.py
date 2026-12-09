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

    # ---- Business-context features derived from raw order columns ----
    # Expiry urgency: days from order date to expiry (DLC = hard limit).
    if "expiry_date" in orders.columns:
        expiry = calendar_dates(orders["expiry_date"])
        lines["days_to_expiry"] = (expiry - lines["date"]).dt.days
        lines["is_urgent"] = (
            lines["days_to_expiry"] <= settings.forecasting.urgent_expiry_days
        ).astype("int8")
    else:
        lines["days_to_expiry"] = np.nan
        lines["is_urgent"] = 0

    # Date type: DLC (use-by, hard) vs DDM (best-before, 90-day grace).
    if "date_type" in orders.columns:
        dt = orders["date_type"].astype("string").str.upper()
        lines["is_dlc"] = dt.eq("DLC").astype("int8")
        # Days past the DDM best-before date (0 for DLC or pre-DDM).
        if "expiry_date" in orders.columns:
            expiry = calendar_dates(orders["expiry_date"])
            lines["days_past_ddm"] = (
                (lines["date"] - expiry).dt.days.where(dt.eq("DDM"), 0).clip(lower=0)
            )
        else:
            lines["days_past_ddm"] = 0
    else:
        lines["is_dlc"] = 0
        lines["days_past_ddm"] = 0

    # Hot deal: discount above the configured threshold (workstream 3 asks
    # whether hot deals lift sales — this flag lets the model learn it).
    if "discount_pct" in lines.columns:
        lines["is_hot_deal"] = (
            lines["discount_pct"] >= settings.forecasting.hot_deal_threshold
        ).astype("int8")
    else:
        lines["is_hot_deal"] = 0

    # Regular client flag (loyalty proxy).
    if "regular_client" in orders.columns:
        lines["regular_client"] = orders["regular_client"].astype(bool).astype("int8")
    else:
        lines["regular_client"] = 0

    # Evening timeslot (most orders are 16:00-20:00; lunch slots differ).
    if "timeslot" in orders.columns:
        slot_hour = pd.to_numeric(
            orders["timeslot"].astype("string").str.slice(0, 2), errors="coerce"
        )
        lines["is_evening"] = (slot_hour >= 16).astype("int8")
    else:
        lines["is_evening"] = 1

    # Pass through identifiers for basket-level aggregation.
    for col in ("order_id", "user_id"):
        if col in orders.columns:
            lines[col] = orders[col]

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


def build_pickup_point_daily_features(lines: pd.DataFrame) -> pd.DataFrame:
    """Compute business-context features at the pickup-point x date level.

    These features capture demand-side signals that drive next-day sales at
    each pickup point: basket size, customer loyalty, discount depth, expiry
    urgency, and product variety. They are computed from order lines and are
    later merged into the forecast panel.

    Args:
        lines (pd.DataFrame): Valid order lines with derived business columns.

    Returns:
        pd.DataFrame: One row per (date, pickup_point) with feature columns.
    """
    group_cols = ["date", "pickup_point"]
    agg: dict[str, tuple[str, str]] = {
        "total_units": ("quantity", "sum"),
        "total_lines": ("quantity", "size"),
    }
    if "order_id" in lines.columns:
        agg["n_orders"] = ("order_id", "nunique")
    if "user_id" in lines.columns:
        agg["n_unique_customers"] = ("user_id", "nunique")
    if "discount_pct" in lines.columns:
        agg["mean_discount_pct"] = ("discount_pct", "mean")
        agg["max_discount_pct"] = ("discount_pct", "max")
    if "is_hot_deal" in lines.columns:
        agg["hot_deal_ratio"] = ("is_hot_deal", "mean")
    if "days_to_expiry" in lines.columns:
        agg["mean_days_to_expiry"] = ("days_to_expiry", "mean")
    if "is_urgent" in lines.columns:
        agg["urgent_sale_ratio"] = ("is_urgent", "mean")
    if "is_dlc" in lines.columns:
        agg["dlc_ratio"] = ("is_dlc", "mean")
    if "days_past_ddm" in lines.columns:
        agg["mean_days_past_ddm"] = ("days_past_ddm", "mean")
        agg["max_days_past_ddm"] = ("days_past_ddm", "max")
    if "regular_client" in lines.columns:
        agg["regular_client_ratio"] = ("regular_client", "mean")
    if "is_evening" in lines.columns:
        agg["evening_order_ratio"] = ("is_evening", "mean")
    agg["n_distinct_products"] = ("ean_code", "nunique")

    pp_daily = lines.groupby(
        group_cols, as_index=False, observed=True, dropna=False
    ).agg(**agg)
    # Basket size: units per order (guard against zero orders).
    if "n_orders" in pp_daily.columns:
        pp_daily["avg_basket_units"] = pp_daily["total_units"] / pp_daily[
            "n_orders"
        ].clip(lower=1)
    else:
        pp_daily["avg_basket_units"] = pp_daily["total_units"] / pp_daily[
            "total_lines"
        ].clip(lower=1)
    return pp_daily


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
    # Enrich with bio flag and pack size from product reference.
    if reference is not None and "bio" in reference.columns:
        ref_key = resolve_column(
            reference, None, PRODUCT_COLUMNS, "product reference key"
        )
        bio_map = reference[[ref_key, "bio"]].drop_duplicates(ref_key)
        bio_map = bio_map.rename(columns={ref_key: "ean_code"})
        bio_map["ean_code"] = bio_map["ean_code"].astype("string")
        bio_map["is_bio"] = bio_map["bio"].astype(bool).astype("int8")
        merged_taxonomies = merged_taxonomies.merge(
            bio_map[["ean_code", "is_bio"]], on="ean_code", how="left"
        )
        merged_taxonomies["is_bio"] = (
            merged_taxonomies["is_bio"].fillna(0).astype("int8")
        )
    else:
        merged_taxonomies["is_bio"] = 0
    if reference is not None and "unit_quantity" in reference.columns:
        ref_key = resolve_column(
            reference, None, PRODUCT_COLUMNS, "product reference key"
        )
        uq_map = reference[[ref_key, "unit_quantity"]].copy()
        uq_map = uq_map.rename(columns={ref_key: "ean_code"})
        uq_map["ean_code"] = uq_map["ean_code"].astype("string")
        uq_map["unit_quantity"] = pd.to_numeric(
            uq_map["unit_quantity"], errors="coerce"
        )
        # An EAN can appear with several pack sizes; take the mean (no
        # conflict rejection — pack size is an attribute, not a series key).
        uq_map = uq_map.groupby("ean_code", as_index=False)["unit_quantity"].mean()
        merged_taxonomies = merged_taxonomies.merge(uq_map, on="ean_code", how="left")
    else:
        merged_taxonomies["unit_quantity"] = np.nan
    return merged_taxonomies


def build_pickup_order_daily_features(pickup_orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned pickup-point orders to (date, pickup_point) features.

    The pickup-orders table is a separate, much larger order stream than
    customer_orders (EAN-level rows of quantity_ordered / n_orders / new_price
    per order_date x pickup_point x ean_code, with ~10x the volume and ~11
    months of extra history). Aggregated to pickup-point x date it adds
    order-flow signal the customer-orders panel does not have. As with the
    other same-day context features, only LAGGED versions of these columns
    may be used as model features (the lagging happens in
    ``add_time_features``).

    Args:
        pickup_orders (pd.DataFrame): Cleaned pickup-point orders (output of
            the ``prep_pickup_orders`` data-quality asset).

    Returns:
        pd.DataFrame: One row per (date, pickup_point) with po_* columns.
    """
    df = pickup_orders.copy()
    date_col = resolve_column(df, None, DATE_COLUMNS, "pickup-order date")
    pickup_col = resolve_column(df, None, PICKUP_COLUMNS, "pickup point")
    product_col = resolve_column(df, None, PRODUCT_COLUMNS, "product")
    df["date"] = calendar_dates(df[date_col])
    df["pickup_point"] = df[pickup_col].astype("string")
    df["_qty"] = pd.to_numeric(
        df["quantity_ordered"] if "quantity_ordered" in df.columns else 0,
        errors="coerce",
    ).fillna(0.0)
    df["_price"] = pd.to_numeric(
        df["new_price"] if "new_price" in df.columns else np.nan, errors="coerce"
    )
    df["_value"] = df["_qty"] * df["_price"]

    agg: dict[str, tuple[str, str]] = {
        "po_quantity_ordered": ("_qty", "sum"),
        "po_n_eans": (product_col, "nunique"),
        # mean skips NaN, so this is the mean over rows with a valid price.
        "po_mean_price": ("_price", "mean"),
        "po_order_value": ("_value", "sum"),
    }
    if "n_orders" in df.columns:
        agg["po_n_orders"] = ("n_orders", "sum")

    po_daily = df.groupby(
        ["date", "pickup_point"], as_index=False, observed=True, dropna=False
    ).agg(**agg)
    return po_daily.drop(columns=[c for c in po_daily.columns if c.startswith("_")])


def build_main_category_daily_features(daily_sales: pd.DataFrame) -> pd.DataFrame:
    """Per (date, main_category) assortment/mix features from the order lines.

    Uses the taxonomy columns attached from the product reference
    (``is_bio``, ``unit_quantity``): how many EANs/concepts of the category
    sold, the bio share of the category's units, and the unit-weighted mean
    pack size of what sold. These are same-day context — only their LAGGED
    versions are valid model features (the lagging happens in
    ``add_time_features``), exactly like the pickup-point context features.

    Args:
        daily_sales (pd.DataFrame): Daily sales with ``ean_code``, taxonomy
            and ``units_sold`` columns (output of ``aggregate_daily_sales``).

    Returns:
        pd.DataFrame: One row per (date, main_category) with mc_* columns.
    """
    df = daily_sales.dropna(subset=["main_category"]).copy()
    df["_bio_units"] = df["units_sold"] * df["is_bio"].fillna(0)
    uq = (
        pd.to_numeric(df["unit_quantity"], errors="coerce")
        if "unit_quantity" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    df["_uq_weighted"] = uq * df["units_sold"]
    df["_uq_units"] = df["units_sold"].where(uq.notna(), 0.0)
    agg: dict[str, tuple[str, str]] = {
        "mc_n_eans_sold": ("ean_code", "nunique"),
        "mc_bio_units": ("_bio_units", "sum"),
        "mc_units": ("units_sold", "sum"),
        "mc_uq_weighted": ("_uq_weighted", "sum"),
        "mc_uq_units": ("_uq_units", "sum"),
    }
    if "product_concept" in df.columns:
        agg["mc_n_concepts_sold"] = ("product_concept", "nunique")
    out = df.groupby(
        ["date", "main_category"], as_index=False, observed=True, dropna=False
    ).agg(**agg)
    out["mc_bio_unit_share"] = out["mc_bio_units"] / out["mc_units"].replace(0, np.nan)
    out["mc_mean_unit_qty_sold"] = out["mc_uq_weighted"] / out["mc_uq_units"].where(
        out["mc_uq_units"] > 0
    )
    return out.drop(
        columns=["mc_bio_units", "mc_units", "mc_uq_weighted", "mc_uq_units"]
    )


def build_main_category_static_features(reference: pd.DataFrame) -> pd.DataFrame:
    """Static per-main-category attributes from the product reference.

    Catalog size, bio share of the catalog, and mean pack size per category.
    Reference data is known in advance, so these are valid model features
    WITHOUT lagging (unlike the same-day mix features above).

    Args:
        reference (pd.DataFrame): Cleaned product reference.

    Returns:
        pd.DataFrame: One row per main_category with mc_* columns.
    """
    ref_key = resolve_column(reference, None, PRODUCT_COLUMNS, "product reference key")
    ref = reference.copy()
    ref["ean_code"] = ref[ref_key].astype("string")
    ref = ref.dropna(subset=["main_category"])
    agg: dict[str, tuple[str, str]] = {"mc_catalog_size": ("ean_code", "nunique")}
    if "product_concept" in ref.columns:
        agg["mc_n_concepts"] = ("product_concept", "nunique")
    if "bio" in ref.columns:
        ref["_is_bio"] = ref["bio"].astype(bool).fillna(False).astype("int8")
        agg["mc_bio_catalog_share"] = ("_is_bio", "mean")
    if "unit_quantity" in ref.columns:
        ref["_uq"] = pd.to_numeric(ref["unit_quantity"], errors="coerce")
        agg["mc_mean_unit_qty_catalog"] = ("_uq", "mean")
    if "unit" in ref.columns:
        ref["_unit"] = ref["unit"].astype("string")
        agg["mc_pct_kg"] = ("_unit", lambda s: (s == "kg").mean())
        agg["mc_pct_l"] = ("_unit", lambda s: (s == "l").mean())
    out = ref.groupby("main_category", as_index=False, observed=True).agg(**agg)
    return out.drop(columns=[c for c in out.columns if c.startswith("_")])


def build_pickup_point_static_features(
    pp_daily_features: pd.DataFrame, asof: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Static per-pickup-point attributes from the daily pp features.

    Unlike the reference statics, these are derived from OBSERVED HISTORY, so
    they are only leakage-free if computed on data up to ``asof`` (the
    training cutoff): pass the temporal-split cutoff in training/evaluation
    and None (all history) at inference/serving time. Constant per pickup
    point, so they are used UNLAGGED and carried into forecast rows by
    ``model.carry_static_columns``.

    Args:
        pp_daily_features (pd.DataFrame): Output of
            ``build_pickup_point_daily_features`` (one row per date x pickup
            point).
        asof (pd.Timestamp | None): If set, only rows with ``date < asof``
            contribute.

    Returns:
        pd.DataFrame: One row per pickup_point with pp_static_* columns.
    """
    df = pp_daily_features
    if asof is not None:
        df = df.loc[df["date"] < asof]
    if df.empty:
        return pd.DataFrame(columns=["pickup_point"])
    g = df.groupby("pickup_point", observed=True, dropna=False)
    out = pd.DataFrame(
        {
            "pp_static_mean_daily_units": g["total_units"].mean(),
            "pp_static_mean_daily_orders": g["n_orders"].mean()
            if "n_orders" in df
            else np.nan,
            "pp_static_customers": g["n_unique_customers"].sum()
            if "n_unique_customers" in df
            else np.nan,
            "pp_static_pct_evening": g["evening_order_ratio"].mean()
            if "evening_order_ratio" in df
            else np.nan,
            "pp_static_pct_regular": g["regular_client_ratio"].mean()
            if "regular_client_ratio" in df
            else np.nan,
            "pp_static_mean_discount": g["mean_discount_pct"].mean()
            if "mean_discount_pct" in df
            else np.nan,
            "pp_static_age_days": (df["date"].max() - g["date"].min()).dt.days,
        }
    ).reset_index()
    return out


def build_daily_supply_features(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Compute day-level supply/availability features from product snapshots.

    These capture the overall supply environment each day (how much stock was
    put on sale, how much sold out, average discount on shelf) which affects
    demand patterns at every pickup point. Merged into the panel on ``date``.

    Args:
        snapshots (pd.DataFrame): Cleaned product snapshots.

    Returns:
        pd.DataFrame: One row per snapshot_date with supply feature columns.
    """
    df = snapshots.copy()
    df["date"] = calendar_dates(df["snapshot_date"])
    start = pd.to_numeric(df["quantity_put_on_sale_start_of_day"], errors="coerce")
    sold = pd.to_numeric(df["quantity_sold"], errors="coerce")
    end = pd.to_numeric(df["quantity_end_sales"], errors="coerce")
    new_p = pd.to_numeric(df["new_price"], errors="coerce")
    old_p = pd.to_numeric(df["old_price"], errors="coerce")

    df["_start"] = start
    df["_sold"] = sold
    df["_end"] = end
    df["_discount"] = 1 - new_p.div(old_p.replace(0, np.nan))
    df["_stockout"] = ((sold > 0) & (end == 0)).astype("int8")
    df["_no_stock"] = (start <= 0).astype("int8")

    daily = df.groupby("date", as_index=False).agg(
        day_total_stock=("_start", "sum"),
        day_total_sold=("_sold", "sum"),
        day_n_products=("ean_code", "nunique"),
        day_stockout_rate=("_stockout", "mean"),
        day_no_stock_rate=("_no_stock", "mean"),
        day_mean_discount=("_discount", "mean"),
    )
    daily["day_sell_through"] = daily["day_total_sold"] / daily["day_total_stock"].clip(
        lower=1
    )
    return daily.drop(
        columns=[c for c in daily.columns if c.startswith("_")], errors="ignore"
    )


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


CONCEPT_LOOKBACK_DAYS = settings.forecasting.concept_lookback_days


def prepare_grain_features(
    daily_sales: pd.DataFrame,
    pp_features: pd.DataFrame | None,
    supply_features: pd.DataFrame | None,
    grain: str,
    dimensions: list[str],
    *,
    po_features: pd.DataFrame | None = None,
    taxonomy_static: pd.DataFrame | None = None,
    pp_static: pd.DataFrame | None = None,
    concept_lookback_days: int = CONCEPT_LOOKBACK_DAYS,
    max_rows: int = MAX_PANEL_ROWS,
) -> pd.DataFrame:
    """Build the featured panel for one grain — the SINGLE preparation path.

    Shared by training (``forecast_evaluation``) and inference
    (``forecast_inference``) so both always see identical features: uploading
    new raw data and re-materializing the upstream assets is enough, there is
    no separate inference preparation to drift out of sync.

    Steps: optional concept-lookback window (``pickup_point_product_concept``
    only) -> daily aggregation to the grain -> dense panel -> merge
    pickup-point daily features (when the grain has a pickup_point dimension)
    -> merge pickup-order daily features (same condition, when available)
    -> merge main-category mix features (when the grain has a main_category
    dimension) + static per-category reference attributes (when available)
    -> merge static per-pickup-point attributes (when available)
    -> merge day-level supply features -> time features.

    Raises:
        PanelSizeLimitError: If the dense panel would exceed ``max_rows``.
    """
    from dagster_data_mining.defs.sales_forecasting.feature_engineering import (
        add_time_features,
    )

    level_sales = daily_sales
    if grain == "pickup_point_product_concept":
        recent_cutoff = daily_sales["date"].max() - pd.Timedelta(
            days=concept_lookback_days - 1
        )
        level_sales = daily_sales.loc[daily_sales["date"] >= recent_cutoff]

    daily = level_sales.groupby(
        ["date", *dimensions],
        as_index=False,
        observed=True,
        dropna=False,
    ).agg(units_sold=("units_sold", "sum"))

    # Rows with a missing series key (e.g. products with no main_category)
    # would form a "nan" series — every grain needs a known series, drop them.
    null_key = daily[dimensions].isna().any(axis=1)
    if null_key.any():
        per_dim = {d: int(daily[d].isna().sum()) for d in dimensions}
        logger.info(
            "[%s] dropping %d aggregated rows with a missing series key %s",
            grain,
            int(null_key.sum()),
            per_dim,
        )
        daily = daily.loc[~null_key]

    panel = build_daily_panel(daily, dimensions, max_rows=max_rows)

    # Business-context features (orders, discounts, expiry urgency, ...)
    # merged on date + pickup_point — only for grains with that dimension.
    if "pickup_point" in dimensions and pp_features is not None:
        panel = panel.merge(pp_features, on=["date", "pickup_point"], how="left")
    # Pickup-order stream features (po_* from the pickup-orders table), same
    # merge keys — lagged downstream like every other same-day context column.
    if "pickup_point" in dimensions and po_features is not None:
        panel = panel.merge(po_features, on=["date", "pickup_point"], how="left")
    # Main-category mix features (mc_* same-day context from the reference
    # taxonomy, lagged downstream) + static per-category reference attributes
    # (known in advance, used unlagged).
    if "main_category" in dimensions:
        panel = panel.merge(
            build_main_category_daily_features(level_sales),
            on=["date", "main_category"],
            how="left",
        )
        if taxonomy_static is not None:
            panel = panel.merge(taxonomy_static, on="main_category", how="left")
    # Static per-pickup-point attributes (constant per series, used unlagged).
    if "pickup_point" in dimensions and pp_static is not None:
        panel = panel.merge(pp_static, on="pickup_point", how="left")
    # Day-level supply features (from snapshots) merged on date.
    if supply_features is not None:
        panel = panel.merge(supply_features, on="date", how="left")

    return add_time_features(panel, dimensions)
