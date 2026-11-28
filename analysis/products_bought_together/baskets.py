"""Prepare eligible order lines and validated product baskets.

This module normalizes dates, applies order-line eligibility rules, prepares
product taxonomy mappings, and constructs one validated basket per order.
"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Input normalization and eligibility
# ---------------------------------------------------------------------------


def load_snapshot_category_pairs(
    snapshot_path: Path, batch_size: int, end_exclusive=None
) -> pd.DataFrame:
    """Load unique, non-null EAN/category pairs from a snapshot Parquet file.

    Args:
        snapshot_path: Parquet file containing ``ean_code`` and ``category``.
        batch_size: Positive number of rows to read per batch.
        end_exclusive: Optional date cutoff for snapshot observations.

    Returns:
        A sorted DataFrame of distinct EAN/category pairs.

    Raises:
        FileNotFoundError: If the snapshot file does not exist.
        ValueError: If the batch size or required columns are invalid.
    """
    if batch_size < 1:
        raise ValueError("Snapshot category batch size must be positive.")

    if not snapshot_path.exists():
        raise FileNotFoundError(f"Snapshot input does not exist: {snapshot_path}")

    parquet = pq.ParquetFile(snapshot_path)
    required_columns = {"ean_code", "category"}
    if end_exclusive is not None:
        required_columns.add("snapshot_date")

    if not required_columns.issubset(parquet.schema_arrow.names):
        raise ValueError("Snapshot input lacks EAN or category columns.")

    category_pairs = set()
    columns = ["ean_code", "category"]
    if end_exclusive is not None:
        columns.append("snapshot_date")

    for batch in parquet.iter_batches(
        columns=columns, batch_size=batch_size, use_threads=True
    ):
        frame = batch.to_pandas()
        if end_exclusive is not None:
            dates = normalize_calendar_day(frame["snapshot_date"])
            if dates.isna().any():
                raise ValueError("Snapshot dates must be valid when freezing taxonomy.")

            frame = frame.loc[dates.lt(pd.Timestamp(end_exclusive))]

        frame = frame[["ean_code", "category"]].dropna()
        frame = frame.drop_duplicates(["ean_code", "category"])
        category_pairs.update(frame.itertuples(index=False, name=None))

    ordered_pairs = sorted(category_pairs)
    return pd.DataFrame(ordered_pairs, columns=["ean_code", "category"])


def normalize_calendar_day(values: pd.Series) -> pd.Series:
    """Convert dates to timezone-naive calendar days without shifting the date.

    Args:
        values: Series containing parseable date or timestamp values.

    Returns:
        A datetime Series floored to days; unparseable values become ``NaT``.
    """
    parsed = pd.to_datetime(values, errors="coerce")
    if parsed.dt.tz is not None:
        # Match Stream 1: drop timezone metadata without shifting the calendar date.
        parsed = parsed.dt.tz_localize(None)

    return parsed.dt.floor("D")


def clean_customer_order_lines(
    order_lines: pd.DataFrame,
    *,
    filter_dlc_expiry: bool,
    filter_ddm_expiry: bool,
    ddm_grace_days: int,
    filter_discounted_price: bool,
    filter_positive_quantity: bool,
) -> tuple[pd.DataFrame, dict]:
    """Apply order eligibility filters and summarize exclusions.

    Dates, order and EAN keys, expiry rules, prices and positive quantities are
    checked on a copy. Exclusion counts can overlap; the union records the
    actual number of removed rows.

    Args:
        order_lines: Raw order lines with the required key, date and price fields.
        filter_dlc_expiry: Whether to exclude expired DLC products.
        filter_ddm_expiry: Whether to exclude DDM products past their grace period.
        ddm_grace_days: Number of days allowed after a DDM expiry date.
        filter_discounted_price: Whether to require a positive discounted price.
        filter_positive_quantity: Whether to require a positive quantity.

    Returns:
        A tuple of eligible lines and an aggregate exclusion-count dictionary.

    Raises:
        ValueError: If required input columns are missing.
    """
    required_columns = {
        "order_id",
        "ean_code",
        "order_datetime",
        "pick_up_date",
        "expiry_date",
        "date_type",
        "quantity",
        "new_price",
        "old_price",
    }
    missing_columns = required_columns.difference(order_lines.columns)
    if missing_columns:
        raise ValueError(
            f"Customer orders are missing required columns: {sorted(missing_columns)}"
        )

    cleaned = order_lines.copy()
    cleaned["order_date"] = normalize_calendar_day(cleaned["order_datetime"])
    cleaned["pick_up_date"] = normalize_calendar_day(cleaned["pick_up_date"])
    cleaned["expiry_date"] = normalize_calendar_day(cleaned["expiry_date"])
    date_type = cleaned["date_type"].astype("string").str.strip().str.upper()

    # Evaluate all eligibility masks independently so overlapping exclusions
    # remain visible alongside the total excluded-row union.
    valid_dates = cleaned["order_date"].notna() & cleaned["expiry_date"].notna()
    valid_keys = cleaned["order_id"].notna() & cleaned["ean_code"].notna()
    valid_dlc = ~(
        date_type.eq("DLC") & (cleaned["order_date"] > cleaned["expiry_date"])
    )
    valid_ddm = ~(
        date_type.eq("DDM")
        & (
            cleaned["order_date"]
            > cleaned["expiry_date"] + pd.Timedelta(days=ddm_grace_days)
        )
    )
    valid_price = cleaned["new_price"].gt(0) & cleaned["new_price"].lt(
        cleaned["old_price"]
    )
    valid_quantity = cleaned["quantity"].gt(0)
    keep = valid_dates & valid_keys
    for enabled, mask in (
        (filter_dlc_expiry, valid_dlc),
        (filter_ddm_expiry, valid_ddm),
        (filter_discounted_price, valid_price),
        (filter_positive_quantity, valid_quantity),
    ):
        if enabled:
            keep &= mask

    exclusions = {
        "input_order_lines": int(len(cleaned)),
        "invalid_or_missing_order_or_product_key_rows": int((~valid_keys).sum()),
        "unparseable_order_or_expiry_date_rows": int((~valid_dates).sum()),
        "expired_dlc_rows": int((~valid_dlc).sum()),
        "expired_ddm_rows": int((~valid_ddm).sum()),
        "invalid_price_rows": int((~valid_price).sum()),
        "nonpositive_quantity_rows": int((~valid_quantity).sum()),
        "excluded_order_lines_union": int((~keep).sum()),
        "eligible_order_lines": int(keep.sum()),
    }
    return cleaned.loc[keep].copy(), exclusions


# ---------------------------------------------------------------------------
# Taxonomy mapping and validated basket construction
# ---------------------------------------------------------------------------


def prepare_product_taxonomy(
    product_reference: pd.DataFrame, snapshot_categories: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Validate catalog EANs and fill missing categories only when unambiguous.

    Args:
        product_reference: Catalog with unique EAN, concept and category fields.
        snapshot_categories: EAN/category observations used for imputation.

    Returns:
        A tuple of the mapped taxonomy DataFrame and an imputation audit dict.

    Raises:
        ValueError: If required columns or unique, non-null catalog keys are absent.
    """
    required_catalog_columns = {"ean_code", "product_concept", "main_category"}
    if not required_catalog_columns.issubset(product_reference.columns):
        raise ValueError("Product reference lacks required taxonomy columns.")

    if product_reference["ean_code"].isna().any():
        raise ValueError("Product reference contains missing EAN keys.")

    if product_reference["ean_code"].duplicated().any():
        raise ValueError(
            "Product reference EAN must be unique before the taxonomy join."
        )

    if not {"ean_code", "category"}.issubset(snapshot_categories.columns):
        raise ValueError("Snapshot category lookup lacks required columns.")

    taxonomy = product_reference[
        ["ean_code", "product_concept", "main_category"]
    ].copy()
    missing_category_before = int(taxonomy["main_category"].isna().sum())
    category_pairs = (
        snapshot_categories[["ean_code", "category"]]
        .dropna(subset=["ean_code", "category"])
        .drop_duplicates()
    )
    # Fill missing labels only when snapshots agree on exactly one category per EAN.
    categories_per_ean = category_pairs.groupby("ean_code")["category"].size()
    unambiguous_eans = categories_per_ean[categories_per_ean.eq(1)].index
    category_lookup = category_pairs.loc[
        category_pairs["ean_code"].isin(unambiguous_eans)
    ].set_index("ean_code")["category"]
    conflicting_eans = categories_per_ean[categories_per_ean.gt(1)].index
    fillable = taxonomy["main_category"].isna()
    taxonomy["main_category"] = taxonomy["main_category"].fillna(
        taxonomy["ean_code"].map(category_lookup).astype("string")
    )
    report = {
        "product_reference_rows": int(len(taxonomy)),
        "unique_reference_eans": int(taxonomy["ean_code"].nunique()),
        "missing_product_concept_rows": int(taxonomy["product_concept"].isna().sum()),
        "missing_main_category_before_imputation": missing_category_before,
        "main_categories_imputed_from_unambiguous_snapshots": int(
            (fillable & taxonomy["main_category"].notna()).sum()
        ),
        "missing_main_category_after_imputation": int(
            taxonomy["main_category"].isna().sum()
        ),
        "snapshot_eans_with_conflicting_categories": int(len(conflicting_eans)),
    }
    return taxonomy, report


def build_order_baskets(
    eligible_lines: pd.DataFrame,
    product_reference: pd.DataFrame,
    snapshot_categories: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Construct one metadata row per order and one presence row per order/EAN.

    Args:
        eligible_lines: Clean order lines containing order, EAN and quantity.
        product_reference: Catalog used for the validated taxonomy join.
        snapshot_categories: EAN/category observations used for imputation.

    Returns:
        Basket metadata, deduplicated item rows with taxonomy, and coverage
        statistics, in that order.

    Raises:
        ValueError: If basket keys, order metadata or taxonomy are invalid.
        AssertionError: If deduplication or basket-count invariants fail.
    """
    if eligible_lines[["order_id", "ean_code"]].isna().any().any():
        raise ValueError("Eligible basket lines cannot have missing order or EAN keys.")

    order_invariants = [
        column
        for column in (
            "user_id",
            "order_date",
            "pick_up_date",
            "pickup_point",
            "timeslot",
        )
        if column in eligible_lines.columns
    ]
    inconsistency_counts = {}
    for column in order_invariants:
        distinct_values = eligible_lines.groupby("order_id", sort=False)[
            column
        ].nunique(dropna=False)
        inconsistent_orders = int(distinct_values.gt(1).sum())
        inconsistency_counts[column] = inconsistent_orders
        if inconsistent_orders:
            raise ValueError(
                f"order_id maps to multiple {column} values for "
                f"{inconsistent_orders} orders; basket grain is not validated."
            )

    basket_metadata = eligible_lines.groupby(
        "order_id", as_index=False, sort=False
    ).agg(order_date=("order_date", "min"))
    # Keep one presence record per order/EAN; quantity is retained for audit only.
    basket_items = eligible_lines.groupby(
        ["order_id", "ean_code"], as_index=False, sort=False
    ).agg(
        quantity=("quantity", "sum"),
        source_line_count=("ean_code", "size"),
    )
    duplicate_pairs = int(basket_items["source_line_count"].gt(1).sum())
    collapsed_lines = int(len(eligible_lines) - len(basket_items))

    taxonomy, taxonomy_prep_report = prepare_product_taxonomy(
        product_reference, snapshot_categories
    )
    basket_items = basket_items.merge(
        taxonomy,
        on="ean_code",
        how="left",
        validate="many_to_one",
        indicator="_taxonomy_match",
    )
    unmatched = basket_items["_taxonomy_match"].eq("left_only")
    coverage = {
        "eligible_orders": int(basket_metadata["order_id"].nunique()),
        "basket_item_pairs_after_deduplication": int(len(basket_items)),
        "duplicate_order_ean_pairs_collapsed": duplicate_pairs,
        "duplicate_source_lines_collapsed": collapsed_lines,
        "unmatched_basket_item_pairs": int(unmatched.sum()),
        "unmatched_distinct_eans": int(
            basket_items.loc[unmatched, "ean_code"].nunique()
        ),
        "basket_item_pairs_with_product_concept": int(
            basket_items["product_concept"].notna().sum()
        ),
        "basket_item_pairs_with_main_category": int(
            basket_items["main_category"].notna().sum()
        ),
        "orders_with_at_least_one_product_concept": int(
            basket_items.loc[
                basket_items["product_concept"].notna(), "order_id"
            ].nunique()
        ),
        "orders_with_at_least_one_main_category": int(
            basket_items.loc[
                basket_items["main_category"].notna(), "order_id"
            ].nunique()
        ),
        "order_key_consistency_checks": inconsistency_counts,
        "taxonomy_preparation": taxonomy_prep_report,
    }
    if basket_items.duplicated(["order_id", "ean_code"]).any():
        raise AssertionError("Basket construction left duplicate order/EAN pairs.")

    if len(basket_metadata) != basket_items["order_id"].nunique():
        raise AssertionError("Basket metadata and basket-item order counts disagree.")

    return basket_metadata, basket_items, coverage


def validate_order_key_metadata(order_lines: pd.DataFrame) -> dict:
    """Check whether non-null order IDs identify consistent checkout metadata.

    Args:
        order_lines: Raw lines containing ``order_id`` and any available
            customer, date, pickup-point or timeslot fields.

    Returns:
        Aggregate missing-key, distinct-order and per-field inconsistency counts.

    Raises:
        ValueError: If ``order_id`` is absent or metadata conflicts within an order.
    """
    if "order_id" not in order_lines.columns:
        raise ValueError("Customer orders lack the candidate order_id basket key.")

    keyed_lines = order_lines.loc[order_lines["order_id"].notna()].copy()
    if "order_datetime" in keyed_lines.columns:
        keyed_lines["order_date"] = normalize_calendar_day(
            keyed_lines["order_datetime"]
        )

    if "pick_up_date" in keyed_lines.columns:
        keyed_lines["pick_up_date"] = normalize_calendar_day(
            keyed_lines["pick_up_date"]
        )

    invariant_columns = [
        column
        for column in (
            "user_id",
            "order_date",
            "pick_up_date",
            "pickup_point",
            "timeslot",
        )
        if column in keyed_lines.columns
    ]
    consistency = {}
    for column in invariant_columns:
        distinct_values = keyed_lines.groupby("order_id", sort=False)[column].nunique(
            dropna=False
        )
        consistency[column] = int(distinct_values.gt(1).sum())

    inconsistent = {column: count for column, count in consistency.items() if count}
    if inconsistent:
        raise ValueError(
            "Raw order_id metadata is inconsistent across lines: "
            f"{inconsistent}; do not treat order_id as a validated basket key."
        )

    return {
        "raw_rows_with_missing_order_id": int(order_lines["order_id"].isna().sum()),
        "raw_distinct_nonnull_order_ids": int(keyed_lines["order_id"].nunique()),
        "inconsistent_order_counts_by_field": consistency,
    }
