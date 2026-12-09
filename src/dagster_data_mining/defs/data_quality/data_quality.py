"""Data quality and availability assets.

Each ``clean_*`` asset applies a configurable set of cleaning rules to one raw
dataset (rules in ``[data_quality]`` of config.toml) and returns both the
cleaned DataFrame and per-rule issue counts in the Dagster metadata, so the
``report_data_quality`` asset can aggregate them into a single report.

Cleaning rules implemented:
- Date normalization (timezone-naive, floored to day)
- Expiry rules: DLC hard limit, DDM grace period (configurable), far-future
  expiry dates capped at order/snapshot date + max_reasonable_expiry_days
- Price rules: new_price must be > 0 and < old_price; old_price = 0 treated
  as missing and rows dropped
- Quantity rules: positive, capped at max_quantity
- Deduplication: duplicate keys resolved by max quantity (or first)
- Snapshot aggregation: duplicate (date, ean, branch) keys summed for
  quantities, averaged for prices
- Negative sold quantities kept but flagged (returns)
- Category normalization: snapshot category preferred over reference
- Reference imputation: missing category/unit/bio/unit_quantity filled from
  snapshots
"""

import json
import logging
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd
from dagster import AssetExecutionContext, Output, asset

from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

DQ = settings.data_quality
DDM_GRACE_DAYS = settings.forecasting.ddm_grace_days


def save_dataset_in_disk(df: pd.DataFrame, file_name: str) -> None:
    output_path = settings.paths.output_processed_tables / file_name
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
    except (OSError, ValueError, TypeError) as exc:
        logger.exception("Failed to save dataset to %s", output_path)
        raise RuntimeError(f"Unable to save dataset '{file_name}' to disk.") from exc


def _save_report_json(report: dict[str, Any], file_name: str) -> None:
    output_path = settings.paths.output_processed_tables / file_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)


# Business key used to count duplicate rows in each raw/clean table.
RAW_KEY_COLUMNS: dict[str, list[str]] = {
    "raw_customers": ["order_id", "ean_code"],
    "raw_pickup_orders": ["order_date", "pickup_point", "ean_code"],
    "raw_product_reference": ["ean_code"],
    "raw_product_snapshots": ["snapshot_date", "ean_code", "shop_branch"],
}
CLEAN_KEY_COLUMNS: dict[str, list[str]] = {
    "prep_customers": ["order_id", "ean_code"],
    "prep_pickup_orders": ["order_date", "pickup_point", "ean_code"],
    "prep_product_reference": ["ean_code"],
    "prep_product_snapshots": ["snapshot_date", "ean_code", "shop_branch"],
}

# Allowed expiry-type values; anything else (incl. missing) is invalid.
ALLOWED_DATE_TYPES = {"DLC", "DDM"}

# Each cleaning rule is classified by the type of operation it performs:
#   removed    — record excluded from the cleaned dataset
#   aggregated — multiple records combined into one
#   corrected  — record retained but with a modified value (capped, imputed, ...)
#   info       — audit/reporting count only; the rule itself changes no row
RULE_CATEGORY: dict[str, str] = {
    "duplicate_lines_removed": "removed",
    "duplicate_ean_removed": "removed",
    "expired_dlc_removed": "removed",
    "expired_ddm_removed": "removed",
    "bad_price_removed": "removed",
    "missing_price_removed": "removed",
    "nonpositive_price_removed": "removed",
    "nonpositive_qty_removed": "removed",
    "nonpositive_quantity_removed": "removed",
    "invalid_date_removed": "removed",
    "unknown_date_type_removed": "removed",
    "missing_expiry_date_removed": "removed",
    "missing_pickup_date_removed": "removed",
    "pickup_before_order_removed": "removed",
    "duplicate_keys_aggregated": "aggregated",
    "far_future_expiry_capped": "corrected",
    "quantity_capped": "corrected",
    "sold_capped_at_start": "corrected",
    "end_capped_at_start": "corrected",
    "negative_start_stock_corrected": "corrected",
    "category_changed_from_snapshot": "corrected",
    "category_variants_merged": "corrected",
    "concept_variants_merged": "corrected",
    "bio_imputed_true": "corrected",
    "unit_quantity_outliers_capped": "corrected",
}
CATEGORY_LABELS = {
    "removed": "Removed",
    "aggregated": "Aggregated",
    "corrected": "Corrected",
    "info": "Reported only",
}
CATEGORY_COLORS = {
    "removed": "#b91c1c",
    "aggregated": "#d97706",
    "corrected": "#5f8b57",
    "info": "#6b7280",
}

_RULE_LABELS = {
    "duplicate_lines_removed": "duplicate order lines removed",
    "duplicate_ean_removed": "duplicate EAN rows removed",
    "duplicate_keys_aggregated": "duplicate keys aggregated",
    "far_future_expiry_capped": "far-future expiry capped",
    "quantity_capped": "quantity capped",
    "expired_dlc_removed": "DLC sold after expiry removed",
    "expired_ddm_removed": "DDM sold past grace removed",
    "bad_price_removed": "invalid price removed",
    "missing_price_removed": "missing price removed",
    "nonpositive_price_removed": "non-positive price removed",
    "nonpositive_qty_removed": "non-positive quantity removed",
    "nonpositive_quantity_removed": "non-positive quantity removed",
    "invalid_date_removed": "invalid order date removed",
    "dup_conflict_expiry_date": "dup groups with conflicting expiry",
    "dup_conflict_date_type": "dup groups with conflicting date type",
    "dup_conflict_new_price": "dup groups with conflicting new price",
    "dup_conflict_old_price": "dup groups with conflicting old price",
    "dup_conflict_category": "dup groups with conflicting category",
    "unknown_date_type_removed": "unknown/missing date type removed",
    "missing_expiry_date_removed": "missing expiry date removed",
    "missing_pickup_date_removed": "missing pickup date removed",
    "pickup_before_order_removed": "pickup before order removed",
    "missing_stock_values": "rows with missing stock values",
    "negative_sold_flagged": "negative sold kept as returns",
    "negative_start_stock_corrected": "negative start stock corrected",
    "sold_capped_at_start": "sold capped at start stock",
    "end_capped_at_start": "end stock capped at start stock",
    "unbalanced_stock_rows_before_correction": "unbalanced stock rows (before correction)",
    "unbalanced_stock_rows_after_correction": "unbalanced stock rows (after correction)",
    "missing_category_before": "missing category before",
    "missing_category_after": "missing category after",
    "category_changed_from_snapshot": "category actually changed from snapshot",
    "category_variants_merged": "category name variants normalized",
    "concept_variants_merged": "concept name variants normalized",
    "missing_concept_before": "missing concept before",
    "missing_concept_after": "missing concept after",
    "bio_imputed_true": "bio set to true from name evidence",
    "bio_left_missing": "bio left missing (no evidence)",
    "missing_unit_after": "missing unit after",
    "unit_quantity_outliers_capped": "unit_quantity outliers capped",
    "missing_unit_quantity_after": "missing unit_quantity after",
}

_SKIP_KEYS = {"rows_before", "rows_after", "rows_removed_total"}


def rule_category(rule: str) -> str:
    """Operation category of a cleaning rule ("removed"/"aggregated"/"corrected"/"info")."""
    return RULE_CATEGORY.get(rule, "info")


def rule_label(rule: str) -> str:
    """Human-readable label for a cleaning rule."""
    return _RULE_LABELS.get(rule, rule.replace("_", " "))


def category_totals(issues: dict[str, Any]) -> dict[str, int]:
    """Sum rule counts per operation category (counts may overlap across rules)."""
    totals = {"removed": 0, "aggregated": 0, "corrected": 0, "info": 0}
    for k, v in issues.items():
        if k in _SKIP_KEYS or not isinstance(v, (int, np.integer)):
            continue
        totals[rule_category(k)] += int(v)
    return totals


def normalize_ean(series: pd.Series) -> pd.Series:
    """Normalize an EAN column to stripped string dtype.

    Applied consistently to every dataset containing an EAN, BEFORE any
    deduplication, aggregation or join, so " 0001234567890 " and "1234567890"
    cannot be treated as different products. Caveat: if an EAN was imported
    as a numeric dtype, leading zeros were already lost at read time and
    cannot be recovered here.
    """
    return series.astype("string").str.strip()


# Filler words ignored when grouping name variants.
_NAME_STOPWORDS = {"et", "au", "aux", "de", "du", "des", "le", "la", "les"}


def name_key(value: Any) -> str:
    """Normalization key for a category/concept name.

    Accents folded to ASCII, lowercased, non-alphanumeric characters removed,
    filler words ("et", "de", ...) dropped, and a trailing plural "s" stripped
    from each token. So "Fruits & Légumes", "Fruits et légumes" and
    "Apéritifs"/"Apéritif" all map to the same key ("fruit legume", "aperitif").
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    folded = (
        unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    )
    tokens = re.sub(r"[^a-z0-9]+", " ", folded.lower()).split()
    tokens = [t for t in tokens if t not in _NAME_STOPWORDS]
    tokens = [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in tokens]
    return " ".join(tokens)


def canonical_name_map(
    values: pd.Series, aliases: dict[str, str] | None = None
) -> dict[str, str]:
    """Map every raw name to its canonical display form.

    Names are grouped by ``name_key``; each group's canonical form is the
    explicit alias if configured, otherwise the most frequent raw spelling
    (so the dominant business spelling wins, e.g. "Fruits & légumes" over
    "Fruits et légumes"). Computed on unique values only, so it is cheap even
    on large tables.
    """
    aliases = aliases or {}
    raw_values = [str(v) for v in values.dropna().unique()]
    if not raw_values:
        return {}
    keys = {v: name_key(v) for v in raw_values}
    # Frequencies over the FULL column, not just the unique values.
    counts: dict[str, int] = {str(k): int(v) for k, v in values.value_counts().items()}
    canon_by_key: dict[str, str] = {}
    for raw, key in keys.items():
        if key in canon_by_key:
            continue
        if key in aliases:
            canon_by_key[key] = aliases[key]
        else:
            group = [r for r, k in keys.items() if k == key]
            # Most frequent raw spelling wins; ties prefer the accented
            # (properly spelled) variant, then alphabetical for determinism.
            canon_by_key[key] = min(
                group,
                key=lambda r: (
                    -counts.get(r, 0),
                    0 if any(ord(ch) > 127 for ch in r) else 1,
                    r,
                ),
            )
    return {raw: canon_by_key[key] for raw, key in keys.items()}


def normalize_names(
    series: pd.Series, aliases: dict[str, str] | None = None
) -> pd.Series:
    """Normalize a name column (category/concept) to canonical spellings.

    Missing values stay missing. Returns the normalized series; the caller
    can count changes by comparing before/after.
    """
    mapping = canonical_name_map(series, aliases)
    if not mapping:
        return series
    return series.map(mapping).where(series.notna(), series)


def _normalize_date(series: pd.Series, *, utc: bool = False) -> pd.Series:
    """Parse to datetime, optionally strip timezone, floor to day."""
    dt = pd.to_datetime(series, errors="coerce", utc=utc)
    if utc:
        dt = dt.dt.tz_convert(None)
    return dt.dt.floor("D")


def _cap_expiry(expiry: pd.Series, ref_date: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Cap far-future expiry dates at ref_date + max_reasonable_expiry_days.

    Returns (capped_expiry, was_capped_mask).
    """
    limit = ref_date + pd.Timedelta(days=DQ.max_reasonable_expiry_days)
    was_capped = expiry > limit
    capped = expiry.where(~was_capped, limit)
    return capped, was_capped.fillna(False)


def _dedup(
    df: pd.DataFrame,
    keys: list[str],
    strategy: str = DQ.dedup_strategy,
    valid_mask: pd.Series | None = None,
) -> tuple[pd.DataFrame, int, pd.Series | None]:
    """Deduplicate on keys. Returns (df, n_duplicates_removed, kept_valid_mask).

    With strategy "max_quantity" and a ``valid_mask``, duplicates are
    resolved valid-first (a valid row always beats an invalid one), then by
    max quantity — so a higher-quantity but invalid duplicate can no longer
    evict the only valid row for a key. The returned mask is aligned to the
    deduplicated frame so the caller can drop invalid rows afterwards.
    """
    before = len(df)
    kept_valid: np.ndarray | None = None
    if strategy == "max_quantity" and "quantity" in df.columns:
        df = df.assign(_q=pd.to_numeric(df["quantity"], errors="coerce"))
        sort_cols = ["_q"]
        if valid_mask is not None:
            df["_valid"] = valid_mask.astype(int)
            sort_cols = ["_valid", "_q"]
        df = df.sort_values(sort_cols, ascending=False).drop_duplicates(
            subset=keys, keep="first"
        )
        if valid_mask is not None:
            kept_valid = df["_valid"].to_numpy()
            df = df.drop(columns=["_valid"])
        df = df.drop(columns=["_q"])
    else:
        if valid_mask is not None:
            df = df.assign(_valid=valid_mask.astype(int)).sort_values(
                "_valid", ascending=False, kind="stable"
            )
        df = df.drop_duplicates(subset=keys, keep="first")
        if valid_mask is not None:
            kept_valid = df["_valid"].to_numpy()
            df = df.drop(columns=["_valid"])
    return df.reset_index(drop=True), before - len(df), kept_valid


# ---------------------------------------------------------------------------
# prep_customers
# ---------------------------------------------------------------------------


@asset(name="prep_customers", group_name="data_quality")
def clean_customers(
    context: AssetExecutionContext, raw_customers: pd.DataFrame
) -> Output[dict[str, Any]]:
    """Clean customer orders: normalize, validate, dedup valid-first, cap outliers.

    Order of operations (each rule's affected rows counted in ``issues``):
    1. Normalize order_date / pick_up_date / expiry_date to tz-naive day and
       date_type to upper case.
    2. Correct far-future expiry dates (cap at order_date +
       max_reasonable_expiry_days) — needed before the expiry validation.
    3. Validate every record (prices, quantity, all dates, date_type, DLC/DDM
       expiry rules) WITHOUT dropping yet, so duplicates can be resolved
       valid-first.
    4. Deduplicate (order_id, ean_code): a valid row always beats an invalid
       one; among valid duplicates keep max quantity. This prevents a
       higher-quantity invalid duplicate from evicting the only valid row.
    5. Drop invalid rows, then cap quantity at max_quantity.
    6. Recalculate final metrics.

    Returns {"data": cleaned DataFrame, "issues": per-rule counts} so the
    report/dashboard assets consume the metrics as explicit Dagster outputs
    instead of sidecar files.
    """
    df = raw_customers.copy()
    issues: dict[str, Any] = {"rows_before": int(len(df))}

    # 1. Normalize EAN (before dedup), dates and date_type
    df["ean_code"] = normalize_ean(df["ean_code"])
    df["order_date"] = _normalize_date(df["order_datetime"], utc=True)
    df["pick_up_date"] = _normalize_date(df["pick_up_date"])
    df["expiry_date"] = _normalize_date(df["expiry_date"], utc=True)
    df["date_type"] = df["date_type"].astype("string").str.upper().str.strip()

    # 2. Correct far-future expiry before expiry validation
    df["expiry_date"], capped = _cap_expiry(df["expiry_date"], df["order_date"])
    issues["far_future_expiry_capped"] = int(capped.sum())

    # 3. Validation masks (computed before dedup)
    new_p = pd.to_numeric(df["new_price"], errors="coerce")
    old_p = pd.to_numeric(df["old_price"], errors="coerce")
    q = pd.to_numeric(df["quantity"], errors="coerce")
    valid_price = (new_p > 0) & (new_p < old_p) & (old_p > 0)
    valid_qty = q.fillna(0) > 0
    valid_date = df["order_date"].notna()
    valid_pickup_date = df["pick_up_date"].notna()
    valid_expiry_date = df["expiry_date"].notna()
    valid_date_type = df["date_type"].isin(ALLOWED_DATE_TYPES)
    valid_dlc = ~((df["date_type"] == "DLC") & (df["order_date"] > df["expiry_date"]))
    valid_ddm = ~(
        (df["date_type"] == "DDM")
        & (df["order_date"] > df["expiry_date"] + pd.Timedelta(days=DDM_GRACE_DAYS))
    )
    # Pickup before order only counts when both dates are present.
    valid_pickup_order = df["pick_up_date"].isna() | (
        df["pick_up_date"] >= df["order_date"]
    )

    issues["invalid_date_removed"] = int((~valid_date).sum())
    issues["missing_pickup_date_removed"] = int((~valid_pickup_date).sum())
    issues["missing_expiry_date_removed"] = int((~valid_expiry_date).sum())
    issues["unknown_date_type_removed"] = int((~valid_date_type).sum())
    issues["expired_dlc_removed"] = int((~valid_dlc).sum())
    issues["expired_ddm_removed"] = int((~valid_ddm).sum())
    issues["bad_price_removed"] = int((~valid_price).sum())
    issues["nonpositive_qty_removed"] = int((~valid_qty).sum())
    issues["pickup_before_order_removed"] = int((~valid_pickup_order).sum())

    all_valid = (
        valid_price
        & valid_qty
        & valid_date
        & valid_pickup_date
        & valid_expiry_date
        & valid_date_type
        & valid_dlc
        & valid_ddm
        & valid_pickup_order
    )

    # 4. Dedup valid-first, then max quantity
    df, n_dup, kept_valid = _dedup(df, ["order_id", "ean_code"], valid_mask=all_valid)
    issues["duplicate_lines_removed"] = n_dup

    # 5. Drop invalid rows, then cap quantity outliers
    df_clean = df.loc[kept_valid == 1].copy()  # kept_valid is positional (numpy)
    q_clean = pd.to_numeric(df_clean["quantity"], errors="coerce")
    n_capped = int((q_clean > DQ.max_quantity).sum())
    df_clean["quantity"] = q_clean.clip(upper=DQ.max_quantity)
    issues["quantity_capped"] = n_capped

    # 6. Final metrics
    issues["rows_after"] = int(len(df_clean))
    issues["rows_removed_total"] = issues["rows_before"] - issues["rows_after"]

    save_dataset_in_disk(df=df_clean, file_name="clean_customers.parquet")
    context.log.info(
        "prep_customers: %d -> %d rows (removed %d: dups=%d, dlc=%d, ddm=%d, price=%d, qty=%d, date_type=%d, expiry_missing=%d, pickup_missing=%d, pickup<order=%d; corrected: expiry_capped=%d, qty_capped=%d)",
        issues["rows_before"],
        issues["rows_after"],
        issues["rows_removed_total"],
        n_dup,
        issues["expired_dlc_removed"],
        issues["expired_ddm_removed"],
        issues["bad_price_removed"],
        issues["nonpositive_qty_removed"],
        issues["unknown_date_type_removed"],
        issues["missing_expiry_date_removed"],
        issues["missing_pickup_date_removed"],
        issues["pickup_before_order_removed"],
        issues["far_future_expiry_capped"],
        n_capped,
    )
    save_dataset_in_disk(df=df_clean, file_name="clean_customers.parquet")

    return Output(
        value={"data": df_clean, "issues": issues},
        metadata={k: v for k, v in issues.items()},
    )


# ---------------------------------------------------------------------------
# prep_pickup_orders
# ---------------------------------------------------------------------------


@asset(name="prep_pickup_orders", group_name="data_quality")
def clean_pickup_orders(
    context: AssetExecutionContext, raw_pickup_orders: pd.DataFrame
) -> Output[dict[str, Any]]:
    """Clean pickup orders: normalize date, aggregate duplicate keys, fix zero prices.

    Duplicate (order_date, pickup_point, ean_code) keys are aggregated:
    quantity_ordered and n_orders summed, new_price averaged.

    Returns {"data": cleaned DataFrame, "issues": per-rule counts}.
    """
    df = raw_pickup_orders.copy()
    issues: dict[str, Any] = {"rows_before": int(len(df))}

    # Normalize EAN (before aggregation) and date
    df["ean_code"] = normalize_ean(df["ean_code"])
    df["order_date"] = _normalize_date(df["order_date"])

    # Drop rows with invalid dates
    issues["invalid_date_removed"] = int(df["order_date"].isna().sum())
    df = df[df["order_date"].notna()].copy()

    # Separate missing prices from non-positive prices (NaN fails `new_p > 0`
    # too, so without this split missing prices were removed uncounted)
    new_p = pd.to_numeric(df["new_price"], errors="coerce")
    issues["missing_price_removed"] = int(new_p.isna().sum())
    issues["nonpositive_price_removed"] = int((new_p <= 0).sum())
    df = df[new_p > 0].copy()

    # Non-positive quantities, if the column exists
    if "quantity_ordered" in df.columns:
        qoq = pd.to_numeric(df["quantity_ordered"], errors="coerce")
        issues["nonpositive_quantity_removed"] = int((qoq.fillna(0) <= 0).sum())
        df = df[qoq.fillna(0) > 0].copy()

    # Aggregate duplicate keys
    key = ["order_date", "pickup_point", "ean_code"]
    n_dup_keys = int(df.duplicated(subset=key).sum())
    issues["duplicate_keys_aggregated"] = n_dup_keys
    agg: dict[str, tuple[str, str]] = {}
    if "quantity_ordered" in df.columns:
        agg["quantity_ordered"] = ("quantity_ordered", "sum")
    if "n_orders" in df.columns:
        agg["n_orders"] = ("n_orders", "sum")
    if "new_price" in df.columns:
        agg["new_price"] = ("new_price", "mean")
    df = (
        df.groupby(key, as_index=False, observed=True, dropna=False)
        .agg(**agg)
        .reset_index(drop=True)
    )

    issues["rows_after"] = int(len(df))
    save_dataset_in_disk(df=df, file_name="clean_pickup_orders.parquet")
    context.log.info(
        "prep_pickup_orders: %d -> %d rows (missing_price=%d, nonpositive_price=%d, invalid_date=%d, nonpositive_qty=%d, dup_keys=%d)",
        issues["rows_before"],
        issues["rows_after"],
        issues["missing_price_removed"],
        issues["nonpositive_price_removed"],
        issues["invalid_date_removed"],
        issues.get("nonpositive_quantity_removed", 0),
        n_dup_keys,
    )
    return Output(value={"data": df, "issues": issues}, metadata=issues)


# ---------------------------------------------------------------------------
# prep_product_snapshots
# ---------------------------------------------------------------------------


@asset(name="prep_product_snapshots", group_name="data_quality")
def clean_product_snapshots(
    context: AssetExecutionContext, raw_product_snapshots: pd.DataFrame
) -> Output[dict[str, Any]]:
    """Clean product snapshots: normalize dates, aggregate duplicates, correct stock, validate.

    Cleaning steps:
    1. Normalize snapshot_date / expiry_date / scan_date to tz-naive day.
    2. Normalize date_type, category (strip whitespace).
    3. Aggregate duplicate (snapshot_date, ean_code, shop_branch) keys:
       quantities summed, prices/weights averaged.
    4. Cap far-future expiry at snapshot_date + max_reasonable_expiry_days.
    5. Stock audit BEFORE correction (missing values, negative start, balance),
       then correction: start clipped at >= 0, sold/end capped at start, end
       floored at 0. Negative sold quantities are kept (returns) and flagged.
    6. Stock balance audit AFTER correction.
    7. Filter: unknown date_type, DLC/DDM expiry violations, invalid prices.

    Returns {"data": cleaned DataFrame, "issues": per-rule counts}.
    """
    df = raw_product_snapshots.copy()
    issues: dict[str, Any] = {"rows_before": int(len(df))}

    # 1-2. Normalize EAN (before dedup/aggregation), dates and text
    df["ean_code"] = normalize_ean(df["ean_code"])
    df["snapshot_date"] = _normalize_date(df["snapshot_date"])
    df["expiry_date"] = _normalize_date(df["expiry_date"])
    df["scan_date"] = _normalize_date(df["scan_date"])
    df["date_type"] = df["date_type"].astype("string").str.upper().str.strip()
    if "category" in df.columns:
        df["category"] = df["category"].astype("string").str.strip()
        # Normalize category name variants ("Fruits et légumes" -> "Fruits & légumes")
        # BEFORE duplicate aggregation, so conflicts on name spelling vanish.
        cat_before = df["category"].copy()
        df["category"] = normalize_names(df["category"], DQ.name_aliases)
        issues["category_variants_merged"] = int(
            (df["category"].fillna("<NA>") != cat_before.fillna("<NA>")).sum()
        )

    # 3. Aggregate duplicate keys. Quantities are summed, prices averaged;
    # metadata columns take "first" as a fast default. Duplicate groups with
    # CONFLICTING metadata (expiry, type, prices, category) are then counted
    # and resolved explicitly with the group mode — aggregation must not
    # silently merge incompatible records.
    # Flag missing stock BEFORE aggregating: summing turns missing values into 0.
    stock_cols = [
        "quantity_put_on_sale_start_of_day",
        "quantity_sold",
        "quantity_end_sales",
    ]
    df["_stock_missing"] = (
        df[stock_cols].apply(pd.to_numeric, errors="coerce").isna().any(axis=1)
    )

    key = ["snapshot_date", "ean_code", "shop_branch"]
    n_dup = int(df.duplicated(subset=key).sum())
    issues["duplicate_keys_aggregated"] = n_dup
    dup_mask = df.duplicated(subset=key, keep=False)
    dup_rows = df.loc[dup_mask] if dup_mask.any() else None

    agg: dict[str, tuple[str, Any]] = {}
    for col in DQ.snapshot_agg_quantities:
        if col in df.columns:
            agg[col] = (col, "sum")
    for col in DQ.snapshot_agg_prices:
        if col in df.columns:
            agg[col] = (col, "mean")
    meta_cols = [c for c in df.columns if c not in key and c not in agg]
    for col in meta_cols:
        agg[col] = (col, "first")
    agg["_stock_missing"] = ("_stock_missing", "max")
    df = (
        df.groupby(key, as_index=False, observed=True, dropna=False)
        .agg(**agg)
        .reset_index(drop=True)
    )

    if dup_rows is not None:
        # Measure conflicts (vectorized nunique per metadata column)
        for col, issue_key in [
            ("expiry_date", "dup_conflict_expiry_date"),
            ("date_type", "dup_conflict_date_type"),
            ("new_price", "dup_conflict_new_price"),
            ("old_price", "dup_conflict_old_price"),
            ("category", "dup_conflict_category"),
        ]:
            if col not in df.columns:
                continue
            nun = dup_rows.groupby(key, observed=True, dropna=False)[col].nunique(
                dropna=True
            )
            issues[issue_key] = int((nun > 1).sum())
        # Explicit resolution policy for conflicting groups (vectorized):
        # earliest expiry date wins (conservative for food safety) and the
        # strictest date type wins ("DLC" < "DDM" alphabetically -> min).
        # Prices are already averaged by the aggregation; other metadata
        # keeps the deterministic "first".
        for col, how, issue_key in [
            ("expiry_date", "min", "dup_conflict_expiry_date"),
            ("date_type", "min", "dup_conflict_date_type"),
        ]:
            if col in df.columns and issues.get(issue_key, 0) > 0:
                fix = (
                    dup_rows.groupby(key, observed=True, dropna=False)[col]
                    .agg(how)
                    .reset_index()
                )
                df = df.merge(fix, on=key, how="left", suffixes=("", "_resolved"))
                resolved = df[col + "_resolved"].notna()
                df.loc[resolved, col] = df.loc[resolved, col + "_resolved"]
                df = df.drop(columns=[col + "_resolved"])

    # 4. Cap far-future expiry
    df["expiry_date"], capped = _cap_expiry(df["expiry_date"], df["snapshot_date"])
    issues["far_future_expiry_capped"] = int(capped.sum())

    # 5. Stock audit BEFORE correction, then correct. Missing stock values are
    # NOT silently treated as zero: they are filled with 0 for arithmetic but
    # flagged in a dedicated column so downstream can tell "not recorded"
    # apart from "recorded as zero".
    start_raw = pd.to_numeric(df["quantity_put_on_sale_start_of_day"], errors="coerce")
    sold_raw = pd.to_numeric(df["quantity_sold"], errors="coerce")
    end_raw = pd.to_numeric(df["quantity_end_sales"], errors="coerce")
    imputed_mask = df.pop("_stock_missing").astype(bool)
    issues["missing_stock_values"] = int(imputed_mask.sum())
    issues["negative_start_stock_corrected"] = int((start_raw < 0).sum())
    issues["negative_sold_flagged"] = int((sold_raw < 0).sum())

    start = start_raw.fillna(0)
    sold = sold_raw.fillna(0)
    end = end_raw.fillna(0)
    df["stock_values_imputed"] = imputed_mask
    issues["unbalanced_stock_rows_before_correction"] = int((start != sold + end).sum())
    issues["sold_capped_at_start"] = int((sold > start).sum())
    issues["end_capped_at_start"] = int((end > start).sum())
    start_c = start.clip(lower=0)
    df["quantity_put_on_sale_start_of_day"] = start_c
    df["quantity_sold"] = sold.clip(upper=start_c)
    df["quantity_end_sales"] = end.clip(upper=start_c, lower=0)
    issues["unbalanced_stock_rows_after_correction"] = int(
        (
            df["quantity_put_on_sale_start_of_day"]
            != df["quantity_sold"] + df["quantity_end_sales"]
        ).sum()
    )

    # 6-7. Business validation
    valid_date_type = df["date_type"].isin(ALLOWED_DATE_TYPES)
    valid_dlc = ~(
        (df["date_type"] == "DLC") & (df["snapshot_date"] > df["expiry_date"])
    )
    valid_ddm = ~(
        (df["date_type"] == "DDM")
        & (df["snapshot_date"] > df["expiry_date"] + pd.Timedelta(days=DDM_GRACE_DAYS))
    )
    new_p = pd.to_numeric(df["new_price"], errors="coerce")
    old_p = pd.to_numeric(df["old_price"], errors="coerce")
    valid_price = (new_p > 0) & (new_p < old_p) & (old_p > 0)
    issues["unknown_date_type_removed"] = int((~valid_date_type).sum())
    issues["expired_dlc_removed"] = int((~valid_dlc).sum())
    issues["expired_ddm_removed"] = int((~valid_ddm).sum())
    issues["bad_price_removed"] = int((~valid_price).sum())

    df_clean = df[valid_date_type & valid_dlc & valid_ddm & valid_price].copy()
    issues["rows_after"] = int(len(df_clean))
    issues["rows_removed_total"] = issues["rows_before"] - issues["rows_after"] - n_dup

    save_dataset_in_disk(df=df_clean, file_name="clean_product_snapshots.parquet")
    context.log.info(
        "prep_product_snapshots: %d -> %d rows (dup_keys=%d, unknown_type=%d, dlc=%d, ddm=%d, price=%d, unbalanced before/after=%d/%d, neg_sold=%d)",
        issues["rows_before"],
        issues["rows_after"],
        n_dup,
        issues["unknown_date_type_removed"],
        issues["expired_dlc_removed"],
        issues["expired_ddm_removed"],
        issues["bad_price_removed"],
        issues["unbalanced_stock_rows_before_correction"],
        issues["unbalanced_stock_rows_after_correction"],
        issues["negative_sold_flagged"],
    )
    return Output(value={"data": df_clean, "issues": issues}, metadata=issues)


# ---------------------------------------------------------------------------
# prep_product_reference
# ---------------------------------------------------------------------------


@asset(name="prep_product_reference", group_name="data_quality")
def clean_product_reference(
    context: AssetExecutionContext,
    raw_product_reference: pd.DataFrame,
    raw_product_snapshots: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Clean product catalog: normalize keys, impute from snapshots, cap outliers.

    - EAN codes are normalized (string, stripped) on BOTH the reference and
      the snapshot side before any mapping/join.
    - main_category: filled from the most frequent snapshot category per EAN;
      when reference and snapshots disagree, the snapshot wins (configurable).
    - bio: set to True only on explicit name evidence ("bio"/"organic");
      otherwise left missing — absence of evidence is not evidence of absence.
    - product_concept / unit: NOT imputed (no reliable source); remaining
      missing values are reported, not forced to zero.
    - unit_quantity outliers above max_unit_quantity are capped.

    Returns {"data": cleaned DataFrame, "issues": per-rule counts}.
    """
    df = raw_product_reference.copy()
    issues: dict[str, Any] = {"rows_before": int(len(df))}

    # Normalize EAN codes on both sides BEFORE building lookups
    df["ean_code"] = df["ean_code"].astype("string").str.strip()
    snap = raw_product_snapshots.copy()
    snap["ean_code"] = snap["ean_code"].astype("string").str.strip()

    # One row per EAN (keep the most complete), otherwise the availability
    # merge would multiply rows.
    order = df.notna().sum(axis=1).sort_values(ascending=False, kind="stable").index
    keep = ~df.loc[order].duplicated(subset=["ean_code"])
    issues["duplicate_ean_removed"] = int((~keep).sum())
    df = df.loc[keep[keep].index].sort_index().reset_index(drop=True)

    def _mode_lookup(col: str) -> pd.Series:
        if col not in snap.columns:
            return pd.Series(dtype="string")
        return (
            snap.dropna(subset=[col])
            .groupby("ean_code")[col]
            .agg(lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else s.iloc[0])
        )

    cat_lookup = _mode_lookup("category")
    # main_category imputation; count ACTUAL changes, not rows where a
    # snapshot category merely exists
    issues["missing_category_before"] = int(df["main_category"].isna().sum())
    cat_before = df["main_category"].copy()
    df["main_category"] = df["main_category"].fillna(df["ean_code"].map(cat_lookup))
    if DQ.prefer_snapshot_category and len(cat_lookup) > 0:
        # Overwrite with snapshot category where available (more recent)
        df["main_category"] = df["ean_code"].map(cat_lookup).fillna(df["main_category"])
    issues["missing_category_after"] = int(df["main_category"].isna().sum())
    cat_changed = (
        df["main_category"].fillna("<NA>") != cat_before.fillna("<NA>")
    ) & df["main_category"].notna()
    issues["category_changed_from_snapshot"] = int(cat_changed.sum())

    # Normalize category/concept name variants to canonical spellings
    # (accent/case/punctuation-insensitive grouping, most frequent spelling
    # wins unless overridden via [data_quality].name_aliases)
    mc_before = df["main_category"].copy()
    df["main_category"] = normalize_names(df["main_category"], DQ.name_aliases)
    issues["category_variants_merged"] = int(
        (df["main_category"].fillna("<NA>") != mc_before.fillna("<NA>")).sum()
    )
    pc_before = df["product_concept"].copy()
    df["product_concept"] = normalize_names(df["product_concept"], DQ.name_aliases)
    issues["concept_variants_merged"] = int(
        (df["product_concept"].fillna("<NA>") != pc_before.fillna("<NA>")).sum()
    )

    # product_concept and unit: no reliable source — report, don't force-impute
    issues["missing_concept_before"] = int(df["product_concept"].isna().sum())
    issues["missing_concept_after"] = int(df["product_concept"].isna().sum())
    if "unit" in df.columns:
        issues["missing_unit_after"] = int(df["unit"].isna().sum())

    # bio: True only on explicit name evidence, otherwise leave missing
    if "bio" in df.columns:
        bio_missing = df["bio"].isna()
        name_lower = (
            df.get("product_name", pd.Series("", index=df.index))
            .astype(str)
            .str.lower()
        )
        inferred_bio = name_lower.str.contains(r"\bbio\b|organic", regex=True)
        df.loc[bio_missing & inferred_bio, "bio"] = True
        issues["bio_imputed_true"] = int((bio_missing & inferred_bio).sum())
        issues["bio_left_missing"] = int((bio_missing & ~inferred_bio).sum())

    if "unit_quantity" in df.columns:
        uq = pd.to_numeric(df["unit_quantity"], errors="coerce")
        n_outlier = int((uq > DQ.max_unit_quantity).sum())
        issues["unit_quantity_outliers_capped"] = n_outlier
        df["unit_quantity"] = uq.clip(upper=DQ.max_unit_quantity)
        issues["missing_unit_quantity_after"] = int(df["unit_quantity"].isna().sum())

    issues["rows_after"] = int(len(df))
    save_dataset_in_disk(df=df, file_name="clean_product_reference.parquet")
    context.log.info(
        "prep_product_reference: %d rows (cat missing %d->%d, bio true=%d/left missing=%d, concept missing=%d, uq outliers=%d)",
        len(df),
        issues["missing_category_before"],
        issues["missing_category_after"],
        issues.get("bio_imputed_true", 0),
        issues.get("bio_left_missing", 0),
        issues["missing_concept_after"],
        issues.get("unit_quantity_outliers_capped", 0),
    )
    return Output(value={"data": df, "issues": issues}, metadata=issues)


# ---------------------------------------------------------------------------
# Daily availability — branch level, then product-day level
# ---------------------------------------------------------------------------

# Statuses describe what the data OBSERVES, not inferred customer demand:
#   Unknown Stock              — stock fields were missing/imputed (data gap)
#   No Stock                   — recorded zero starting stock that day
#   No Sales / Stock Remaining — nothing sold, stock left at end of day
#   Sold Out (Censored Demand) — sold > 0 and nothing left (demand may be higher)
#   Sales with Stock Remaining — anything else
# "No Sales / Stock Unaccounted": nothing sold, yet no stock left.
AVAILABILITY_STATUS_ORDER = [
    "Sales with Stock Remaining",
    "No Sales / Stock Remaining",
    "Sold Out (Censored Demand)",
    "No Sales / Stock Unaccounted",
    "No Stock",
    "Unknown Stock",
]


def _classify_availability_status(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``status`` and stock-integrity flags to an availability table.

    Expects columns ``start_stock``, ``units_sold``, ``end_stock`` and
    optionally ``stock_data_incomplete``. ``stock_unbalanced`` flags rows
    where start != sold + end: cleaning caps sold/end at start but does not
    force the balance, so such rows are flagged, not silently classified.
    Zero starting stock is "No Stock" (a recorded zero), NOT missing data —
    only rows whose stock values were imputed are "Unknown Stock".
    """
    out = df.copy()
    out["stock_unbalanced"] = out["start_stock"] != out["units_sold"] + out["end_stock"]
    if "stock_data_incomplete" in out.columns:
        incomplete = out["stock_data_incomplete"].fillna(False).astype(bool)
    else:
        incomplete = pd.Series(False, index=out.index)
    conditions = [
        incomplete,
        out["start_stock"] == 0,
        (out["units_sold"] <= 0) & (out["end_stock"] > 0),
        (out["units_sold"] > 0) & (out["end_stock"] == 0),
        (out["units_sold"] <= 0) & (out["end_stock"] == 0),
    ]
    labels = [
        "Unknown Stock",
        "No Stock",
        "No Sales / Stock Remaining",
        "Sold Out (Censored Demand)",
        "No Sales / Stock Unaccounted",
    ]
    out["status"] = np.select(conditions, labels, default="Sales with Stock Remaining")
    return out


@asset(name="report_availability_branch", group_name="data_quality")
def data_availability_branch(
    context: AssetExecutionContext,
    prep_product_snapshots: dict[str, Any],
    prep_product_reference: dict[str, Any],
) -> Output[pd.DataFrame]:
    """Branch-level daily availability: one row per date x EAN x shop branch.

    The cleaned snapshots are already unique on (snapshot_date, ean_code,
    shop_branch), so this table renames the stock columns, carries the
    ``stock_values_imputed`` flag over as ``stock_data_incomplete``,
    classifies each branch-day, and enriches with product taxonomy.
    Operational diagnosis (one branch sold out while another sold nothing)
    needs this grain — the product-day aggregate hides it.
    """
    snap = prep_product_snapshots["data"]
    ref = prep_product_reference["data"]
    if "stock_values_imputed" in snap.columns:
        incomplete = snap["stock_values_imputed"]
    else:
        incomplete = pd.Series(False, index=snap.index)
    branch = pd.DataFrame(
        {
            "snapshot_date": snap["snapshot_date"],
            "ean_code": snap["ean_code"],
            "shop_branch": snap["shop_branch"],
            "start_stock": snap["quantity_put_on_sale_start_of_day"],
            "units_sold": snap["quantity_sold"],
            "end_stock": snap["quantity_end_sales"],
            "new_price": snap["new_price"],
            "old_price": snap["old_price"],
            "stock_data_incomplete": incomplete,
        }
    )
    branch = _classify_availability_status(branch)
    branch = branch.merge(
        ref[["ean_code", "product_concept", "main_category"]], on="ean_code", how="left"
    )
    status_counts = {
        f"status_{k}": int(v) for k, v in branch["status"].value_counts().items()
    }
    save_dataset_in_disk(df=branch, file_name="daily_availability_branch.parquet")
    context.log.info(
        "report_availability_branch: %d branch-days | %d branches, %d products | unbalanced=%d, unknown-stock=%d",
        len(branch),
        branch["shop_branch"].nunique(),
        branch["ean_code"].nunique(),
        int(branch["stock_unbalanced"].sum()),
        int(branch["stock_data_incomplete"].sum()),
    )
    return Output(
        value=branch,
        metadata={
            "total_branch_days": len(branch),
            "branches": int(branch["shop_branch"].nunique()),
            "products": int(branch["ean_code"].nunique()),
            "unbalanced_branch_days": int(branch["stock_unbalanced"].sum()),
            "unknown_stock_branch_days": int(branch["stock_data_incomplete"].sum()),
            **status_counts,
        },
    )


@asset(name="report_availability", group_name="data_quality")
def data_availability(
    context: AssetExecutionContext,
    report_availability_branch: pd.DataFrame,
) -> Output[pd.DataFrame]:
    """Product-day availability: one row per date x EAN, aggregated across branches.

    Derived from ``report_availability_branch`` so both grains share one
    classification implementation. Only product-days that EXIST in the
    snapshots get a row: a product absent from the snapshots on a date has no
    row here — that absence cannot be distinguished from the product not
    being listed on the app that day, and is not evidence of unavailability.
    """
    branch = report_availability_branch
    daily_availability = branch.groupby(
        ["snapshot_date", "ean_code"], as_index=False
    ).agg(
        start_stock=("start_stock", "sum"),
        units_sold=("units_sold", "sum"),
        end_stock=("end_stock", "sum"),
        avg_new_price=("new_price", "mean"),
        avg_old_price=("old_price", "mean"),
        n_branches=("shop_branch", "nunique"),
        stock_data_incomplete=("stock_data_incomplete", "any"),
        product_concept=("product_concept", "first"),
        main_category=("main_category", "first"),
    )
    daily_availability = _classify_availability_status(daily_availability)

    status_counts = {
        f"status_{k}": int(v)
        for k, v in daily_availability["status"].value_counts().items()
    }
    save_dataset_in_disk(df=daily_availability, file_name="daily_availability.parquet")
    context.log.info(
        "report_availability: %d product-days | %d products | unbalanced=%d, unknown-stock=%d",
        len(daily_availability),
        daily_availability["ean_code"].nunique(),
        int(daily_availability["stock_unbalanced"].sum()),
        int(daily_availability["stock_data_incomplete"].sum()),
    )

    return Output(
        value=daily_availability,
        metadata={
            "total_daily_records": len(daily_availability),
            "products": int(daily_availability["ean_code"].nunique()),
            "date_min": str(daily_availability["snapshot_date"].min().date()),
            "date_max": str(daily_availability["snapshot_date"].max().date()),
            "unbalanced_product_days": int(
                daily_availability["stock_unbalanced"].sum()
            ),
            "unknown_stock_product_days": int(
                daily_availability["stock_data_incomplete"].sum()
            ),
            **status_counts,
        },
    )


# ---------------------------------------------------------------------------
# report_data_quality — aggregates all cleaning issue counts into one report
# ---------------------------------------------------------------------------


@asset(name="report_data_quality", group_name="data_quality")
def data_quality_report(
    context: AssetExecutionContext,
    raw_customers: pd.DataFrame,
    raw_pickup_orders: pd.DataFrame,
    raw_product_reference: pd.DataFrame,
    raw_product_snapshots: pd.DataFrame,
    prep_customers: dict[str, Any],
    prep_pickup_orders: dict[str, Any],
    prep_product_snapshots: dict[str, Any],
    prep_product_reference: dict[str, Any],
) -> Output[pd.DataFrame]:
    """Aggregate the data-quality issues and the effect of cleaning per dataset.

    All inputs are explicit Dagster asset outputs: the raw tables (for
    ``rows_before``) and the clean_* assets' dict outputs (``data`` +
    ``issues``) — no sidecar files are read, so the report can never mix a
    stale issue count with a fresh table. For each dataset the report records:
    rows raw/clean/removed (+ %), rows removed vs aggregated vs corrected,
    per-rule affected counts, missing values remaining, and duplicate
    business keys remaining (both computed from the cleaned DataFrame).
    """
    raw_tables = {
        "prep_customers": raw_customers,
        "prep_pickup_orders": raw_pickup_orders,
        "prep_product_snapshots": raw_product_snapshots,
        "prep_product_reference": raw_product_reference,
    }
    clean_assets = {
        "prep_customers": prep_customers,
        "prep_pickup_orders": prep_pickup_orders,
        "prep_product_snapshots": prep_product_snapshots,
        "prep_product_reference": prep_product_reference,
    }
    rows: list[dict[str, Any]] = []
    json_datasets: dict[str, Any] = {}
    for name, out in clean_assets.items():
        df = out["data"]
        issues = out["issues"]
        raw_df = raw_tables[name]
        before = int(len(raw_df))
        after = int(len(df))
        totals = category_totals(issues)
        key_cols = CLEAN_KEY_COLUMNS[name]
        missing_remaining = int(df.isna().sum().sum())
        dup_remaining = int(df.duplicated(subset=key_cols).sum())
        row = {
            "dataset": name,
            "rows_before": before,
            "rows_after_cleaning": after,
            "rows_removed": before - after,
            "pct_removed": round(100.0 * (before - after) / before, 4)
            if before
            else 0.0,
            "sum_rule_affected_counts_removed": totals["removed"],
            "rows_aggregated": totals["aggregated"],
            "rows_corrected": totals["corrected"],
            "missing_values_remaining": missing_remaining,
            "duplicate_keys_remaining": dup_remaining,
        }
        rows.append(row)
        json_datasets[name] = {
            **row,
            "rules": issues,
            "missing_per_column_remaining": {
                c: int(v) for c, v in df.isna().sum().items() if v > 0
            },
        }
    report_df = pd.DataFrame(rows)
    output_path = settings.paths.output_processed_tables / "data_quality_report.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(output_path, index=False)
    _save_report_json(
        {
            "generated_by": "report_data_quality asset",
            "datasets": json_datasets,
        },
        "data_quality_report.json",
    )
    context.log.info(
        "Data quality report -> %s | %s",
        output_path,
        ", ".join(
            f"{r['dataset']}: {r['rows_before']}->{r['rows_after_cleaning']}"
            for r in rows
        ),
    )
    return Output(
        value=report_df,
        metadata={
            "report_file": str(output_path),
            **{r["dataset"]: r["rows_after_cleaning"] for r in rows},
        },
    )


# ---------------------------------------------------------------------------
# report_data_quality_validation — independent post-cleaning checks
# ---------------------------------------------------------------------------


def _check(
    checks: list[dict[str, Any]], dataset: str, name: str, failing_rows: int
) -> None:
    """Record one validation check; passed when no rows fail it."""
    checks.append(
        {
            "dataset": dataset,
            "check": name,
            "failing_rows": int(failing_rows),
            "passed": bool(failing_rows == 0),
        }
    )


@asset(name="report_data_quality_validation", group_name="data_quality")
def data_quality_validation(
    context: AssetExecutionContext,
    prep_customers: dict[str, Any],
    prep_pickup_orders: dict[str, Any],
    prep_product_snapshots: dict[str, Any],
    prep_product_reference: dict[str, Any],
) -> Output[pd.DataFrame]:
    """Independently validate the CLEANED tables against the business constraints.

    These checks are implemented separately from the cleaning functions on
    purpose: the report must not measure quality with the same logic that
    performed the cleaning, or a cleaning bug would go undetected. Every
    check should report zero failing rows; any non-zero count is a red flag.
    """
    checks: list[dict[str, Any]] = []

    # --- customer orders ---
    df = prep_customers["data"]
    new_p = pd.to_numeric(df["new_price"], errors="coerce")
    old_p = pd.to_numeric(df["old_price"], errors="coerce")
    q = pd.to_numeric(df["quantity"], errors="coerce")
    _check(
        checks,
        "prep_customers",
        "invalid_price",
        int((~((new_p > 0) & (new_p < old_p) & (old_p > 0))).sum()),
    )
    _check(
        checks, "prep_customers", "nonpositive_quantity", int((q.fillna(0) <= 0).sum())
    )
    _check(
        checks,
        "prep_customers",
        "invalid_order_date",
        int(df["order_date"].isna().sum()),
    )
    _check(
        checks,
        "prep_customers",
        "missing_pickup_date",
        int(df["pick_up_date"].isna().sum()),
    )
    _check(
        checks,
        "prep_customers",
        "missing_expiry_date",
        int(df["expiry_date"].isna().sum()),
    )
    _check(
        checks,
        "prep_customers",
        "unknown_date_type",
        int((~df["date_type"].isin(ALLOWED_DATE_TYPES)).sum()),
    )
    _check(
        checks,
        "prep_customers",
        "dlc_sold_after_expiry",
        int(
            ((df["date_type"] == "DLC") & (df["order_date"] > df["expiry_date"])).sum()
        ),
    )
    _check(
        checks,
        "prep_customers",
        "ddm_sold_past_grace",
        int(
            (
                (df["date_type"] == "DDM")
                & (
                    df["order_date"]
                    > df["expiry_date"] + pd.Timedelta(days=DDM_GRACE_DAYS)
                )
            ).sum()
        ),
    )
    _check(
        checks,
        "prep_customers",
        "pickup_before_order",
        int((df["pick_up_date"] < df["order_date"]).sum()),
    )
    _check(
        checks,
        "prep_customers",
        "duplicate_keys",
        int(df.duplicated(subset=CLEAN_KEY_COLUMNS["prep_customers"]).sum()),
    )

    # --- pickup orders ---
    df = prep_pickup_orders["data"]
    new_p = pd.to_numeric(df["new_price"], errors="coerce")
    _check(checks, "prep_pickup_orders", "missing_price", int(new_p.isna().sum()))
    _check(checks, "prep_pickup_orders", "nonpositive_price", int((new_p <= 0).sum()))
    _check(
        checks,
        "prep_pickup_orders",
        "invalid_date",
        int(df["order_date"].isna().sum()),
    )
    if "quantity_ordered" in df.columns:
        qoq = pd.to_numeric(df["quantity_ordered"], errors="coerce")
        _check(
            checks,
            "prep_pickup_orders",
            "nonpositive_quantity",
            int((qoq.fillna(0) <= 0).sum()),
        )
    _check(
        checks,
        "prep_pickup_orders",
        "duplicate_keys",
        int(df.duplicated(subset=CLEAN_KEY_COLUMNS["prep_pickup_orders"]).sum()),
    )

    # --- product snapshots ---
    df = prep_product_snapshots["data"]
    new_p = pd.to_numeric(df["new_price"], errors="coerce")
    old_p = pd.to_numeric(df["old_price"], errors="coerce")
    _check(
        checks,
        "prep_product_snapshots",
        "invalid_price",
        int((~((new_p > 0) & (new_p < old_p) & (old_p > 0))).sum()),
    )
    _check(
        checks,
        "prep_product_snapshots",
        "unknown_date_type",
        int((~df["date_type"].isin(ALLOWED_DATE_TYPES)).sum()),
    )
    _check(
        checks,
        "prep_product_snapshots",
        "dlc_sold_after_expiry",
        int(
            (
                (df["date_type"] == "DLC") & (df["snapshot_date"] > df["expiry_date"])
            ).sum()
        ),
    )
    _check(
        checks,
        "prep_product_snapshots",
        "ddm_sold_past_grace",
        int(
            (
                (df["date_type"] == "DDM")
                & (
                    df["snapshot_date"]
                    > df["expiry_date"] + pd.Timedelta(days=DDM_GRACE_DAYS)
                )
            ).sum()
        ),
    )
    _check(
        checks,
        "prep_product_snapshots",
        "negative_start_stock",
        int(
            (
                pd.to_numeric(df["quantity_put_on_sale_start_of_day"], errors="coerce")
                < 0
            ).sum()
        ),
    )
    _check(
        checks,
        "prep_product_snapshots",
        "sold_exceeds_start",
        int(
            (
                pd.to_numeric(df["quantity_sold"], errors="coerce")
                > pd.to_numeric(
                    df["quantity_put_on_sale_start_of_day"], errors="coerce"
                )
            ).sum()
        ),
    )
    _check(
        checks,
        "prep_product_snapshots",
        "unbalanced_stock",
        int(
            (
                df["quantity_put_on_sale_start_of_day"]
                != df["quantity_sold"] + df["quantity_end_sales"]
            ).sum()
        ),
    )
    _check(
        checks,
        "prep_product_snapshots",
        "duplicate_keys",
        int(df.duplicated(subset=CLEAN_KEY_COLUMNS["prep_product_snapshots"]).sum()),
    )

    # --- product reference ---
    df = prep_product_reference["data"]
    _check(
        checks,
        "prep_product_reference",
        "duplicate_ean",
        int(df.duplicated(subset=["ean_code"]).sum()),
    )
    _check(
        checks,
        "prep_product_reference",
        "missing_ean",
        int(df["ean_code"].isna().sum()),
    )

    validation_df = pd.DataFrame(checks)
    n_failed = int((~validation_df["passed"]).sum())
    output_path = settings.paths.output_processed_tables / "data_quality_validation.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validation_df.to_csv(output_path, index=False)
    _save_report_json(
        {
            "generated_by": "report_data_quality_validation asset",
            "all_passed": n_failed == 0,
            "checks": checks,
        },
        "data_quality_validation.json",
    )
    context.log.info(
        "Post-cleaning validation: %d checks, %d failed -> %s",
        len(checks),
        n_failed,
        output_path,
    )
    if n_failed:
        for row in checks:
            if not row["passed"]:
                context.log.warning(
                    "FAILED CHECK: %s / %s: %d rows",
                    row["dataset"],
                    row["check"],
                    row["failing_rows"],
                )
    return Output(
        value=validation_df,
        metadata={
            "validation_file": str(output_path),
            "checks_total": len(checks),
            "checks_failed": n_failed,
            "all_passed": n_failed == 0,
        },
    )
