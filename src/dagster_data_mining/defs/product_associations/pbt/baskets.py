"""Stage 2: baskets. One basket per order_id, binary presence of each item.

Outputs are row-level (order-level) tables; they are written to data/processed/
only, which is git-ignored. Only aggregates go to outputs/ and reports/.

Functions: calculate_week_start, build_basket_items, validate_basket_items,
build_presence_matrix, find_order_ids_with_items.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa
from scipy import sparse

from .audit import build_exclusion_flags
from .windows import build_window_bounds

ORDER_COLS = ["order_id", "user_id", "pickup_point", "pick_up_date", "order_date", "regular_client"]


# -------------------------------------------------------------------------------------- Basket preparation


def calculate_week_start(order_date: pd.Series) -> pd.Series:
    """Find the Monday starting each order's calendar week.

    Args: order_date: Series of calendar dates.
    Process: Subtract each date's weekday offset.
    Returns: Week-start dates.
    """
    return order_date - pd.to_timedelta(order_date.dt.day_of_week, unit="D")


def build_basket_items(orders: pd.DataFrame, tax: pd.DataFrame,
                       cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (basket_items, baskets, flow).

    basket_items: one row per (order_id, ean_code) presence, with the item at every level
    (ean_code, product_concept, category_l2), the line-level source `shop_branch` (first line, by sku),
    and annotation fields (quantity summed, mean prices, date_type, earliest expiry day).
    baskets: one row per order with item counts per level and window membership.

    Args: orders: Order lines; tax: EAN taxonomy; cfg: audit, taxonomy and split settings.
    Process: Apply exclusions, deduplicate presences and aggregate basket metadata.
    Returns: Basket-item rows, basket rows and flow counts.
    """
    flow: dict = {"raw_lines": len(orders), "raw_orders": int(orders["order_id"].nunique())}
    _, applied = build_exclusion_flags(orders, cfg["audit"])
    flow["excluded_lines"] = int(applied.sum())
    kept = orders.loc[~applied]
    mapped = kept["ean_code"].isin(tax["ean_code"])
    flow["unmapped_lines"] = int((~mapped).sum())
    kept = kept.loc[mapped].sort_values(["order_id", "ean_code", "sku"])
    flow["lines_kept"] = len(kept)

    items = (kept.groupby(["order_id", "ean_code"], sort=True)
             .agg(quantity=("quantity", "sum"), n_lines=("sku", "size"), shop_branch=("shop_branch", "first"),
                  n_branches=("shop_branch", "nunique"), old_price=("old_price", "mean"),
                  new_price=("new_price", "mean"), date_type=("date_type", "first"),
                  expiry_day=("expiry_day", "min")).reset_index())
    flow["presences"] = len(items)
    flow["duplicate_lines_collapsed"] = flow["lines_kept"] - flow["presences"]

    order_attrs = kept.drop_duplicates("order_id")[ORDER_COLS]
    order_attrs = order_attrs.assign(week=calculate_week_start(order_attrs["order_date"]))
    items = (items.merge(order_attrs, on="order_id", how="left")
             .merge(tax[["ean_code", "product_concept", "category_l2"]], on="ean_code", how="left"))
    items = items[["order_id", "user_id", "shop_branch", "pickup_point", "pick_up_date", "order_date", "week",
                   "regular_client", "ean_code", "product_concept", "category_l2", "quantity", "n_lines",
                   "n_branches", "old_price", "new_price", "date_type", "expiry_day"]]

    unknown = cfg["taxonomy"]["unknown_category"]
    per_order = items.groupby("order_id", sort=True)
    baskets = order_attrs.set_index("order_id").loc[per_order.size().index].reset_index()
    baskets["n_items_l0"] = per_order["ean_code"].nunique().to_numpy()
    baskets["n_items_l1"] = per_order["product_concept"].nunique().to_numpy()
    known = items[items["category_l2"] != unknown]
    n2 = known.groupby("order_id")["category_l2"].nunique()
    baskets["n_items_l2"] = baskets["order_id"].map(n2).fillna(0).astype(int)
    baskets["ge2_items"] = baskets["n_items_l0"] >= cfg["baskets"]["min_items_sensitivity"]
    lo, hi = baskets["order_date"].min(), baskets["order_date"].max()
    for name, (a, b) in build_window_bounds(cfg["splits"], lo, hi).items():
        baskets[f"in_{name}"] = (baskets["order_date"] >= a) & (baskets["order_date"] <= b)
    flow["orders"] = len(baskets)
    flow["orders_emptied"] = flow["raw_orders"] - flow["orders"]
    return items, baskets, flow


def validate_basket_items(items: pd.DataFrame, baskets: pd.DataFrame) -> None:
    """Validate basket and item-presence tables.

    Args: items: Basket-item presences; baskets: one row per order.
    Process: Check the item schema, matching orders and basket invariants.
    Returns: None; raises when a validation fails.
    """
    schema = pa.DataFrameSchema(
        {
            "order_id": pa.Column(nullable=False),
            "user_id": pa.Column(nullable=False),
            "ean_code": pa.Column(nullable=False),
            "product_concept": pa.Column(nullable=False),
            "category_l2": pa.Column(nullable=False),
            "quantity": pa.Column(checks=pa.Check.ge(1), nullable=False),
            "n_lines": pa.Column(checks=pa.Check.ge(1), nullable=False),
            "shop_branch": pa.Column(nullable=False),
            "pickup_point": pa.Column(nullable=False),
        },
        unique=["order_id", "ean_code"], strict=False, coerce=False)
    schema.validate(items, lazy=True)
    assert baskets["order_id"].is_unique, "baskets must have one row per order_id"
    assert set(items["order_id"]) == set(baskets["order_id"]), "basket_items and baskets disagree on orders"
    assert (baskets["n_items_l0"] >= 1).all(), "empty basket"
    assert (baskets["n_items_l1"] <= baskets["n_items_l0"]).all(), "more concepts than EANs in a basket"


def build_presence_matrix(items: pd.DataFrame, order_ids: pd.Index | np.ndarray, level_col: str,
                    exclude: tuple[str, ...] = ()) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Binary baskets x items CSR matrix (int32) for one taxonomy level.

    Rows follow `order_ids` so single-item and item-less baskets stay in the denominator.
    Items are deduplicated within each basket, which is the L1/L2 rule of the brief.

    Args: items: Basket-item rows; order_ids: ordered baskets; level_col: item column;
        exclude: labels to omit.
    Process: Deduplicate presences and encode rows and item columns.
    Returns: Sparse binary matrix and aligned item labels.
    """
    d = items.loc[~items[level_col].isin(exclude), ["order_id", level_col]].drop_duplicates()
    rows = pd.Index(order_ids).get_indexer(d["order_id"])
    if (rows < 0).any():
        raise ValueError("basket_items contains order_ids absent from order_ids")
    codes, labels = pd.factorize(d[level_col], sort=True)
    X = sparse.csr_matrix((np.ones(len(d), dtype=np.int32), (rows, codes)),
                          shape=(len(order_ids), len(labels)), dtype=np.int32)
    return X, np.asarray(labels)


def find_order_ids_with_items(items: pd.DataFrame, level_col: str, values: list[str]) -> np.ndarray:
    """Find orders containing all requested items.

    Args: items: Basket-item rows; level_col: taxonomy column; values: requested labels.
    Process: Count distinct matching labels per order.
    Returns: Order identifiers containing every requested label.
    """
    d = items.loc[items[level_col].isin(values), ["order_id", level_col]].drop_duplicates()
    counts = d.groupby("order_id")[level_col].nunique()
    return counts.index[counts == len(set(values))].to_numpy()
