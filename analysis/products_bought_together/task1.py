"""Mine and evaluate product association rules for workstream 6.

Functions: build_taxonomy, build_basket_tables, calculate_retention,
calculate_composite. Additional orchestration and evaluation functions are
defined in their corresponding sections below.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# -------------------------------------------------------------------------------------- Preparation


def build_taxonomy(reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build product taxonomy and deterministic concept-category ancestors.

    Args:
        reference: Cutoff-specific cleaned product reference.

    Process:
        Validate EAN uniqueness and select each concept's most frequent category,
        using the number of distinct EANs and alphabetical tie breaking.

    Returns:
        Product taxonomy and one modal category per concept.
    """
    required = {"ean_code", "product_concept", "main_category"}
    if not required.issubset(reference.columns):
        raise ValueError(f"Reference is missing columns: {sorted(required - set(reference.columns))}")
    if reference["ean_code"].isna().any() or reference["ean_code"].duplicated().any():
        raise ValueError("Product reference must have one non-null row per EAN")
    taxonomy = reference.copy()
    taxonomy["category_l2"] = taxonomy["main_category"].fillna("__unknown_category__")
    counts = (
        taxonomy.dropna(subset=["product_concept", "main_category"])
        .groupby(["product_concept", "main_category"], as_index=False)["ean_code"]
        .nunique()
        .sort_values(["product_concept", "ean_code", "main_category"], ascending=[True, False, True])
    )
    ancestors = counts.drop_duplicates("product_concept")[["product_concept", "main_category"]].rename(
        columns={"main_category": "modal_category"}
    )
    concepts = taxonomy[["product_concept"]].dropna().drop_duplicates()
    ancestors = concepts.merge(ancestors, on="product_concept", how="left", validate="one_to_one")
    ancestors["modal_category"] = ancestors["modal_category"].fillna("__unknown_category__")
    return taxonomy, ancestors


def build_basket_tables(orders: pd.DataFrame, taxonomy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build binary order-item records and unique basket metadata.

    Args:
        orders: Clean customer order lines with normalized dates.
        taxonomy: Cutoff-specific product taxonomy.

    Process:
        Validate order-level attributes, collapse repeated EANs, and attach taxonomy.

    Returns:
        Item presences and basket metadata, including orders with unknown taxonomy.
    """
    attributes = ["user_id", "order_date", "pick_up_date", "pickup_point"]
    required = {"order_id", "ean_code", *attributes}
    if not required.issubset(orders.columns):
        raise ValueError(f"Orders are missing columns: {sorted(required - set(orders.columns))}")
    if orders[list(required)].isna().any().any():
        raise ValueError("Orders have null basket identifiers or metadata")
    if (orders.groupby("order_id")[attributes].nunique(dropna=False) > 1).any().any():
        raise ValueError("An order has inconsistent user, date, or pickup point")
    baskets = orders[["order_id", *attributes]].drop_duplicates("order_id").sort_values("order_id").reset_index(drop=True)
    baskets["week"] = baskets["order_date"] - pd.to_timedelta(baskets["order_date"].dt.day_of_week, unit="D")
    presences = orders[["order_id", "ean_code"]].drop_duplicates()
    presences = presences.merge(taxonomy[["ean_code", "product_concept", "category_l2"]], on="ean_code", how="left", validate="many_to_one")
    presences["category_l2"] = presences["category_l2"].fillna("__unknown_category__")
    return presences, baskets


# -------------------------------------------------------------------------------------- Ranking


def calculate_retention(tuning_lift: np.ndarray, validation_lift: np.ndarray) -> np.ndarray:
    """Calculate validation retention without treating unknown stability as zero.

    Args:
        tuning_lift: Lift values in tuning training.
        validation_lift: Corresponding validation lift values.

    Process:
        Divide lift excesses where the training excess is positive and clip to [0, 1].

    Returns:
        Retention values, with NaN for undefined or non-positive training excess.
    """
    tuning = np.asarray(tuning_lift, dtype=float)
    validation = np.asarray(validation_lift, dtype=float)
    result = np.full(tuning.shape, np.nan)
    valid = np.isfinite(tuning) & np.isfinite(validation) & (tuning > 1)
    result[valid] = np.clip((validation[valid] - 1) / (tuning[valid] - 1), 0, 1)
    return result


def calculate_composite(components: pd.DataFrame, weights: dict[str, float]) -> tuple[pd.DataFrame, pd.Series]:
    """Rank components within a candidate family and compute weighted scores.

    Args:
        components: Raw values for each scoring component.
        weights: Non-negative component weights.

    Process:
        Assign average percentile ranks, replace undefined ranks with zero, and weight.

    Returns:
        Component percentiles and their weighted mean.
    """
    if set(weights) != set(components.columns) or any(value < 0 for value in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("Weights must match components, be non-negative, and have a positive sum")
    ranks = components.replace([np.inf, -np.inf], np.nan).rank(method="average", pct=True).fillna(0.0)
    weighted = ranks.mul(pd.Series(weights), axis="columns").sum(axis=1) / sum(weights.values())
    return ranks, weighted