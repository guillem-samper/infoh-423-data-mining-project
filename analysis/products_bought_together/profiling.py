"""Profile mapped basket sizes and item frequencies by taxonomy level.

Functions:
    build_taxonomy_baskets(items, item_column) -> (dict, dict, Series)
    summarize_taxonomy_profile(level, profile, expected_baskets) -> dict
"""

import pandas as pd


# ---------------------------------------------------------------------------
# Taxonomy-level basket and distribution summaries
# ---------------------------------------------------------------------------


def build_taxonomy_baskets(
    items: pd.DataFrame, item_column: str
) -> tuple[dict, pd.DataFrame, pd.Series]:
    """Build distinct-item baskets and frequency data for one taxonomy level.

    Args:
        items: Basket-item rows containing ``order_id`` and ``item_column``.
        item_column: Taxonomy field whose non-null values define mapped items.

    Returns:
        A profile dictionary, an order-to-item-list dictionary, and a Series of
        distinct-order counts per item.
    """
    mapped = items.loc[items[item_column].notna(), ["order_id", item_column]]
    distinct_pairs = mapped.drop_duplicates(["order_id", item_column])
    basket_lists = distinct_pairs.groupby("order_id", sort=False)[item_column].agg(list)
    item_frequencies = distinct_pairs.groupby(item_column)["order_id"].nunique()
    basket_sizes = basket_lists.map(len).astype("int64")
    return (
        {
            "transaction_count": int(len(basket_lists)),
            "basket_item_pairs": int(len(distinct_pairs)),
            "unique_items": int(len(item_frequencies)),
            "basket_sizes": basket_sizes,
            "item_frequencies": item_frequencies,
            "unmapped_item_pairs": int(items[item_column].isna().sum()),
            "orders_without_mapped_items": int(
                items["order_id"].nunique() - len(basket_lists)
            ),
        },
        dict(zip(basket_lists.index, basket_lists)),
        item_frequencies,
    )


def summarize_taxonomy_profile(
    level: str, profile: dict, expected_baskets: int
) -> dict:
    """Summarize basket shape and item-frequency tails without item labels.

    Args:
        level: Taxonomy label to include in the summary.
        profile: Profile dictionary returned by ``build_taxonomy_baskets``.
        expected_baskets: Total basket universe used for the coverage display.

    Returns:
        A dictionary of counts, percentiles and density statistics. Empty
        mapped levels have undefined distribution statistics.
    """
    sizes = profile["basket_sizes"]
    frequencies = profile["item_frequencies"]
    transactions = profile["transaction_count"]
    vocabulary = profile["unique_items"]
    # Profile density describes mapped baskets; the full universe is kept
    # separately for coverage and the mining support denominator.
    density = (
        profile["basket_item_pairs"] / (transactions * vocabulary)
        if transactions and vocabulary
        else float("nan")
    )
    size_quantiles = sizes.quantile([0.50, 0.90, 0.95, 0.99])
    frequency_quantiles = frequencies.quantile([0.10, 0.25, 0.50, 0.90, 0.95, 0.99])
    return {
        "taxonomy_level": level,
        "transactions": transactions,
        "transactions_vs_phase2_universe": f"{transactions:,}/{expected_baskets:,}",
        "unmapped_order_item_pairs_excluded": profile["unmapped_item_pairs"],
        "orders_without_mapped_items": profile["orders_without_mapped_items"],
        "distinct_basket_item_pairs": profile["basket_item_pairs"],
        "unique_items": vocabulary,
        "basket_size_min": int(sizes.min()) if not sizes.empty else None,
        "basket_size_mean": float(sizes.mean()),
        "basket_size_median": float(sizes.median()),
        "basket_size_p90": float(size_quantiles.loc[0.90]),
        "basket_size_p95": float(size_quantiles.loc[0.95]),
        "basket_size_p99": float(size_quantiles.loc[0.99]),
        "basket_size_max": int(sizes.max()) if not sizes.empty else None,
        "singleton_baskets": int(sizes.eq(1).sum()),
        "basket_size_pair_occurrences": int((sizes * (sizes - 1) // 2).sum()),
        "item_frequency_min": int(frequencies.min()) if not frequencies.empty else None,
        "item_frequency_p10": float(frequency_quantiles.loc[0.10]),
        "item_frequency_p25": float(frequency_quantiles.loc[0.25]),
        "item_frequency_median": float(frequency_quantiles.loc[0.50]),
        "item_frequency_p90": float(frequency_quantiles.loc[0.90]),
        "item_frequency_p95": float(frequency_quantiles.loc[0.95]),
        "item_frequency_p99": float(frequency_quantiles.loc[0.99]),
        "item_frequency_max": int(frequencies.max()) if not frequencies.empty else None,
        "items_seen_in_at_most_2_baskets": int(frequencies.le(2).sum()),
        "items_seen_in_at_most_5_baskets": int(frequencies.le(5).sum()),
        "binary_matrix_density": float(density),
        "binary_matrix_sparsity": float(1 - density),
        "estimated_dense_boolean_matrix_mib": float(
            transactions * vocabulary / (1024**2)
        ),
    }
