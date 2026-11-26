"""Evaluate frozen association rules and observed per-item snapshot context.

Functions:
    make_rule_id(level, antecedent, consequent) -> str
    make_windows(start, end) -> dict
    evaluate_rule_windows(rules, basket_items, basket_metadata, taxonomy_columns,
        windows, discovery_baskets, min_count, min_confidence, min_lift) -> DataFrame
    collect_item_snapshot_context(rules, product_reference, snapshot_categories,
        snapshot_path, windows) -> (DataFrame, DataFrame)
"""

import json
import math
from datetime import date
from pathlib import Path

import pandas as pd

from analysis.products_bought_together.baskets import prepare_product_taxonomy
from analysis.products_bought_together.mining import (
    build_presence_matrix,
    count_candidate_sets,
)
from analysis.products_bought_together.snapshots import (
    SNAPSHOT_CONTEXT_COLUMNS,
    combine_snapshot_periods,
    summarize_snapshot_period,
)


# ---------------------------------------------------------------------------
# Rule identity and validation windows
# ---------------------------------------------------------------------------

WINDOW_COLUMNS = [
    "rule_id",
    "taxonomy_level",
    "itemset_length",
    "period",
    "transaction_count",
    "support_count_floor",
    "antecedent_count",
    "consequent_count",
    "joint_count",
    "support",
    "confidence",
    "lift",
    "leverage",
    "validation_status",
    "absent_constituent_count",
    "antecedent_cooccurs",
    "consequent_cooccurs",
]


def make_rule_id(
    level: str, antecedent: tuple[str, ...], consequent: tuple[str, ...]
) -> str:
    """Encode a rule's taxonomy and ordered item lists as compact JSON.

    Args:
        level: Taxonomy level.
        antecedent: Ordered antecedent items.
        consequent: Ordered consequent items.

    Returns:
        A JSON string that avoids ambiguity from item-name delimiters.
    """
    return json.dumps(
        [level, antecedent, consequent], ensure_ascii=False, separators=(",", ":")
    )


def make_windows(start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Create pooled and calendar-month validation windows.

    Args:
        start: Inclusive validation start.
        end: Exclusive validation end, later than ``start``.

    Returns:
        A mapping of period names to clipped, half-open timestamp pairs.

    Raises:
        ValueError: If the boundaries are not strictly increasing.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end:
        raise ValueError("Validation window must have increasing boundaries.")

    windows = {"validation": (start, end)}
    for month in pd.period_range(start, end - pd.Timedelta(days=1), freq="M"):
        windows[str(month)] = (
            max(month.start_time, start),
            min((month + 1).start_time, end),
        )

    return windows


# ---------------------------------------------------------------------------
# Frozen-rule validation and snapshot evidence
# ---------------------------------------------------------------------------


def evaluate_rule_windows(
    rules: pd.DataFrame,
    basket_items: pd.DataFrame,
    basket_metadata: pd.DataFrame,
    taxonomy_columns: dict[str, str],
    windows: dict,
    discovery_baskets: int,
    min_count: int,
    min_confidence: float,
    min_lift: float,
) -> pd.DataFrame:
    """Evaluate frozen discovery rules in each supplied validation window.

    Args:
        rules: Discovery rules with taxonomy, itemset length and tuple sides.
        basket_items: Basket-item rows for all taxonomy levels.
        basket_metadata: One dated row per order in the basket universe.
        taxonomy_columns: Mapping from taxonomy levels to item columns.
        windows: Period names mapped to inclusive-start, exclusive-end pairs.
        discovery_baskets: Number of baskets used to discover rules.
        min_count: Discovery joint-count threshold, scaled to each window.
        min_confidence: Inclusive confidence threshold.
        min_lift: Exclusive lift threshold.

    Returns:
        One row per rule and period, with counts, metrics and pooled status.

    Raises:
        ValueError: If counts, metadata, taxonomy mapping or windows are invalid.
    """
    if discovery_baskets <= 0 or min_count < 1:
        raise ValueError("Discovery count and minimum count must be positive.")

    if basket_metadata["order_id"].duplicated().any():
        raise ValueError("Basket metadata must contain one row per order.")

    rows = []
    for level, group in rules.groupby("taxonomy_level", sort=True):
        if level not in taxonomy_columns:
            raise ValueError(f"No basket item column is configured for {level}.")

        level_rules = list(group.itertuples(index=False))
        relevant = {
            item for rule in level_rules for item in rule.antecedent + rule.consequent
        }
        candidates = {(item,) for item in relevant}
        for rule in level_rules:
            candidates.update(
                (
                    rule.antecedent,
                    rule.consequent,
                    tuple(sorted(rule.antecedent + rule.consequent)),
                )
            )

        column = taxonomy_columns[level]
        relevant_items = basket_items.loc[basket_items[column].isin(relevant)]
        for period, (start, end) in windows.items():
            window = basket_metadata.loc[
                basket_metadata["order_date"].ge(start)
                & basket_metadata["order_date"].lt(end)
            ]
            n = len(window)
            if not n:
                raise ValueError(f"Temporal window {period!r} contains no baskets.")

            matrix, names = build_presence_matrix(relevant_items, window, column)
            counts = count_candidate_sets(matrix, names, candidates)
            # Scale the discovery support floor to this window's basket count.
            floor = math.ceil(min_count * n / discovery_baskets)
            for rule in level_rules:
                antecedent, consequent = rule.antecedent, rule.consequent
                a, b = counts[antecedent], counts[consequent]
                joint = counts[tuple(sorted(antecedent + consequent))]
                absent = sum(counts[(item,)] == 0 for item in antecedent + consequent)
                confidence = joint / a if a else float("nan")
                lift = joint * n / (a * b) if a and b else float("nan")
                # Statuses apply to pooled validation only; absent items take
                # precedence over missing side co-occurrence and thresholds.
                if period != "validation":
                    status = None
                elif absent:
                    status = "item_absent"
                elif not a or not b:
                    status = "side_not_cooccurring"
                elif joint < floor:
                    status = "below_support_floor"
                elif confidence < min_confidence or lift <= min_lift:
                    status = "below_confidence_or_lift"
                else:
                    status = "meets_thresholds"

                rows.append(
                    {
                        "rule_id": make_rule_id(level, antecedent, consequent),
                        "taxonomy_level": level,
                        "itemset_length": rule.itemset_length,
                        "period": period,
                        "transaction_count": n,
                        "support_count_floor": floor,
                        "antecedent_count": a,
                        "consequent_count": b,
                        "joint_count": joint,
                        "support": joint / n,
                        "confidence": confidence,
                        "lift": lift,
                        "leverage": joint / n - (a / n) * (b / n),
                        "validation_status": status,
                        "absent_constituent_count": absent,
                        "antecedent_cooccurs": bool(a),
                        "consequent_cooccurs": bool(b),
                    }
                )

    return pd.DataFrame(rows, columns=WINDOW_COLUMNS)


def collect_item_snapshot_context(
    rules: pd.DataFrame,
    product_reference: pd.DataFrame,
    snapshot_categories: pd.DataFrame,
    snapshot_path: Path,
    windows: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect monthly and pooled snapshot evidence for frozen rule items.

    Args:
        rules: Frozen rules whose tuple sides identify relevant items.
        product_reference: Catalog used to map product identifiers.
        snapshot_categories: EAN/category observations used for imputation.
        snapshot_path: Parquet snapshot file with the context columns.
        windows: Pooled and monthly half-open validation periods.

    Returns:
        A complete rule-item/period context table and monthly audit DataFrame.
        Items with no observations have zero observed days.

    Raises:
        ValueError: If a monthly snapshot contains unmatched product-days or
            the taxonomy or snapshot data is invalid.
    """
    taxonomy, taxonomy_report = prepare_product_taxonomy(
        product_reference, snapshot_categories
    )
    contexts, audit = [], []
    for period, (start, end) in windows.items():
        if period == "validation":
            continue

        snapshot_rows = pd.read_parquet(
            snapshot_path,
            columns=SNAPSHOT_CONTEXT_COLUMNS,
            filters=[
                ("snapshot_date", ">=", date.fromisoformat(str(start.date()))),
                ("snapshot_date", "<", date.fromisoformat(str(end.date()))),
            ],
        )
        context, report = summarize_snapshot_period(
            snapshot_rows, taxonomy, period, start, end
        )
        if report["unmatched_product_days"]:
            raise ValueError(f"Unmatched snapshot product-days in {period}.")

        contexts.append(context)
        audit.append({"period": period, **report, **taxonomy_report})

    context = combine_snapshot_periods(contexts)
    keys = sorted(
        {
            (rule.taxonomy_level, item)
            for rule in rules.itertuples(index=False)
            for item in rule.antecedent + rule.consequent
        }
    )
    # Left-join against every requested item/period to retain missing evidence.
    desired = pd.DataFrame(
        [(level, period, item) for level, item in keys for period in windows],
        columns=["taxonomy_level", "period", "item"],
    )
    fields = [
        "taxonomy_level",
        "period",
        "item",
        "snapshot_days",
        "in_stock_days",
        "in_stock_rate",
        "mean_new_price",
        "mean_discount_rate",
    ]
    if context.empty:
        context = pd.DataFrame(columns=fields)

    result = desired.merge(
        context[fields], on=fields[:3], how="left", validate="one_to_one"
    )
    for column in ("snapshot_days", "in_stock_days"):
        result[column] = result[column].fillna(0).astype("int64")

    result["has_snapshot_context"] = result["snapshot_days"].gt(0)
    return result, pd.DataFrame(audit)
