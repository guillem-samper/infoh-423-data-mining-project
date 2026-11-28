"""Score mined rules against a later set of validation baskets.

This module creates stable rule identifiers, recounts full rule sides in the
validation basket universe, and assigns threshold-based validation statuses.
"""

import json
import math

import pandas as pd

from analysis.products_bought_together.mining import (
    build_presence_matrix,
    count_candidate_sets,
)


# ---------------------------------------------------------------------------
# Validation output schema and rule identity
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
]


def make_rule_id(
    level: str, antecedent: tuple[str, ...], consequent: tuple[str, ...]
) -> str:
    """Serialize a taxonomy level and directional rule as a stable identifier.

    Args:
        level: Taxonomy level used to interpret the item identifiers.
        antecedent: Ordered item identifiers on the left side of the rule.
        consequent: Ordered item identifiers on the right side of the rule.

    Returns:
        A compact JSON string uniquely representing the directional rule.
    """
    return json.dumps(
        [level, antecedent, consequent],
        ensure_ascii=False,
        separators=(",", ":"),
    )


# ---------------------------------------------------------------------------
# Pooled validation scoring
# ---------------------------------------------------------------------------


def evaluate_rule_windows(
    rules: pd.DataFrame,
    basket_items: pd.DataFrame,
    validation: pd.DataFrame,
    taxonomy_columns: dict[str, str],
    training_baskets: int,
    min_count: int | None,
    min_confidence: float | None,
    min_lift: float | None,
) -> pd.DataFrame:
    """Recount rule sides and evaluate configured thresholds on validation baskets.

    Args:
        rules: Training rules with tuple-valued antecedents and consequents.
        basket_items: Validation-period basket items with taxonomy columns.
        validation: One metadata row per validation basket.
        taxonomy_columns: Mapping from taxonomy level to item column.
        training_baskets: Number of training baskets used to mine the rules.
        min_count: Optional training joint-count threshold to scale to validation.
        min_confidence: Optional inclusive minimum validation confidence.
        min_lift: Optional exclusive minimum validation lift.

    Returns:
        One validation metric and status row per supplied rule.

    Raises:
        ValueError: If basket inputs are invalid or a taxonomy is unknown.
    """
    if (
        training_baskets <= 0
        or validation.empty
        or validation["order_id"].duplicated().any()
    ):
        raise ValueError("Training and validation require nonempty, unique baskets.")
    validation_basket_count = len(validation)
    support_count_floor = (
        math.ceil(min_count * validation_basket_count / training_baskets)
        if min_count is not None
        else None
    )
    rows = []
    for level, group in rules.groupby("taxonomy_level", sort=True):
        if level not in taxonomy_columns:
            raise ValueError(f"No basket item column is configured for {level}.")
        taxonomy_rules = list(group.itertuples(index=False))
        relevant_items = {
            item
            for rule in taxonomy_rules
            for item in (*rule.antecedent, *rule.consequent)
        }
        candidate_itemsets = {(item,) for item in relevant_items}
        for rule in taxonomy_rules:
            combined_itemset = tuple(
                sorted((*rule.antecedent, *rule.consequent))
            )
            candidate_itemsets.update(
                (rule.antecedent, rule.consequent, combined_itemset)
            )

        item_column = taxonomy_columns[level]
        matching_basket_items = basket_items.loc[
            basket_items[item_column].isin(relevant_items)
        ]
        presence_matrix, item_names = build_presence_matrix(
            matching_basket_items, validation, item_column
        )
        itemset_counts = count_candidate_sets(
            presence_matrix, item_names, candidate_itemsets
        )

        for rule in taxonomy_rules:
            antecedent, consequent = rule.antecedent, rule.consequent
            antecedent_count = itemset_counts[antecedent]
            consequent_count = itemset_counts[consequent]
            joint_count = itemset_counts[
                tuple(sorted((*antecedent, *consequent)))
            ]
            has_absent_item = any(
                itemset_counts[(item,)] == 0
                for item in (*antecedent, *consequent)
            )
            confidence = (
                joint_count / antecedent_count if antecedent_count else float("nan")
            )
            lift = (
                joint_count * validation_basket_count
                / (antecedent_count * consequent_count)
                if antecedent_count and consequent_count
                else float("nan")
            )
            if (
                min_confidence is not None
                and not antecedent_count
            ) or (
                min_lift is not None
                and (not antecedent_count or not consequent_count)
            ):
                status = (
                    "item_absent" if has_absent_item else "side_not_cooccurring"
                )
            elif support_count_floor is not None and joint_count < support_count_floor:
                status = "below_support_floor"
            elif (min_confidence is not None and confidence < min_confidence) or (
                min_lift is not None and lift <= min_lift
            ):
                status = "below_confidence_or_lift"
            else:
                status = "meets_thresholds"
            support = joint_count / validation_basket_count
            antecedent_support = antecedent_count / validation_basket_count
            consequent_support = consequent_count / validation_basket_count
            rows.append(
                {
                    "rule_id": make_rule_id(level, antecedent, consequent),
                    "taxonomy_level": level,
                    "itemset_length": rule.itemset_length,
                    "period": "validation",
                    "transaction_count": validation_basket_count,
                    "support_count_floor": support_count_floor,
                    "antecedent_count": antecedent_count,
                    "consequent_count": consequent_count,
                    "joint_count": joint_count,
                    "support": support,
                    "confidence": confidence,
                    "lift": lift,
                    "leverage": support
                    - antecedent_support * consequent_support,
                    "validation_status": status,
                }
            )
    return pd.DataFrame(rows, columns=WINDOW_COLUMNS)
