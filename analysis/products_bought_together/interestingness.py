"""Assemble exploratory candidates and their supporting evidence.

Functions:
    _json_value(value) -> JSON-compatible scalar
    build_interesting_rules(significant_rules, windows, context, periods)
        -> DataFrame
"""

import json
import math

import pandas as pd


# ---------------------------------------------------------------------------
# Evidence normalization and candidate selection
# ---------------------------------------------------------------------------


def _json_value(value):
    """Convert a scalar to a JSON-compatible value without hiding invalid data.

    Args:
        value: pandas, NumPy or Python scalar from an evidence table.

    Returns:
        A Python scalar, or ``None`` for a missing value.

    Raises:
        ValueError: If the value is an infinite or NaN float.
    """
    if pd.isna(value):
        return None

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Evidence contains a nonfinite value.")

    if hasattr(value, "item"):
        return value.item()

    return value


def build_interesting_rules(
    significant_rules: pd.DataFrame,
    windows: pd.DataFrame,
    context: pd.DataFrame,
    periods: list[str],
) -> pd.DataFrame:
    """Keep significant directions that pass pooled practical criteria.

    Args:
        significant_rules: Discovery rules with exploratory significance evidence.
        windows: Pooled and monthly metrics keyed by rule and period.
        context: Pooled and monthly snapshot context keyed by taxonomy and item.
        periods: Expected monthly validation period labels.

    Returns:
        A sorted DataFrame of selected directions with evidence serialized as
        compact JSON strings.

    Raises:
        ValueError: If identifiers, rule sides, or evidence keys are invalid.
    """
    if significant_rules.rule_id.duplicated().any():
        raise ValueError("Duplicate significant rule IDs.")

    if len(periods) != len(set(periods)) or "validation" in periods:
        raise ValueError("Monthly periods must be unique and exclude validation.")
    # Normalize period order once so every rule receives identically ordered evidence.
    periods = sorted(periods)
    selected = significant_rules.loc[
        significant_rules.validation_status.eq("meets_thresholds")
    ].copy()
    if windows.duplicated(["rule_id", "period"]).any():
        raise ValueError("Duplicate rule-window keys.")

    pooled_context = context.loc[context.period.eq("validation")]
    if pooled_context.duplicated(["taxonomy_level", "item"]).any():
        raise ValueError("Duplicate pooled item-context keys.")

    context_by_key = pooled_context.set_index(["taxonomy_level", "item"]).to_dict(
        "index"
    )
    monthly = windows.loc[
        windows.rule_id.isin(selected.rule_id) & windows.period.ne("validation")
    ]
    monthly_by_rule = {
        rule_id: frame.set_index("period")
        for rule_id, frame in monthly.groupby("rule_id", sort=False)
    }

    itemsets, discovery_baselines, later_baselines = [], [], []
    monthly_evidence, item_evidence = [], []
    for rule in selected.itertuples(index=False):
        sides = {}
        labels = {}
        for side in ("antecedent", "consequent"):
            sides[side] = json.loads(getattr(rule, side))
            labels[side] = json.loads(getattr(rule, f"{side}_labels"))
            if not isinstance(sides[side], list) or not sides[side]:
                raise ValueError("Rule sides must be nonempty lists.")

            if not isinstance(labels[side], list) or len(labels[side]) != len(
                sides[side]
            ):
                raise ValueError("Rule items and labels do not match.")

        items = sides["antecedent"] + sides["consequent"]
        if (
            any(not isinstance(item, str) for item in items)
            or len(set(items)) != len(items)
            or len(items) != rule.itemset_length
        ):
            raise ValueError(
                "Rule items must be distinct strings with matching length."
            )

        if rule.transaction_count <= 0 or rule.validation_transaction_count <= 0:
            raise ValueError("Rule periods must contain baskets.")

        itemsets.append(
            json.dumps(
                [rule.taxonomy_level, sorted(items)],
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        discovery_baselines.append(rule.consequent_count / rule.transaction_count)
        later_baselines.append(
            rule.validation_consequent_count / rule.validation_transaction_count
        )

        frame = monthly_by_rule.get(rule.rule_id)
        if frame is None or set(frame.index) != set(periods):
            raise ValueError("Rule is missing or has unexpected monthly evidence.")

        monthly_rows = []
        for period in periods:
            row = frame.loc[period]
            if (
                row["taxonomy_level"] != rule.taxonomy_level
                or row["itemset_length"] != rule.itemset_length
            ):
                raise ValueError("Monthly evidence disagrees with rule identity.")

            monthly_rows.append(
                {
                    "period": period,
                    "transaction_count": _json_value(row["transaction_count"]),
                    "joint_count": _json_value(row["joint_count"]),
                    "confidence": _json_value(row["confidence"]),
                    "lift": _json_value(row["lift"]),
                }
            )

        monthly_evidence.append(
            json.dumps(monthly_rows, ensure_ascii=False, separators=(",", ":"))
        )

        context_rows = []
        for side in ("antecedent", "consequent"):
            for item, label in zip(sides[side], labels[side]):
                key = (rule.taxonomy_level, item)
                if key not in context_by_key:
                    raise ValueError("Pooled snapshot evidence is missing a rule item.")

                row = context_by_key[key]
                context_rows.append(
                    {
                        "side": side,
                        "item": item,
                        "item_label": label,
                        "snapshot_days": _json_value(row["snapshot_days"]),
                        "in_stock_days": _json_value(row["in_stock_days"]),
                        "in_stock_rate": _json_value(row["in_stock_rate"]),
                        "has_snapshot_context": _json_value(
                            row["has_snapshot_context"]
                        ),
                    }
                )

        item_evidence.append(
            json.dumps(context_rows, ensure_ascii=False, separators=(",", ":"))
        )

    selected["itemset_group_id"] = pd.Series(
        itemsets, index=selected.index, dtype="object"
    )
    selected["consequent_baseline"] = pd.Series(
        discovery_baselines, index=selected.index, dtype="float64"
    )
    selected["validation_consequent_baseline"] = pd.Series(
        later_baselines, index=selected.index, dtype="float64"
    )
    selected["monthly_evidence"] = pd.Series(
        monthly_evidence, index=selected.index, dtype="object"
    )
    selected["item_snapshot_evidence"] = pd.Series(
        item_evidence, index=selected.index, dtype="object"
    )
    selected["selection_reason"] = "practical_thresholds_and_exploratory_significance"
    selected["review_status"] = "business_review_needed"
    selected["availability_status"] = "customer_availability_not_verified"
    return selected.sort_values(
        ["taxonomy_level", "itemset_length", "rule_rank", "rule_id"], kind="stable"
    ).reset_index(drop=True)
