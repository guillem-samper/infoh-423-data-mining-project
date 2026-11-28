"""Evaluate whether selected rule partitions associate in validation baskets.

The module collapses reverse directions into unique unordered hypotheses,
performs one-sided Fisher exact tests, and optionally adjusts the family of
p-values with the Benjamini-Yekutieli procedure.
"""

import json

import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact

from analysis.products_bought_together.temporal import make_rule_id


AUDIT_COLUMNS = [
    "hypothesis_id",
    "taxonomy_level",
    "itemset_length",
    "side_a",
    "side_b",
    "transaction_count",
    "side_a_count",
    "side_b_count",
    "joint_count",
    "testability",
    "raw_p_value",
    "adjusted_p_value",
    "significant",
    "family_size",
    "alpha",
    "test",
    "correction",
    "evaluation_scope",
    "evaluation_start",
    "evaluation_end_exclusive",
]


# ---------------------------------------------------------------------------
# Hypothesis family construction and multiple-testing correction
# ---------------------------------------------------------------------------


def evaluate_significance(
    rules: pd.DataFrame,
    windows: pd.DataFrame,
    alpha: float,
    scope: str,
    start: str,
    end: str,
    use_by: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate each unique partition and map results to selected directions.

    Pooled windows must contain exactly one row per training rule. Reverse
    directions share one unordered partition hypothesis. Degenerate margins
    remain in the family with a correction input of one.

    Args:
        rules: Training directional rules with tuple-valued sides.
        windows: Pooled and monthly rule metrics, including pooled counts.
        alpha: Significance threshold in the open interval ``(0, 1)``.
        scope: Must be ``exploratory``.
        start: Inclusive evaluation start date.
        end: Exclusive evaluation end date.
        use_by: Whether to correct the complete family with Benjamini-Yekutieli.

    Returns:
        The hypothesis audit DataFrame and a rule-to-hypothesis mapping.

    Raises:
        ValueError: If scope, provenance, keys or contingency counts are invalid.
    """
    if not 0 < alpha < 1:
        raise ValueError("Significance alpha must be between zero and one.")

    if scope != "exploratory":
        raise ValueError("Unsupported significance evaluation scope.")

    pooled = windows.loc[windows.period.eq("validation")].copy()
    if pooled.rule_id.duplicated().any():
        raise ValueError("Duplicate pooled rule evidence.")

    window_rows = pooled.set_index("rule_id").to_dict("index")
    hypotheses = {}
    rule_hypothesis_links = []
    seen_rule_ids = set()
    for rule in rules.itertuples(index=False):
        antecedent = tuple(rule.antecedent)
        consequent = tuple(rule.consequent)
        if (
            not antecedent
            or not consequent
            or set(antecedent) & set(consequent)
        ):
            raise ValueError("Rule sides must be nonempty and disjoint.")

        antecedent = tuple(sorted(antecedent))
        consequent = tuple(sorted(consequent))
        rule_id = make_rule_id(rule.taxonomy_level, antecedent, consequent)
        if rule_id in seen_rule_ids or rule_id not in window_rows:
            raise ValueError("Training rules and pooled evidence do not match.")

        seen_rule_ids.add(rule_id)
        row = window_rows[rule_id]
        transaction_count = int(row["transaction_count"])
        antecedent_count = int(row["antecedent_count"])
        consequent_count = int(row["consequent_count"])
        joint_count = int(row["joint_count"])
        if (
            transaction_count <= 0
            or not 0
            <= joint_count
            <= min(antecedent_count, consequent_count)
            or antecedent_count > transaction_count
            or consequent_count > transaction_count
            or transaction_count
            - antecedent_count
            - consequent_count
            + joint_count
            < 0
        ):
            raise ValueError("Invalid contingency table counts.")

        if consequent < antecedent:
            antecedent, consequent = consequent, antecedent
            antecedent_count, consequent_count = (
                consequent_count,
                antecedent_count,
            )

        hypothesis_id = make_rule_id(
            rule.taxonomy_level, antecedent, consequent
        )
        counts = (
            transaction_count,
            antecedent_count,
            consequent_count,
            joint_count,
        )
        if (
            hypothesis_id in hypotheses
            and hypotheses[hypothesis_id]["counts"] != counts
        ):
            raise ValueError("Reverse directions have inconsistent counts.")

        hypotheses[hypothesis_id] = {
            "counts": counts,
            "level": rule.taxonomy_level,
            "antecedent": antecedent,
            "consequent": consequent,
        }
        rule_hypothesis_links.append((rule_id, hypothesis_id))

    if seen_rule_ids != set(window_rows):
        raise ValueError("Training rules and pooled evidence do not match.")

    hypothesis_records = []
    correction_values = []
    for hypothesis_id, entry in sorted(hypotheses.items()):
        (
            transaction_count,
            antecedent_count,
            consequent_count,
            joint_count,
        ) = entry["counts"]
        # Fisher's test requires non-degenerate row and column margins.
        testable = (
            0 < antecedent_count < transaction_count
            and 0 < consequent_count < transaction_count
        )
        raw_p_value = None
        if testable:
            contingency_table = [
                [
                    joint_count,
                    antecedent_count - joint_count,
                ],
                [
                    consequent_count - joint_count,
                    transaction_count
                    - antecedent_count
                    - consequent_count
                    + joint_count,
                ],
            ]
            raw_p_value = float(
                fisher_exact(contingency_table, alternative="greater").pvalue
            )
        # Retain untestable hypotheses in the declared family conservatively.
        correction_values.append(
            raw_p_value if raw_p_value is not None else 1.0
        )
        hypothesis_records.append(
            {
                "hypothesis_id": hypothesis_id,
                "taxonomy_level": entry["level"],
                "itemset_length": len(entry["antecedent"])
                + len(entry["consequent"]),
                "side_a": json.dumps(
                    entry["antecedent"],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "side_b": json.dumps(
                    entry["consequent"],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                "transaction_count": transaction_count,
                "side_a_count": antecedent_count,
                "side_b_count": consequent_count,
                "joint_count": joint_count,
                "testability": "testable" if testable else "degenerate_margin",
                "raw_p_value": raw_p_value,
                "family_size": len(hypotheses),
                "alpha": alpha,
                "test": "fisher_exact_greater",
                "correction": "benjamini_yekutieli" if use_by else None,
                "evaluation_scope": scope,
                "evaluation_start": start,
                "evaluation_end_exclusive": end,
            }
        )

    adjusted = (
        false_discovery_control(correction_values, method="by")
        if correction_values and use_by
        else []
    )
    for index, record in enumerate(hypothesis_records):
        adjusted_p_value = float(adjusted[index]) if use_by else None
        record["adjusted_p_value"] = adjusted_p_value
        p_value_for_decision = (
            adjusted_p_value if use_by else record["raw_p_value"]
        )
        record["significant"] = (
            p_value_for_decision is not None
            and record["testability"] == "testable"
            and p_value_for_decision <= alpha
        )

    audit = pd.DataFrame(hypothesis_records, columns=AUDIT_COLUMNS)
    link_frame = pd.DataFrame(
        rule_hypothesis_links, columns=["rule_id", "hypothesis_id"]
    )
    return audit, link_frame
