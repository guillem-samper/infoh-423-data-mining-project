"""Test frozen rule partitions against positive basket-level independence.

Functions:
    evaluate_significance(rules, windows, alpha, scope, start, end, ...)
        -> (DataFrame, DataFrame)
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
    "freeze_manifest_sha256",
    "evaluation_orders_sha256",
    "untouched_attested",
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
    freeze_manifest_sha256: str | None = None,
    evaluation_orders_sha256: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate each unique partition and map results to selected directions.

    Pooled windows must contain exactly one row per frozen rule. Reverse
    directions share one unordered partition hypothesis. Degenerate margins
    remain in the family with a correction input of one.

    Args:
        rules: Frozen directional rules with tuple-valued sides.
        windows: Pooled and monthly rule metrics, including pooled counts.
        alpha: Significance threshold in the open interval ``(0, 1)``.
        scope: Either ``exploratory`` or ``future_holdout``.
        start: Inclusive evaluation start date.
        end: Exclusive evaluation end date.
        freeze_manifest_sha256: Required freeze provenance hash for holdouts.
        evaluation_orders_sha256: Required source-order hash for holdouts.

    Returns:
        The hypothesis audit DataFrame and a rule-to-hypothesis mapping.

    Raises:
        ValueError: If scope, provenance, keys or contingency counts are invalid.
    """
    if not 0 < alpha < 1:
        raise ValueError("Significance alpha must be between zero and one.")

    if scope not in {"exploratory", "future_holdout"}:
        raise ValueError("Unsupported significance evaluation scope.")

    if scope == "future_holdout" and (
        not freeze_manifest_sha256 or not evaluation_orders_sha256
    ):
        raise ValueError("Future holdout evidence requires provenance hashes.")

    pooled = windows.loc[windows.period.eq("validation")].copy()
    if pooled.rule_id.duplicated().any():
        raise ValueError("Duplicate pooled rule evidence.")

    window_rows = pooled.set_index("rule_id").to_dict("index")
    hypotheses = {}
    links = []
    seen = set()
    for rule in rules.itertuples(index=False):
        a, b = tuple(rule.antecedent), tuple(rule.consequent)
        if not a or not b or set(a) & set(b):
            raise ValueError("Rule sides must be nonempty and disjoint.")

        a, b = tuple(sorted(a)), tuple(sorted(b))
        rule_id = make_rule_id(rule.taxonomy_level, a, b)
        if rule_id in seen or rule_id not in window_rows:
            raise ValueError("Frozen rules and pooled evidence do not match.")

        seen.add(rule_id)
        row = window_rows[rule_id]
        n, ac, bc, joint = (
            int(row["transaction_count"]),
            int(row["antecedent_count"]),
            int(row["consequent_count"]),
            int(row["joint_count"]),
        )
        if (
            n <= 0
            or not 0 <= joint <= min(ac, bc)
            or ac > n
            or bc > n
            or n - ac - bc + joint < 0
        ):
            raise ValueError("Invalid contingency table counts.")

        if b < a:
            a, b, ac, bc = b, a, bc, ac

        hypothesis_id = make_rule_id(rule.taxonomy_level, a, b)
        data = (n, ac, bc, joint)
        if hypothesis_id in hypotheses and hypotheses[hypothesis_id]["counts"] != data:
            raise ValueError("Reverse directions have inconsistent counts.")

        hypotheses[hypothesis_id] = {
            "counts": data,
            "level": rule.taxonomy_level,
            "a": a,
            "b": b,
        }
        links.append((rule_id, hypothesis_id))

    if seen != set(window_rows):
        raise ValueError("Frozen rules and pooled evidence do not match.")

    records, correction_values = [], []
    for hypothesis_id, entry in sorted(hypotheses.items()):
        n, ac, bc, joint = entry["counts"]
        # Fisher's test requires non-degenerate row and column margins.
        testable = 0 < ac < n and 0 < bc < n
        p = None
        if testable:
            table = [[joint, ac - joint], [bc - joint, n - ac - bc + joint]]
            p = float(fisher_exact(table, alternative="greater").pvalue)
        # Retain untestable hypotheses in the declared family conservatively.
        correction_values.append(p if p is not None else 1.0)
        records.append(
            {
                "hypothesis_id": hypothesis_id,
                "taxonomy_level": entry["level"],
                "itemset_length": len(entry["a"]) + len(entry["b"]),
                "side_a": json.dumps(
                    entry["a"], ensure_ascii=False, separators=(",", ":")
                ),
                "side_b": json.dumps(
                    entry["b"], ensure_ascii=False, separators=(",", ":")
                ),
                "transaction_count": n,
                "side_a_count": ac,
                "side_b_count": bc,
                "joint_count": joint,
                "testability": "testable" if testable else "degenerate_margin",
                "raw_p_value": p,
                "family_size": len(hypotheses),
                "alpha": alpha,
                "test": "fisher_exact_greater",
                "correction": "benjamini_yekutieli",
                "evaluation_scope": scope,
                "evaluation_start": start,
                "evaluation_end_exclusive": end,
                "freeze_manifest_sha256": freeze_manifest_sha256,
                "evaluation_orders_sha256": evaluation_orders_sha256,
                "untouched_attested": scope == "future_holdout",
            }
        )

    adjusted = (
        false_discovery_control(correction_values, method="by")
        if correction_values
        else []
    )
    for record, q in zip(records, adjusted):
        record["adjusted_p_value"] = float(q)
        record["significant"] = record["testability"] == "testable" and q <= alpha

    audit = pd.DataFrame(records, columns=AUDIT_COLUMNS)
    link_frame = pd.DataFrame(links, columns=["rule_id", "hypothesis_id"])
    return audit, link_frame
