"""Test significance hypothesis grouping and p-value correction.

The synthetic cases verify reverse-direction deduplication, degenerate
contingency tables, Fisher exact values, and invalid input handling.
"""

import unittest

import pandas as pd
from scipy.stats import fisher_exact

from analysis.products_bought_together.significance import evaluate_significance
from analysis.products_bought_together.temporal import make_rule_id


# ---------------------------------------------------------------------------
# Partition-family construction and correction behavior
# ---------------------------------------------------------------------------


class SignificanceTests(unittest.TestCase):
    """Exercise partition deduplication, testability and adjusted p-values."""

    def test_global_family_deduplicates_reverse_and_keeps_untestable(self):
        """Deduplicate reverse rules and retain untestable hypotheses.

        Args:
            None.

        Returns:
            None.
        """
        rules = pd.DataFrame(
            [
                ("ean", ("A",), ("B",)),
                ("ean", ("B",), ("A",)),
                ("concept", ("X",), ("Y", "Z")),
                ("concept", ("X", "Y"), ("Z",)),
            ],
            columns=["taxonomy_level", "antecedent", "consequent"],
        )
        counts = [
            (20, 10, 10, 9),
            (20, 10, 10, 9),
            (20, 0, 5, 0),
            (20, 10, 10, 1),
        ]
        windows = pd.DataFrame(
            [
                {
                    "rule_id": make_rule_id(
                        rule.taxonomy_level, rule.antecedent, rule.consequent
                    ),
                    "period": "validation",
                    "transaction_count": n,
                    "antecedent_count": a,
                    "consequent_count": b,
                    "joint_count": joint,
                }
                for rule, (n, a, b, joint) in zip(rules.itertuples(), counts)
            ]
        )
        audit, links = evaluate_significance(
            rules,
            windows,
            0.05,
            "exploratory",
            "2026-03-01",
            "2026-09-01",
            use_by=True,
        )
        self.assertEqual(len(audit), 3)
        self.assertTrue(audit.family_size.eq(3).all())
        self.assertEqual(links.iloc[0].hypothesis_id, links.iloc[1].hypothesis_id)
        positive = audit.loc[audit.taxonomy_level.eq("ean")].iloc[0]
        p = fisher_exact([[9, 1], [1, 9]], alternative="greater").pvalue
        self.assertAlmostEqual(positive.raw_p_value, p)
        self.assertAlmostEqual(
            positive.adjusted_p_value, min(1.0, p * 3 * (1 + 1 / 2 + 1 / 3))
        )
        self.assertTrue(positive.significant)
        degenerate = audit.loc[audit.testability.eq("degenerate_margin")].iloc[0]
        self.assertTrue(pd.isna(degenerate.raw_p_value))
        self.assertEqual(degenerate.adjusted_p_value, 1)
        self.assertFalse(degenerate.significant)
        negative = audit.loc[
            audit.taxonomy_level.eq("concept") & audit.testability.eq("testable")
        ].iloc[0]
        self.assertFalse(negative.significant)

    def test_empty_and_invalid_counts(self):
        """Preserve empty output schemas and reject impossible input counts.

        Args:
            None.

        Returns:
            None.
        """
        rules = pd.DataFrame(columns=["taxonomy_level", "antecedent", "consequent"])
        windows = pd.DataFrame(columns=["period", "rule_id"])
        audit, links = evaluate_significance(
            rules, windows, 0.05, "exploratory", "a", "b", use_by=True
        )
        self.assertTrue(audit.empty)
        self.assertTrue(links.empty)
        rules.loc[0] = ["ean", ("A",), ("B",)]
        windows.loc[0] = ["validation", make_rule_id("ean", ("A",), ("B",))]
        for column, value in [
            ("transaction_count", 10),
            ("antecedent_count", 9),
            ("consequent_count", 9),
            ("joint_count", 1),
        ]:
            windows[column] = value

        with self.assertRaisesRegex(ValueError, "contingency"):
            evaluate_significance(
                rules, windows, 0.05, "exploratory", "a", "b", use_by=True
            )


if __name__ == "__main__":
    unittest.main()
