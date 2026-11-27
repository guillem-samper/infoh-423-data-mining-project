"""Test whole-side validation scoring and missing-item behavior.

The test cases cover multi-item rule sides, absent validation products,
threshold-based statuses, and the behavior when filters are disabled.
"""

import unittest

import pandas as pd

from analysis.products_bought_together.temporal import evaluate_rule_windows


# ---------------------------------------------------------------------------
# Validation metric and threshold behavior
# ---------------------------------------------------------------------------


class ValidationTests(unittest.TestCase):
    """Verify validation-window metrics and edge-case status assignment."""

    def test_multi_item_sides_and_disabled_thresholds(self):
        """Check multi-item counts and results when thresholds are disabled.

        Args:
            None.

        Returns:
            None.
        """
        metadata = pd.DataFrame({"order_id": range(4)})
        items = pd.DataFrame(
            [
                (0, "A"),
                (0, "B"),
                (0, "C"),
                (1, "A"),
                (1, "B"),
                (2, "A"),
                (2, "C"),
                (3, "D"),
            ],
            columns=["order_id", "item"],
        )
        rules = pd.DataFrame(
            [
                ("test", 3, ("A", "B"), ("C",)),
                ("test", 3, ("B", "D"), ("A",)),
                ("test", 3, ("B", "X"), ("A",)),
                ("test", 3, ("B",), ("C", "D")),
            ],
            columns=["taxonomy_level", "itemset_length", "antecedent", "consequent"],
        )
        result = evaluate_rule_windows(
            rules, items, metadata, {"test": "item"}, 4, 1, 0.1, 0.0
        )
        first = result.iloc[0]
        self.assertEqual(
            (
                first.antecedent_count,
                first.consequent_count,
                first.joint_count,
            ),
            (2, 2, 1),
        )
        self.assertAlmostEqual(first.confidence, 0.5)
        self.assertAlmostEqual(first.lift, 1.0)
        self.assertEqual(
            result.validation_status.tolist(),
            [
                "meets_thresholds",
                "side_not_cooccurring",
                "item_absent",
                "side_not_cooccurring",
            ],
        )
        self.assertTrue(pd.isna(result.iloc[1].confidence))
        self.assertTrue(pd.isna(result.iloc[3].lift))
        no_filters = evaluate_rule_windows(
            rules, items, metadata, {"test": "item"}, 4, None, None, None
        )
        self.assertTrue(no_filters.validation_status.eq("meets_thresholds").all())


if __name__ == "__main__":
    unittest.main()
