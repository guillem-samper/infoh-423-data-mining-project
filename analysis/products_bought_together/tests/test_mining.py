"""Verify pair-rule metrics, tie ordering and sparse basket denominators.

Methods (each accepts self and returns None):
    PairRuleTests.test_metrics_direction_and_filtering
    PairRuleTests.test_pair_ties_retain_itemset_and_direction_order
    PairRuleTests.test_sparse_miner_uses_full_basket_universe
    PairRuleTests.test_zero_or_one_frequent_item_produces_no_rules
"""

import unittest

import pandas as pd

from analysis.products_bought_together.mining import derive_rules, mine_level


# ---------------------------------------------------------------------------
# Pair rule discovery and ranking
# ---------------------------------------------------------------------------


class PairRuleTests(unittest.TestCase):
    """Exercise directional pair metrics and discovery boundary cases."""

    def test_metrics_direction_and_filtering(self):
        """Check asymmetric confidence, shared lift and directional filtering.

        The joint count is the same in both directions, but only one confidence
        meets the configured threshold.
        """
        counts = {("A",): 4, ("B",): 3, ("A", "B"): 2}
        all_rules, filtered = derive_rules(counts, 10, "test", 2, 0.6, 1.1)
        by_sides = {
            (row.antecedent, row.consequent): row for row in all_rules.itertuples()
        }
        a_to_b = by_sides[(("A",), ("B",))]
        b_to_a = by_sides[(("B",), ("A",))]
        self.assertAlmostEqual(a_to_b.support, 0.2)
        self.assertAlmostEqual(a_to_b.confidence, 0.5)
        self.assertAlmostEqual(a_to_b.lift, 5 / 3)
        self.assertAlmostEqual(b_to_a.confidence, 2 / 3)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered.iloc[0].antecedent, ("B",))
        self.assertEqual(filtered.iloc[0].consequent, ("A",))

    def test_pair_ties_retain_itemset_and_direction_order(self):
        """Preserve original pair and direction order when rule metrics tie.

        Distinct itemsets with identical counts should retain their input order.
        """
        counts = {
            ("A",): 4,
            ("B",): 4,
            ("C",): 4,
            ("B", "C"): 2,
            ("A", "B"): 2,
        }
        _, rules = derive_rules(counts, 10, "test", 2, 0, 0)
        self.assertEqual(
            list(zip(rules.antecedent, rules.consequent)),
            [(("B",), ("C",)), (("C",), ("B",)), (("A",), ("B",)), (("B",), ("A",))],
        )

    def test_sparse_miner_uses_full_basket_universe(self):
        """Include baskets without mapped items in the support denominator.

        The mining report and directional rule both use all ten baskets.
        """
        items = pd.DataFrame(
            [(0, "A"), (0, "B"), (1, "A"), (1, "B"), (2, "A"), (3, "A"), (4, "B")],
            columns=["order_id", "item"],
        )
        metadata = pd.DataFrame({"order_id": range(10)})
        rules, report = mine_level("test", "item", items, metadata, 2, 0.6, 1.1, 4)
        self.assertEqual(report["discovery_baskets"], 10)
        self.assertEqual(report["by_length"]["2"]["frequent_itemsets"], 1)
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules.iloc[0].joint_count, 2)
        self.assertEqual(rules.iloc[0].antecedent, ("B",))

    def test_zero_or_one_frequent_item_produces_no_rules(self):
        """Return no pair rules when fewer than two items meet the count floor.

        Check both a single frequent item and a floor that excludes all items.
        """
        items = pd.DataFrame(
            [(0, "A"), (1, "A"), (2, "B")], columns=["order_id", "item"]
        )
        metadata = pd.DataFrame({"order_id": range(4)})
        for minimum in (2, 3):
            with self.subTest(minimum=minimum):
                rules, report = mine_level(
                    "test", "item", items, metadata, minimum, 0.1, 1.0, 4
                )
                self.assertTrue(rules.empty)
                self.assertEqual(report["discovery_baskets"], 4)
                self.assertEqual(report["by_length"]["2"]["frequent_itemsets"], 0)


if __name__ == "__main__":
    unittest.main()
