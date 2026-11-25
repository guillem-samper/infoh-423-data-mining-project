"""Verify taxonomy profile coverage against the complete basket universe.

Methods (each accepts self and returns None):
    TaxonomyProfileTests.test_counts_orders_without_a_mapped_item_against_full_universe
"""

import unittest

import pandas as pd

from analysis.products_bought_together.profiling import (
    build_taxonomy_baskets,
    summarize_taxonomy_profile,
)


# ---------------------------------------------------------------------------
# Mapped and unmapped basket coverage
# ---------------------------------------------------------------------------


class TaxonomyProfileTests(unittest.TestCase):
    """Exercise profile counts when orders lack mapped taxonomy items."""

    def test_counts_orders_without_a_mapped_item_against_full_universe(self):
        """Deduplicate mapped items and include unmapped orders in coverage.

        Check the mapped basket dictionary, item frequency and report against
        an input containing two orders without a mapped concept.
        """
        items = pd.DataFrame(
            {
                "order_id": ["O1", "O1", "O2", "O3"],
                "product_concept": ["Concept A", "Concept A", None, None],
            }
        )

        profile, baskets, frequencies = build_taxonomy_baskets(items, "product_concept")
        summary = summarize_taxonomy_profile(
            "product_concept", profile, expected_baskets=3
        )

        self.assertEqual(profile["transaction_count"], 1)
        self.assertEqual(profile["orders_without_mapped_items"], 2)
        self.assertEqual(profile["unmapped_item_pairs"], 2)
        self.assertEqual(baskets, {"O1": ["Concept A"]})
        self.assertEqual(frequencies.to_dict(), {"Concept A": 1})
        self.assertEqual(summary["orders_without_mapped_items"], 2)
        self.assertEqual(summary["transactions_vs_phase2_universe"], "1/3")


if __name__ == "__main__":
    unittest.main()
