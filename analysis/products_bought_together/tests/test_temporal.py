"""Verify validation-period metrics and observed snapshot aggregation.

Methods (each accepts self and returns None):
    TemporalValidationTests.test_pair_metrics_use_each_window_denominator
    TemporalValidationTests.test_snapshot_context_cleans_and_aggregates_branch_rows
    TemporalValidationTests.test_snapshot_context_rejects_ambiguous_ean_taxonomy
"""

import unittest

import pandas as pd

from analysis.products_bought_together.snapshots import (
    combine_snapshot_periods,
    summarize_snapshot_period,
)
from analysis.products_bought_together.temporal import evaluate_rule_windows


# ---------------------------------------------------------------------------
# Window metrics and snapshot aggregation
# ---------------------------------------------------------------------------


class TemporalValidationTests(unittest.TestCase):
    """Exercise frozen pair rules and product-day snapshot evidence."""

    def test_pair_metrics_use_each_window_denominator(self):
        """Use each window's basket count and mark absent constituents.

        Compare pooled confidence, lift and scaled support with the counts
        from one individual validation month.
        """
        metadata = pd.DataFrame(
            {
                "order_id": ["O1", "O2", "O3", "O4"],
                "order_date": pd.to_datetime(
                    ["2026-03-02", "2026-03-15", "2026-04-04", "2026-04-19"]
                ),
            }
        )
        items = pd.DataFrame(
            [
                ("O1", "A"),
                ("O1", "B"),
                ("O2", "A"),
                ("O2", "B"),
                ("O3", "A"),
                ("O4", "B"),
            ],
            columns=["order_id", "item"],
        )
        rules = pd.DataFrame(
            [
                ("test", 2, ("A",), ("B",)),
                ("test", 2, ("X",), ("B",)),
            ],
            columns=["taxonomy_level", "itemset_length", "antecedent", "consequent"],
        )
        windows = {
            "validation": (pd.Timestamp("2026-03-01"), pd.Timestamp("2026-05-01")),
            "2026-03": (pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-01")),
            "2026-04": (pd.Timestamp("2026-04-01"), pd.Timestamp("2026-05-01")),
        }
        result = evaluate_rule_windows(
            rules, items, metadata, {"test": "item"}, windows, 4, 2, 0.6, 0.8
        )
        pooled = result.loc[result.period.eq("validation")].reset_index(drop=True)
        self.assertEqual(pooled.iloc[0].transaction_count, 4)
        self.assertEqual(pooled.iloc[0].joint_count, 2)
        self.assertAlmostEqual(pooled.iloc[0].confidence, 2 / 3)
        self.assertAlmostEqual(pooled.iloc[0].lift, 8 / 9)
        self.assertEqual(pooled.iloc[0].support_count_floor, 2)
        self.assertEqual(pooled.iloc[0].validation_status, "meets_thresholds")
        self.assertEqual(pooled.iloc[1].validation_status, "item_absent")
        self.assertTrue(pd.isna(pooled.iloc[1].confidence))
        march = result.loc[result.period.eq("2026-03")].iloc[0]
        self.assertEqual(march.transaction_count, 2)
        self.assertEqual(march.joint_count, 2)

    def test_snapshot_context_cleans_and_aggregates_branch_rows(self):
        """Clean expiry and price failures before combining duplicate product-days.

        Check stock and price aggregation, unmatched product-day auditing and
        the pooled context created from monthly evidence.
        """
        rows = pd.DataFrame(
            [
                ("A", "2026-03-01", 3, 4.0, 8.0, "2026-03-01", "DLC"),
                ("A", "2026-03-01", 5, 6.0, 12.0, "2026-03-01", "DLC"),
                ("B", "2026-03-01", 0, 5.0, 10.0, "2026-03-01", "DLC"),
                ("A", "2026-03-02", 4, 4.0, 8.0, "2026-03-01", "DLC"),
                ("B", "2026-03-02", 2, 5.0, 10.0, "2025-11-30", "DDM"),
                ("C", "2026-03-02", 2, 10.0, 10.0, "2026-03-02", "DLC"),
                ("D", "2026-03-02", 1, 2.0, 4.0, "2026-03-02", "DLC"),
            ],
            columns=[
                "ean_code",
                "snapshot_date",
                "quantity_put_on_sale_start_of_day",
                "new_price",
                "old_price",
                "expiry_date",
                "date_type",
            ],
        )
        taxonomy = pd.DataFrame(
            [
                ("A", "Concept A", "Category A"),
                ("B", "Concept B", "Category B"),
                ("C", "Concept C", "Category C"),
            ],
            columns=["ean_code", "product_concept", "main_category"],
        )
        context, report = summarize_snapshot_period(
            rows,
            taxonomy,
            "2026-03",
            pd.Timestamp("2026-03-01"),
            pd.Timestamp("2026-04-01"),
        )
        item = context.loc[
            context.taxonomy_level.eq("product_ean") & context.item.eq("A")
        ].iloc[0]
        self.assertEqual(report["valid_snapshot_rows"], 4)
        self.assertEqual(report["distinct_product_days"], 3)
        self.assertEqual(report["unmatched_product_days"], 1)
        self.assertEqual(item.snapshot_days, 1)
        self.assertEqual(item.in_stock_days, 1)
        self.assertAlmostEqual(item.mean_new_price, 5.0)
        self.assertAlmostEqual(item.mean_discount_rate, 0.5)
        pooled = combine_snapshot_periods([context])
        self.assertEqual(len(pooled), len(context) * 2)

    def test_snapshot_context_rejects_ambiguous_ean_taxonomy(self):
        """Reject EANs mapped to conflicting taxonomy rows.

        Ambiguity is invalid even when the snapshot input itself is empty.
        """
        rows = pd.DataFrame(
            columns=[
                "ean_code",
                "snapshot_date",
                "quantity_put_on_sale_start_of_day",
                "new_price",
                "old_price",
                "expiry_date",
                "date_type",
            ]
        )
        taxonomy = pd.DataFrame(
            [("A", "a", "x"), ("A", "b", "y")],
            columns=["ean_code", "product_concept", "main_category"],
        )
        with self.assertRaisesRegex(ValueError, "at most one"):
            summarize_snapshot_period(
                rows,
                taxonomy,
                "2026-03",
                pd.Timestamp("2026-03-01"),
                pd.Timestamp("2026-04-01"),
            )


if __name__ == "__main__":
    unittest.main()
