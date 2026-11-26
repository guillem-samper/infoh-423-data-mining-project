"""Verify multi-item mining, temporal evidence and privacy-safe output.

Methods (each accepts self and returns None):
    MultiItemMiningTests.test_all_splits_and_asymmetric_metrics
    MultiItemMiningTests.test_sparse_mining_counts_empty_baskets_and_duplicates
    MultiItemMiningTests.test_no_frequent_multi_itemset_is_explicit
    MultiItemTemporalTests.test_multi_item_sides_and_missing_constituents
    MultiItemTemporalTests.test_empty_rules_and_partial_months
    MultiItemTemporalTests.test_snapshot_context_is_per_item_and_missing_is_not_stockout
    MultiItemTemporalTests.test_snapshot_context_accepts_no_rules
    MultiItemOutputTests.test_writer_rejects_direct_identifier
"""

import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from analysis.products_bought_together.mining import (
    build_presence_matrix,
    count_candidate_sets,
    derive_rules,
    mine_level,
)
from analysis.products_bought_together.temporal import (
    collect_item_snapshot_context,
    evaluate_rule_windows,
    make_windows,
)
from analysis.products_bought_together.outputs import (
    SCHEMAS,
    write_tables,
)

# ---------------------------------------------------------------------------
# Multi-item discovery and support recounting
# ---------------------------------------------------------------------------


class MultiItemMiningTests(unittest.TestCase):
    """Exercise directional splits and sparse counting for larger itemsets."""

    def test_all_splits_and_asymmetric_metrics(self):
        """Enumerate triple and quadruple splits with directional confidence.

        Verify all fourteen unique quadruple directions and check that
        reversing a split changes confidence and threshold eligibility.
        """
        supports = {}
        for length in range(1, 5):
            for itemset in itertools.combinations("ABCD", length):
                supports[itemset] = {1: 8, 2: 6, 3: 4, 4: 2}[length]

        all_rules, passing = derive_rules(supports, 10, "test", 2, 0.3, 0)
        self.assertEqual(len(all_rules.loc[all_rules.itemset_length.eq(3)]), 24)
        quad = all_rules.loc[all_rules.itemset_length.eq(4)]
        self.assertEqual(len(quad), 14)
        self.assertEqual(len(set(zip(quad.antecedent, quad.consequent))), 14)
        row = quad.loc[quad.antecedent.map(lambda value: value == ("A",))].iloc[0]
        self.assertEqual(row.joint_count, 2)
        self.assertAlmostEqual(row.confidence, 0.25)
        self.assertAlmostEqual(row.lift, 0.625)
        self.assertFalse(
            any(
                rule == ("A",)
                for rule in passing.loc[passing.itemset_length.eq(4), "antecedent"]
            )
        )
        reverse = quad.loc[quad.consequent.map(lambda value: value == ("A",))].iloc[0]
        self.assertAlmostEqual(reverse.confidence, 0.5)

    def test_sparse_mining_counts_empty_baskets_and_duplicates(self):
        """Count item presence once per basket and retain empty baskets.

        Recount a triple and an absent candidate before checking the mined
        triple and quadruple totals against the full basket universe.
        """
        items = pd.DataFrame(
            [
                (0, "A"),
                (0, "A"),
                (0, "B"),
                (0, "C"),
                (0, "D"),
                (1, "A"),
                (1, "B"),
                (1, "C"),
                (1, "D"),
                (2, "A"),
                (2, "B"),
                (2, "C"),
            ],
            columns=["order_id", "item"],
        )
        metadata = pd.DataFrame({"order_id": range(10)})
        matrix, names = build_presence_matrix(items, metadata, "item")
        counts = count_candidate_sets(matrix, names, {("A", "B", "C"), ("A", "Z")})
        self.assertEqual(counts[("A", "B", "C")], 3)
        self.assertEqual(counts[("A", "Z")], 0)
        rules, report = mine_level("test", "item", items, metadata, 2, 0, 0)
        self.assertEqual(report["by_length"]["3"]["frequent_itemsets"], 4)
        self.assertEqual(report["by_length"]["4"]["frequent_itemsets"], 1)
        self.assertEqual(report["by_length"]["3"]["splits_before_filtering"], 24)
        self.assertEqual(report["by_length"]["4"]["splits_before_filtering"], 14)
        self.assertEqual(rules.iloc[0].transaction_count, 10)

    def test_no_frequent_multi_itemset_is_explicit(self):
        """Report empty larger itemsets and unavailable lower-floor sensitivity.

        A count floor above the sensitivity threshold cannot reconstruct the
        rules that might have been mined at that lower threshold.
        """
        items = pd.DataFrame([(0, "A"), (1, "B")], columns=["order_id", "item"])
        metadata = pd.DataFrame({"order_id": [0, 1]})
        rules, report = mine_level("test", "item", items, metadata, 2, 0.1, 1)
        self.assertTrue(rules.empty)
        self.assertEqual(report["by_length"]["4"]["frequent_itemsets"], 0)
        _, higher_floor = mine_level("test", "item", items, metadata, 101, 0.1, 1)
        self.assertIsNone(
            higher_floor["by_length"]["3"]["sensitivity"]["count_100_confidence_0.1"]
        )


# ---------------------------------------------------------------------------
# Frozen multi-item validation and snapshot context
# ---------------------------------------------------------------------------


class MultiItemTemporalTests(unittest.TestCase):
    """Exercise multi-item sides, window boundaries and observed context."""

    def test_multi_item_sides_and_missing_constituents(self):
        """Distinguish absent items, non-cooccurring sides and support failures.

        Evaluate complete multi-item sides and their unions, including the
        distinction between zero and undefined confidence or lift.
        """
        metadata = pd.DataFrame(
            {
                "order_id": range(4),
                "order_date": pd.to_datetime(["2026-03-01"] * 4),
            }
        )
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
                ("test", 3, ("A", "B"), ("D",)),
            ],
            columns=["taxonomy_level", "itemset_length", "antecedent", "consequent"],
        )
        evaluated = evaluate_rule_windows(
            rules,
            items,
            metadata,
            {"test": "item"},
            make_windows(pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-01")),
            4,
            1,
            0.1,
            0,
        )
        pooled = evaluated.loc[evaluated.period.eq("validation")].reset_index(drop=True)
        self.assertEqual(
            (
                pooled.iloc[0].antecedent_count,
                pooled.iloc[0].consequent_count,
                pooled.iloc[0].joint_count,
            ),
            (2, 2, 1),
        )
        self.assertAlmostEqual(pooled.iloc[0].confidence, 0.5)
        self.assertAlmostEqual(pooled.iloc[0].lift, 1.0)
        self.assertEqual(pooled.iloc[0].validation_status, "meets_thresholds")
        self.assertEqual(pooled.iloc[1].validation_status, "side_not_cooccurring")
        self.assertTrue(pd.isna(pooled.iloc[1].confidence))
        self.assertEqual(pooled.iloc[2].validation_status, "item_absent")
        self.assertEqual(pooled.iloc[2].absent_constituent_count, 1)
        self.assertEqual(pooled.iloc[3].validation_status, "side_not_cooccurring")
        self.assertEqual(pooled.iloc[3].confidence, 0)
        self.assertTrue(pd.isna(pooled.iloc[3].lift))
        self.assertEqual(pooled.iloc[4].confidence, 0)
        self.assertEqual(pooled.iloc[4].lift, 0)
        self.assertEqual(pooled.iloc[4].validation_status, "below_support_floor")
        self.assertEqual(len(evaluated), 10)

    def test_empty_rules_and_partial_months(self):
        """Retain an empty rule schema and clip partial validation months.

        An empty rule set still yields the expected columns without requiring
        basket counts for each window.
        """
        windows = make_windows(pd.Timestamp("2026-03-15"), pd.Timestamp("2026-04-04"))
        self.assertEqual(windows["2026-03"][0], pd.Timestamp("2026-03-15"))
        self.assertEqual(windows["2026-04"][1], pd.Timestamp("2026-04-04"))
        rules = pd.DataFrame(
            columns=["taxonomy_level", "itemset_length", "antecedent", "consequent"]
        )
        result = evaluate_rule_windows(
            rules,
            pd.DataFrame(columns=["order_id", "item"]),
            pd.DataFrame({"order_id": [], "order_date": []}),
            {"test": "item"},
            windows,
            1,
            1,
            0.1,
            1,
        )
        self.assertTrue(result.empty)
        self.assertIn("validation_status", result.columns)

    def test_snapshot_context_is_per_item_and_missing_is_not_stockout(self):
        """Leave stock rates unknown when a rule item has no snapshot evidence.

        The item remains in pooled context with zero observed days, rather than
        being interpreted as an observed stockout.
        """
        rules = pd.DataFrame(
            [
                ("product_ean", ("A", "B"), ("C",)),
            ],
            columns=["taxonomy_level", "antecedent", "consequent"],
        )
        reference = pd.DataFrame(
            [("A", "a", "category"), ("B", "b", "category"), ("C", "c", "category")],
            columns=["ean_code", "product_concept", "main_category"],
        )
        categories = pd.DataFrame(columns=["ean_code", "category"])
        snapshots = pd.DataFrame(
            [
                (
                    "A",
                    pd.Timestamp("2026-03-01"),
                    2,
                    4.0,
                    8.0,
                    pd.Timestamp("2026-03-02"),
                    "DLC",
                ),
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
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.parquet"
            snapshots.to_parquet(path, index=False)
            context, audit = collect_item_snapshot_context(
                rules,
                reference,
                categories,
                path,
                make_windows(pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-01")),
            )

        pooled = context.loc[context.period.eq("validation")].set_index("item")
        self.assertEqual(len(pooled), 3)
        self.assertEqual(pooled.loc["A", "snapshot_days"], 1)
        self.assertEqual(pooled.loc["B", "snapshot_days"], 0)
        self.assertFalse(pooled.loc["B", "has_snapshot_context"])
        self.assertTrue(pd.isna(pooled.loc["B", "in_stock_rate"]))
        self.assertEqual(audit.iloc[0].unmatched_product_days, 0)

    def test_snapshot_context_accepts_no_rules(self):
        """Return an empty but usable snapshot-context frame when no rules exist.

        The context-presence indicator remains available in the empty result.
        """
        rules = pd.DataFrame(columns=["taxonomy_level", "antecedent", "consequent"])
        reference = pd.DataFrame(
            [("A", "a", "category")],
            columns=["ean_code", "product_concept", "main_category"],
        )
        categories = pd.DataFrame(columns=["ean_code", "category"])
        snapshots = pd.DataFrame(
            [
                (
                    "A",
                    pd.Timestamp("2026-03-01"),
                    2,
                    4.0,
                    8.0,
                    pd.Timestamp("2026-03-02"),
                    "DLC",
                ),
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
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.parquet"
            snapshots.to_parquet(path, index=False)
            context, _ = collect_item_snapshot_context(
                rules,
                reference,
                categories,
                path,
                make_windows(pd.Timestamp("2026-03-01"), pd.Timestamp("2026-04-01")),
            )

        self.assertTrue(context.empty)
        self.assertIn("has_snapshot_context", context.columns)


# ---------------------------------------------------------------------------
# Output privacy
# ---------------------------------------------------------------------------


class MultiItemOutputTests(unittest.TestCase):
    """Protect persisted aggregate tables from direct identifiers."""

    def test_writer_rejects_direct_identifier(self):
        """Reject a rule table containing an order identifier column.

        The privacy check applies even when the candidate output has no rows.
        """
        tables = {
            name: pd.DataFrame(columns=schema.names) for name, schema in SCHEMAS.items()
        }
        tables["rules"]["order_id"] = []
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "customer/order"):
                write_tables(tables, Path(directory))


if __name__ == "__main__":
    unittest.main()
