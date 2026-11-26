"""Verify candidate selection and evidence assembly."""

import json
import unittest

import pandas as pd

from analysis.products_bought_together.interestingness import build_interesting_rules


# ---------------------------------------------------------------------------
# Candidate selection fixtures and evidence expectations
# ---------------------------------------------------------------------------


class InterestingnessTests(unittest.TestCase):
    """Exercise candidate filtering and evidence serialization."""

    def setUp(self):
        """Create sample rules, monthly metrics and pooled item context."""
        rules = [
            ("r1", "concept", 3, 1, ["A", "B"], ["C"], "meets_thresholds"),
            ("r2", "concept", 3, 2, ["C"], ["A", "B"], "meets_thresholds"),
            ("r3", "concept", 3, 3, ["A"], ["B", "C"], "meets_thresholds"),
            ("r4", "ean", 2, 1, ["A"], ["B"], "meets_thresholds"),
            ("r5", "concept", 2, 1, ["A"], ["C"], "below_support_floor"),
            ("r6", "ean", 3, 1, ["A", "B"], ["C"], "meets_thresholds"),
        ]
        self.rules = pd.DataFrame(
            [
                {
                    "rule_id": ident,
                    "taxonomy_level": level,
                    "itemset_length": length,
                    "rule_rank": rank,
                    "antecedent": json.dumps(antecedent),
                    "consequent": json.dumps(consequent),
                    "antecedent_labels": json.dumps(antecedent),
                    "consequent_labels": json.dumps(consequent),
                    "validation_status": status,
                    "transaction_count": 100,
                    "consequent_count": 20,
                    "validation_transaction_count": 50,
                    "validation_consequent_count": 15,
                }
                for (
                    ident,
                    level,
                    length,
                    rank,
                    antecedent,
                    consequent,
                    status,
                ) in rules
            ]
        )
        self.windows = pd.DataFrame(
            [
                {
                    "rule_id": ident,
                    "taxonomy_level": level,
                    "itemset_length": length,
                    "period": period,
                    "transaction_count": 25,
                    "joint_count": joint,
                    "confidence": confidence,
                    "lift": lift,
                }
                for ident, level, length, *_ in rules
                for period, joint, confidence, lift in [
                    ("2026-04", 0, float("nan"), float("nan")),
                    ("2026-03", 2, 0.5, 1.5),
                ]
            ]
        )
        self.context = pd.DataFrame(
            [
                {
                    "taxonomy_level": level,
                    "period": "validation",
                    "item": item,
                    "snapshot_days": 0 if item == "C" else 3,
                    "in_stock_days": 0 if item == "C" else 2,
                    "in_stock_rate": float("nan") if item == "C" else 2 / 3,
                    "has_snapshot_context": item != "C",
                }
                for level in ("concept", "ean")
                for item in "ABC"
            ]
        )

    def test_selects_all_directions_and_preserves_unknown_evidence(self):
        """Retain passing directions and serialize ordered supporting evidence."""
        result = build_interesting_rules(
            self.rules, self.windows, self.context, ["2026-04", "2026-03"]
        )
        self.assertEqual(result.rule_id.tolist(), ["r1", "r2", "r3", "r4", "r6"])
        self.assertEqual(
            result.itemset_group_id.iloc[0], result.itemset_group_id.iloc[1]
        )
        self.assertEqual(
            result.itemset_group_id.iloc[0], result.itemset_group_id.iloc[2]
        )
        self.assertNotEqual(
            result.itemset_group_id.iloc[0], result.itemset_group_id.iloc[4]
        )
        self.assertAlmostEqual(result.consequent_baseline.iloc[0], 0.2)
        self.assertAlmostEqual(result.validation_consequent_baseline.iloc[0], 0.3)
        monthly = json.loads(result.monthly_evidence.iloc[0])
        self.assertEqual([row["period"] for row in monthly], ["2026-03", "2026-04"])
        self.assertEqual(monthly[0]["joint_count"], 2)
        self.assertIsNone(monthly[1]["confidence"])
        self.assertIsNone(monthly[1]["lift"])
        items = json.loads(result.item_snapshot_evidence.iloc[0])
        self.assertEqual(
            [row["side"] for row in items],
            ["antecedent", "antecedent", "consequent"],
        )
        self.assertFalse(items[2]["has_snapshot_context"])
        self.assertIsNone(items[2]["in_stock_rate"])
        self.assertEqual(items[2]["snapshot_days"], 0)

    def test_empty_and_invalid_evidence(self):
        """Preserve empty results and reject missing or duplicate evidence keys."""
        empty = build_interesting_rules(
            self.rules.iloc[0:0], self.windows, self.context, ["2026-03", "2026-04"]
        )
        self.assertTrue(empty.empty)
        incomplete = self.windows.loc[
            ~((self.windows.rule_id == "r1") & (self.windows.period == "2026-04"))
        ]
        with self.assertRaisesRegex(ValueError, "monthly evidence"):
            build_interesting_rules(
                self.rules, incomplete, self.context, ["2026-03", "2026-04"]
            )

        missing_context = self.context.loc[
            ~((self.context.taxonomy_level == "concept") & (self.context.item == "C"))
        ]
        with self.assertRaisesRegex(ValueError, "snapshot evidence"):
            build_interesting_rules(
                self.rules, self.windows, missing_context, ["2026-03", "2026-04"]
            )

        duplicates = pd.concat(
            [self.context, self.context.iloc[[0]]], ignore_index=True
        )
        with self.assertRaisesRegex(ValueError, "Duplicate pooled"):
            build_interesting_rules(
                self.rules, self.windows, duplicates, ["2026-03", "2026-04"]
            )

        duplicate_windows = pd.concat(
            [self.windows, self.windows.iloc[[0]]], ignore_index=True
        )
        with self.assertRaisesRegex(ValueError, "Duplicate rule-window"):
            build_interesting_rules(
                self.rules,
                duplicate_windows,
                self.context,
                ["2026-03", "2026-04"],
            )


if __name__ == "__main__":
    unittest.main()
