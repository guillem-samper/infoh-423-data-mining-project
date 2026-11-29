"""Test order cleaning, taxonomy mapping, and basket construction.

Fixtures and tests cover eligibility filters, basket identity, taxonomy joins,
category imputation, empty inputs, and batched snapshot reading.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from analysis.products_bought_together.baskets import (
    build_order_baskets,
    clean_customer_order_lines,
    load_snapshot_category_pairs,
    validate_order_key_metadata,
)
from analysis.products_bought_together.run import CONFIG


# ---------------------------------------------------------------------------
# Cleaning, basket identity and taxonomy fixtures
# ---------------------------------------------------------------------------


class BasketConstructionTests(unittest.TestCase):
    """Exercise valid and invalid inputs at the basket-construction boundary."""

    def setUp(self):
        """Create reusable order and taxonomy fixtures.

        Include duplicate product lines, an unmatched EAN and a missing
        category that can be imputed from snapshots.

        Args:
            None.

        Returns:
            None.
        """
        self.eligible_lines = pd.DataFrame(
            {
                "order_id": ["O1", "O1", "O1", "O2"],
                "ean_code": ["A", "A", "UNKNOWN", "B"],
                "quantity": [1, 2, 1, 1],
                "order_date": pd.to_datetime(
                    ["2025-01-01", "2025-01-01", "2025-01-01", "2025-01-02"]
                ),
                "pick_up_date": pd.to_datetime(
                    ["2025-01-02", "2025-01-02", "2025-01-02", "2025-01-03"]
                ),
            }
        )
        self.product_reference = pd.DataFrame(
            {
                "ean_code": ["A", "B"],
                "product_concept": ["Concept A", "Concept B"],
                "main_category": [pd.NA, "Category B"],
            }
        )
        self.snapshot_categories = pd.DataFrame(
            {
                "ean_code": ["A", "B"],
                "category": ["Category A", "Category B"],
            }
        )

    def test_builds_distinct_presence_and_validated_taxonomy_join(self):
        """Check deduplication, taxonomy imputation and coverage accounting.

        Repeated EAN quantities are summed, while an unmatched item remains
        present in the basket and is reported in the aggregate audit.

        Args:
            None.

        Returns:
            None.
        """
        metadata, items, coverage = build_order_baskets(
            self.eligible_lines,
            self.product_reference,
            self.snapshot_categories,
        )

        product_a = items.loc[items["ean_code"].eq("A")].iloc[0]
        unknown = items.loc[items["ean_code"].eq("UNKNOWN")].iloc[0]
        self.assertEqual(len(metadata), 2)
        self.assertEqual(len(items), 3)
        self.assertEqual(product_a["quantity"], 3)
        self.assertEqual(product_a["source_line_count"], 2)
        self.assertEqual(product_a["main_category"], "Category A")
        self.assertEqual(unknown["_taxonomy_match"], "left_only")
        self.assertEqual(coverage["duplicate_order_ean_pairs_collapsed"], 1)
        self.assertEqual(coverage["duplicate_source_lines_collapsed"], 1)
        self.assertEqual(coverage["unmatched_basket_item_pairs"], 1)
        self.assertEqual(
            coverage["taxonomy_preparation"]["missing_main_category_after_imputation"],
            0,
        )

    def test_cleaning_filters_invalid_expiry_price_and_quantity(self):
        """Exercise eligibility failures for expiry, price and quantity.

        Only the valid row survives, and each individual exclusion is counted.

        Args:
            None.

        Returns:
            None.
        """
        rows = [
            ("O1", "2025-01-02", "DLC", "2025-01-02", 1, 10, 5),
            ("O2", "2025-01-04", "DLC", "2025-01-03", 1, 10, 5),
            ("O3", "2025-01-01", "DDM", "2024-10-01", 1, 10, 5),
            ("O4", "2025-01-01", "DLC", "2025-01-01", 1, 10, 10),
            ("O5", "2025-01-01", "DLC", "2025-01-01", 0, 10, 5),
        ]
        lines = pd.DataFrame(
            rows,
            columns=[
                "order_id",
                "order_datetime",
                "date_type",
                "expiry_date",
                "quantity",
                "old_price",
                "new_price",
            ],
        ).assign(ean_code="A", pick_up_date="2025-01-05")
        eligible, exclusions = clean_customer_order_lines(
            lines,
            filter_dlc_expiry=CONFIG.filter_dlc_expiry,
            filter_ddm_expiry=CONFIG.filter_ddm_expiry,
            ddm_grace_days=CONFIG.ddm_grace_days,
            filter_discounted_price=CONFIG.filter_discounted_price,
            filter_positive_quantity=CONFIG.filter_positive_quantity,
        )
        self.assertEqual(eligible["order_id"].tolist(), ["O1"])
        for field in (
            "expired_dlc_rows",
            "expired_ddm_rows",
            "invalid_price_rows",
            "nonpositive_quantity_rows",
        ):
            self.assertEqual(exclusions[field], 1)

    def test_raw_order_key_rejects_conflicting_customer_metadata(self):
        """Reject an order identifier associated with different customers.

        Conflicting metadata means the order key cannot safely identify a basket.

        Args:
            None.

        Returns:
            None.
        """
        lines = pd.DataFrame({"order_id": ["O1", "O1"], "user_id": ["U1", "U2"]})
        with self.assertRaisesRegex(ValueError, "metadata is inconsistent"):
            validate_order_key_metadata(lines)

    def test_eligibility_policies_can_be_disabled(self):
        """Allow valid rows through when optional business filters are off.

        Args:
            None.

        Returns:
            None.
        """
        lines = pd.DataFrame(
            [
                {
                    "order_id": "O1",
                    "ean_code": "A",
                    "order_datetime": "2025-01-03",
                    "pick_up_date": "2025-01-03",
                    "expiry_date": "2025-01-01",
                    "date_type": "DLC",
                    "quantity": 0,
                    "old_price": 10,
                    "new_price": 10,
                }
            ]
        )
        eligible, _ = clean_customer_order_lines(
            lines,
            filter_dlc_expiry=False,
            filter_ddm_expiry=False,
            ddm_grace_days=0,
            filter_discounted_price=False,
            filter_positive_quantity=False,
        )
        self.assertEqual(len(eligible), 1)

    def test_rejects_nonunique_catalog_and_inconsistent_order_metadata(self):
        """Reject both ambiguous catalog EANs and conflicting order dates.

        Each invalid fixture must fail before producing basket outputs.

        Args:
            None.

        Returns:
            None.
        """
        duplicate_reference = pd.concat(
            [self.product_reference, self.product_reference.iloc[[0]]],
            ignore_index=True,
        )
        with self.assertRaisesRegex(ValueError, "EAN must be unique"):
            build_order_baskets(
                self.eligible_lines,
                duplicate_reference,
                self.snapshot_categories,
            )

        inconsistent_lines = self.eligible_lines.copy()
        inconsistent_lines.loc[1, "order_date"] = pd.Timestamp("2025-01-03")
        with self.assertRaisesRegex(ValueError, "multiple order_date values"):
            build_order_baskets(
                inconsistent_lines,
                self.product_reference,
                self.snapshot_categories,
            )

    def test_empty_input_keeps_empty_baskets_and_items(self):
        """Return empty baskets and zero eligible orders for empty input.

        Valid taxonomy data should not create baskets in the absence of lines.

        Args:
            None.

        Returns:
            None.
        """
        empty_lines = self.eligible_lines.iloc[0:0].copy()
        metadata, items, coverage = build_order_baskets(
            empty_lines,
            self.product_reference,
            self.snapshot_categories,
        )
        self.assertTrue(metadata.empty)
        self.assertTrue(items.empty)
        self.assertEqual(coverage["eligible_orders"], 0)

    def test_snapshot_category_pairs_are_deduplicated_in_batches(self):
        """Deduplicate category observations across Parquet batches.

        Conflicting non-null categories remain distinct; null keys are excluded.

        Args:
            None.

        Returns:
            None.
        """
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "snapshots.parquet"
            pd.DataFrame(
                {
                    "ean_code": ["A", "A", "B", "B", None],
                    "category": ["Cat A", "Cat A", "Cat B", "Other", "Cat C"],
                }
            ).to_parquet(path, index=False)
            pairs = load_snapshot_category_pairs(path, batch_size=2)

        self.assertEqual(len(pairs), 3)
        self.assertEqual(
            set(map(tuple, pairs.to_records(index=False))),
            {("A", "Cat A"), ("B", "Cat B"), ("B", "Other")},
        )


if __name__ == "__main__":
    unittest.main()
