"""Verify display-label resolution and frozen output identities.

Methods (each accepts self and returns None):
    OutputTests.test_product_labels_use_unique_mode_and_leave_ties_unresolved
    OutputTests.test_rejects_mismatched_frozen_rule_ids
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from analysis.products_bought_together.outputs import (
    build_tables,
    load_product_display_labels,
)
from src.dagster_data_mining.load_config import settings


# ---------------------------------------------------------------------------
# Labels and rule identity consistency
# ---------------------------------------------------------------------------


class OutputTests(unittest.TestCase):
    """Exercise label ambiguity and inconsistent rule-window keys."""

    def test_product_labels_use_unique_mode_and_leave_ties_unresolved(self):
        """Resolve only unique name modes and count tied or missing names.

        Name whitespace is normalized, while tied and absent catalog names
        remain unresolved in the label dictionary.
        """
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshots.parquet"
            pd.DataFrame(
                {
                    "ean_code": ["A", "A", "A", "B", "B", "C"],
                    "product_name": [
                        " Apple ",
                        "Apple",
                        "Apple",
                        "Name B1",
                        "Name B2",
                        None,
                    ],
                }
            ).to_parquet(path, index=False)
            labels, report = load_product_display_labels(
                path, batch_size=2, expected_eans={"A", "B", "C", "D"}
            )

        self.assertEqual(labels, {"A": "Apple"})
        self.assertEqual(report["eans_with_multiple_product_names"], 1)
        self.assertEqual(report["eans_with_tied_most_common_product_names"], 1)
        self.assertEqual(report["catalog_eans_without_any_product_name"], 2)

    def test_rejects_mismatched_frozen_rule_ids(self):
        """Reject windows that omit a frozen discovery rule identity.

        Output assembly must not silently join incomplete validation evidence.
        """
        rules = pd.DataFrame(
            [("product_ean", 2, ("A",), ("B",))],
            columns=["taxonomy_level", "itemset_length", "antecedent", "consequent"],
        )
        windows = pd.DataFrame(columns=["rule_id", "period"])
        with self.assertRaisesRegex(ValueError, "Frozen rule identities disagree"):
            build_tables(
                rules,
                windows,
                [],
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                {},
                {},
                {"validation": 1},
                settings.products_bought_together,
            )


if __name__ == "__main__":
    unittest.main()
