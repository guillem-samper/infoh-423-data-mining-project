"""Test configured pipeline execution and aggregate output publication.

The test fixtures use temporary Parquet inputs to check rule metrics,
configuration validation, taxonomy history, privacy, and failure-safe writes.
"""

from dataclasses import replace
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq

from analysis.products_bought_together.outputs import RULE_SCHEMA, write_rules
from analysis.products_bought_together.run import (
    AnalysisConfig,
    run_configured_analysis,
)


# ---------------------------------------------------------------------------
# End-to-end pipeline and output behavior
# ---------------------------------------------------------------------------


class AnalysisRunTests(unittest.TestCase):
    """Verify configured execution using isolated synthetic Parquet inputs."""

    def setUp(self):
        """Create temporary inputs and a reusable analysis configuration.

        Args:
            None.

        Returns:
            None.
        """
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.output = root / "processed"
        orders = []
        basket_definitions = (
            [("2026-01-02", "ABCD")] * 4
            + [("2026-01-02", "AB")] * 2
            + [("2026-01-02", "CD")] * 4
            + [("2026-03-02", "AB")] * 20
            + [("2026-03-02", "CD")] * 20
            + [("2026-02-02", "ABCD")]
        )
        for order_index, (day, basket) in enumerate(basket_definitions):
            for item in basket:
                orders.append(
                    (
                        f"O{order_index}",
                        f"U{order_index}",
                        day,
                        day,
                        "P",
                        "AM",
                        item,
                        1,
                        10.0,
                        5.0,
                        "DLC",
                        day,
                    )
                )
        order_path = root / "orders.parquet"
        pd.DataFrame(
            orders,
            columns=[
                "order_id",
                "user_id",
                "order_datetime",
                "pick_up_date",
                "pickup_point",
                "timeslot",
                "ean_code",
                "quantity",
                "old_price",
                "new_price",
                "date_type",
                "expiry_date",
            ],
        ).to_parquet(order_path, index=False)
        reference_path = root / "reference.parquet"
        product_reference = pd.DataFrame(
            [
                (
                    item,
                    f"concept {item}",
                    None if item == "A" else f"category {item}",
                )
                for item in "ABCD"
            ],
            columns=["ean_code", "product_concept", "main_category"],
        )
        product_reference.to_parquet(reference_path, index=False)

        snapshot_path = root / "snapshots.parquet"
        snapshot_rows = [
            (
                item,
                f"category {item}",
                f"early {item}",
                pd.Timestamp("2026-01-02"),
            )
            for item in "ABCD"
        ]
        snapshot_rows += [
            ("A", "later category A", "late A", pd.Timestamp("2026-03-02"))
        ] * 2
        pd.DataFrame(
            snapshot_rows,
            columns=["ean_code", "category", "product_name", "snapshot_date"],
        ).to_parquet(snapshot_path, index=False)
        self.config = AnalysisConfig(
            customer_path=order_path,
            product_reference_path=reference_path,
            snapshot_path=snapshot_path,
            output_directory=self.output,
            training_start=date(2026, 1, 1),
            training_end_exclusive=date(2026, 2, 1),
            validation_start=date(2026, 3, 1),
            validation_end_exclusive=date(2026, 4, 1),
            taxonomy_levels=("product_ean",),
            minimum_joint_count=2,
            use_fisher=False,
            use_by=False,
            filter_validation=False,
        )

    def run_rules(self, **changes):
        """Run the pipeline with temporary config overrides and read its output.

        Args:
            **changes: AnalysisConfig fields to replace for this test run.

        Returns:
            The execution report and the persisted rules DataFrame.
        """
        config = replace(self.config, **changes)
        report = run_configured_analysis(config)
        return report, pd.read_parquet(self.output / "pbt_rules.parquet")

    def test_single_output_and_independent_ranges(self):
        """Check output schema, privacy, and independent period counts.

        Args:
            None.

        Returns:
            None.
        """
        report, rules = self.run_rules()
        self.assertEqual(
            {path.name for path in self.output.iterdir()},
            {"pbt_rules.parquet"},
        )
        self.assertEqual(report["analysis"]["training_baskets"], 10)
        self.assertEqual(report["analysis"]["validation_baskets"], 40)
        self.assertEqual(set(rules.itemset_length), {2, 3, 4})
        row = rules.loc[
            (rules.antecedent == '["A"]') & (rules.consequent == '["B"]')
        ].iloc[0]
        self.assertEqual(
            (row.training_joint_count, row.training_transaction_count), (6, 10)
        )
        self.assertEqual(
            (row.validation_joint_count, row.validation_transaction_count), (20, 40)
        )
        self.assertEqual(row.validation_support_count_floor, 8)
        self.assertAlmostEqual(row.training_confidence, 1.0)
        self.assertEqual(
            pq.read_schema(self.output / "pbt_rules.parquet").remove_metadata(),
            RULE_SCHEMA,
        )
        self.assertFalse({"order_id", "user_id"} & set(rules.columns))
        self.assertEqual(
            json.loads(row.configuration)["output_directory"], str(self.output)
        )

    def test_recent_training_with_past_validation(self):
        """Allow training to follow the validation period chronologically.

        Args:
            None.

        Returns:
            None.
        """
        report, rules = self.run_rules(
            training_start=date(2026, 3, 1),
            training_end_exclusive=date(2026, 4, 1),
            validation_start=date(2026, 1, 1),
            validation_end_exclusive=date(2026, 2, 1),
        )
        self.assertEqual(report["analysis"]["training_baskets"], 40)
        self.assertEqual(report["analysis"]["validation_baskets"], 10)
        self.assertFalse(rules.empty)
        self.assertTrue(rules.training_transaction_count.eq(40).all())
        self.assertTrue(rules.validation_transaction_count.eq(10).all())

    def test_independent_length_and_threshold_switches(self):
        """Test independent control of output lengths and training thresholds.

        Args:
            None.

        Returns:
            None.
        """
        _, rules = self.run_rules(
            itemset_lengths=(4,),
            use_joint_count=False,
            minimum_joint_count=100,
            use_confidence=False,
            use_lift=False,
        )
        self.assertEqual(set(rules.itemset_length), {4})
        self.assertEqual(len(rules), 14)
        self.assertTrue(rules.validation_support_count_floor.isna().all())
        _, empty = self.run_rules(itemset_lengths=(4,), minimum_joint_count=100)
        self.assertTrue(empty.empty)
        self.assertEqual(
            pq.read_schema(self.output / "pbt_rules.parquet").remove_metadata(),
            RULE_SCHEMA,
        )
        _, empty_tested = self.run_rules(
            itemset_lengths=(4,),
            minimum_joint_count=100,
            use_fisher=True,
            use_by=True,
        )
        self.assertTrue(empty_tested.empty)

    def test_fisher_by_and_validation_filters(self):
        """Check significance evidence and validation filtering behavior.

        Args:
            None.

        Returns:
            None.
        """
        _, all_rules = self.run_rules(
            use_fisher=True, use_by=True, filter_validation=False
        )
        self.assertFalse(all_rules.empty)
        self.assertTrue(all_rules.adjusted_p_value.le(0.05).all())
        self.assertTrue(all_rules.family_size.gt(0).all())
        _, validated = self.run_rules(
            use_fisher=True, use_by=True, filter_validation=True
        )
        self.assertTrue(validated.validation_status.eq("meets_thresholds").all())
        self.assertTrue(set(validated.rule_id) <= set(all_rules.rule_id))
        self.assertEqual(set(validated.family_size), set(all_rules.family_size))
        _, raw = self.run_rules(use_fisher=True, use_by=False)
        self.assertTrue(raw.raw_p_value.le(0.05).all())
        self.assertTrue(raw.adjusted_p_value.isna().all())
        self.assertTrue(set(all_rules.rule_id) <= set(raw.rule_id))

    def test_practical_filter_and_threshold_toggles(self):
        """Verify practical threshold toggles and validation filtering.

        Args:
            None.

        Returns:
            None.
        """
        _, candidates = self.run_rules(use_lift=False)
        _, validated = self.run_rules(use_lift=False, filter_validation=True)
        self.assertTrue(set(validated.rule_id) < set(candidates.rule_id))
        self.assertTrue(validated.validation_status.eq("meets_thresholds").all())
        _, excluded = self.run_rules(minimum_lift=100.0)
        _, included = self.run_rules(minimum_lift=100.0, use_lift=False)
        self.assertTrue(excluded.empty)
        self.assertFalse(included.empty)
        _, strict = self.run_rules(minimum_confidence=1.0, use_lift=False)
        _, relaxed = self.run_rules(
            minimum_confidence=1.0,
            use_confidence=False,
            use_lift=False,
        )
        self.assertTrue(set(strict.rule_id) < set(relaxed.rule_id))

    def test_snapshot_history_and_label_policy(self):
        """Check snapshot history cutoffs and disabled product labels.

        Args:
            None.

        Returns:
            None.
        """
        _, all_history = self.run_rules()
        _, training_history = self.run_rules(snapshot_history="training")
        all_a = all_history.loc[all_history.antecedent.eq('["A"]')].iloc[0]
        training_a = training_history.loc[training_history.antecedent.eq('["A"]')].iloc[
            0
        ]
        self.assertEqual(json.loads(all_a.antecedent_labels), ["late A"])
        self.assertEqual(json.loads(training_a.antecedent_labels), ["early A"])
        _, no_labels = self.run_rules(label_policy="none")
        no_label_rule = no_labels.loc[no_labels.antecedent.eq('["A"]')].iloc[0]
        self.assertEqual(json.loads(no_label_rule.antecedent_labels), [None])

    def test_category_imputation_respects_history_and_switch(self):
        """Check category imputation history and its configuration switch.

        Args:
            None.

        Returns:
            None.
        """
        options = dict(
            taxonomy_levels=("main_category",),
            itemset_lengths=(2,),
            use_confidence=False,
            use_lift=False,
        )
        _, current = self.run_rules(**options)
        _, training = self.run_rules(**options, snapshot_history="training")
        _, disabled = self.run_rules(
            **options, snapshot_history="training", impute_categories=False
        )
        self.assertFalse(current.antecedent.str.contains("category A").any())
        self.assertTrue(training.antecedent.str.contains("category A").any())
        self.assertFalse(disabled.antecedent.str.contains("category A").any())

    def test_config_validation_and_failed_publication(self):
        """Preserve existing output when configuration or publication fails.

        Args:
            None.

        Returns:
            None.
        """
        with self.assertRaisesRegex(ValueError, "BY requires Fisher"):
            replace(self.config, use_by=True)
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            replace(self.config, validation_start=date(2026, 1, 20))
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            replace(self.config, minimum_joint_count=1.5)
        self.output.mkdir()
        existing = self.output / "pbt_rules.parquet"
        existing.write_bytes(b"old")
        with patch(
            "analysis.products_bought_together.run.os.replace",
            side_effect=OSError("disk"),
        ):
            with self.assertRaisesRegex(OSError, "disk"):
                run_configured_analysis(self.config)
        self.assertEqual(existing.read_bytes(), b"old")
        self.assertEqual({p.name for p in self.output.iterdir()}, {"pbt_rules.parquet"})
        with self.assertRaises(FileNotFoundError):
            run_configured_analysis(
                replace(
                    self.config,
                    customer_path=self.output / "missing.parquet",
                )
            )
        self.assertEqual(existing.read_bytes(), b"old")

    def test_writer_rejects_direct_identifiers(self):
        """Reject direct order identifiers in the aggregate output.

        Args:
            None.

        Returns:
            None.
        """
        frame = pd.DataFrame(columns=RULE_SCHEMA.names)
        frame["order_id"] = pd.Series(dtype="object")
        with self.assertRaisesRegex(ValueError, "customer or order"):
            write_rules(frame, self.output / "pbt_rules.parquet")


if __name__ == "__main__":
    unittest.main()
