"""Verify raw-input analysis, typed exports and staged publication.

Methods (each accepts self and returns None):
    ConfiguredRunTests.setUp
    ConfiguredRunTests.test_runs_all_lengths_from_raw_into_new_directory
    ConfiguredRunTests.test_old_nonconflicting_files_are_not_deleted
    ConfiguredRunTests.test_missing_input_does_not_replace_existing_output
    ConfiguredRunTests.test_no_passing_pair_rules_produces_empty_exports
    ConfiguredRunTests.test_empty_validation_month_is_rejected
    ConfiguredRunTests.test_no_frequent_items_produces_empty_exports
    ConfiguredRunTests.test_unmapped_taxonomy_retains_other_levels_and_basket_counts
    ConfiguredRunTests.test_publication_failure_is_reported
"""

import unittest
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq

from analysis.products_bought_together.outputs import OUTPUT_FILE_NAMES
from analysis.products_bought_together import pipeline
from analysis.products_bought_together.run import run_configured_analysis
from analysis.products_bought_together.holdout import (
    freeze_candidates,
    evaluate_holdout,
)
from src.dagster_data_mining.load_config import settings


# ---------------------------------------------------------------------------
# End-to-end fixture and staged publication
# ---------------------------------------------------------------------------


class ConfiguredRunTests(unittest.TestCase):
    """Run the configured pipeline against isolated synthetic raw inputs."""

    def setUp(self):
        """Create discovery/validation baskets, catalog, snapshots and settings.

        All raw Parquet inputs and output paths live in a temporary directory
        so tests neither require nor replace real processed data.
        """
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.output = root / "new" / "processed"
        orders = []
        baskets = [
            "ABCD",
            "ABCD",
            "AB",
            "AB",
            "C",
            "C",
            "C",
            "D",
            "D",
            "D",
            "ABCD",
            "ABCD",
            "AB",
            "C",
            "D",
        ]
        # Ten discovery baskets and five later baskets make expected counts
        # and validation denominators independently checkable.
        for index, basket in enumerate(baskets):
            day = "2026-01-02" if index < 10 else "2026-03-02"
            for item in basket:
                orders.append(
                    (
                        f"O{index}",
                        f"U{index}",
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
        pd.DataFrame(
            [(item, f"concept {item}", f"category {item}") for item in "ABCD"],
            columns=["ean_code", "product_concept", "main_category"],
        ).to_parquet(reference_path, index=False)
        snapshot_path = root / "snapshots.parquet"
        pd.DataFrame(
            [
                (
                    item,
                    f"category {item}",
                    f"product {item}",
                    pd.Timestamp("2026-03-02"),
                    2,
                    5.0,
                    10.0,
                    pd.Timestamp("2026-03-02"),
                    "DLC",
                )
                for item in "ABCD"
            ],
            columns=[
                "ean_code",
                "category",
                "product_name",
                "snapshot_date",
                "quantity_put_on_sale_start_of_day",
                "new_price",
                "old_price",
                "expiry_date",
                "date_type",
            ],
        ).to_parquet(snapshot_path, index=False)
        paths = settings.paths.model_copy(
            update={
                "customer_path": order_path,
                "product_reference_path": reference_path,
                "snapshot_path": snapshot_path,
                "output_processed_tables": self.output,
            }
        )
        options = settings.products_bought_together.model_copy(
            update={
                "minimum_joint_count": 2,
                "discovery_start": pd.Timestamp("2026-01-01").date(),
                "validation_start": pd.Timestamp("2026-03-01").date(),
                "validation_end_exclusive": pd.Timestamp("2026-04-01").date(),
            }
        )
        self.config = settings.model_copy(
            update={
                "paths": paths,
                "products_bought_together": options,
            }
        )

    def test_runs_all_lengths_from_raw_into_new_directory(self):
        """Verify all rule lengths, counts, labels and privacy-safe exports.

        Run the pipeline from synthetic raw files and check pair metrics,
        quadruple tie ranks, validation evidence and snapshot labels.
        """
        with (
            patch.object(
                pipeline,
                "clean_customer_order_lines",
                wraps=pipeline.clean_customer_order_lines,
            ) as clean,
            patch.object(
                pipeline, "build_order_baskets", wraps=pipeline.build_order_baskets
            ) as baskets,
        ):
            report = run_configured_analysis(self.config)

        self.assertEqual(clean.call_count, 1)
        self.assertEqual(baskets.call_count, 1)
        names = set(OUTPUT_FILE_NAMES.values())
        self.assertEqual({path.name for path in self.output.iterdir()}, names)
        self.assertEqual(
            report["analysis"]["mining_reports"][0]["discovery_baskets"], 10
        )
        self.assertEqual(report["analysis"]["window_baskets"]["validation"], 5)
        for name in names:
            if name.endswith(".parquet"):
                frame = pd.read_parquet(self.output / name)
                self.assertFalse(
                    {"user_id", "order_id", "customer_id", "basket_id"} & set(frame)
                )
        # Check representative discovery metrics and deterministic tie ranks.
        rules = pd.read_parquet(self.output / "pbt_rules.parquet")
        tests = pd.read_parquet(self.output / "pbt_hypothesis_tests.parquet")
        links = pd.read_parquet(self.output / "pbt_rule_hypotheses.parquet")
        significant = pd.read_parquet(self.output / "pbt_significant_rules.parquet")
        interesting = pd.read_parquet(self.output / "pbt_interesting_rules.parquet")
        self.assertEqual(
            set(interesting.rule_id),
            set(
                significant.loc[
                    significant.validation_status.eq("meets_thresholds"), "rule_id"
                ]
            ),
        )
        self.assertEqual(set(links.rule_id), set(rules.rule_id))
        self.assertEqual(set(links.hypothesis_id), set(tests.hypothesis_id))
        self.assertTrue(tests.evaluation_scope.eq("exploratory").all())
        self.assertEqual(
            set(significant.rule_id),
            set(
                links.loc[
                    links.hypothesis_id.isin(
                        tests.loc[tests.significant, "hypothesis_id"]
                    ),
                    "rule_id",
                ]
            ),
        )
        rule = rules.loc[
            rules.taxonomy_level.eq("product_ean")
            & rules.antecedent.map(lambda value: json.loads(value) == ["A"])
            & rules.consequent.map(lambda value: json.loads(value) == ["B"])
        ].iloc[0]
        self.assertEqual(rule.joint_count, 4)
        self.assertEqual(rule.transaction_count, 10)
        self.assertAlmostEqual(rule.support, 0.4)
        self.assertAlmostEqual(rule.confidence, 1.0)
        self.assertAlmostEqual(rule.lift, 2.5)
        self.assertTrue(
            rules.loc[
                rules.taxonomy_level.eq("product_ean") & rules.itemset_length.eq(4),
                "joint_count",
            ]
            .eq(2)
            .all()
        )
        self.assertFalse(
            rules.loc[
                rules.taxonomy_level.eq("product_ean") & rules.itemset_length.eq(4)
            ].empty
        )
        self.assertEqual(set(rules.itemset_length), {2, 3, 4})
        quad = rules.loc[
            rules.taxonomy_level.eq("product_ean") & rules.itemset_length.eq(4)
        ]
        tied = quad.loc[
            quad.confidence.eq(quad.iloc[0].confidence)
            & quad.lift.eq(quad.iloc[0].lift)
            & quad.leverage.eq(quad.iloc[0].leverage)
        ]
        self.assertGreater(len(tied), 1)
        self.assertEqual(
            tied.sort_values("rule_rank").rule_id.tolist(),
            sorted(tied.rule_id.tolist()),
        )
        # Reconcile a frozen rule with its later-period and item evidence.
        windows = pd.read_parquet(self.output / "pbt_rule_windows.parquet")
        pair_window = windows.loc[
            windows.rule_id.eq(rule.rule_id) & windows.period.eq("2026-03")
        ].iloc[0]
        self.assertEqual(pair_window.transaction_count, 5)
        self.assertEqual(pair_window.joint_count, 3)
        context = pd.read_parquet(self.output / "pbt_item_snapshot_context.parquet")
        item = context.loc[
            context.taxonomy_level.eq("product_ean")
            & context.period.eq("2026-03")
            & context.item.eq("A")
        ].iloc[0]
        self.assertEqual(item.snapshot_days, 1)
        self.assertEqual(item.item_label, "product A")

    def test_old_nonconflicting_files_are_not_deleted(self):
        """Preserve existing files outside the current output filename set.

        Publishing a new result must leave the unrelated legacy file intact.
        """
        self.output.mkdir(parents=True)
        legacy = self.output / "pbt_multi_rules.parquet"
        legacy.write_bytes(b"legacy")
        run_configured_analysis(self.config)
        self.assertEqual(legacy.read_bytes(), b"legacy")

    def test_interesting_export_keeps_both_directions_with_evidence(self):
        """Export both practical directions with monthly and item evidence."""
        order_path = self.config.paths.customer_path
        raw = pd.read_parquet(order_path)
        discovery = raw.loc[pd.to_datetime(raw.order_datetime).lt("2026-03-01")]
        templates = discovery.loc[discovery.order_id.eq("O0")].set_index("ean_code")
        rows = []
        for index in range(40):
            for item in "AB" if index < 20 else "CD":
                row = templates.loc[item].copy()
                row["ean_code"] = item
                row["order_id"], row["user_id"] = f"V{index}", f"VU{index}"
                for field in ("order_datetime", "pick_up_date", "expiry_date"):
                    row[field] = "2026-03-02"

                rows.append(row)

        pd.concat([discovery, pd.DataFrame(rows)], ignore_index=True).to_parquet(
            order_path, index=False
        )
        snapshot_path = self.config.paths.snapshot_path
        snapshot = pd.read_parquet(snapshot_path)
        snapshot.loc[~snapshot.ean_code.eq("B")].to_parquet(snapshot_path, index=False)
        run_configured_analysis(self.config)
        candidates = pd.read_parquet(self.output / "pbt_interesting_rules.parquet")
        pair = candidates.loc[
            candidates.taxonomy_level.eq("product_ean")
            & candidates.itemset_group_id.eq('["product_ean",["A","B"]]')
        ]
        self.assertEqual(len(pair), 2)
        self.assertEqual(
            set(zip(pair.antecedent, pair.consequent)),
            {('["A"]', '["B"]'), ('["B"]', '["A"]')},
        )
        evidence = json.loads(pair.iloc[0].item_snapshot_evidence)
        missing = next(item for item in evidence if item["item"] == "B")
        self.assertFalse(missing["has_snapshot_context"])
        self.assertIsNone(missing["in_stock_rate"])
        self.assertIsNone(missing["item_label"])
        self.assertEqual(
            json.loads(pair.iloc[0].monthly_evidence)[0]["joint_count"], 20
        )
        self.assertTrue(pair.validation_status.eq("meets_thresholds").all())
        self.assertTrue(pair.adjusted_p_value.le(0.05).all())

    def test_missing_input_does_not_replace_existing_output(self):
        """Leave existing outputs untouched if raw input loading fails.

        A missing raw file raises an error before any staged output is published.
        """
        self.output.mkdir(parents=True)
        existing = self.output / "pbt_rules.parquet"
        existing.write_bytes(b"existing")
        paths = self.config.paths.model_copy(
            update={"customer_path": Path(self.temporary.name) / "missing.parquet"}
        )
        with self.assertRaises(FileNotFoundError):
            run_configured_analysis(self.config.model_copy(update={"paths": paths}))

        self.assertEqual(existing.read_bytes(), b"existing")
        self.assertEqual({path.name for path in self.output.iterdir()}, {existing.name})

    def test_no_passing_pair_rules_produces_empty_exports(self):
        """Keep typed schemas and summary groups when no rules pass.

        Compare empty-run Parquet schemas with a populated baseline and retain
        validation basket counts in the monthly summaries.
        """
        baseline_paths = self.config.paths.model_copy(
            update={
                "output_processed_tables": self.output.parent / "baseline",
            }
        )
        run_configured_analysis(
            self.config.model_copy(update={"paths": baseline_paths})
        )
        options = self.config.products_bought_together.model_copy(
            update={"minimum_lift": 100.0}
        )
        config = self.config.model_copy(update={"products_bought_together": options})
        run_configured_analysis(config)
        rules = pd.read_parquet(self.output / "pbt_rules.parquet")
        self.assertTrue(
            pd.read_parquet(self.output / "pbt_interesting_rules.parquet").empty
        )
        monthly = pd.read_parquet(self.output / "pbt_rule_windows.parquet")
        comparison = pd.read_parquet(self.output / "pbt_taxonomy_comparison.parquet")
        self.assertTrue(rules.empty)
        self.assertTrue(monthly.empty)
        self.assertEqual(len(comparison), 9)
        self.assertTrue(comparison["passing_rules"].eq(0).all())
        summary = pd.read_parquet(self.output / "pbt_monthly_summary.parquet")
        self.assertEqual(len(summary), 9)
        self.assertTrue(summary["frozen_rules"].eq(0).all())
        self.assertTrue(
            summary.loc[summary.period.eq("2026-03"), "transaction_count"].eq(5).all()
        )
        self.assertTrue(summary["monthly_side_observation_rate"].isna().all())
        for name in OUTPUT_FILE_NAMES.values():
            actual = pq.read_schema(self.output / name).remove_metadata()
            expected = pq.read_schema(
                baseline_paths.output_processed_tables / name
            ).remove_metadata()
            self.assertEqual(
                list(actual),
                list(expected),
                f"{name}: actual={list(actual)}, expected={list(expected)}",
            )

    def test_empty_validation_month_is_rejected(self):
        """Reject a validation range containing a month with no baskets.

        This must still fail when thresholds would produce no discovery rules.
        """
        options = self.config.products_bought_together.model_copy(
            update={
                "minimum_lift": 100.0,
                "validation_end_exclusive": pd.Timestamp("2026-05-01").date(),
            }
        )
        with self.assertRaisesRegex(ValueError, "Each validation window"):
            run_configured_analysis(
                self.config.model_copy(update={"products_bought_together": options})
            )

    def test_no_frequent_items_produces_empty_exports(self):
        """Export empty rules when no item meets the discovery count floor.

        The mining report must still retain the full discovery basket count.
        """
        options = self.config.products_bought_together.model_copy(
            update={"minimum_joint_count": 100}
        )
        report = run_configured_analysis(
            self.config.model_copy(update={"products_bought_together": options})
        )
        self.assertEqual(
            report["analysis"]["mining_reports"][0]["discovery_baskets"], 10
        )
        self.assertTrue(pd.read_parquet(self.output / "pbt_rules.parquet").empty)

    def test_unmapped_taxonomy_retains_other_levels_and_basket_counts(self):
        """Keep other taxonomy rules and denominators when one level is unmapped.

        Concept summaries remain empty or undefined where appropriate, while
        EAN rules and validation basket counts remain available.
        """
        reference_path = self.config.paths.product_reference_path
        reference = pd.read_parquet(reference_path)
        reference["product_concept"] = pd.Series(
            pd.NA, index=reference.index, dtype="str"
        )
        reference.to_parquet(reference_path, index=False)
        run_configured_analysis(self.config)
        comparison = pd.read_parquet(self.output / "pbt_taxonomy_comparison.parquet")
        comparison = comparison.loc[comparison.itemset_length.eq(2)].set_index(
            "taxonomy_level"
        )
        concept = comparison.loc["product_concept"]
        self.assertEqual(concept["orders_without_mapped_items"], 10)
        self.assertEqual(concept["passing_rules"], 0)
        self.assertTrue(pd.isna(concept["basket_size_min"]))
        self.assertTrue(pd.isna(concept["binary_matrix_density"]))
        self.assertGreater(comparison.loc["product_ean", "passing_rules"], 0)
        summary = pd.read_parquet(self.output / "pbt_monthly_summary.parquet")
        concept_month = summary.loc[summary.taxonomy_level.eq("product_concept")].iloc[
            0
        ]
        self.assertEqual(concept_month["frozen_rules"], 0)
        self.assertEqual(concept_month["transaction_count"], 5)

    def test_publication_failure_is_reported(self):
        """Surface replacement failures and warn about possible partial publication.

        A simulated filesystem error must not be reported as a successful run.
        """
        with patch(
            "analysis.products_bought_together.run.os.replace",
            side_effect=OSError("disk"),
        ):
            with self.assertRaisesRegex(
                OSError, "earlier outputs may already have been replaced"
            ):
                run_configured_analysis(self.config)

    def test_freeze_and_future_holdout_keep_taxonomy_and_family_fixed(self):
        """Evaluate future baskets without remapping or remining frozen rules."""
        reference_path = self.config.paths.product_reference_path
        reference = pd.read_parquet(reference_path)
        reference.loc[reference.ean_code.eq("A"), "main_category"] = None
        reference.to_parquet(reference_path, index=False)
        snapshots = pd.read_parquet(self.config.paths.snapshot_path)
        later = snapshots.loc[snapshots.ean_code.eq("A")].copy()
        later["category"] = "future category"
        later["snapshot_date"] = pd.Timestamp("2026-06-02")
        pd.concat([snapshots, later]).to_parquet(
            self.config.paths.snapshot_path, index=False
        )
        freeze_dir = Path(self.temporary.name) / "freeze"
        with patch("analysis.products_bought_together.holdout.datetime") as clock:
            clock.now.return_value = datetime(2026, 5, 1, tzinfo=timezone.utc)
            result = freeze_candidates(self.config, freeze_dir, True)

        self.assertGreater(result["rule_count"], 0)
        taxonomy = pd.read_parquet(freeze_dir / "pbt_frozen_taxonomy.parquet")
        self.assertEqual(
            taxonomy.loc[taxonomy.ean_code.eq("A"), "main_category"].iloc[0],
            "category A",
        )
        with self.assertRaises(FileExistsError):
            with patch("analysis.products_bought_together.holdout.datetime") as clock:
                clock.now.return_value = datetime(2026, 5, 1, tzinfo=timezone.utc)
                freeze_candidates(self.config, freeze_dir, True)

        reference.loc[len(reference)] = ["X", "new concept", "new category"]
        reference.to_parquet(reference_path, index=False)

        raw = pd.read_parquet(self.config.paths.customer_path)
        source = raw.loc[raw.order_id.eq("O0")]
        rows = []
        for index in range(40):
            chosen = ("A", "B") if index < 20 else ("C", "X")
            for item in chosen:
                row = (
                    source.loc[source.ean_code.eq("A" if item == "X" else item)]
                    .iloc[0]
                    .copy()
                )
                row["ean_code"] = item
                row["order_id"], row["user_id"] = f"H{index}", f"HU{index}"
                for field in ("order_datetime", "pick_up_date", "expiry_date"):
                    row[field] = "2026-06-02"

                rows.append(row)

        holdout_path = Path(self.temporary.name) / "holdout.parquet"
        pd.DataFrame(rows).to_parquet(holdout_path, index=False)
        paths = self.config.paths.model_copy(update={"customer_path": holdout_path})
        config = self.config.model_copy(update={"paths": paths})
        destination = Path(self.temporary.name) / "holdout-output"
        report = evaluate_holdout(
            config, freeze_dir, destination, "2026-06-01", "2026-07-01", True
        )
        self.assertEqual(report["holdout_baskets"], 40)
        tests = pd.read_parquet(destination / "pbt_hypothesis_tests.parquet")
        significant = pd.read_parquet(destination / "pbt_significant_rules.parquet")
        self.assertGreater(len(significant), 0)
        self.assertTrue(tests.evaluation_scope.eq("future_holdout").all())
        self.assertTrue(tests.untouched_attested.all())
        self.assertEqual(tests.freeze_manifest_sha256.nunique(), 1)
        self.assertEqual(tests.evaluation_orders_sha256.nunique(), 1)
        self.assertTrue(significant.adjusted_p_value.le(0.05).all())
        self.assertTrue(
            significant.hypothesis_id.isin(
                tests.loc[tests.significant, "hypothesis_id"]
            ).all()
        )
        self.assertEqual(tests.family_size.unique().tolist(), [len(tests)])
        self.assertEqual(report["basket_report"]["unmatched_basket_item_pairs"], 20)
        with self.assertRaisesRegex(ValueError, "after the freeze"):
            evaluate_holdout(
                config, freeze_dir, destination, "2026-05-01", "2026-07-01", True
            )

        with self.assertRaisesRegex(ValueError, "attestation"):
            evaluate_holdout(
                config, freeze_dir, destination, "2026-06-01", "2026-07-01", False
            )

        with self.assertRaises(FileExistsError):
            evaluate_holdout(
                config, freeze_dir, destination, "2026-06-01", "2026-07-01", True
            )

        with (freeze_dir / "pbt_frozen_taxonomy.parquet").open("ab") as file:
            file.write(b"tamper")

        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            evaluate_holdout(
                config, freeze_dir, destination, "2026-06-01", "2026-07-01", True
            )

    def test_empty_frozen_family_yields_empty_holdout_exports(self):
        """Publish typed empty significance tables for a rule-free freeze."""
        options = self.config.products_bought_together.model_copy(
            update={"minimum_lift": 100.0}
        )
        config = self.config.model_copy(update={"products_bought_together": options})
        freeze_dir = Path(self.temporary.name) / "empty-freeze"
        with patch("analysis.products_bought_together.holdout.datetime") as clock:
            clock.now.return_value = datetime(2026, 5, 1, tzinfo=timezone.utc)
            freeze_candidates(config, freeze_dir, True)

        raw = pd.read_parquet(config.paths.customer_path)
        raw = raw.loc[raw.order_id.eq("O0")].copy()
        for field in ("order_datetime", "pick_up_date", "expiry_date"):
            raw[field] = "2026-06-02"

        path = Path(self.temporary.name) / "empty-family-orders.parquet"
        raw.to_parquet(path, index=False)
        paths = config.paths.model_copy(update={"customer_path": path})
        config = config.model_copy(update={"paths": paths})
        destination = Path(self.temporary.name) / "empty-holdout"
        report = evaluate_holdout(
            config, freeze_dir, destination, "2026-06-01", "2026-07-01", True
        )
        self.assertEqual(report["hypotheses"], 0)
        for name in (
            "pbt_hypothesis_tests.parquet",
            "pbt_rule_hypotheses.parquet",
            "pbt_significant_rules.parquet",
        ):
            self.assertTrue(pd.read_parquet(destination / name).empty)


if __name__ == "__main__":
    unittest.main()
