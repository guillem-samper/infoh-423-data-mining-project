import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from analysis.workstream_3_sales_forecasting import (
    PanelSizeLimitError,
    add_time_features,
    build_daily_panel,
    make_snapshot_sellthrough_summary,
    make_top_status_summary,
    prepare_order_lines,
    run_analysis,
)
from analysis.workstream_3_rolling_backtest import run_rolling_backtest


class PrepareOrderLinesTests(unittest.TestCase):
    def test_normalizes_and_filters_invalid_order_lines(self):
        orders = pd.DataFrame(
            {
                "order_datetime": [
                    "2026-01-01 20:30:00+01:00",
                    "2026-01-02 10:00:00+01:00",
                    "not-a-date",
                ],
                "pickup_point_name": ["A", "A", "A"],
                "ean_code": ["111", "222", "333"],
                "quantity": [2, 0, 1],
            }
        )

        lines, audit = prepare_order_lines(orders)

        self.assertEqual(len(lines), 1)
        self.assertEqual(lines.iloc[0]["date"], pd.Timestamp("2026-01-01"))
        self.assertEqual(lines.iloc[0]["quantity"], 2)
        self.assertEqual(audit["removed_rows"], 2)


class DailyPanelTests(unittest.TestCase):
    def test_fills_between_sales_and_uses_prior_days_for_lags(self):
        daily = pd.DataFrame(
            {
                "date": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-08")],
                "pickup_point": ["A", "A"],
                "units_sold": [2.0, 3.0],
            }
        )

        panel = build_daily_panel(daily, ["pickup_point"])
        featured = add_time_features(panel, ["pickup_point"])

        self.assertEqual(len(panel), 8)
        self.assertEqual(panel.loc[1, "units_sold"], 0)
        self.assertEqual(featured.loc[7, "lag_7"], 2)
        self.assertEqual(featured.loc[7, "rolling_mean_7"], 2 / 7)

    def test_rejects_panels_over_the_row_limit_before_building(self):
        daily = pd.DataFrame(
            {
                "date": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-10")],
                "pickup_point": ["A", "A"],
                "units_sold": [2.0, 3.0],
            }
        )

        with self.assertRaises(PanelSizeLimitError):
            build_daily_panel(daily, ["pickup_point"], max_rows=5)


class SellthroughTests(unittest.TestCase):
    def test_sellthrough_uses_start_stock_and_includes_zero_sales(self):
        snapshots = pd.DataFrame(
            {
                "snapshot_date": ["2026-01-01", "2026-01-02"],
                "ean_code": ["111", "111"],
                "quantity_put_on_sale_start_of_day": [10, 10],
                "quantity_sold": [5, 0],
                "quantity_end_sales": [5, 10],
                "new_price": [5.0, 5.0],
                "old_price": [10.0, 10.0],
            }
        )

        summary = make_snapshot_sellthrough_summary(snapshots)

        populated_band = summary.loc[summary["product_days"].gt(0)].iloc[0]
        self.assertEqual(populated_band["product_days"], 2)
        self.assertEqual(populated_band["sell_through_rate"], 0.25)

    def test_top_flag_summary_compares_stock_weighted_sellthrough(self):
        snapshots = pd.DataFrame(
            {
                "snapshot_date": ["2026-01-01", "2026-01-01"],
                "ean_code": ["111", "222"],
                "quantity_put_on_sale_start_of_day": [10, 10],
                "quantity_sold": [8, 2],
                "quantity_end_sales": [2, 8],
            }
        )
        product_top = pd.DataFrame(
            {
                "snapshot_date": ["2026-01-01", "2026-01-01"],
                "ean_code": ["111", "222"],
                "is_top": [True, False],
            }
        )

        summary = make_top_status_summary(snapshots, product_top).set_index("top_flag")

        self.assertEqual(summary.loc[True, "weighted_sell_through"], 0.8)
        self.assertEqual(summary.loc[False, "weighted_sell_through"], 0.2)


class AnalysisIntegrationTests(unittest.TestCase):
    def test_run_analysis_writes_temporal_outputs(self):
        days = pd.date_range("2026-01-01", periods=45, freq="D")
        orders = pd.DataFrame(
            [
                {
                    "order_datetime": date,
                    "pickup_point_id": pickup,
                    "ean_code": product,
                    "quantity": 1 + (date.day % 3),
                    "new_price": 5.0,
                    "old_price": 10.0,
                }
                for date in days
                for pickup, product in (("A", "111"), ("B", "222"))
            ]
        )
        reference = pd.DataFrame(
            {
                "ean_code": ["111", "222"],
                "product_concept": ["Concept A", "Concept B"],
                "main_category": ["Category A", "Category B"],
            }
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            orders_path = root / "orders.parquet"
            reference_path = root / "reference.parquet"
            output_path = root / "output"
            orders.to_parquet(orders_path, index=False)
            reference.to_parquet(reference_path, index=False)

            summary = run_analysis(orders_path, reference_path, None, output_path)

            self.assertEqual(
                summary["forecast_levels"],
                [
                    "pickup_point",
                    "pickup_point_category",
                    "pickup_point_concept",
                ],
            )
            self.assertTrue((output_path / "forecast_metrics.csv").exists())
            self.assertTrue((output_path / "next_day_forecasts.parquet").exists())
            metrics = pd.read_csv(output_path / "forecast_metrics.csv")
            self.assertIn("lag_7", set(metrics["model"]))


class RollingBacktestTests(unittest.TestCase):
    def test_runs_multiple_chronological_folds(self):
        days = pd.date_range("2026-01-01", periods=180, freq="D")
        daily_sales = pd.DataFrame(
            [
                {
                    "date": date,
                    "pickup_point": pickup,
                    "ean_code": "111" if pickup == "A" else "222",
                    "main_category": "Category A" if pickup == "A" else "Category B",
                    "units_sold": 1 + (date.day % 3),
                }
                for date in days
                for pickup in ("A", "B")
            ]
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            metrics = run_rolling_backtest(
                daily_sales,
                Path(temporary_directory),
                folds=3,
                holdout_days=28,
                n_estimators=50,
                early_stopping_rounds=5,
            )
            config_path = Path(temporary_directory) / "rolling_backtest_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))

        overall = metrics.loc[metrics["pickup_point"].eq("ALL")]
        self.assertEqual(overall["fold"].nunique(), 3)
        self.assertTrue(overall["test_start"].is_monotonic_increasing)
        self.assertIn("rolling_mean_28", set(overall["model"]))
        self.assertIn("xgboost_best_rounds", metrics.columns)
        self.assertEqual(config["xgboost_parameters"]["n_estimators"], 50)
        self.assertEqual(config["early_stopping_rounds"], 5)
        self.assertTrue(
            all(
                result["xgboost_best_rounds"] <= 50
                for fold in config["fold_results"]
                for result in fold["grains"].values()
            )
        )


if __name__ == "__main__":
    unittest.main()
