import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from dagster import materialize

from dagster_data_mining.defs.data_quality.data_quality import (
    clean_customers,
    clean_pickup_orders,
    clean_product_reference,
)
from dagster_data_mining.defs.sales_forecasting import assets as forecast_assets
from dagster_data_mining.defs.shared.raw_ingestion import (
    DataPaths,
    raw_customers,
    raw_pickup_orders,
    raw_product_reference,
    raw_product_snapshots,
)
from dagster_data_mining.load_config import settings


class SalesForecastingDagsterTests(unittest.TestCase):
    def test_materializes_forecasting_flow_from_raw_assets(self):
        days = pd.date_range("2026-01-01", periods=35, freq="D")
        orders = pd.DataFrame(
            [
                {
                    "order_id": f"{day.date()}-{pickup}",
                    "order_datetime": day,
                    "pick_up_date": day,
                    "pickup_point": pickup,
                    "ean_code": "111",
                    "quantity": 1 + (day.day % 3),
                    "new_price": 5.0,
                    "old_price": 10.0,
                    "date_type": "DLC",
                    "expiry_date": day + pd.Timedelta(days=5),
                }
                for day in days
                for pickup in ("A", "B")
            ]
        )
        reference = pd.DataFrame(
            {
                "ean_code": ["111"],
                "product_concept": ["Concept A"],
                "main_category": ["Category A"],
            }
        )
        pickup_orders = pd.DataFrame(
            [
                {
                    "order_date": day,
                    "pickup_point": pickup,
                    "ean_code": "111",
                    "quantity_ordered": 2,
                    "n_orders": 1,
                    "new_price": 5.0,
                }
                for day in days
                for pickup in ("A", "B")
            ]
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            orders_path = root / "orders.parquet"
            pickup_path = root / "pickup_orders.parquet"
            reference_path = root / "reference.parquet"
            snapshots_path = root / "snapshots.parquet"
            output_dir = root / "forecast-output"
            orders.to_parquet(orders_path, index=False)
            pickup_orders.to_parquet(pickup_path, index=False)
            reference.to_parquet(reference_path, index=False)
            pd.DataFrame({"ean_code": ["111"], "category": ["Category A"]}).to_parquet(
                snapshots_path, index=False
            )

            paths = DataPaths(
                customer_path=str(orders_path),
                pickup_path=str(pickup_path),
                product_reference_path=str(reference_path),
                snapshot_path=str(snapshots_path),
            )
            assets = [
                raw_customers,
                raw_pickup_orders,
                raw_product_reference,
                raw_product_snapshots,
                clean_customers,
                clean_pickup_orders,
                clean_product_reference,
                forecast_assets.forecast_order_lines,
                forecast_assets.forecast_daily_sales,
            ]
            with patch.object(
                settings.paths,
                "sales_forecasting_output_dir",
                output_dir,
            ), patch.object(settings.paths, "output_processed_tables", root), patch.object(
                settings.forecasting, "per_run_output_dirs", False
            ):
                result = materialize(assets, resources={"paths": paths})

            self.assertTrue(result.success)
            self.assertTrue(
                (output_dir / "daily_sales_by_pickup_product.parquet").is_file()
            )
            self.assertTrue((output_dir / "forecast_order_lines.parquet").is_file())
            self.assertTrue((output_dir / "pickup_point_daily_features.parquet").is_file())
            self.assertTrue((output_dir / "discount_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
