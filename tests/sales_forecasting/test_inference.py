"""Tests for recursive inference (predict_period) on a saved model payload."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from dagster_data_mining.defs.sales_forecasting.data_preparation import (
    prepare_grain_features,
)
from dagster_data_mining.defs.sales_forecasting.inference import predict_period
from dagster_data_mining.defs.sales_forecasting.model import select_model_features
from dagster_data_mining.defs.sales_forecasting.model_store import (
    load_model,
    save_model_version,
)


def _daily_sales(days: int = 40, pps: tuple[str, ...] = ("A", "B")) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    rows = []
    for pp in pps:
        for i, d in enumerate(dates):
            rows.append(
                {"date": d, "pickup_point": pp, "units_sold": float((i % 7) + 1)}
            )
    return pd.DataFrame(rows)


def _real_payload(featured: pd.DataFrame, dimensions: list[str]) -> dict:
    """Fit a tiny real XGBoost model on the panel, like fit_final_models does."""
    full_x, _ = select_model_features(featured, featured, dimensions)
    y = featured["units_sold"].to_numpy(dtype="float64")
    model = XGBRegressor(objective="count:poisson", n_estimators=5, max_depth=2)
    model.fit(full_x, y)
    return {
        "grain": "pickup_point",
        "model_name": "pickup_point",
        "dimensions": dimensions,
        "feature_names": list(model.feature_names_in_),
        "targets": {"point": {"model": model, "kind": "point"}},
    }


class PredictPeriodTests(unittest.TestCase):
    def test_recursive_horizon_shape_and_dates(self):
        daily = _daily_sales()
        featured = prepare_grain_features(
            daily, None, None, "pickup_point", ["pickup_point"]
        )
        payload = _real_payload(featured, ["pickup_point"])
        end = featured["date"].max()

        preds = predict_period(
            featured, ["pickup_point"], payload, horizon_days=5, end_date=end
        )

        self.assertEqual(len(preds), 5 * 2)  # 5 days x 2 pickup points
        self.assertEqual(
            sorted(preds["date"].unique()),
            sorted(pd.date_range(end + pd.Timedelta(days=1), periods=5, freq="D")),
        )
        self.assertIn("forecast_xgboost", preds.columns)
        self.assertTrue((preds["forecast_xgboost"] >= 0).all())
        self.assertTrue(np.isfinite(preds["forecast_xgboost"]).all())


class SaveLoadPredictTests(unittest.TestCase):
    def test_saved_model_survives_roundtrip_and_predicts(self):
        daily = _daily_sales()
        featured = prepare_grain_features(
            daily, None, None, "pickup_point", ["pickup_point"]
        )
        payload = _real_payload(featured, ["pickup_point"])
        metadata = {
            "grain": "pickup_point",
            "dimensions": ["pickup_point"],
            "features": payload["feature_names"],
            "targets": {"point": {"kind": "point"}},
            "data": {
                "start_date": str(featured["date"].min().date()),
                "end_date": str(featured["date"].max().date()),
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            save_model_version(
                Path(tmp),
                "pickup_point",
                run_timestamp="2026-12-02T09:00:00+00:00",
                run_id="deadbeef00",
                payload=payload,
                metadata=metadata,
            )
            loaded_payload, loaded_meta = load_model(
                Path(tmp), "pickup_point", "latest"
            )
            end = featured["date"].max()
            preds = predict_period(
                featured, ["pickup_point"], loaded_payload, horizon_days=2, end_date=end
            )
            self.assertEqual(len(preds), 2 * 2)
            self.assertEqual(loaded_meta["version"], "2026-12-02_09-00-00_deadbeef")
            # feature list stored in metadata matches what the model expects
            self.assertEqual(
                list(loaded_payload["targets"]["point"]["model"].feature_names_in_),
                loaded_meta["features"],
            )


if __name__ == "__main__":
    unittest.main()
