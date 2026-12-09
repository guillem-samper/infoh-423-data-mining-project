"""Tests for the combined demand-outlook dashboard (pickup point x category)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from dagster import build_asset_context

from dagster_data_mining.defs.sales_forecasting import outlook_dashboard as od
from dagster_data_mining.load_config import settings


def _pp_predictions() -> pd.DataFrame:
    days = pd.date_range("2026-09-01", periods=3, freq="D")
    return pd.DataFrame(
        {
            "grain": "pickup_point",
            "date": [d for d in days for _ in ("A", "B")],
            "pickup_point": ["A", "B"] * len(days),
            "forecast_xgboost": [100.0, 50.0, 120.0, 60.0, 90.0, 55.0],
        }
    )


def _clf_predictions(variant: str = "global") -> pd.DataFrame:
    days = pd.date_range("2026-09-01", periods=3, freq="D")
    rows = []
    for d in days:
        rows.append((d, "Cat1", 2, "High", 0.1, 0.2, 0.7))
        rows.append((d, "Cat2", 0, "Low", 0.8, 0.1, 0.1))
    return pd.DataFrame(
        rows,
        columns=["date", "main_category", "predicted_class_id", "predicted_class",
                 "p_Low", "p_Medium", "p_High"],
    ).assign(grain="main_category", variant=variant)


def _daily_sales() -> pd.DataFrame:
    days = pd.date_range("2026-08-10", periods=30, freq="D")
    rows = []
    for d in days:
        rows.append((d, "A", "ean1", 10, "Cat1"))
        rows.append((d, "A", "ean2", 5, "Cat2"))
        rows.append((d, "B", "ean1", 4, "Cat1"))
    return pd.DataFrame(rows, columns=["date", "pickup_point", "ean_code", "units_sold", "main_category"])


class ExtractionTests(unittest.TestCase):
    def test_extract_pp_forecasts(self):
        value = {"models": {"pickup_point": {"predictions": _pp_predictions()}}}
        out = od.extract_pp_forecasts(value)
        self.assertEqual(len(out), 6)
        self.assertIn("forecast_xgboost", out.columns)

    def test_extract_pp_forecasts_missing_raises(self):
        with self.assertRaises(ValueError):
            od.extract_pp_forecasts({"models": {}})

    def test_extract_category_classes_both_variants(self):
        value = {"grains": {"main_category": {
            "global": {"predictions": _clf_predictions("global")},
            "per_series": {"predictions": _clf_predictions("per_series")},
        }}}
        out = od.extract_category_classes(value)
        self.assertEqual(set(out), {"global", "per_series"})

    def test_recent_mix_shares_sum_to_one(self):
        mix = od.recent_pp_category_mix(_daily_sales(), window_days=28)
        shares = mix.groupby("pickup_point")["share"].sum()
        for s in shares:
            self.assertAlmostEqual(s, 1.0, places=6)


class BuilderTests(unittest.TestCase):
    def test_allocation_table_splits_forecast_by_share(self):
        pp = od.extract_pp_forecasts({"models": {"pickup_point": {"predictions": _pp_predictions()}}})
        mix = od.recent_pp_category_mix(_daily_sales(), window_days=28)
        alloc = od.build_pickup_point_allocation(pp, mix)
        self.assertEqual(len(alloc), 2)
        top = alloc.iloc[0]
        self.assertEqual(top["pickup_point"], "A")
        self.assertAlmostEqual(top["forecast_units_next_day"], 100.0)
        # A's mix: Cat1 10/15 = 2/3, Cat2 1/3 -> expected units 66.7 / 33.3.
        self.assertIn("Cat1 (67% -> 67 u)", top["top_categories"])

    def test_category_outlook_sorted_by_class_then_units(self):
        clf = _clf_predictions()
        mix = od.recent_pp_category_mix(_daily_sales(), window_days=28)
        out = od.build_category_outlook(clf, mix, ["Low", "Medium", "High"])
        self.assertEqual(list(out["main_category"]), ["Cat1", "Cat2"])
        self.assertEqual(out.iloc[0]["predicted_class_next_day"], "High")
        self.assertAlmostEqual(out.iloc[0]["p_class"], 0.7)

    def test_render_html_embeds_plotly_once_and_contains_sections(self):
        pp = od.extract_pp_forecasts({"models": {"pickup_point": {"predictions": _pp_predictions()}}})
        clf = _clf_predictions()
        html = od.render_dashboard_html(
            kpis=[("K", "1", "")],
            figures=[("fig", od._total_daily_forecast_fig(pp)),
                     ("fig2", od._class_share_fig(clf, ["Low", "Medium", "High"], "global"))],
            tables=[("tbl", pd.DataFrame({"a": [1]}))],
            alerts=["watch out"],
            meta_line="meta",
        )
        # The plotly.js library banner is embedded exactly once (first figure only).
        self.assertEqual(html.count("plotly.js v"), 1)
        self.assertEqual(html.count("Plotly.newPlot"), 2)
        self.assertIn("watch out", html)
        self.assertIn("Demand outlook", html)


class AssetTests(unittest.TestCase):
    def test_asset_writes_html_and_pointer(self):
        infer_forecast = {"models": {"pickup_point": {
            "predictions": _pp_predictions(),
            "period": "2026-09-01_to_2026-09-03",
        }}}
        infer_clf = {"grains": {"main_category": {
            "global": {"predictions": _clf_predictions("global")},
            "per_series": {"predictions": _clf_predictions("per_series")},
        }}}
        prep = {"daily_sales": _daily_sales()}

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with patch.object(settings.paths, "sales_forecasting_output_dir", base / "ws3"), \
                 patch.object(settings.paths, "model_storage_dir", base / "models"), \
                 patch.object(settings.forecasting, "per_run_output_dirs", False):
                (base / "models").mkdir(parents=True)
                context = build_asset_context()
                out = od.demand_outlook_dashboard(
                    context, infer_forecast, infer_clf, prep
                ).value
            stable = base / "ws3" / "demand_outlook_dashboard.html"
            pointer = base / "ws3" / "demand_outlook_dashboard_latest.json"
            self.assertTrue(stable.exists())
            self.assertTrue(pointer.exists())
            html = stable.read_text(encoding="utf-8")
            self.assertIn("pickup point", html)
            self.assertIn("Cat1", html)
            summary = json.loads(pointer.read_text(encoding="utf-8"))
            self.assertEqual(summary["horizon_days"], 3)
            self.assertIn("Forecast units next day", summary["kpis"])
            self.assertEqual(out["period"], "2026-09-01 to 2026-09-03")


if __name__ == "__main__":
    unittest.main()
