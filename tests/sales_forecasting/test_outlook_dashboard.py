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
from project_app import demand_outlook_view as view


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
    def test_timeline_has_spaced_markers_and_no_cell_text(self):
        figure = view.timeline_figure(_clf_predictions(), "main_category", ["Low", "Medium", "High"])
        self.assertEqual(len(figure.data), 3)
        self.assertTrue(all(trace.mode == "markers" for trace in figure.data))
        self.assertTrue(all(trace.marker.size == 20 for trace in figure.data))
        self.assertGreaterEqual(figure.layout.height, 250)
        self.assertEqual(figure.layout.xaxis.side, "bottom")

    def test_pickup_point_timeline_uses_numeric_order(self):
        points = _clf_predictions().rename(columns={"main_category": "pickup_point"})
        points["pickup_point"] = points["pickup_point"].map({"Cat1": "Pickup point 10", "Cat2": "Pickup point 2"})
        figure = view.timeline_figure(points, "pickup_point", ["Low", "Medium", "High"])
        self.assertEqual(list(figure.layout.yaxis.categoryarray), ["Pickup point 10", "Pickup point 2"])

    def test_map_uses_selected_date_and_reports_missing_locations(self):
        points = _clf_predictions().rename(columns={"main_category": "pickup_point"})
        points.loc[(points["date"] == pd.Timestamp("2026-09-02")) & (points["pickup_point"] == "Cat1"), "predicted_class"] = "Low"
        figure, missing = view.pickup_map_figure(
            points, ["Low", "Medium", "High"], {"Cat1": (50.85, 4.35)}, pd.Timestamp("2026-09-02")
        )
        self.assertEqual(missing, ["Cat2"])
        self.assertEqual(list(figure.data[0].text), ["Cat1"])
        self.assertEqual(list(figure.data[0].lat), [50.85])
        self.assertEqual(len(figure.data[2].lat), 0)
        self.assertEqual(figure.data[0].marker.size, 20)

    def test_map_handles_no_coordinates(self):
        points = _clf_predictions().rename(columns={"main_category": "pickup_point"})
        figure, missing = view.pickup_map_figure(points, ["Low", "Medium", "High"], {}, pd.Timestamp("2026-09-01"))
        self.assertEqual(missing, ["Cat1", "Cat2"])
        self.assertEqual(figure.layout.map.center.lat, 50.85)

    def test_map_resolves_coordinates_from_raw_id_to_label(self):
        points = _clf_predictions().rename(columns={"main_category": "pickup_point"})
        with patch.object(settings.forecasting, "pickup_point_labels", {"raw-id": "Cat1"}), \
             patch.object(settings.forecasting, "pickup_point_location_names", {"raw-id": "Example, Street 1"}):
            figure, missing = view.pickup_map_figure(
                points, ["Low", "Medium", "High"], {"raw-id": (50.85, 4.35)}, pd.Timestamp("2026-09-01")
            )
        self.assertEqual(missing, ["Cat2"])
        self.assertEqual(list(figure.data[2].text), ["Cat1"])
        self.assertEqual(list(figure.data[2].hovertext), ["Example, Street 1"])

    def test_next_day_table_includes_every_probability_and_category(self):
        table = view.next_day_table(_clf_predictions(), "main_category", ["Low", "Medium", "High"])
        self.assertEqual(list(table["main_category"]), ["Cat1", "Cat2"])
        self.assertEqual(list(table.columns[-3:]), ["p_Low", "p_Medium", "p_High"])
        self.assertEqual(table.iloc[0]["p_High"], 0.7)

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
        }, "pickup_point": {
            "global": {"predictions": _clf_predictions("global").rename(columns={"main_category": "pickup_point"})},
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
                snapshot, frames = view.load_snapshot(base / "ws3")
                pd.testing.assert_frame_equal(frames["categories"], _clf_predictions("global"))
                expected_points = _clf_predictions("global").rename(columns={"main_category": "pickup_point"})
                expected_points["pickup_point"] = expected_points["pickup_point"].map(od._pp_label)
                pd.testing.assert_frame_equal(frames["pickup_points"], expected_points)
                pd.testing.assert_frame_equal(frames["regression"], _pp_predictions()[["date", "pickup_point", "forecast_xgboost"]])
                pd.testing.assert_frame_equal(frames["mix"], od.recent_pp_category_mix(_daily_sales()).reset_index(drop=True))
                self.assertEqual(set(frames), {"categories", "pickup_points", "mix", "regression"})
                self.assertEqual(snapshot["category_variant"], "global")
                self.assertEqual(snapshot["pickup_point_variant"], "global")
                from streamlit.testing.v1 import AppTest
                page = Path(__file__).resolve().parents[2] / "src" / "project_app" / "pages" / "3_Daily_Sales_Forecasting.py"
                app = AppTest.from_file(str(page)).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertTrue(any("Simulated locations" in warning.value for warning in app.warning))
                # Next-day table is an HTML table with the class as a colored capital word and progress bars.
                table_md = next(md.value for md in app.markdown if "Predicted class" in md.value)
                self.assertIn("70%", table_md)
                self.assertIn(">HIGH<", table_md.upper())
                self.assertIn("border-radius:4px", table_md)  # progress bars are back
                legend_md = next(md.value for md in app.markdown if "font-weight:700" in md.value and "Predicted class" not in md.value)
                for name in ("LOW", "NORMAL", "HIGH", "VERY HIGH"):
                    self.assertIn(name, legend_md.upper())
                self.assertNotIn("(", legend_md)  # color hints stripped from class names
                map_date = next(sb for sb in app.selectbox if sb.label == "Forecast date")
                self.assertIn("Confidence (top1", next(md.value for md in app.markdown if "Predicted class" in md.value))
                self.assertTrue(any("Needs attention next day" in md.value for md in app.markdown))
                map_date.set_value(pd.Timestamp("2026-09-02")).run(timeout=30)
                self.assertFalse(app.exception)
                map_date = next(sb for sb in app.selectbox if sb.label == "Forecast date")
                self.assertEqual(pd.Timestamp(map_date.value), pd.Timestamp("2026-09-02"))
                self.assertEqual(len(app.checkbox), 4)
                self.assertTrue(all(cb.value for cb in app.checkbox))
                app.checkbox[0].set_value(False).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertFalse(app.checkbox[0].value)
                self.assertTrue(app.checkbox[1].value)
                app.button[0].click().run(timeout=30)
                self.assertTrue(all(cb.value for cb in app.checkbox))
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

    def test_legacy_pointer_is_not_treated_as_a_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            pointer = Path(tmp) / "demand_outlook_dashboard_latest.json"
            pointer.write_text('{}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "predates snapshots"):
                view.load_snapshot(Path(tmp))


if __name__ == "__main__":
    unittest.main()
