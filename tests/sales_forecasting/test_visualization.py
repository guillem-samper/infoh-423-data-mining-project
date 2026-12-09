"""Tests for the holdout visualization (one figure per model, actual vs predicted)."""

import unittest

import pandas as pd

from dagster_data_mining.defs.sales_forecasting.visualization import (
    build_model_figures,
    build_test_predictions_figure,
)


def _predictions(
    days: int = 14,
    series: tuple = ("A", "B", "C"),
    dims: tuple = ("pickup_point",),
) -> pd.DataFrame:
    dates = pd.date_range("2025-02-01", periods=days, freq="D")
    rows = []
    for s in series:
        for i, d in enumerate(dates):
            row = {"date": d, dims[0]: s, "actual": float(i % 5 + 1)}
            if len(dims) > 1:
                row[dims[1]] = "cat1" if s in ("A", "B") else "cat2"
            row["lag_7"] = row["actual"] + 1.0
            row["rolling_mean_28"] = row["actual"] + 0.5
            row["xgboost"] = row["actual"] * 1.1 - 0.2
            rows.append(row)
    return pd.DataFrame(rows)


class SingleModelFigureTests(unittest.TestCase):
    def test_one_model_only_actual_vs_predicted(self):
        preds = _predictions()
        fig = build_test_predictions_figure(
            preds, "pickup_point", ["pickup_point"], model="xgboost"
        )
        names = [t.name for t in fig.data]
        # every panel draws exactly actual + predicted(xgboost); no baselines
        self.assertEqual(set(names), {"actual", "predicted (xgboost)"})
        self.assertNotIn("predicted (lag_7)", names)
        self.assertNotIn("predicted (rolling_mean_28)", names)

    def test_title_names_model_grain_and_dates(self):
        preds = _predictions()
        fig = build_test_predictions_figure(
            preds, "pickup_point", ["pickup_point"], model="xgboost"
        )
        title = fig.layout.title.text
        self.assertIn("pickup_point", title)
        self.assertIn("model: xgboost", title)
        self.assertIn("2025-02-01", title)
        self.assertIn("2025-02-14", title)
        # x axis date format
        self.assertEqual(fig.layout.xaxis.tickformat, "%Y-%m-%d")

    def test_panels_are_all_series_plus_top_series(self):
        preds = _predictions(series=("A", "B", "C", "D", "E"))
        fig = build_test_predictions_figure(
            preds, "pickup_point", ["pickup_point"], model="xgboost", max_panels=3
        )
        # 1 ALL panel + 3 series panels = 4 panels -> 8 traces
        self.assertEqual(len(fig.data), 2 * 4)
        annotations = [a.text for a in fig.layout.annotations]
        self.assertTrue(any("ALL series" in a for a in annotations))
        self.assertEqual(sum(1 for a in annotations if "ALL series" not in a), 3)
        self.assertIn("3 of 5 series", fig.layout.title.text)

    def test_multi_dimension_grain_series_labels(self):
        preds = _predictions(dims=("pickup_point", "main_category"))
        fig = build_test_predictions_figure(
            preds,
            "pickup_point_main_category",
            ["pickup_point", "main_category"],
            model="xgboost",
        )
        annotations = " ".join(a.text for a in fig.layout.annotations)
        self.assertIn("A | cat1", annotations)
        self.assertIn("C | cat2", annotations)

    def test_missing_model_column_raises(self):
        preds = _predictions()
        with self.assertRaises(ValueError) as ctx:
            build_test_predictions_figure(preds, "g", ["pickup_point"], model="nope")
        self.assertIn("nope", str(ctx.exception))

    def test_missing_actual_raises(self):
        preds = _predictions().drop(columns=["actual"])
        with self.assertRaises(ValueError):
            build_test_predictions_figure(preds, "g", ["pickup_point"], model="xgboost")


class BuildModelFiguresTests(unittest.TestCase):
    def test_default_charts_xgboost_not_baselines(self):
        preds = _predictions()
        figs = build_model_figures(preds, "g", ["pickup_point"])
        labels = [label for label, _ in figs]
        self.assertEqual(labels, ["xgboost"])

    def test_explicit_models_included_when_present(self):
        preds = _predictions()
        figs = build_model_figures(
            preds, "g", ["pickup_point"], models=["lag_7", "xgboost", "missing_col"]
        )
        self.assertEqual([label for label, _ in figs], ["lag_7", "xgboost"])

    def test_point_only_frame(self):
        preds = _predictions()
        figs = build_model_figures(preds, "g", ["pickup_point"])
        self.assertEqual([label for label, _ in figs], ["xgboost"])


if __name__ == "__main__":
    unittest.main()


class FeatureImportanceFigureTests(unittest.TestCase):
    def _fitted(self, n: int = 120, with_cat: bool = True):
        import numpy as np
        from xgboost import XGBRegressor

        rng = np.random.default_rng(0)
        X = pd.DataFrame(
            {
                "lag_1": rng.normal(5, 2, n).clip(0),
                "rolling_mean_7": rng.normal(4, 1, n).clip(0),
                "day_of_week": rng.integers(0, 7, n).astype(float),
            }
        )
        if with_cat:
            X["pickup_point"] = pd.Categorical(rng.choice(["A", "B", "C"], n))
        y = X["lag_1"] * 2 + X["day_of_week"] + rng.normal(0, 0.1, n)
        model = XGBRegressor(
            n_estimators=10, max_depth=3, enable_categorical=True, random_state=0
        )
        model.fit(X, y)
        return model, X

    def test_two_panels_importance_bar_plus_beeswarm(self):
        from dagster_data_mining.defs.sales_forecasting.visualization import (
            build_feature_importance_figure,
        )

        model, X = self._fitted()
        fig = build_feature_importance_figure(
            model, X, "pickup_point", "xgboost", top_n=3, sample_rows=100
        )
        bars = [t for t in fig.data if t.type == "bar"]
        scatters = [t for t in fig.data if t.type == "scatter"]
        self.assertEqual(len(bars), 1)
        self.assertEqual(len(scatters), 3)  # one beeswarm trace per shown feature
        self.assertEqual(len(bars[0].y), 3)
        # bar order = importance desc (reversed for display): lag_1 should be top
        self.assertEqual(bars[0].y[-1], "lag_1")
        title = fig.layout.title.text
        self.assertIn("pickup_point", title)
        self.assertIn("xgboost", title)
        self.assertIn("TreeSHAP", title)
        # beeswarm: each dot colored by feature value, x = contribution (signed)
        self.assertTrue(all(len(s.x) == 100 for s in scatters))
        self.assertIn("contribution", fig.layout.xaxis2.title.text)  # beeswarm x-axis

    def test_sample_rows_caps_contribution_rows(self):
        from dagster_data_mining.defs.sales_forecasting.visualization import (
            build_feature_importance_figure,
        )

        model, X = self._fitted(n=200)
        fig = build_feature_importance_figure(
            model, X, "g", "xgboost", top_n=4, sample_rows=30
        )
        scatters = [t for t in fig.data if t.type == "scatter"]
        self.assertTrue(all(len(s.x) == 30 for s in scatters))
        self.assertIn("30 sampled rows", fig.layout.title.text)

    def test_non_xgboost_model_raises(self):
        from dagster_data_mining.defs.sales_forecasting.visualization import (
            build_feature_importance_figure,
        )

        with self.assertRaises(TypeError):
            build_feature_importance_figure(
                object(), pd.DataFrame({"a": [1.0]}), "g", "m"
            )
