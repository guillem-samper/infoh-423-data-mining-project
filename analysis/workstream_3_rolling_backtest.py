"""Expanding-window backtest for Workstream 3 forecast models.

Run after the main analysis has written its daily sales table:

    uv run --extra forecasting python -m analysis.workstream_3_rolling_backtest

The script evaluates non-overlapping chronological test windows for pickup
point totals and pickup-point/category forecasts. It does not use Dagster.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.workstream_3_sales_forecasting import (
    DEFAULT_OUTPUT,
    MAX_PANEL_ROWS,
    XGBRegressor,
    _metric_values,
    _new_xgboost_model,
    _xgboost_features,
    add_time_features,
    build_daily_panel,
)


LOGGER = logging.getLogger("workstream_3_rolling_backtest")
DEFAULT_DAILY_SALES = DEFAULT_OUTPUT / "daily_sales_by_pickup_product.parquet"


def _evaluate_fold(
    featured: pd.DataFrame,
    dimensions: list[str],
    *,
    grain: str,
    fold: str,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    require_xgboost: bool,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    train = featured.loc[featured["date"] < test_start].copy()
    test = featured.loc[
        featured["date"].between(test_start, test_end, inclusive="both")
    ].copy()
    if train.empty or test.empty:
        raise ValueError(f"{grain} {fold} has an empty train or test partition.")

    predictions = test[
        ["date", *dimensions, "units_sold", "lag_7", "rolling_mean_28"]
    ].rename(
        columns={
            "units_sold": "actual",
            "lag_7": "lag_7",
            "rolling_mean_28": "rolling_mean_28",
        }
    )
    if XGBRegressor is not None:
        train_x, test_x = _xgboost_features(train, test, dimensions)
        model = _new_xgboost_model()
        model.fit(train_x, train["units_sold"].to_numpy(dtype="float64"))
        predictions["xgboost"] = np.maximum(0, model.predict(test_x))
    elif require_xgboost:
        _new_xgboost_model()

    metric_rows: list[dict[str, Any]] = []
    methods = [
        column
        for column in ("lag_7", "rolling_mean_28", "xgboost")
        if column in predictions.columns
    ]
    for method in methods:
        metric_rows.append(
            {
                "grain": grain,
                "fold": fold,
                "test_start": test_start.date().isoformat(),
                "test_end": test_end.date().isoformat(),
                "pickup_point": "ALL",
                "model": method,
                **_metric_values(
                    predictions["actual"], predictions[method].clip(lower=0)
                ),
            }
        )
        for pickup_point, group in predictions.groupby(
            "pickup_point", observed=True, dropna=False
        ):
            metric_rows.append(
                {
                    "grain": grain,
                    "fold": fold,
                    "test_start": test_start.date().isoformat(),
                    "test_end": test_end.date().isoformat(),
                    "pickup_point": str(pickup_point),
                    "model": method,
                    **_metric_values(group["actual"], group[method].clip(lower=0)),
                }
            )

    predictions.insert(0, "fold", fold)
    predictions.insert(0, "grain", grain)
    return predictions, metric_rows


def run_rolling_backtest(
    daily_sales: pd.DataFrame,
    output_dir: Path,
    *,
    folds: int = 3,
    holdout_days: int = 56,
    max_panel_rows: int = MAX_PANEL_ROWS,
    require_xgboost: bool = False,
) -> pd.DataFrame:
    if folds < 2:
        raise ValueError("Use at least two chronological folds.")
    if holdout_days < 1:
        raise ValueError("holdout_days must be positive.")
    if daily_sales.empty:
        raise ValueError("Daily sales data is empty.")

    end_of_data = pd.to_datetime(daily_sales["date"]).max().floor("D")
    total_holdout_days = folds * holdout_days
    earliest_test_start = end_of_data - pd.Timedelta(days=total_holdout_days - 1)
    if earliest_test_start - daily_sales["date"].min() < pd.Timedelta(days=28):
        raise ValueError(
            "Not enough pre-test history for the requested number of folds "
            "and holdout length."
        )

    scopes: list[tuple[str, list[str]]] = [("pickup_point", ["pickup_point"])]
    if "main_category" in daily_sales.columns:
        scopes.append(("pickup_point_category", ["pickup_point", "main_category"]))

    all_predictions: list[pd.DataFrame] = []
    all_metrics: list[dict[str, Any]] = []
    for fold_number in range(folds):
        test_start = earliest_test_start + pd.Timedelta(days=fold_number * holdout_days)
        test_end = test_start + pd.Timedelta(days=holdout_days - 1)
        fold = f"fold_{fold_number + 1}"
        history = daily_sales.loc[daily_sales["date"] <= test_end]

        for grain, dimensions in scopes:
            daily = history.groupby(
                ["date", *dimensions],
                as_index=False,
                observed=True,
                dropna=False,
            ).agg(units_sold=("units_sold", "sum"))
            panel = build_daily_panel(
                daily,
                dimensions,
                max_rows=max_panel_rows,
                end_date=test_end,
            )
            featured = add_time_features(panel, dimensions)
            predictions, metrics = _evaluate_fold(
                featured,
                dimensions,
                grain=grain,
                fold=fold,
                test_start=test_start,
                test_end=test_end,
                require_xgboost=require_xgboost,
            )
            all_predictions.append(predictions)
            all_metrics.extend(metrics)

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_frame = pd.concat(all_predictions, ignore_index=True)
    metrics_frame = pd.DataFrame(all_metrics)
    predictions_frame.to_parquet(
        output_dir / "rolling_test_predictions.parquet", index=False
    )
    metrics_frame.to_csv(output_dir / "rolling_backtest_metrics.csv", index=False)
    return metrics_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-sales", type=Path, default=DEFAULT_DAILY_SALES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--holdout-days", type=int, default=56)
    parser.add_argument("--max-panel-rows", type=int, default=MAX_PANEL_ROWS)
    parser.add_argument("--require-xgboost", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    daily_sales = pd.read_parquet(args.daily_sales)
    metrics = run_rolling_backtest(
        daily_sales,
        args.output,
        folds=args.folds,
        holdout_days=args.holdout_days,
        max_panel_rows=args.max_panel_rows,
        require_xgboost=args.require_xgboost,
    )
    overall = metrics.loc[metrics["pickup_point"].eq("ALL")]
    print(
        overall[
            ["grain", "fold", "test_start", "test_end", "model", "mae", "wape", "bias"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
