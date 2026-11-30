"""Dagster assets for the daily sales-forecasting pipeline."""

import pandas as pd
from dagster import AssetOut, Output, asset, multi_asset

from dagster_data_mining.defs.sales_forecasting.pipeline import (
    build_audit,
    build_daily_sales,
    evaluate_all_grains,
    prepare_lines,
    resolve_grains,
    write_outputs,
)
from dagster_data_mining.load_config import settings


@multi_asset(
    outs={
        "forecast_order_lines": AssetOut(),
        "forecast_order_audit": AssetOut(),
    }
)
def prepare_forecast_orders(raw_customers: pd.DataFrame):
    """Validate order lines and expose both the usable rows and audit counts."""
    lines, audit = prepare_lines(raw_customers)
    yield Output(
        lines,
        output_name="forecast_order_lines",
        metadata=audit,
    )
    yield Output(
        pd.DataFrame([audit]),
        output_name="forecast_order_audit",
    )


@asset
def forecast_daily_sales(
    forecast_order_lines: pd.DataFrame,
    raw_product_reference: pd.DataFrame,
) -> Output[pd.DataFrame]:
    """Aggregate validated orders to daily pickup-point/product sales."""
    daily_sales = build_daily_sales(forecast_order_lines, raw_product_reference)
    return Output(
        daily_sales,
        metadata={
            "row_count": len(daily_sales),
            "pickup_points": int(daily_sales["pickup_point"].nunique()),
            "products": int(daily_sales["ean_code"].nunique()),
        },
    )


@multi_asset(
    outs={
        "next_day_forecasts": AssetOut(),
        "forecast_metrics": AssetOut(),
        "forecast_test_predictions": AssetOut(),
    }
)
def evaluate_sales_forecasts(
    forecast_daily_sales: pd.DataFrame,
    forecast_order_lines: pd.DataFrame,
    forecast_order_audit: pd.DataFrame,
):
    """Evaluate configured forecast grains and publish their result tables."""
    scopes = resolve_grains(forecast_daily_sales, include_products=False)
    (
        all_predictions,
        all_forecasts,
        all_metrics,
        all_figures,
        skipped_levels,
    ) = evaluate_all_grains(
        forecast_daily_sales,
        scopes,
        holdout_days=settings.forecasting.holdout_days,
        max_panel_rows=settings.forecasting.max_rows_panel,
    )
    if not all_predictions or not all_forecasts:
        raise RuntimeError(
            "No forecast levels produced results; check the audit and "
            "skipped_forecast_levels."
        )

    base_audit = {
        name: int(value)
        for name, value in forecast_order_audit.iloc[0].items()
    }
    audit = build_audit(
        base_audit,
        forecast_order_lines,
        scopes,
        skipped_levels,
    )

    output_dir = settings.paths.sales_forecasting_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    forecast_daily_sales.to_parquet(
        output_dir / "daily_sales_by_pickup_product.parquet",
        index=False,
    )
    write_outputs(
        output_dir,
        all_predictions,
        all_forecasts,
        all_metrics,
        audit,
        figures=all_figures,
    )

    predictions = pd.concat(all_predictions, ignore_index=True)
    forecasts = pd.concat(all_forecasts, ignore_index=True)
    metrics = pd.DataFrame(all_metrics)
    yield Output(
        forecasts,
        output_name="next_day_forecasts",
        metadata={
            "row_count": len(forecasts),
            "output_path": str(output_dir / "next_day_forecasts.parquet"),
        },
    )
    yield Output(
        metrics,
        output_name="forecast_metrics",
        metadata={
            "row_count": len(metrics),
            "output_path": str(output_dir / "forecast_metrics.csv"),
        },
    )
    yield Output(
        predictions,
        output_name="forecast_test_predictions",
        metadata={
            "row_count": len(predictions),
            "output_path": str(output_dir / "test_predictions.parquet"),
        },
    )
