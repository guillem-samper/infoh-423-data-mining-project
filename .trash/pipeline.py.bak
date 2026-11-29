"""Daily sales forecasting as a thin-slice pipeline.

PIPELINE LAYOUT — how to read this file
---------------------------------------
Functions whose docstring starts with "PIPELINE STAGE" are the pipeline's
stages; each is the natural unit for the future Dagster migration, where it
becomes an asset body and the file I/O at the intake/output stages moves
into Dagster IO managers:

    STAGE 1  load_inputs         paths       -> (orders, reference)
    STAGE 2  prepare_lines       orders      -> (lines, audit)
    STAGE 3  build_daily_sales   lines       -> daily_sales
    STAGE 4  evaluate_all_grains daily_sales -> GrainResults
    STAGE 5  build_audit + write_outputs     results -> audit + files

Stages 2-4 are pure: pandas objects in, pandas objects out, no filesystem
and no global state. `run_forecast_pipeline` is the orchestrator and only
sequences the stages.
"""

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from plotly.graph_objects import Figure

from dagster_data_mining.defs.sales_forecasting.data_preparation import (
    PanelSizeLimitError,
    aggregate_daily_sales,
    build_daily_panel,
    make_discount_summary,
    prepare_order_lines,
)
from dagster_data_mining.defs.sales_forecasting.data_summaries import (
    write_snapshot_summaries,
)
from dagster_data_mining.defs.sales_forecasting.feature_engineering import (
    add_time_features,
)
from dagster_data_mining.defs.sales_forecasting.model import evaluate_grain
from dagster_data_mining.defs.sales_forecasting.visualization import (
    build_test_predictions_figure,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

CONCEPT_LOOKBACK_DAYS = settings.forecasting.concept_lookback_days
# Copy: resolve_grains filters against it; never mutate the settings object.
FORECAST_GRAINS = list(settings.forecasting.forecast_grains)


# ---------------------------------------------------------------------------
# PIPELINE STAGE 1 — intake
# Gets its own function (rather than living inline in run_forecast_pipeline)
# so it can become a standalone Dagster asset later; only this stage touches
# input files.
# ---------------------------------------------------------------------------


def load_inputs(
    orders_path: Path, reference_path: Path | None
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load raw orders and the optional product reference table."""
    orders = pd.read_parquet(orders_path)
    reference = (
        pd.read_parquet(reference_path)
        if reference_path is not None and reference_path.exists()
        else None
    )
    return orders, reference


# ---------------------------------------------------------------------------
# PIPELINE STAGE 2 — validation
# Pure: DataFrame in, DataFrame + audit dict out. Fails fast on empty input.
# ---------------------------------------------------------------------------


def prepare_lines(
    orders: pd.DataFrame,
    *,
    date_column: str | None = None,
    pickup_column: str | None = None,
    product_column: str | None = None,
    quantity_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize raw orders into canonical, valid order lines with audit counts."""
    lines, audit = prepare_order_lines(
        orders,
        date_column=date_column,
        pickup_column=pickup_column,
        product_column=product_column,
        quantity_column=quantity_column,
    )
    if lines.empty:
        raise ValueError("No valid order lines remain after validation.")
    return lines, audit


# ---------------------------------------------------------------------------
# PIPELINE STAGE 3 — daily aggregation
# Pure: DataFrame in, DataFrame out. Future Dagster asset: daily_sales.
# ---------------------------------------------------------------------------


def build_daily_sales(
    lines: pd.DataFrame, reference: pd.DataFrame | None
) -> pd.DataFrame:
    """Aggregate validated order lines to daily sales per pickup point/product."""
    return aggregate_daily_sales(lines, reference)


# ---------------------------------------------------------------------------
# PIPELINE STAGE 4 — per-grain evaluation
# Pure: takes daily_sales plus the run configuration, returns everything the
# report stage needs. Future Dagster asset: one asset per grain, or this whole
# function as a single dynamic-partition asset.
# ---------------------------------------------------------------------------


def evaluate_all_grains(
    daily_sales: pd.DataFrame,
    scopes: list[tuple[str, list[str]]],
    *,
    holdout_days: int,
    max_panel_rows: int,
) -> tuple[
    list[pd.DataFrame],
    list[pd.DataFrame],
    list[dict[str, Any]],
    list[tuple[str, Figure]],
    list[dict[str, str]],
]:
    """Run the forecast recipe once per grain.

    Returns (all_predictions, all_forecasts, all_metrics, all_figures,
    skipped_levels). Each entry of ``all_figures`` is the grain label paired
    with its Plotly chart of holdout (test-set) predictions, built only from
    the leakage-free predictions ``evaluate_grain`` returns. A grain whose
    dense panel would exceed `max_panel_rows` is skipped and the reason is
    recorded in `skipped_levels` instead of failing the run.
    """
    all_predictions: list[pd.DataFrame] = []
    all_forecasts: list[pd.DataFrame] = []
    all_metrics: list[dict[str, Any]] = []
    all_figures: list[tuple[str, Figure]] = []
    skipped_levels: list[dict[str, str]] = []
    logger.info(
        "Evaluating %d grains: %s",
        len(scopes),
        ", ".join(grain for grain, _ in scopes),
    )
    for grain, dimensions in scopes:
        logger.info("[%s] Grain start (dimensions: %s)", grain, ", ".join(dimensions))
        level_sales = daily_sales
        if grain == "pickup_point_product_concept":
            # Concept = station x concept, which multiplies out into many series,
            # each needing one row per day once the panel is densified. Trimming
            # to recent history keeps that grid within the row budget below.
            recent_cutoff = daily_sales["date"].max() - pd.Timedelta(
                days=CONCEPT_LOOKBACK_DAYS - 1
            )
            level_sales = daily_sales.loc[daily_sales["date"] >= recent_cutoff]

        # Sum the finer dimensions away: at this grain, one series is one
        # combination of the dimension columns holding total units sold per day,
        # regardless of how many products or order lines produced those units.
        daily = level_sales.groupby(
            ["date", *dimensions],
            as_index=False,
            observed=True,
            dropna=False,
        ).agg(units_sold=("units_sold", "sum"))
        try:
            # A dense panel (one row per series per day, gaps filled with 0) can
            # explode in size at fine grains. If it would, skip this grain and
            # record why instead of letting one level kill the whole run; other
            # grains still produce results.
            panel = build_daily_panel(daily, dimensions, max_rows=max_panel_rows)
        except PanelSizeLimitError as exc:
            # Skip only this grain and keep the reason in the final run summary.
            logger.warning(
                "[%s] Panel size limit exceeded; skipping this grain: %s",
                grain,
                exc,
            )
            skipped_levels.append({"grain": grain, "reason": str(exc)})
            continue
        logger.info(
            "[%s] Daily panel: %d rows across %d series",
            grain,
            len(panel),
            len(panel.drop_duplicates(dimensions)),
        )
        # Tag every output row with its grain so that when results from all
        # levels are stacked into one table below, they can still be told apart.
        logger.debug("[%s] Adding time features", grain)
        featured = add_time_features(panel, dimensions)
        predictions, forecasts, metrics = evaluate_grain(
            featured,
            dimensions,
            grain,
            holdout_days=holdout_days,
        )
        predictions.insert(0, "grain", grain)
        forecasts.insert(0, "grain", grain)
        all_predictions.append(predictions)
        all_forecasts.append(forecasts)
        all_metrics.extend(metrics)
        # One chart per taxonomy level: holdout predictions of every trained
        # model (lag_7, rolling_mean_28, xgboost), final model emphasized.
        all_figures.append(
            (grain, build_test_predictions_figure(predictions, grain, dimensions))
        )

    return all_predictions, all_forecasts, all_metrics, all_figures, skipped_levels


# ---------------------------------------------------------------------------
# HELPER — which granularities to forecast
# Pure configuration logic; not an asset candidate. Used by the orchestrator.
# ---------------------------------------------------------------------------


def resolve_grains(
    daily_sales: pd.DataFrame,
    include_products: bool,
    forecast_grains: list[str] | None = None,
) -> list[tuple[str, list[str]]]:
    """List the granularities to forecast as (label, series-identifying columns).

    The label is only a tag for the output files; the columns define what
    makes one time series distinct at that level. Taxonomy grains appear only
    when the reference join provided those columns; the product grain is
    opt-in because thousands of EANs x days of history make a huge dense panel.

    ``forecast_grains`` (from config.toml) selects which of the available
    grains run, so model parameters can be tuned one taxonomy at a time.
    ``pickup_point`` always runs: it is the base grain every other level is
    derived from.
    """
    requested = FORECAST_GRAINS if forecast_grains is None else forecast_grains

    candidates: list[tuple[str, list[str]]] = []
    if "main_category" in daily_sales.columns:
        candidates.append(
            ("pickup_point_main_category", ["pickup_point", "main_category"])
        )
    if "product_concept" in daily_sales.columns:
        candidates.append(
            ("pickup_point_product_concept", ["pickup_point", "product_concept"])
        )
    if include_products:
        candidates.append(("pickup_point_ean_code", ["pickup_point", "ean_code"]))

    # A configured grain whose columns are absent is deselected for this run
    # with a warning, never silently: a missing grain must look like config,
    # not like a failure.
    available_labels = [label for label, _ in candidates]
    for label in requested:
        if label != "pickup_point" and label not in available_labels:
            logger.warning(
                "Grain %s is in forecast_grains but its columns are unavailable; "
                "forecasts for it are skipped this run.",
                label,
            )
    deselected = [label for label, _ in candidates if label not in requested]
    if deselected:
        logger.info("Deselected by forecast_grains config: %s", deselected)

    scopes: list[tuple[str, list[str]]] = [("pickup_point", ["pickup_point"])]
    scopes.extend(candidate for candidate in candidates if candidate[0] in requested)
    return scopes


# ---------------------------------------------------------------------------
# PIPELINE STAGE 5a — audit summary
# Pure: merges preparation counts with run-outcome keys. Future Dagster asset.
# ---------------------------------------------------------------------------


def build_audit(
    base_audit: dict[str, int],
    lines: pd.DataFrame,
    scopes: list[tuple[str, list[str]]],
    skipped_levels: list[dict[str, str]],
) -> dict[str, Any]:
    """Record which requested levels ran and which were skipped."""
    audit = dict(base_audit)
    skipped_grains = {item["grain"] for item in skipped_levels}
    audit.update(
        {
            "first_order_date": lines["date"].min().date().isoformat(),
            "last_order_date": lines["date"].max().date().isoformat(),
            "forecast_levels": [
                grain for grain, _ in scopes if grain not in skipped_grains
            ],
            "skipped_forecast_levels": skipped_levels,
            "concept_history_window_days": (
                CONCEPT_LOOKBACK_DAYS
                if "pickup_point_product_concept" in [grain for grain, _ in scopes]
                else None
            ),
        }
    )
    return audit


# ---------------------------------------------------------------------------
# PIPELINE STAGE 5b — outputs
# This is the pipeline's only output-side file I/O. When migrating to Dagster,
# everything in here moves into IO managers; the stage function then only
# hands over the DataFrames.
# ---------------------------------------------------------------------------


def _test_prediction_figure_path(output_dir: Path, grain: str) -> Path:
    """Resolve one grain's test-prediction chart under the configured figures dir.

    The subdirectory comes from ``forecasting.figures_dir`` in config.toml,
    relative to the run's ``output_dir`` (an absolute figures_dir replaces
    the output directory entirely).
    """
    return (
        output_dir / settings.forecasting.figures_dir / f"test_predictions_{grain}.html"
    )


def write_outputs(
    output_dir: Path,
    all_predictions: list[pd.DataFrame],
    all_forecasts: list[pd.DataFrame],
    all_metrics: list[dict[str, Any]],
    audit: dict[str, Any],
    figures: list[tuple[str, Figure]] | None = None,
) -> None:
    """Write the run's tables, charts, and audit summary.

    Stacks every grain's results into one table per output type: row-level
    holdout predictions, next-day forecasts, and the score table. The `grain`
    column added inside the loop is what keeps the levels distinguishable.
    Each (grain, figure) pair in ``figures`` is written as a self-contained
    HTML chart under the configured ``forecasting.figures_dir`` showing that
    level's test-set predictions.
    """
    predictions_frame = pd.concat(all_predictions, ignore_index=True)
    forecasts_frame = pd.concat(all_forecasts, ignore_index=True)
    metrics_frame = pd.DataFrame(all_metrics)
    predictions_frame.to_parquet(output_dir / "test_predictions.parquet", index=False)
    forecasts_frame.to_parquet(output_dir / "next_day_forecasts.parquet", index=False)
    metrics_frame.to_csv(output_dir / "forecast_metrics.csv", index=False)
    logger.debug("Wrote test_predictions.parquet (%d rows)", len(predictions_frame))
    logger.debug("Wrote next_day_forecasts.parquet (%d rows)", len(forecasts_frame))
    logger.debug("Wrote forecast_metrics.csv (%d rows)", len(metrics_frame))
    if figures:
        for grain, figure in figures:
            figure_path = _test_prediction_figure_path(output_dir, grain)
            figure_path.parent.mkdir(parents=True, exist_ok=True)
            figure.write_html(figure_path, include_plotlyjs="cdn")
            logger.debug("Wrote %s", figure_path)
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as file:
        json.dump(audit, file, indent=2)


def run_forecast_pipeline(
    orders_path: Path,
    reference_path: Path | None,
    snapshots_path: Path | None,
    output_dir: Path | None = None,
    *,
    date_column: str | None = None,
    pickup_column: str | None = None,
    product_column: str | None = None,
    quantity_column: str | None = None,
    holdout_days: int = settings.forecasting.holdout_days,
    include_products: bool = False,
    max_panel_rows: int = settings.forecasting.max_rows_panel,
    product_top_path: Path | None = None,
) -> dict[str, Any]:
    """Run validation, aggregation, temporal evaluation, and output writing.

    Reads customer orders and optional reference/snapshot inputs, evaluates
    each available forecast level, and writes sales, metrics, predictions,
    next-day forecasts, descriptive summaries, and an audit summary to
    ``output_dir``. Forecast levels that exceed the panel size limit are
    skipped and recorded in the run summary.

    Args:
        orders_path (Path): Parquet file containing customer-order lines.
        reference_path (Path | None): Optional product taxonomy Parquet file.
        snapshots_path (Path | None): Optional product inventory snapshots.
        output_dir (Path | None, optional): Directory for generated tables,
            summaries, and prediction charts. None resolves the configured
            ``paths.sales_forecasting_output_dir``. Defaults to None.
        date_column (str | None, optional): Order-date column override.
            Defaults to None.
        pickup_column (str | None, optional): Pickup-point column override.
            Defaults to None.
        product_column (str | None, optional): Product/EAN column override.
            Defaults to None.
        quantity_column (str | None, optional): Quantity column override.
            Defaults to None.
        holdout_days (int, optional): Maximum holdout duration. Defaults to the
            configured ``forecasting.holdout_days``.
        include_products (bool, optional): Whether to evaluate pickup-point/EAN
            series. This can create a large panel. Defaults to False.
        max_panel_rows (int, optional): Maximum dense panel size per level.
            Defaults to the configured ``forecasting.max_rows_panel``.
        product_top_path (Path | None, optional): Optional product-top Parquet
            input for the top-status summary. Defaults to None.

    Raises:
        ValueError: If required input columns are missing or no valid order
            lines remain.
        RuntimeError: If no forecast levels can be evaluated.

    Returns:
        dict[str, Any]: Audit information including row counts, date range,
        forecast levels, and skipped levels.
    """
    if output_dir is None:
        output_dir = settings.paths.sales_forecasting_output_dir
    # STAGE 1 — intake: read the raw files; only stage touching input paths.
    orders, reference = load_inputs(orders_path, reference_path)
    logger.info("Loaded %d order rows from %s", len(orders), orders_path.name)

    # STAGE 2 — validation: canonical valid order lines plus audit counts;
    # fails fast when nothing survives.
    lines, audit = prepare_lines(
        orders,
        date_column=date_column,
        pickup_column=pickup_column,
        product_column=product_column,
        quantity_column=quantity_column,
    )
    logger.info(
        "Valid order lines: %d of %d (%d removed)",
        audit["valid_rows"],
        audit["input_rows"],
        audit["removed_rows"],
    )

    # STAGE 3 — aggregation: one row per day / pickup point / product.
    daily_sales = build_daily_sales(lines, reference)
    logger.info("Daily sales: %d rows", len(daily_sales))

    # Report-side work artifacts: descriptive side analyses, not model features.
    output_dir.mkdir(parents=True, exist_ok=True)
    daily_sales.to_parquet(
        output_dir / "daily_sales_by_pickup_product.parquet", index=False
    )
    make_discount_summary(lines).to_csv(
        output_dir / "discount_summary.csv", index=False
    )
    if snapshots_path is not None and snapshots_path.exists():
        write_snapshot_summaries(snapshots_path, output_dir, product_top_path)

    # STAGE 4 — evaluation: same forecast recipe at every requested grain.
    scopes = resolve_grains(daily_sales, include_products)
    (
        all_predictions,
        all_forecasts,
        all_metrics,
        all_figures,
        skipped_levels,
    ) = evaluate_all_grains(
        daily_sales,
        scopes,
        holdout_days=holdout_days,
        max_panel_rows=max_panel_rows,
    )
    if not all_predictions:
        raise RuntimeError("No forecast levels fit within the daily panel row limit.")

    # STAGE 5 — merge audit keys, then write every output file.
    audit = build_audit(audit, lines, scopes, skipped_levels)
    audit["test_prediction_figures"] = [
        str(_test_prediction_figure_path(output_dir, grain)) for grain, _ in all_figures
    ]
    write_outputs(
        output_dir,
        all_predictions,
        all_forecasts,
        all_metrics,
        audit,
        figures=all_figures,
    )

    logger.info("Saved workstream 3 outputs to %s", output_dir)
    return audit


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    output_dir = settings.paths.sales_forecasting_debug_output_dir
    # The pipeline's exists() check handles an absent file.
    product_top_path = settings.paths.product_top_path

    audit = run_forecast_pipeline(
        orders_path=settings.paths.customer_path,
        reference_path=settings.paths.product_reference_path,
        snapshots_path=settings.paths.snapshot_path,
        output_dir=output_dir,
        include_products=False,
    )

    logger.info("Debug run finished; audit summary:")
    for key, value in audit.items():
        print(f"{key:<35}{value}")
