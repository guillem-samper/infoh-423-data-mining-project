"""Dagster assets for the daily sales-forecasting pipeline.

Each asset mirrors one stage of ``pipeline.run_forecast_pipeline`` and takes
its inputs from the data-quality assets (``clean_customers``,
``clean_product_reference``, ``clean_product_snapshots``), so the forecasting
branch never reads raw files directly.

Asset graph:

    clean_customers ─────────────────────► forecast_order_lines ──┐
    clean_product_reference ─► forecast_daily_sales ─────────────┼─► forecast_evaluation ─► forecast_run_outputs
    clean_product_snapshots ──────────────────────────────────────┘         ▲
                                                              forecast_daily_sales ──┘

Transformations that could live in the data-quality step (order-line
validation, daily aggregation) stay here on purpose so the changes remain
visible in this branch.
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dagster import AssetExecutionContext, Output, asset

from dagster_data_mining.defs.sales_forecasting.data_preparation import (
    PanelSizeLimitError,
    aggregate_daily_sales,
    build_daily_panel,
    build_daily_supply_features,
    build_pickup_point_daily_features,
    make_discount_summary,
    prepare_order_lines,
)
from dagster_data_mining.defs.sales_forecasting.hyperparameter_search import (
    search_grain,
)
from dagster_data_mining.defs.sales_forecasting.data_summaries import (
    make_snapshot_sellthrough_summary,
    make_top_status_summary,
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
FORECAST_GRAINS = list(settings.forecasting.forecast_grains)


def _resolve_run_folder(context: AssetExecutionContext) -> tuple[str, str]:
    """Resolve (folder_name, run_timestamp) for this run — exactly once per run.

    All assets in the same Dagster run share ``run_id``. The first asset to
    run atomically creates a tiny cache file keyed by run_id recording the
    folder name and timestamp; every other asset in the run reads the same
    file, so they all write into the SAME timestamped folder no matter what
    the wall clock says. Returns (folder_name, iso_timestamp).
    """
    base = settings.paths.sales_forecasting_output_dir
    cache_dir = base / ".run_folders"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{context.run_id}.json"

    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data["folder"], data["run_timestamp"]

    # First writer wins: create the cache file exclusively so concurrent
    # assets in the same run cannot each pick a different timestamp.
    ts = datetime.now(timezone.utc)
    folder = f"{ts.strftime('%Y-%m-%d_%H-%M-%S')}_{context.run_id[:8]}"
    payload = json.dumps({"folder": folder, "run_timestamp": ts.isoformat(timespec="seconds")})
    try:
        fd = os.open(cache_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
    except FileExistsError:
        # Another asset in this run created it first — use theirs.
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data["folder"], data["run_timestamp"]
    return folder, ts.isoformat(timespec="seconds")


def _run_stamp(context: AssetExecutionContext) -> dict[str, str]:
    """Capture the run timestamp and run ID, consistent across the whole run."""
    _, run_timestamp = _resolve_run_folder(context)
    return {"run_timestamp": run_timestamp, "run_id": context.run_id}


def _output_dir(context: AssetExecutionContext) -> Path:
    """Resolve the output directory for this run.

    When ``forecasting.per_run_output_dirs`` is true, every Dagster run gets
    exactly one timestamped subdirectory::

        <base>/runs/<YYYY-MM-DD_HH-MM-SS>_<run_id[:8]>/

    All assets in the run write there (the folder name is resolved once per
    run via a run_id-keyed cache file, so concurrent assets cannot scatter
    into different folders). A ``_run_info.json`` inside records the full
    details; ``latest_run.json`` at the base level points to the newest run.
    """
    base = settings.paths.sales_forecasting_output_dir
    stamp = _run_stamp(context)
    if settings.forecasting.per_run_output_dirs:
        folder, _ = _resolve_run_folder(context)
        run_dir = base / "runs" / folder
    else:
        run_dir = base
    run_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "run_id": stamp["run_id"],
        "run_timestamp": stamp["run_timestamp"],
        "quick_mode": settings.forecasting.quick_mode,
        "forecast_mode": settings.forecasting.forecast_mode,
        "quantiles": settings.forecasting.quantiles,
        "output_dir": str(run_dir),
    }
    with (run_dir / "_run_info.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)
    # Pointer at the base level so you can always find the latest run.
    with (base / "latest_run.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)
    return run_dir


def _save_parquet(
    df: pd.DataFrame,
    file_name: str,
    context: AssetExecutionContext,
    stamp: dict[str, str] | None = None,
) -> None:
    output_path = _output_dir(context) / file_name
    if stamp is None:
        stamp = _run_stamp(context)
    if "run_timestamp" not in df.columns:
        df = df.copy()
        df["run_timestamp"] = stamp["run_timestamp"]
        df["run_id"] = stamp["run_id"]
    df.to_parquet(output_path, index=False)
    logger.info("Saved %s (%d rows)", output_path, len(df))


def _save_csv(
    df: pd.DataFrame,
    file_name: str,
    context: AssetExecutionContext,
    stamp: dict[str, str] | None = None,
) -> None:
    output_path = _output_dir(context) / file_name
    if stamp is None:
        stamp = _run_stamp(context)
    if "run_timestamp" not in df.columns:
        df = df.copy()
        df["run_timestamp"] = stamp["run_timestamp"]
        df["run_id"] = stamp["run_id"]
    df.to_csv(output_path, index=False)
    logger.info("Saved %s (%d rows)", output_path, len(df))


@asset(group_name="sales_forecasting")
def forecast_order_lines(
    context: AssetExecutionContext,
    clean_customers: dict[str, Any],
) -> Output[pd.DataFrame]:
    """Validate cleaned customer orders into canonical forecast order lines.

    Re-applies the forecasting-branch validation rules on top of
    ``clean_customers`` (idempotent) and produces the audit counts.

    Args:
        clean_customers (dict): Output of the ``clean_customers`` asset ({"data", "issues"})
            data-quality asset.

    Returns:
        Output[pd.DataFrame]: Valid order lines plus audit metadata.
    """
    context.log.info("Preparing forecast order lines from %d rows", len(clean_customers["data"]))
    lines, audit = prepare_order_lines(clean_customers["data"])
    if lines.empty:
        raise ValueError("No valid order lines remain after validation.")

    context.log.info(
        "Valid order lines: %d of %d (%d removed)",
        audit["valid_rows"],
        audit["input_rows"],
        audit["removed_rows"],
    )
    _save_parquet(lines, "forecast_order_lines.parquet", context)

    return Output(
        value=lines,
        metadata={
            "input_rows": audit["input_rows"],
            "valid_rows": audit["valid_rows"],
            "removed_rows": audit["removed_rows"],
            "missing_or_invalid_date": audit["missing_or_invalid_date"],
            "nonpositive_or_invalid_quantity": audit[
                "nonpositive_or_invalid_quantity"
            ],
        },
    )


@asset(group_name="sales_forecasting")
def forecast_daily_sales(
    context: AssetExecutionContext,
    forecast_order_lines: pd.DataFrame,
    clean_product_reference: dict[str, Any],
) -> Output[dict[str, pd.DataFrame]]:
    """Aggregate validated order lines to daily sales per pickup point/product.

    Enriches with product taxonomy (concept, main category) from the cleaned
    product reference so downstream grains can group by taxonomy. Also
    computes pickup-point x date business features (orders, baskets,
    discounts, expiry urgency) for the model.

    Args:
        forecast_order_lines (pd.DataFrame): Output of ``forecast_order_lines``.
        clean_product_reference (dict): Output of the
            ``clean_product_reference`` data-quality asset.

    Returns:
        Output[dict]: {"daily_sales": ..., "pp_daily_features": ...}.
    """
    context.log.info("Building daily sales from %d order lines", len(forecast_order_lines))
    daily_sales = aggregate_daily_sales(forecast_order_lines, clean_product_reference["data"])
    pp_features = build_pickup_point_daily_features(forecast_order_lines)
    context.log.info(
        "Daily sales: %d rows | pickup-point daily features: %d rows",
        len(daily_sales),
        len(pp_features),
    )

    stamp = _run_stamp(context)
    _save_parquet(daily_sales, "daily_sales_by_pickup_product.parquet", context, stamp=stamp)
    _save_parquet(pp_features, "pickup_point_daily_features.parquet", context, stamp=stamp)
    _save_csv(make_discount_summary(forecast_order_lines), "discount_summary.csv", context, stamp=stamp)

    return Output(
        value={"daily_sales": daily_sales, "pp_daily_features": pp_features},
        metadata={
            "daily_sales_rows": int(len(daily_sales)),
            "pickup_points": int(daily_sales["pickup_point"].nunique()),
            "date_min": str(daily_sales["date"].min().date()),
            "date_max": str(daily_sales["date"].max().date()),
            "has_main_category": "main_category" in daily_sales.columns,
            "has_product_concept": "product_concept" in daily_sales.columns,
            "pp_feature_rows": int(len(pp_features)),
        },
    )


@asset(group_name="sales_forecasting")
def forecast_daily_supply_features(
    context: AssetExecutionContext,
    clean_product_snapshots: dict[str, Any],
) -> Output[pd.DataFrame]:
    """Compute day-level supply/availability features from cleaned snapshots.

    Captures the overall supply environment per day (total stock on sale,
    stockout rate, sell-through, mean shelf discount) which is merged into
    every grain's forecast panel on ``date``.

    Args:
        clean_product_snapshots (dict): Output of the
            ``clean_product_snapshots`` data-quality asset.

    Returns:
        Output[pd.DataFrame]: One row per date with supply feature columns.
    """
    features = build_daily_supply_features(clean_product_snapshots["data"])
    context.log.info("Daily supply features: %d days", len(features))
    _save_parquet(features, "daily_supply_features.parquet", context)
    return Output(
        value=features,
        metadata={
            "days": int(len(features)),
            "date_min": str(features["date"].min().date()),
            "date_max": str(features["date"].max().date()),
        },
    )


@asset(group_name="sales_forecasting")
def forecast_evaluation(
    context: AssetExecutionContext,
    forecast_daily_sales: dict[str, pd.DataFrame],
    forecast_daily_supply_features: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Run the forecast recipe once per configured grain.

    Evaluates each grain in ``forecast_grains`` (temporal holdout + XGBoost
    with early stopping + quantiles), collecting predictions, next-day
    forecasts, metrics, and audit reports. Grains whose dense panel would
    exceed the row limit are skipped and recorded. Business-context features
    (orders, discounts, expiry urgency) are merged into each grain's panel.

    Args:
        forecast_daily_sales (dict): Output of ``forecast_daily_sales`` with
            keys ``daily_sales`` and ``pp_daily_features``.

    Returns:
        Output[dict]: Evaluation results (predictions, forecasts, metrics,
        audits, skipped levels, figures, scopes).
    """
    daily_sales = forecast_daily_sales["daily_sales"]
    pp_features = forecast_daily_sales["pp_daily_features"]
    supply_features = forecast_daily_supply_features
    run_stamp = _run_stamp(context)
    context.log.info("Run timestamp: %s (run_id: %s)", run_stamp["run_timestamp"], run_stamp["run_id"])
    if settings.forecasting.quick_mode:
        context.log.warning(
            "QUICK MODE ON: n_estimators=%d, no early stopping, no quantiles. "
            "Sanity check only!",
            settings.forecasting.quick_n_estimators,
        )
    context.log.info(
        "Forecast mode: %s (quantiles: %s)",
        settings.forecasting.forecast_mode,
        settings.forecasting.quantiles,
    )
    scopes = _resolve_scopes(daily_sales)
    context.log.info("Evaluating %d grains: %s", len(scopes), [g for g, _ in scopes])

    all_predictions: list[pd.DataFrame] = []
    all_forecasts: list[pd.DataFrame] = []
    all_metrics: list[dict[str, Any]] = []
    all_figures: list[tuple[str, Any]] = []
    all_audits: list[dict[str, Any]] = []
    skipped_levels: list[dict[str, str]] = []

    for grain, dimensions in scopes:
        context.log.info("[%s] Grain start (dimensions: %s)", grain, dimensions)
        level_sales = daily_sales
        if grain == "pickup_point_product_concept":
            recent_cutoff = daily_sales["date"].max() - pd.Timedelta(
                days=CONCEPT_LOOKBACK_DAYS - 1
            )
            level_sales = daily_sales.loc[daily_sales["date"] >= recent_cutoff]

        daily = level_sales.groupby(
            ["date", *dimensions],
            as_index=False,
            observed=True,
            dropna=False,
        ).agg(units_sold=("units_sold", "sum"))

        try:
            panel = build_daily_panel(
                daily, dimensions, max_rows=settings.forecasting.max_rows_panel
            )
        except PanelSizeLimitError as exc:
            context.log.warning("[%s] Panel size limit exceeded; skipping: %s", grain, exc)
            skipped_levels.append({"grain": grain, "reason": str(exc)})
            continue

        context.log.info(
            "[%s] Daily panel: %d rows across %d series",
            grain,
            len(panel),
            len(panel.drop_duplicates(dimensions)),
        )
        # Merge pickup-point-level business features (orders, discounts,
        # expiry urgency, ...) into the panel on date + pickup_point.
        if "pickup_point" in dimensions:
            panel = panel.merge(pp_features, on=["date", "pickup_point"], how="left")
        # Merge day-level supply features (from snapshots) on date.
        if supply_features is not None:
            panel = panel.merge(supply_features, on="date", how="left")
        featured = add_time_features(panel, dimensions)
        predictions, forecasts, metrics, audit_report = evaluate_grain(
            featured,
            dimensions,
            grain,
            holdout_days=settings.forecasting.holdout_days,
        )
        predictions.insert(0, "grain", grain)
        forecasts.insert(0, "grain", grain)
        all_predictions.append(predictions)
        all_forecasts.append(forecasts)
        all_metrics.extend(metrics)
        all_audits.append(audit_report)
        all_figures.append(
            (grain, build_test_predictions_figure(predictions, grain, dimensions))
        )

    if not all_predictions:
        raise RuntimeError("No forecast levels fit within the daily panel row limit.")

    result = {
        "predictions": pd.concat(all_predictions, ignore_index=True),
        "forecasts": pd.concat(all_forecasts, ignore_index=True),
        "metrics": pd.DataFrame(all_metrics),
        "figures": all_figures,
        "audits": all_audits,
        "skipped_levels": skipped_levels,
        "scopes": scopes,
        "run_timestamp": run_stamp["run_timestamp"],
        "run_id": run_stamp["run_id"],
    }

    audit_passed = sum(1 for a in all_audits if a["passed"])
    return Output(
        value=result,
        metadata={
            "grains_evaluated": int(len(all_predictions)),
            "grains_skipped": int(len(skipped_levels)),
            "prediction_rows": int(len(result["predictions"])),
            "forecast_rows": int(len(result["forecasts"])),
            "metric_rows": int(len(result["metrics"])),
            "audit_passed": audit_passed,
            "audit_total": len(all_audits),
            "quantiles": settings.forecasting.quantiles,
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
    )


@asset(group_name="sales_forecasting")
def forecast_run_outputs(
    context: AssetExecutionContext,
    forecast_evaluation: dict[str, Any],
    forecast_daily_sales: dict[str, pd.DataFrame],
    clean_product_snapshots: dict[str, Any],
) -> Output[dict[str, Any]]:
    """Write the run's output tables, charts, summaries, and audit JSON.

    Stacks all grain results into single tables, writes the per-grain Plotly
    charts, snapshot sell-through summaries, and the run summary JSON to the
    configured output directory.

    Args:
        forecast_evaluation (dict): Output of ``forecast_evaluation``.
        forecast_daily_sales (dict): Output of ``forecast_daily_sales`` with
            ``daily_sales`` (for date-range audit keys).
        clean_product_snapshots (dict): Output of the
            ``clean_product_snapshots`` data-quality asset, used for the
            descriptive sell-through summary.

    Returns:
        Output[dict]: The run audit summary.
    """
    output_dir = _output_dir(context)
    eval_result = forecast_evaluation
    daily_sales = forecast_daily_sales["daily_sales"]
    run_timestamp = eval_result["run_timestamp"]
    run_id = eval_result["run_id"]

    predictions_frame = eval_result["predictions"].copy()
    forecasts_frame = eval_result["forecasts"].copy()
    metrics_frame = eval_result["metrics"].copy()
    figures = eval_result["figures"]
    audits = eval_result["audits"]
    skipped_levels = eval_result["skipped_levels"]
    scopes = eval_result["scopes"]

    # Stamp every saved table with the run timestamp + run ID so outputs are
    # attributable to a specific execution when comparing runs over time.
    for frame in (predictions_frame, forecasts_frame, metrics_frame):
        frame["run_timestamp"] = run_timestamp
        frame["run_id"] = run_id

    predictions_frame.to_parquet(output_dir / "test_predictions.parquet", index=False)
    forecasts_frame.to_parquet(output_dir / "next_day_forecasts.parquet", index=False)
    metrics_frame.to_csv(output_dir / "forecast_metrics.csv", index=False)
    context.log.info(
        "Wrote predictions (%d rows), forecasts (%d rows), metrics (%d rows) at %s",
        len(predictions_frame),
        len(forecasts_frame),
        len(metrics_frame),
        run_timestamp,
    )

    figure_paths: list[str] = []
    figures_dir = output_dir / settings.forecasting.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    for grain, figure in figures:
        figure_path = figures_dir / f"test_predictions_{grain}.html"
        figure.write_html(figure_path, include_plotlyjs="cdn")
        figure_paths.append(str(figure_path))
        context.log.info("[%s] Wrote figure %s", grain, figure_path)

    # Descriptive snapshot summaries (side analysis, not model features).
    stamp = {"run_timestamp": run_timestamp, "run_id": run_id}
    _save_csv(
        make_snapshot_sellthrough_summary(clean_product_snapshots["data"]),
        "availability_discount_summary.csv",
        context,
        stamp=stamp,
    )
    product_top_path = settings.paths.product_top_path
    if product_top_path is not None and Path(product_top_path).exists():
        product_top = pd.read_parquet(product_top_path)
        _save_csv(
            make_top_status_summary(clean_product_snapshots, product_top),
            "top_status_summary.csv",
            context,
            stamp=stamp,
        )

    skipped_grains = {item["grain"] for item in skipped_levels}
    audit: dict[str, Any] = {
        "run_timestamp": run_timestamp,
        "run_id": run_id,
        "first_order_date": str(daily_sales["date"].min().date()),
        "last_order_date": str(daily_sales["date"].max().date()),
        "forecast_levels": [g for g, _ in scopes if g not in skipped_grains],
        "skipped_forecast_levels": skipped_levels,
        "concept_history_window_days": (
            CONCEPT_LOOKBACK_DAYS
            if "pickup_point_product_concept" in [g for g, _ in scopes]
            else None
        ),
        "test_prediction_figures": figure_paths,
        "output_dir": str(output_dir),
        "quantiles": settings.forecasting.quantiles,
        "audit": {
            "all_passed": all(a["passed"] for a in audits),
            "per_grain": audits,
        },
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as file:
        json.dump(audit, file, indent=2, default=str)
    context.log.info("Saved sales-forecasting outputs to %s", output_dir)

    return Output(
        value=audit,
        metadata={
            "output_dir": str(output_dir),
            "forecast_levels": len(audit["forecast_levels"]),
            "skipped_levels": len(skipped_levels),
            "figures_written": len(figure_paths),
            "audit_all_passed": audit["audit"]["all_passed"],
            "quantiles": settings.forecasting.quantiles,
            "run_timestamp": run_timestamp,
            "run_id": run_id,
        },
    )


def _resolve_scopes(
    daily_sales: pd.DataFrame,
) -> list[tuple[str, list[str]]]:
    """List the granularities to forecast as (label, dimensions).

    Mirrors ``pipeline.resolve_grains`` without the product-grain flag:
    ``pickup_point`` always runs; taxonomy grains appear only when the
    reference join provided those columns.
    """
    candidates: list[tuple[str, list[str]]] = []
    if "main_category" in daily_sales.columns:
        candidates.append(
            ("pickup_point_main_category", ["pickup_point", "main_category"])
        )
    if "product_concept" in daily_sales.columns:
        candidates.append(
            ("pickup_point_product_concept", ["pickup_point", "product_concept"])
        )

    available_labels = [label for label, _ in candidates]
    for label in FORECAST_GRAINS:
        if label != "pickup_point" and label not in available_labels:
            logger.warning(
                "Grain %s is in forecast_grains but its columns are unavailable; "
                "skipped this run.",
                label,
            )
    deselected = [label for label, _ in candidates if label not in FORECAST_GRAINS]
    if deselected:
        logger.info("Deselected by forecast_grains config: %s", deselected)

    scopes: list[tuple[str, list[str]]] = [("pickup_point", ["pickup_point"])]
    scopes.extend(c for c in candidates if c[0] in FORECAST_GRAINS)
    return scopes


@asset(group_name="sales_forecasting")
def forecast_hyperparameter_search(
    context: AssetExecutionContext,
    forecast_daily_sales: dict[str, pd.DataFrame],
    forecast_daily_supply_features: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Run the overnight hyperparameter search over XGBoost parameters.

    Controlled entirely by ``[hyperparameter_search]`` in config.toml. For
    each configured (grain, mode, quantile) the search builds the panel,
    creates expanding-window temporal folds, and evaluates every parameter
    combination (grid or random) with early stopping. Results are saved as
    ``hyperparameter_search_results.csv`` and best params as
    ``best_hyperparameters.json`` in the output dir.

    Set ``hyperparameter_search.enabled = true`` in config.toml and
    materialize this asset to run the search.

    Args:
        forecast_daily_sales (dict): Output of ``forecast_daily_sales``.
        forecast_daily_supply_features (pd.DataFrame): Output of
            ``forecast_daily_supply_features``.

    Returns:
        Output[dict]: {"trials": DataFrame, "best_params": dict}.
    """
    hps = settings.hyperparameter_search
    if not hps.enabled:
        context.log.info(
            "Hyperparameter search is disabled (hyperparameter_search.enabled = false). "
            "Set it to true in config.toml to run."
        )
        return Output(
            value={"trials": pd.DataFrame(), "best_params": {}},
            metadata={"enabled": False, "reason": "disabled in config"},
        )

    daily_sales = forecast_daily_sales["daily_sales"]
    pp_features = forecast_daily_sales["pp_daily_features"]
    supply = forecast_daily_supply_features
    run_stamp = _run_stamp(context)

    n_combos = 1
    for v in hps.params.values():
        n_combos *= len(v)
    if hps.search_type == "grid":
        n_eval_combos = n_combos
    else:
        n_eval_combos = min(hps.n_trials, n_combos)
    n_targets = len(hps.modes) + (len(hps.quantile_levels) if "quantile" in hps.modes else 0)
    if "point" not in hps.modes:
        n_targets = len(hps.quantile_levels)
    est_fits = n_eval_combos * n_targets * len(hps.grains) * hps.cv_splits
    context.log.info(
        "HPO start: %s search (%d of %d combos), scoring=%s, %d folds, grains=%s, modes=%s, quantiles=%s | "
        "estimated model fits = %d combos x %d targets x %d grains x %d folds = %d",
        hps.search_type,
        n_eval_combos,
        n_combos,
        hps.scoring,
        hps.cv_splits,
        hps.grains,
        hps.modes,
        hps.quantile_levels,
        n_eval_combos,
        n_targets,
        len(hps.grains),
        hps.cv_splits,
        est_fits,
    )
    if est_fits > 5000:
        context.log.warning(
            "Estimated %d model fits — this will run for many hours. "
            "Consider search_type='random' with a smaller n_trials.",
            est_fits,
        )

    # Resolve scopes for the configured grains.
    all_scopes = _resolve_scopes(daily_sales)
    scopes = [(g, d) for g, d in all_scopes if g in hps.grains]
    if not scopes:
        scopes = all_scopes
        context.log.warning("No configured grains matched; using all: %s", [g for g, _ in scopes])

    # Per-run output dir doubles as the live progress dir: every trial is
    # appended to trials_partial.csv as it completes, so partial results are
    # on disk even if the run is interrupted.
    progress_dir = _output_dir(context)
    all_trials: list[dict[str, Any]] = []
    all_best: dict[str, dict[str, Any]] = {}
    for grain, dimensions in scopes:
        context.log.info("=== HPO grain: %s ===", grain)
        trials, best = search_grain(
            daily_sales, pp_features, supply, grain, dimensions,
            progress_dir=progress_dir,
        )
        for row in trials:
            row["run_timestamp"] = run_stamp["run_timestamp"]
            row["run_id"] = run_stamp["run_id"]
        all_trials.extend(trials)
        for key, params in best.items():
            all_best[f"{grain}|{key}"] = params

    trials_df = pd.DataFrame(all_trials)
    output_dir = _output_dir(context)
    results_path = output_dir / "hyperparameter_search_results.csv"
    best_path = output_dir / "best_hyperparameters.json"
    trials_df.to_csv(results_path, index=False)
    with best_path.open("w", encoding="utf-8") as f:
        json.dump(all_best, f, indent=2, default=str)
    context.log.info(
        "HPO done: %d trials, results -> %s, best params -> %s",
        len(trials_df),
        results_path,
        best_path,
    )

    return Output(
        value={"trials": trials_df, "best_params": all_best},
        metadata={
            "enabled": True,
            "trials": int(len(trials_df)),
            "grains_searched": len(scopes),
            "best_params_file": str(best_path),
            "results_file": str(results_path),
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
    )
