"""Dagster assets for the daily sales-forecasting pipeline.

Each asset mirrors one stage of ``pipeline.run_forecast_pipeline`` and takes
its inputs from the data-quality assets (``prep_customers``,
``prep_product_reference``, ``prep_product_snapshots``), so the forecasting
branch never reads raw files directly.

Asset graph:

    prep_customers ─────────────────────► prep_order_lines ──┐
    prep_product_reference ─► prep_daily_sales ─────────────┼─► train_forecast ─► report_forecast_run
    prep_product_snapshots ──────────────────────────────────────┘         ▲
                                                              prep_daily_sales ──┘

Transformations that could live in the data-quality step (order-line
validation, daily aggregation) stay here on purpose so the changes remain
visible in this branch.
"""

import importlib.metadata
import json
import logging
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dagster import AssetExecutionContext, Output, asset

from dagster_data_mining.defs.sales_forecasting.data_preparation import (
    PanelSizeLimitError,
    aggregate_daily_sales,
    build_daily_supply_features,
    build_main_category_static_features,
    build_pickup_order_daily_features,
    build_pickup_point_static_features,
    build_pickup_point_daily_features,
    make_discount_summary,
    prepare_grain_features,
    prepare_order_lines,
)
from dagster_data_mining.defs.sales_forecasting.hyperparameter_search import (
    _write_json_atomic,
    find_auto_resume_trials,
    find_resume_trials,
    format_duration,
    hpo_config_fingerprint,
    load_resume_rows,
    search_grain,
)
from dagster_data_mining.defs.sales_forecasting.data_summaries import (
    make_snapshot_sellthrough_summary,
    make_top_status_summary,
)
from dagster_data_mining.defs.sales_forecasting.model import (
    MODEL_FEATURES,
    compute_temporal_cutoff,
    evaluate_grain,
    iter_final_model_views,
)
from dagster_data_mining.defs.sales_forecasting.model_store import save_model_version
from dagster_data_mining.defs.sales_forecasting.mpl_viz import (
    mpl_feature_importance_figure,
    mpl_series_prediction_figure,
    mpl_test_predictions_figure,
    mpl_wape_figure,
)
from dagster_data_mining.defs.sales_forecasting.visualization import (
    build_feature_importance_figure,
    build_model_figures,
    build_test_predictions_figure,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

CONCEPT_LOOKBACK_DAYS = settings.forecasting.concept_lookback_days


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
    payload = json.dumps(
        {"folder": folder, "run_timestamp": ts.isoformat(timespec="seconds")}
    )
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


def _figure_stem(*parts: str) -> str:
    """Sanitize a figure file stem: snake_case, no path separators."""
    return "__".join(
        p.replace("/", "_").replace(" ", "_").replace("|", "_") for p in parts
    )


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


@asset(name="prep_order_lines", group_name="sales_forecasting")
def forecast_order_lines(
    context: AssetExecutionContext,
    prep_customers: dict[str, Any],
) -> Output[pd.DataFrame]:
    """Validate cleaned customer orders into canonical forecast order lines.

    Re-applies the forecasting-branch validation rules on top of
    ``prep_customers`` (idempotent) and produces the audit counts.

    Args:
        prep_customers (dict): Output of the ``prep_customers`` asset ({"data", "issues"})
            data-quality asset.

    Returns:
        Output[pd.DataFrame]: Valid order lines plus audit metadata.
    """
    context.log.info(
        "Preparing forecast order lines from %d rows", len(prep_customers["data"])
    )
    lines, audit = prepare_order_lines(prep_customers["data"])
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
            "nonpositive_or_invalid_quantity": audit["nonpositive_or_invalid_quantity"],
        },
    )


@asset(name="prep_daily_sales", group_name="sales_forecasting")
def forecast_daily_sales(
    context: AssetExecutionContext,
    prep_order_lines: pd.DataFrame,
    prep_product_reference: dict[str, Any],
    prep_pickup_orders: dict[str, Any],
) -> Output[dict[str, pd.DataFrame]]:
    """Aggregate validated order lines to daily sales per pickup point/product.

    Enriches with product taxonomy (concept, main category) from the cleaned
    product reference so downstream grains can group by taxonomy. Also
    computes pickup-point x date business features (orders, baskets,
    discounts, expiry urgency) for the model, plus the po_* features from
    the separate pickup-orders stream (``prep_pickup_orders``).

    Args:
        prep_order_lines (pd.DataFrame): Output of ``prep_order_lines``.
        prep_product_reference (dict): Output of the
            ``prep_product_reference`` data-quality asset.
        prep_pickup_orders (dict): Output of the ``prep_pickup_orders``
            data-quality asset.

    Returns:
        Output[dict]: {"daily_sales": ..., "pp_daily_features": ...,
        "po_daily_features": ..., "category_static_features": ...}.
    """
    context.log.info("Building daily sales from %d order lines", len(prep_order_lines))
    daily_sales = aggregate_daily_sales(
        prep_order_lines, prep_product_reference["data"]
    )
    pp_features = build_pickup_point_daily_features(prep_order_lines)
    po_features = build_pickup_order_daily_features(prep_pickup_orders["data"])
    category_static = build_main_category_static_features(
        prep_product_reference["data"]
    )
    context.log.info(
        "Daily sales: %d rows | pickup-point daily features: %d rows | "
        "pickup-order daily features: %d rows | category static features: %d rows",
        len(daily_sales),
        len(pp_features),
        len(po_features),
        len(category_static),
    )

    stamp = _run_stamp(context)
    _save_parquet(
        daily_sales, "daily_sales_by_pickup_product.parquet", context, stamp=stamp
    )
    _save_parquet(
        pp_features, "pickup_point_daily_features.parquet", context, stamp=stamp
    )
    _save_parquet(
        po_features, "pickup_order_daily_features.parquet", context, stamp=stamp
    )
    _save_parquet(
        category_static, "main_category_static_features.parquet", context, stamp=stamp
    )
    _save_csv(
        make_discount_summary(prep_order_lines),
        "discount_summary.csv",
        context,
        stamp=stamp,
    )

    return Output(
        value={
            "daily_sales": daily_sales,
            "pp_daily_features": pp_features,
            "po_daily_features": po_features,
            "category_static_features": category_static,
        },
        metadata={
            "daily_sales_rows": int(len(daily_sales)),
            "pickup_points": int(daily_sales["pickup_point"].nunique()),
            "date_min": str(daily_sales["date"].min().date()),
            "date_max": str(daily_sales["date"].max().date()),
            "has_main_category": "main_category" in daily_sales.columns,
            "has_product_concept": "product_concept" in daily_sales.columns,
            "pp_feature_rows": int(len(pp_features)),
            "po_feature_rows": int(len(po_features)),
            "category_static_rows": int(len(category_static)),
        },
    )


@asset(name="prep_supply_features", group_name="sales_forecasting")
def forecast_daily_supply_features(
    context: AssetExecutionContext,
    prep_product_snapshots: dict[str, Any],
) -> Output[pd.DataFrame]:
    """Compute day-level supply/availability features from cleaned snapshots.

    Captures the overall supply environment per day (total stock on sale,
    stockout rate, sell-through, mean shelf discount) which is merged into
    every grain's forecast panel on ``date``.

    Args:
        prep_product_snapshots (dict): Output of the
            ``prep_product_snapshots`` data-quality asset.

    Returns:
        Output[pd.DataFrame]: One row per date with supply feature columns.
    """
    features = build_daily_supply_features(prep_product_snapshots["data"])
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


def _save_grain_model(
    context: AssetExecutionContext,
    grain: str,
    dimensions: list[str],
    featured: pd.DataFrame,
    metric_rows: list[dict[str, Any]],
    final_report: dict[str, Any],
    run_stamp: dict[str, str],
) -> dict[str, Any]:
    """Persist one grain's final all-data models to the model store.

    Saves the payload (fitted estimators + exact feature list) as
    ``<model_storage_dir>/<grain>/<ts>_<run_id8>__<grain>.joblib`` and the
    metadata (features, per-target params, holdout metrics, data range, config
    snapshot, library versions) as the matching ``.json``; ``latest.json``
    then points at this version. Skipped in quick mode (sanity-check models
    must never be served).
    """
    if settings.forecasting.quick_mode:
        context.log.warning(
            "[%s] quick_mode is ON — final model NOT saved to the model store "
            "(sanity check only)",
            grain,
        )
        return {"grain": grain, "saved": False, "reason": "quick_mode"}

    # Ground truth: the features the fitted final models actually use (the
    # next-day frame only has lag/rolling/calendar features, so the final
    # models are trained on that intersection — not on pp/supply features).
    fitted = final_report["final_models"]
    feature_sets = {
        tuple(getattr(e["model"], "feature_names_in_", [])) for e in fitted.values()
    }
    if len(feature_sets) > 1:
        context.log.warning(
            "[%s] targets trained on different feature sets: %s", grain, feature_sets
        )
    feature_names = list(next(iter(feature_sets))) if feature_sets else []
    split = final_report["split"]
    payload = {
        "grain": grain,
        "model_name": grain,
        "dimensions": list(dimensions),
        "feature_names": feature_names,
        "targets": {
            target: {"model": entry["model"], "kind": entry["kind"]}
            for target, entry in final_report["final_models"].items()
        },
    }
    targets_meta: dict[str, Any] = {}
    for target, entry in final_report["final_models"].items():
        # Holdout metrics for this target: the overall ("ALL") row whose
        # model column matches the target's prediction column.
        pred_col = "xgboost" if target == "point" else target
        overall = next(
            (
                r
                for r in metric_rows
                if r.get("model") == pred_col and r.get("pickup_point") == "ALL"
            ),
            {},
        )
        targets_meta[target] = {
            "kind": entry["kind"],
            "params": entry["model"].get_params(),
            "best_iteration": entry["best_iteration"],
            "n_estimators_used": entry["n_estimators_used"],
            "holdout_metrics": {
                k: v
                for k, v in overall.items()
                if k not in ("grain", "pickup_point", "model")
            },
        }
    metadata = {
        "grain": grain,
        "dimensions": list(dimensions),
        "features": feature_names,
        "targets": targets_meta,
        "data": {
            "start_date": str(featured["date"].min().date()),
            "end_date": str(pd.Timestamp(split["end_date"]).date()),
            "train_end_date": str(pd.Timestamp(split["train_end"]).date()),
            "test_start": str(pd.Timestamp(split["test_start"]).date()),
            "test_end": str(pd.Timestamp(split["test_end"]).date()),
            "rows": int(len(featured)),
        },
        "config": {
            "holdout_days": settings.forecasting.holdout_days,
            "quick_mode": settings.forecasting.quick_mode,
            "early_stopping_rounds": settings.model.early_stopping_rounds,
            "feature_lags": settings.feature_engineering.feature_lags,
            "rolling_windows": settings.feature_engineering.rolling_windows,
            "concept_lookback_days": settings.forecasting.concept_lookback_days,
            "numeric_features": list(MODEL_FEATURES),
        },
        "library_versions": {
            "python": platform.python_version(),
            **{
                pkg: importlib.metadata.version(pkg)
                for pkg in ("xgboost", "pandas", "numpy", "scikit-learn", "joblib")
            },
        },
    }
    pointer = save_model_version(
        settings.paths.model_storage_dir,
        grain,
        run_timestamp=run_stamp["run_timestamp"],
        run_id=run_stamp["run_id"],
        payload=payload,
        metadata=metadata,
    )
    context.log.info(
        "[%s] saved model version %s (%d targets) -> %s",
        grain,
        pointer["version"],
        len(payload["targets"]),
        settings.paths.model_storage_dir / grain,
    )
    return {"grain": grain, "saved": True, **pointer}


@asset(name="train_forecast", group_name="sales_forecasting")
def forecast_evaluation(
    context: AssetExecutionContext,
    prep_daily_sales: dict[str, pd.DataFrame],
    prep_supply_features: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Run the forecast recipe once per configured grain.

    Evaluates each configured model (``model.models_to_train``) — temporal holdout + XGBoost
    point estimate with early stopping), collecting predictions, next-day
    forecasts, metrics, and audit reports. Grains whose dense panel would
    exceed the row limit are skipped and recorded. Business-context features
    (orders, discounts, expiry urgency) are merged into each grain's panel.

    Args:
        prep_daily_sales (dict): Output of ``prep_daily_sales`` with
            keys ``daily_sales`` and ``pp_daily_features``.

    Returns:
        Output[dict]: Evaluation results (predictions, forecasts, metrics,
        audits, skipped levels, figures, scopes).
    """
    daily_sales = prep_daily_sales["daily_sales"]
    pp_features = prep_daily_sales["pp_daily_features"]
    po_features = prep_daily_sales.get("po_daily_features")
    taxonomy_static = prep_daily_sales.get("category_static_features")
    supply_features = prep_supply_features
    # History-derived per-point statics are computed on the TRAINING window
    # only (asof = temporal cutoff) so they never leak holdout information.
    statics_asof = compute_temporal_cutoff(
        daily_sales["date"], settings.forecasting.holdout_days
    )
    pp_static = build_pickup_point_static_features(pp_features, asof=statics_asof)
    run_stamp = _run_stamp(context)
    context.log.info(
        "Run timestamp: %s (run_id: %s)",
        run_stamp["run_timestamp"],
        run_stamp["run_id"],
    )
    if settings.forecasting.quick_mode:
        context.log.warning(
            "QUICK MODE ON: n_estimators=%d, no early stopping. " "Sanity check only!",
            settings.forecasting.quick_n_estimators,
        )
    context.log.info("Model: point-estimate XGBoost (count:poisson)")
    scopes = _resolve_scopes(daily_sales)
    if not scopes:
        # models_to_train = [] means "no regressor this run" (classification is
        # the default output) — skip cleanly instead of failing downstream.
        context.log.info(
            "models_to_train is empty — no regressor trained; "
            "demand classification is the active output."
        )
        return Output(
            value={"skipped": "model.models_to_train is empty", "grains": {}},
            metadata={"skipped": "model.models_to_train is empty"},
        )
    context.log.info("Evaluating %d grains: %s", len(scopes), [g for g, _ in scopes])

    all_predictions: list[pd.DataFrame] = []
    all_forecasts: list[pd.DataFrame] = []
    all_metrics: list[dict[str, Any]] = []
    # (grain, file stem, figure); stems follow the figures/ naming convention:
    # test_predictions_<grain>__<model>.html / feature_importance_<grain>__<model>.html
    all_figures: list[tuple[str, str, Any]] = []
    # (grain, stem, matplotlib Figure) — saved as PNG by report_forecast_run
    mpl_figures: list[tuple[str, str, Any]] = []
    all_audits: list[dict[str, Any]] = []
    skipped_levels: list[dict[str, str]] = []

    saved_models: list[dict[str, Any]] = []
    for grain, dimensions in scopes:
        context.log.info("[%s] Grain start (dimensions: %s)", grain, dimensions)
        # Same preparation path the inference asset uses — one function, so
        # training and serving can never drift apart.
        try:
            featured = prepare_grain_features(
                daily_sales,
                pp_features,
                supply_features,
                grain,
                dimensions,
                po_features=po_features,
                taxonomy_static=taxonomy_static,
                pp_static=pp_static,
                concept_lookback_days=CONCEPT_LOOKBACK_DAYS,
                max_rows=settings.forecasting.max_rows_panel,
            )
        except PanelSizeLimitError as exc:
            context.log.warning(
                "[%s] Panel size limit exceeded; skipping: %s", grain, exc
            )
            skipped_levels.append({"grain": grain, "reason": str(exc)})
            continue

        context.log.info(
            "[%s] Daily panel: %d rows across %d series",
            grain,
            len(featured),
            len(featured.drop_duplicates(dimensions)),
        )
        predictions, forecasts, metrics, audit_report, final_report = evaluate_grain(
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
        # One figure per (grain, model): actual vs predicted only, per-series
        # panels — see visualization.py. Baselines are excluded by default.
        for model_label, fig in build_model_figures(predictions, grain, dimensions):
            all_figures.append(
                (grain, _figure_stem("test_predictions", grain, model_label), fig)
            )
        # Matplotlib PNG figures: pooled holdout time series + one figure per
        # individual series (every pickup point) for the configured grains.
        try:
            model_label = "xgboost" if "xgboost" in predictions.columns else None
            if model_label is not None:
                mpl_figures.append(
                    (
                        grain,
                        _figure_stem("test_predictions", grain, model_label, "png"),
                        mpl_test_predictions_figure(
                            predictions, grain, dimensions, model_label
                        ),
                    )
                )
                if grain in settings.forecasting.per_series_figure_grains:
                    for key, grp in predictions.groupby(
                        dimensions, observed=True, dropna=False
                    ):
                        label = (
                            key
                            if isinstance(key, str)
                            else " | ".join(str(k) for k in key)
                        )
                        safe = _figure_stem(str(label))[-120:]
                        mpl_figures.append(
                            (
                                grain,
                                _figure_stem(
                                    "test_predictions_series", grain, safe, "png"
                                ),
                                mpl_series_prediction_figure(
                                    grp, label, grain, model_label
                                ),
                            )
                        )
        except Exception:
            context.log.warning(
                "[%s] matplotlib figures failed; skipping", grain, exc_info=True
            )
        # One time-series figure PER INDIVIDUAL SERIES for the configured
        # grains (e.g. every pickup point) — full per-series rows are already
        # in test_predictions.parquet; these figures make each series visible.
        if grain in settings.forecasting.per_series_figure_grains:
            model_label = "xgboost" if "xgboost" in predictions.columns else None
            if model_label is not None:
                for key, grp in predictions.groupby(
                    dimensions, observed=True, dropna=False
                ):
                    label = (
                        key if isinstance(key, str) else " | ".join(str(k) for k in key)
                    )
                    safe = _figure_stem(str(label))[-120:]
                    try:
                        fig = build_test_predictions_figure(
                            grp, grain, dimensions, model=model_label, max_panels=1
                        )
                    except Exception:
                        context.log.warning(
                            "[%s] per-series figure failed for %s; skipping",
                            grain,
                            label,
                            exc_info=True,
                        )
                        continue
                    all_figures.append(
                        (
                            grain,
                            _figure_stem("test_predictions_series", grain, safe),
                            fig,
                        )
                    )
        saved_models.append(
            _save_grain_model(
                context, grain, dimensions, featured, metrics, final_report, run_stamp
            )
        )
        # Feature-importance (SHAP) charts of the FINAL all-data models, one
        # per target. A plotting failure must not kill the run.
        try:
            for target, entry in final_report["final_models"].items():
                model_label = "xgboost" if target == "point" else target
                # Per-series grains yield one view (and figure) per series.
                for series_suffix, sub_model, sub_x in iter_final_model_views(
                    entry, featured, dimensions
                ):
                    label = (
                        model_label
                        if series_suffix is None
                        else f"{model_label}::{series_suffix}"
                    )
                    fig = build_feature_importance_figure(
                        sub_model,
                        sub_x,
                        grain,
                        label,
                        top_n=settings.forecasting.figures_top_features,
                        sample_rows=settings.forecasting.figures_sample_rows,
                    )
                    all_figures.append(
                        (grain, _figure_stem("feature_importance", grain, label), fig)
                    )
                    # Matplotlib PNG twin (gain-based, fast) of the same view.
                    try:
                        mpl_figures.append(
                            (
                                grain,
                                _figure_stem("feature_importance", grain, label, "png"),
                                mpl_feature_importance_figure(
                                    sub_model,
                                    label,
                                    grain,
                                    top_n=settings.forecasting.figures_top_features,
                                ),
                            )
                        )
                    except Exception:
                        context.log.warning(
                            "[%s] mpl feature-importance failed for %s; skipping",
                            grain,
                            label,
                            exc_info=True,
                        )
        except Exception:
            context.log.warning(
                "[%s] feature-importance figure failed; skipping", grain, exc_info=True
            )

    if not all_predictions:
        raise RuntimeError("No forecast levels fit within the daily panel row limit.")

    # WAPE per (grain, model) as a matplotlib PNG bar chart.
    try:
        metrics_frame_all = pd.DataFrame(all_metrics)
        if {"model", "grain", "wape"}.issubset(metrics_frame_all.columns):
            mpl_figures.append(
                ("all", "wape_by_model_png", mpl_wape_figure(metrics_frame_all))
            )
    except Exception:
        context.log.warning("WAPE matplotlib figure failed; skipping", exc_info=True)

    result = {
        "predictions": pd.concat(all_predictions, ignore_index=True),
        "forecasts": pd.concat(all_forecasts, ignore_index=True),
        "metrics": pd.DataFrame(all_metrics),
        "figures": all_figures,
        "mpl_figures": mpl_figures,
        "audits": all_audits,
        "skipped_levels": skipped_levels,
        "scopes": scopes,
        "saved_models": saved_models,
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
            "models_saved": sum(1 for m in saved_models if m.get("saved")),
            "model_store": str(settings.paths.model_storage_dir),
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
    )


@asset(name="report_forecast_run", group_name="sales_forecasting")
def forecast_run_outputs(
    context: AssetExecutionContext,
    train_forecast: dict[str, Any],
    prep_daily_sales: dict[str, pd.DataFrame],
    prep_product_snapshots: dict[str, Any],
) -> Output[dict[str, Any]]:
    """Write the run's output tables, charts, summaries, and audit JSON.

    Stacks all grain results into single tables, writes the per-grain Plotly
    charts, snapshot sell-through summaries, and the run summary JSON to the
    configured output directory.

    Args:
        train_forecast (dict): Output of ``train_forecast``.
        prep_daily_sales (dict): Output of ``prep_daily_sales`` with
            ``daily_sales`` (for date-range audit keys).
        prep_product_snapshots (dict): Output of the
            ``prep_product_snapshots`` data-quality asset, used for the
            descriptive sell-through summary.

    Returns:
        Output[dict]: The run audit summary.
    """
    output_dir = _output_dir(context)
    eval_result = train_forecast
    if "skipped" in eval_result:
        context.log.info(
            "[report] train_forecast skipped (%s) — nothing to report",
            eval_result["skipped"],
        )
        return Output(
            value={"skipped": eval_result["skipped"]},
            metadata={"skipped": eval_result["skipped"]},
        )
    daily_sales = prep_daily_sales["daily_sales"]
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
    for grain, stem, figure in figures:
        figure_path = figures_dir / f"{stem}.html"
        figure.write_html(figure_path, include_plotlyjs="cdn")
        figure_paths.append(str(figure_path))
        context.log.info("[%s] wrote figure %s", grain, figure_path)

    # Matplotlib figures -> PNG (light, fast to render and to review).
    for grain, stem, fig in eval_result.get("mpl_figures", []):
        figure_path = figures_dir / f"{stem}.png"
        fig.savefig(figure_path, dpi=110, bbox_inches="tight")
        figure_paths.append(str(figure_path))
        context.log.info("[%s] wrote figure %s", grain, figure_path)

    # Descriptive snapshot summaries (side analysis, not model features).
    stamp = {"run_timestamp": run_timestamp, "run_id": run_id}
    _save_csv(
        make_snapshot_sellthrough_summary(prep_product_snapshots["data"]),
        "availability_discount_summary.csv",
        context,
        stamp=stamp,
    )
    product_top_path = settings.paths.product_top_path
    if product_top_path is not None and Path(product_top_path).exists():
        product_top = pd.read_parquet(product_top_path)
        _save_csv(
            make_top_status_summary(prep_product_snapshots, product_top),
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
            "run_timestamp": run_timestamp,
            "run_id": run_id,
        },
    )


def _resolve_scopes(
    daily_sales: pd.DataFrame,
    labels: list[str] | None = None,
) -> list[tuple[str, list[str]]]:
    """List the granularities to forecast as (label, dimensions).

    Exactly the requested models that are available after the reference
    join run — nothing is forced: setting ``models_to_train =
    ["pickup_point_product_concept"]`` evaluates ONLY that model. The
    requested models default to ``model.models_to_train`` read from the
    settings object AT CALL TIME (so notebook overrides of
    ``settings.model.models_to_train`` take effect); pass ``labels`` to
    select explicitly (the HPO asset passes ``hyperparameter_search.grains``).
    If the requested list matches nothing available, all available models
    run (with a warning) so a misconfigured list never yields an empty run.
    """
    models_to_train = (
        list(settings.model.models_to_train) if labels is None else list(labels)
    )
    candidates: list[tuple[str, list[str]]] = [("pickup_point", ["pickup_point"])]
    # Same pickup_point series, but ONE model per pickup point instead of a
    # single pooled model (see model.PER_SERIES_GRAINS).
    candidates.append(("pickup_point_per_series", ["pickup_point"]))
    if "main_category" in daily_sales.columns:
        candidates.append(
            ("pickup_point_main_category", ["pickup_point", "main_category"])
        )
        # Taxonomy-only grain: units per main category per day across ALL
        # pickup points (no pickup_point dimension, so no pp features merged).
        candidates.append(("main_category", ["main_category"]))
        # Same main_category series, but ONE model per category instead of a
        # single pooled model (see model.PER_SERIES_GRAINS).
        candidates.append(("main_category_per_series", ["main_category"]))
    if "product_concept" in daily_sales.columns:
        candidates.append(
            ("pickup_point_product_concept", ["pickup_point", "product_concept"])
        )
        # Taxonomy-only grain: units per product concept per day across ALL
        # pickup points. Uses full history — the concept_lookback_days window
        # applies only to the pickup_point_product_concept grain.
        candidates.append(("product_concept", ["product_concept"]))

    available_labels = [label for label, _ in candidates]
    for label in models_to_train:
        if label not in available_labels:
            logger.warning(
                "Model %s is in models_to_train but its columns are unavailable; "
                "skipped this run.",
                label,
            )
    deselected = [label for label, _ in candidates if label not in models_to_train]
    if deselected:
        logger.info("Deselected by models_to_train config: %s", deselected)

    scopes = [c for c in candidates if c[0] in models_to_train]
    if not scopes and models_to_train:
        # An EXPLICITLY EMPTY models_to_train means "train no regressor" (the
        # default now that classification is the primary output); only fall
        # back to all grains when a non-empty list matched nothing.
        logger.warning(
            "None of models_to_train=%s matched the available grains %s; "
            "falling back to all available grains.",
            models_to_train,
            available_labels,
        )
        scopes = candidates
    return scopes


@asset(name="hpo_forecast", group_name="sales_forecasting")
def forecast_hyperparameter_search(
    context: AssetExecutionContext,
    prep_daily_sales: dict[str, pd.DataFrame],
    prep_supply_features: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Run the overnight hyperparameter search over XGBoost parameters.

    Controlled entirely by ``[hyperparameter_search]`` in config.toml. For
    each configured grain (model name) the search builds the panel,
    creates expanding-window temporal folds, and evaluates every parameter
    combination (grid or random) with early stopping. Results are saved as
    ``hyperparameter_search_results.csv`` and best params as
    ``best_hyperparameters.json`` in the output dir.

    Set ``hyperparameter_search.enabled = true`` in config.toml and
    materialize this asset to run the search.

    Args:
        prep_daily_sales (dict): Output of ``prep_daily_sales``.
        prep_supply_features (pd.DataFrame): Output of
            ``prep_supply_features``.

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

    daily_sales = prep_daily_sales["daily_sales"]
    pp_features = prep_daily_sales["pp_daily_features"]
    po_features = prep_daily_sales.get("po_daily_features")
    taxonomy_static = prep_daily_sales.get("category_static_features")
    supply = prep_supply_features
    # Same leakage-free as-of rule as training: statics from the training window.
    statics_asof = compute_temporal_cutoff(
        daily_sales["date"], settings.forecasting.holdout_days
    )
    pp_static = build_pickup_point_static_features(pp_features, asof=statics_asof)
    run_stamp = _run_stamp(context)

    n_combos = 1
    for v in hps.params.values():
        n_combos *= len(v)
    if hps.search_type == "grid":
        n_eval_combos = n_combos
    else:
        n_eval_combos = min(hps.n_trials, n_combos)
    n_targets = 1  # point-estimate model only (no quantile regressors)
    est_fits = n_eval_combos * n_targets * len(hps.grains) * hps.cv_splits
    context.log.info(
        "HPO start: %s search (%d of %d combos), scoring=%s, %d folds, grains=%s | "
        "estimated model fits = %d combos x %d targets x %d grains x %d folds = %d",
        hps.search_type,
        n_eval_combos,
        n_combos,
        hps.scoring,
        hps.cv_splits,
        hps.grains,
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

    # Resolve scopes for the configured HPO grains (hyperparameter_search.grains,
    # independent of model.models_to_train — validated to be available models).
    scopes = _resolve_scopes(daily_sales, labels=list(hps.grains))

    # Run-level output dir (runs/<run_folder>/) holds the whole-run artifacts:
    # _run_info.json, progress_overall.json and the final cross-grain
    # aggregates. Each grain gets its OWN grain-first folder
    # runs/<grain>/<run_folder>/ for the live per-trial files
    # (trials.jsonl, trials_partial.csv, best_so_far.json, progress.json) and
    # the per-grain final artifacts — so all runs of a grain sit together,
    # ordered by timestamp. Every trial is appended as it completes, so
    # partial results are on disk even if the run is interrupted.
    output_dir = _output_dir(context)
    if settings.forecasting.per_run_output_dirs:
        runs_root = output_dir.parent  # <base>/runs
        run_folder = output_dir.name
        grain_dirs = {g: runs_root / g / run_folder for g, _ in scopes}
    else:
        runs_root = output_dir / "runs"
        grain_dirs = {g: output_dir / g for g, _ in scopes}
    for gdir in grain_dirs.values():
        gdir.mkdir(parents=True, exist_ok=True)
    # Persist the config fingerprint at the START of the run so a later run
    # with auto_resume can tell whether this interrupted run is interchangeable
    # (same search) and reuse its completed trials instead of starting over.
    hpo_fp = {
        "run_id": run_stamp["run_id"],
        "run_timestamp": run_stamp["run_timestamp"],
        "config": hpo_config_fingerprint(),
    }
    for gdir in grain_dirs.values():
        _write_json_atomic(hpo_fp, gdir / "hpo_config.json")
    _write_json_atomic(hpo_fp, output_dir / "hpo_config.json")
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    context.log.info(
        "HPO started at %s | live progress per grain in runs/<grain>/%s/: "
        "trials_partial.csv, trials.jsonl, best_so_far.json, progress.json "
        "(run-level heartbeat: %s/progress_overall.json) — e.g. `tail -f %s`",
        started_at,
        run_folder if settings.forecasting.per_run_output_dirs else "<run>",
        output_dir,
        (next(iter(grain_dirs.values())) / "trials_partial.csv"),
    )

    # Optional resume: reuse trials already completed in a previous
    # (interrupted) run instead of refitting them. find_resume_trials matches
    # any layout (grain-first, run-first or flat), so resume_from_dir may
    # point at a run folder, a grain folder, or a bare run-folder name.
    resume_rows: dict[tuple, dict[str, Any]] | None = None
    if hps.resume_from_dir:
        jsonl_files = find_resume_trials(
            runs_root, hps.resume_from_dir, repo=Path.cwd()
        )
        if jsonl_files:
            resume_rows = {}
            for tj in jsonl_files:
                resume_rows.update(load_resume_rows(tj.parent))
            context.log.info(
                "Resume enabled: %d completed trials loaded from %d trials.jsonl "
                "matching %s — matching (grain, mode, params, quick_mode) "
                "trials will be reused, not refitted",
                len(resume_rows),
                len(jsonl_files),
                hps.resume_from_dir,
            )
        else:
            context.log.warning(
                "hyperparameter_search.resume_from_dir=%s matched no trials.jsonl "
                "under %s; starting fresh",
                hps.resume_from_dir,
                runs_root,
            )
    elif hps.auto_resume:
        # Automatic resume: reuse the most recent interrupted run whose stored
        # config fingerprint matches the current config exactly; otherwise fresh.
        jsonl_files = find_auto_resume_trials(runs_root)
        if jsonl_files:
            resume_rows = {}
            for tj in jsonl_files:
                resume_rows.update(load_resume_rows(tj.parent))
            context.log.info(
                "Auto-resume: %d completed trials loaded from %d trials.jsonl "
                "in the most recent interrupted run with a matching config "
                "(run folder %s) — matching (grain, mode, params, quick_mode) "
                "trials will be reused, not refitted",
                len(resume_rows),
                len(jsonl_files),
                jsonl_files[0].parent.name,
            )
        else:
            context.log.info(
                "Auto-resume: no interrupted run with a matching config found "
                "under %s; starting fresh",
                runs_root,
            )

    est_total_trials = n_eval_combos * n_targets * max(len(scopes), 1)
    global_trial_count = 0

    def _on_trial(row: dict[str, Any]) -> None:
        """Update the whole-run heartbeat after every completed trial."""
        nonlocal global_trial_count
        global_trial_count += 1
        elapsed = time.perf_counter() - t0
        remaining = max(est_total_trials - global_trial_count, 0)
        eta = elapsed / global_trial_count * remaining if global_trial_count else None
        _write_json_atomic(
            {
                "run_id": run_stamp["run_id"],
                "run_timestamp": run_stamp["run_timestamp"],
                "started_at": started_at,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "grain": row.get("grain"),
                "trial_global": global_trial_count,
                "est_total_trials": est_total_trials,
                "pct_done": (
                    round(100.0 * global_trial_count / est_total_trials, 1)
                    if est_total_trials
                    else 100.0
                ),
                "last_score": round(row.get("score", float("nan")), 6),
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": round(eta, 1) if eta is not None else None,
            },
            output_dir / "progress_overall.json",
        )

    all_trials: list[dict[str, Any]] = []
    all_best: dict[str, dict[str, Any]] = {}
    for gi, (grain, dimensions) in enumerate(scopes, start=1):
        context.log.info(
            "=== HPO grain %d/%d: %s (live files in %s) ===",
            gi,
            len(scopes),
            grain,
            grain_dirs[grain],
        )
        t_grain = time.perf_counter()
        trials, best = search_grain(
            daily_sales,
            pp_features,
            supply,
            grain,
            dimensions,
            po_features=po_features,
            taxonomy_static=taxonomy_static,
            pp_static=pp_static,
            progress_dir=grain_dirs[grain],  # grain-first: runs/<grain>/<run>/
            log=context.log,
            on_trial=_on_trial,
            resume_rows=resume_rows,
        )
        for row in trials:
            row["run_timestamp"] = run_stamp["run_timestamp"]
            row["run_id"] = run_stamp["run_id"]
        all_trials.extend(trials)
        for key, params in best.items():
            all_best[f"{grain}|{key}"] = params
        elapsed = time.perf_counter() - t0
        eta = (
            elapsed / global_trial_count * max(est_total_trials - global_trial_count, 0)
            if global_trial_count
            else None
        )
        context.log.info(
            "=== HPO grain %s DONE (%d/%d) | %d trials this grain (%d resumed), %d total | grain took %s | elapsed %s | ETA %s ===",
            grain,
            gi,
            len(scopes),
            len(trials),
            sum(1 for t in trials if t.get("resumed")),
            global_trial_count,
            format_duration(time.perf_counter() - t_grain),
            format_duration(elapsed),
            format_duration(eta),
        )

    trials_df = pd.DataFrame(all_trials)
    output_dir = _output_dir(context)
    results_path = output_dir / "hyperparameter_search_results.csv"
    best_path = output_dir / "best_hyperparameters.json"
    trials_df.to_csv(results_path, index=False)
    with best_path.open("w", encoding="utf-8") as f:
        json.dump(all_best, f, indent=2, default=str)

    # JSON experiment log: one self-contained record of this run — the config
    # used, every trial evaluated, and the best params per grain|target.
    experiments_path = output_dir / "experiments.json"
    experiments = {
        "run_id": run_stamp["run_id"],
        "run_timestamp": run_stamp["run_timestamp"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_seconds": round(time.perf_counter() - t0, 1),
        "quick_mode": settings.forecasting.quick_mode,
        "config": {
            "enabled": hps.enabled,
            "search_type": hps.search_type,
            "n_trials_requested": hps.n_trials,
            "combos_evaluated": n_eval_combos,
            "random_seed": hps.random_seed,
            "scoring": hps.scoring,
            "cv_splits": hps.cv_splits,
            "holdout_days": hps.holdout_days,
            "grains": hps.grains,
            "early_stopping_rounds": hps.early_stopping_rounds,
            "max_n_estimators": hps.max_n_estimators,
            "params_grid": hps.params,
        },
        "n_trials": int(len(all_trials)),
        "best_params": all_best,
        "trials": all_trials,
    }
    _write_json_atomic(experiments, experiments_path)

    # Cross-run experiment registry: one JSON line per completed HPO run.
    registry_path = settings.paths.sales_forecasting_output_dir / "hpo_runs.jsonl"
    settings.paths.sales_forecasting_output_dir.mkdir(parents=True, exist_ok=True)
    with registry_path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "run_id": run_stamp["run_id"],
                    "run_timestamp": run_stamp["run_timestamp"],
                    "output_dir": str(output_dir),
                    "quick_mode": settings.forecasting.quick_mode,
                    "search_type": hps.search_type,
                    "combos_evaluated": n_eval_combos,
                    "scoring": hps.scoring,
                    "cv_splits": hps.cv_splits,
                    "grains": hps.grains,
                    "n_trials": int(len(all_trials)),
                    "duration_seconds": round(time.perf_counter() - t0, 1),
                    "best_params": all_best,
                },
                default=str,
            )
            + "\n"
        )

    context.log.info(
        "HPO done: %d trials in %s | results -> %s | best params -> %s | experiment log -> %s",
        len(trials_df),
        format_duration(time.perf_counter() - t0),
        results_path,
        best_path,
        experiments_path,
    )
    for key in sorted(all_best):
        context.log.info("BEST %s -> %s", key, all_best[key])

    return Output(
        value={"trials": trials_df, "best_params": all_best},
        metadata={
            "enabled": True,
            "trials": int(len(trials_df)),
            "grains_searched": len(scopes),
            "best_params_file": str(best_path),
            "results_file": str(results_path),
            "experiments_file": str(experiments_path),
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
    )
