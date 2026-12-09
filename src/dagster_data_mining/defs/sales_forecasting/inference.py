"""Inference asset: serve the model versions saved by training.

Flow for NEW raw data (no separate preparation exists, by design):

    1. Put the new raw parquet files where [paths] points (customer_path,
       pickup_path, product_reference_path, snapshot_path, ...) — either
       replace the files or change the paths in config/config.toml.
    2. Materialize ``infer_forecast`` (it pulls the whole upstream chain:
       raw_* -> clean_* -> forecast_order_lines -> prep_daily_sales ->
       prep_supply_features). The SAME ``prepare_grain_features``
       used at training time rebuilds the panel, so features can never drift
       between training and serving.
    3. The asset loads the configured model version (``[inference].model_version``,
       default ``latest``) from ``<model_storage_dir>/<model_name>/``, validates
       the prepared panel against the model's stored feature list
       (``model_store.validate_inference_input`` — hard failure with a precise
       message if anything is missing), predicts ``horizon_days`` ahead
       recursively, and writes the results under::

           <inference_output_dir>/<model_name>/<predicted_period>/<run_folder>/
               predictions.parquet
               metadata.json

       where ``<predicted_period>`` is e.g. ``2026-09-01_to_2026-09-07`` and
       ``<run_folder>`` is ``<YYYY-MM-DD_HH-MM-SS>_<run_id8>``. Run folders are
       never overwritten: a collision gets a ``_2``, ``_3`` ... suffix, and
       ``<inference_output_dir>/<model_name>/latest.json`` is just a pointer to
       the newest run.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dagster import AssetExecutionContext, Output, asset

from dagster_data_mining.defs.sales_forecasting.assets import (
    CONCEPT_LOOKBACK_DAYS,
    _resolve_scopes,
    _run_stamp,
)
from dagster_data_mining.defs.sales_forecasting.data_preparation import (
    PanelSizeLimitError,
    build_pickup_point_static_features,
    prepare_grain_features,
)
from dagster_data_mining.defs.sales_forecasting.feature_engineering import (
    add_time_features,
)
from dagster_data_mining.defs.sales_forecasting.model import (
    carry_static_columns,
    select_model_features,
)
from dagster_data_mining.defs.sales_forecasting.model_store import (
    list_model_versions,
    load_model,
    validate_inference_input,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)


def predict_period(
    featured: pd.DataFrame,
    dimensions: list[str],
    payload: dict[str, Any],
    *,
    horizon_days: int,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Recursively predict ``horizon_days`` days ahead of ``end_date``.

    Each predicted day is appended to the history (using the point forecast)
    before the next day's lag/rolling features are computed, so multi-day
    forecasts stay consistent.

    Returns a frame with ``date``, the grain ``dimensions`` and one
    ``forecast_*`` column per model target (``forecast_xgboost`` for the
    point target).
    """
    feature_names: list[str] = list(payload["feature_names"])
    targets: dict[str, Any] = payload["targets"]
    # Carry ALL featured columns so add_time_features can recompute lagged
    # business-context features (e.g. day_total_stock_lag1) for future dates —
    # same construction as model.generate_next_day_forecasts.
    history = featured.copy()
    out_rows: list[pd.DataFrame] = []

    for h in range(1, horizon_days + 1):
        future_date = end_date + pd.Timedelta(days=h)
        future = (
            history.groupby(dimensions, sort=False, observed=True, dropna=False)
            .tail(1)[dimensions]
            .copy()
        )
        future["date"] = future_date
        future["units_sold"] = np.nan
        # Carry per-series constant features (static reference attributes).
        future = carry_static_columns(featured, future, dimensions)
        future_features = add_time_features(
            pd.concat([history, future], ignore_index=True), dimensions
        )
        future_features = future_features.loc[
            future_features["date"] == future_date
        ].copy()

        # Category alignment + the model's exact feature list (the future
        # frame only carries lag/rolling/calendar features — exactly what the
        # final models were trained on).
        _, future_x = select_model_features(
            featured, future_features, dimensions, features=feature_names
        )
        row = future_features[["date", *dimensions]].copy()
        for target, entry in targets.items():
            col = "forecast_xgboost" if target == "point" else f"forecast_{target}"
            row[col] = np.maximum(0, entry["model"].predict(future_x))
        out_rows.append(row)

        # Feed the point prediction back as observed history for the next day.
        history_value = row["forecast_xgboost"]
        history = pd.concat(
            [history, future.assign(units_sold=history_value.to_numpy())],
            ignore_index=True,
        )

    return pd.concat(out_rows, ignore_index=True)


def _unique_run_folder(out_root: Path, run_stamp: dict[str, str]) -> Path:
    """Resolve a run folder under ``out_root`` that does not exist yet.

    Guarantees no overwrite: on collision a ``_2``, ``_3`` ... suffix is used.
    """
    ts = datetime.fromisoformat(run_stamp["run_timestamp"])
    base = f"{ts.strftime('%Y-%m-%d_%H-%M-%S')}_{run_stamp['run_id'][:8]}"
    folder, n = base, 1
    while (out_root / folder).exists():
        n += 1
        folder = f"{base}_{n}"
    out_dir = out_root / folder
    out_dir.mkdir(parents=True)
    return out_dir


@asset(name="infer_forecast", group_name="sales_forecasting")
def forecast_inference(
    context: AssetExecutionContext,
    prep_daily_sales: dict[str, pd.DataFrame],
    prep_supply_features: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Serve saved model versions on the current (possibly new) raw data.

    For every model in ``[inference].models`` (default: ``[model].models_to_train``)
    that has at least one saved version, rebuild the featured panel through the
    same preparation as training, validate it against the model metadata, predict
    ``[inference].horizon_days`` days ahead, and write
    ``<inference_output_dir>/<model>/<period>/<run_folder>/{predictions.parquet,metadata.json}``.

    Raises:
        ValueError: If the prepared input fails the model's validation (missing
            dimensions/features, stale data, ...). Dagster marks the run failed
            and nothing is written for that model.
    """
    if not settings.inference.enabled:
        context.log.warning("[inference] enabled=false — nothing to do")
        return Output(
            value={"models": {}, "skipped": "inference.enabled=false"},
            metadata={"skipped": "inference.enabled=false"},
        )

    daily_sales = prep_daily_sales["daily_sales"]
    pp_features = prep_daily_sales["pp_daily_features"]
    po_features = prep_daily_sales.get("po_daily_features")
    taxonomy_static = prep_daily_sales.get("category_static_features")
    # Serving-time statics may use ALL observed history (known at prediction
    # time — no holdout exists here), so asof=None.
    pp_static = build_pickup_point_static_features(pp_features, asof=None)
    supply_features = prep_supply_features
    run_stamp = _run_stamp(context)
    horizon_days = settings.inference.horizon_days
    version_ref = settings.inference.model_version
    models = settings.inference.models or settings.model.models_to_train

    scopes = [(g, d) for g, d in _resolve_scopes(daily_sales) if g in models]
    context.log.info(
        "Inference: models=%s version=%s horizon=%d days | run %s",
        [g for g, _ in scopes],
        version_ref,
        horizon_days,
        run_stamp["run_id"],
    )

    results: dict[str, Any] = {}
    for grain, dimensions in scopes:
        versions = list_model_versions(settings.paths.model_storage_dir, grain)
        if not versions:
            context.log.warning(
                "[%s] no saved model version under %s — skipping (train first)",
                grain,
                settings.paths.model_storage_dir / grain,
            )
            results[grain] = {"skipped": "no saved model version"}
            continue

        payload, metadata = load_model(
            settings.paths.model_storage_dir, grain, version_ref
        )
        context.log.info(
            "[%s] serving model version %s (trained on data up to %s, %d targets)",
            grain,
            metadata["version"],
            metadata.get("data", {}).get("end_date"),
            len(payload["targets"]),
        )

        # SAME preparation path as training — see module docstring.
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
            context.log.warning("[%s] panel too large for inference: %s", grain, exc)
            results[grain] = {"skipped": f"panel size limit: {exc}"}
            continue

        # Hard validation of the input against what the model needs.
        info = validate_inference_input(
            featured, payload, metadata, horizon_days=horizon_days
        )
        context.log.info(
            "[%s] input validated: data ends %s, %d series, predicting %s -> %s",
            grain,
            info["end_date"].date(),
            info["n_series"],
            info["predicted_dates"][0].date(),
            info["predicted_dates"][-1].date(),
        )

        predictions = predict_period(
            featured,
            dimensions,
            payload,
            horizon_days=horizon_days,
            end_date=info["end_date"],
        )
        predictions.insert(0, "grain", grain)

        period = f"{predictions['date'].min():%Y-%m-%d}_to_{predictions['date'].max():%Y-%m-%d}"
        out_root = settings.paths.inference_output_dir / grain / period
        out_dir = _unique_run_folder(out_root, run_stamp)
        predictions.to_parquet(out_dir / "predictions.parquet", index=False)
        run_meta = {
            "run_id": run_stamp["run_id"],
            "run_timestamp": run_stamp["run_timestamp"],
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_name": grain,
            "model_version": metadata["version"],
            "model_run_id": metadata.get("run_id"),
            "model_run_timestamp": metadata.get("run_timestamp"),
            "model_trained_until": metadata.get("data", {}).get("end_date"),
            "period": period,
            "predicted_dates": [str(d.date()) for d in info["predicted_dates"]],
            "horizon_days": horizon_days,
            "input_data_end": str(info["end_date"].date()),
            "n_series": info["n_series"],
            "rows": int(len(predictions)),
            "targets": sorted(payload["targets"].keys()),
            "inference_config": settings.inference.model_dump(),
        }
        (out_dir / "metadata.json").write_text(
            json.dumps(run_meta, indent=2, default=str), encoding="utf-8"
        )
        # Pointer to the newest inference run per model (a pointer, never a
        # result overwrite).
        pointer_file = settings.paths.inference_output_dir / grain / "latest.json"
        pointer_file.parent.mkdir(parents=True, exist_ok=True)
        pointer_file.write_text(
            json.dumps(
                {
                    "model_name": grain,
                    "period": period,
                    "run_folder": out_dir.name,
                    "run_id": run_stamp["run_id"],
                    "run_timestamp": run_stamp["run_timestamp"],
                    "model_version": metadata["version"],
                    "output_dir": str(out_dir),
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        context.log.info("[%s] predictions -> %s", grain, out_dir)
        results[grain] = {
            "predictions": predictions,
            "output_dir": str(out_dir),
            "period": period,
            "model_version": metadata["version"],
            "rows": int(len(predictions)),
        }

    served = [g for g, r in results.items() if "predictions" in r]
    return Output(
        value={
            "models": results,
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
        metadata={
            "models_served": len(served),
            "models_skipped": len(results) - len(served),
            "served": served,
            "model_version": version_ref,
            "horizon_days": horizon_days,
            "output_dir": str(settings.paths.inference_output_dir),
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
    )
