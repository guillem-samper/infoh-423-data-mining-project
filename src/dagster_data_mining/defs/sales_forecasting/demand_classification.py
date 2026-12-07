"""Demand-classification assets: train, evaluate, and serve per-category demand classes.

Mirrors ``notebooks/demand_classification_main_category.ipynb`` in production:

* The grain and the number of classes come from ``[classification]``
  (``grain`` default ``main_category``, ``n_classes`` default 4,
  ``class_names`` labels 0..n_classes-1, ``enabled`` master switch).
* Each series' daily ``units_sold`` is labelled into ``n_classes`` quantile
  bands. Bin edges are computed PER SERIES from the TRAINING split only, so
  the holdout never leaks into the label definition.
* ONE XGBClassifier per series (main category), trained on that series'
  training rows; holdout predictions come from each row's own series model.
* Outputs of ``demand_classification_evaluation`` (per run folder):
  ``classification_predictions.parquet`` (holdout rows with actual/predicted
  class + per-class probabilities), ``classification_metrics.csv``,
  ``classification_run_summary.json``, and under ``figures/``:
  ``confusion_matrix.html`` (global), ``confusion_matrix_per_category.html``
  (one heatmap per category), ``demand_class_timeseries.html`` (actual vs
  predicted class over the holdout, one panel per category).
* The all-data refit (one classifier per category, capped at its best holdout
  iteration) is persisted to the model store as model name
  ``demand_classification_<grain>``.
* ``demand_classification_inference`` serves the saved version: it rebuilds
  the featured panel through the SAME ``prepare_grain_features`` path as
  training, predicts the next ``[inference].horizon_days`` demand classes per
  category recursively, and writes
  ``<inference_output_dir>/demand_classification_<grain>/<period>/<run_folder>/``.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dagster import AssetExecutionContext, Output, asset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from xgboost import XGBClassifier

from dagster_data_mining.defs.sales_forecasting.assets import (
    CONCEPT_LOOKBACK_DAYS,
    _figure_stem,
    _output_dir,
    _resolve_scopes,
    _run_stamp,
)
from dagster_data_mining.defs.sales_forecasting.data_preparation import (
    prepare_grain_features,
)
from dagster_data_mining.defs.sales_forecasting.feature_engineering import add_time_features
from dagster_data_mining.defs.sales_forecasting.inference import _unique_run_folder
from dagster_data_mining.defs.sales_forecasting.model import (
    select_model_features,
    split_temporal_train_test,
)
from dagster_data_mining.defs.sales_forecasting.model_store import (
    list_model_versions,
    load_model,
    save_model_version,
)
from dagster_data_mining.defs.sales_forecasting.visualization import (
    build_class_timeseries_figure,
    build_confusion_matrix_figure,
    build_per_category_confusion_matrices_figure,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)


def classification_model_name() -> str:
    """Model-store name for the classifier, e.g. ``demand_classification_main_category``."""
    return f"demand_classification_{settings.classification.grain}"


def class_names() -> list[str]:
    n = settings.classification.n_classes
    names = settings.classification.class_names or [f"class_{i}" for i in range(n)]
    if len(names) != n:
        raise ValueError(
            f"classification.class_names must list exactly n_classes={n} entries, got {names}"
        )
    return names


def build_demand_classifier(n_classes: int) -> XGBClassifier:
    """XGBClassifier for demand classes, parameterized from [classification]."""
    params = settings.classification.xgboost_parameters.model_dump()
    params["objective"] = "multi:softprob"
    params["num_class"] = n_classes
    if settings.model.early_stopping_rounds is not None:
        params.setdefault("early_stopping_rounds", settings.model.early_stopping_rounds)
    if settings.forecasting.quick_mode:
        params["n_estimators"] = settings.forecasting.quick_n_estimators
        params.pop("early_stopping_rounds", None)
    return XGBClassifier(**params)


def demand_bin_edges(
    train: pd.DataFrame, dimension: str, n_classes: int
) -> dict[str, np.ndarray]:
    """Per-series quantile bin edges from the TRAINING split only."""
    quantiles = [i / n_classes for i in range(1, n_classes)]
    return {
        str(cat): grp["units_sold"].quantile(quantiles).to_numpy()
        for cat, grp in train.groupby(dimension, observed=True)
    }


def assign_demand_classes(
    panel: pd.DataFrame, bin_edges: dict[str, np.ndarray], dimension: str
) -> pd.Series:
    """Class label 0..n_classes-1 per row, using its series' training-only edges."""
    labels = pd.Series(0, index=panel.index, dtype="int64")
    for cat, idx in panel.groupby(dimension, observed=True, dropna=False).indices.items():
        labels.iloc[idx] = np.digitize(
            panel["units_sold"].iloc[idx].to_numpy(), bin_edges[str(cat)]
        )
    return labels.astype("int64")


def train_demand_classification(
    featured: pd.DataFrame,
    dimension: str,
    grain: str,
    *,
    holdout_days: int,
) -> dict[str, Any]:
    """Train one classifier per series on the temporal split; evaluate on the holdout.

    Returns a dict with the holdout frame (``test_out``: actual/predicted class
    ids + names + per-class probabilities), metrics, per-class report,
    bin edges, per-series classifiers, best iterations, and the all-data
    refit models + next-day class predictions.
    """
    n_classes = settings.classification.n_classes
    names = class_names()
    end_date, train, test = split_temporal_train_test(featured, grain, holdout_days)
    if not train["date"].max() < test["date"].min():
        raise ValueError(f"{grain}: holdout overlaps training data; refusing leaky split.")

    bin_edges = demand_bin_edges(train, dimension, n_classes)
    train_y = assign_demand_classes(train, bin_edges, dimension)
    test_y = assign_demand_classes(test, bin_edges, dimension)
    full_y = assign_demand_classes(featured, bin_edges, dimension)

    train_x, test_x = select_model_features(train, test, [dimension])
    feature_names = [c for c in train_x.columns]

    cats = sorted(train[dimension].unique())
    clfs: dict[str, XGBClassifier] = {}
    best_iterations: dict[str, int | None] = {}
    for cat in cats:
        tr = (train[dimension] == cat).to_numpy()
        te = (test[dimension] == cat).to_numpy()
        clf = build_demand_classifier(n_classes)
        eval_set = [(train_x[tr], train_y.to_numpy()[tr])]
        if te.sum() > 0:
            eval_set.append((test_x[te], test_y.to_numpy()[te]))
        clf.fit(
            train_x[tr],
            train_y.to_numpy()[tr],
            eval_set=eval_set,
            verbose=settings.forecasting.log_every_n_rounds,
        )
        clfs[str(cat)] = clf
        best_iterations[str(cat)] = getattr(clf, "best_iteration", None)
        logger.info(
            "[%s|%s] trained %d rounds (best iteration: %s)",
            grain, cat, clf.get_booster().num_boosted_rounds(), best_iterations[str(cat)],
        )

    # Holdout predictions from each row's own series model.
    y_pred = np.zeros(len(test_y), dtype="int64")
    proba = np.zeros((len(test_y), n_classes))
    for cat in cats:
        te = (test[dimension] == cat).to_numpy()
        if te.sum() == 0:
            continue
        y_pred[te] = clfs[str(cat)].predict(test_x[te])
        proba[te] = clfs[str(cat)].predict_proba(test_x[te])

    accuracy = accuracy_score(test_y, y_pred)
    f1_macro = f1_score(test_y, y_pred, average="macro")
    f1_weighted = f1_score(test_y, y_pred, average="weighted")
    report = pd.DataFrame(
        classification_report(test_y, y_pred, target_names=names, output_dict=True)
    ).T
    logger.info(
        "[%s] holdout accuracy=%.3f f1_macro=%.3f f1_weighted=%.3f",
        grain, accuracy, f1_macro, f1_weighted,
    )

    test_out = test[["date", dimension, "units_sold"]].copy()
    test_out["actual_class_id"] = test_y.to_numpy()
    test_out["predicted_class_id"] = y_pred
    test_out["actual_class"] = [names[int(c)] for c in test_y.to_numpy()]
    test_out["predicted_class"] = [names[int(c)] for c in y_pred]
    for i, name in enumerate(names):
        test_out[f"p_{name}"] = proba[:, i]

    cm = confusion_matrix(test_y, y_pred, labels=list(range(n_classes)))

    # All-data refit per series (capped at the best holdout iteration) + the
    # next-day class forecast — same construction as the notebook.
    future_features = _next_day_frame(featured, dimension, end_date)
    full_x, future_x = select_model_features(
        featured, future_features, [dimension], features=feature_names
    )
    final_clfs: dict[str, XGBClassifier] = {}
    next_classes = np.zeros(len(future_x), dtype="int64")
    next_proba = np.zeros((len(future_x), n_classes))
    for cat in cats:
        mask = (featured[dimension] == cat).to_numpy()
        fm = (future_features[dimension] == cat).to_numpy()
        clf_final = build_demand_classifier(n_classes)
        if settings.model.early_stopping_rounds is not None:
            clf_final.set_params(early_stopping_rounds=None)
            if best_iterations.get(str(cat)) is not None:
                clf_final.set_params(n_estimators=best_iterations[str(cat)] + 1)
        clf_final.fit(
            full_x[mask],
            full_y.to_numpy()[mask],
            verbose=settings.forecasting.log_every_n_rounds,
        )
        final_clfs[str(cat)] = clf_final
        if fm.sum() > 0:
            next_classes[fm] = clf_final.predict(future_x[fm])
            next_proba[fm] = clf_final.predict_proba(future_x[fm])

    next_day = future_features[["date", dimension]].copy()
    next_day["predicted_class_id"] = next_classes
    next_day["predicted_class"] = [names[int(c)] for c in next_classes]
    for i, name in enumerate(names):
        next_day[f"p_{name}"] = next_proba[:, i]

    return {
        "grain": grain,
        "dimension": dimension,
        "class_names": names,
        "n_classes": n_classes,
        "bin_edges": bin_edges,
        "feature_names": feature_names,
        "test_out": test_out,
        "confusion_matrix": cm,
        "metrics": {"accuracy": accuracy, "f1_macro": f1_macro, "f1_weighted": f1_weighted},
        "classification_report": report,
        "best_iterations": best_iterations,
        "next_day": next_day.sort_values(dimension),
        "final_clfs": final_clfs,
        "split": {
            "end_date": end_date,
            "train_end": train["date"].max(),
            "test_start": test["date"].min(),
            "test_end": test["date"].max(),
        },
    }


def _next_day_frame(featured: pd.DataFrame, dimension: str, end_date: pd.Timestamp) -> pd.DataFrame:
    """Future frame for end_date + 1 day (units_sold unknown), with time features."""
    future = (
        featured.groupby([dimension], sort=False, observed=True, dropna=False)
        .tail(1)[[dimension]]
        .copy()
    )
    future["date"] = end_date + pd.Timedelta(days=1)
    future["units_sold"] = np.nan
    history = featured[["date", dimension, "units_sold"]]
    future_features = add_time_features(
        pd.concat([history, future], ignore_index=True), [dimension]
    )
    return future_features.loc[future_features["date"] == end_date + pd.Timedelta(days=1)].copy()


def predict_next_day_classes(
    featured: pd.DataFrame,
    dimension: str,
    end_date: pd.Timestamp,
    payload: dict[str, Any],
) -> pd.DataFrame:
    """Next-day demand classes per series from a saved classification payload."""
    names: list[str] = payload["class_names"]
    feature_names: list[str] = payload["feature_names"]
    models: dict[str, XGBClassifier] = payload["targets"]["point"]["models"]
    future_features = _next_day_frame(featured, dimension, end_date)
    _, future_x = select_model_features(
        featured, future_features, [dimension], features=feature_names
    )
    next_classes = np.zeros(len(future_x), dtype="int64")
    next_proba = np.zeros((len(future_x), len(names)))
    for cat, clf in models.items():
        fm = (future_features[dimension] == cat).to_numpy()
        if fm.sum() == 0:
            continue
        next_classes[fm] = clf.predict(future_x[fm])
        next_proba[fm] = clf.predict_proba(future_x[fm])
    out = future_features[["date", dimension]].copy()
    out["predicted_class_id"] = next_classes
    out["predicted_class"] = [names[int(c)] for c in next_classes]
    for i, name in enumerate(names):
        out[f"p_{name}"] = next_proba[:, i]
    return out.sort_values(dimension)


@asset(group_name="sales_forecasting")
def demand_classification_evaluation(
    context: AssetExecutionContext,
    forecast_daily_sales: dict[str, pd.DataFrame],
    forecast_daily_supply_features: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Train + evaluate the demand classifier (one model per series) and write outputs.

    Consumes the same upstream assets as the regressor. Writes the holdout
    predictions, metrics, summary JSON, the three figures (global confusion
    matrix, per-category confusion matrices, class time series), and persists
    the all-data refit to the model store for ``demand_classification_inference``.
    """
    if not settings.classification.enabled:
        context.log.warning("[classification] enabled=false — nothing to do")
        return Output(value={"skipped": "classification.enabled=false"},
                      metadata={"skipped": "classification.enabled=false"})

    grain = settings.classification.grain
    scopes = dict(_resolve_scopes(forecast_daily_sales["daily_sales"]))
    dimensions = scopes.get(grain, [grain])
    dimension = dimensions[0]
    daily_sales = forecast_daily_sales["daily_sales"]
    pp_features = forecast_daily_sales["pp_daily_features"]
    supply_features = forecast_daily_supply_features
    run_stamp = _run_stamp(context)
    names = class_names()

    featured = prepare_grain_features(
        daily_sales, pp_features, supply_features, grain, dimensions,
        concept_lookback_days=CONCEPT_LOOKBACK_DAYS,
        max_rows=settings.forecasting.max_rows_panel,
    )
    context.log.info(
        "[%s] classification panel: %d rows, %d series, %d classes",
        grain, len(featured), featured[dimension].nunique(), len(names),
    )

    result = train_demand_classification(
        featured, dimension, grain, holdout_days=settings.forecasting.holdout_days
    )

    output_dir = _output_dir(context)
    figures_dir = output_dir / settings.forecasting.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    test_out = result["test_out"]
    test_out["run_timestamp"] = run_stamp["run_timestamp"]
    test_out["run_id"] = run_stamp["run_id"]
    test_out.to_parquet(output_dir / "classification_predictions.parquet", index=False)

    metrics_df = result["classification_report"].reset_index(names="class")
    metrics_df.to_csv(output_dir / "classification_metrics.csv")
    summary = {
        "run_timestamp": run_stamp["run_timestamp"],
        "run_id": run_stamp["run_id"],
        "grain": grain,
        "n_classes": result["n_classes"],
        "class_names": names,
        "holdout_days": settings.forecasting.holdout_days,
        **result["metrics"],
        "best_iterations": result["best_iterations"],
        "split": {k: str(v) for k, v in result["split"].items()},
        "output_dir": str(output_dir),
    }
    (output_dir / "classification_run_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    cm = result["confusion_matrix"]
    fig_global = build_confusion_matrix_figure(
        cm, names,
        title=f"[{grain}] demand-class confusion matrix on the holdout "
              f"(accuracy {result['metrics']['accuracy']:.1%})",
    )
    fig_per_cat = build_per_category_confusion_matrices_figure(
        test_out, dimension, names, grain=grain
    )
    fig_ts = build_class_timeseries_figure(test_out, dimension, names, grain=grain)
    figure_paths = []
    for stem, fig in [
        ("confusion_matrix", fig_global),
        ("confusion_matrix_per_category", fig_per_cat),
        ("demand_class_timeseries", fig_ts),
    ]:
        path = figures_dir / f"{_figure_stem(stem, grain)}.html"
        fig.write_html(path, include_plotlyjs="cdn")
        figure_paths.append(str(path))
        context.log.info("[%s] wrote figure %s", grain, path)

    # Persist the all-data refit (one classifier per series) for inference.
    model_name = classification_model_name()
    payload = {
        "feature_names": result["feature_names"],
        "class_names": names,
        "bin_edges": {k: v.tolist() for k, v in result["bin_edges"].items()},
        "targets": {
            "point": {
                "models": result["final_clfs"],
                "best_iterations": result["best_iterations"],
            }
        },
    }
    metadata = {
        "model_type": "demand_classification",
        "grain": grain,
        "dimension": dimension,
        "n_classes": result["n_classes"],
        "class_names": names,
        "metrics": result["metrics"],
        "data": {k: str(v) for k, v in result["split"].items()},
        # list_model_versions expects a dict here (it calls .keys()).
        "targets": {"point": {"n_series_models": len(result["final_clfs"])}},
    }
    pointer = save_model_version(
        settings.paths.model_storage_dir,
        model_name,
        run_timestamp=run_stamp["run_timestamp"],
        run_id=run_stamp["run_id"],
        payload=payload,
        metadata=metadata,
    )
    context.log.info("[%s] saved classification model version %s", grain, pointer["version"])

    return Output(
        value={
            "grain": grain,
            "test_out": result["test_out"],
            "next_day": result["next_day"],
            "metrics": result["metrics"],
            "confusion_matrix": cm,
            "saved_model": pointer,
            "figure_paths": figure_paths,
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
        metadata={
            "grain": grain,
            "n_classes": result["n_classes"],
            "holdout_rows": int(len(result["test_out"])),
            "accuracy": result["metrics"]["accuracy"],
            "f1_macro": result["metrics"]["f1_macro"],
            "figures": len(figure_paths),
            "model_version": pointer["version"],
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
    )


@asset(group_name="sales_forecasting")
def demand_classification_inference(
    context: AssetExecutionContext,
    forecast_daily_sales: dict[str, pd.DataFrame],
    forecast_daily_supply_features: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Serve the saved demand-classification model: next-horizon class per series.

    Rebuilds the featured panel through the SAME preparation as training, loads
    the configured model version (``[inference].model_version``), predicts
    ``[inference].horizon_days`` days ahead (each predicted day is fed back as
    history for the next, so lag features stay consistent), and writes
    ``<inference_output_dir>/<model>/<period>/<run_folder>/{predictions.parquet,metadata.json}``.
    """
    if not settings.classification.enabled:
        context.log.warning("[classification] enabled=false — nothing to do")
        return Output(value={"skipped": "classification.enabled=false"},
                      metadata={"skipped": "classification.enabled=false"})

    grain = settings.classification.grain
    scopes = dict(_resolve_scopes(forecast_daily_sales["daily_sales"]))
    dimensions = scopes.get(grain, [grain])
    dimension = dimensions[0]
    model_name = classification_model_name()
    run_stamp = _run_stamp(context)
    horizon_days = settings.inference.horizon_days
    version_ref = settings.inference.model_version

    versions = list_model_versions(settings.paths.model_storage_dir, model_name)
    if not versions:
        context.log.warning(
            "[%s] no saved model version under %s — skipping (train first)",
            model_name, settings.paths.model_storage_dir / model_name,
        )
        return Output(value={"skipped": "no saved model version"},
                      metadata={"skipped": "no saved model version"})

    payload, metadata = load_model(
        settings.paths.model_storage_dir, model_name, version_ref
    )
    context.log.info("[%s] serving version %s", model_name, metadata["version"])

    featured = prepare_grain_features(
        forecast_daily_sales["daily_sales"],
        forecast_daily_sales["pp_daily_features"],
        forecast_daily_supply_features,
        grain, dimensions,
        concept_lookback_days=CONCEPT_LOOKBACK_DAYS,
        max_rows=settings.forecasting.max_rows_panel,
    )
    end_date = featured["date"].max()

    # Recursive horizon: predict day h, feed the predicted class back so the
    # next day's lag features reflect the predicted demand level.
    history = featured.copy()
    out_rows: list[pd.DataFrame] = []
    for h in range(1, horizon_days + 1):
        future_features = _next_day_frame(history, dimension, history["date"].max())
        _, future_x = select_model_features(
            history, future_features, [dimension], features=payload["feature_names"]
        )
        names: list[str] = payload["class_names"]
        models: dict[str, XGBClassifier] = payload["targets"]["point"]["models"]
        next_classes = np.zeros(len(future_x), dtype="int64")
        next_proba = np.zeros((len(future_x), len(names)))
        for cat, clf in models.items():
            fm = (future_features[dimension] == cat).to_numpy()
            if fm.sum() == 0:
                continue
            next_classes[fm] = clf.predict(future_x[fm])
            next_proba[fm] = clf.predict_proba(future_x[fm])
        row = future_features[["date", dimension]].copy()
        row["predicted_class_id"] = next_classes
        row["predicted_class"] = [names[int(c)] for c in next_classes]
        for i, name in enumerate(names):
            row[f"p_{name}"] = next_proba[:, i]
        out_rows.append(row)
        # Feed back as pseudo-history with the predicted class's bin midpoint.
        bin_edges = payload["bin_edges"]
        fed = future_features.copy()
        fed["units_sold"] = [
            _bin_midpoint(bin_edges.get(str(cat), np.array([0.0])), int(cid))
            for cat, cid in zip(fed[dimension], next_classes)
        ]
        history = pd.concat([history, fed], ignore_index=True)

    predictions = pd.concat(out_rows, ignore_index=True)
    predictions.insert(0, "grain", grain)
    period = f"{predictions['date'].min():%Y-%m-%d}_to_{predictions['date'].max():%Y-%m-%d}"
    out_root = settings.paths.inference_output_dir / model_name / period
    out_dir = _unique_run_folder(out_root, run_stamp)
    predictions.to_parquet(out_dir / "predictions.parquet", index=False)
    run_meta = {
        "run_id": run_stamp["run_id"],
        "run_timestamp": run_stamp["run_timestamp"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": model_name,
        "model_version": metadata["version"],
        "model_run_id": metadata.get("run_id"),
        "period": period,
        "horizon_days": horizon_days,
        "n_classes": len(payload["class_names"]),
        "class_names": payload["class_names"],
        "rows": int(len(predictions)),
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(run_meta, indent=2, default=str), encoding="utf-8"
    )
    pointer_file = settings.paths.inference_output_dir / model_name / "latest.json"
    pointer_file.parent.mkdir(parents=True, exist_ok=True)
    pointer_file.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "period": period,
                "run_folder": out_dir.name,
                "run_id": run_stamp["run_id"],
                "run_timestamp": run_stamp["run_timestamp"],
                "model_version": metadata["version"],
                "output_dir": str(out_dir),
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    context.log.info("[%s] predictions -> %s", model_name, out_dir)
    return Output(
        value={
            "model_name": model_name,
            "predictions": predictions,
            "output_dir": str(out_dir),
            "period": period,
            "model_version": metadata["version"],
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
        metadata={
            "model_name": model_name,
            "model_version": metadata["version"],
            "period": period,
            "rows": int(len(predictions)),
            "horizon_days": horizon_days,
            "output_dir": str(out_dir),
            "run_id": run_stamp["run_id"],
        },
    )


def _bin_midpoint(edges: np.ndarray, class_id: int) -> float:
    """Representative units_sold for a predicted class (bin midpoint)."""
    edges = np.asarray(edges, dtype="float64")
    if class_id <= 0:
        return float(edges[0] / 2) if len(edges) else 0.0
    if class_id >= len(edges):
        return float(edges[-1] + 1.0) if len(edges) else 1.0
    return float((edges[class_id - 1] + edges[class_id]) / 2)
