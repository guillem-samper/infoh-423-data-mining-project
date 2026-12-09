"""Demand-classification assets: train, evaluate, and serve demand classes.

Mirrors ``notebooks/demand_classification_main_category.ipynb`` in production.
Two variants are trained per run, both persisted to the model store and both
served by inference:

* ``global`` — ONE pooled XGBClassifier over all series
  (model name ``demand_classification_<grain>``).
* ``per_series`` — ONE XGBClassifier per series / main category
  (model name ``demand_classification_<grain>_per_series``).

Configuration comes from ``[classification]`` in config.toml: ``enabled``
master switch, ``grains``, default ``n_classes``/``class_names`` (labels
0..n_classes-1, lowest demand first) with optional per-grain overrides in
``[classification.per_grain.<grain>]``, and the full ``xgboost_parameters``
table. Labels are per-series quantile bands with bin edges computed from the
TRAINING split only (no holdout leakage).

Outputs of ``train_demand_classification`` (per run folder, PNG figures
under ``figures/``):

* ``classification_predictions_<variant>.parquet`` — holdout rows with
  actual/predicted class ids + names + per-class probabilities.
* ``classification_metrics_<variant>.csv`` — per-class report.
* ``classification_run_summary.json`` — metrics for both variants.
* ``figures/confusion_matrix_<variant>.png`` — global confusion matrix.
* ``figures/confusion_matrix_per_category_<variant>.png`` — one heatmap per
  category.
* ``figures/demand_class_timeseries_<variant>.png`` — actual vs predicted
  class over the holdout, one panel per category.

``infer_demand_classification`` serves both saved variants: it rebuilds
the featured panel through the SAME ``prepare_grain_features`` path as
training and predicts ``[inference].horizon_days`` days ahead recursively,
writing ``<inference_output_dir>/<model>/<period>/<run_folder>/``.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dagster import AssetExecutionContext, Output, asset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from xgboost import XGBClassifier

from dagster_data_mining.defs.sales_forecasting.assets import (
    CONCEPT_LOOKBACK_DAYS,
    _figure_stem,
    _output_dir,
    _resolve_scopes,
    _run_stamp,
)
from dagster_data_mining.defs.sales_forecasting.data_preparation import (
    build_pickup_point_static_features,
    prepare_grain_features,
)
from dagster_data_mining.defs.sales_forecasting.feature_engineering import (
    add_time_features,
)
from dagster_data_mining.defs.sales_forecasting.inference import _unique_run_folder
from dagster_data_mining.defs.sales_forecasting.model import (
    carry_static_columns,
    compute_temporal_cutoff,
    select_model_features,
    split_temporal_train_test,
)
from dagster_data_mining.defs.sales_forecasting.model_store import (
    list_model_versions,
    load_model,
    save_model_version,
)
from dagster_data_mining.defs.sales_forecasting.mpl_viz import (
    mpl_class_timeseries_figure,
    mpl_confusion_matrix_figure,
    mpl_per_category_confusion_figure,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

VARIANTS = ("global", "per_series")


class _ConstantClassifier:
    """Fallback for series whose training rows collapse to ONE demand class.

    Behaves like a fitted local-label classifier: predict() returns local id 0
    and predict_proba() a single 1.0 column, so the usual class-map arithmetic
    (classes[predict] / proba[:, classes]) yields the constant global class.
    """

    def __init__(self, n_classes: int):
        self.n_classes = n_classes

    def predict(self, x) -> np.ndarray:
        return np.zeros(len(x), dtype="int64")

    def predict_proba(self, x) -> np.ndarray:
        return np.ones((len(x), 1))

    def get_booster(self):
        class _B:
            def num_boosted_rounds(self):
                return 0

        return _B()


def classification_model_name(grain: str, variant: str) -> str:
    """Model-store name per grain+variant, e.g. ``demand_classification_main_category``."""
    base = f"demand_classification_{grain}"
    return base if variant == "global" else f"{base}_per_series"


def class_names(grain: str) -> list[str]:
    """Display names for the grain's demand classes (per_grain override or default)."""
    return settings.classification.classes_for(grain)[1]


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
    """Per-series quantile bin edges from the TRAINING split only.

    Also includes a ``"__global__"`` entry (quantiles over ALL training rows)
    used for series with no training rows at all (e.g. a newly opened pickup
    point whose first sales fall inside the holdout).
    """
    quantiles = [i / n_classes for i in range(1, n_classes)]
    edges = {
        str(cat): grp["units_sold"].quantile(quantiles).to_numpy()
        for cat, grp in train.groupby(dimension, observed=True)
    }
    edges["__global__"] = train["units_sold"].quantile(quantiles).to_numpy()
    return edges


def assign_demand_classes(
    panel: pd.DataFrame, bin_edges: dict[str, np.ndarray], dimension: str
) -> pd.Series:
    """Class label 0..n_classes-1 per row, using its series' training-only edges.

    Series missing from ``bin_edges`` (no training rows) use the
    ``"__global__"`` edges.
    """
    labels = pd.Series(0, index=panel.index, dtype="int64")
    for cat, idx in panel.groupby(
        dimension, observed=True, dropna=False
    ).indices.items():
        edges = bin_edges.get(str(cat), bin_edges["__global__"])
        labels.iloc[idx] = np.digitize(panel["units_sold"].iloc[idx].to_numpy(), edges)
    return labels.astype("int64")


def _next_day_frame(
    featured: pd.DataFrame, dimension: str, end_date: pd.Timestamp
) -> pd.DataFrame:
    """Future frame for end_date + 1 day (units_sold unknown), with time features.

    Carries ALL featured columns (not just the target): ``add_time_features``
    recomputes the lagged context (po_*, mc_*, supply, ...) for the future
    row from the history, so those features stay available at prediction
    time — same construction as ``model.generate_next_day_forecasts``.
    """
    future = (
        featured.groupby([dimension], sort=False, observed=True, dropna=False)
        .tail(1)[[dimension]]
        .copy()
    )
    future["date"] = end_date + pd.Timedelta(days=1)
    future["units_sold"] = np.nan
    future = carry_static_columns(featured, future, [dimension])
    history = featured.copy()
    future_features = add_time_features(
        pd.concat([history, future], ignore_index=True), [dimension]
    )
    return future_features.loc[
        future_features["date"] == end_date + pd.Timedelta(days=1)
    ].copy()


def train_demand_classification(
    featured: pd.DataFrame,
    dimension: str,
    grain: str,
    *,
    holdout_days: int,
    variant: str = "per_series",
) -> dict[str, Any]:
    """Train one classifier (global) or one per series (per_series); evaluate on holdout.

    Returns the holdout frame (actual/predicted class ids + names +
    probabilities), metrics, per-class report, confusion matrix, bin edges,
    feature names, the fitted holdout models, best iterations, and the
    all-data refit models + next-day predictions.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    n_classes, names = settings.classification.classes_for(grain)
    end_date, train, test = split_temporal_train_test(featured, grain, holdout_days)
    if not train["date"].max() < test["date"].min():
        raise ValueError(
            f"{grain}: holdout overlaps training data; refusing leaky split."
        )

    bin_edges = demand_bin_edges(train, dimension, n_classes)
    train_y = assign_demand_classes(train, bin_edges, dimension)
    test_y = assign_demand_classes(test, bin_edges, dimension)
    full_y = assign_demand_classes(featured, bin_edges, dimension)

    train_x, test_x = select_model_features(train, test, [dimension])
    feature_names = [c for c in train_x.columns]

    def _remap_classes(rows_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map labels to a contiguous 0..k-1 space if needed.

        Quantile bin edges can collapse on ties, leaving a series (e.g. a
        small pickup point) with fewer than n_classes distinct labels in its
        training rows; XGBClassifier requires y to be exactly 0..num_class-1.
        Returns (local_y, classes) where classes maps local ids back to the
        global class ids.
        """
        classes = np.unique(rows_y)
        if np.array_equal(classes, np.arange(n_classes)):
            return rows_y, classes
        return np.searchsorted(classes, rows_y), classes

    def _fit(rows_x, rows_y, eval_x=None, eval_y=None) -> tuple[Any, np.ndarray]:
        local_y, classes = _remap_classes(rows_y)
        if len(classes) < 2:
            # single-class series (all-tie quantile bins): nothing to learn
            return _ConstantClassifier(n_classes), classes
        clf = build_demand_classifier(len(classes))
        eval_set = [(rows_x, local_y)]
        if eval_x is not None and len(eval_x):
            in_range = np.isin(eval_y, classes)
            if in_range.any():
                eval_set.append(
                    (eval_x[in_range], np.searchsorted(classes, eval_y[in_range]))
                )
        clf.fit(
            rows_x,
            local_y,
            eval_set=eval_set,
            verbose=settings.forecasting.log_every_n_rounds,
        )
        return clf, classes

    def _predict(clf, x, classes):
        classes = np.asarray(classes).ravel()
        n = len(x)
        raw = np.asarray(clf.predict(x))
        # XGBClassifier.predict is 1D for num_class>2 but can return the
        # per-class matrix for num_class=2 — take argmax in that case.
        local_pred = raw.argmax(axis=1) if raw.ndim == 2 else raw.reshape(-1)
        local_pred = local_pred.astype("int64")
        pred = classes[local_pred]
        proba = np.zeros((n, n_classes))
        proba[:, classes] = np.asarray(clf.predict_proba(x)).reshape(n, len(classes))
        return pred, proba

    if variant == "global":
        tr_y = train_y.to_numpy()
        te_y = test_y.to_numpy()
        clf, _classes = _fit(train_x, tr_y, test_x, te_y)
        clfs = {"__global__": clf}
        best_iterations = {"__global__": getattr(clf, "best_iteration", None)}
        y_pred, proba = _predict(clf, test_x, _classes)
    else:
        # Hybrid per-series rule (same as the regressor): a dedicated
        # classifier only for series with >= per_series_min_train_days
        # training rows; shorter series are served by the pooled fallback
        # ("__global__"), trained here on ALL training rows.
        min_days = settings.model.per_series_min_train_days
        train_counts = train.groupby(dimension, observed=True).size()
        cats = sorted(train[dimension].unique())
        eligible = [
            c for c in cats if min_days <= 0 or int(train_counts.get(c, 0)) >= min_days
        ]
        skipped_cats = [c for c in cats if c not in eligible]
        fb_clf, fb_classes = _fit(
            train_x, train_y.to_numpy(), test_x, test_y.to_numpy()
        )
        clfs: dict[str, Any] = {"__global__": fb_clf}
        best_iterations: dict[str, int | None] = {
            "__global__": getattr(fb_clf, "best_iteration", None)
        }
        y_pred = np.zeros(len(test_y), dtype="int64")
        proba = np.zeros((len(test_y), n_classes))
        for cat in cats:
            te = (test[dimension] == cat).to_numpy()
            if cat in eligible:
                tr = (train[dimension] == cat).to_numpy()
                clf, classes = _fit(
                    train_x[tr],
                    train_y.to_numpy()[tr],
                    test_x[te] if te.sum() else None,
                    test_y.to_numpy()[te] if te.sum() else None,
                )
                clfs[str(cat)] = clf
                best_iterations[str(cat)] = getattr(clf, "best_iteration", None)
                logger.info(
                    "[%s|%s|%s] trained %d rounds (best iteration: %s)",
                    grain,
                    variant,
                    cat,
                    clf.get_booster().num_boosted_rounds(),
                    best_iterations[str(cat)],
                )
            else:
                clf, classes = fb_clf, fb_classes
                best_iterations[str(cat)] = None
                logger.info(
                    "[%s|%s|%s] only %d training days (< %d); pooled fallback "
                    "serves its %d holdout rows",
                    grain,
                    variant,
                    cat,
                    int(train_counts.get(cat, 0)),
                    min_days,
                    int(te.sum()),
                )
            if te.sum() > 0:
                y_pred[te], proba[te] = _predict(clf, test_x[te], classes)

    accuracy = accuracy_score(test_y, y_pred)
    f1_macro = f1_score(test_y, y_pred, average="macro")
    f1_weighted = f1_score(test_y, y_pred, average="weighted")
    report = pd.DataFrame(
        classification_report(test_y, y_pred, target_names=names, output_dict=True)
    ).T
    logger.info(
        "[%s|%s] holdout accuracy=%.3f f1_macro=%.3f f1_weighted=%.3f",
        grain,
        variant,
        accuracy,
        f1_macro,
        f1_weighted,
    )

    test_out = test[["date", dimension, "units_sold"]].copy()
    test_out["actual_class_id"] = test_y.to_numpy()
    test_out["predicted_class_id"] = y_pred
    test_out["actual_class"] = [names[int(c)] for c in test_y.to_numpy()]
    test_out["predicted_class"] = [names[int(c)] for c in y_pred]
    for i, name in enumerate(names):
        test_out[f"p_{name}"] = proba[:, i]

    cm = confusion_matrix(test_y, y_pred, labels=list(range(n_classes)))

    # All-data refit (capped at the best holdout iteration) + next-day classes.
    future_features = _next_day_frame(featured, dimension, end_date)
    full_x, future_x = select_model_features(
        featured, future_features, [dimension], features=feature_names
    )
    final_clfs: dict[str, XGBClassifier] = {}
    next_classes = np.zeros(len(future_x), dtype="int64")
    next_proba = np.zeros((len(future_x), n_classes))
    final_class_maps: dict[str, np.ndarray] = {}
    if variant == "global":
        local_full_y, classes_f = _remap_classes(full_y.to_numpy())
        if len(classes_f) < 2:
            clf_final = _ConstantClassifier(n_classes)
            final_clfs["__global__"] = clf_final
            final_class_maps["__global__"] = classes_f
            next_classes[:], next_proba[:] = _predict(clf_final, future_x, classes_f)
            _skip_global_refit = True
        else:
            _skip_global_refit = False
        if not _skip_global_refit:
            clf_final = build_demand_classifier(len(classes_f))
            if settings.model.early_stopping_rounds is not None:
                clf_final.set_params(early_stopping_rounds=None)
                bi = best_iterations.get("__global__")
                if bi is not None:
                    clf_final.set_params(n_estimators=bi + 1)
            clf_final.fit(
                full_x, local_full_y, verbose=settings.forecasting.log_every_n_rounds
            )
            final_clfs["__global__"] = clf_final
            final_class_maps["__global__"] = classes_f
            next_classes[:], next_proba[:] = _predict(clf_final, future_x, classes_f)
    else:
        # Hybrid per-series rule: dedicated all-data refit only for series
        # with >= per_series_min_train_days days; the pooled fallback
        # ("__global__") is refit on ALL data and serves the rest.
        min_days = settings.model.per_series_min_train_days
        full_counts = featured.groupby(dimension, observed=True).size()
        fb_local_y, fb_classes = _remap_classes(full_y.to_numpy())
        if len(fb_classes) < 2:
            fb_final = _ConstantClassifier(n_classes)
        else:
            fb_final = build_demand_classifier(len(fb_classes))
            if settings.model.early_stopping_rounds is not None:
                fb_final.set_params(early_stopping_rounds=None)
            fb_final.fit(
                full_x, fb_local_y, verbose=settings.forecasting.log_every_n_rounds
            )
        final_clfs["__global__"] = fb_final
        final_class_maps["__global__"] = fb_classes
        next_classes[:], next_proba[:] = _predict(fb_final, future_x, fb_classes)
        for cat in sorted(featured[dimension].unique()):
            mask = (featured[dimension] == cat).to_numpy()
            fm = (future_features[dimension] == cat).to_numpy()
            if min_days > 0 and int(full_counts.get(cat, 0)) < min_days:
                # short-history series: keep the pooled fallback predictions
                logger.info(
                    "[%s|%s|%s] %d days (< %d); pooled fallback serves it",
                    grain,
                    variant,
                    cat,
                    int(full_counts.get(cat, 0)),
                    min_days,
                )
                continue
            local_full_y, classes_f = _remap_classes(full_y.to_numpy()[mask])
            if len(classes_f) < 2:
                clf_final = _ConstantClassifier(n_classes)
                final_clfs[str(cat)] = clf_final
                final_class_maps[str(cat)] = classes_f
                if fm.sum() > 0:
                    next_classes[fm], next_proba[fm] = _predict(
                        clf_final, future_x[fm], classes_f
                    )
                continue
            clf_final = build_demand_classifier(len(classes_f))
            if settings.model.early_stopping_rounds is not None:
                clf_final.set_params(early_stopping_rounds=None)
                bi = best_iterations.get(str(cat))
                if bi is not None:
                    clf_final.set_params(n_estimators=bi + 1)
            clf_final.fit(
                full_x[mask],
                local_full_y,
                verbose=settings.forecasting.log_every_n_rounds,
            )
            final_clfs[str(cat)] = clf_final
            final_class_maps[str(cat)] = classes_f
            if fm.sum() > 0:
                next_classes[fm], next_proba[fm] = _predict(
                    clf_final, future_x[fm], classes_f
                )

    next_day = future_features[["date", dimension]].copy()
    next_day["predicted_class_id"] = next_classes
    next_day["predicted_class"] = [names[int(c)] for c in next_classes]
    for i, name in enumerate(names):
        next_day[f"p_{name}"] = next_proba[:, i]

    return {
        "grain": grain,
        "variant": variant,
        "dimension": dimension,
        "class_names": names,
        "n_classes": n_classes,
        "bin_edges": bin_edges,
        "feature_names": feature_names,
        "test_out": test_out,
        "confusion_matrix": cm,
        "metrics": {
            "accuracy": accuracy,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
        },
        "classification_report": report,
        "best_iterations": best_iterations,
        "next_day": next_day.sort_values(dimension),
        "final_clfs": final_clfs,
        "final_class_maps": {k: v.tolist() for k, v in final_class_maps.items()},
        "split": {
            "end_date": end_date,
            "train_end": train["date"].max(),
            "test_start": test["date"].min(),
            "test_end": test["date"].max(),
        },
    }


def _bin_midpoint(edges, class_id: int) -> float:
    """Representative units_sold for a predicted class (bin midpoint)."""
    edges = np.asarray(edges, dtype="float64")
    if class_id <= 0:
        return float(edges[0] / 2) if len(edges) else 0.0
    if class_id >= len(edges):
        return float(edges[-1] + 1.0) if len(edges) else 1.0
    return float((edges[class_id - 1] + edges[class_id]) / 2)


def predict_horizon_classes(
    featured: pd.DataFrame,
    dimension: str,
    payload: dict[str, Any],
    *,
    horizon_days: int,
) -> pd.DataFrame:
    """Recursively predict ``horizon_days`` demand classes per series."""
    names: list[str] = payload["class_names"]
    feature_names: list[str] = payload["feature_names"]
    point_target = payload["targets"]["point"]
    models: dict[str, XGBClassifier] = point_target["models"]
    model_classes: dict[str, np.ndarray] = {
        k: np.asarray(v) for k, v in point_target.get("classes", {}).items()
    }
    bin_edges = payload["bin_edges"]
    history = featured.copy()
    out_rows: list[pd.DataFrame] = []
    for _ in range(1, horizon_days + 1):
        future_features = _next_day_frame(history, dimension, history["date"].max())
        _, future_x = select_model_features(
            history, future_features, [dimension], features=feature_names
        )
        next_classes = np.zeros(len(future_x), dtype="int64")
        next_proba = np.zeros((len(future_x), len(names)))
        next_units = np.zeros(len(future_x), dtype="float64")
        # Hybrid routing: each series uses its dedicated model when present,
        # otherwise the pooled "__global__" fallback (short history / unseen).
        fallback = models.get("__global__")
        for cat in future_features[dimension].unique():
            fm = (future_features[dimension] == cat).to_numpy()
            if fm.sum() == 0:
                continue
            clf = models.get(str(cat), fallback)
            if clf is None:
                continue
            classes = np.asarray(
                model_classes.get(
                    str(cat), model_classes.get("__global__", np.arange(len(names)))
                )
            ).ravel()
            raw = np.asarray(clf.predict(future_x[fm]))
            local = (raw.argmax(axis=1) if raw.ndim == 2 else raw.reshape(-1)).astype(
                "int64"
            )
            m = int(fm.sum())
            next_classes[fm] = classes[local]
            # np.ix_ with the row indices: next_proba[fm] would be a copy, so a
            # chained assignment would silently drop the probabilities.
            proba = np.zeros((m, len(names)))
            proba[:, classes] = np.asarray(clf.predict_proba(future_x[fm])).reshape(
                m, len(classes)
            )
            next_proba[np.ix_(np.flatnonzero(fm), np.arange(len(names)))] = proba
            # Expected units: probability-weighted midpoints of the series' bins.
            edges = np.asarray(
                bin_edges.get(str(cat), bin_edges.get("__global__", np.array([0.0]))),
                dtype="float64",
            )
            midpoints = np.array([_bin_midpoint(edges, c) for c in range(len(names))])
            next_units[fm] = proba @ midpoints
        row = future_features[["date", dimension]].copy()
        row["predicted_class_id"] = next_classes
        row["predicted_class"] = [names[int(c)] for c in next_classes]
        for i, name in enumerate(names):
            row[f"p_{name}"] = next_proba[:, i]
        row["predicted_units"] = next_units
        out_rows.append(row)
        fed = future_features.copy()
        fed["units_sold"] = [
            _bin_midpoint(
                bin_edges.get(str(cat), bin_edges.get("__global__", np.array([0.0]))),
                int(cid),
            )
            for cat, cid in zip(fed[dimension], next_classes)
        ]
        history = pd.concat([history, fed], ignore_index=True)
    return pd.concat(out_rows, ignore_index=True)


@asset(name="train_demand_classification", group_name="sales_forecasting")
def demand_classification_evaluation(
    context: AssetExecutionContext,
    prep_daily_sales: dict[str, pd.DataFrame],
    prep_supply_features: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Train + evaluate both classifier variants (global and per-series).

    Consumes the same upstream assets as the regressor. Writes holdout
    predictions, metrics, summary JSON, and PNG figures (global confusion
    matrix, per-category confusion matrices, class time series) per variant,
    and persists the all-data refits to the model store for inference.
    """
    if not settings.classification.enabled:
        context.log.warning("[classification] enabled=false — nothing to do")
        return Output(
            value={"skipped": "classification.enabled=false"},
            metadata={"skipped": "classification.enabled=false"},
        )

    run_stamp = _run_stamp(context)
    output_dir = _output_dir(context)
    figures_dir = output_dir / settings.forecasting.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "run_timestamp": run_stamp["run_timestamp"],
        "run_id": run_stamp["run_id"],
        "holdout_days": settings.forecasting.holdout_days,
        "classes": {},
        "grains": {},
        "output_dir": str(output_dir),
    }
    figure_paths: list[str] = []
    all_results: dict[str, dict[str, Any]] = {}
    saved_models: list[dict[str, Any]] = []

    for grain in settings.classification.grains:
        names = class_names(grain)
        summary["classes"][grain] = {"n_classes": len(names), "class_names": names}
        results = _train_classification_grain(
            context,
            grain,
            prep_daily_sales,
            prep_supply_features,
            run_stamp,
            output_dir,
            figures_dir,
            names,
        )
        summary["grains"][grain] = results.pop("grain_summary")
        figure_paths.extend(results.pop("figure_paths"))
        saved_models.extend(results.pop("saved_models"))
        all_results[grain] = results

    (output_dir / "classification_run_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

    return Output(
        value={
            "grains": all_results,
            "saved_models": saved_models,
            "figure_paths": figure_paths,
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
        metadata={
            "grains": {
                g: {
                    "accuracy_global": r["global"]["metrics"]["accuracy"],
                    "accuracy_per_series": r["per_series"]["metrics"]["accuracy"],
                }
                for g, r in all_results.items()
            },
            "classes": summary["classes"],
            "variants": list(VARIANTS),
            "figures": len(figure_paths),
            "models_saved": len(saved_models),
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
    )


def _train_classification_grain(
    context: AssetExecutionContext,
    grain: str,
    prep_daily_sales: dict[str, pd.DataFrame],
    prep_supply_features: pd.DataFrame,
    run_stamp: dict[str, str],
    output_dir: Path,
    figures_dir: Path,
    names: list[str],
) -> dict[str, Any]:
    """Train + evaluate both classifier variants for ONE grain.

    Writes holdout predictions, metrics and PNG figures (global confusion
    matrix, per-series confusion matrices, class time series) per variant,
    and persists the all-data refits to the model store for inference.
    """
    scopes = dict(_resolve_scopes(prep_daily_sales["daily_sales"]))
    dimensions = scopes.get(grain, [grain])
    dimension = dimensions[0]

    # History-derived per-point statics from the TRAINING window only (leak-free).
    statics_asof = compute_temporal_cutoff(
        prep_daily_sales["daily_sales"]["date"], settings.forecasting.holdout_days
    )
    pp_static = build_pickup_point_static_features(
        prep_daily_sales["pp_daily_features"], asof=statics_asof
    )
    featured = prepare_grain_features(
        prep_daily_sales["daily_sales"],
        prep_daily_sales["pp_daily_features"],
        prep_supply_features,
        grain,
        dimensions,
        po_features=prep_daily_sales.get("po_daily_features"),
        taxonomy_static=prep_daily_sales.get("category_static_features"),
        pp_static=pp_static,
        concept_lookback_days=CONCEPT_LOOKBACK_DAYS,
        max_rows=settings.forecasting.max_rows_panel,
    )
    context.log.info(
        "[%s] classification panel: %d rows, %d series, %d classes",
        grain,
        len(featured),
        featured[dimension].nunique(),
        len(names),
    )

    grain_summary: dict[str, Any] = {
        "grain": grain,
        "n_classes": len(names),
        "class_names": names,
        "holdout_days": settings.forecasting.holdout_days,
        "variants": {},
    }
    figure_paths: list[str] = []
    results: dict[str, Any] = {}
    saved_models: list[dict[str, Any]] = []

    for variant in VARIANTS:
        result = train_demand_classification(
            featured,
            dimension,
            grain,
            holdout_days=settings.forecasting.holdout_days,
            variant=variant,
        )
        tag = variant
        test_out = result["test_out"]
        test_out["run_timestamp"] = run_stamp["run_timestamp"]
        test_out["run_id"] = run_stamp["run_id"]
        test_out.to_parquet(
            output_dir / f"classification_predictions_{grain}_{tag}.parquet",
            index=False,
        )
        result["classification_report"].reset_index(names="class").to_csv(
            output_dir / f"classification_metrics_{grain}_{tag}.csv"
        )
        grain_summary["variants"][tag] = {
            **result["metrics"],
            "best_iterations": result["best_iterations"],
            "split": {k: str(v) for k, v in result["split"].items()},
        }

        figs = [
            (
                f"confusion_matrix_{tag}",
                mpl_confusion_matrix_figure(
                    result["confusion_matrix"],
                    names,
                    title=f"[{grain}|{tag}] demand-class confusion matrix on the holdout "
                    f"(accuracy {result['metrics']['accuracy']:.1%})",
                ),
            ),
            (
                f"confusion_matrix_per_category_{tag}",
                mpl_per_category_confusion_figure(
                    test_out, dimension, names, grain=grain
                ),
            ),
            (
                f"demand_class_timeseries_{tag}",
                mpl_class_timeseries_figure(test_out, dimension, names, grain=grain),
            ),
        ]
        for stem, fig in figs:
            path = figures_dir / f"{_figure_stem(stem, grain)}.png"
            fig.savefig(path, dpi=110, bbox_inches="tight")
            figure_paths.append(str(path))
            context.log.info("[%s|%s] wrote figure %s", grain, tag, path)

        model_name = classification_model_name(grain, variant)
        payload = {
            "feature_names": result["feature_names"],
            "class_names": names,
            "variant": variant,
            "bin_edges": {k: v.tolist() for k, v in result["bin_edges"].items()},
            "targets": {
                "point": {
                    "models": result["final_clfs"],
                    "best_iterations": result["best_iterations"],
                    "classes": result.get("final_class_maps", {}),
                }
            },
        }
        metadata = {
            "model_type": "demand_classification",
            "variant": variant,
            "grain": grain,
            "dimension": dimension,
            "n_classes": result["n_classes"],
            "class_names": names,
            "metrics": result["metrics"],
            "data": {k: str(v) for k, v in result["split"].items()},
            "targets": {"point": {"n_models": len(result["final_clfs"])}},
        }
        pointer = save_model_version(
            settings.paths.model_storage_dir,
            model_name,
            run_timestamp=run_stamp["run_timestamp"],
            run_id=run_stamp["run_id"],
            payload=payload,
            metadata=metadata,
        )
        saved_models.append(pointer)
        context.log.info(
            "[%s|%s] saved model version %s", grain, tag, pointer["version"]
        )
        results[tag] = {
            "test_out": result["test_out"],
            "next_day": result["next_day"],
            "metrics": result["metrics"],
            "confusion_matrix": result["confusion_matrix"],
            "saved_model": pointer,
        }

    return {
        **results,
        "grain_summary": grain_summary,
        "figure_paths": figure_paths,
        "saved_models": saved_models,
    }


@asset(name="infer_demand_classification", group_name="sales_forecasting")
def demand_classification_inference(
    context: AssetExecutionContext,
    prep_daily_sales: dict[str, pd.DataFrame],
    prep_supply_features: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Serve both saved classifier variants: next-horizon class per series.

    Rebuilds the featured panel through the SAME preparation as training, loads
    the configured model version (``[inference].model_version``) for each
    variant, predicts ``[inference].horizon_days`` days ahead recursively, and
    writes ``<inference_output_dir>/<model>/<period>/<run_folder>/{predictions.parquet,metadata.json}``.
    """
    if not settings.classification.enabled:
        context.log.warning("[classification] enabled=false — nothing to do")
        return Output(
            value={"skipped": "classification.enabled=false"},
            metadata={"skipped": "classification.enabled=false"},
        )

    run_stamp = _run_stamp(context)
    horizon_days = settings.inference.horizon_days
    version_ref = settings.inference.model_version

    results: dict[str, dict[str, Any]] = {}
    for grain in settings.classification.grains:
        scopes = dict(_resolve_scopes(prep_daily_sales["daily_sales"]))
        dimensions = scopes.get(grain, [grain])
        dimension = dimensions[0]

        featured = prepare_grain_features(
            prep_daily_sales["daily_sales"],
            prep_daily_sales["pp_daily_features"],
            prep_supply_features,
            grain,
            dimensions,
            po_features=prep_daily_sales.get("po_daily_features"),
            taxonomy_static=prep_daily_sales.get("category_static_features"),
            pp_static=build_pickup_point_static_features(
                prep_daily_sales["pp_daily_features"], asof=None
            ),
            concept_lookback_days=CONCEPT_LOOKBACK_DAYS,
            max_rows=settings.forecasting.max_rows_panel,
        )

        grain_results: dict[str, Any] = {}
        for variant in VARIANTS:
            model_name = classification_model_name(grain, variant)
            versions = list_model_versions(settings.paths.model_storage_dir, model_name)
            if not versions:
                context.log.warning(
                    "[%s] no saved model version under %s — skipping (train first)",
                    model_name,
                    settings.paths.model_storage_dir / model_name,
                )
                grain_results[variant] = {"skipped": "no saved model version"}
                continue

            payload, metadata = load_model(
                settings.paths.model_storage_dir, model_name, version_ref
            )
            context.log.info("[%s] serving version %s", model_name, metadata["version"])

            predictions = predict_horizon_classes(
                featured, dimension, payload, horizon_days=horizon_days
            )
            predictions.insert(0, "grain", grain)
            predictions.insert(1, "variant", variant)
            period = f"{predictions['date'].min():%Y-%m-%d}_to_{predictions['date'].max():%Y-%m-%d}"
            out_root = settings.paths.inference_output_dir / model_name / period
            out_dir = _unique_run_folder(out_root, run_stamp)
            predictions.to_parquet(out_dir / "predictions.parquet", index=False)
            run_meta = {
                "run_id": run_stamp["run_id"],
                "run_timestamp": run_stamp["run_timestamp"],
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "model_name": model_name,
                "variant": variant,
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
            pointer_file = (
                settings.paths.inference_output_dir / model_name / "latest.json"
            )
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
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
            context.log.info("[%s] predictions -> %s", model_name, out_dir)
            grain_results[variant] = {
                "model_name": model_name,
                "predictions": predictions,
                "output_dir": str(out_dir),
                "period": period,
                "model_version": metadata["version"],
            }

        results[grain] = grain_results

    served = [
        f"{g}|{v}"
        for g, rs in results.items()
        for v, r in rs.items()
        if "predictions" in r
    ]
    return Output(
        value={
            "grains": results,
            "run_timestamp": run_stamp["run_timestamp"],
            "run_id": run_stamp["run_id"],
        },
        metadata={
            "variants_served": served,
            "grains": list(results),
            "model_version": version_ref,
            "horizon_days": horizon_days,
            "output_dir": str(settings.paths.inference_output_dir),
            "run_id": run_stamp["run_id"],
        },
    )
