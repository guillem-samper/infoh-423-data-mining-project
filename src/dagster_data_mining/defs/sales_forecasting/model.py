import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from dagster_data_mining.defs.sales_forecasting.feature_engineering import (
    add_time_features,
    all_model_features,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

# Default model feature list: the configured numeric features plus their
# 24h-lagged copies (see feature_engineering.lag24h_feature_names).
MODEL_FEATURES = all_model_features()
QUICK_MODE = settings.forecasting.quick_mode

# Grains that train ONE model per series value instead of a single pooled
# model over all series (e.g. one XGBoost per main category rather than one
# model for all categories). Maps grain label -> the dimension column(s) that
# identify a series. The label must also be listed in
# [model].available_models (config.toml) and get a scope in
# assets._resolve_scopes.
PER_SERIES_GRAINS: dict[str, list[str]] = {
    "pickup_point_per_series": ["pickup_point"],
    "main_category_per_series": ["main_category"],
}


def is_per_series_grain(grain: str) -> bool:
    """True if the grain trains one model per series instead of one pooled model."""
    return grain in PER_SERIES_GRAINS


def _series_key(key: Any, series_dimensions: list[str]) -> str:
    """Normalize a groupby key to a stable string (single dim -> the value)."""
    if not isinstance(key, tuple):
        key = (key,)
    return "|".join("Unknown" if pd.isna(v) else str(v) for v in key)


class PerSeriesXGBRegressor:
    """One fitted XGBRegressor per series value of a per-series grain.

    Presents the same surface the pipeline uses for a single estimator
    (``predict`` / ``feature_names_in_`` / ``get_params``) so it plugs into
    refit, model-store persistence and inference unchanged: ``predict``
    routes each row to the model of its series (the series dimension columns
    are stripped first, since the per-series models are trained without them).
    """

    def __init__(
        self,
        series_dimensions: list[str],
        models: dict[str, XGBRegressor],
        feature_names: list[str],
        fallback_model: Any = None,
    ) -> None:
        self.series_dimensions = list(series_dimensions)
        self.models = dict(models)
        self.feature_names_in_ = np.asarray(feature_names, dtype=object)
        # Fallback for series without their own model — short-history series
        # (below per_series_min_train_days) or series never seen at training
        # time. When set, this is the POOLED model (trained with the series
        # dimension as a categorical feature), which borrows strength across
        # all series; otherwise the model of the largest training series.
        self.fallback_model = fallback_model
        self.default_model = next(iter(self.models.values()))

    def series_keys(self, frame: pd.DataFrame) -> pd.Series:
        """Series key of each row, derived from the dimension column(s)."""
        dims = self.series_dimensions
        if len(dims) == 1:
            return frame[dims[0]].astype("string").fillna("Unknown")
        return frame[dims].astype("string").fillna("Unknown").agg("|".join, axis=1)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict row-wise, routing each row to its series' model.

        Rows whose series has no dedicated model (short history below
        ``per_series_min_train_days``, or unseen at training time) go to the
        pooled ``fallback_model`` when set, else to the largest-series model.
        """
        keys = self.series_keys(X)
        out = np.full(len(X), np.nan, dtype="float64")
        warned = False
        for key in keys.unique():
            mask = (keys == key).to_numpy()
            model = self.models.get(str(key))
            if model is None:
                if not warned:
                    logger.warning(
                        "[per-series] series %r has no dedicated model at "
                        "predict time; using the %s",
                        key,
                        "pooled fallback model"
                        if self.fallback_model is not None
                        else "default (largest-series) model",
                    )
                    warned = True
                model = (
                    self.fallback_model
                    if self.fallback_model is not None
                    else self.default_model
                )
            # The fallback is trained WITH the series dimension as a feature,
            # so it needs its own feature schema.
            feats = list(getattr(model, "feature_names_in_", self.feature_names_in_))
            out[mask] = model.predict(X.reindex(columns=feats).iloc[mask])
        return out

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Params of the underlying estimators (for metadata), marked per-series."""
        params = dict(self.default_model.get_params(deep=deep))
        params["per_series"] = True
        params["n_series"] = len(self.models)
        return params


if QUICK_MODE:
    logger.warning(
        "QUICK MODE is ON: n_estimators=%d, early stopping OFF. "
        "This is a sanity check only — do not use these results.",
        settings.forecasting.quick_n_estimators,
    )


def select_model_features(
    train: pd.DataFrame,
    other: pd.DataFrame,
    dimensions: list[str],
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select model features and align categorical dimensions for XGBoost.

    Args:
        train (pd.DataFrame): Training rows with numeric features and dimensions.
        other (pd.DataFrame): Rows to transform with the same feature schema
            (for example, test or next-day rows).
        dimensions (list[str]): Categorical grouping columns to include.
        features (list[str] | None): Explicit feature list (e.g. the list a
            saved model was trained on). None uses the default model feature
            list: the configured ``feature_engineering.numeric_features``
            plus their 24h-lagged copies (``MODEL_FEATURES``).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Feature matrices for ``train`` and
        ``other`` with matching categorical levels.
    """
    # Only select feature columns that actually exist in the input (some may
    # be absent if upstream data lacked the source columns).
    wanted = features if features is not None else MODEL_FEATURES
    available = [c for c in wanted if c in train.columns and c in other.columns]
    train_features = train[available].reset_index(drop=True).copy()
    other_features = other[available].reset_index(drop=True).copy()
    for dimension in dimensions:
        train_values = train[dimension].astype("string").fillna("Unknown")
        other_values = other[dimension].astype("string").fillna("Unknown")
        categories = pd.Index(pd.concat([train_values, other_values]).unique())
        category_type = pd.CategoricalDtype(categories=categories)
        train_features[dimension] = train_values.astype(category_type).reset_index(
            drop=True
        )
        other_features[dimension] = other_values.astype(category_type).reset_index(
            drop=True
        )
    return train_features, other_features


def build_xgboost_model(grain: str | None = None) -> Any:
    """Construct the project's point-estimate XGBoost regressor for a model.

    Per-model parameter tables ([model.per_grain.<name>]) replace the
    default [model.xgboost_parameters] when configured for the model.

    Args:
        grain (str | None, optional): Model name matching the per-model
            config keys. None resolves the default parameter table.

    Returns:
        XGBRegressor: Configured histogram-based regressor for nonnegative
        sales counts.
    """
    parameters = settings.model.xgboost_parameters.model_dump()
    per_grain = settings.model.per_grain
    grain_cfg = per_grain.get(grain) if grain is not None else None
    if grain_cfg is not None and grain_cfg.xgboost_parameters is not None:
        # Full per-model table replaces the default for this model only.
        parameters = grain_cfg.xgboost_parameters.model_dump()
    if settings.model.early_stopping_rounds is not None:
        parameters.setdefault(
            "early_stopping_rounds", settings.model.early_stopping_rounds
        )
    if QUICK_MODE:
        # Sanity-check override: tiny model, no early stopping.
        parameters["n_estimators"] = settings.forecasting.quick_n_estimators
        parameters.pop("early_stopping_rounds", None)
    return XGBRegressor(**parameters)


def calculate_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Calculate regression errors for a set of actual/predicted quantities.

    Bias is signed (prediction minus actual) and normalized by total absolute
    actual sales. WAPE and bias are NaN when the actual total is zero.

    Args:
        actual (pd.Series): Observed quantities.
        predicted (pd.Series): Corresponding predicted quantities.

    Returns:
        dict[str, float]: Mean absolute error (MAE), weighted absolute
        percentage error (WAPE), and normalized signed bias.
    """
    actual_values = actual.to_numpy(dtype="float64")
    predicted_values = predicted.to_numpy(dtype="float64")
    errors = predicted_values - actual_values
    denominator = np.abs(actual_values).sum()
    return {
        "mae": float(np.abs(errors).mean()),
        "wape": (
            float(np.abs(errors).sum() / denominator)
            if denominator > 0
            else float("nan")
        ),
        "bias": float(errors.sum() / denominator) if denominator > 0 else float("nan"),
    }


def append_metrics(
    metrics: list[dict[str, Any]],
    predictions: pd.DataFrame,
    dimensions: list[str],
    grain: str,
) -> None:
    """Append overall and per-pickup-point metrics for available models.

    Negative predictions are clipped to zero before metric calculation.

    Args:
        metrics (list[dict[str, Any]]): Destination list for metric records.
        predictions (pd.DataFrame): Test rows containing actuals and model
            prediction columns.
        dimensions (list[str]): Forecast grouping columns.
        grain (str): Label identifying the forecast level.
    """
    methods = [
        column
        for column in ("lag_7", "rolling_mean_28", "xgboost")
        if column in predictions.columns
    ]
    for method in methods:
        overall = calculate_metrics(
            predictions["actual"], predictions[method].clip(lower=0)
        )
        row: dict[str, Any] = {
            "grain": grain,
            "pickup_point": "ALL",
            "model": method,
            **overall,
        }
        metrics.append(row)
        if "pickup_point" in dimensions:
            for pickup_point, group in predictions.groupby(
                "pickup_point", observed=True, dropna=False
            ):
                if group["actual"].sum() <= 0:
                    # Closed/inactive pickup point (no holdout sales): per-point
                    # WAPE is 0/0 — undefined and would dominate the plot.
                    continue
                pp_row: dict[str, Any] = {
                    "grain": grain,
                    "pickup_point": str(pickup_point),
                    "model": method,
                    **calculate_metrics(group["actual"], group[method].clip(lower=0)),
                }
                metrics.append(pp_row)


def _log_metric_summary(grain: str, metric_rows: list[dict[str, Any]]) -> None:
    """Log the overall (all-pickup-point) holdout metrics, one line per model."""
    overall = [row for row in metric_rows if row["pickup_point"] == "ALL"]
    if not overall:
        return
    if any(math.isnan(row["wape"]) for row in overall):
        logger.warning(
            "[%s] Some models have NaN WAPE (no actual sales in the holdout "
            "window); their metrics are not comparable.",
            grain,
        )
    header = f"  {'model':<18}{'MAE':>12}{'WAPE':>10}{'bias':>10}"
    lines = []
    for row in overall:
        lines.append(
            f"  {row['model']:<18}{row['mae']:>12.4f}{row['wape']:>10.4f}"
            f"{row['bias']:>10.4f}"
        )
    logger.info(
        "[%s] Holdout metrics, all pickup points:\n%s\n%s",
        grain,
        header,
        "\n".join(lines),
    )


MIN_EVALUABLE_DAYS = 28


# ---------------------------------------------------------------------------
# AUDIT — validate that forecast results are sane
# ---------------------------------------------------------------------------


def audit_grain_results(
    predictions: pd.DataFrame,
    forecasts: pd.DataFrame,
    grain: str,
    *,
    train_max_date: pd.Timestamp,
    test_min_date: pd.Timestamp,
) -> dict[str, Any]:
    """Audit the validity of one grain's predictions and forecasts.

    Checks performed (each failure is recorded, not raised, so one bad grain
    does not kill the run):

    1. **No NaN/Inf** in any prediction column.
    2. **Non-negativity** — all predictions >= 0 after clipping.
    3. **WAPE sanity** — overall WAPE of the XGBoost forecast must be
       <= ``audit.max_wape``.
    4. **Temporal boundary** — train max date < test min date (no leakage).

    Args:
        predictions (pd.DataFrame): Holdout predictions with ``actual`` and
            model columns.
        forecasts (pd.DataFrame): Next-day forecasts (checked for NaN/Inf).
        grain (str): Grain label for log messages.
        train_max_date (pd.Timestamp): Last training date.
        test_min_date (pd.Timestamp): First holdout date.

    Returns:
        dict[str, Any]: Audit report with ``passed`` flag and per-check
        details.
    """
    report: dict[str, Any] = {"grain": grain, "checks": {}, "passed": True}
    checks = report["checks"]

    def _fail(name: str, detail: str) -> None:
        checks[name] = {"passed": False, "detail": detail}
        report["passed"] = False
        logger.warning("[%s] AUDIT FAIL %s: %s", grain, name, detail)

    def _ok(name: str, detail: str) -> None:
        checks[name] = {"passed": True, "detail": detail}

    pred_cols = [
        c for c in predictions.columns if c in ("xgboost", "lag_7", "rolling_mean_28")
    ]

    # 1. NaN / Inf check
    nan_counts = {
        c: int(predictions[c].isna().sum() + np.isinf(predictions[c]).sum())
        for c in pred_cols
    }
    bad = {c: n for c, n in nan_counts.items() if n > 0}
    if bad:
        _fail("no_nan_inf", f"NaN/Inf in prediction columns: {bad}")
    else:
        _ok("no_nan_inf", "all prediction columns are finite")

    f_nan = int(forecasts.isna().sum().sum())
    if f_nan > 0:
        _fail("forecasts_finite", f"{f_nan} NaN values in forecast frame")
    else:
        _ok("forecasts_finite", "all forecast values are finite")

    # 2. Non-negativity (after clipping in the pipeline, raw preds may be < 0)
    neg = {
        c: int((predictions[c] < 0).sum())
        for c in pred_cols
        if (predictions[c] < 0).any()
    }
    if neg:
        _fail("non_negative", f"negative predictions (pre-clip): {neg}")
    else:
        _ok("non_negative", "no negative predictions")

    # 3. WAPE sanity on the XGBoost forecast
    if "xgboost" in predictions.columns:
        wape = calculate_metrics(
            predictions["actual"], predictions["xgboost"].clip(lower=0)
        )["wape"]
        max_wape = settings.audit.max_wape
        if not math.isnan(wape) and wape > max_wape:
            _fail("wape_sanity", f"WAPE {wape:.2%} > max {max_wape:.0%}")
        else:
            _ok("wape_sanity", f"WAPE {wape:.2%} <= max {max_wape:.0%}")

    # 4. Temporal boundary (leakage guard)
    if train_max_date < test_min_date:
        _ok(
            "temporal_boundary",
            f"train ends {train_max_date.date()} < test starts {test_min_date.date()}",
        )
    else:
        _fail(
            "temporal_boundary",
            f"train ends {train_max_date.date()} >= test starts {test_min_date.date()}",
        )

    if report["passed"]:
        logger.info("[%s] AUDIT PASSED — all checks green", grain)
    else:
        failed = [k for k, v in checks.items() if not v["passed"]]
        logger.warning("[%s] AUDIT FAILED checks: %s", grain, failed)

    return report


# ---------------------------------------------------------------------------
# HELPER — temporal holdout split
# Pure: panel in, (end_date, train, test) out. Only used by evaluate_grain.
# ---------------------------------------------------------------------------


def compute_temporal_cutoff(dates: pd.Series, holdout_days: int) -> pd.Timestamp:
    """Cutoff date of the temporal holdout for a date column.

    The holdout length is the smaller of ``holdout_days`` and the larger of
    seven days or 20% of the available dates. ``dates`` may be the raw daily
    sales dates: the distinct-day count uses the dense span (max - min + 1),
    matching the dense panel the split operates on. Used to compute
    leakage-free "as of" static features BEFORE the panel is built.
    """
    end_date = dates.max()
    distinct_days = int((end_date - dates.min()).days) + 1
    test_days = min(holdout_days, max(7, int(np.ceil(distinct_days * 0.2))))
    return end_date - pd.Timedelta(days=test_days - 1)


def split_temporal_train_test(
    featured: pd.DataFrame, grain: str, holdout_days: int
) -> tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]:
    """Split the panel into training history and the most recent holdout.

    The holdout length is the smaller of ``holdout_days`` and the larger of
    seven days or 20% of the available dates, so short histories still get a
    meaningful test window.

    Raises:
        ValueError: If fewer than ``MIN_EVALUABLE_DAYS`` dates are available
            or a valid temporal train/test split cannot be formed.
    """
    end_date = featured["date"].max()
    distinct_days = featured["date"].nunique()
    if distinct_days < MIN_EVALUABLE_DAYS:
        raise ValueError(
            f"{grain} has only {distinct_days} calendar days; at least "
            f"{MIN_EVALUABLE_DAYS} are required for a useful temporal evaluation."
        )

    cutoff = compute_temporal_cutoff(featured["date"], holdout_days)
    train = featured.loc[featured["date"] < cutoff].copy()
    test = featured.loc[featured["date"] >= cutoff].copy()
    test_days = int((end_date - cutoff).days) + 1

    logger.info(
        "[%s] Temporal split: %d holdout days, cutoff %s | train %d rows, "
        "test %d rows",
        grain,
        test_days,
        cutoff.date(),
        len(train),
        len(test),
    )
    logger.debug("[%s] End date: %s", grain, end_date.date())

    if train.empty or test.empty:
        raise ValueError(f"Unable to create a time-based split for {grain}.")
    return end_date, train, test


# ---------------------------------------------------------------------------
# HELPER — XGBoost scoring on the holdout (point estimate)
# ---------------------------------------------------------------------------


def _fit_and_predict(
    model: XGBRegressor,
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    test_x: pd.DataFrame,
    test_y: np.ndarray,
    grain: str,
    label: str,
) -> tuple[np.ndarray, int | None]:
    """Fit one XGBoost model with eval_set and return clipped predictions + best round."""
    model.fit(
        train_x,
        train_y,
        eval_set=[(train_x, train_y), (test_x, test_y)],
        verbose=settings.forecasting.log_every_n_rounds,
    )
    rounds_trained = model.get_booster().num_boosted_rounds()
    best_iteration = getattr(model, "best_iteration", None)
    patience = settings.model.early_stopping_rounds
    if best_iteration is not None and best_iteration + 1 < rounds_trained:
        logger.info(
            "[%s] %s early stop: round %d (best %d)",
            grain,
            label,
            rounds_trained,
            best_iteration + 1,
        )
    else:
        logger.info(
            "[%s] %s trained %d rounds (early stopping: %s)",
            grain,
            label,
            rounds_trained,
            f"{patience} rounds" if patience is not None else "off",
        )
    return np.maximum(0, model.predict(test_x)), best_iteration


def train_xgboost_per_series_on_holdout(
    train: pd.DataFrame,
    test: pd.DataFrame,
    series_dimensions: list[str],
    grain: str,
) -> tuple[pd.Series, dict[str, int | None]]:
    """Fit ONE XGBoost per series on the training history and score the holdout.

    Each series' model is trained without the series dimension as a feature
    (it is constant within the group). Series with fewer than
    ``model.per_series_min_train_days`` training rows (or none at all) fall
    back to the ``rolling_mean_28`` baseline for their holdout rows — their
    final model will be the pooled fallback instead (see
    :func:`_fit_final_models_per_series`).

    Returns the holdout predictions clipped at zero (indexed like ``test``)
    plus the per-series best round for the refit budget.
    """
    min_days = settings.model.per_series_min_train_days
    predictions = pd.Series(np.nan, index=test.index, dtype="float64")
    best_rounds: dict[str, int | None] = {}
    train_groups = {
        _series_key(key, series_dimensions): idx
        for key, idx in train.groupby(
            series_dimensions, observed=True, dropna=False
        ).indices.items()
    }
    test_groups = test.groupby(series_dimensions, observed=True, dropna=False).indices
    logger.info(
        "[%s] Training per-series XGBoost: %d series (min train days per "
        "dedicated model: %d)",
        grain,
        len(test_groups),
        min_days,
    )
    for key, test_idx in test_groups.items():
        skey = _series_key(key, series_dimensions)
        train_idx = train_groups.get(skey)
        if train_idx is None or len(train_idx) < min_days:
            if train_idx is None:
                logger.warning(
                    "[%s] series %r has no training rows; falling back to "
                    "rolling_mean_28 for its %d holdout rows",
                    grain,
                    skey,
                    len(test_idx),
                )
            else:
                logger.info(
                    "[%s] series %r has only %d training days (< %d); "
                    "falling back to rolling_mean_28 for its %d holdout rows "
                    "(the final model will use the pooled fallback)",
                    grain,
                    skey,
                    len(train_idx),
                    min_days,
                    len(test_idx),
                )
            predictions.iloc[test_idx] = (
                test.iloc[test_idx]["rolling_mean_28"].clip(lower=0).to_numpy()
            )
            best_rounds[skey] = None
            continue
        train_sub = train.iloc[train_idx]
        test_sub = test.iloc[test_idx]
        # No series dimension in the features — it is constant per group.
        train_x, test_x = select_model_features(train_sub, test_sub, [])
        model = build_xgboost_model(grain)
        preds, best = _fit_and_predict(
            model,
            train_x,
            train_sub["units_sold"].to_numpy(dtype="float64"),
            test_x,
            test_sub["units_sold"].to_numpy(dtype="float64"),
            grain,
            f"point::{skey}",
        )
        predictions.iloc[test_idx] = preds
        best_rounds[skey] = best
    return predictions, best_rounds


def train_xgboost_on_holdout(
    train: pd.DataFrame,
    test: pd.DataFrame,
    dimensions: list[str],
    grain: str,
) -> tuple[pd.Series, Any]:
    """Fit XGBoost (point estimate) on training history and score the holdout.

    Per-series grains (see ``PER_SERIES_GRAINS``) fit one model per series;
    other grains fit a single pooled model over all series.

    Returns the model's holdout predictions clipped at zero plus the best
    round for the refit budget (an int for pooled grains, a per-series dict
    for per-series grains).
    """
    if is_per_series_grain(grain):
        return train_xgboost_per_series_on_holdout(
            train, test, PER_SERIES_GRAINS[grain], grain
        )
    train_x, test_x = select_model_features(train, test, dimensions)
    train_y = train["units_sold"].to_numpy(dtype="float64")
    test_y = test["units_sold"].to_numpy(dtype="float64")
    model = build_xgboost_model(grain)
    logger.info(
        "[%s] Training XGBoost point estimate: %d rows x %d features | "
        "n_estimators=%d",
        grain,
        len(train_x),
        train_x.shape[1],
        model.get_params()["n_estimators"],
    )
    preds, best = _fit_and_predict(
        model, train_x, train_y, test_x, test_y, grain, "point"
    )
    return pd.Series(preds, index=test.index), best


# ---------------------------------------------------------------------------
# HELPER — final model refit on ALL data (the deployable artifact)
# ---------------------------------------------------------------------------


def fit_final_models(
    featured: pd.DataFrame,
    align_with: pd.DataFrame,
    dimensions: list[str],
    grain: str,
    *,
    tuned_rounds: int | dict[str, int | None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit the FINAL point model on ALL available data (the deployable artifact).

    Early stopping is disabled for the final fit; ``tuned_rounds`` caps the
    boosting rounds at the best holdout round (an int for pooled grains, a
    per-series ``{series: best_round}`` dict for per-series grains).

    ``align_with`` is the frame the model will later predict on (e.g. the
    next-day frame): the feature set is the intersection with it, so the saved
    model only uses features that also exist at prediction time (lag/rolling/
    calendar features — future dates have no order or snapshot features).

    Per-series grains (``PER_SERIES_GRAINS``) fit one model per series and
    wrap them in a :class:`PerSeriesXGBRegressor` dispatcher, so the returned
    entry still has a single ``"point"`` model object.

    Returns:
        dict with a single ``"point"`` entry -> {"model": XGBRegressor |
        PerSeriesXGBRegressor, "kind", "best_iteration", "n_estimators_used"}
        (the "quantile" key stays None for backward compatibility with saved
        metadata). This model is what gets persisted to the model store
        (``model_store.save_model_version``) and served by the inference asset.
    """
    series_dimensions = PER_SERIES_GRAINS.get(grain)
    if series_dimensions is not None:
        return _fit_final_models_per_series(
            featured, align_with, series_dimensions, grain, tuned_rounds
        )
    full_x, _ = select_model_features(featured, align_with, dimensions)
    full_y = featured["units_sold"].to_numpy(dtype="float64")

    final_model = build_xgboost_model(grain)
    if settings.model.early_stopping_rounds is not None:
        final_model.set_params(early_stopping_rounds=None)
        if tuned_rounds is not None:
            final_model.set_params(n_estimators=tuned_rounds + 1)
    logger.info(
        "[%s] Refitting point estimate on all data (%d rounds)",
        grain,
        final_model.get_params()["n_estimators"],
    )
    final_model.fit(full_x, full_y, verbose=settings.forecasting.log_every_n_rounds)
    return {
        "point": {
            "model": final_model,
            "kind": "point",
            "quantile": None,
            "best_iteration": tuned_rounds,
            "n_estimators_used": final_model.get_booster().num_boosted_rounds(),
        }
    }


def _fit_final_models_per_series(
    featured: pd.DataFrame,
    align_with: pd.DataFrame,
    series_dimensions: list[str],
    grain: str,
    tuned_rounds: int | dict[str, int | None] | None,
) -> dict[str, dict[str, Any]]:
    """Refit ONE final model per series on ALL data (per-series grains).

    ``tuned_rounds`` is the per-series ``{series: best_holdout_round}`` dict
    from :func:`train_xgboost_per_series_on_holdout` (an int is ignored).

    Hybrid rule: series with fewer than ``model.per_series_min_train_days``
    days get NO dedicated model — at predict time they are routed to the
    pooled fallback model, which is trained here on ALL data with the series
    dimension as a categorical feature (same parameter table as the pooled
    grain, e.g. ``pickup_point`` for ``pickup_point_per_series``).
    """
    min_days = settings.model.per_series_min_train_days
    full_x, _ = select_model_features(featured, align_with, [])
    full_y = featured["units_sold"].to_numpy(dtype="float64")
    per_series_rounds = tuned_rounds if isinstance(tuned_rounds, dict) else {}
    models: dict[str, XGBRegressor] = {}
    total_rounds = 0
    groups = featured.groupby(series_dimensions, observed=True, dropna=False).indices
    skipped = [k for k, idx in groups.items() if len(idx) < min_days]
    logger.info(
        "[%s] Refitting per-series point estimate on all data (%d series; "
        "%d below the %d-day minimum -> pooled fallback)",
        grain,
        len(groups),
        len(skipped),
        min_days,
    )
    for key, idx in groups.items():
        skey = _series_key(key, series_dimensions)
        if len(idx) < min_days:
            logger.info(
                "[%s] series %r has %d days (< %d); no dedicated model, "
                "pooled fallback will serve it",
                grain,
                skey,
                len(idx),
                min_days,
            )
            continue
        model = build_xgboost_model(grain)
        if settings.model.early_stopping_rounds is not None:
            model.set_params(early_stopping_rounds=None)
            best = per_series_rounds.get(skey)
            if best is not None:
                model.set_params(n_estimators=best + 1)
        model.fit(
            full_x.iloc[idx],
            full_y[idx],
            verbose=settings.forecasting.log_every_n_rounds,
        )
        models[skey] = model
        total_rounds += model.get_booster().num_boosted_rounds()
    fallback_model = _fit_pooled_fallback(
        featured, align_with, series_dimensions, grain, full_y
    )
    dispatcher = PerSeriesXGBRegressor(
        series_dimensions, models, list(full_x.columns), fallback_model=fallback_model
    )
    return {
        "point": {
            "model": dispatcher,
            "kind": "point",
            "quantile": None,
            "best_iteration": tuned_rounds,
            "n_estimators_used": total_rounds,
        }
    }


def _fit_pooled_fallback(
    featured: pd.DataFrame,
    align_with: pd.DataFrame,
    series_dimensions: list[str],
    grain: str,
    full_y: np.ndarray,
) -> XGBRegressor | None:
    """Train the pooled fallback model for a per-series dispatcher.

    One model on ALL series with the series dimension as a categorical
    feature — used at predict time for series without a dedicated model
    (short history or unseen). Uses the parameter table of the pooled grain
    (``<grain>`` without the ``_per_series`` suffix) when it exists. Returns
    None when ``per_series_min_train_days = 0`` (every series gets its own
    model, no fallback needed).
    """
    if settings.model.per_series_min_train_days <= 0:
        return None
    pooled_grain = grain.removesuffix("_per_series")
    if pooled_grain not in settings.model.available_models:
        pooled_grain = None
    fallback_x, _ = select_model_features(featured, align_with, series_dimensions)
    fallback = build_xgboost_model(pooled_grain)
    if settings.model.early_stopping_rounds is not None:
        fallback.set_params(early_stopping_rounds=None)
    logger.info(
        "[%s] Fitting pooled fallback model on all data (%d rows, params of %r)",
        grain,
        len(fallback_x),
        pooled_grain or "default",
    )
    fallback.fit(fallback_x, full_y, verbose=settings.forecasting.log_every_n_rounds)
    return fallback


def iter_final_model_views(
    entry: dict[str, Any],
    featured: pd.DataFrame,
    dimensions: list[str],
) -> list[tuple[str | None, Any, pd.DataFrame]]:
    """Feature-importance views of one final-model entry.

    Returns a list of ``(series_suffix, model, X)``: a single ``(None, model,
    X)`` view for pooled grains, or one ``(series_key, sub_model, sub_X)``
    view per series for per-series grains (their models are trained without
    the series dimension as a feature).
    """
    model = entry["model"]
    feats = list(getattr(model, "feature_names_in_", []))
    if isinstance(model, PerSeriesXGBRegressor):
        full_x, _ = select_model_features(featured, featured, [], features=feats)
        keys = model.series_keys(featured)
        return [
            (skey, sub_model, full_x.loc[(keys == skey).to_numpy()])
            for skey, sub_model in model.models.items()
        ]
    full_x, _ = select_model_features(featured, featured, dimensions, features=feats)
    return [(None, model, full_x)]


# ---------------------------------------------------------------------------
# HELPER — next-day forecast frame with baselines and optional XGBoost refit
# ---------------------------------------------------------------------------


def carry_static_columns(
    featured: pd.DataFrame, future: pd.DataFrame, dimensions: list[str]
) -> pd.DataFrame:
    """Copy per-series constant feature columns into future (forecast) rows.

    Future rows are built from the dimension keys only, so a static attribute
    (e.g. a per-category catalog size from the product reference) would be
    NaN — filled with 0 — at prediction time. Columns that are constant
    within every series are carried over from each series' last row instead.
    """
    candidates = [
        c for c in MODEL_FEATURES if c in featured.columns and c not in future.columns
    ]
    if not candidates:
        return future
    nunique = featured.groupby(dimensions, observed=True, dropna=False)[
        candidates
    ].nunique(dropna=False)
    static_cols = [c for c in candidates if int(nunique[c].max()) <= 1]
    if not static_cols:
        return future
    carried = (
        featured.groupby(dimensions, observed=True, dropna=False)[static_cols]
        .first()
        .reset_index()
    )
    return future.merge(carried, on=dimensions, how="left")


def generate_next_day_forecasts(
    featured: pd.DataFrame,
    dimensions: list[str],
    end_date: pd.Timestamp,
    grain: str,
    *,
    tuned_rounds: int | dict[str, int | None] | None = None,
    models: dict[str, dict[str, Any]] | None = None,
    return_models: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Produce next-day forecasts: baselines plus the all-data XGBoost refit.

    The point-estimate refit (``forecast_xgboost``) is always produced.
    ``tuned_rounds`` caps the refit at the best holdout round. Pass ``models``
    (from :func:`fit_final_models`) to reuse an already-fitted final model
    instead of refitting. With ``return_models=True``, also return the fitted
    final models.
    """
    future = (
        featured.groupby(dimensions, sort=False, observed=True, dropna=False)
        .tail(1)[dimensions]
        .copy()
    )
    future["date"] = end_date + pd.Timedelta(days=1)
    future["units_sold"] = np.nan
    # Carry per-series constant features (static reference attributes) into
    # the future row so they are not NaN/0 at prediction time.
    future = carry_static_columns(featured, future, dimensions)
    # Carry ALL featured columns (not just the target): the future row has NaN
    # for pp/supply context, but add_time_features recomputes the lagged
    # context (e.g. day_total_stock_lag1) from the history, so those features
    # remain available at prediction time.
    history = featured.copy()
    future_features = add_time_features(
        pd.concat([history, future], ignore_index=True), dimensions
    )
    future_features = future_features.loc[
        future_features["date"] == end_date + pd.Timedelta(days=1)
    ].copy()
    forecasts = future_features[
        ["date", *dimensions, "lag_7", "rolling_mean_28"]
    ].copy()
    forecasts = forecasts.rename(
        columns={
            "lag_7": "forecast_lag_7",
            "rolling_mean_28": "forecast_rolling_mean_28",
        }
    )

    _, future_x = select_model_features(featured, future_features, dimensions)
    if models is None:
        models = fit_final_models(
            featured,
            future_features,
            dimensions,
            grain,
            tuned_rounds=tuned_rounds,
        )
    for target, entry in models.items():
        col_name = "forecast_xgboost" if target == "point" else f"forecast_{target}"
        forecasts[col_name] = np.maximum(0, entry["model"].predict(future_x))

    if return_models:
        return forecasts, models
    return forecasts


# ---------------------------------------------------------------------------
# Per-grain evaluation entry point — called by evaluate_all_grains / assets.
# ---------------------------------------------------------------------------


def evaluate_grain(
    featured: pd.DataFrame,
    dimensions: list[str],
    grain: str,
    *,
    holdout_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one forecast level and generate its next-day predictions.

    The point-estimate XGBoost model (``xgboost`` / ``forecast_xgboost``) is
    trained on the training history, scored on the holdout, and refit on all
    data for the next-day forecast.

    Args:
        featured (pd.DataFrame): Daily panel with target and engineered features.
        dimensions (list[str]): Columns identifying forecast series.
        grain (str): Name of this aggregation level.
        holdout_days (int): Maximum number of dates in the temporal holdout.

    Raises:
        ValueError: If fewer than 28 dates are available or a valid temporal
            train/test split cannot be formed.

    Returns:
        tuple: (predictions, forecasts, metric_rows, audit_report, final_report).
        ``final_report`` carries the FINAL models refit on all data
        (``{"final_models": {target: {"model", ...}}, "split": {...}}``) —
        these are the artifacts persisted to the model store for inference.
    """
    logger.info("[%s] Evaluating grain", grain)
    end_date, train, test = split_temporal_train_test(featured, grain, holdout_days)
    # Leakage guard: the holdout must start strictly after the last training
    # date.
    if not train["date"].max() < test["date"].min():
        raise ValueError(
            f"{grain}: holdout overlaps training data (train ends "
            f"{train['date'].max().date()}, test starts {test['date'].min().date()}); "
            "refusing to evaluate a leaky split."
        )
    # The baselines need no model: lag_7 IS the "copy last week" forecast and
    # rolling_mean_28 IS the 28-day average.
    predictions = test[
        ["date", *dimensions, "units_sold", "lag_7", "rolling_mean_28"]
    ].rename(columns={"units_sold": "actual"})

    # Point-estimate XGBoost on the training history, scored on the holdout.
    xgboost_predictions, tuned_rounds = train_xgboost_on_holdout(
        train, test, dimensions, grain
    )
    predictions["xgboost"] = xgboost_predictions

    metric_rows: list[dict[str, Any]] = []
    append_metrics(metric_rows, predictions, dimensions, grain)
    _log_metric_summary(grain, metric_rows)

    # Final model refit on ALL data — fitted once, used both for the
    # next-day forecast and persisted to the model store by the caller.
    forecasts, final_models = generate_next_day_forecasts(
        featured,
        dimensions,
        end_date,
        grain,
        tuned_rounds=tuned_rounds,
        return_models=True,
    )

    audit_report = audit_grain_results(
        predictions,
        forecasts,
        grain,
        train_max_date=train["date"].max(),
        test_min_date=test["date"].min(),
    )

    final_report = {
        "final_models": final_models,
        "split": {
            "end_date": end_date,
            "train_end": train["date"].max(),
            "test_start": test["date"].min(),
            "test_end": test["date"].max(),
        },
    }
    return predictions, forecasts, metric_rows, audit_report, final_report
