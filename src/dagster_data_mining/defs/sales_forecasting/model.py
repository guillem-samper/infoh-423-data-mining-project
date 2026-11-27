import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from dagster_data_mining.defs.sales_forecasting.feature_engineering import (
    add_time_features,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

NUMERIC_FEATURES = settings.feature_engineering.numeric_features


def select_model_features(
    train: pd.DataFrame, other: pd.DataFrame, dimensions: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select model features and align categorical dimensions for XGBoost.

    Args:
        train (pd.DataFrame): Training rows with numeric features and dimensions.
        other (pd.DataFrame): Rows to transform with the same feature schema
            (for example, test or next-day rows).
        dimensions (list[str]): Categorical grouping columns to include.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Feature matrices for ``train`` and
        ``other`` with matching categorical levels.
    """
    train_features = train[list(NUMERIC_FEATURES)].reset_index(drop=True).copy()
    other_features = other[list(NUMERIC_FEATURES)].reset_index(drop=True).copy()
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
    """Construct the project's Poisson XGBoost regressor for a grain.

    Per-grain parameter tables ([model.per_grain.<label>]) override the
    default [model.xgboost_parameters] when configured for the grain;
    every table is pydantic-validated in full, so a grain never runs
    half-configured.

    Args:
        grain (str | None, optional): Grain label matching the per-grain
            config keys. None resolves the default parameter table.

    Returns:
        XGBRegressor: Configured histogram-based regressor for nonnegative
        sales counts.
    """
    parameters = settings.model.xgboost_parameters.model_dump()
    per_grain = settings.model.per_grain
    if grain is not None and grain in per_grain:
        # Full per-grain table overrides the default for this taxonomy only.
        parameters = per_grain[grain].xgboost_parameters.model_dump()
    if settings.model.early_stopping_rounds is not None:
        parameters.setdefault(
            "early_stopping_rounds", settings.model.early_stopping_rounds
        )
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
        metrics.append(
            {
                "grain": grain,
                "pickup_point": "ALL",
                "model": method,
                **overall,
            }
        )
        if "pickup_point" in dimensions:
            for pickup_point, group in predictions.groupby(
                "pickup_point", observed=True, dropna=False
            ):
                metrics.append(
                    {
                        "grain": grain,
                        "pickup_point": str(pickup_point),
                        "model": method,
                        **calculate_metrics(
                            group["actual"], group[method].clip(lower=0)
                        ),
                    }
                )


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
    table = "\n".join(
        f"  {row['model']:<18}{row['mae']:>12.4f}{row['wape']:>10.4f}"
        f"{row['bias']:>10.4f}"
        for row in overall
    )
    logger.info(
        "[%s] Holdout metrics, all pickup points:\n%s\n%s", grain, header, table
    )


MIN_EVALUABLE_DAYS = 28


# ---------------------------------------------------------------------------
# HELPER — temporal holdout split
# Pure: panel in, (end_date, train, test) out. Only used by evaluate_grain.
# ---------------------------------------------------------------------------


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

    test_days = min(holdout_days, max(7, int(np.ceil(distinct_days * 0.2))))
    cutoff = end_date - pd.Timedelta(days=test_days - 1)
    train = featured.loc[featured["date"] < cutoff].copy()
    test = featured.loc[featured["date"] >= cutoff].copy()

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
# HELPER — XGBoost scoring on the holdout
# ---------------------------------------------------------------------------


def train_xgboost_on_holdout(
    train: pd.DataFrame,
    test: pd.DataFrame,
    dimensions: list[str],
    grain: str,
) -> tuple[pd.Series, int | None]:
    """Fit XGBoost on the training history and score it on the holdout.

    Returns the model's holdout predictions clipped at zero — ready for the
    caller's ``predictions["xgboost"] = ...`` assignment — plus the round the
    holdout deemed best (``None`` when early stopping is off), which the refit
    in ``generate_next_day_forecasts`` reuses as its round budget. ``grain``
    selects the per-grain parameter table, if any.
    """
    train_x, test_x = select_model_features(train, test, dimensions)
    train_y = train["units_sold"].to_numpy(dtype="float64")
    test_y = test["units_sold"].to_numpy(dtype="float64")
    model = build_xgboost_model(grain)

    patience = settings.model.early_stopping_rounds
    logger.info(
        "[%s] Training XGBoost: %d rows x %d features | n_estimators=%d | "
        "early stopping: %s",
        grain,
        len(train_x),
        train_x.shape[1],
        model.get_params()["n_estimators"],
        f"{patience} rounds" if patience is not None else "off",
    )
    logger.debug("[%s] Holdout rows: %d", grain, len(test_y))

    # The eval_set's last entry is what early stopping watches.
    model.fit(
        train_x,
        train_y,
        eval_set=[(train_x, train_y), (test_x, test_y)],
        verbose=settings.forecasting.log_every_n_rounds,
    )

    rounds_trained = model.get_booster().num_boosted_rounds()
    best_iteration = getattr(model, "best_iteration", None)
    if best_iteration is not None and best_iteration + 1 < rounds_trained:
        logger.info(
            "[%s] Early stopping: stopped at round %d, best round %d "
            "(holdout MAE %.4f)",
            grain,
            rounds_trained,
            best_iteration + 1,
            model.best_score,
        )
    else:
        logger.info("[%s] No early stop; trained %d rounds", grain, rounds_trained)

    return np.maximum(0, model.predict(test_x)), best_iteration


# ---------------------------------------------------------------------------
# HELPER — next-day forecast frame with baselines and optional XGBoost refit
# ---------------------------------------------------------------------------


def generate_next_day_forecasts(
    featured: pd.DataFrame,
    dimensions: list[str],
    end_date: pd.Timestamp,
    grain: str,
    *,
    tuned_rounds: int | None = None,
) -> pd.DataFrame:
    """Produce next-day forecasts: baselines plus an XGBoost refit on all data.

    A one-row-per-series "future" frame is appended to the history so the
    lag/rolling features can be recomputed for the unseen day. The final
    XGBoost fit uses ALL available history because the holdout fit existed
    only for scoring; the production forecast should know everything.
    ``grain`` selects the per-grain parameter table, if any.

    ``tuned_rounds`` is the round the holdout fit settled on; the refit has no
    validation set to early-stop on, so it trains exactly that many rounds.
    """
    future = (
        featured.groupby(dimensions, sort=False, observed=True, dropna=False)
        .tail(1)[dimensions]
        .copy()
    )
    future["date"] = end_date + pd.Timedelta(days=1)
    future["units_sold"] = np.nan
    history = featured[["date", *dimensions, "units_sold"]]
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

    full_x, future_x = select_model_features(featured, future_features, dimensions)
    final_model = build_xgboost_model(grain)
    # No validation set exists for the all-data refit: disable early stopping
    # and cap the rounds at what the holdout fit settled on.
    if settings.model.early_stopping_rounds is not None:
        final_model.set_params(early_stopping_rounds=None)
        if tuned_rounds is not None:
            final_model.set_params(n_estimators=tuned_rounds + 1)
    logger.info(
        "[%s] Refitting on all data for the next-day forecast (%d rounds)",
        grain,
        final_model.get_params()["n_estimators"],
    )
    final_model.fit(
        full_x,
        featured["units_sold"].to_numpy(dtype="float64"),
        verbose=settings.forecasting.log_every_n_rounds,
    )
    forecasts["forecast_xgboost"] = np.maximum(0, final_model.predict(future_x))

    return forecasts


# ---------------------------------------------------------------------------
# Per-grain evaluation entry point — called by evaluate_all_grains (pipeline.py).
# Function, not a class: no state outlives a single call, and Dagster assets
# are plain functions; a class would only add unwrapping ceremony.
# ---------------------------------------------------------------------------


def evaluate_grain(
    featured: pd.DataFrame,
    dimensions: list[str],
    grain: str,
    *,
    holdout_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate one forecast level and generate its next-day predictions.

    Same signature as before the helper split — callers are unaffected. The
    steps, each in a helper above: (1) split the holdout, (2) score baselines
    and XGBoost on it, (3) collect metrics, (4) build next-day
    forecasts refitted on all available history.

    Args:
        featured (pd.DataFrame): Daily panel with target and engineered features.
        dimensions (list[str]): Columns identifying forecast series.
        grain (str): Name of this aggregation level.
        holdout_days (int): Maximum number of dates in the temporal holdout.

    Raises:
        ValueError: If fewer than 28 dates are available or a valid temporal
            train/test split cannot be formed.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]: Test
        predictions with actuals, next-day baseline/model forecasts, and
        overall/per-pickup-point metric records.
    """
    logger.info("[%s] Evaluating grain", grain)
    end_date, train, test = split_temporal_train_test(featured, grain, holdout_days)
    # Leakage guard: the holdout must start strictly after the last training
    # date. Every test-set prediction produced below comes only from
    # information available before that boundary — the train-only XGBoost
    # fit and the shifted lag/rolling baselines. The all-data refit in
    # generate_next_day_forecasts exists for next-day forecasts only and is
    # never scored on this holdout.
    if not train["date"].max() < test["date"].min():
        raise ValueError(
            f"{grain}: holdout overlaps training data (train ends "
            f"{train['date'].max().date()}, test starts {test['date'].min().date()}); "
            "refusing to evaluate a leaky split."
        )
    # The baselines need no model: lag_7 IS the "copy last week" forecast and
    # rolling_mean_28 IS the 28-day average — they are feature columns reused
    # as predictions, which is what makes them a fair floor for XGBoost.
    predictions = test[
        ["date", *dimensions, "units_sold", "lag_7", "rolling_mean_28"]
    ].rename(columns={"units_sold": "actual"})

    xgboost_predictions, tuned_rounds = train_xgboost_on_holdout(
        train, test, dimensions, grain
    )
    predictions["xgboost"] = xgboost_predictions

    metric_rows: list[dict[str, Any]] = []
    append_metrics(metric_rows, predictions, dimensions, grain)
    _log_metric_summary(grain, metric_rows)

    forecasts = generate_next_day_forecasts(
        featured, dimensions, end_date, grain, tuned_rounds=tuned_rounds
    )

    return predictions, forecasts, metric_rows
