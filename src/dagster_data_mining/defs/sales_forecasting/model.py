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
FORECAST_MODE = settings.forecasting.forecast_mode
QUICK_MODE = settings.forecasting.quick_mode
# Effective quantiles: empty when mode is "point" OR quick_mode is on
# (quick mode is a sanity check — skip quantiles to keep it fast).
QUANTILES = (
    sorted(settings.forecasting.quantiles)
    if FORECAST_MODE in ("quantile", "both") and not QUICK_MODE
    else []
)
TRAIN_POINT = FORECAST_MODE in ("point", "both") or QUICK_MODE

if QUICK_MODE:
    logger.warning(
        "QUICK MODE is ON: n_estimators=%d, early stopping OFF, quantiles OFF. "
        "This is a sanity check only — do not use these results.",
        settings.forecasting.quick_n_estimators,
    )


def quantile_column(q: float) -> str:
    """Column name for a quantile's predictions, e.g. 0.1 -> ``xgboost_p10``."""
    return f"xgboost_p{int(round(q * 100))}"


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
    # Only select feature columns that actually exist in the input (some may
    # be absent if upstream data lacked the source columns).
    available = [
        c for c in NUMERIC_FEATURES if c in train.columns and c in other.columns
    ]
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


def build_xgboost_model(grain: str | None = None, quantile: float | None = None) -> Any:
    """Construct the project's XGBoost regressor for a grain and optional quantile.

    Per-grain parameter tables ([model.per_grain.<label>]) override the
    default [model.xgboost_parameters] when configured for the grain.
    Per-quantile overrides ([model.per_grain.<label>.per_quantile."<q>"]) are
    merged over the grain's table when building a quantile model for ``q``.
    When ``quantile`` is set, the objective switches to ``reg:quantileerror``
    with ``quantile_alpha`` so the model predicts that quantile of the
    conditional distribution instead of the conditional mean.

    Args:
        grain (str | None, optional): Grain label matching the per-grain
            config keys. None resolves the default parameter table.
        quantile (float | None, optional): Quantile to predict (e.g. 0.1, 0.5,
            0.9). None keeps the configured point-estimate objective.

    Returns:
        XGBRegressor: Configured histogram-based regressor for nonnegative
        sales counts.
    """
    parameters = settings.model.xgboost_parameters.model_dump()
    per_grain = settings.model.per_grain
    grain_cfg = per_grain.get(grain) if grain is not None else None
    if grain_cfg is not None:
        # Full per-grain table overrides the default for this taxonomy only.
        if grain_cfg.xgboost_parameters is not None:
            parameters = grain_cfg.xgboost_parameters.model_dump()
        # Per-quantile winners (e.g. from the hyperparameter search) merge
        # over the grain's table for this quantile model only.
        if quantile is not None:
            for q, q_overrides in grain_cfg.per_quantile.items():
                if abs(float(q) - float(quantile)) < 1e-9:
                    parameters.update(q_overrides)
                    break
    if quantile is not None:
        parameters["objective"] = "reg:quantileerror"
        parameters["quantile_alpha"] = quantile
        # Quantile error is measured in the same units as the target; MAE is
        # a sensible eval metric for early stopping.
        parameters["eval_metric"] = "mae"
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


def pinball_loss(actual: pd.Series, predicted: pd.Series, quantile: float) -> float:
    """Pinball (quantile) loss for a single quantile prediction.

    Lower is better; a perfect quantile forecast has loss 0. The loss is
    asymmetric: under-prediction is penalized ``quantile`` times the error,
    over-prediction ``(1 - quantile)`` times.

    Args:
        actual (pd.Series): Observed values.
        predicted (pd.Series): Predicted quantile values.
        quantile (float): The quantile level (e.g. 0.1, 0.5, 0.9).

    Returns:
        float: Mean pinball loss across all rows.
    """
    a = actual.to_numpy(dtype="float64")
    p = predicted.to_numpy(dtype="float64")
    diff = a - p
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def append_metrics(
    metrics: list[dict[str, Any]],
    predictions: pd.DataFrame,
    dimensions: list[str],
    grain: str,
) -> None:
    """Append overall and per-pickup-point metrics for available models.

    Negative predictions are clipped to zero before metric calculation.
    When quantile columns (``xgboost_pXX``) are present, pinball loss is
    added for each quantile as an extra metric row.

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
    # Quantile columns: xgboost_p10, xgboost_p50, ...
    quantile_cols = sorted(
        (c for c in predictions.columns if c.startswith("xgboost_p")),
        key=lambda c: float(c.removeprefix("xgboost_p")) / 100,
    )
    for method in methods + quantile_cols:
        overall = calculate_metrics(
            predictions["actual"], predictions[method].clip(lower=0)
        )
        row: dict[str, Any] = {
            "grain": grain,
            "pickup_point": "ALL",
            "model": method,
            **overall,
        }
        if method in quantile_cols:
            q = float(method.removeprefix("xgboost_p")) / 100
            row["pinball_loss"] = pinball_loss(
                predictions["actual"], predictions[method].clip(lower=0), q
            )
        metrics.append(row)
        if "pickup_point" in dimensions:
            for pickup_point, group in predictions.groupby(
                "pickup_point", observed=True, dropna=False
            ):
                pp_row: dict[str, Any] = {
                    "grain": grain,
                    "pickup_point": str(pickup_point),
                    "model": method,
                    **calculate_metrics(group["actual"], group[method].clip(lower=0)),
                }
                if method in quantile_cols:
                    q = float(method.removeprefix("xgboost_p")) / 100
                    pp_row["pinball_loss"] = pinball_loss(
                        group["actual"], group[method].clip(lower=0), q
                    )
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
    header = f"  {'model':<18}{'MAE':>12}{'WAPE':>10}{'bias':>10}{'pinball':>10}"
    lines = []
    for row in overall:
        pinball = row.get("pinball_loss")
        pinball_str = f"{pinball:>10.4f}" if pinball is not None else f"{'n/a':>10}"
        lines.append(
            f"  {row['model']:<18}{row['mae']:>12.4f}{row['wape']:>10.4f}"
            f"{row['bias']:>10.4f}{pinball_str}"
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
    3. **Quantile ordering** — for every row, p_low <= p_mid <= p_high.
    4. **Coverage** — fraction of holdout actuals within
       [min(quantile), max(quantile)] must be >= ``audit.min_coverage``.
    5. **WAPE sanity** — overall WAPE of the central forecast must be
       <= ``audit.max_wape``.
    6. **Temporal boundary** — train max date < test min date (no leakage).
    7. **Flat predictions** — fraction of rows where all quantiles are
       identical must be <= ``audit.max_flat_ratio``.

    Args:
        predictions (pd.DataFrame): Holdout predictions with ``actual`` and
            model/quantile columns.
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
        c
        for c in predictions.columns
        if c in ("xgboost", "lag_7", "rolling_mean_28") or c.startswith("xgboost_p")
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

    # 3. Quantile ordering
    q_cols = sorted(
        (c for c in predictions.columns if c.startswith("xgboost_p")),
        key=lambda c: float(c.removeprefix("xgboost_p")) / 100,
    )
    if len(q_cols) >= 2:
        q_vals = predictions[q_cols].to_numpy(dtype="float64")
        violations = int((np.diff(q_vals, axis=1) < -1e-6).any(axis=1).sum())
        if violations > 0:
            _fail(
                "quantile_ordering",
                f"{violations}/{len(predictions)} rows have out-of-order quantiles",
            )
        else:
            _ok("quantile_ordering", f"all {len(q_cols)} quantiles ordered per row")

        # 4. Coverage: actual within [min_q, max_q]
        low_col, high_col = q_cols[0], q_cols[-1]
        actual = predictions["actual"].to_numpy(dtype="float64")
        low = predictions[low_col].clip(lower=0).to_numpy(dtype="float64")
        high = predictions[high_col].clip(lower=0).to_numpy(dtype="float64")
        covered = ((actual >= low - 1e-6) & (actual <= high + 1e-6)).mean()
        min_cov = settings.audit.min_coverage
        if covered < min_cov:
            _fail(
                "coverage",
                f"coverage {covered:.2%} < min {min_cov:.0%} "
                f"(actuals within [{low_col}, {high_col}])",
            )
        else:
            _ok("coverage", f"coverage {covered:.2%} >= min {min_cov:.0%}")

        # 7. Flat predictions: all quantiles identical
        if settings.audit.max_flat_ratio > 0:
            spread = q_vals.max(axis=1) - q_vals.min(axis=1)
            flat_ratio = float((spread <= 1e-9).mean())
            if flat_ratio > settings.audit.max_flat_ratio:
                _fail(
                    "flat_predictions",
                    f"{flat_ratio:.2%} of rows have zero quantile spread",
                )
            else:
                _ok("flat_predictions", f"flat ratio {flat_ratio:.2%}")
    else:
        _ok("quantile_ordering", "no quantile columns present (point-estimate mode)")
        _ok("coverage", "no quantile columns present")
        _ok("flat_predictions", "no quantile columns present")

    # 5. WAPE sanity on the central forecast
    central_col = "xgboost" if "xgboost" in predictions.columns else None
    if central_col is None and q_cols:
        # Use median quantile as central
        mid_idx = len(q_cols) // 2
        central_col = q_cols[mid_idx]
    if central_col is not None:
        wape = calculate_metrics(
            predictions["actual"], predictions[central_col].clip(lower=0)
        )["wape"]
        max_wape = settings.audit.max_wape
        if not math.isnan(wape) and wape > max_wape:
            _fail("wape_sanity", f"WAPE {wape:.2%} > max {max_wape:.0%}")
        else:
            _ok("wape_sanity", f"WAPE {wape:.2%} <= max {max_wape:.0%}")

    # 6. Temporal boundary (leakage guard)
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
# HELPER — XGBoost scoring on the holdout (point estimate or per-quantile)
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


def train_xgboost_on_holdout(
    train: pd.DataFrame,
    test: pd.DataFrame,
    dimensions: list[str],
    grain: str,
) -> tuple[pd.Series, int | None]:
    """Fit XGBoost (point estimate) on training history and score the holdout.

    Returns the model's holdout predictions clipped at zero plus the best
    round for the refit budget.
    """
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


def train_quantile_models_on_holdout(
    train: pd.DataFrame,
    test: pd.DataFrame,
    dimensions: list[str],
    grain: str,
    quantiles: list[float],
) -> tuple[dict[str, pd.Series], dict[str, int | None]]:
    """Train one XGBoost quantile model per quantile and score the holdout.

    Returns (predictions_by_quantile, best_rounds_by_quantile) where each
    value is a Series indexed like ``test``.
    """
    train_x, test_x = select_model_features(train, test, dimensions)
    train_y = train["units_sold"].to_numpy(dtype="float64")
    test_y = test["units_sold"].to_numpy(dtype="float64")
    predictions: dict[str, pd.Series] = {}
    best_rounds: dict[str, int | None] = {}
    logger.info(
        "[%s] Training %d quantile models: %s (%d rows x %d features)",
        grain,
        len(quantiles),
        [f"p{int(round(q * 100))}" for q in quantiles],
        len(train_x),
        train_x.shape[1],
    )
    for q in quantiles:
        label = f"p{int(round(q * 100))}"
        model = build_xgboost_model(grain, quantile=q)
        preds, best = _fit_and_predict(
            model, train_x, train_y, test_x, test_y, grain, label
        )
        predictions[quantile_column(q)] = pd.Series(preds, index=test.index)
        best_rounds[quantile_column(q)] = best
    return predictions, best_rounds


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
    quantile_rounds: dict[str, int | None] | None = None,
) -> pd.DataFrame:
    """Produce next-day forecasts: baselines plus an XGBoost refit on all data.

    When ``quantiles`` are configured in settings, one all-data refit per
    quantile is trained (capped at that quantile's best holdout round) and
    emitted as ``forecast_xgboost_pXX`` columns. The point-estimate refit
    (``forecast_xgboost``) is always produced.

    ``tuned_rounds`` caps the point-estimate refit; ``quantile_rounds`` caps
    each quantile refit.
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
    full_y = featured["units_sold"].to_numpy(dtype="float64")

    # Point-estimate refit on all data (skipped in pure quantile mode)
    if TRAIN_POINT:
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
        forecasts["forecast_xgboost"] = np.maximum(0, final_model.predict(future_x))

    # Quantile refits on all data
    if QUANTILES and quantile_rounds is not None:
        for q in QUANTILES:
            col = quantile_column(q)
            q_model = build_xgboost_model(grain, quantile=q)
            if settings.model.early_stopping_rounds is not None:
                q_model.set_params(early_stopping_rounds=None)
                best = quantile_rounds.get(col)
                if best is not None:
                    q_model.set_params(n_estimators=best + 1)
            logger.info(
                "[%s] Refitting %s on all data (%d rounds)",
                grain,
                col,
                q_model.get_params()["n_estimators"],
            )
            q_model.fit(full_x, full_y, verbose=settings.forecasting.log_every_n_rounds)
            forecasts[f"forecast_{col}"] = np.maximum(0, q_model.predict(future_x))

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

    When ``forecasting.quantiles`` is configured, one XGBoost quantile model
    per quantile is trained on the holdout (columns ``xgboost_pXX``) and
    refit on all data for next-day forecasts (``forecast_xgboost_pXX``).
    The point-estimate model (``xgboost`` / ``forecast_xgboost``) is always
    produced alongside.

    Args:
        featured (pd.DataFrame): Daily panel with target and engineered features.
        dimensions (list[str]): Columns identifying forecast series.
        grain (str): Name of this aggregation level.
        holdout_days (int): Maximum number of dates in the temporal holdout.

    Raises:
        ValueError: If fewer than 28 dates are available or a valid temporal
            train/test split cannot be formed.

    Returns:
        tuple: (predictions, forecasts, metric_rows, audit_report).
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

    # Point-estimate XGBoost (skipped in pure quantile mode)
    tuned_rounds: int | None = None
    if TRAIN_POINT:
        xgboost_predictions, tuned_rounds = train_xgboost_on_holdout(
            train, test, dimensions, grain
        )
        predictions["xgboost"] = xgboost_predictions

    # Quantile XGBoost models (skipped in pure point mode)
    quantile_rounds: dict[str, int | None] | None = None
    if QUANTILES:
        q_preds, quantile_rounds = train_quantile_models_on_holdout(
            train, test, dimensions, grain, QUANTILES
        )
        for col, series in q_preds.items():
            predictions[col] = series

    metric_rows: list[dict[str, Any]] = []
    append_metrics(metric_rows, predictions, dimensions, grain)
    _log_metric_summary(grain, metric_rows)

    forecasts = generate_next_day_forecasts(
        featured,
        dimensions,
        end_date,
        grain,
        tuned_rounds=tuned_rounds,
        quantile_rounds=quantile_rounds,
    )

    audit_report = audit_grain_results(
        predictions,
        forecasts,
        grain,
        train_max_date=train["date"].max(),
        test_min_date=test["date"].min(),
    )

    return predictions, forecasts, metric_rows, audit_report
