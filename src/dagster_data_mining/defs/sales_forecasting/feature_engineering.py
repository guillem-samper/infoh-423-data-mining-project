import logging
import re
from datetime import date

import numpy as np
import pandas as pd

from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)


feature_engineering_settings = settings.feature_engineering
FEATURE_LAGS = feature_engineering_settings.feature_lags
ROLLING_WINDOWS = feature_engineering_settings.rolling_windows
NUMERIC_FEATURES = feature_engineering_settings.numeric_features
# When true, every configured numeric feature also gets a 24h-lagged copy
# (<name>_lag24h, shifted one day per series). The panel is daily, so a 24h
# lag is shift(1): next-day forecasts assume all of the present day's data is
# available at prediction time, hence each feature's value 24h ago is known
# and the lag is NOT data leakage.
ADD_LAG24H_FEATURES = feature_engineering_settings.lag_24h_features
EXCLUDED_FEATURES = set(feature_engineering_settings.excluded_features)


def lag24h_feature_names() -> list[str]:
    """Names of the 24h-lagged feature copies added when the switch is on."""
    if not ADD_LAG24H_FEATURES:
        return []
    return [
        f"{column}_lag24h"
        for column in NUMERIC_FEATURES
        if column not in EXCLUDED_FEATURES
        and f"{column}_lag24h" not in EXCLUDED_FEATURES
    ]


def all_model_features() -> list[str]:
    """Full default model feature list: numeric features + their 24h lags.

    ``feature_engineering.excluded_features`` are filtered out (noise
    reduction — the classification notebooks can suggest the list).
    """
    base = [c for c in NUMERIC_FEATURES if c not in EXCLUDED_FEATURES]
    return [*base, *lag24h_feature_names()]


# Extra windows/spans for momentum and smoothing features (config drives the
# plain lags/rolling windows; these are fixed short/medium horizons).
TREND_WINDOWS = (7, 14)
EWMA_SPANS = (7, 28)
CONTEXT_LAGS = (1, 7)


def _context_columns(result: pd.DataFrame, dimensions: list[str]) -> list[str]:
    """Numeric input columns that are neither keys, target, nor derived features.

    These are the merged business-context columns (pickup-point daily features,
    day-level supply features). They are known for PAST dates, so lagged
    versions of them ARE available when forecasting future dates.
    """
    produced = {"date", "units_sold", *dimensions, "history_days"}
    produced |= {f"lag_{lag}" for lag in FEATURE_LAGS}
    produced |= {
        f"rolling_{stat}_{window}"
        for window in ROLLING_WINDOWS
        for stat in ("mean", "std", "min", "max")
    }
    produced |= {f"trend_{w}" for w in TREND_WINDOWS}
    produced |= {f"ewma_{s}" for s in EWMA_SPANS}
    produced |= {
        "day_of_week",
        "is_weekend",
        "month",
        "quarter",
        "day_of_year_sin",
        "day_of_year_cos",
        "week_of_year_sin",
        "week_of_year_cos",
        "is_holiday",
        "days_to_holiday",
        "is_payday",
        "is_month_start",
        "lag_delta_1",
        "lag_delta_7",
        "lag_pct_change_7",
        "days_since_sale",
        "zero_streak",
    }
    return [
        c
        for c in result.columns
        if c not in produced
        and not re.search(r"_lag\d+$", c)
        and pd.api.types.is_numeric_dtype(result[c])
    ]


def _easter(year: int) -> date:
    """Compute Easter Sunday for a given year (Anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def belgian_holidays(year: int) -> set[date]:
    """Belgian public holidays for a given year (including Easter Monday)."""
    easter = _easter(year)
    return {
        date(year, 1, 1),  # New Year
        easter,  # Easter Sunday
        easter.fromordinal(easter.toordinal() + 1),  # Easter Monday
        date(year, 5, 1),  # Labour Day
        easter.fromordinal(easter.toordinal() + 39),  # Ascension
        easter.fromordinal(easter.toordinal() + 49),  # Whit Monday
        date(year, 7, 21),  # Belgian National Day
        date(year, 8, 15),  # Assumption
        date(year, 11, 1),  # All Saints
        date(year, 11, 11),  # Armistice
        date(year, 12, 25),  # Christmas
    }


_HOLIDAY_CACHE: dict[int, set[date]] = {}


def _holidays_for(dates: pd.Series) -> set[date]:
    years = set(dates.dt.year.unique())
    all_holidays: set[date] = set()
    for y in years:
        if y not in _HOLIDAY_CACHE:
            _HOLIDAY_CACHE[int(y)] = belgian_holidays(int(y))
        all_holidays |= _HOLIDAY_CACHE[int(y)]
    return all_holidays


def add_time_features(panel: pd.DataFrame, dimensions: list[str]) -> pd.DataFrame:
    """Add history, calendar, momentum, demand-shape, and lagged-context predictors.

    Lag and rolling features are shifted by one day, so a row's features only
    use sales observed before its target date. Calendar features include
    weekday, weekend, month, quarter, month start, cyclical day/week-of-year,
    Belgian holidays, and payday (last working day of the month). Momentum
    features add rolling volatility/extremes, trend slopes and EWMA levels.
    Demand-shape features capture day/week deltas and zero-sale intermittency.
    Finally, merged business-context columns (pickup-point / supply features)
    are also lagged — past days' context is known at prediction time, so its
    lags are valid next-day predictors. When ``lag_24h_features`` is enabled,
    every configured numeric feature additionally gets a 24h-lagged copy
    (``<name>_lag24h``): next-day forecasts are made with all of the present
    day's data available, so the value 24h ago is known (no leakage).

    Args:
        panel (pd.DataFrame): Dense panel with date, dimension, and sales fields.
        dimensions (list[str]): Columns identifying each independent series.

    Returns:
        pd.DataFrame: Copy of the panel with all feature columns; unavailable
        early-history features are filled with 0.
    """
    result = panel.sort_values([*dimensions, "date"]).copy()
    grouped = result.groupby(dimensions, sort=False, observed=True, dropna=False)
    groups = grouped["units_sold"]

    result["history_days"] = grouped.cumcount()
    for lag in FEATURE_LAGS:
        result[f"lag_{lag}"] = groups.shift(lag)
    for window in ROLLING_WINDOWS:
        result[f"rolling_mean_{window}"] = groups.transform(
            lambda values: values.shift(1).rolling(window, min_periods=1).mean()
        )
        result[f"rolling_std_{window}"] = groups.transform(
            lambda values: values.shift(1).rolling(window, min_periods=2).std()
        )
        result[f"rolling_min_{window}"] = groups.transform(
            lambda values: values.shift(1).rolling(window, min_periods=1).min()
        )
        result[f"rolling_max_{window}"] = groups.transform(
            lambda values: values.shift(1).rolling(window, min_periods=1).max()
        )

    # Momentum: short/medium-term trend slopes (least-squares slope of the
    # last `window` days, excluding the target day).
    for window in TREND_WINDOWS:
        result[f"trend_{window}"] = groups.transform(
            lambda values: values.shift(1)
            .rolling(window, min_periods=3)
            .apply(
                lambda v: np.polyfit(np.arange(len(v)), v, 1)[0]
                if len(v) >= 3
                else 0.0,
                raw=True,
            )
        )

    # Smoothed demand level (exponentially weighted, excluding the target day).
    for span in EWMA_SPANS:
        result[f"ewma_{span}"] = groups.transform(
            lambda values: values.shift(1).ewm(span=span, adjust=False).mean()
        )

    # Momentum ratios: recent vs. longer-term demand level (all strictly lagged).
    if {"rolling_mean_3", "rolling_mean_7"} <= set(result.columns):
        result["momentum_3_7"] = result["rolling_mean_3"] / (
            result["rolling_mean_7"].abs() + 1.0
        )
    if {"rolling_mean_7", "rolling_mean_28"} <= set(result.columns):
        result["momentum_7_28"] = result["rolling_mean_7"] / (
            result["rolling_mean_28"].abs() + 1.0
        )

    # Demand shape: day-over-day and week-over-week changes, computed from
    # PAST days only (lag_1 - lag_2, lag_7 - lag_14) so they are valid at
    # prediction time and never touch the target day. The lag_ prefix marks
    # them as lagged features.
    if {1, 2} <= set(FEATURE_LAGS):
        result["lag_delta_1"] = result["lag_1"] - result["lag_2"]
    if {7, 14} <= set(FEATURE_LAGS):
        result["lag_delta_7"] = result["lag_7"] - result["lag_14"]
        result["lag_pct_change_7"] = (
            (result["lag_7"] - result["lag_14"]) / (result["lag_14"].abs() + 1.0)
        ).clip(-1.0, 10.0)

    # Intermittency: days since the last non-zero sale and the current run of
    # zero-sale days, both strictly before the target date (vectorized).
    pos = result["history_days"].to_numpy()
    sale_prev = (groups.shift(1).fillna(0.0) > 0).to_numpy()
    last_sale = np.where(sale_prev, pos, -1)
    np.maximum.accumulate(last_sale, out=last_sale)
    # last_sale[i] = last_sale_day + 1 (sale_prev[j] marks a sale on day j-1),
    # so days since the last sale strictly before day i is pos - last_sale + 1
    # (sale yesterday -> 1; never sold -> full history length + 1).
    days_since_sale = np.where(last_sale >= 0, pos - last_sale + 1, pos + 1)
    result["days_since_sale"] = days_since_sale.astype("float64")
    result["zero_streak"] = np.where(sale_prev, 0.0, days_since_sale).astype("float64")

    # Lagged business context: pp/supply/po features of past days ARE known
    # when forecasting a future date, so their lags are valid next-day
    # predictors. Short lags (2/3 days) of the key activity drivers capture
    # the most recent momentum (their lag1/lag7 versions dominated the
    # feature importance). All shifted, so no leakage. Built in one concat to
    # avoid fragmenting the frame with dozens of single-column inserts.
    lagged_context = {
        f"{col}_lag{lag}": grouped[col].shift(lag)
        for col in _context_columns(result, dimensions)
        for lag in CONTEXT_LAGS
    }
    lagged_context.update(
        {
            f"{col}_lag{lag}": grouped[col].shift(lag)
            for col in ("n_orders", "n_unique_customers", "n_distinct_products")
            if col in result.columns
            for lag in (2, 3)
        }
    )
    if lagged_context:
        stale = [c for c in lagged_context if c in result.columns]
        if stale:
            result = result.drop(columns=stale)
        result = pd.concat(
            [result, pd.DataFrame(lagged_context, index=result.index)], axis=1
        )

    day_of_year = result["date"].dt.dayofyear
    week_of_year = result["date"].dt.isocalendar().week.astype("float64")
    result["day_of_week"] = result["date"].dt.dayofweek
    result["is_weekend"] = result["day_of_week"].ge(5).astype("int8")
    result["month"] = result["date"].dt.month
    result["quarter"] = result["date"].dt.quarter
    result["is_month_start"] = result["date"].dt.is_month_start.astype("int8")
    result["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    result["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    result["week_of_year_sin"] = np.sin(2 * np.pi * week_of_year / 52.18)
    result["week_of_year_cos"] = np.cos(2 * np.pi * week_of_year / 52.18)

    # Belgian holidays and proximity to next holiday.
    holidays = _holidays_for(result["date"])
    result["is_holiday"] = result["date"].dt.date.isin(holidays).astype("int8")
    # Days until next holiday (capped at 14; 14 means "no holiday within 2 weeks").
    sorted_holidays = sorted(h for h in holidays if h >= result["date"].min().date())
    if sorted_holidays:
        holiday_arr = np.array([np.datetime64(h) for h in sorted_holidays])
        date_arr = result["date"].to_numpy()
        idx = np.searchsorted(holiday_arr, date_arr, side="left")
        valid_idx = idx < len(holiday_arr)
        days_to_holiday = np.full(len(result), 14, dtype="float64")
        days_to_holiday[valid_idx] = (
            holiday_arr[idx[valid_idx]] - date_arr[valid_idx]
        ) / np.timedelta64(1, "D")
        result["days_to_holiday"] = days_to_holiday
    else:
        result["days_to_holiday"] = 14.0

    # Payday: last working day of the month (Belgian salaries typically paid
    # at month end) — a known demand spike driver in retail.
    result["is_payday"] = result["date"].dt.is_month_end.astype("int8")

    # 24h lags of every configured feature: when forecasting the NEXT day,
    # all of the present day's information is available, so each feature's
    # value 24h ago (shift(1) per series) is a known, leakage-free predictor.
    if ADD_LAG24H_FEATURES:
        grouped_features = result.groupby(
            dimensions, sort=False, observed=True, dropna=False
        )
        lag24h_columns = {
            f"{column}_lag24h": grouped_features[column].shift(1)
            for column in NUMERIC_FEATURES
            if column in result.columns
        }
        # The input may already be featured (the next-day forecast path
        # re-runs this on history + future row): drop stale lag24h copies so
        # the recomputed ones do not duplicate them.
        stale = [c for c in lag24h_columns if c in result.columns]
        if stale:
            result = result.drop(columns=stale)
        result = pd.concat(
            [result, pd.DataFrame(lag24h_columns, index=result.index)], axis=1
        )

    # Fill NaN in whichever configured feature columns (and their 24h lags)
    # are present.
    present_features = [c for c in all_model_features() if c in result.columns]
    result[present_features] = result[present_features].fillna(0.0)
    return result
