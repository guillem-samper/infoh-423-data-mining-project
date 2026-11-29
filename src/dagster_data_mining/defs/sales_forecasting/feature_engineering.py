import logging
from datetime import date

import numpy as np
import pandas as pd

from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)


feature_engineering_settings = settings.feature_engineering
FEATURE_LAGS = feature_engineering_settings.feature_lags
ROLLING_WINDOWS = feature_engineering_settings.rolling_windows
NUMERIC_FEATURES = feature_engineering_settings.numeric_features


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
    """Add history, calendar, and momentum predictors per series.

    Lag and rolling features are shifted by one day, so a row's features only
    use sales observed before its target date. Calendar features include
    weekday, weekend, month, cyclical day-of-year, Belgian holidays, and
    payday (last working day of the month). Momentum features add rolling
    volatility and a short-term trend slope.

    Args:
        panel (pd.DataFrame): Dense panel with date, dimension, and sales fields.
        dimensions (list[str]): Columns identifying each independent series.

    Returns:
        pd.DataFrame: Copy of the panel with all feature columns; unavailable
        early-history features are filled with 0.
    """
    result = panel.sort_values([*dimensions, "date"]).copy()
    groups = result.groupby(dimensions, sort=False, observed=True, dropna=False)[
        "units_sold"
    ]

    result["history_days"] = result.groupby(
        dimensions, sort=False, observed=True, dropna=False
    ).cumcount()
    for lag in FEATURE_LAGS:
        result[f"lag_{lag}"] = groups.shift(lag)
    for window in ROLLING_WINDOWS:
        result[f"rolling_mean_{window}"] = groups.transform(
            lambda values: values.shift(1).rolling(window, min_periods=1).mean()
        )

    # Momentum: rolling volatility and short-term trend (slope of last 7 days).
    for window in ROLLING_WINDOWS:
        result[f"rolling_std_{window}"] = groups.transform(
            lambda values: values.shift(1).rolling(window, min_periods=2).std()
        )
    result["trend_7"] = groups.transform(
        lambda values: values.shift(1)
        .rolling(7, min_periods=3)
        .apply(
            lambda v: np.polyfit(np.arange(len(v)), v, 1)[0] if len(v) >= 3 else 0.0,
            raw=True,
        )
    )

    day_of_year = result["date"].dt.dayofyear
    result["day_of_week"] = result["date"].dt.dayofweek
    result["is_weekend"] = result["day_of_week"].ge(5).astype("int8")
    result["month"] = result["date"].dt.month
    result["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    result["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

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

    # Fill NaN in whichever configured feature columns are present.
    present_features = [c for c in NUMERIC_FEATURES if c in result.columns]
    result[present_features] = result[present_features].fillna(0.0)
    return result
