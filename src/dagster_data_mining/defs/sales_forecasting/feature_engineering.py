import logging

import numpy as np
import pandas as pd

from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)


feature_engineering_settings = settings.feature_engineering
FEATURE_LAGS = feature_engineering_settings.feature_lags
ROLLING_WINDOWS = feature_engineering_settings.rolling_windows
NUMERIC_FEATURES = feature_engineering_settings.numeric_features


def add_time_features(panel: pd.DataFrame, dimensions: list[str]) -> pd.DataFrame:
    """Add history and calendar predictors independently for each series.

    Lag and rolling features are shifted by one day, so a row's features only
    use sales observed before its target date. Calendar features include
    weekday, weekend, month, and cyclical day-of-year values.

    Args:
        panel (pd.DataFrame): Dense panel with date, dimension, and sales fields.
        dimensions (list[str]): Columns identifying each independent series.

    Returns:
        pd.DataFrame: Copy of the panel with lag, rolling, history, and calendar
        feature columns; unavailable early-history features are filled with 0.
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

    day_of_year = result["date"].dt.dayofyear
    result["day_of_week"] = result["date"].dt.dayofweek
    result["is_weekend"] = result["day_of_week"].ge(5).astype("int8")
    result["month"] = result["date"].dt.month
    result["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    result["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    result[list(NUMERIC_FEATURES)] = result[list(NUMERIC_FEATURES)].fillna(0.0)
    return result
