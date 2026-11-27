import pandas as pd


def resolve_column(
    frame: pd.DataFrame,
    requested: str | None,
    candidates: tuple[str, ...],
    label: str,
) -> str:
    """Find a required input column, honoring an explicit choice first.

    Args:
        frame (pd.DataFrame): Table whose columns are inspected.
        requested (str | None): Explicit column name, or None to auto-detect.
        candidates (tuple[str, ...]): Candidate names checked in order.
        label (str): Human-readable field name used in error messages.

    Raises:
        ValueError: If the requested or any candidate column is unavailable.

    Returns:
        str: Name of the resolved column.
    """
    if requested is not None:
        if requested not in frame.columns:
            raise ValueError(
                f"Configured {label} column {requested!r} is missing. "
                f"Available columns: {list(frame.columns)}"
            )
        return requested

    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    raise ValueError(
        f"Could not identify the {label} column. Pass it explicitly. "
        f"Available columns: {list(frame.columns)}"
    )


def calendar_dates(values: pd.Series) -> pd.Series:
    """Parse values as UTC timestamps and return timezone-naive calendar days.

    Invalid values become ``NaT`` so callers can filter or audit them.

    Args:
        values (pd.Series): Values to parse as timestamps.

    Returns:
        pd.Series: Parsed timestamps converted to day precision.
    """
    return (
        pd.to_datetime(values, errors="coerce", utc=True)
        .dt.tz_convert(None)
        .dt.floor("D")
    )
