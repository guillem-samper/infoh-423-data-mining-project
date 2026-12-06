"""Build and validate calendar-date windows for association analysis.

Functions: build_window_bounds, assert_no_leakage.
"""

from __future__ import annotations

import pandas as pd


# -------------------------------------------------------------------------------------- Analysis windows


def build_window_bounds(splits: dict, first: pd.Timestamp, last: pd.Timestamp) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Build inclusive training, validation and test bounds.

    Args: splits: Configured window boundaries; first: first data date; last: last data date.
    Process: Replace missing boundaries with the corresponding data endpoint.
    Returns: Mapping of window names to inclusive date pairs.
    """
    def parse_timestamp_or_default(value, default):
        """Parse an optional boundary.

        Args: value: Configured date; default: fallback timestamp.
        Process: Convert a provided date or use the fallback.
        Returns: Boundary timestamp.
        """
        return pd.Timestamp(value) if value is not None else default

    return {
        "tuning_train": (parse_timestamp_or_default(splits["train_start"], first), parse_timestamp_or_default(splits["tuning_train_end"], last)),
        "validation": (parse_timestamp_or_default(splits["validation_start"], first), parse_timestamp_or_default(splits["validation_end"], last)),
        "final_train": (parse_timestamp_or_default(splits["train_start"], first), parse_timestamp_or_default(splits["final_train_end"], last)),
        "test": (parse_timestamp_or_default(splits["test_start"], first), parse_timestamp_or_default(splits["test_end"], last)),
    }


def assert_no_leakage(splits: dict, first: pd.Timestamp, last: pd.Timestamp) -> None:
    """Check that analysis windows do not leak across evaluation periods.

    Args: splits: Configured boundaries; first: first data date; last: last data date.
    Process: Build bounds and assert ordering and nonempty windows.
    Returns: None; raises an assertion if boundaries are invalid.
    """
    w = build_window_bounds(splits, first, last)
    assert w["tuning_train"][1] < w["validation"][0], "tuning train must end before validation starts"
    assert w["validation"][1] < w["test"][0], "validation must end before test starts"
    assert w["final_train"][1] < w["test"][0], "final train must end before test starts"
    assert w["tuning_train"][0] <= w["tuning_train"][1] and w["test"][0] <= w["test"][1], "empty window"
