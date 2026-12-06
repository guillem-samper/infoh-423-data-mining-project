"""Verify customer cleaning persists the same filtered records it returns.

Functions: test_save_clean_customers_returns_only_valid_rows.
"""

import pandas as pd
from dagster import build_asset_context

from dagster_data_mining.defs.data_quality.data_quality import clean_customers
from dagster_data_mining.load_config import settings


# -------------------------------------------------------------------------------------- Persistence


def test_save_clean_customers_returns_only_valid_rows(tmp_path, monkeypatch):
    """Check invalid rows are absent from returned and persisted customer data.

    Args:
        tmp_path: Temporary output directory.
        monkeypatch: Fixture for redirecting the output path.

    Process:
        Clean one valid and one invalid order, then compare the saved dataset.

    Returns:
        None.
    """
    monkeypatch.setattr(settings.paths, "output_processed_tables", tmp_path)
    orders = pd.DataFrame(
        {
            "order_id": [1, 2],
            "ean_code": ["111", "222"],
            "order_datetime": pd.to_datetime(["2025-01-01", "2025-01-01"]),
            "pick_up_date": pd.to_datetime(["2025-01-02", "2025-01-02"]),
            "expiry_date": pd.to_datetime(["2025-01-03", "2025-01-03"]),
            "date_type": ["DLC", "DLC"],
            "new_price": [1.0, 0.0],
            "old_price": [2.0, 2.0],
            "quantity": [1, 1],
        }
    )

    result = clean_customers(build_asset_context(), orders)
    persisted = pd.read_parquet(tmp_path / "clean_customers.parquet")

    assert len(result.value["data"]) == 1
    pd.testing.assert_frame_equal(persisted, result.value["data"].reset_index(drop=True))