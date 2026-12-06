"""Build cutoff-specific product references without shared-file side effects.

Functions: build_cutoff_reference.
"""

import pandas as pd


# -------------------------------------------------------------------------------------- Reference preparation


def build_cutoff_reference(reference: pd.DataFrame, snapshots: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Clean the product reference using snapshots available through the cutoff.

    Args:
        reference: Raw product reference.
        snapshots: Raw product snapshots.
        cutoff: Inclusive snapshot-date cutoff.

    Process:
        Restrict snapshots to the cutoff and apply the shared cleaner's category
        imputation, without writing its shared processed output.

    Returns:
        A cutoff-specific reference with missing categories imputed.
    """
    dates = pd.to_datetime(snapshots["snapshot_date"]).dt.normalize()
    eligible = snapshots.loc[dates <= pd.Timestamp(cutoff)]
    categories = eligible[["ean_code", "category"]].drop_duplicates("ean_code").set_index("ean_code")["category"]
    cleaned = reference.copy()
    cleaned["main_category"] = cleaned["main_category"].fillna(cleaned["ean_code"].map(categories))
    return cleaned