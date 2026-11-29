"""Configure and execute the products-bought-together analysis.

This module defines validated analysis settings, stages the output safely, and
provides the command-line entry point for running the pipeline.
"""

import argparse
from dataclasses import dataclass
from datetime import date
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis.products_bought_together.outputs import OUTPUT_NAME


# ---------------------------------------------------------------------------
# Configuration defaults and validation
# ---------------------------------------------------------------------------


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AnalysisConfig:
    """Store and validate paths, date ranges, and analysis policies."""

    # READ def __post_init__(self) to validate settings and resolve paths
    # -----------------------------------------------------------------------

    # Input and output paths
    customer_path: Path = (
        PROJECT_ROOT / "data" / "raw" / "customer_orders_2024-01_2026-08.parquet"
    )
    product_reference_path: Path = (
        PROJECT_ROOT / "data" / "raw" / "product_reference.parquet"
    )
    snapshot_path: Path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "product_snapshots_bruxelles_2024-01_2026-08.parquet"
    )
    output_directory: Path = PROJECT_ROOT / "data" / "processed"

    # Training and validation date ranges
    training_start: date = date(2024, 12, 2)
    training_end_exclusive: date = date(2026, 3, 1)
    validation_start: date = date(2026, 3, 1)
    validation_end_exclusive: date = date(2026, 9, 1)

    # Taxonomy and itemset configuration
    taxonomy_levels: tuple[str, ...] = (
        "product_ean",
        "product_concept",
        "main_category",
    )
    itemset_lengths: tuple[int, ...] = (2, 3, 4)
    use_joint_count: bool = True
    minimum_joint_count: int = 50
    use_confidence: bool = True
    minimum_confidence: float = 0.1
    use_lift: bool = True
    minimum_lift: float = 1.0
    filter_validation: bool = (
        True  # Keep only rules that meet validation thresholds also
    )
    use_fisher: bool = True  # use Fisher's exact test for significance
    use_by: bool = True  # use Benjamini-Yekutieli correction for multiple testing
    significance_alpha: float = 0.05  # significance level for statistical tests

    # Filtering and preprocessing options
    filter_dlc_expiry: bool = True  # Filter out items past DLC expiry
    filter_ddm_expiry: bool = True  # Filter out items past DDM expiry
    ddm_grace_days: int = 90  # Grace period in days for DDM expiry
    filter_discounted_price: bool = True  # Filter out items with discounted price
    filter_positive_quantity: bool = True  # Filter out items with non-positive quantity
    impute_categories: bool = True  # Impute missing categories, ie fill in missing category values based on available data
    snapshot_history: str = (
        "all"  # Options for snapshot history, e.g., "all" or "training"
    )
    label_policy: str = (
        "unique_mode"  # Options for label policy, e.g., "unique_mode" or "none"
    )

    # Ranking configuration for association rules, specifying the order and direction of ranking (True for ascending, False for descending)
    ranking: tuple[tuple[str, bool], ...] = (
        ("leverage", False),
        ("joint_count", False),
        ("lift", False),
        ("confidence", False),
    )
    snapshot_batch_size: int = 100000  # Number of snapshots to process in each batch

    def __post_init__(self) -> None:
        """Validate settings and resolve relative input/output paths.

        Args:
            None.

        Returns:
            None.

        Raises:
            ValueError: If a setting is invalid or date ranges overlap.
        """
        for field in (
            "use_joint_count",
            "use_confidence",
            "use_lift",
            "filter_validation",
            "use_fisher",
            "use_by",
            "filter_dlc_expiry",
            "filter_ddm_expiry",
            "filter_discounted_price",
            "filter_positive_quantity",
            "impute_categories",
        ):
            if not isinstance(getattr(self, field), bool):
                raise ValueError(f"{field} must be a boolean.")
        for field in (
            "customer_path",
            "product_reference_path",
            "snapshot_path",
            "output_directory",
        ):
            path = Path(getattr(self, field))
            object.__setattr__(
                self, field, path if path.is_absolute() else PROJECT_ROOT / path
            )
        for field in (
            "minimum_joint_count",
            "ddm_grace_days",
            "snapshot_batch_size",
        ):
            if not isinstance(getattr(self, field), int) or isinstance(
                getattr(self, field), bool
            ):
                raise ValueError(f"{field} must be an integer.")
        training_is_valid = self.training_start < self.training_end_exclusive
        validation_is_valid = self.validation_start < self.validation_end_exclusive
        periods_do_not_overlap = (
            self.training_end_exclusive <= self.validation_start
            or self.validation_end_exclusive <= self.training_start
        )
        if not (training_is_valid and validation_is_valid and periods_do_not_overlap):
            raise ValueError(
                "Training and validation ranges must be nonempty and non-overlapping."
            )
        supported_taxonomy_levels = {
            "product_ean",
            "product_concept",
            "main_category",
        }
        if (
            not self.taxonomy_levels
            or len(set(self.taxonomy_levels)) != len(self.taxonomy_levels)
            or not set(self.taxonomy_levels) <= supported_taxonomy_levels
        ):
            raise ValueError("Select distinct, supported taxonomy levels.")
        supported_itemset_lengths = {2, 3, 4}
        if (
            not self.itemset_lengths
            or len(set(self.itemset_lengths)) != len(self.itemset_lengths)
            or not set(self.itemset_lengths) <= supported_itemset_lengths
        ):
            raise ValueError("Select distinct itemset lengths from 2, 3 and 4.")
        if (
            self.minimum_joint_count < 1
            or not 0 <= self.minimum_confidence <= 1
            or not math.isfinite(self.minimum_lift)
            or self.minimum_lift < 0
        ):
            raise ValueError("Invalid rule thresholds.")
        if not 0 < self.significance_alpha < 1 or (self.use_by and not self.use_fisher):
            raise ValueError("Alpha must be in (0, 1), and BY requires Fisher.")
        if self.ddm_grace_days < 0 or self.snapshot_batch_size < 1:
            raise ValueError(
                "Grace period must be nonnegative and batch size positive."
            )
        if self.snapshot_history not in {"all", "training"}:
            raise ValueError("Snapshot history must be 'all' or 'training'.")
        if self.label_policy not in {"unique_mode", "none"}:
            raise ValueError("Label policy must be 'unique_mode' or 'none'.")
        valid_keys = {
            "leverage",
            "joint_count",
            "lift",
            "confidence",
            "support",
            "conviction",
            "consequent_coverage",
        }
        if (
            not self.ranking
            or len({key for key, _ in self.ranking}) != len(self.ranking)
            or any(
                key not in valid_keys or not isinstance(ascending, bool)
                for key, ascending in self.ranking
            )
        ):
            raise ValueError(
                "Ranking must contain distinct supported metrics and boolean "
                "directions."
            )


# ---------------------------------------------------------------------------
# Safe output publication and command-line entry point
# ---------------------------------------------------------------------------


# Edit the defaults above to configure the analysis.
CONFIG = AnalysisConfig()


def run_configured_analysis(configuration: AnalysisConfig = CONFIG) -> dict:
    """Run the pipeline in a staging directory and publish its verified output.

    Args:
        configuration: Validated settings for the requested analysis.

    Returns:
        The final output directory and pipeline report.

    Raises:
        ValueError: If the output path conflicts with one of the inputs.
        RuntimeError: If the pipeline fails to produce its expected output.
        OSError: If publishing the verified output fails.
    """
    from analysis.products_bought_together.pipeline import run_pipeline

    destination = configuration.output_directory
    target = destination / OUTPUT_NAME
    inputs = {
        configuration.customer_path.resolve(),
        configuration.product_reference_path.resolve(),
        configuration.snapshot_path.resolve(),
    }
    if target.resolve() in inputs:
        raise ValueError("The output path conflicts with a configured input.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pbt-stage-", dir=destination.parent) as directory:
        staged = Path(directory)
        report = run_pipeline(configuration, staged)
        source = staged / OUTPUT_NAME
        if not source.is_file():
            raise RuntimeError(f"Analysis did not produce {OUTPUT_NAME}.")
        destination.mkdir(parents=True, exist_ok=True)
        os.replace(source, target)
    return {"output_directory": str(destination), "analysis": report}


def main() -> None:
    """Parse command-line arguments and print the analysis report.

    Args:
        None.

    Returns:
        None.
    """
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run_configured_analysis(), indent=2, default=str))


if __name__ == "__main__":
    main()
