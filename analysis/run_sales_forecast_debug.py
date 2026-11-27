"""Debug driver for the sales-forecasting pipeline.

Runs the whole pipeline over the project's real inputs and writes outputs to
the configured debug directory
(``paths.sales_forecasting_debug_output_dir`` in config.toml), so
breakpoints in the pipeline stages can be hit against real data without
clobbering the regular sales-forecasting outputs. Not part of the Dagster
migration; delete once the pipeline has been validated.
"""

import logging

from dagster_data_mining.defs.sales_forecasting.pipeline import run_forecast_pipeline
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)


def main() -> None:
    """Run the forecast workflow with the project's configured paths."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    output_dir = settings.paths.sales_forecasting_debug_output_dir

    audit = run_forecast_pipeline(
        orders_path=settings.paths.customer_path,
        reference_path=settings.paths.product_reference_path,
        snapshots_path=settings.paths.snapshot_path,
        output_dir=output_dir,
        include_products=False,
    )

    logger.info("Debug run finished; audit summary:")
    for key, value in audit.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
