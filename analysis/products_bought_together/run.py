"""Run the complete products-bought-together analysis from configured raw inputs.

Functions:
    run_configured_analysis(configuration=None) -> dict
    main() -> None
"""

import argparse
from datetime import date
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis.products_bought_together.outputs import OUTPUT_FILE_NAMES
from analysis.products_bought_together.pipeline import run_pipeline
from src.dagster_data_mining.load_config import Settings, settings


# ---------------------------------------------------------------------------
# Staged analysis and output publication
# ---------------------------------------------------------------------------


def run_configured_analysis(configuration: Settings | None = None) -> dict:
    """Generate aggregate analyses in staging before publishing their outputs.

    Args:
        configuration: Settings with configured input and output paths; defaults
            to the application's settings when omitted.

    Returns:
        A dictionary containing the output directory and aggregate run report.

    Raises:
        ValueError: If an output would overwrite a configured input.
        RuntimeError: If the pipeline does not produce every required output.
        OSError: If publication fails; earlier files may already be replaced.
    """
    config = configuration if configuration is not None else settings
    destination = config.paths.output_processed_tables
    names = set(OUTPUT_FILE_NAMES.values())
    inputs = {
        config.paths.customer_path.resolve(),
        config.paths.product_reference_path.resolve(),
        config.paths.snapshot_path.resolve(),
    }
    if any((destination / name).resolve() in inputs for name in names):
        raise ValueError("An output path conflicts with a configured raw input.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Validate the complete staged set before replacing destination files.
    with TemporaryDirectory(prefix="pbt-stage-", dir=destination.parent) as directory:
        staged = Path(directory) / "outputs"
        paths = config.paths.model_copy(update={"output_processed_tables": staged})
        staged_config = config.model_copy(update={"paths": paths})
        report = run_pipeline(staged_config)
        missing = sorted(name for name in names if not (staged / name).is_file())
        if missing:
            raise RuntimeError(f"Analysis did not produce required outputs: {missing}")

        destination.mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            try:
                os.replace(staged / name, destination / name)
            except OSError as exc:
                raise OSError(
                    f"Failed to publish {name}; earlier outputs may already have been replaced."
                ) from exc

    return {
        "output_directory": str(destination),
        "analysis": report,
    }


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse an optional output override, run the analysis and print its report.

    Returns:
        None. The aggregate report is printed as JSON to standard output.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 1)[0] if __doc__ else None
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override the configured output directory.",
    )
    parser.add_argument(
        "--mode",
        choices=("run", "freeze", "holdout"),
        default="run",
        help="Run exploratory analysis, freeze candidates, or evaluate a future holdout.",
    )
    parser.add_argument(
        "--freeze-dir", type=Path, help="Directory for frozen candidates and taxonomy."
    )
    parser.add_argument(
        "--holdout-start", type=date.fromisoformat, help="Inclusive date (YYYY-MM-DD)."
    )
    parser.add_argument(
        "--holdout-end", type=date.fromisoformat, help="Exclusive date (YYYY-MM-DD)."
    )
    parser.add_argument(
        "--attest",
        action="store_true",
        help="Attest to input provenance and, for holdout mode, untouched evaluation data.",
    )
    arguments = parser.parse_args()
    config = settings
    if arguments.mode != "run":
        from analysis.products_bought_together.holdout import (
            evaluate_holdout,
            freeze_candidates,
        )

        if arguments.freeze_dir is None or not arguments.attest:
            parser.error("Freeze and holdout modes require --freeze-dir and --attest.")

        if arguments.mode == "freeze":
            if arguments.output_dir or arguments.holdout_start or arguments.holdout_end:
                parser.error("Freeze mode does not accept output or holdout dates.")

            report = freeze_candidates(config, arguments.freeze_dir.resolve(), True)
        else:
            if not (
                arguments.output_dir
                and arguments.holdout_start
                and arguments.holdout_end
            ):
                parser.error(
                    "Holdout mode requires --output-dir, --holdout-start and --holdout-end."
                )

            report = evaluate_holdout(
                config,
                arguments.freeze_dir.resolve(),
                arguments.output_dir.resolve(),
                arguments.holdout_start,
                arguments.holdout_end,
                True,
            )

        print(json.dumps(report, indent=2, default=str))
        return

    if (
        arguments.freeze_dir
        or arguments.holdout_start
        or arguments.holdout_end
        or arguments.attest
    ):
        parser.error("Freeze and holdout arguments require their corresponding mode.")

    if arguments.output_dir is not None:
        paths = config.paths.model_copy(
            update={"output_processed_tables": arguments.output_dir.resolve()}
        )
        config = config.model_copy(update={"paths": paths})

    report = run_configured_analysis(config)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
