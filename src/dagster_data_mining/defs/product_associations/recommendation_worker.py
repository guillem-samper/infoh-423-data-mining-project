"""Generate one temporary recommendation view in an isolated process.

Functions: run_worker.
"""

import json
import sys
from pathlib import Path

from .service import generate_recommendation_view


# -------------------------------------------------------------------------------------- Worker entry point


def run_worker() -> None:
    """Generate a selected view and save it to a temporary output path.

    Args:
        None; request JSON and output path are provided as command arguments.

    Process:
        Load matching evidence, rank the requested view, and write its result.

    Returns:
        None.
    """
    request = json.loads(sys.argv[1])
    table = generate_recommendation_view(Path(request["rule_dir"]), [tuple(item) for item in request["inputs"]], request["source"], request["output_type"], request["backfill"])
    table.to_pickle(sys.argv[2])


if __name__ == "__main__":
    run_worker()