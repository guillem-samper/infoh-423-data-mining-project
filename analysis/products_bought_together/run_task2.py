"""Run Task 2 catalogue search, recommendations and offline evaluation.

Functions: load_run, prepare_inputs, save_run, run_command.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
import yaml
from dagster import build_asset_context

from run_task1 import ROOT, check_available_memory, load_clean_inputs, validate_configuration
from task1 import build_basket_tables, build_taxonomy
from task2 import build_catalogue, build_cosine_rules, build_rule_index, recommend_all
from dagster_data_mining.defs.data_quality.data_quality import clean_product_reference

LOGGER = logging.getLogger("products_bought_together.task2")


# -------------------------------------------------------------------------------------- Inputs


def load_run(path: Path) -> dict:
    """Load and validate the selected Task 1 run manifest.

    Args:
        path: Directory holding one complete Task 1 run.

    Process:
        Check required parquet files and validate their recorded split settings.

    Returns:
        Parsed run manifest.
    """
    for name in ("manifest.json", "full_rules.parquet", "interesting_rules.parquet", "item_cosine.parquet"):
        if not (path / name).is_file():
            raise ValueError(f"Task 1 run is missing {name}: {path}")
    with (path / "manifest.json").open(encoding="utf-8") as source:
        manifest = json.load(source)
    validate_configuration(manifest["configuration"])
    return manifest


def prepare_inputs(orders: pd.DataFrame, reference: pd.DataFrame, snapshots: pd.DataFrame, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build a cutoff-specific training catalogue and aligned basket data.

    Args:
        orders: Clean customer order lines.
        reference: Raw product reference.
        snapshots: Raw snapshot records.
        start: Inclusive training start date.
        end: Inclusive training end and taxonomy cutoff.

    Process:
        Clean reference using snapshots through the cutoff, then build basket
        presences and names using training orders only.

    Returns:
        Catalogue, taxonomy, concept ancestors and training item presences.
    """
    dates = pd.to_datetime(snapshots["snapshot_date"]).dt.normalize()
    cleaned_reference = clean_product_reference(build_asset_context(), reference, snapshots.loc[dates <= pd.Timestamp(end)]).value["data"]
    taxonomy, ancestors = build_taxonomy(cleaned_reference)
    training = orders.loc[orders["order_date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    if training.empty:
        raise ValueError(f"No cleaned orders found between {start} and {end}")
    items, _ = build_basket_tables(training, taxonomy)
    names = training.sort_values(["order_date", "order_id"]).drop_duplicates("ean_code", keep="last").set_index("ean_code")["product_name"]
    return build_catalogue(items, taxonomy, ancestors, names), taxonomy, ancestors, items


def save_run(output_root: Path, tables: dict[str, pd.DataFrame], manifest: dict) -> Path:
    """Save Task 2 tables and provenance in a new versioned directory.

    Args:
        output_root: Parent directory for recommendation or evaluation runs.
        tables: Parquet output names and frames.
        manifest: Reproducibility and policy metadata.

    Process:
        Create a unique directory and write all tables and a JSON manifest.

    Returns:
        Created output directory.
    """
    output = output_root / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_parquet(output / f"{name}.parquet", index=False)
    with (output / "manifest.json").open("w", encoding="utf-8") as destination:
        json.dump(manifest, destination, indent=2, default=str)
    return output


# -------------------------------------------------------------------------------------- Command line


def run_command() -> None:
    """Search, recommend, or evaluate using a selected Task 1 run.

    Args:
        None; command-line arguments provide the run and operation.

    Process:
        Prepare the training catalogue and execute the requested operation;
        persist recommendation or evaluation outputs without overwriting runs.

    Returns:
        None; prints search results or the saved output location.
    """
    parser = argparse.ArgumentParser(description="Search, recommend, or evaluate products bought together")
    parser.add_argument("--rule-run", required=True, type=Path, help="Task 1 run directory")
    operations = parser.add_mutually_exclusive_group(required=True)
    operations.add_argument("--search", help="Case-insensitive catalogue search")
    operations.add_argument("--item", action="append", metavar="TYPE:ID", help="Explicit input item; repeat for mixed baskets")
    operations.add_argument("--evaluate", action="store_true", help="Tune on validation and evaluate on test")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "processed" / "products_bought_together" / "task2")
    parser.add_argument("--top-k", type=int, default=10, help="Backfill target for a recommendation request")
    cosine_selection = parser.add_mutually_exclusive_group()
    cosine_selection.add_argument("--cosine-min-cooccurrence", type=int, help="Shared manual cosine minimum; defaults to 1")
    cosine_selection.add_argument("--evaluation-run", type=Path, help="Use product and concept thresholds from a saved Task 2 evaluation")
    parser.add_argument("--evaluation-config", type=Path, default=Path(__file__).with_name("task2_config.yaml"), help="Evaluation settings YAML")
    parser.add_argument("--no-backfill", action="store_true")
    parser.add_argument("--current-stock", action="store_true", help="Unavailable until a live stock source is supplied")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if arguments.current_stock:
        parser.error("Current-stock filtering and stock-dependent backfill are disabled: no live stock source is available")
    if arguments.evaluation_run is not None and arguments.item is None:
        parser.error("--evaluation-run is only available with --item")
    if arguments.top_k < 1 or (arguments.cosine_min_cooccurrence is not None and arguments.cosine_min_cooccurrence < 1):
        parser.error("--top-k and --cosine-min-cooccurrence must be positive")
    manifest = load_run(arguments.rule_run)
    configuration = manifest["configuration"]
    windows = configuration["windows"]
    with arguments.evaluation_config.open(encoding="utf-8") as source:
        evaluation_settings = yaml.safe_load(source)
    check_available_memory(evaluation_settings["minimum_available_gib"])
    catalogue_path = arguments.rule_run / "catalogue.parquet"
    catalogue_provenance = "Reconstructed from current raw data; identical historical inputs cannot be verified."
    if not arguments.evaluate and catalogue_path.is_file():
        catalogue = pd.read_parquet(catalogue_path)
        catalogue_provenance = "Saved training catalogue"
    else:
        orders, reference, snapshots = load_clean_inputs()
        check_available_memory(evaluation_settings["minimum_available_gib"])
        if all((arguments.rule_run / f"{name}.parquet").is_file() for name in ("catalogue", "taxonomy", "ancestors")):
            catalogue = pd.read_parquet(catalogue_path)
            catalogue_provenance = "Saved training catalogue"
            taxonomy = pd.read_parquet(arguments.rule_run / "taxonomy.parquet")
            ancestors = pd.read_parquet(arguments.rule_run / "ancestors.parquet")
            training = orders.loc[orders["order_date"].between(pd.Timestamp(windows["final_start"]), pd.Timestamp(windows["final_end"]))]
            training_items, _ = build_basket_tables(training, taxonomy)
        else:
            catalogue, taxonomy, ancestors, training_items = prepare_inputs(orders, reference, snapshots, windows["final_start"], windows["final_end"])
        check_available_memory(evaluation_settings["minimum_available_gib"])
        expected_baskets = manifest.get("basket_counts", {}).get("final_training")
        if expected_baskets is not None and training_items["order_id"].nunique() != expected_baskets:
            raise ValueError("Current cleaned training basket count differs from the selected Task 1 run")
    if arguments.search is not None:
        matches = catalogue.loc[catalogue["item"].astype(str).str.contains(arguments.search, case=False, regex=False) | catalogue["name"].astype(str).str.contains(arguments.search, case=False, regex=False)]
        print(matches.to_string(index=False))
        return
    if arguments.evaluate:
        from task2_evaluation import evaluate_pipeline

        tables, details = evaluate_pipeline(orders, reference, snapshots, arguments.rule_run, manifest, catalogue, taxonomy, ancestors, training_items, evaluation_settings)
    else:
        inputs = []
        for value in arguments.item:
            kind, separator, identifier = value.partition(":")
            if not separator or kind not in {"product", "concept"} or not identifier:
                parser.error("Each --item must be product:ID or concept:ID")
            inputs.append((kind, identifier))
        thresholds = {"product": arguments.cosine_min_cooccurrence or 1, "concept": arguments.cosine_min_cooccurrence or 1}
        if arguments.evaluation_run is not None:
            with (arguments.evaluation_run / "manifest.json").open(encoding="utf-8") as source:
                evaluation_manifest = json.load(source)
            if evaluation_manifest.get("operation") != "evaluate" or Path(evaluation_manifest.get("task1_run", "")).resolve() != arguments.rule_run.resolve():
                raise ValueError("Evaluation must refer to the selected Task 1 run")
            thresholds = evaluation_manifest["cosine_thresholds"]
            if set(thresholds) != {"product", "concept"} or any(not isinstance(value, int) or value < 1 for value in thresholds.values()):
                raise ValueError("Evaluation contains invalid cosine thresholds")
        full = pd.read_parquet(arguments.rule_run / "full_rules.parquet")
        interesting = pd.read_parquet(arguments.rule_run / "interesting_rules.parquet")
        filters = []
        for item_type, level in (("product", "L0"), ("concept", "L1")):
            identifiers = sorted({identifier for kind, identifier in inputs if kind == item_type})
            if identifiers:
                for column in ("item_i", "item_j"):
                    filters.append([("level", "=", level), (column, "in", identifiers)])
        cosine_pairs = pd.read_parquet(arguments.rule_run / "item_cosine.parquet", filters=filters)
        minimum_counts = cosine_pairs["level"].map({"L0": thresholds["product"], "L1": thresholds["concept"]})
        cosine = build_cosine_rules(cosine_pairs.loc[cosine_pairs["a"] >= minimum_counts])
        tables = recommend_all(inputs, build_rule_index(full), build_rule_index(interesting), build_rule_index(cosine), catalogue, not arguments.no_backfill, arguments.top_k)
        details = {"operation": "recommend", "inputs": inputs, "backfill": not arguments.no_backfill, "backfill_target": arguments.top_k, "cosine_thresholds": thresholds, "evaluation_run": str(arguments.evaluation_run.resolve()) if arguments.evaluation_run else None, "current_stock": "disabled", "popularity_source": "training"}
    details.update({"created_utc": datetime.now(timezone.utc).isoformat(), "task1_run": str(arguments.rule_run.resolve()), "task1_created_utc": manifest.get("created_utc"), "windows": windows, "catalogue_provenance": catalogue_provenance, "output_rows": {name: len(frame) for name, frame in tables.items()}})
    output = save_run(arguments.output_root, tables, details)
    LOGGER.info("Saved Task 2 output: %s", output)


if __name__ == "__main__":
    run_command()