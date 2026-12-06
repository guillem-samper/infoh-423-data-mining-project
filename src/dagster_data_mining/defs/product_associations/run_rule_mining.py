"""Run association rule mining and test evaluation from raw project data.

Functions: load_configuration, validate_configuration, check_available_memory,
load_clean_inputs, build_period_views, decorate_rule_metadata, save_outputs,
run_mining, run_rule_evaluation, run_command.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import psutil
import yaml

from .rule_mining import build_basket_tables, build_taxonomy
from .rule_candidates import assign_clearest_levels, build_cosine_pairs, build_directed_rules, build_level_views, calculate_ancestor_lift, calculate_candidate_scores, mine_level_candidates
from .rule_evaluation import calculate_sensitivity, evaluate_candidates, summarize_evaluation, summarize_levels
from .pbt.validate import resample_weights
from .reference import build_cutoff_reference
from .recommender import build_catalogue
from dagster_data_mining.defs.data_quality.data_quality import clean_customers
from dagster_data_mining.defs.shared.raw_ingestion import DataPaths, raw_customers, raw_product_reference, raw_product_snapshots
from dagster_data_mining.load_config import PROJECT_ROOT

ROOT = PROJECT_ROOT
LOGGER = logging.getLogger("products_bought_together.rule_mining")


# -------------------------------------------------------------------------------------- Configuration


def load_configuration(path: Path) -> dict:
    """Load and validate a rule-mining YAML configuration.

    Args:
        path: YAML file path.

    Process:
        Parse the configuration and validate date and threshold invariants.

    Returns:
        Validated configuration dictionary.
    """
    with path.open(encoding="utf-8") as source:
        configuration = yaml.safe_load(source)
    validate_configuration(configuration)
    return configuration


def validate_configuration(configuration: dict) -> None:
    """Reject configurations that would violate split or scoring invariants.

    Args:
        configuration: Parsed rule-mining settings.

    Process:
        Check disjoint windows, final-training coverage, thresholds and weights.

    Returns:
        None; raises ValueError for invalid settings.
    """
    windows = {key: pd.Timestamp(value).normalize() for key, value in configuration["windows"].items()}
    if not (windows["final_start"] == windows["tuning_start"] <= windows["tuning_end"] < windows["validation_start"] <= windows["validation_end"] == windows["final_end"] < windows["test_start"] <= windows["test_end"]):
        raise ValueError("Invalid chronological training, validation, or test windows")
    if configuration["min_baskets"] < 1 or configuration["min_users"] < 1 or configuration["bootstrap_resamples"] < 20:
        raise ValueError("Minimum counts must be positive and bootstrap_resamples must be at least 20")
    if not 0 < configuration["fdr"] <= 1 or configuration["bootstrap_chunk"] < 1:
        raise ValueError("Invalid FDR or bootstrap chunk size")
    weights = configuration["weights"]
    if set(weights) != {"strength", "stability", "materiality", "balance", "significance"} or min(weights.values()) < 0 or sum(weights.values()) <= 0:
        raise ValueError("Invalid composite weights")
    bins = configuration["basket_size_bins"]
    if not bins or sorted(set(bins)) != bins or bins[0] != 1:
        raise ValueError("Basket size bins must start at 1 and be strictly increasing")


def check_available_memory(minimum_gib: float) -> None:
    """Stop before memory-intensive calculations when headroom is insufficient.

    Args:
        minimum_gib: Minimum available system memory in GiB.

    Process:
        Compare available physical memory with the configured floor.

    Returns:
        None; raises MemoryError when the memory floor is not met.
    """
    available = psutil.virtual_memory().available / 1024**3
    if available < minimum_gib:
        raise MemoryError(f"Available memory {available:.2f} GiB is below the {minimum_gib:.2f} GiB floor")


# -------------------------------------------------------------------------------------- Input preparation


def load_clean_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw project inputs and clean customer orders through the shared asset.

    Args:
        None.

    Process:
        Use the existing ingestion assets and the corrected customer-cleaning asset.

    Returns:
        Clean customer orders, raw product reference, and raw snapshots.
    """
    paths = DataPaths()
    orders = clean_customers(raw_customers(paths)).value
    return orders, raw_product_reference(paths), raw_product_snapshots(paths)


def build_period_views(orders: pd.DataFrame, taxonomy: pd.DataFrame, ancestors: pd.DataFrame, start: str, end: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Build sparse matrices and metadata for a single inclusive order-date window.

    Args:
        orders: Clean customer order lines.
        taxonomy: Cutoff-specific product mapping.
        ancestors: Cutoff-specific concept ancestors.
        start: Inclusive order-date start.
        end: Inclusive order-date end.

    Process:
        Restrict order dates, deduplicate presences, and construct aligned views.

    Returns:
        Level views, basket metadata, and item presence records.
    """
    selected = orders.loc[orders["order_date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    if selected.empty:
        raise ValueError(f"No cleaned orders found between {start} and {end}")
    items, baskets = build_basket_tables(selected, taxonomy)
    return build_level_views(items, baskets, taxonomy, ancestors), baskets, items


def decorate_rule_metadata(rules: pd.DataFrame, taxonomy: pd.DataFrame, ancestors: pd.DataFrame, product_names: pd.Series) -> pd.DataFrame:
    """Attach human-readable labels and parent metadata to rule directions.

    Args:
        rules: Directed rules from one or more levels.
        taxonomy: Final-training taxonomy.
        ancestors: Final-training concept-category mapping.
        product_names: Product names obtained only from final-training orders.

    Process:
        Resolve product names and product or concept parent labels by item type.

    Returns:
        Enriched directed rules without altering scores.
    """
    output = rules.copy()
    concept = taxonomy.set_index("ean_code")["product_concept"]
    category = ancestors.set_index("product_concept")["modal_category"]
    for side in ("antecedent", "consequent"):
        product = output[f"{side}_type"] == "product"
        concept_item = output[f"{side}_type"] == "concept"
        output[f"{side}_name"] = output[side]
        output.loc[product, f"{side}_name"] = output.loc[product, side].map(product_names).fillna(output.loc[product, side])
        output[f"{side}_parent"] = None
        output.loc[product, f"{side}_parent"] = output.loc[product, side].map(concept)
        output.loc[concept_item, f"{side}_parent"] = output.loc[concept_item, side].map(category)
    return output


# -------------------------------------------------------------------------------------- Pipeline and persistence


def save_outputs(output_dir: Path, tables: dict[str, pd.DataFrame], manifest: dict) -> None:
    """Persist Parquet outputs and a reproducibility manifest to a new run directory.

    Args:
        output_dir: Previously unused run directory.
        tables: Output names and data frames.
        manifest: Configuration, provenance and run metadata.

    Process:
        Refuse existing directories, write each table, then write the manifest.

    Returns:
        None.
    """
    staging = output_dir.with_name(f".{output_dir.name}.partial")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    staging.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_parquet(staging / f"{name}.parquet", index=False)
    with (staging / "manifest.json").open("w", encoding="utf-8") as destination:
        json.dump(manifest, destination, indent=2, default=str)
    staging.rename(output_dir)


def run_mining(orders: pd.DataFrame, reference: pd.DataFrame, snapshots: pd.DataFrame, configuration: dict, output_dir: Path) -> dict:
    """Mine and save frozen training rules without accessing the test period.

    Args:
        orders: Clean customer orders.
        reference: Raw product reference.
        snapshots: Raw product snapshots.
        configuration: Validated run settings.
        output_dir: New directory under the processed data location.

    Process:
        Build cutoff-specific mappings and training matrices, then mine and
        save rules, pair evidence, cosine and the training catalogue.

    Returns:
        Run manifest with output counts and provenance limitations.
    """
    validate_configuration(configuration)
    check_available_memory(configuration["minimum_available_gib"])
    windows = configuration["windows"]
    tuning_reference = build_cutoff_reference(reference, snapshots, windows["tuning_end"])
    final_reference = build_cutoff_reference(reference, snapshots, windows["final_end"])
    tuning_taxonomy, tuning_ancestors = build_taxonomy(tuning_reference)
    taxonomy, ancestors = build_taxonomy(final_reference)
    tuning_views, tuning_baskets, _ = build_period_views(orders, tuning_taxonomy, tuning_ancestors, windows["tuning_start"], windows["tuning_end"])
    validation_views, validation_baskets, _ = build_period_views(orders, tuning_taxonomy, tuning_ancestors, windows["validation_start"], windows["validation_end"])
    train_views, train_baskets, training_items = build_period_views(orders, taxonomy, ancestors, windows["final_start"], windows["final_end"])
    LOGGER.info("Mining final training baskets: %d", len(train_baskets))
    check_available_memory(configuration["minimum_available_gib"])
    candidates = mine_level_candidates(train_views, taxonomy, configuration["min_baskets"], configuration["min_users"])
    scored = {}
    for level, frame in candidates.items():
        LOGGER.info("Scoring %s: %d candidates", level, len(frame))
        scored[level] = calculate_candidate_scores(level, frame, train_views, tuning_views, validation_views, train_baskets, configuration)
    calculate_ancestor_lift(scored, train_views, taxonomy, configuration["r_factor"])
    assign_clearest_levels(scored, taxonomy, ancestors)
    final_orders = orders.loc[orders["order_date"].between(pd.Timestamp(windows["final_start"]), pd.Timestamp(windows["final_end"]))]
    names = final_orders.sort_values(["order_date", "order_id"]).drop_duplicates("ean_code", keep="last").set_index("ean_code")["product_name"]
    full_rules = decorate_rule_metadata(build_directed_rules(scored, False), taxonomy, ancestors, names)
    interesting_rules = decorate_rule_metadata(build_directed_rules(scored, True), taxonomy, ancestors, names)
    clear_rules = interesting_rules.loc[interesting_rules["level"] == interesting_rules["clearest_level"]].drop_duplicates(["clearest_level", "clearest_item_i", "clearest_item_j"])
    level_summary = summarize_levels(scored, train_views)
    check_available_memory(configuration["minimum_available_gib"])
    cosine = build_cosine_pairs(train_views)
    catalogue = build_catalogue(training_items, taxonomy, ancestors, names)
    tables = {"full_rules": full_rules, "interesting_rules": interesting_rules, "clearest_rules": clear_rules, "item_cosine": cosine, "training_candidates": pd.concat(scored.values(), ignore_index=True), "level_comparison": level_summary, "catalogue": catalogue, "taxonomy": taxonomy, "ancestors": ancestors}
    manifest = {"operation": "mine", "created_utc": datetime.now(timezone.utc).isoformat(), "configuration": configuration, "basket_counts": {"tuning": len(tuning_baskets), "validation": len(validation_baskets), "final_training": len(train_baskets)}, "output_rows": {name: len(frame) for name, frame in tables.items()}, "taxonomy_provenance": "Snapshot imputation restricted to each training cutoff; static reference as-of provenance is unverified.", "test_provenance": "The 2026 test period was previously analyzed and is not an untouched holdout.", "training_interval_decision": "Analytic log-Poisson size-adjusted interval treats expectation as fixed and does not model within-user dependence.", "stability_decision": "Undefined stability is unverified and cannot establish a clear level."}
    manifest["direct_ancestor_rules_excluded"] = True
    save_outputs(output_dir, tables, manifest)
    return manifest


def run_rule_evaluation(orders: pd.DataFrame, rule_dir: Path, output_dir: Path, reference: pd.DataFrame | None = None, snapshots: pd.DataFrame | None = None) -> dict:
    """Evaluate a frozen mining run on its configured test period.

    Args:
        orders: Clean customer order lines.
        rule_dir: Completed mining run containing frozen artifacts.
        output_dir: New directory for evaluation outputs.
        reference: Raw reference for reconstructing legacy runs.
        snapshots: Raw snapshots for reconstructing legacy runs.

    Process:
        Load frozen candidate evidence and taxonomy, reconstruct the required
        views, and evaluate without changing the saved training rules.

    Returns:
        Evaluation manifest and output counts.
    """
    with (rule_dir / "manifest.json").open(encoding="utf-8") as source:
        training_manifest = json.load(source)
    configuration = training_manifest["configuration"]
    validate_configuration(configuration)
    windows = configuration["windows"]
    if (rule_dir / "taxonomy.parquet").is_file() and (rule_dir / "ancestors.parquet").is_file():
        taxonomy = pd.read_parquet(rule_dir / "taxonomy.parquet")
        ancestors = pd.read_parquet(rule_dir / "ancestors.parquet")
    elif reference is not None and snapshots is not None:
        taxonomy, ancestors = build_taxonomy(build_cutoff_reference(reference, snapshots, windows["final_end"]))
    else:
        raise ValueError("Legacy runs require raw reference and snapshots to reconstruct taxonomy")
    candidates = pd.read_parquet(rule_dir / "training_candidates.parquet")
    scored = {level: candidates.loc[candidates["level"].eq(level)].reset_index(drop=True) for level in ("L0", "L1", "L2", "cross")}
    train_views, train_baskets, _ = build_period_views(orders, taxonomy, ancestors, windows["final_start"], windows["final_end"])
    if len(train_baskets) != training_manifest["basket_counts"]["final_training"]:
        raise ValueError("Training basket count differs from the frozen mining run")
    final_orders = orders.loc[orders["order_date"].between(pd.Timestamp(windows["final_start"]), pd.Timestamp(windows["final_end"]))]
    names = final_orders.sort_values(["order_date", "order_id"]).drop_duplicates("ean_code", keep="last").set_index("ean_code")["product_name"]
    test_views, test_baskets, _ = build_period_views(orders, taxonomy, ancestors, windows["test_start"], windows["test_end"])
    weights = resample_weights(test_views["L0"].n_users, configuration["bootstrap_resamples"], configuration["seed"])
    evaluated = {level: evaluate_candidates(level, frame, test_views, configuration, weights, test_baskets) for level, frame in scored.items()}
    evaluation_summary = summarize_evaluation(evaluated, configuration["top_k"])
    sensitivity = pd.concat([calculate_sensitivity(level, evaluated[level], train_views, test_views, configuration, weights) for level in ("L0", "L1", "L2")], ignore_index=True) if configuration.get("sensitivity_enabled", True) else pd.DataFrame(columns=["level", "variant", "rules"])
    evaluation_full = decorate_rule_metadata(build_directed_rules(evaluated, False), taxonomy, ancestors, names)
    evaluation_interesting = decorate_rule_metadata(build_directed_rules(evaluated, True), taxonomy, ancestors, names)
    tables = {"evaluation_full_rules": evaluation_full, "evaluation_interesting_rules": evaluation_interesting, "evaluation_summary": evaluation_summary, "sensitivity": sensitivity}
    manifest = {"operation": "evaluate_rules", "created_utc": datetime.now(timezone.utc).isoformat(), "task1_run": str(rule_dir.resolve()), "configuration": configuration, "basket_counts": {"test": len(test_baskets)}, "output_rows": {name: len(frame) for name, frame in tables.items()}, "test_provenance": "The 2026 test period was previously analyzed and is not an untouched holdout.", "input_provenance": "Training basket counts are checked; input contents are not fingerprinted."}
    save_outputs(output_dir, tables, manifest)
    return manifest


def run_command() -> None:
    """Run rule mining from the command line with a versioned output directory.

    Args:
        None; arguments are parsed from the command line.

    Process:
        Load settings and clean inputs, run mining and evaluation, and log output.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description="Mine and evaluate association rules")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "processed" / "products_bought_together")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    configuration = load_configuration(arguments.config)
    check_available_memory(configuration["minimum_available_gib"])
    orders, reference, snapshots = load_clean_inputs()
    output = arguments.output_root / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    manifest = run_mining(orders, reference, snapshots, configuration, output)
    LOGGER.info("Saved %s with counts: %s", output, manifest["output_rows"])


if __name__ == "__main__":
    run_command()