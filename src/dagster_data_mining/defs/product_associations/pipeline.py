"""Define Dagster assets and jobs for product associations.

Functions: create_run_path, mine_associations, evaluate_rules,
evaluate_association_rules, evaluate_recommender, evaluate_recommendations,
generate_lists, generate_temporary_recommendations, build_definitions.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import yaml
from dagster import AssetExecutionContext, AssetIn, AssetSelection, Config, Definitions, Output, asset, define_asset_job, definitions, job, mem_io_manager, op

from dagster_data_mining.load_config import settings
from .run_rule_mining import load_configuration, run_mining, run_rule_evaluation, save_outputs
from .run_recommender import load_run, prepare_inputs
from .service import generate_recommendations, load_catalogue
from .rule_mining import build_basket_tables
from .recommender_evaluation import evaluate_pipeline

ROOT = settings.paths.output_processed_tables / "products_bought_together"
CONFIG_PATH = Path(__file__).with_name("config.yaml")
EVALUATION_CONFIG_PATH = Path(__file__).with_name("recommender_config.yaml")


# -------------------------------------------------------------------------------------- Configuration


class MiningConfig(Config):
    """Settings for a manually requested mining run."""

    config_path: str = str(CONFIG_PATH)


class RecommendationConfig(Config):
    """Specify a basket and its selected frozen recommendation indexes."""

    rule_dir: str
    inputs: list[str]
    backfill: bool = True
    product_min_cooccurrence: int = 1
    concept_min_cooccurrence: int = 1


def create_run_path(root: Path) -> Path:
    """Create a unique path for a future versioned output.

    Args:
        root: Parent output directory.

    Process:
        Combine the current UTC time with a random identifier.

    Returns:
        An unused output path without creating it.
    """
    return root / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"


# -------------------------------------------------------------------------------------- Mining and evaluation


@asset(group_name="product_associations", ins={"clean_customers": AssetIn(key="prep_customers")})
def mine_associations(context: AssetExecutionContext, config: MiningConfig, clean_customers: dict[str, Any], raw_product_reference: pd.DataFrame, raw_product_snapshots: pd.DataFrame) -> Output[dict]:
    """Mine frozen rules from shared inputs when manually materialized.

    Args:
        context: Dagster asset context.
        config: Mining configuration path.
        clean_customers: Shared cleaned customer orders.
        raw_product_reference: Raw taxonomy reference.
        raw_product_snapshots: Raw historical snapshots.

    Process:
        Validate configuration and publish a new complete training run.

    Returns:
        Run location and metadata for Dagster lineage.
    """
    output = create_run_path(ROOT)
    manifest = run_mining(clean_customers["data"], raw_product_reference, raw_product_snapshots, load_configuration(Path(config.config_path)), output)
    context.log.info("Published mining run %s", output)
    return Output({"path": str(output), "manifest": manifest}, metadata={"artifact_path": str(output), "counts": str(manifest["output_rows"])})


@asset(name="association_rule_evaluation", group_name="product_associations", ins={"clean_customers": AssetIn(key="prep_customers")})
def evaluate_rules(
    context: AssetExecutionContext,
    mine_associations: dict,
    clean_customers: dict[str, Any],
    raw_product_reference: pd.DataFrame,
    raw_product_snapshots: pd.DataFrame,
) -> Output[dict]:
    """Evaluate the latest mined rules against shared order and product inputs.

    Args:
        context: Dagster operation context.
        mine_associations: Output of the latest Dagster mining materialization.
        clean_customers: Shared cleaned customer orders.
        raw_product_reference: Raw taxonomy reference.
        raw_product_snapshots: Raw historical snapshots.

    Process:
        Load shared inputs and save a separate versioned evaluation.

    Returns:
        Evaluation artifact location and manifest for Dagster lineage.
    """
    rule_dir = Path(mine_associations["path"])
    load_run(rule_dir)
    orders = clean_customers["data"]
    output = create_run_path(ROOT / "rule_evaluations")
    manifest = run_rule_evaluation(orders, rule_dir, output, reference=raw_product_reference, snapshots=raw_product_snapshots)
    context.log.info("Rule evaluation saved to %s", output)
    return Output(
        {"path": str(output), "manifest": manifest},
        metadata={"path": str(output), "rule_run": str(rule_dir.resolve()), "counts": str(manifest["output_rows"])},
    )


@asset(name="association_recommender_evaluation", group_name="product_associations", ins={"clean_customers": AssetIn(key="prep_customers")})
def evaluate_recommender(
    context: AssetExecutionContext,
    mine_associations: dict,
    clean_customers: dict[str, Any],
    raw_product_reference: pd.DataFrame,
    raw_product_snapshots: pd.DataFrame,
) -> Output[dict]:
    """Tune and evaluate recommendations for the latest Dagster mining run.

    Args:
        context: Dagster operation context.
        mine_associations: Output of the latest Dagster mining materialization.
        clean_customers: Shared cleaned customer orders.
        raw_product_reference: Raw taxonomy reference.
        raw_product_snapshots: Raw historical snapshots.

    Process:
        Reconstruct training inputs, check the basket count, and evaluate
        validation and test queries using the saved rules.

    Returns:
        Evaluation artifact location and details for Dagster lineage.
    """
    rule_dir = Path(mine_associations["path"])
    manifest = load_run(rule_dir)
    orders = clean_customers["data"]
    windows = manifest["configuration"]["windows"]
    if all((rule_dir / f"{name}.parquet").is_file() for name in ("catalogue", "taxonomy", "ancestors")):
        catalogue = pd.read_parquet(rule_dir / "catalogue.parquet")
        taxonomy = pd.read_parquet(rule_dir / "taxonomy.parquet")
        ancestors = pd.read_parquet(rule_dir / "ancestors.parquet")
        training = orders.loc[orders["order_date"].between(pd.Timestamp(windows["final_start"]), pd.Timestamp(windows["final_end"]))]
        items, _ = build_basket_tables(training, taxonomy)
    else:
        catalogue, taxonomy, ancestors, items = prepare_inputs(orders, raw_product_reference, raw_product_snapshots, windows["final_start"], windows["final_end"])
    expected = manifest.get("basket_counts", {}).get("final_training")
    if expected is not None and items["order_id"].nunique() != expected:
        raise ValueError("Training basket count differs from the selected rule run")
    with EVALUATION_CONFIG_PATH.open(encoding="utf-8") as source:
        evaluation_settings = yaml.safe_load(source)
    tables, details = evaluate_pipeline(orders, raw_product_reference, raw_product_snapshots, rule_dir, manifest, catalogue, taxonomy, ancestors, items, evaluation_settings)
    details.update({"task1_run": str(rule_dir.resolve()), "created_utc": datetime.now(timezone.utc).isoformat(), "output_rows": {name: len(table) for name, table in tables.items()}})
    output = create_run_path(ROOT / "task2")
    save_outputs(output, tables, details)
    context.log.info("Recommender evaluation saved to %s", output)
    return Output(
        {"path": str(output), "details": details},
        metadata={"path": str(output), "rule_run": str(rule_dir.resolve()), "counts": str(details["output_rows"])},
    )


# -------------------------------------------------------------------------------------- Popularity and recommendations


@op
def generate_lists(config: RecommendationConfig) -> dict:
    """Generate six temporary recommendation lists in process memory.

    Args:
        config: Selected rule run, basket, thresholds and backfill policy.

    Process:
        Load the frozen training catalogue, then
        generate all lists without persisting recommendation results.

    Returns:
        Six named recommendation data frames.
    """
    rule_dir = Path(config.rule_dir)
    catalogue = load_catalogue(rule_dir)
    inputs = []
    for item in config.inputs:
        kind, separator, identifier = item.partition(":")
        if not separator or kind not in {"product", "concept"} or not identifier:
            raise ValueError("Each input must be product:ID or concept:ID")
        inputs.append((kind, identifier))
    return generate_recommendations(rule_dir, inputs, catalogue, config.backfill, {"product": config.product_min_cooccurrence, "concept": config.concept_min_cooccurrence})


@job(resource_defs={"io_manager": mem_io_manager})
def generate_temporary_recommendations():
    """Define the in-memory recommendation job used by the dashboard.

    Args:
        None.

    Process:
        Register the recommendation operation with an in-memory IO manager.

    Returns:
        None; Dagster builds the job from the graph.
    """
    generate_lists()


mining_job = define_asset_job("mine_product_associations", selection=AssetSelection.assets(mine_associations))
evaluate_association_rules = define_asset_job(
    "evaluate_association_rules", selection=AssetSelection.assets(evaluate_rules)
)
evaluate_recommendations = define_asset_job(
    "evaluate_recommendations", selection=AssetSelection.assets(evaluate_recommender)
)


@definitions
def build_definitions() -> Definitions:
    """Register the association asset and jobs.

    Args:
        None.

    Process:
        Assemble the production Dagster definitions.

    Returns:
        Definitions for the product-associations workstream.
    """
    return Definitions(
        assets=[mine_associations, evaluate_rules, evaluate_recommender],
        jobs=[mining_job, evaluate_association_rules, evaluate_recommendations, generate_temporary_recommendations],
    )