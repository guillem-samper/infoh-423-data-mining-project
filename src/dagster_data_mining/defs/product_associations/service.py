"""Load completed rule runs and generate recommendations for a basket.

Functions: list_rule_runs, load_catalogue, read_cached_catalogue,
filter_direct_ancestor_rules, generate_recommendation_view,
generate_recommendations.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from .run_rule_mining import load_clean_inputs
from .run_recommender import load_run, prepare_inputs
from .recommender import build_cosine_rules, build_rule_index, recommend_all, recommend_items
from dagster_data_mining.load_config import settings


# -------------------------------------------------------------------------------------- Run selection


def list_rule_runs(root: Path) -> list[Path]:
    """List complete rule runs under the output root.

    Args:
        root: Directory containing versioned mining runs.

    Process:
        Validate each immediate child and omit incomplete or invalid runs.

    Returns:
        Complete run directories, newest first.
    """
    if not root.is_dir():
        return []
    runs = []
    for path in root.iterdir():
        if not path.is_dir() or path.name.startswith("."):
            continue
        try:
            load_run(path)
        except (ValueError, KeyError, OSError):
            continue
        runs.append(path)
    return sorted(runs, key=lambda path: path.name, reverse=True)


def load_catalogue(rule_dir: Path) -> pd.DataFrame:
    """Load the frozen catalogue, reconstructing legacy runs when necessary.

    Args:
        rule_dir: Selected complete mining run.

    Process:
        Prefer its saved catalogue; for older runs rebuild it at the training
        cutoff and verify the recorded training basket count.

    Returns:
        Typed product and concept catalogue.
    """
    load_run(rule_dir)
    catalogue_path = rule_dir / "catalogue.parquet"
    paths = [catalogue_path] if catalogue_path.is_file() else [settings.paths.customer_path, settings.paths.product_reference_path, settings.paths.snapshot_path]
    stamps = tuple((path.stat().st_mtime_ns, path.stat().st_size) for path in paths)
    return read_cached_catalogue(rule_dir.resolve(), stamps)


@lru_cache(maxsize=2)
def read_cached_catalogue(rule_dir: Path, stamps: tuple[tuple[int, int], ...]) -> pd.DataFrame:
    """Read or reconstruct a catalogue and cache it until inputs change.

    Args:
        rule_dir: Selected complete mining run.
        stamps: Modification times and sizes of the relevant input files.

    Process:
        Read the saved catalogue or reconstruct a legacy catalogue, checking
        its recorded training basket count before returning it.

    Returns:
        Typed product and concept catalogue.
    """
    manifest = load_run(rule_dir)
    catalogue_path = rule_dir / "catalogue.parquet"
    if catalogue_path.is_file():
        return pd.read_parquet(catalogue_path)
    orders, reference, snapshots = load_clean_inputs()
    windows = manifest["configuration"]["windows"]
    catalogue, _, _, items = prepare_inputs(orders, reference, snapshots, windows["final_start"], windows["final_end"])
    expected = manifest.get("basket_counts", {}).get("final_training")
    if expected is not None and items["order_id"].nunique() != expected:
        raise ValueError("Training basket count differs from the selected rule run")
    return catalogue


# -------------------------------------------------------------------------------------- Recommendations


def filter_direct_ancestor_rules(rules: pd.DataFrame, catalogue: pd.DataFrame) -> pd.DataFrame:
    """Remove product-to-own-concept rules in either direction.

    Args:
        rules: Directed rules from a current or legacy mining run.
        catalogue: Frozen typed catalogue with product parents.

    Process:
        Compare each cross-level rule against the training product taxonomy.

    Returns:
        Rules without direct ancestor pairs.
    """
    parents = catalogue.loc[catalogue["item_type"].eq("product")].set_index("item")["parent"]
    product_first = rules["antecedent_type"].eq("product") & rules["consequent_type"].eq("concept")
    concept_first = rules["antecedent_type"].eq("concept") & rules["consequent_type"].eq("product")
    direct = (product_first & rules["antecedent"].map(parents).eq(rules["consequent"])) | (concept_first & rules["consequent"].map(parents).eq(rules["antecedent"]))
    return rules.loc[~direct.fillna(False)].copy()


def generate_recommendation_view(rule_dir: Path, inputs: list[tuple[str, str]], source: str, output_type: str, backfill: bool = True) -> pd.DataFrame:
    """Load only evidence needed for one basket and recommendation view.

    Args:
        rule_dir: Selected mining run.
        inputs: Typed basket items.
        source: Rule, interesting or cosine.
        output_type: Product or concept.
        backfill: Whether to add training-popularity suggestions.

    Process:
        Filter parquet evidence by antecedent before ranking one output list.

    Returns:
        Ranked recommendations with evidence.
    """
    if source not in {"rule", "interesting", "cosine"} or output_type not in {"product", "concept"}:
        raise ValueError("Invalid recommendation view")
    if not inputs:
        raise ValueError("Select at least one product or concept")
    catalogue = load_catalogue(rule_dir)
    if source == "cosine":
        identifiers = [identifier for kind, identifier in inputs if kind == output_type]
        level = {"product": "L0", "concept": "L1"}[output_type]
        if identifiers:
            filters = [[("level", "=", level), (column, "in", identifiers)] for column in ("item_i", "item_j")]
            rules = build_cosine_rules(pd.read_parquet(rule_dir / "item_cosine.parquet", filters=filters))
        else:
            rules = pd.DataFrame(columns=["antecedent_type", "antecedent", "consequent_type", "consequent", "score"])
    else:
        filters = [[("antecedent_type", "=", kind), ("antecedent", "in", [identifier for item_kind, identifier in inputs if item_kind == kind]), ("consequent_type", "=", output_type)] for kind in ("product", "concept") if any(item_kind == kind for item_kind, _ in inputs)]
        rules = pd.read_parquet(rule_dir / ("full_rules.parquet" if source == "rule" else "interesting_rules.parquet"), filters=filters)
        rules = filter_direct_ancestor_rules(rules, catalogue)
    return recommend_items(inputs, rules, catalogue, output_type, source, backfill, 10)


def generate_recommendations(rule_dir: Path, inputs: list[tuple[str, str]], catalogue: pd.DataFrame, backfill: bool = True, thresholds: dict[str, int] | None = None) -> dict[str, pd.DataFrame]:
    """Generate all six ranked lists for explicitly selected basket items.

    Args:
        rule_dir: Selected complete mining run.
        inputs: Typed product and concept identifiers.
        catalogue: Catalogue used for validation and popularity backfill.
        backfill: Whether to add unverified popularity suggestions.
        thresholds: Optional minimum cosine co-occurrences by item type.

    Process:
        Load matching frozen rules and cosine pairs, apply the per-level
        thresholds, and rank each source and output type independently.

    Returns:
        Six named complete recommendation tables.
    """
    load_run(rule_dir)
    thresholds = thresholds or {"product": 1, "concept": 1}
    if set(thresholds) != {"product", "concept"} or any(not isinstance(value, int) or value < 1 for value in thresholds.values()):
        raise ValueError("Cosine thresholds must be positive integers for both item types")
    if not inputs:
        raise ValueError("Select at least one product or concept")
    filters = []
    for kind, level in (("product", "L0"), ("concept", "L1")):
        identifiers = sorted({identifier for item_type, identifier in inputs if item_type == kind})
        if identifiers:
            for column in ("item_i", "item_j"):
                filters.append([("level", "=", level), (column, "in", identifiers)])
    if not filters:
        raise ValueError("Inputs must contain products or concepts")
    pairs = pd.read_parquet(rule_dir / "item_cosine.parquet", filters=filters)
    minimums = pairs["level"].map({"L0": thresholds["product"], "L1": thresholds["concept"]})
    cosine = build_cosine_rules(pairs.loc[pairs["a"] >= minimums])
    full = filter_direct_ancestor_rules(pd.read_parquet(rule_dir / "full_rules.parquet"), catalogue)
    interesting = filter_direct_ancestor_rules(pd.read_parquet(rule_dir / "interesting_rules.parquet"), catalogue)
    return recommend_all(inputs, build_rule_index(full), build_rule_index(interesting), build_rule_index(cosine), catalogue, backfill, 10)