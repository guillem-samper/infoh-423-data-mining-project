"""Test taxonomy, basket construction, and scoring for Task 1.

Functions: test_build_taxonomy_uses_ean_counts_and_alphabetical_ties,
test_build_basket_tables_deduplicates_and_rejects_bad_metadata,
test_calculate_retention_preserves_unknowns, test_calculate_composite_uses_average_ties.
"""

import numpy as np
import pandas as pd
import pytest

from task1 import build_basket_tables, build_taxonomy, calculate_composite, calculate_retention
from task1_mining import assign_clearest_levels, build_cosine_pairs, build_directed_rules, build_level_views, calculate_ancestor_lift, calculate_candidate_scores, mine_level_candidates
from task1_evaluation import evaluate_candidates, summarize_evaluation, summarize_levels
from dagster_data_mining.defs.product_associations.pbt.validate import resample_weights
from dagster_data_mining.load_config import settings
from run_task1 import load_configuration, run_pipeline
from pathlib import Path


# -------------------------------------------------------------------------------------- Focused checks


def test_build_taxonomy_uses_ean_counts_and_alphabetical_ties():
    """Check deterministic modal categories.

    Args: None.
    Process: Construct an EAN-count tie and resolve it alphabetically.
    Returns: None.
    """
    reference = pd.DataFrame({"ean_code": ["1", "2", "3"], "product_concept": ["x", "x", "y"], "main_category": ["z", "a", None]})
    _, ancestors = build_taxonomy(reference)
    assert ancestors.set_index("product_concept").loc["x", "modal_category"] == "a"


def test_build_basket_tables_deduplicates_and_rejects_bad_metadata():
    """Check presence deduplication and order metadata validation.

    Args: None.
    Process: Build a repeated-EAN order and then change its user.
    Returns: None.
    """
    orders = pd.DataFrame({"order_id": ["o", "o"], "ean_code": ["1", "1"], "user_id": ["u", "u"], "pickup_point": ["p", "p"], "order_date": pd.to_datetime(["2025-01-01"] * 2), "pick_up_date": pd.to_datetime(["2025-01-02"] * 2)})
    taxonomy, _ = build_taxonomy(pd.DataFrame({"ean_code": ["1"], "product_concept": ["x"], "main_category": ["c"]}))
    items, baskets = build_basket_tables(orders, taxonomy)
    assert len(items) == len(baskets) == 1
    orders.loc[1, "user_id"] = "different"
    with pytest.raises(ValueError, match="inconsistent"):
        build_basket_tables(orders, taxonomy)


def test_build_basket_week_uses_order_date():
    """Use the order week even when pickup occurs in the following week.

    Args: None.
    Process: Construct an order on Sunday with pickup on the next Monday.
    Returns: None.
    """
    orders = pd.DataFrame({"order_id": ["o"], "ean_code": ["1"], "user_id": ["u"], "pickup_point": ["p"], "order_date": pd.to_datetime(["2025-12-07"]), "pick_up_date": pd.to_datetime(["2025-12-08"])})
    taxonomy, _ = build_taxonomy(pd.DataFrame({"ean_code": ["1"], "product_concept": ["x"], "main_category": ["c"]}))
    _, baskets = build_basket_tables(orders, taxonomy)
    assert baskets.loc[0, "week"] == pd.Timestamp("2025-12-01")


def test_calculate_retention_preserves_unknowns():
    """Check valid retention and explicitly undefined cases.

    Args: None.
    Process: Compare positive, non-positive, and missing lift excesses.
    Returns: None.
    """
    result = calculate_retention(np.array([2, 1, 0.9, 2, 2]), np.array([1.5, 2, 2, np.nan, 3]))
    np.testing.assert_allclose(result, [0.5, np.nan, np.nan, np.nan, 1], equal_nan=True)


def test_calculate_composite_uses_average_ties():
    """Check ties and missing component values in the weighted score.

    Args: None.
    Process: Rank tied and missing values and calculate weighted means.
    Returns: None.
    """
    ranks, scores = calculate_composite(pd.DataFrame({"strength": [1, 2, 2], "stability": [np.nan, 1, 2]}), {"strength": 3, "stability": 1})
    assert ranks.loc[1, "strength"] == pytest.approx(5 / 6)
    assert ranks.loc[0, "stability"] == 0
    assert scores.loc[2] == pytest.approx((3 * 5 / 6 + 1) / 4)


def test_mine_and_score_synthetic_baskets():
    """Check exact pair counts, independent BH families, and rule directions.

    Args: None.
    Process: Mine small synthetic baskets and check scoring and cosine outputs.
    Returns: None.
    """
    rows = []
    for order in range(60):
        products = (["a", "b"] if order < 25 else ["a"] if order < 35 else ["b"] if order < 45 else ["c"])
        for product in products:
            rows.append({"order_id": str(order), "ean_code": product, "user_id": str(order % 20), "pickup_point": "p", "order_date": pd.Timestamp("2025-01-01"), "pick_up_date": pd.Timestamp("2025-01-02")})
    reference = pd.DataFrame({"ean_code": ["a", "b", "c"], "product_concept": ["ca", "cb", "cc"], "main_category": ["x", "y", "z"]})
    taxonomy, ancestors = build_taxonomy(reference)
    items, baskets = build_basket_tables(pd.DataFrame(rows), taxonomy)
    views = build_level_views(items, baskets, taxonomy, ancestors)
    candidates = mine_level_candidates(views, taxonomy, 3, 3)
    config = {"date_sensitivity_top_items": 3, "basket_size_bins": [1, 2, 3], "fdr": 0.05, "minimum_retention": 0.5, "is_lambda": 20, "minimum_adjusted_lift_lower": 1.1, "weights": {"strength": 0.3, "stability": 0.25, "materiality": 0.2, "balance": 0.2, "significance": 0.05}}
    scored = {level: calculate_candidate_scores(level, table, views, views, views, baskets, config) for level, table in candidates.items()}
    calculate_ancestor_lift(scored, views, taxonomy, 1.1)
    assign_clearest_levels(scored, taxonomy, ancestors)
    rules = build_directed_rules(scored, False)
    cosine = build_cosine_pairs(views)
    assert candidates["L0"].iloc[0]["a"] == 25
    assert len(rules[(rules["level"] == "L0")]) == 2
    assert scored["cross"]["same_parent"].any()
    assert not rules.loc[rules["level"] == "cross", "same_parent"].any()
    assert len(rules.loc[rules["level"] == "cross"]) > 0
    assert cosine[(cosine["level"] == "L0")].iloc[0]["cosine"] == pytest.approx(25 / 35)
    assert scored["cross"]["q_fisher"].isna().all()
    config["bootstrap_chunk"] = 10
    weights = resample_weights(views["L0"].n_users, 50, 42)
    evaluated = {level: evaluate_candidates(level, table, views, config, weights) for level, table in scored.items()}
    summary = summarize_evaluation(evaluated, [1])
    assert np.isfinite(evaluated["L0"].iloc[0]["test_blended_composite"])
    assert summary.loc[(summary["level"] == "L0") & (summary["rule_set"] == "full"), "top_k_overlap"].iloc[0] == 1


def test_run_pipeline_writes_versioned_outputs(tmp_path, monkeypatch):
    """Check the complete pipeline on small cutoff-specific input data.

    Args:
        tmp_path: Temporary input and output directory.
        monkeypatch: Fixture for redirecting shared cleaning output.

    Process:
        Generate three periods of orders, run the pipeline, and inspect outputs.

    Returns:
        None.
    """
    monkeypatch.setattr(settings.paths, "output_processed_tables", tmp_path / "shared")
    rows = []
    for day in range(1, 4):
        for order in range(60):
            products = (["a", "b"] if order < 25 else ["a"] if order < 35 else ["b"] if order < 45 else ["c"])
            for product in products:
                rows.append({"order_id": f"{day}-{order}", "ean_code": product, "product_name": product.upper(), "user_id": str(order % 20), "pickup_point": "p", "order_date": pd.Timestamp(f"2025-01-0{day}"), "pick_up_date": pd.Timestamp(f"2025-01-0{day}")})
    orders = pd.DataFrame(rows)
    reference = pd.DataFrame({"ean_code": ["a", "b", "c"], "product_concept": ["ca", "cb", "cc"], "main_category": ["x", "y", None]})
    snapshots = pd.DataFrame({"ean_code": ["c", "c"], "snapshot_date": pd.to_datetime(["2025-01-01", "2025-01-03"]), "category": ["z", "future"]})
    config = load_configuration(Path(__file__).with_name("config.yaml"))
    config.update({"min_baskets": 3, "min_users": 3, "minimum_available_gib": 0, "bootstrap_resamples": 50, "bootstrap_chunk": 10})
    config["windows"] = {"tuning_start": "2025-01-01", "tuning_end": "2025-01-01", "validation_start": "2025-01-02", "validation_end": "2025-01-02", "final_start": "2025-01-01", "final_end": "2025-01-02", "test_start": "2025-01-03", "test_end": "2025-01-03"}
    output = tmp_path / "run"
    manifest = run_pipeline(orders, reference, snapshots, config, output)
    assert manifest["basket_counts"]["test"] == 60
    assert pd.read_parquet(tmp_path / "shared" / "clean_product_reference.parquet").set_index("ean_code").loc["c", "main_category"] == "z"
    assert len(pd.read_parquet(output / "item_cosine.parquet")) > 0
    assert (output / "manifest.json").exists()


def test_mining_handles_empty_levels_and_trivial_pairs():
    """Check empty families and same-parent pair test separation.

    Args: None.
    Process: Mine two product variants of one concept across several baskets.
    Returns: None.
    """
    orders = pd.DataFrame([{"order_id": str(order), "ean_code": product, "user_id": str(order), "pickup_point": "p", "order_date": pd.Timestamp("2025-01-01"), "pick_up_date": pd.Timestamp("2025-01-01")} for order in range(5) for product in ("a", "b")])
    taxonomy, ancestors = build_taxonomy(pd.DataFrame({"ean_code": ["a", "b"], "product_concept": ["same", "same"], "main_category": ["x", "x"]}))
    items, baskets = build_basket_tables(orders, taxonomy)
    views = build_level_views(items, baskets, taxonomy, ancestors)
    candidates = mine_level_candidates(views, taxonomy, 2, 2)
    config = load_configuration(Path(__file__).with_name("config.yaml"))
    scored = {level: calculate_candidate_scores(level, table, views, views, views, baskets, config) for level, table in candidates.items()}
    calculate_ancestor_lift(scored, views, taxonomy, 1.1)
    assign_clearest_levels(scored, taxonomy, ancestors)
    assert scored["L0"].iloc[0]["same_parent"]
    assert pd.isna(scored["L0"].iloc[0]["q_fisher"])
    assert np.isfinite(scored["L0"].iloc[0]["q_greater"])
    assert scored["L1"].empty and scored["L2"].empty
    assert build_directed_rules(scored, True).empty


def test_score_candidates_when_earlier_taxonomy_level_is_empty():
    """Keep stability unverified when a previous taxonomy level has no items.

    Args: None.
    Process: Score a final concept pair against a tuning view with no concepts.
    Returns: None.
    """
    orders = pd.DataFrame([{"order_id": str(order), "ean_code": product, "user_id": str(order), "pickup_point": "p", "order_date": pd.Timestamp("2025-01-01"), "pick_up_date": pd.Timestamp("2025-01-01")} for order in range(5) for product in ("a", "b")])
    reference = pd.DataFrame({"ean_code": ["a", "b"], "product_concept": ["ca", "cb"], "main_category": ["x", "y"]})
    taxonomy, ancestors = build_taxonomy(reference)
    items, baskets = build_basket_tables(orders, taxonomy)
    final_views = build_level_views(items, baskets, taxonomy, ancestors)
    missing_taxonomy, missing_ancestors = build_taxonomy(reference.assign(product_concept=None))
    missing_items, _ = build_basket_tables(orders, missing_taxonomy)
    tuning_views = build_level_views(missing_items, baskets, missing_taxonomy, missing_ancestors)
    candidates = mine_level_candidates(final_views, taxonomy, 2, 2)["L1"]
    config = load_configuration(Path(__file__).with_name("config.yaml"))
    scored = calculate_candidate_scores("L1", candidates, final_views, tuning_views, final_views, baskets, config)
    assert scored.iloc[0]["stability_status"] == "unverified"
    scored["full_eligible"] = True
    scored["interesting_eligible"] = False
    config["bootstrap_chunk"] = 10
    result = evaluate_candidates("L1", scored, tuning_views, config, resample_weights(tuning_views["L0"].n_users, 50, 42))
    assert pd.isna(result.iloc[0]["test_phi_sign"])
    assert result.iloc[0]["test_persistence"] == "unverified"


def test_level_stability_uses_fdr_survivors_as_denominator():
    """Summarize stability before R, strength, and interesting-list filtering.

    Args: None.
    Process: Include stable, unstable, unverified, and non-significant pairs.
    Returns: None.
    """
    orders = pd.DataFrame([{"order_id": str(order), "ean_code": product, "user_id": str(order), "pickup_point": "p", "order_date": pd.Timestamp("2025-01-01"), "pick_up_date": pd.Timestamp("2025-01-01")} for order in range(4) for product in ("a", "b", "c", "d")])
    taxonomy, ancestors = build_taxonomy(pd.DataFrame({"ean_code": ["a", "b", "c", "d"], "product_concept": ["ca", "cb", "cc", "cd"], "main_category": ["x", "y", "z", "w"]}))
    items, baskets = build_basket_tables(orders, taxonomy)
    views = build_level_views(items, baskets, taxonomy, ancestors)
    pairs = pd.DataFrame({"i": [0, 0, 1, 2], "j": [1, 2, 2, 3], "significant": [True, True, True, False], "interesting_eligible": [True, True, False, False], "stability_status": ["stable", "unverified", "unstable", "stable"], "clearest_level": ["L0", "L0", None, None], "clearest_item_i": ["a", "a", None, None], "clearest_item_j": ["b", "c", None, None]})
    summary = summarize_levels({"L0": pairs, "L1": pd.DataFrame(), "L2": pd.DataFrame()}, views).set_index("level")
    assert summary.loc["L0", "stability_denominator"] == 3
    assert summary.loc["L0", "stable_share"] == pytest.approx(1 / 3)
    assert summary.loc["L0", "stability_unverified"] == 1