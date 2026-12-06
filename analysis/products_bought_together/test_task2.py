"""Test the Task 2 recommendation and evaluation contracts.

Functions: test_recommendations_use_explicit_inputs_and_maximum_score,
test_evaluation_queries_bands_and_stock, test_rank_query_matches_max_and_backfill,
test_clustered_evaluation_reports_order_user_and_paired_results,
test_evaluation_pipeline_uses_validation_and_test_windows,
test_known_unsold_inputs_do_not_enter_candidates,
test_command_writes_recommendations_with_training_popularity,
test_stock_regime_counts_missing_snapshot_queries.
"""

import json
import sys

import pandas as pd
import pytest

from task2 import build_catalogue, build_cosine_rules, build_rule_index, recommend_all
from task2_evaluation import assign_popularity_bands, build_evaluation_queries, build_historical_stock, evaluate_pipeline, rank_evaluation_queries, rank_query, summarize_rankings


# -------------------------------------------------------------------------------------- Recommendation checks


def test_recommendations_use_explicit_inputs_and_maximum_score():
    """Check typed matching, maximum aggregation, backfill and cosine direction.

    Args: None.
    Process: Recommend from a small mixed basket with competing rules.
    Returns: None.
    """
    catalogue = pd.DataFrame({"item_type": ["product", "product", "product", "concept", "concept"], "item": ["a", "b", "c", "x", "y"], "name": ["A", "B", "C", "x", "y"], "parent": ["x", "y", "y", "cat", "cat"], "frequency": [10, 8, 4, 10, 8]})
    rules = pd.DataFrame({"antecedent_type": ["product", "concept", "product", "product"], "antecedent": ["a", "x", "a", "a"], "consequent_type": ["product", "product", "product", "concept"], "consequent": ["b", "b", "a", "y"], "score": [0.2, 0.8, 0.9, 0.3], "evidence": [1, 2, 3, 4]})
    pairs = pd.DataFrame({"level": ["L0"], "item_i": ["b"], "item_j": ["a"], "a": [2], "count_i": [8], "count_j": [10], "cosine": [0.4]})
    result = recommend_all([("product", "a"), ("concept", "x")], rules, rules, build_cosine_rules(pairs), catalogue, backfill_target=2)
    assert len(result) == 6
    assert result["rule_product"]["item"].tolist() == ["b", "c"]
    assert result["rule_product"].iloc[0]["score"] == pytest.approx(0.8)
    assert result["rule_product"].iloc[0]["evidence"] == 2
    assert result["rule_product"].iloc[1]["source"] == "backfill"
    assert result["interesting_product"]["item"].tolist() == ["b"]
    assert result["cosine_product"].iloc[0]["item"] == "b"
    assert result["cosine_product"].iloc[0]["score_type"] == "cosine"
    assert result["rule_concept"]["item"].tolist() == ["y"]
    indexed = recommend_all([("product", "a"), ("concept", "x")], build_rule_index(rules), build_rule_index(rules), build_rule_index(build_cosine_rules(pairs)), catalogue, backfill_target=2)
    assert indexed["rule_product"]["item"].tolist() == result["rule_product"]["item"].tolist()
    with pytest.raises(ValueError, match="valid training catalogue"):
        recommend_all([("product", "unknown")], rules, rules, build_cosine_rules(pairs), catalogue)


def test_recommendations_exclude_direct_basket_ancestors():
    """Check both ancestry directions for scored and backfilled suggestions.

    Args: None.
    Process: Recommend from a mixed basket using rules, cosine and backfill.
    Returns: None.
    """
    catalogue = pd.DataFrame({"item_type": ["product", "product", "product", "concept", "concept", "concept"], "item": ["a", "b", "c", "x", "y", "z"], "name": ["A", "B", "C", "x", "y", "z"], "parent": ["x", "x", "y", "cat", "cat", "cat"], "frequency": [10, 9, 8, 10, 8, 4]})
    rules = pd.DataFrame({"antecedent_type": ["concept", "product", "product"], "antecedent": ["x", "c", "c"], "consequent_type": ["product", "concept", "concept"], "consequent": ["b", "y", "z"], "score": [0.9, 0.8, 0.3]})
    result = recommend_all([("concept", "x"), ("product", "c")], rules, rules, rules, catalogue)
    for name, table in result.items():
        assert not ({"a", "b", "c"} & set(table["item"])) if name.endswith("product") else not ({"x", "y"} & set(table["item"]))


def test_evaluation_queries_bands_and_stock():
    """Check cumulative bands, concept deduplication and branch-day stock.

    Args: None.
    Process: Construct repeated concepts, an unseen concept and split stock lots.
    Returns: None.
    """
    catalogue = pd.DataFrame({"item_type": ["concept"] * 3, "item": ["a", "b", "c"], "frequency": [5, 3, 2]})
    bands = assign_popularity_bands(catalogue, "concept")
    assert bands == {"a": "head", "b": "torso", "c": "tail"}
    items = pd.DataFrame({"order_id": ["o", "o", "o"], "ean_code": ["1", "2", "3"], "product_concept": ["a", "a", "new"]})
    baskets = pd.DataFrame({"order_id": ["o"], "user_id": ["u"], "order_date": pd.to_datetime(["2026-01-01"])})
    queries, counts = build_evaluation_queries(items, baskets, "concept", bands)
    assert counts["queries"] == 2
    assert set(queries["band"]) == {"head", "unseen"}
    snapshots = pd.DataFrame({"snapshot_date": pd.to_datetime(["2026-01-01"] * 3), "shop_branch": ["x", "x", "y"], "ean_code": ["1", "1", "2"], "quantity_put_on_sale_start_of_day": [1, -1, 2]})
    taxonomy = pd.DataFrame({"ean_code": ["1", "2"], "product_concept": ["a", "b"]})
    product_days, concept_days, product_union, concept_union = build_historical_stock(snapshots, taxonomy, "2026-01-01", "2026-01-01")
    assert product_days[pd.Timestamp("2026-01-01")] == product_union == {"2"}
    assert concept_days[pd.Timestamp("2026-01-01")] == concept_union == {"b"}


def test_rank_query_matches_max_and_backfill():
    """Check max aggregation, candidate restrictions and unseen inputs.

    Args: None.
    Process: Score competing neighbours and fill from training popularity.
    Returns: None.
    """
    neighbours = {"a": [("b", 0.3, 5), ("c", 0.7, 1)], "d": [("b", 0.8, 5)]}
    ranked, count = rank_query(("a", "d", "unseen"), neighbours, {"a", "b", "c", "d", "e"}, ["a", "e", "b", "c", "d"], {"a": 10, "b": 5, "c": 4, "d": 3, "e": 8}, 3, 2)
    assert ranked == ["b", "e", "c"]
    assert count == 1


def test_clustered_evaluation_reports_order_user_and_paired_results():
    """Check averaging, fixed coverage denominators and paired intervals.

    Args: None.
    Process: Compare a two-order user with a one-order user on matched queries.
    Returns: None.
    """
    results = pd.DataFrame({"order_id": ["o1", "o2", "o3"], "user_id": ["u1", "u1", "u2"], "hidden": ["a", "a", "a"], "band": ["head", "head", "unseen"], "rule": [["a"], ["a"], ["b"]], "rule_count": [1, 1, 0], "cosine": [["b"], ["b"], ["b"]], "cosine_count": [1, 1, 1], "random": [["b"], ["b"], ["b"]], "popularity": [["b"], ["b"], ["b"]]})
    tables = summarize_rankings(results, "product", "unfiltered", [1], {"a", "b", "c"}, {"a", "b"}, 100, 42)
    metrics = tables["evaluation_metrics"]
    rows = metrics.loc[(metrics["model"] == "rule") & (metrics["band"] == "all") & (~metrics["backfill"]) & (metrics["metric"] == "hit_rate")].set_index("averaging")
    assert rows.loc["order", "value"] == pytest.approx(2 / 3)
    assert rows.loc["user", "value"] == pytest.approx(0.5)
    differences = tables["evaluation_differences"]
    paired = differences.loc[(differences["model"] == "rule") & (differences["baseline"] == "cosine") & (differences["averaging"] == "order") & (differences["metric"] == "hit_rate") & (differences["band"] == "all") & (~differences["backfill"])].iloc[0]
    assert paired["difference"] == pytest.approx(2 / 3)
    coverage = tables["evaluation_item_coverage"]
    row = coverage.loc[(coverage["model"] == "rule") & (coverage["denominator"] == "in_stock") & (~coverage["backfill"])].iloc[0]
    assert row["denominator_size"] == 3
    assert row["value"] == pytest.approx(1 / 3)


def test_evaluation_pipeline_uses_validation_and_test_windows(tmp_path, monkeypatch):
    """Check tuning, test regimes and output provenance on synthetic periods.

    Args:
        tmp_path: Isolated artifact and shared-cleaning directory.
        monkeypatch: Fixture for redirecting shared-cleaning output.

    Process:
        Build three periods, frozen rule artifacts and historical stock, then
        run the full Task 2 evaluation with a small bootstrap.

    Returns:
        None.
    """
    from dagster_data_mining.load_config import settings as project_settings
    from run_task2 import prepare_inputs

    monkeypatch.setattr(project_settings.paths, "output_processed_tables", tmp_path / "shared")
    rows = []
    for day in (1, 2, 3):
        for user in (1, 2, 3):
            for product in ("a", "b"):
                rows.append({"order_id": f"{day}-{user}", "ean_code": product, "product_name": product.upper(), "user_id": str(user), "pickup_point": "p", "order_date": pd.Timestamp(f"2025-01-0{day}"), "pick_up_date": pd.Timestamp(f"2025-01-0{day}")})
    orders = pd.DataFrame(rows)
    reference = pd.DataFrame({"ean_code": ["a", "b"], "product_concept": ["ca", "cb"], "main_category": ["x", "y"]})
    snapshots = pd.DataFrame({"ean_code": ["a", "b", "a", "b"], "snapshot_date": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-03", "2025-01-03"]), "category": ["x", "y", "x", "y"], "shop_branch": ["branch"] * 4, "quantity_put_on_sale_start_of_day": [2] * 4})
    windows = {"tuning_start": "2025-01-01", "tuning_end": "2025-01-01", "validation_start": "2025-01-02", "validation_end": "2025-01-02", "final_start": "2025-01-01", "final_end": "2025-01-02", "test_start": "2025-01-03", "test_end": "2025-01-03"}
    catalogue, taxonomy, ancestors, items = prepare_inputs(orders, reference, snapshots, windows["final_start"], windows["final_end"])
    rules = pd.DataFrame({"antecedent_type": ["product", "product", "concept", "concept"], "antecedent": ["a", "b", "ca", "cb"], "consequent_type": ["product", "product", "concept", "concept"], "consequent": ["b", "a", "cb", "ca"], "score": [1.0] * 4, "a": [3] * 4})
    cosine = pd.DataFrame({"level": ["L0", "L1"], "item_i": ["a", "ca"], "item_j": ["b", "cb"], "a": [3, 3], "count_i": [3, 3], "count_j": [3, 3], "cosine": [1.0, 1.0]})
    rules.to_parquet(tmp_path / "full_rules.parquet", index=False)
    cosine.to_parquet(tmp_path / "item_cosine.parquet", index=False)
    config = {"cutoffs": [1, 2], "headline_k": 1, "cosine_min_cooccurrence": [1, 5], "bootstrap_resamples": 20, "seed": 42, "minimum_available_gib": 0}
    tables, details = evaluate_pipeline(orders, reference, snapshots, tmp_path, {"configuration": {"windows": windows}}, catalogue, taxonomy, ancestors, items, config)
    assert details["cosine_thresholds"] == {"product": 1, "concept": 1}
    assert set(tables["evaluation_counts"]["regime"]) == {"unfiltered", "historical_stock"}
    assert set(tables["evaluation_metrics"]["item_type"]) == {"product", "concept"}
    assert tables["evaluation_counts"]["evaluated_queries"].eq(6).all()


def test_known_unsold_inputs_do_not_enter_candidates():
    """Accept catalogue-only inputs but never backfill unsold candidates.

    Args: None.
    Process: Build a catalogue with one observed and one unsold product.
    Returns: None.
    """
    items = pd.DataFrame({"order_id": ["o"], "ean_code": ["a"], "product_concept": ["ca"]})
    taxonomy = pd.DataFrame({"ean_code": ["a", "b"], "product_concept": ["ca", "cb"]})
    ancestors = pd.DataFrame({"product_concept": ["ca", "cb"], "modal_category": ["x", "y"]})
    catalogue = build_catalogue(items, taxonomy, ancestors, pd.Series({"a": "A"}))
    empty = pd.DataFrame(columns=["antecedent_type", "antecedent", "consequent_type", "consequent", "score"])
    result = recommend_all([("product", "b")], empty, empty, empty, catalogue, backfill_target=2)
    assert result["rule_product"]["item"].tolist() == ["a"]
    assert assign_popularity_bands(catalogue, "product") == {"a": "tail"}


def test_command_writes_recommendations_with_training_popularity(tmp_path, monkeypatch):
    """Exercise the command with isolated training artifacts.

    Args:
        tmp_path: Isolated artifact and output directory.
        monkeypatch: Fixture for redirecting command inputs and shared outputs.

    Process:
        Generate recommendations and verify frozen catalogue reuse.

    Returns:
        None.
    """
    import run_task2
    from dagster_data_mining.load_config import settings as project_settings
    from run_task1 import load_configuration
    from pathlib import Path

    monkeypatch.setattr(project_settings.paths, "output_processed_tables", tmp_path / "shared")
    orders = pd.DataFrame([{"order_id": "o", "ean_code": product, "product_name": product.upper(), "user_id": "u", "pickup_point": "p", "order_date": pd.Timestamp("2025-01-01"), "pick_up_date": pd.Timestamp("2025-01-01")} for product in ("a", "b")])
    reference = pd.DataFrame({"ean_code": ["a", "b"], "product_concept": ["ca", "cb"], "main_category": ["x", "y"]})
    snapshots = pd.DataFrame({"ean_code": ["a", "b"], "snapshot_date": pd.to_datetime(["2025-01-01", "2025-01-01"]), "category": ["x", "y"]})
    monkeypatch.setattr(run_task2, "load_clean_inputs", lambda: (orders, reference, snapshots))
    monkeypatch.setattr(run_task2, "check_available_memory", lambda minimum: None)
    task1_run = tmp_path / "task1"
    task1_run.mkdir()
    configuration = load_configuration(Path(run_task2.__file__).with_name("config.yaml"))
    configuration["windows"] = {"tuning_start": "2025-01-01", "tuning_end": "2025-01-01", "validation_start": "2025-01-02", "validation_end": "2025-01-02", "final_start": "2025-01-01", "final_end": "2025-01-02", "test_start": "2025-01-03", "test_end": "2025-01-03"}
    (task1_run / "manifest.json").write_text(json.dumps({"configuration": configuration}), encoding="utf-8")
    rules = pd.DataFrame({"antecedent_type": ["product", "concept"], "antecedent": ["a", "ca"], "consequent_type": ["product", "concept"], "consequent": ["b", "cb"], "score": [0.8, 0.6], "confidence": [0.8, 0.6]})
    rules.to_parquet(task1_run / "full_rules.parquet", index=False)
    rules.to_parquet(task1_run / "interesting_rules.parquet", index=False)
    pd.DataFrame({"level": ["L0", "L1"], "item_i": ["a", "ca"], "item_j": ["b", "cb"], "a": [2, 2], "count_i": [3, 3], "count_j": [3, 3], "cosine": [0.7, 0.7]}).to_parquet(task1_run / "item_cosine.parquet", index=False)
    output = tmp_path / "task2"
    monkeypatch.setattr(sys, "argv", ["run_task2.py", "--rule-run", str(task1_run), "--output-root", str(output), "--item", "product:a", "--item", "concept:ca"])
    run_task2.run_command()
    recommendation = next(output.iterdir())
    assert pd.read_parquet(recommendation / "rule_product.parquet")["item"].tolist() == ["b"]
    assert pd.read_parquet(recommendation / "cosine_concept.parquet")["item"].tolist() == ["cb"]
    assert json.loads((recommendation / "manifest.json").read_text(encoding="utf-8"))["popularity_source"] == "training"
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    (evaluation / "manifest.json").write_text(json.dumps({"operation": "evaluate", "task1_run": str(task1_run.resolve()), "cosine_thresholds": {"product": 3, "concept": 1}}), encoding="utf-8")
    before = set(output.iterdir())
    monkeypatch.setattr(sys, "argv", ["run_task2.py", "--rule-run", str(task1_run), "--output-root", str(output), "--item", "product:a", "--item", "concept:ca", "--evaluation-run", str(evaluation), "--no-backfill"])
    run_task2.run_command()
    tuned = (set(output.iterdir()) - before).pop()
    assert pd.read_parquet(tuned / "cosine_product.parquet").empty
    assert pd.read_parquet(tuned / "cosine_concept.parquet")["item"].tolist() == ["cb"]
    catalogue, _, _, _ = run_task2.prepare_inputs(orders, reference, snapshots, "2025-01-01", "2025-01-02")
    catalogue.to_parquet(task1_run / "catalogue.parquet", index=False)
    monkeypatch.setattr(run_task2, "load_clean_inputs", lambda: pytest.fail("Frozen catalogue should not reload raw inputs"))
    monkeypatch.setattr(sys, "argv", ["run_task2.py", "--rule-run", str(task1_run), "--output-root", str(output), "--item", "product:a"])
    before = set(output.iterdir())
    run_task2.run_command()
    frozen = (set(output.iterdir()) - before).pop()
    assert json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))["catalogue_provenance"] == "Saved training catalogue"


def test_stock_regime_counts_missing_snapshot_queries():
    """Keep stock-filtered models aligned and report unavailable snapshot days.

    Args: None.
    Process: Rank two dates where only one has historical stock coverage.
    Returns: None.
    """
    catalogue = pd.DataFrame({"item_type": ["product", "product", "product"], "item": ["a", "b", "c"], "frequency": [10, 5, 2]})
    queries = pd.DataFrame({"order_id": ["one", "two"], "user_id": ["u", "u"], "order_date": pd.to_datetime(["2026-01-01", "2026-01-02"]), "inputs": [("a",), ("a",)], "hidden": ["b", "b"], "band": ["head", "head"]})
    neighbours = {"a": [("b", 0.9, 3), ("c", 0.5, 3)]}
    results, counts = rank_evaluation_queries(queries, catalogue, "product", neighbours, neighbours, 1, 2, {pd.Timestamp("2026-01-01"): {"a", "c"}}, 42)
    assert counts["missing_snapshot_queries"] == 1
    assert results.iloc[0]["rule"] == ["c"]
    assert results.iloc[0]["cosine"] == ["c"]
    assert results.iloc[0]["random"] == ["c"]
    assert results.iloc[0]["popularity"] == ["c"]