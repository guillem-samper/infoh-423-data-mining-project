"""Exercise production product-association mining and evaluation.

Functions: test_mining_and_evaluation_are_separate.
"""

import ast
from pathlib import Path
import json
import subprocess
import sys

import pandas as pd
import yaml
from dagster import Definitions, asset, materialize, mem_io_manager

from dagster_data_mining.defs.product_associations.run_rule_mining import load_configuration, run_mining, run_rule_evaluation
from dagster_data_mining.defs.product_associations.pipeline import generate_temporary_recommendations
from dagster_data_mining.defs.product_associations.service import filter_direct_ancestor_rules, generate_recommendation_view
from dagster_data_mining.definitions import defs


# -------------------------------------------------------------------------------------- Pipeline checks


def test_mining_and_evaluation_are_separate(tmp_path, monkeypatch):
    """Check frozen training artifacts and a separately generated evaluation.

    Args:
        tmp_path: Isolated output directory.
        monkeypatch: Fixture for redirecting dashboard artifact discovery.

    Process:
        Mine synthetic training baskets, then evaluate the frozen candidates.

    Returns:
        None.
    """
    rows = []
    for day in range(1, 4):
        for order in range(60):
            products = ["a", "b"] if order < 25 else ["a"] if order < 35 else ["b"] if order < 45 else ["c"]
            for product in products:
                rows.append({"order_id": f"{day}-{order}", "ean_code": product, "product_name": product.upper(), "user_id": str(order % 20), "pickup_point": "p", "order_date": pd.Timestamp(f"2025-01-0{day}"), "pick_up_date": pd.Timestamp(f"2025-01-0{day}")})
    orders = pd.DataFrame(rows)
    reference = pd.DataFrame({"ean_code": ["a", "b", "c"], "product_concept": ["ca", "cb", "cc"], "main_category": ["x", "y", None]})
    snapshots = pd.DataFrame({"ean_code": ["c", "c"], "snapshot_date": pd.to_datetime(["2025-01-01", "2025-01-03"]), "category": ["z", "future"]})
    config = load_configuration(Path("analysis/products_bought_together/config.yaml"))
    config.update({"min_baskets": 3, "min_users": 3, "bootstrap_resamples": 50, "bootstrap_chunk": 10})
    config["windows"] = {"tuning_start": "2025-01-01", "tuning_end": "2025-01-01", "validation_start": "2025-01-02", "validation_end": "2025-01-02", "final_start": "2025-01-01", "final_end": "2025-01-02", "test_start": "2025-01-03", "test_end": "2025-01-03"}
    mining_dir = tmp_path / "mining"
    evaluation_dir = tmp_path / "evaluation"
    manifest = run_mining(orders.loc[orders["order_date"] < pd.Timestamp("2025-01-03")], reference, snapshots, config, mining_dir)
    assert manifest["basket_counts"]["final_training"] == 120
    assert (mining_dir / "catalogue.parquet").exists()
    assert not (mining_dir / "evaluation_summary.parquet").exists()
    evaluation = run_rule_evaluation(orders, mining_dir, evaluation_dir)
    assert evaluation["basket_counts"]["test"] == 60
    assert (evaluation_dir / "evaluation_summary.parquet").exists()
    result = generate_temporary_recommendations.execute_in_process(run_config={"ops": {"generate_lists": {"config": {"rule_dir": str(mining_dir), "inputs": ["product:a"]}}}})
    assert result.success
    tables = result.output_for_node("generate_lists")
    assert set(tables) == {"rule_product", "rule_concept", "interesting_product", "interesting_concept", "cosine_product", "cosine_concept"}
    assert all("a" not in table["item"].tolist() for name, table in tables.items() if name.endswith("product"))
    single = generate_recommendation_view(mining_dir, [("product", "a")], "rule", "product")
    assert single["item"].tolist() == tables["rule_product"]["item"].tolist()
    output = tmp_path / "worker.pkl"
    request = {"rule_dir": str(mining_dir), "inputs": [["product", "a"]], "source": "rule", "output_type": "product", "backfill": True}
    subprocess.run([sys.executable, "-m", "dagster_data_mining.defs.product_associations.recommendation_worker", json.dumps(request), str(output)], check=True, timeout=30)
    assert pd.read_pickle(output)["item"].tolist() == single["item"].tolist()
    cosine = generate_recommendation_view(mining_dir, [("product", "a")], "cosine", "concept")
    assert all(cosine["source"] == "backfill")
    legacy = pd.DataFrame({"antecedent_type": ["product", "concept", "product"], "antecedent": ["a", "ca", "a"], "consequent_type": ["concept", "product", "concept"], "consequent": ["ca", "a", "cb"]})
    assert filter_direct_ancestor_rules(legacy, pd.read_parquet(mining_dir / "catalogue.parquet"))["consequent"].tolist() == ["cb"]
    assert not list(tmp_path.rglob("rule_product.parquet"))
    from streamlit.testing.v1 import AppTest
    from dagster_data_mining.defs.product_associations import pipeline

    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    dashboard = AppTest.from_file(str(Path(pipeline.__file__).with_name("dashboard.py"))).run()
    assert not dashboard.exception
    dashboard.segmented_control[0].set_value("Association rules").run()
    assert not dashboard.exception
    assert dashboard.dataframe
    snapshots["shop_branch"] = "branch"
    snapshots["quantity_put_on_sale_start_of_day"] = 2
    monkeypatch.setattr(pipeline, "load_clean_inputs", lambda: (orders, reference, snapshots))
    evaluation_settings = tmp_path / "evaluation.yaml"
    evaluation_settings.write_text("cutoffs: [1, 2]\nheadline_k: 1\ncosine_min_cooccurrence: [1, 2]\nbootstrap_resamples: 20\nseed: 42\nminimum_available_gib: 0\n", encoding="utf-8")
    monkeypatch.setattr(pipeline, "EVALUATION_CONFIG_PATH", evaluation_settings)
    recommender_result = pipeline.evaluate_recommendations.execute_in_process(run_config={"ops": {"evaluate_recommender": {"config": {"rule_dir": str(mining_dir)}}}})
    assert recommender_result.success
    assert {event.asset_key.to_user_string() for event in recommender_result.get_asset_materialization_events()} == {"association_recommender_evaluation"}
    assert len(list((tmp_path / "task2").glob("*/evaluation_metrics.parquet"))) == 1
    config_path = tmp_path / "mining.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    @asset(name="clean_customers")
    def provide_customers() -> dict:
        """Return the synthetic cleaned orders in the production dict shape."""
        return {"data": orders, "issues": {}}

    @asset(name="raw_product_reference")
    def provide_reference() -> pd.DataFrame:
        """Return the synthetic reference for asset materialization."""
        return reference

    @asset(name="raw_product_snapshots")
    def provide_snapshots() -> pd.DataFrame:
        """Return synthetic snapshots for asset materialization."""
        return snapshots

    asset_result = materialize([provide_customers, provide_reference, provide_snapshots, pipeline.mine_associations], resources={"io_manager": mem_io_manager}, run_config={"ops": {"mine_associations": {"config": {"config_path": str(config_path)}}}})
    assert asset_result.success
    assert Path(asset_result.output_for_node("mine_associations")["path"]).is_dir()
    mining_event = next(event for event in asset_result.get_asset_materialization_events() if event.asset_key.to_user_string() == "mine_associations")
    assert mining_event.event_specific_data.materialization.metadata["artifact_path"].value == asset_result.output_for_node("mine_associations")["path"]
    (mining_dir / "taxonomy.parquet").unlink()
    (mining_dir / "ancestors.parquet").unlink()
    legacy_evaluation = run_rule_evaluation(orders, mining_dir, tmp_path / "legacy_evaluation", reference, snapshots)
    assert legacy_evaluation["basket_counts"]["test"] == 60
    rule_result = pipeline.evaluate_association_rules.execute_in_process(run_config={"ops": {"evaluate_rules": {"config": {"rule_dir": str(mining_dir)}}}})
    assert rule_result.success
    assert {event.asset_key.to_user_string() for event in rule_result.get_asset_materialization_events()} == {"association_rule_evaluation"}


def test_dagster_definitions_without_popularity_schedule():
    """Verify Dagster registration without a daily popularity schedule.

    Args:
        None.

    Process:
        Load definitions and check the removed schedule is not registered.

    Returns:
        None.
    """
    loaded = defs()
    Definitions.validate_loadable(loaded)
    assert all(item.name != "daily_product_popularity" for item in loaded.schedules)


def test_search_and_worker_cancellation(tmp_path, monkeypatch):
    """Check name/EAN search and that replacing a request terminates its worker.

    Args:
        tmp_path: Isolated temporary directory.
        monkeypatch: Fixture for redirecting session state and process startup.

    Process:
        Search a small catalogue, start a blocked subprocess, and cancel it.

    Returns:
        None.
    """
    from dagster_data_mining.defs.product_associations import dashboard

    catalogue = [{"id": "product:123", "kind": "product", "label": "Banana (product: 123)", "search": "banana 123"}, {"id": "concept:banana", "kind": "concept", "label": "Banana (concept)", "search": "banana banana"}]
    assert len(dashboard.find_catalogue_matches(catalogue, "BANANA", [])) == 2
    assert dashboard.find_catalogue_matches(catalogue, "123", [])[0]["id"] == "product:123"
    assert len(dashboard.find_catalogue_matches(catalogue, "banana", ["product:123"])) == 1
    process = subprocess.Popen([sys.executable, "-c", "import threading; threading.Event().wait()"])
    monkeypatch.setattr(dashboard.st, "session_state", {})
    monkeypatch.setattr(dashboard.subprocess, "Popen", lambda *args, **kwargs: process)
    try:
        dashboard.start_recommendations(tmp_path, ["product:123"], "rule", "product", True, ("request",))
        directory = dashboard.st.session_state["recommendation_worker"]["directory"]
        dashboard.clear_recommendations()
        assert process.poll() is not None
        assert not directory.exists()
        assert not dashboard.st.session_state
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_evidence_fields_are_specific_to_each_view():
    """Check requested measure exclusions without changing other views.

    Args:
        None.

    Process:
        Format a rule with every measure for each relevant view.

    Returns:
        None.
    """
    from dagster_data_mining.defs.product_associations import dashboard

    catalogue = pd.DataFrame({"item_type": ["product", "product"], "item": ["a", "b"], "name": ["A", "B"], "parent": ["x", "y"]})
    evidence = pd.DataFrame([{**{column: 0.5 for column in dashboard.RULE_MEASURES + dashboard.PERCENTILES}, "rank": 1, "score": 0.5, "level": "L0", "antecedent": "a", "consequent": "b", "antecedent_type": "product", "consequent_type": "product"}])
    hidden = {dashboard.MEASURES[column][0] for column in dashboard.HIDDEN_INTERVAL_AND_ADJUSTED_MEASURES}
    recommendation = dashboard.format_evidence(evidence, catalogue, "interesting", recommendation=True)
    purchase_rules = dashboard.format_evidence(evidence, catalogue, "rule")
    interesting_rules = dashboard.format_evidence(evidence, catalogue, "interesting")
    assert not hidden.intersection(recommendation.columns)
    assert not {"Shrunk IS", "Excess baskets"}.intersection(recommendation.columns)
    assert {dashboard.MEASURES[column][0] for column in dashboard.PERCENTILES}.issubset(recommendation.columns)
    assert not hidden.intersection(purchase_rules.columns)
    assert {"Shrunk IS", "Excess baskets"}.issubset(purchase_rules.columns)
    assert not hidden.intersection(interesting_rules.columns)
    assert {"Shrunk IS", "Excess baskets"}.issubset(interesting_rules.columns)
    assert {dashboard.MEASURES[column][0] for column in dashboard.PERCENTILES}.issubset(interesting_rules.columns)


def test_production_function_documentation():
    """Check production module inventories and structured function docstrings.

    Args:
        None.

    Process:
        Parse each production Python file and inspect module and function docs.

    Returns:
        None.
    """
    from dagster_data_mining.defs import product_associations

    package = Path(product_associations.__file__).parent
    for path in package.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        module_doc = ast.get_docstring(tree) or ""
        assert "Functions:" in module_doc, f"Missing function inventory in {path}"
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name in module_doc, f"Missing {node.name} from {path}'s inventory"
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node) or ""
                assert all(section in doc for section in ("Args:", "Process:", "Returns:")), f"Incomplete docstring for {node.name} in {path}"