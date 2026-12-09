import json
import html
from pathlib import Path

import plotly.graph_objects as go
import pandas as pd

from dagster_data_mining.defs.data_quality.report import key_findings_data, key_findings_html
from dagster_data_mining.defs.data_quality.streamlit_report import serialize_sections


def test_serialize_sections_preserves_all_report_charts_and_copy():
    chart = go.Figure(go.Bar(x=["A"], y=[1]))
    chart.update_layout(title="Chart title<br><sup>Chart context</sup>")
    original_headings = [
        "Key findings",
        "Cleaning impact",
        "Effect on results",
        "Summary by dataset",
        "Raw data quality",
        "Cleaning rules",
        "Quality after cleaning",
        "Validation checks",
        "Daily availability",
    ]
    sections = [
        (
            heading,
            "Cleaning-impact context" if heading == "Cleaning impact" else "",
            [
                ("panel", "Panel heading", "Panel context", [chart]),
                go.Figure(go.Scatter(x=[1], y=[2])),
            ]
            if heading == "Cleaning impact"
            else [],
        )
        for heading in original_headings
    ]

    result = serialize_sections(sections)

    assert [item["heading"] for item in result] == original_headings
    assert result[1]["intro"] == "Cleaning-impact context"
    assert [(item["panel"], item["title"], item["subtitle"]) for item in result[1]["charts"]] == [
        ("Panel heading", "Chart title", "Chart context"),
        ("", "", ""),
    ]
    assert json.loads(result[1]["charts"][0]["figure_json"])["data"][0]["type"] == "bar"
    assert chart.layout.title.text == "Chart title<br><sup>Chart context</sup>"


def test_streamlit_plotly_theme_recolors_saved_report_palette():
    from project_app.theme import apply_plotly_theme

    figure = go.Figure(
        [
            go.Bar(
                x=["Removed", "Aggregated", "No stock", "Coverage"],
                y=[1, 2, 3, 4],
                marker_color=["#C4553F", "#D9A21B", "#565956", "#D9D6CC"],
                marker_line_color="#444",
            ),
            go.Scatter(x=[1], y=[1], marker_color="#D9A21B"),
        ]
    )

    apply_plotly_theme(figure)

    assert list(figure.data[0].marker.color) == ["#B44B30", "#A98F00", "#8C8A82", "#ECE8DC"]
    assert figure.data[0].marker.line.color == "#2E2E2A"
    assert figure.data[1].marker.line.color == "#2E2E2A"
    assert list(figure.layout.colorway) == ["#2E2E2A", "#A98F00", "#8C8A82", "#2F7D52", "#B44B30"]


def test_load_latest_report_follows_the_run_snapshot(tmp_path):
    from project_app.data_quality_view import load_latest_report

    payload_path = tmp_path / "runs" / "run-1" / "streamlit_report.json"
    payload_path.parent.mkdir(parents=True)
    payload_path.write_text('{"title": "Data Quality"}', encoding="utf-8")
    latest = {"run_id": "run-1", "streamlit_report": str(payload_path)}
    (tmp_path / "latest_run.json").write_text(json.dumps(latest), encoding="utf-8")

    loaded_latest, payload = load_latest_report(tmp_path)

    assert loaded_latest == latest
    assert payload == {"title": "Data Quality"}


def test_html_export_contains_current_streamlit_views_and_charts(tmp_path):
    from project_app.data_quality_export import build_data_quality_html

    def chart(title):
        figure = go.Figure(go.Bar(x=["A"], y=[1], name=title))
        return {"title": title, "figure_json": figure.to_json()}

    headings = [
        "Cleaning impact",
        "Raw data quality",
        "Cleaning rules",
        "Quality after cleaning",
        "Validation checks",
        "Daily availability",
    ]
    chart_titles = ["Overview chart", "Raw chart", "Rule chart", "Clean chart", "Availability chart"]
    charts_by_section = {
        "Cleaning impact": [chart(chart_titles[0])],
        "Raw data quality": [chart(chart_titles[1])],
        "Cleaning rules": [chart(chart_titles[2])],
        "Quality after cleaning": [chart(chart_titles[3])],
        "Daily availability": [chart(chart_titles[4])],
    }
    payload = {
        "hero": [{"label": "Rows", "value": "10"}],
        "findings": [{"heading": "Data reliability", "cards": [{"title": "All checks pass", "body": "No failing rows."}]}],
        "sections": [
            {"heading": heading, "intro": "Section context", "charts": charts_by_section.get(heading, [])}
            for heading in headings
        ],
        "overview": [],
        "issues_by_dataset": {},
        "clean_profiles": {},
        "raw_profiles": {},
        "effect": [],
        "validation": [{"dataset": "clean_customers", "check": "valid", "failing_rows": 0, "passed": True}],
        "availability": {
            "product_days": 10,
            "date_min": "2025-01-01",
            "date_max": "2025-01-02",
            "products": 2,
            "branches": 1,
            "unknown_stock_product_days": 0,
            "unbalanced_product_days": 0,
        },
        "availability_note_html": "<p>Coverage note.</p>",
    }

    html_report = build_data_quality_html(payload, {"run_id": "run-1", "run_timestamp": "2026-12-09"})

    assert html_report.count('class="view"') == 5
    assert "All checks pass" in html_report
    assert "No failing rows." in html_report
    assert "Coverage note." in html_report
    assert all(title in html_report for title in chart_titles)
    assert html_report.count("Plotly.newPlot(") == len(chart_titles)


def test_native_data_quality_page_renders_snapshot(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    from project_app import data_quality_view

    headings = [
        "Key findings",
        "Cleaning impact",
        "Effect on results",
        "Summary by dataset",
        "Raw data quality",
        "Cleaning rules",
        "Quality after cleaning",
        "Validation checks",
        "Daily availability",
    ]
    payload = {
        "hero": [{"value": "1", "label": f"Hero {index}", "tone": ""} for index in range(5)],
        "sections": [
            {
                "heading": heading,
                "intro": "Section context",
                "charts": [
                    {
                        "panel": "Rows dropped",
                        "title": "Rows dropped by dataset",
                        "figure_json": '{"data": []}',
                    }
                ]
                if heading == "Cleaning impact"
                else [],
            }
            for heading in headings
        ],
        "findings": [{"heading": "Data reliability", "cards": [{"tone": "good", "title": "All checks pass", "body": "No failing rows."}]}],
        "overview": [],
        "issues_by_dataset": {},
        "raw_profiles": {},
        "clean_profiles": {},
        "effect": [],
        "validation": [{"dataset": "clean_customers", "check": "valid", "failing_rows": 0, "passed": True}],
        "availability": {
            "product_days": 1,
            "date_min": "2025-01-01",
            "date_max": "2025-01-01",
            "products": 1,
            "branches": 1,
            "unknown_stock_product_days": 0,
            "unbalanced_product_days": 0,
        },
        "availability_note_html": "<p>Snapshot coverage note.</p>",
    }
    monkeypatch.setattr(
        data_quality_view,
        "load_latest_report",
        lambda _: ({"run_id": "run-1", "run_timestamp": "2026-12-09", "dashboard": str(tmp_path / "missing.html")}, payload),
    )
    page_path = Path(__file__).resolve().parents[2] / "src" / "project_app" / "pages" / "2_Data_Quality.py"

    app = AppTest.from_file(str(page_path)).run(timeout=15)

    assert not app.exception
    assert app.title[0].value == "Data quality"
    assert app.download_button[0].label == "Download report as HTML"
    assert any("All checks pass" in item.value for item in app.markdown)
    assert [tab.label for tab in app.tabs] == ["Overview", "Raw data", "Cleaning", "Validation", "Daily availability"]
    assert any("overview-summary-by-dataset" in item.value for item in app.markdown)
    assert any("overview-cleaning-impact-charts" in item.value for item in app.markdown)
    assert not any("overview-cleaning-impact-panel-rows-dropped-0" in item.value for item in app.markdown)
    assert any("Rows dropped" in item.value for item in app.subheader)
    assert any("Rows dropped by dataset" in item.value for item in app.subheader)
    chart_expanders = [item.label for item in app.expander if "charts" in item.label.lower()]
    assert chart_expanders == ["Cleaning impact charts"]


def test_structured_findings_keep_the_original_html_copy():
    dates = pd.date_range("2025-01-01", periods=7, freq="D")
    availability = pd.DataFrame(
        {
            "snapshot_date": dates,
            "status": ["Sold Out (Censored Demand)", "No Stock", "Sales with Stock Remaining", "No Sales / Stock Remaining", "Sold Out (Censored Demand)", "No Stock", "Sales with Stock Remaining"],
            "units_sold": [1, 0, 1, 0, 1, 0, 1],
            "start_stock": [1, 0, 2, 1, 1, 0, 2],
            "main_category": ["Produce"] * 7,
            "avg_old_price": [2.0] * 7,
            "avg_new_price": [1.0] * 7,
            "stock_data_incomplete": [False] * 7,
            "stock_unbalanced": [False] * 7,
            "ean_code": [str(index) for index in range(7)],
        }
    )
    branch = availability.assign(shop_branch="branch")
    validation = pd.DataFrame(columns=["dataset", "check", "failing_rows", "passed"])

    findings = key_findings_data([], {}, {}, validation, availability, branch)
    rendered = key_findings_html([], {}, {}, validation, availability, branch)

    assert findings
    for group in findings:
        assert html.escape(group["heading"]) in rendered
        for card in group["cards"]:
            assert html.escape(card["title"]) in rendered
            assert html.escape(card["body"]) in rendered


def test_dagster_report_asset_writes_native_snapshot_and_html_export(tmp_path, monkeypatch):
    from dagster import build_asset_context

    from dagster_data_mining.defs.data_quality.dashboard import data_quality_dashboard
    from dagster_data_mining.load_config import settings

    monkeypatch.setattr(settings.paths, "data_quality_output_dir", tmp_path / "reports")
    monkeypatch.setattr(settings.paths, "output_processed_tables", tmp_path / "processed")
    customer = pd.DataFrame(
        {
            "order_id": ["o1", "o2"],
            "ean_code": ["a", "b"],
            "quantity": [1, 2],
            "new_price": [1.0, 2.0],
            "old_price": [2.0, 3.0],
            "quality_marker": [None, "known"],
        }
    )
    pickup = pd.DataFrame(
        {
            "order_date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "pickup_point": ["p1", "p1"],
            "ean_code": ["a", "b"],
            "quantity_ordered": [1, 2],
        }
    )
    reference = pd.DataFrame(
        {"ean_code": ["a", "b"], "product_concept": ["c1", "c2"], "main_category": ["x", "y"]}
    )
    snapshots = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "ean_code": ["a", "b"],
            "shop_branch": ["branch-1", "branch-2"],
            "quantity_sold": [1, 0],
            "quantity_put_on_sale_start_of_day": [2, 2],
            "quantity_end_sales": [1, 2],
            "new_price": [1.0, 2.0],
            "old_price": [2.0, 3.0],
        }
    )
    availability = pd.DataFrame(
        {
            "snapshot_date": pd.date_range("2025-01-01", periods=56, freq="D"),
            "ean_code": [f"ean-{index % 8}" for index in range(56)],
            "shop_branch": [f"branch-{index % 10}" for index in range(56)],
            "start_stock": [4] * 56,
            "units_sold": [index % 3 for index in range(56)],
            "end_stock": [4 - index % 3 for index in range(56)],
            "avg_new_price": [1.0] * 56,
            "avg_old_price": [2.0] * 56,
            "stock_data_incomplete": [False] * 56,
            "stock_unbalanced": [False] * 56,
            "status": ["Sales with Stock Remaining"] * 56,
            "product_concept": [f"concept-{index % 4}" for index in range(56)],
            "main_category": [f"category-{index % 4}" for index in range(56)],
        }
    )
    branch = availability.rename(
        columns={"avg_new_price": "new_price", "avg_old_price": "old_price"}
    )
    clean_outputs = {
        "clean_customers": {"data": customer.iloc[[1]], "issues": {"rows_before": 2, "rows_after": 1}},
        "clean_pickup_orders": {"data": pickup, "issues": {"rows_before": 2, "rows_after": 2}},
        "clean_product_snapshots": {"data": snapshots, "issues": {"rows_before": 2, "rows_after": 2}},
        "clean_product_reference": {"data": reference, "issues": {"rows_before": 2, "rows_after": 2}},
    }
    validation = pd.DataFrame(
        [{"dataset": "clean_customers", "check": "valid", "failing_rows": 0, "passed": True}]
    )

    result = data_quality_dashboard(
        build_asset_context(),
        customer,
        pickup,
        reference,
        snapshots,
        clean_outputs["clean_customers"],
        clean_outputs["clean_pickup_orders"],
        clean_outputs["clean_product_snapshots"],
        clean_outputs["clean_product_reference"],
        availability,
        branch,
        validation,
    )

    run_dir = Path(result.value["run_dir"])
    payload = json.loads((run_dir / "streamlit_report.json").read_text(encoding="utf-8"))
    latest = json.loads((tmp_path / "reports" / "latest_run.json").read_text(encoding="utf-8"))
    assert Path(latest["streamlit_report"]) == run_dir / "streamlit_report.json"
    assert (run_dir / "data_quality_dashboard.html").is_file()
    customer_overview = next(row for row in payload["overview"] if row["dataset"] == "prep_customers")
    assert (customer_overview["rows_before"], customer_overview["rows_after"], customer_overview["rows_removed"]) == (2, 1, 1)
    customer_effect = next(row for row in payload["effect"] if row["dataset"] == "Customer orders" and row["metric"] == "Units ordered")
    assert (customer_effect["raw"], customer_effect["clean"]) == (3, 2)
    impact = next(section for section in payload["sections"] if section["heading"] == "Cleaning impact")
    missing_chart = next(chart for chart in impact["charts"] if chart["panel"] == "Missing data")
    missing_traces = json.loads(missing_chart["figure_json"])["data"]
    assert missing_traces[0]["x"][0] == "Customer orders"
    assert missing_traces[0]["y"][0] > 0
    assert missing_traces[1]["y"][0] == 0
    assert [section["heading"] for section in payload["sections"]] == [
        "Key findings",
        "Cleaning impact",
        "Effect on results",
        "Summary by dataset",
        "Raw data quality",
        "Cleaning rules",
        "Quality after cleaning",
        "Validation checks",
        "Daily availability",
    ]
    assert sum(len(section["charts"]) for section in payload["sections"]) >= 14