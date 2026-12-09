"""Native Streamlit rendering for the Dagster data-quality report snapshot.

Functions: load_latest_report, render_data_quality_page.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dagster_data_mining.defs.data_quality import report as dq_report
from dagster_data_mining.defs.data_quality.data_quality import CATEGORY_LABELS, category_totals
from project_app.theme import apply_app_theme, apply_plotly_theme


@st.cache_data(show_spinner=False)
def _read_json(path: str, modified_ns: int, size: int) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_latest_report(output_dir: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load the latest run pointer and its immutable Streamlit snapshot.

    Args:
        output_dir: Configured workstream output directory.

    Process:
        Follow latest_run.json to the run-scoped JSON snapshot, using its
        file signature to invalidate Streamlit's cache when a new run lands.

    Returns:
        The latest-run metadata and report payload, or None values if absent.
    """
    pointer_path = output_dir / "latest_run.json"
    if not pointer_path.is_file():
        return None, None
    try:
        latest = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    payload_path = Path(latest.get("streamlit_report", ""))
    if not payload_path.is_file():
        return latest, None
    stamp = payload_path.stat()
    try:
        payload = _read_json(str(payload_path), stamp.st_mtime_ns, stamp.st_size)
    except (OSError, json.JSONDecodeError):
        return latest, None
    return latest, payload


def _section(payload: dict[str, Any], heading: str) -> dict[str, Any]:
    section = next((item for item in payload["sections"] if item["heading"] == heading), {})
    if section.get("intro"):
        st.markdown(section["intro"])
    return section


def _render_chart(chart: dict[str, Any]) -> None:
    if chart.get("panel"):
        st.subheader(chart["panel"])
        if chart.get("description"):
            st.caption(chart["description"])
    elif chart.get("title"):
        st.subheader(chart["title"])
    if chart.get("title") and chart.get("panel"):
        st.markdown(f"**{chart['title']}**")
    if chart.get("subtitle"):
        st.caption(chart["subtitle"])
    figure = go.Figure(json.loads(chart["figure_json"]))
    figure.update_layout(template=dq_report._PLOTLY_TEMPLATE, title=None)
    apply_plotly_theme(figure)
    st.plotly_chart(figure, use_container_width=True)


def _render_charts(section: dict[str, Any]) -> None:
    pending_panels = []

    def flush_panels() -> None:
        if not pending_panels:
            return
        columns = st.columns(2)
        for index, chart in enumerate(pending_panels):
            with columns[index % 2]:
                _render_chart(chart)
        pending_panels.clear()

    for chart in section.get("charts", []):
        if chart.get("panel"):
            pending_panels.append(chart)
        else:
            flush_panels()
            _render_chart(chart)
    flush_panels()


def _render_hero(payload: dict[str, Any]) -> None:
    columns = st.columns(len(payload["hero"]))
    for column, item in zip(columns, payload["hero"], strict=True):
        column.metric(item["label"], item["value"])


def _render_overview(payload: dict[str, Any]) -> None:
    for group in payload.get("findings", []):
        st.subheader(group["heading"])
        columns = st.columns(2)
        for index, card in enumerate(group["cards"]):
            with columns[index % 2].container(border=True):
                st.markdown(f"**{card['title']}**")
                st.write(card["body"])
    section = _section(payload, "Cleaning impact")
    columns = st.columns(min(4, max(1, len(payload["overview"]))))
    for index, row in enumerate(payload["overview"]):
        columns[index % len(columns)].metric(
            dq_report.pretty(row["dataset"]),
            f"{row['rows_after']:,} clean rows",
            f"-{row['rows_removed']:,} ({row['pct_removed']:.2f}%) from raw",
        )
    _render_charts(section)

    section = _section(payload, "Summary by dataset")
    issues_by_dataset = payload["issues_by_dataset"]
    summary = []
    for row in payload["overview"]:
        dataset = row["dataset"]
        profile = payload["clean_profiles"].get(dataset, {})
        operations = dq_report._ops_counts(issues_by_dataset.get(dataset, {}))
        top_rule = max(operations, key=operations.get) if operations else None
        missing = sum(profile.get("missing_per_column", {}).values())
        duplicates = profile.get("duplicate_key_rows", 0)
        summary.append(
            {
                "Dataset": dq_report.pretty(dataset),
                "Rows dropped": row["rows_removed"],
                "Raw rows removed (%)": row["pct_removed"],
                "Most frequent rule": dq_report._rule(top_rule) if top_rule else "None",
                "Rule rows affected": operations.get(top_rule, 0) if top_rule else 0,
                "Missing values remaining": missing,
                "Duplicate keys remaining": duplicates,
                "Status": "Review" if missing or duplicates else "Clean",
            }
        )
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")

    _section(payload, "Effect on results")
    st.dataframe(pd.DataFrame(payload["effect"]), hide_index=True, width="stretch")


def _render_profiles(profiles: dict[str, dict[str, Any]]) -> None:
    for dataset, profile in profiles.items():
        st.subheader(dq_report.pretty(dataset))
        columns = st.columns(3)
        columns[0].metric("Rows", f"{profile['rows']:,}")
        columns[1].metric("Columns", f"{profile['columns']:,}")
        columns[2].metric("Duplicate business keys", f"{profile['duplicate_key_rows']:,}")
        missing = [
            {"Column": name, "Missing rows": count}
            for name, count in profile["missing_per_column"].items()
            if count
        ]
        if missing:
            st.dataframe(pd.DataFrame(missing), hide_index=True, width="stretch")
        else:
            st.success("No missing values in this dataset.")


def _render_cleaning_rules(payload: dict[str, Any]) -> None:
    for dataset, issues in payload["issues_by_dataset"].items():
        st.subheader(dq_report.pretty(dataset))
        totals = category_totals(issues)
        columns = st.columns(3)
        for column, category in zip(columns, ("removed", "aggregated", "corrected"), strict=True):
            column.metric(f"{CATEGORY_LABELS[category]} rows affected", f"{totals[category]:,}")
        rows = [
            {
                "Rule": dq_report._rule(name),
                "Operation": CATEGORY_LABELS[dq_report.rule_category(name)],
                "Rows affected": int(value),
            }
            for name, value in issues.items()
            if name not in {"rows_before", "rows_after", "rows_removed_total"}
            and isinstance(value, int)
            and value > 0
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _render_validation(payload: dict[str, Any]) -> None:
    validation = pd.DataFrame(payload["validation"])
    passed = int(validation["passed"].sum()) if not validation.empty else 0
    failed = len(validation) - passed
    first, second, third = st.columns(3)
    first.metric("Checks", f"{len(validation):,}")
    second.metric("Passed", f"{passed:,}")
    third.metric("Failed", f"{failed:,}")
    for dataset, checks in validation.groupby("dataset", sort=True):
        failures = checks.loc[~checks["passed"]]
        if failures.empty:
            st.success(f"{dq_report.pretty(dataset)}: all {len(checks)} checks passed")
        else:
            st.error(f"{dq_report.pretty(dataset)}: {len(failures)} of {len(checks)} checks failed")
    if not validation.empty:
        validation = validation.rename(
            columns={"dataset": "Dataset", "check": "Check", "failing_rows": "Failing rows", "passed": "Passed"}
        )
        st.dataframe(validation, hide_index=True, width="stretch")


def _render_availability(payload: dict[str, Any], section: dict[str, Any]) -> None:
    availability = payload["availability"]
    columns = st.columns(3)
    metrics = [
        ("Observed product-days", f"{availability['product_days']:,}"),
        ("Period covered", f"{availability['date_min']} to {availability['date_max']}"),
        ("Distinct products (EANs)", f"{availability['products']:,}"),
        ("Shop branches", f"{availability['branches']:,}"),
        ("Product-days with unknown stock", f"{availability['unknown_stock_product_days']:,}"),
        ("Unbalanced product-days", f"{availability['unbalanced_product_days']:,}"),
    ]
    for index, (label, value) in enumerate(metrics):
        columns[index % 3].metric(label, value)
    st.markdown(payload["availability_note_html"], unsafe_allow_html=True)
    _render_charts(section)


def render_data_quality_page(output_dir: Path) -> None:
    """Render the native data-quality dashboard from the latest Dagster run.

    Args:
        output_dir: Configured workstream output directory.

    Process:
        Load the run-scoped snapshot, preserve the standalone HTML export,
        and render the original report sections as Streamlit components.

    Returns:
        None.
    """
    st.set_page_config(page_title="Data Quality", layout="wide")
    apply_app_theme()
    st.title("Stream 1: Data quality")
    latest, payload = load_latest_report(output_dir)
    if latest is None:
        st.info("No data-quality report is available yet. Materialize the data_quality_dashboard asset in Dagster.")
        st.link_button("Open Dagster", "http://localhost:3000")
        return

    export_path = Path(latest.get("dashboard", output_dir / "data_quality_dashboard.html"))
    st.caption(f"Latest run: {latest.get('run_timestamp', 'unknown')} · Run ID: {latest.get('run_id', 'unknown')}")
    if export_path.is_file():
        st.download_button(
            "Download standalone HTML report",
            export_path.read_bytes(),
            file_name=export_path.name,
            mime="text/html",
        )
    if payload is None:
        st.warning("This run predates the native Streamlit snapshot. Re-materialize data_quality_dashboard in Dagster to refresh the page.")
        return

    st.caption("Happy Hours Market · Workstream 1: data quality & availability")
    _render_hero(payload)
    overview_tab, raw_tab, cleaning_tab, validation_tab, availability_tab = st.tabs(
        ["Overview", "Raw data", "Cleaning", "Validation", "Daily availability"]
    )
    with overview_tab:
        _render_overview(payload)
    with raw_tab:
        section = _section(payload, "Raw data quality")
        _render_profiles(payload["raw_profiles"])
        _render_charts(section)
    with cleaning_tab:
        section = _section(payload, "Cleaning rules")
        _render_cleaning_rules(payload)
        _render_charts(section)
        section = _section(payload, "Quality after cleaning")
        _render_profiles(payload["clean_profiles"])
        _render_charts(section)
    with validation_tab:
        _section(payload, "Validation checks")
        _render_validation(payload)
    with availability_tab:
        section = _section(payload, "Daily availability")
        _render_availability(payload, section)
    st.caption("Confidential. Contains private Happy Hours Market data, for the INFOH423 project only; do not share or republish.")