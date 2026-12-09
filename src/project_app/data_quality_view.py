"""Native Streamlit rendering for the Dagster data-quality report snapshot.

Functions: load_latest_report, render_data_quality_page.
"""

import html
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dagster_data_mining.defs.data_quality import report as dq_report
from dagster_data_mining.defs.data_quality.data_quality import CATEGORY_LABELS, category_totals
from project_app.data_quality_export import build_data_quality_html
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


def _anchor(prefix: str, label: str, index: int | None = None) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.casefold()).strip("-") or "section"
    suffix = f"-{index}" if index is not None else ""
    return f"{prefix}-{slug}{suffix}"


def _heading(label: str, anchor_id: str, level: int = 3) -> None:
    if level <= 2:
        st.header(label, anchor=anchor_id)
    else:
        st.subheader(label, anchor=anchor_id)


def _render_chart(chart: dict[str, Any]) -> None:
    if chart.get("panel"):
        if chart.get("description"):
            st.caption(chart["description"])
    if chart.get("subtitle"):
        st.caption(chart["subtitle"])
    figure = go.Figure(json.loads(chart["figure_json"]))
    figure.update_layout(template=dq_report._PLOTLY_TEMPLATE, title=None)
    apply_plotly_theme(figure)
    st.plotly_chart(figure, use_container_width=True)


def _render_charts(section: dict[str, Any], prefix: str) -> None:
    pending_panels = []

    def render_chart(index: int, chart: dict[str, Any]) -> None:
        if chart.get("title"):
            _heading(chart["title"], _anchor(f"{prefix}-chart", chart["title"], index), level=4)
        _render_chart(chart)

    def flush_panels() -> None:
        if not pending_panels:
            return
        grouped_panels = {}
        for chart_index, chart in pending_panels:
            grouped_panels.setdefault(chart["panel"], []).append((chart_index, chart))
        for panel, charts in grouped_panels.items():
            _heading(panel, _anchor(f"{prefix}-panel", panel, charts[0][0]), level=3)
            columns = st.columns(min(2, len(charts)))
            for column_index, (chart_index, chart) in enumerate(charts):
                with columns[column_index % len(columns)]:
                    render_chart(chart_index, chart)
        pending_panels.clear()

    for index, chart in enumerate(section.get("charts", [])):
        if chart.get("panel"):
            pending_panels.append((index, chart))
        else:
            flush_panels()
            render_chart(index, chart)
    flush_panels()


def _render_charts_expander(
    sections: list[tuple[dict[str, Any], str, str]], label: str, prefix: str
) -> None:
    chart_sections = [(section, toc_prefix) for section, _, toc_prefix in sections if section.get("charts")]
    if not chart_sections:
        return
    _heading(label, f"{prefix}-charts")
    with st.expander(label, expanded=False):
        for section, section_label, toc_prefix in sections:
            if not section.get("charts"):
                continue
            if section_label:
                _heading(section_label, f"{toc_prefix}-charts")
            _render_charts(section, toc_prefix)


def _render_view_sidebar(items: list[tuple[str, str]]) -> None:
    st.markdown("#### On this view")
    links = [
        f'<a href="#{html.escape(anchor, quote=True)}" '
        'style="display:block;padding:0.35rem 0;color:#56564b;text-decoration:none;">'
        f"{html.escape(label)}</a>"
        for label, anchor in items
    ]
    st.markdown(
        '<nav aria-label="Data quality view contents">' + "".join(links) + "</nav>",
        unsafe_allow_html=True,
    )


def _render_view_layout(items: list[tuple[str, str]], render) -> None:
    navigation, content = st.columns([1, 4], gap="large")
    with navigation:
        _render_view_sidebar(items)
    with content:
        render()


def _render_metric_table(metrics: list[dict[str, Any]]) -> None:
    if metrics:
        st.dataframe(
            pd.DataFrame([{"Measure": item["label"], "Value": item["value"]} for item in metrics]),
            hide_index=True,
            width="stretch",
        )


def _render_findings(groups: list[dict[str, Any]], prefix: str) -> None:
    for index, group in enumerate(groups):
        _heading(group["heading"], _anchor(f"{prefix}-finding", group["heading"], index))
        cards = group["cards"]
        items = [f"- **{card['title']}**" for card in cards]
        if items:
            st.markdown("\n".join(items))
        if cards:
            with st.expander(f"Read {group['heading'].lower()} finding details"):
                for card in cards:
                    st.markdown(f"**{card['title']}**")
                    st.write(card["body"])


def _render_dataset_summary(payload: dict[str, Any]) -> None:
    issues_by_dataset = payload["issues_by_dataset"]
    profiles = payload["clean_profiles"]
    rows = []
    for row in payload["overview"]:
        dataset = row["dataset"]
        operations = dq_report._ops_counts(issues_by_dataset.get(dataset, {}))
        top_rule = max(operations, key=operations.get) if operations else None
        profile = profiles.get(dataset, {})
        missing = sum(profile.get("missing_per_column", {}).values())
        duplicates = profile.get("duplicate_key_rows", 0)
        rows.append(
            {
                "Dataset": dq_report.pretty(dataset),
                "Raw rows": row["rows_after"] + row["rows_removed"],
                "Clean rows": row["rows_after"],
                "Rows dropped": row["rows_removed"],
                "Dropped (%)": row["pct_removed"],
                "Most frequent rule": dq_report._rule(top_rule) if top_rule else "None",
                "Rule rows affected": operations.get(top_rule, 0) if top_rule else 0,
                "Missing values remaining": missing,
                "Duplicate keys remaining": duplicates,
                "Status": "Review" if missing or duplicates else "Clean",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _render_overview(payload: dict[str, Any]) -> None:
    _heading("Overview", "overview-heading", level=2)
    _render_metric_table(payload.get("hero", []))
    _render_findings(payload.get("findings", []), "overview")

    section = _section(payload, "Cleaning impact")
    _render_charts_expander(
        [(section, "", "overview-cleaning-impact")],
        "Cleaning impact charts",
        "overview-cleaning-impact",
    )

    _section(payload, "Summary by dataset")
    _heading("Summary by dataset", "overview-summary-by-dataset")
    _render_dataset_summary(payload)

    _section(payload, "Effect on results")
    _heading("Effect on results", "overview-effect-on-results")
    st.dataframe(pd.DataFrame(payload["effect"]), hide_index=True, width="stretch")


def _render_profiles(profiles: dict[str, dict[str, Any]], prefix: str) -> None:
    summary = []
    missing_rows = []
    for dataset, profile in profiles.items():
        missing_per_column = profile["missing_per_column"]
        missing_count = sum(missing_per_column.values())
        summary.append(
            {
                "Dataset": dq_report.pretty(dataset),
                "Rows": profile["rows"],
                "Columns": profile["columns"],
                "Duplicate business keys": profile["duplicate_key_rows"],
                "Missing values": missing_count,
            }
        )
        positive_missing = [
            (name, count) for name, count in missing_per_column.items() if count
        ]
        if positive_missing:
            missing_rows.extend(
                {"Dataset": dq_report.pretty(dataset), "Column": name, "Missing rows": count}
                for name, count in positive_missing
            )
        else:
            missing_rows.append(
                {"Dataset": dq_report.pretty(dataset), "Column": "No missing values", "Missing rows": 0}
            )
    _heading("Dataset profile", f"{prefix}-dataset-profile")
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    _heading("Missing values by column", f"{prefix}-missing-values-by-column")
    st.dataframe(pd.DataFrame(missing_rows), hide_index=True, width="stretch")


def _render_cleaning_rules(payload: dict[str, Any]) -> None:
    totals_rows = []
    rule_rows = []
    for dataset, issues in payload["issues_by_dataset"].items():
        totals = category_totals(issues)
        totals_rows.append(
            {
                "Dataset": dq_report.pretty(dataset),
                "Removed": totals["removed"],
                "Aggregated": totals["aggregated"],
                "Corrected": totals["corrected"],
            }
        )
        rule_rows.extend(
            {
                "Dataset": dq_report.pretty(dataset),
                "Rule": dq_report._rule(name),
                "Operation": CATEGORY_LABELS[dq_report.rule_category(name)],
                "Rows affected": int(value),
            }
            for name, value in issues.items()
            if name not in {"rows_before", "rows_after", "rows_removed_total"}
            and isinstance(value, int)
            and value > 0
        )
    _heading("Operation totals by dataset", "cleaning-operation-totals")
    st.dataframe(pd.DataFrame(totals_rows), hide_index=True, width="stretch")
    _heading("Cleaning rules", "cleaning-rules")
    if rule_rows:
        st.dataframe(pd.DataFrame(rule_rows), hide_index=True, width="stretch")


def _render_validation(payload: dict[str, Any]) -> None:
    validation = pd.DataFrame(payload["validation"])
    summary = []
    for dataset, checks in validation.groupby("dataset", sort=True):
        passed = int(checks["passed"].sum())
        failed = len(checks) - passed
        summary.append(
            {
                "Dataset": dq_report.pretty(dataset),
                "Checks": len(checks),
                "Passed": passed,
                "Failed": failed,
                "Status": "Review" if failed else "Passed",
            }
        )
    _heading("Checks by dataset", "validation-checks-by-dataset")
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    if not validation.empty:
        validation = validation.rename(
            columns={"dataset": "Dataset", "check": "Check", "failing_rows": "Failing rows", "passed": "Passed"}
        )
        validation["Dataset"] = validation["Dataset"].map(dq_report.pretty)
        _heading("Check details", "validation-check-details")
        st.dataframe(validation, hide_index=True, width="stretch")


def _render_availability(payload: dict[str, Any], section: dict[str, Any]) -> None:
    availability = payload["availability"]
    metrics = [
        ("Observed product-days", f"{availability['product_days']:,}"),
        ("Period covered", f"{availability['date_min']} to {availability['date_max']}"),
        ("Distinct products (EANs)", f"{availability['products']:,}"),
        ("Shop branches", f"{availability['branches']:,}"),
        ("Product-days with unknown stock", f"{availability['unknown_stock_product_days']:,}"),
        ("Unbalanced product-days", f"{availability['unbalanced_product_days']:,}"),
    ]
    _heading("Availability summary", "availability-summary")
    st.dataframe(
        pd.DataFrame([{"Measure": label, "Value": value} for label, value in metrics]),
        hide_index=True,
        width="stretch",
    )
    st.markdown(payload["availability_note_html"], unsafe_allow_html=True)
    _render_charts_expander(
        [(section, "", "daily-availability")],
        "Availability charts",
        "daily-availability",
    )


def _render_raw_view(payload: dict[str, Any]) -> None:
    _heading("Raw data", "raw-data-heading", level=2)
    section = _section(payload, "Raw data quality")
    _render_profiles(payload["raw_profiles"], "raw-profile")
    _render_charts_expander(
        [(section, "", "raw-data-quality")],
        "Raw data quality charts",
        "raw-data-quality",
    )


def _render_cleaning_view(payload: dict[str, Any]) -> None:
    _heading("Cleaning", "cleaning-heading", level=2)
    rules_section = _section(payload, "Cleaning rules")
    _render_cleaning_rules(payload)

    quality_section = _section(payload, "Quality after cleaning")
    _heading("Quality after cleaning", "quality-after-cleaning")
    _render_profiles(payload["clean_profiles"], "clean-profile")
    _render_charts_expander(
        [
            (rules_section, "Cleaning rule charts", "cleaning-rules"),
            (quality_section, "Post-cleaning charts", "quality-after-cleaning"),
        ],
        "Cleaning charts",
        "cleaning",
    )


def _render_validation_view(payload: dict[str, Any]) -> None:
    _heading("Validation", "validation-heading", level=2)
    _section(payload, "Validation checks")
    _render_validation(payload)


def _render_availability_view(payload: dict[str, Any]) -> None:
    _heading("Daily availability", "daily-availability-heading", level=2)
    section = _section(payload, "Daily availability")
    _render_availability(payload, section)


def _view_toc(payload: dict[str, Any], view: str) -> list[tuple[str, str]]:
    if view == "Overview":
        items = [("Overview", "overview-heading")]
        items.extend(
            (group["heading"], _anchor("overview-finding", group["heading"], index))
            for index, group in enumerate(payload.get("findings", []))
        )
        items.append(("Cleaning impact charts", "overview-cleaning-impact-charts"))
        return items + [
            ("Summary by dataset", "overview-summary-by-dataset"),
            ("Effect on results", "overview-effect-on-results"),
        ]
    if view == "Raw data":
        return [
            ("Raw data", "raw-data-heading"),
            ("Dataset profile", "raw-profile-dataset-profile"),
            ("Missing values by column", "raw-profile-missing-values-by-column"),
            ("Raw data quality charts", "raw-data-quality-charts"),
        ]
    if view == "Cleaning":
        return [
            ("Cleaning", "cleaning-heading"),
            ("Cleaning charts", "cleaning-charts"),
            ("Operation totals by dataset", "cleaning-operation-totals"),
            ("Cleaning rules", "cleaning-rules"),
            ("Quality after cleaning", "quality-after-cleaning"),
            ("Dataset profile", "clean-profile-dataset-profile"),
            ("Missing values by column", "clean-profile-missing-values-by-column"),
        ]
    if view == "Validation":
        return [
            ("Validation", "validation-heading"),
            ("Checks by dataset", "validation-checks-by-dataset"),
            ("Check details", "validation-check-details"),
        ]
    return [
        ("Daily availability", "daily-availability-heading"),
        ("Availability summary", "availability-summary"),
        ("Availability charts", "daily-availability-charts"),
    ]


def _section_payload(payload: dict[str, Any], heading: str) -> dict[str, Any]:
    return next((item for item in payload["sections"] if item["heading"] == heading), {})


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
    st.title("Data quality")
    latest, payload = load_latest_report(output_dir)
    if latest is None:
        st.info("No data-quality report is available yet. Materialize the data_quality_dashboard asset in Dagster.")
        st.link_button("Open Dagster", "http://localhost:3000")
        return

    st.caption(f"Latest run: {latest.get('run_timestamp', 'unknown')} · Run ID: {latest.get('run_id', 'unknown')}")
    if payload is None:
        st.warning("This run predates the current Streamlit report snapshot, so an HTML export cannot be built.")
        return

    st.download_button(
        "Download report as HTML",
        data=build_data_quality_html(payload, latest),
        file_name="data_quality_report.html",
        mime="text/html",
        icon=":material/download:",
    )
    st.caption("Happy Hours Market · Data quality & availability")
    overview_tab, raw_tab, cleaning_tab, validation_tab, availability_tab = st.tabs(
        ["Overview", "Raw data", "Cleaning", "Validation", "Daily availability"]
    )
    views = [
        (overview_tab, "Overview", _render_overview),
        (raw_tab, "Raw data", _render_raw_view),
        (cleaning_tab, "Cleaning", _render_cleaning_view),
        (validation_tab, "Validation", _render_validation_view),
        (availability_tab, "Daily availability", _render_availability_view),
    ]
    for tab, name, renderer in views:
        with tab:
            _render_view_layout(_view_toc(payload, name), lambda renderer=renderer: renderer(payload))
    st.caption("Confidential. Contains private Happy Hours Market data, for the INFOH423 project only; do not share or republish.")