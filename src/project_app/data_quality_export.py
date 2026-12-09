"""Build a standalone HTML export of the native Streamlit data-quality page."""

import html
import json
import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from dagster_data_mining.defs.data_quality import report as dq_report
from dagster_data_mining.defs.data_quality.data_quality import CATEGORY_LABELS, category_totals
from project_app.theme import CREAM, INK, INK_SOFT, LINE, MUTED, YELLOW, apply_plotly_theme


_VIEWS = ["Overview", "Raw data", "Cleaning", "Validation", "Daily availability"]


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-") or "section"


def _table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return '<p class="empty">No rows to display.</p>'
    return frame.to_html(index=False, border=0, classes="data-table", escape=True, na_rep="")


def _section(payload: dict[str, Any], heading: str) -> dict[str, Any]:
    return next((section for section in payload["sections"] if section["heading"] == heading), {})


def _findings_html(groups: list[dict[str, Any]]) -> tuple[str, list[str]]:
    parts = []
    toc = []
    for group in groups:
        anchor = f"overview-{_slug(group['heading'])}"
        toc.append((group["heading"], anchor))
        findings = "".join(f"<li><strong>{_escape(card['title'])}</strong></li>" for card in group["cards"])
        details = "".join(
            f"<h4>{_escape(card['title'])}</h4><p>{_escape(card['body'])}</p>"
            for card in group["cards"]
        )
        parts.append(
            f'<section class="content-section" id="{anchor}">'
            f"<h3>{_escape(group['heading'])}</h3><ul>{findings}</ul>"
            f'<details><summary>Read {_escape(group["heading"].lower())} finding details</summary>{details}</details>'
            "</section>"
        )
    return "".join(parts), [anchor for _, anchor in toc]


def _charts_html(sections: list[tuple[dict[str, Any], str]], label: str) -> str:
    charts = [(section, heading) for section, heading in sections if section.get("charts")]
    if not charts:
        return ""
    parts = [f'<details class="charts"><summary>{_escape(label)}</summary>']
    plotly_inlined = False
    for section, heading in charts:
        if heading:
            parts.append(f"<h3>{_escape(heading)}</h3>")
        previous_panel = None
        for chart in section.get("charts", []):
            panel = chart.get("panel")
            if panel and panel != previous_panel:
                parts.append(f"<h4>{_escape(panel)}</h4>")
                if chart.get("description"):
                    parts.append(f'<p class="muted">{_escape(chart["description"])}</p>')
                previous_panel = panel
            if chart.get("title"):
                parts.append(f"<h5>{_escape(chart['title'])}</h5>")
            if chart.get("subtitle"):
                parts.append(f'<p class="muted">{_escape(chart["subtitle"])}</p>')
            figure = go.Figure(json.loads(chart["figure_json"]))
            figure.update_layout(template=dq_report._PLOTLY_TEMPLATE, title=None)
            apply_plotly_theme(figure)
            parts.append(
                figure.to_html(
                    full_html=False,
                    include_plotlyjs=not plotly_inlined,
                    config={"displayModeBar": False, "responsive": True},
                )
            )
            plotly_inlined = True
    parts.append("</details>")
    return "".join(parts)


def _profiles_html(profiles: dict[str, dict[str, Any]], prefix: str) -> tuple[str, list[tuple[str, str]]]:
    summary = []
    missing_rows = []
    for dataset, profile in profiles.items():
        missing_per_column = profile["missing_per_column"]
        summary.append(
            {
                "Dataset": dq_report.pretty(dataset),
                "Rows": profile["rows"],
                "Columns": profile["columns"],
                "Duplicate business keys": profile["duplicate_key_rows"],
                "Missing values": sum(missing_per_column.values()),
            }
        )
        present = [(name, count) for name, count in missing_per_column.items() if count]
        if present:
            missing_rows.extend(
                {"Dataset": dq_report.pretty(dataset), "Column": name, "Missing rows": count}
                for name, count in present
            )
        else:
            missing_rows.append(
                {"Dataset": dq_report.pretty(dataset), "Column": "No missing values", "Missing rows": 0}
            )
    profile_id = f"{prefix}-dataset-profile"
    missing_id = f"{prefix}-missing-values-by-column"
    content = (
        f'<section class="content-section" id="{profile_id}"><h3>Dataset profile</h3>'
        f"{_table(pd.DataFrame(summary))}</section>"
        f'<section class="content-section" id="{missing_id}"><h3>Missing values by column</h3>'
        f"{_table(pd.DataFrame(missing_rows))}</section>"
    )
    return content, [("Dataset profile", profile_id), ("Missing values by column", missing_id)]


def _overview_html(payload: dict[str, Any]) -> tuple[str, list[tuple[str, str]]]:
    content = []
    toc = [("Overview", "overview-heading")]
    content.append(f'<h2 id="overview-heading">Overview</h2>')
    hero = pd.DataFrame([{"Measure": item["label"], "Value": item["value"]} for item in payload.get("hero", [])])
    content.append(_table(hero))
    findings, finding_toc = _findings_html(payload.get("findings", []))
    content.append(findings)
    toc.extend((group["heading"], f"overview-{_slug(group['heading'])}") for group in payload.get("findings", []))

    cleaning = _section(payload, "Cleaning impact")
    charts_id = "overview-cleaning-impact-charts"
    charts = _charts_html([(cleaning, "")], "Cleaning impact charts")
    if charts:
        content.append(f'<section class="content-section" id="{charts_id}">{charts}</section>')
        toc.append(("Cleaning impact charts", charts_id))

    issues_by_dataset = payload["issues_by_dataset"]
    clean_profiles = payload["clean_profiles"]
    summary = []
    for row in payload["overview"]:
        dataset = row["dataset"]
        operations = dq_report._ops_counts(issues_by_dataset.get(dataset, {}))
        top_rule = max(operations, key=operations.get) if operations else None
        profile = clean_profiles.get(dataset, {})
        missing = sum(profile.get("missing_per_column", {}).values())
        duplicates = profile.get("duplicate_key_rows", 0)
        summary.append(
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
    summary_id = "overview-summary-by-dataset"
    content.append(f'<section class="content-section" id="{summary_id}"><h3>Summary by dataset</h3>{_table(pd.DataFrame(summary))}</section>')
    toc.append(("Summary by dataset", summary_id))

    effect_id = "overview-effect-on-results"
    content.append(f'<section class="content-section" id="{effect_id}"><h3>Effect on results</h3>{_table(pd.DataFrame(payload["effect"]))}</section>')
    toc.append(("Effect on results", effect_id))
    return "".join(content), toc


def _cleaning_html(payload: dict[str, Any]) -> tuple[str, list[tuple[str, str]]]:
    content = ['<h2 id="cleaning-heading">Cleaning</h2>']
    toc = [("Cleaning", "cleaning-heading")]
    totals_rows = []
    rules_rows = []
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
        rules_rows.extend(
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
    totals_id = "cleaning-operation-totals"
    rules_id = "cleaning-rules"
    content.append(f'<section class="content-section" id="{totals_id}"><h3>Operation totals by dataset</h3>{_table(pd.DataFrame(totals_rows))}</section>')
    content.append(f'<section class="content-section" id="{rules_id}"><h3>Cleaning rules</h3>{_table(pd.DataFrame(rules_rows))}</section>')
    toc.extend([("Operation totals by dataset", totals_id), ("Cleaning rules", rules_id)])
    profile_html, profile_toc = _profiles_html(payload["clean_profiles"], "clean-profile")
    content.append(f'<h3 id="quality-after-cleaning">Quality after cleaning</h3>{profile_html}')
    toc.append(("Quality after cleaning", "quality-after-cleaning"))
    toc.extend(profile_toc)
    charts_id = "cleaning-charts"
    charts = _charts_html(
        [
            (_section(payload, "Cleaning rules"), "Cleaning rule charts"),
            (_section(payload, "Quality after cleaning"), "Post-cleaning charts"),
        ],
        "Cleaning charts",
    )
    if charts:
        content.append(f'<section class="content-section" id="{charts_id}">{charts}</section>')
        toc.append(("Cleaning charts", charts_id))
    return "".join(content), toc


def _validation_html(payload: dict[str, Any]) -> tuple[str, list[tuple[str, str]]]:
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
    checks_id = "validation-checks-by-dataset"
    content = [
        '<h2 id="validation-heading">Validation</h2>',
        f'<section class="content-section" id="{checks_id}"><h3>Checks by dataset</h3>{_table(pd.DataFrame(summary))}</section>',
    ]
    toc = [("Validation", "validation-heading"), ("Checks by dataset", checks_id)]
    if not validation.empty:
        validation = validation.rename(
            columns={"dataset": "Dataset", "check": "Check", "failing_rows": "Failing rows", "passed": "Passed"}
        )
        validation["Dataset"] = validation["Dataset"].map(dq_report.pretty)
        details_id = "validation-check-details"
        content.append(f'<section class="content-section" id="{details_id}"><h3>Check details</h3>{_table(validation)}</section>')
        toc.append(("Check details", details_id))
    return "".join(content), toc


def _availability_html(payload: dict[str, Any]) -> tuple[str, list[tuple[str, str]]]:
    availability = payload["availability"]
    metrics = [
        ("Observed product-days", f"{availability['product_days']:,}"),
        ("Period covered", f"{availability['date_min']} to {availability['date_max']}"),
        ("Distinct products (EANs)", f"{availability['products']:,}"),
        ("Shop branches", f"{availability['branches']:,}"),
        ("Product-days with unknown stock", f"{availability['unknown_stock_product_days']:,}"),
        ("Unbalanced product-days", f"{availability['unbalanced_product_days']:,}"),
    ]
    summary_id = "availability-summary"
    charts_id = "daily-availability-charts"
    content = [
        '<h2 id="daily-availability-heading">Daily availability</h2>',
        f'<section class="content-section" id="{summary_id}"><h3>Availability summary</h3>{_table(pd.DataFrame([{"Measure": label, "Value": value} for label, value in metrics]))}{payload["availability_note_html"]}</section>',
    ]
    charts = _charts_html([(_section(payload, "Daily availability"), "")], "Availability charts")
    if charts:
        content.append(f'<section class="content-section" id="{charts_id}">{charts}</section>')
    return "".join(content), [
        ("Daily availability", "daily-availability-heading"),
        ("Availability summary", summary_id),
        ("Availability charts", charts_id),
    ]


def _view(title: str, view_id: str, content: str, toc: list[tuple[str, str]]) -> str:
    links = "".join(
        f'<a href="#{_escape(anchor)}">{_escape(label)}</a>' for label, anchor in toc
    )
    return (
        f'<section class="view" id="{view_id}"><div class="view-layout">'
        f'<nav class="view-toc" aria-label="{_escape(title)} contents"><h2>On this view</h2>{links}</nav>'
        f'<div class="view-content">{content}</div>'
        "</div></section>"
    )


def build_data_quality_html(payload: dict[str, Any], latest: dict[str, Any]) -> str:
    """Export all current Streamlit data-quality views as a standalone HTML page."""
    overview, overview_toc = _overview_html(payload)
    raw_profiles, raw_profile_toc = _profiles_html(payload["raw_profiles"], "raw-profile")
    raw_charts = _charts_html([(_section(payload, "Raw data quality"), "")], "Raw data quality charts")
    raw_id = "raw-data-quality-charts"
    raw_content = f'<h2 id="raw-data-heading">Raw data</h2>{raw_profiles}'
    raw_toc = [("Raw data", "raw-data-heading"), *raw_profile_toc]
    if raw_charts:
        raw_content += f'<section class="content-section" id="{raw_id}">{raw_charts}</section>'
        raw_toc.append(("Raw data quality charts", raw_id))

    cleaning, cleaning_toc = _cleaning_html(payload)
    validation, validation_toc = _validation_html(payload)
    availability, availability_toc = _availability_html(payload)
    views = [
        ("Overview", "view-overview", overview, overview_toc),
        ("Raw data", "view-raw-data", raw_content, raw_toc),
        ("Cleaning", "view-cleaning", cleaning, cleaning_toc),
        ("Validation", "view-validation", validation, validation_toc),
        ("Daily availability", "view-daily-availability", availability, availability_toc),
    ]
    tabs = "".join(
        f'<a href="#{view_id}">{_escape(title)}</a>' for title, view_id, _, _ in views
    )
    run_stamp = latest.get("run_timestamp", "unknown")
    run_id = latest.get("run_id", "unknown")
    body = "".join(_view(title, view_id, content, toc) for title, view_id, content, toc in views)
    css = f"""
      :root {{ color-scheme: light; --ink:{INK}; --soft:{INK_SOFT}; --paper:{CREAM}; --line:{LINE}; --muted:{MUTED}; --yellow:{YELLOW}; }}
      * {{ box-sizing:border-box; }}
      body {{ margin:0; background:var(--paper); color:var(--ink); font:15px 'Segoe UI','Trebuchet MS',sans-serif; line-height:1.55; }}
      header {{ padding:28px 36px 20px; border-bottom:1px solid var(--line); background:#fff; }}
      header h1 {{ margin:0 0 6px; font-size:28px; }}
      header p {{ margin:0; color:var(--muted); font-size:13px; }}
      main {{ max-width:1480px; margin:0 auto; padding:0 32px 48px; }}
      .top-tabs {{ display:flex; gap:4px; padding:14px 0; border-bottom:1px solid var(--line); overflow-x:auto; }}
      .top-tabs a {{ flex:0 0 auto; padding:8px 13px; border-radius:5px; color:var(--soft); text-decoration:none; font-weight:700; }}
      .top-tabs a:hover {{ background:#f0e8d2; color:var(--ink); }}
      .view {{ padding:22px 0 34px; border-bottom:1px solid var(--line); scroll-margin-top:16px; }}
      .view-layout {{ display:grid; grid-template-columns:190px minmax(0,1fr); gap:28px; align-items:start; }}
      .view-toc {{ align-self:start; }}
      .view-toc h2 {{ margin:0 0 10px; font-size:14px; }}
      .view-toc a {{ display:block; padding:5px 0; color:var(--soft); text-decoration:none; font-size:13px; }}
      .view-toc a:hover {{ color:var(--ink); text-decoration:underline; }}
      .view-content {{ min-width:0; }}
      h2 {{ margin:0 0 12px; font-size:23px; scroll-margin-top:16px; }}
      h3 {{ margin:22px 0 10px; font-size:18px; scroll-margin-top:16px; }}
      h4 {{ margin:20px 0 8px; font-size:16px; scroll-margin-top:16px; }}
      h5 {{ margin:16px 0 8px; font-size:14px; scroll-margin-top:16px; }}
      p {{ margin:7px 0 12px; }}
      .muted, .empty {{ color:var(--muted); }}
      .content-section {{ margin:18px 0; scroll-margin-top:16px; }}
      .data-table {{ width:100%; border-collapse:collapse; background:#fff; font-size:13px; }}
      .data-table th, .data-table td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
      .data-table th {{ background:#f4f0e6; font-weight:700; }}
      details {{ margin:12px 0; border:1px solid var(--line); border-radius:5px; background:#fff; }}
      details summary {{ padding:9px 12px; cursor:pointer; font-weight:700; }}
      details[open] > :not(summary) {{ margin-left:12px; margin-right:12px; }}
      details.charts {{ padding-bottom:12px; }}
      .chart {{ min-width:0; }}
      .footer {{ margin-top:28px; padding-top:14px; border-top:1px solid var(--line); color:var(--muted); font-size:12px; }}
      @media(max-width:850px) {{ main {{ padding:0 16px 32px; }} .view-layout {{ grid-template-columns:1fr; gap:12px; }} .view-toc {{ border-bottom:1px solid var(--line); padding-bottom:10px; }} .view-toc a {{ display:inline-block; margin-right:12px; }} header {{ padding:22px 16px; }} }}
    """
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Data quality report</title>'
        f"<style>{css}</style></head><body>"
        '<header><h1>Data quality</h1>'
        f"<p>Happy Hours Market · Latest run { _escape(run_stamp) } · Run ID { _escape(run_id) }</p></header>"
        f'<main><nav class="top-tabs" aria-label="Report views">{tabs}</nav>{body}'
        '<p class="footer">Confidential. Contains private Happy Hours Market data, for the INFOH423 project only; do not share or republish.</p>'
        "</main></body></html>"
    )