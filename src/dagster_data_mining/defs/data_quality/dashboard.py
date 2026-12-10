"""Data-quality dashboard asset (workstream 1).

Assembles one self-contained HTML report in a green/grey Happy Hours Market
look: header KPIs, auto-generated key findings, cleaning impact, raw and
cleaned quality profiles, validation results and daily-availability
visualizations. It writes
the HTML export and a native-Streamlit JSON snapshot to a per-run timestamped
folder under ``data_quality_output_dir/runs/``, plus a stable copy at
``<data_quality_output_dir>/data_quality_dashboard.html`` (always the latest
standalone HTML export).
"""

import json
import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from dagster import AssetExecutionContext, Output, asset

from dagster_data_mining.defs.data_quality import report as dq_report
from dagster_data_mining.defs.data_quality.data_quality import (
    CLEAN_KEY_COLUMNS,
    RAW_KEY_COLUMNS,
)
from dagster_data_mining.defs.data_quality.streamlit_report import serialize_sections
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

_RAW_DATASETS = [
    "raw_customers",
    "raw_pickup_orders",
    "raw_product_reference",
    "raw_product_snapshots",
]
_CLEAN_DATASETS = [
    "prep_customers",
    "prep_pickup_orders",
    "prep_product_snapshots",
    "prep_product_reference",
]


@asset(name="report_dashboard", group_name="data_quality")
def data_quality_dashboard(
    context: AssetExecutionContext,
    raw_customers: pd.DataFrame,
    raw_pickup_orders: pd.DataFrame,
    raw_product_reference: pd.DataFrame,
    raw_product_snapshots: pd.DataFrame,
    prep_customers: dict[str, Any],
    prep_pickup_orders: dict[str, Any],
    prep_product_snapshots: dict[str, Any],
    prep_product_reference: dict[str, Any],
    report_availability: pd.DataFrame,
    report_availability_branch: pd.DataFrame,
    report_data_quality_validation: pd.DataFrame,
) -> Output[dict[str, Any]]:
    """Build the HTML data-quality report (raw quality, cleaning effect, availability).

    The clean_* assets return {"data", "issues"} dicts; the per-rule issue
    counts are consumed as explicit Dagster outputs (no sidecar files), and
    Plotly charts are rendered into a single self-contained HTML file.
    """
    raw_tables = {
        "raw_customers": raw_customers,
        "raw_pickup_orders": raw_pickup_orders,
        "raw_product_reference": raw_product_reference,
        "raw_product_snapshots": raw_product_snapshots,
    }
    clean_assets = {
        "prep_customers": prep_customers,
        "prep_pickup_orders": prep_pickup_orders,
        "prep_product_snapshots": prep_product_snapshots,
        "prep_product_reference": prep_product_reference,
    }
    clean_tables = {name: out["data"] for name, out in clean_assets.items()}

    now = datetime.now(timezone.utc)
    generated_at = now.isoformat(timespec="seconds")

    # --- Profiles (computed once, reused by the overview and the panels) ---
    raw_profiles: dict[str, dict[str, Any]] = {}
    for name, df in raw_tables.items():
        raw_profiles[name] = dq_report.profile_raw_table(df, RAW_KEY_COLUMNS[name])
        context.log.info(
            "[%s] profile: %d rows, %d cols, %d duplicate-key rows",
            name,
            raw_profiles[name]["rows"],
            raw_profiles[name]["columns"],
            raw_profiles[name]["duplicate_key_rows"],
        )

    # --- Section 1: overview, raw vs clean -------------------------------
    overview: list[dict[str, Any]] = []
    for clean_name, clean_df in clean_tables.items():
        raw_name = clean_name.replace("prep_", "raw_", 1)
        raw_df = raw_tables.get(raw_name)
        before = int(len(raw_df)) if raw_df is not None else int(len(clean_df))
        after = int(len(clean_df))
        overview.append(
            {
                "dataset": clean_name,
                "rows_before": before,
                "rows_after": after,
                "rows_removed": before - after,
                "pct_removed": round(100.0 * (before - after) / before, 4)
                if before
                else 0.0,
            }
        )

    # Post-cleaning profiles are needed by the overview chart below.
    issues_by_dataset: dict[str, dict[str, Any]] = {
        name: clean_assets[name]["issues"] for name in _CLEAN_DATASETS
    }
    clean_profiles: dict[str, dict[str, Any]] = {
        name: dq_report.profile_raw_table(df, CLEAN_KEY_COLUMNS[name])
        for name, df in clean_tables.items()
    }

    overview_section = (
        "Cleaning impact",
        "How many rows each table lost during cleaning, and how much missing data is left afterwards.",
        [
            dq_report.kpi_cards_html(overview),
            (
                "panel",
                "Rows dropped",
                "Share of each raw table removed by the cleaning rules",
                [dq_report.fig_rows_removed(overview)],
            ),
            (
                "panel",
                "Missing data",
                "Share of all cells that are empty, before and after cleaning",
                [dq_report.fig_missing_before_after(raw_profiles, clean_profiles)],
            ),
        ],
    )

    # --- Hero strip (page header) ------------------------------------------
    total_raw = sum(r["rows_before"] for r in overview)
    total_clean = sum(r["rows_after"] for r in overview)
    total_pct = 100.0 * (total_raw - total_clean) / total_raw if total_raw else 0.0
    n_checks = int(len(report_data_quality_validation))
    n_failed = int((~report_data_quality_validation["passed"]).sum())
    hero_items = [
            (f"{total_raw:,}", "raw rows received (4 tables)", ""),
            (
                f"{total_clean:,}",
                f"clean rows retained ({total_pct:.1f}% dropped)",
                "",
            ),
            (
                f"{n_checks - n_failed}/{n_checks}",
                f"validation checks passed ({n_failed} failed)"
                if n_failed
                else "validation checks passed",
                "ok" if n_failed == 0 else "watch",
            ),
            (
                f"{report_availability['ean_code'].nunique():,}",
                "products in the daily availability table",
                "",
            ),
            (
                f"{report_availability['snapshot_date'].min().date()} → "
                f"{report_availability['snapshot_date'].max().date()}",
                "period covered",
                "",
            ),
        ]
    hero = dq_report.hero_html(hero_items)

    # --- Post-cleaning quality profiles (computed from the clean tables) --
    after_items: list[Any] = []
    for name, df in clean_tables.items():
        key_cols = CLEAN_KEY_COLUMNS[name]
        profile = clean_profiles[name]
        label = dq_report.pretty(name)
        residual_missing = sum(profile["missing_per_column"].values())
        residual_dups = profile["duplicate_key_rows"]
        if residual_missing or residual_dups:
            bits = []
            if residual_missing:
                bits.append(f"{residual_missing:,} missing values")
            if residual_dups:
                bits.append(f"{residual_dups:,} duplicate keys")
            status = f'<span class="status-watch">Review: {" + ".join(bits)}</span>'
        else:
            status = '<span class="status-ok">Clean: no missing values, no duplicate keys</span>'
        missing_fig = dq_report.fig_missing_per_column(
            df, title="Columns with missing values (after cleaning)"
        )
        content: list[Any] = []
        if missing_fig is not None:
            content.append(missing_fig)
        else:
            content.append('<p class="ok">No missing values in any column.</p>')
        content.append(
            dq_report.stat_html(
                residual_dups, f"duplicate records on key ({', '.join(key_cols)})"
            )
        )
        content.append(f'<div class="meta">{status}</div>')
        after_items.append(
            (
                "panel",
                label,
                f"{profile['rows']:,} rows · {profile['columns']} columns",
                content,
            )
        )
    after_section = (
        "Quality after cleaning",
        "Measured on the cleaned tables themselves: remaining missing values and duplicate keys. Dropping rows does not by itself guarantee a clean result.",
        after_items,
    )

    # --- Section: interpretation for the operations team ------------------
    interp_section = (
        "Summary by dataset",
        "Rows dropped, the most frequent cleaning rule and the state of each table afterwards.",
        [dq_report.interpretation_html(overview, clean_profiles, issues_by_dataset)],
    )

    effect = dq_report.cleaning_effect_table(raw_tables, clean_tables)
    effect_section = (
        "Effect on results",
        "The same business figures computed before and after cleaning. A large change means "
        "analyses run on raw data would have reached different numbers.",
        [dq_report.cleaning_effect_html(effect)],
    )

    # --- Section 2: raw table quality ------------------------------------
    raw_items: list[Any] = []
    for name, df in raw_tables.items():
        key_cols = RAW_KEY_COLUMNS[name]
        profile = raw_profiles[name]
        label = dq_report.pretty(name)
        missing_fig = dq_report.fig_missing_per_column(df)
        panel_content: list[Any] = []
        if missing_fig is not None:
            panel_content.append(missing_fig)
        else:
            panel_content.append('<p class="ok">No missing values in any column.</p>')
        panel_content.append(
            dq_report.stat_html(
                profile["duplicate_key_rows"],
                f"duplicate records on key ({', '.join(key_cols)})",
            )
        )
        raw_items.append(
            (
                "panel",
                label,
                f"{profile['rows']:,} rows · {profile['columns']} columns",
                panel_content,
            )
        )
    raw_section = (
        "Raw data quality",
        "Missing values and duplicate records in each source table before cleaning. Only columns that contain missing values are charted.",
        raw_items,
    )

    # --- Cleaning rules, colored by operation type ------------------------
    clean_items: list[Any] = []
    for name in _CLEAN_DATASETS:
        issues = issues_by_dataset[name]
        fig = dq_report.fig_cleaning_rules(issues)
        content: list[Any] = []
        if fig is not None:
            content.append(fig)
        content.append(dq_report.category_chips_html(issues))
        info_note = dq_report.info_notes_html(issues)
        if info_note:
            content.append(info_note)
        if fig is None:
            content.append(
                '<p class="ok">No rows removed, aggregated, or corrected.</p>'
            )
        clean_items.append(("panel", dq_report.pretty(name), "", content))
    clean_section = (
        "Cleaning rules",
        "Rows touched by each rule, coloured by what the rule does: red = row dropped, grey = duplicates merged, green = value corrected. A row can trigger several rules, so counts overlap and should not be added together.",
        clean_items,
    )

    # --- Section 4: daily availability -----------------------------------
    avail = report_availability
    avail_branch = report_availability_branch
    avail_items: list[Any] = [
        dq_report.availability_stats_html(avail, avail_branch),
        (
            "panel",
            "All branches combined",
            f"{len(avail):,} product-days",
            [dq_report.fig_status_counts(avail)],
        ),
        (
            "panel",
            "Branch level",
            f"{len(avail_branch):,} branch-days across {avail_branch['shop_branch'].nunique()} branches; shows what the combined view hides",
            [dq_report.fig_branch_status_counts(avail_branch)],
        ),
        dq_report.fig_demand_vs_stock(avail_branch),
        dq_report.fig_branch_unavailability(avail_branch),
        dq_report.fig_status_share_over_time(avail),
        dq_report.fig_observation_volume(avail),
        dq_report.fig_status_by_weekday(avail),
        dq_report.fig_stock_flow_over_time(avail),
        dq_report.fig_sellthrough_by_category(avail),
        dq_report.fig_no_stock_hotspots(avail),
        dq_report.fig_discount_distribution(avail),
        dq_report.fig_discount_by_category(avail),
    ]
    avail_section = (
        "Daily availability",
        "Rebuilt from the cleaned snapshots (branch-level table: daily_availability_branch.parquet) to show what was "
        "on the app each day, so weak demand can be told apart from missing stock. "
        "Only observed product-days appear; see the reading note below.",
        avail_items,
    )

    validation_section = (
        "Validation checks",
        "Independent checks on the cleaned tables, coded separately from the cleaning rules. Every check should return zero failing rows.",
        [dq_report.validation_section_html(report_data_quality_validation)],
    )

    findings_html = dq_report.key_findings_html(
        overview,
        clean_profiles,
        issues_by_dataset,
        report_data_quality_validation,
        avail,
        avail_branch,
    )
    findings_section = (
        "Key findings",
        "Computed from this run's data, so the text updates with every pipeline run. "
        "Green = healthy, grey = context, amber = review, red = action needed.",
        [findings_html],
    )

    sections = [
        findings_section,
        overview_section,
        effect_section,
        interp_section,
        raw_section,
        clean_section,
        after_section,
        validation_section,
        avail_section,
    ]
    streamlit_payload = {
        "title": "Data Quality & Availability Report",
        "generated_at": generated_at,
        "run_id": context.run_id,
        "hero": [{"value": value, "label": label, "tone": tone} for value, label, tone in hero_items],
        "overview": overview,
        "raw_profiles": raw_profiles,
        "clean_profiles": clean_profiles,
        "issues_by_dataset": issues_by_dataset,
        "findings": dq_report.key_findings_data(
            overview,
            clean_profiles,
            issues_by_dataset,
            report_data_quality_validation,
            avail,
            avail_branch,
        ),
        "effect": json.loads(effect.where(pd.notna(effect), None).to_json(orient="records")),
        "validation": json.loads(report_data_quality_validation.to_json(orient="records")),
        "availability": {
            "product_days": len(avail),
            "branch_days": len(avail_branch),
            "products": int(avail["ean_code"].nunique()),
            "branches": int(avail_branch["shop_branch"].nunique()),
            "date_min": str(avail["snapshot_date"].min().date()),
            "date_max": str(avail["snapshot_date"].max().date()),
            "unknown_stock_product_days": int(avail["stock_data_incomplete"].sum()),
            "unbalanced_product_days": int(avail["stock_unbalanced"].sum()),
        },
        "availability_note_html": dq_report.availability_note_html(),
        "sections": serialize_sections(sections),
    }
    html_doc = dq_report.assemble_html(
        "Data Quality & Availability Report", generated_at, sections, hero=hero
    )

    # --- Write outputs: per-run folder + stable latest copy ---------------
    base = settings.paths.data_quality_output_dir
    run_dir = base / "runs" / f"{now:%Y-%m-%d_%H-%M-%S}_{context.run_id[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_html_path = run_dir / "data_quality_dashboard.html"
    run_html_path.write_text(html_doc, encoding="utf-8")
    streamlit_path = run_dir / "streamlit_report.json"
    with streamlit_path.open("w", encoding="utf-8") as f:
        json.dump(streamlit_payload, f, indent=2, ensure_ascii=False)
    stable_path = base / "data_quality_dashboard.html"
    stable_path.write_text(html_doc, encoding="utf-8")

    effect.to_csv(run_dir / "cleaning_effect.csv", index=False)

    run_info = {
        "run_id": context.run_id,
        "run_timestamp": generated_at,
        "dashboard": str(run_html_path),
        "streamlit_report": str(streamlit_path),
        "datasets": overview,
        "issues": issues_by_dataset,
    }
    with (run_dir / "_run_info.json").open("w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, default=str)
    with (base / "latest_run.json").open("w", encoding="utf-8") as f:
        json.dump({**run_info, "output_dir": str(run_dir)}, f, indent=2, default=str)

    size_mb = run_html_path.stat().st_size / 1e6
    context.log.info(
        "Data-quality dashboard -> %s (%.1f MB) and %s",
        run_html_path,
        size_mb,
        stable_path,
    )
    return Output(
        value={
            "dashboard_html": str(run_html_path),
            "run_dir": str(run_dir),
            "overview": overview,
        },
        metadata={
            "dashboard_file": str(run_html_path),
            "latest_copy": str(stable_path),
            "run_dir": str(run_dir),
            "size_mb": round(size_mb, 2),
            "validation_checks_failed": n_failed,
            **{r["dataset"]: r["rows_removed"] for r in overview},
        },
    )
