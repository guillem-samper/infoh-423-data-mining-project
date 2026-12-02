"""Data-quality dashboard asset (workstream 1).

Assembles one self-contained HTML report — raw-table quality profiles,
per-rule cleaning effects, and daily-availability visualizations — and writes
it to a per-run timestamped folder under ``data_quality_output_dir/runs/``
plus a stable copy at ``<data_quality_output_dir>/data_quality_dashboard.html``
(always the latest run).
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
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

_RAW_DATASETS = [
    "raw_customers",
    "raw_pickup_orders",
    "raw_product_reference",
    "raw_product_snapshots",
]
_CLEAN_DATASETS = [
    "clean_customers",
    "clean_pickup_orders",
    "clean_product_snapshots",
    "clean_product_reference",
]


@asset(group_name="data_quality")
def data_quality_dashboard(
    context: AssetExecutionContext,
    raw_customers: pd.DataFrame,
    raw_pickup_orders: pd.DataFrame,
    raw_product_reference: pd.DataFrame,
    raw_product_snapshots: pd.DataFrame,
    clean_customers: dict[str, Any],
    clean_pickup_orders: dict[str, Any],
    clean_product_snapshots: dict[str, Any],
    clean_product_reference: dict[str, Any],
    data_availability: pd.DataFrame,
    data_availability_branch: pd.DataFrame,
    data_quality_validation: pd.DataFrame,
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
        "clean_customers": clean_customers,
        "clean_pickup_orders": clean_pickup_orders,
        "clean_product_snapshots": clean_product_snapshots,
        "clean_product_reference": clean_product_reference,
    }
    clean_tables = {name: out["data"] for name, out in clean_assets.items()}

    now = datetime.now(timezone.utc)
    generated_at = now.isoformat(timespec="seconds")

    # --- Section 1: overview, raw vs clean -------------------------------
    overview: list[dict[str, Any]] = []
    for clean_name, clean_df in clean_tables.items():
        raw_name = clean_name.replace("clean_", "raw_", 1)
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
    overview_section = (
        "Effect of cleaning",
        "Clean rows per dataset vs its raw source, with how many rows cleaning removed.",
        [dq_report.kpi_cards_html(overview)],
    )

    # --- Post-cleaning quality profiles (computed from the clean tables) --
    issues_by_dataset: dict[str, dict[str, Any]] = {
        name: clean_assets[name]["issues"] for name in _CLEAN_DATASETS
    }
    clean_profiles: dict[str, dict[str, Any]] = {}
    after_items: list[Any] = []
    for name, df in clean_tables.items():
        key_cols = CLEAN_KEY_COLUMNS[name]
        profile = dq_report.profile_raw_table(df, key_cols)
        clean_profiles[name] = profile
        label = dq_report.pretty(name)
        residual_missing = sum(profile["missing_per_column"].values())
        residual_dups = profile["duplicate_key_rows"]
        if residual_missing or residual_dups:
            bits = []
            if residual_missing:
                bits.append(f"{residual_missing:,} missing values")
            if residual_dups:
                bits.append(f"{residual_dups:,} duplicate keys")
            status = f'<span class="status-watch">watch: {" + ".join(bits)}</span>'
        else:
            status = '<span class="status-ok">OK: no missing values, no duplicate keys</span>'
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
                residual_dups, f"duplicate rows on key ({', '.join(key_cols)})"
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
        "Computed from the cleaned tables themselves: residual missing values per column and duplicate keys remaining. Removing bad rows does not guarantee a clean result.",
        after_items,
    )

    # --- Section: interpretation for the operations team ------------------
    interp_section = (
        "What this means",
        "Plain-language summary of the cleaning impact per dataset.",
        [dq_report.interpretation_html(overview, clean_profiles, issues_by_dataset)],
    )

    # --- Section 2: raw table quality ------------------------------------
    raw_items: list[Any] = []
    for name, df in raw_tables.items():
        key_cols = RAW_KEY_COLUMNS[name]
        profile = dq_report.profile_raw_table(df, key_cols)
        context.log.info(
            "[%s] profile: %d rows, %d cols, %d duplicate-key rows",
            name,
            profile["rows"],
            profile["columns"],
            profile["duplicate_key_rows"],
        )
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
                f"duplicate rows on key ({', '.join(key_cols)})",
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
        "Raw table quality",
        "One panel per raw table: only the columns that actually have missing values are charted, plus the duplicate-row count on the business key.",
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
        "Cleaning rules applied",
        "Rows affected by each rule, colored by operation type — red: record excluded, amber: records merged, blue: record kept but corrected. Rule counts can overlap (one row can trigger several rules), so they are not additive.",
        clean_items,
    )

    # --- Section 4: daily availability -----------------------------------
    avail = data_availability
    avail_branch = data_availability_branch
    avail_items: list[Any] = [
        dq_report.availability_stats_html(avail, avail_branch),
        (
            "panel",
            "Product-day level (company-wide)",
            f"{len(avail):,} product-days",
            [dq_report.fig_status_counts(avail)],
        ),
        (
            "panel",
            "Branch level (operational)",
            f"{len(avail_branch):,} branch-days · {avail_branch['shop_branch'].nunique()} branches — what the product-day aggregate hides",
            [dq_report.fig_branch_status_counts(avail_branch)],
        ),
        dq_report.fig_status_share_over_time(avail),
        dq_report.fig_observation_volume(avail),
        dq_report.fig_stock_flow_over_time(avail),
        dq_report.fig_sellthrough_by_category(avail),
        dq_report.fig_no_stock_hotspots(avail),
        dq_report.fig_discount_distribution(avail),
        dq_report.fig_discount_by_category(avail),
    ]
    avail_section = (
        "Daily availability",
        "Reconstructed from the cleaned snapshots (branch-level table saved as daily_availability_branch.parquet): "
        "what was on the app each day, so weak demand can be told apart from missing stock. "
        "Only observed product-days appear — see the coverage note at the top of this section.",
        avail_items,
    )

    n_failed = int((~data_quality_validation["passed"]).sum())
    validation_section = (
        "Validation after cleaning",
        "Independent checks on the cleaned tables (separate code from the cleaning rules): every check must pass with zero failing rows.",
        [dq_report.validation_section_html(data_quality_validation)],
    )

    html_doc = dq_report.assemble_html(
        "Data Quality & Daily Availability Report",
        generated_at,
        [
            overview_section,
            interp_section,
            raw_section,
            after_section,
            clean_section,
            validation_section,
            avail_section,
        ],
    )

    # --- Write outputs: per-run folder + stable latest copy ---------------
    base = settings.paths.data_quality_output_dir
    run_dir = base / "runs" / f"{now:%Y-%m-%d_%H-%M-%S}_{context.run_id[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_html_path = run_dir / "data_quality_dashboard.html"
    run_html_path.write_text(html_doc, encoding="utf-8")
    stable_path = base / "data_quality_dashboard.html"
    stable_path.write_text(html_doc, encoding="utf-8")

    run_info = {
        "run_id": context.run_id,
        "run_timestamp": generated_at,
        "dashboard": str(run_html_path),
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
