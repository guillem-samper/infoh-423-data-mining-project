"""HTML data-quality dashboard builders for workstream 1.

Pure functions: they take the raw/clean DataFrames plus the per-rule issue
counts recorded by the ``clean_*`` assets and return Plotly figures / HTML
fragments. The ``data_quality_dashboard`` asset assembles them into one
self-contained HTML file (plotly.js is inlined in the first figure, so the
file also works offline).

Page design (Happy Hours Market look): charcoal header with a yellow accent
and a hero KPI strip, warm off-white page, rounded white cards, yellow pill
navigation with scroll-spy. Chart titles are rendered as HTML card headings
(so they wrap on narrow screens) instead of inside the Plotly canvas.
"""

from __future__ import annotations

import html
import logging
import re
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dagster_data_mining.defs.data_quality.data_quality import (
    AVAILABILITY_STATUS_ORDER,
    category_totals,
    rule_category,
    rule_label,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Theme — Happy Hours Market: yellow, warm grey, charcoal, white.
# Approximated from the brand's logo variants ("jaune / gris chaud / noir");
# tweak the hex values here (and the CSS variables below) to match exactly.
# ---------------------------------------------------------------------------

GREEN_DARK = "#2E2E2A"
GREEN = "#2F7D52"
GREEN_MID = GREEN
GREEN_SOFT = "#F4F0E6"
CHARCOAL = "#2E2E2A"
WARM_GREY = "#8C8A82"
WARM_GREY_LIGHT = "#ECE8DC"
INK = "#2E2E2A"
MUTED = "#6B6963"
LINE = "#E5E2D9"
AMBER = "#A98F00"
RED = "#B44B30"
ACCENT = "#FFDE14"

STATUS_COLORS = {
    "Sales with Stock Remaining": GREEN,
    "No Sales / Stock Remaining": AMBER,
    "Sold Out (Censored Demand)": RED,
    "No Sales / Stock Unaccounted": WARM_GREY,
    "No Stock": WARM_GREY,
    "Unknown Stock": WARM_GREY_LIGHT,
}

# Reader-friendly names for the availability statuses (keys stay canonical).
STATUS_DISPLAY = {
    "Sales with Stock Remaining": "Sold, stock left",
    "No Sales / Stock Remaining": "Not sold, stock left",
    "Sold Out (Censored Demand)": "Sold out (demand censored)",
    "No Sales / Stock Unaccounted": "Not sold, none left (unexplained)",
    "No Stock": "Zero starting stock",
    "Unknown Stock": "Stock unknown",
}
STATUS_COLORS_DISPLAY = {STATUS_DISPLAY[k]: v for k, v in STATUS_COLORS.items()}

# Operation colours: red = dropped, grey = merged, green = corrected.
CATEGORY_COLORS = {
    "removed": RED,
    "aggregated": WARM_GREY,
    "corrected": GREEN,
    "info": WARM_GREY_LIGHT,
}

# Clearer wording for the cleaning rules (falls back to data_quality.rule_label).
_RULE_TEXT = {
    "duplicate_lines_removed": "Duplicate order lines dropped",
    "duplicate_ean_removed": "Duplicate product codes dropped",
    "duplicate_keys_aggregated": "Duplicate records merged into one",
    "far_future_expiry_capped": "Implausible expiry dates capped",
    "quantity_capped": "Extreme quantities capped",
    "expired_dlc_removed": "Sold after use-by date (DLC), dropped",
    "expired_ddm_removed": "Sold beyond best-before grace (DDM), dropped",
    "bad_price_removed": "Invalid price, dropped",
    "missing_price_removed": "Missing price, dropped",
    "nonpositive_price_removed": "Zero or negative price, dropped",
    "nonpositive_qty_removed": "Zero or negative quantity, dropped",
    "nonpositive_quantity_removed": "Zero or negative quantity, dropped",
    "invalid_date_removed": "Invalid order date, dropped",
    "unknown_date_type_removed": "Missing or unknown expiry type, dropped",
    "missing_expiry_date_removed": "Missing expiry date, dropped",
    "missing_pickup_date_removed": "Missing pickup date, dropped",
    "pickup_before_order_removed": "Pickup before order date, dropped",
    "sold_capped_at_start": "Units sold capped at starting stock",
    "end_capped_at_start": "End stock capped at starting stock",
    "negative_start_stock_corrected": "Negative starting stock corrected",
    "category_changed_from_snapshot": "Category updated from snapshot data",
    "category_variants_merged": "Category spelling variants unified",
    "concept_variants_merged": "Concept spelling variants unified",
    "bio_imputed_true": "Organic flag inferred from product name",
    "unit_quantity_outliers_capped": "Unit-quantity outliers capped",
    "dup_conflict_expiry_date": "Duplicate groups with conflicting expiry dates",
    "dup_conflict_date_type": "Duplicate groups with conflicting expiry types",
    "dup_conflict_new_price": "Duplicate groups with conflicting current prices",
    "dup_conflict_old_price": "Duplicate groups with conflicting original prices",
    "dup_conflict_category": "Duplicate groups with conflicting categories",
    "missing_stock_values": "Rows with missing stock values",
    "negative_sold_flagged": "Negative sales kept as returns",
    "unbalanced_stock_rows_before_correction": "Stock does not balance (start ≠ sold + end), before correction",
    "unbalanced_stock_rows_after_correction": "Stock does not balance (start ≠ sold + end), after correction",
    "missing_category_before": "Missing category, before",
    "missing_category_after": "Missing category, after",
    "missing_concept_before": "Missing concept, before",
    "missing_concept_after": "Missing concept, after",
    "bio_left_missing": "Organic flag left blank (no evidence)",
    "missing_unit_after": "Unit still missing",
    "missing_unit_quantity_after": "Unit quantity still missing",
}


def _ref_line(fig: go.Figure, x: float, text: str) -> None:
    """Dashed vertical reference line with its label above the plot area."""
    fig.add_shape(
        type="line",
        x0=x,
        x1=x,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(color=CHARCOAL, width=1.5, dash="dash"),
    )
    fig.add_annotation(
        x=x,
        y=1.0,
        xref="x",
        yref="paper",
        text=text,
        showarrow=False,
        yanchor="bottom",
        font=dict(size=11, color=CHARCOAL),
    )


def _rule(key: str) -> str:
    """Display text for a cleaning-rule key."""
    return _RULE_TEXT.get(key) or rule_label(key)


# Human-readable labels for the dataset keys used in the page.
PRETTY_NAMES = {
    "raw_customers": "Customer orders",
    "raw_pickup_orders": "Pickup-point orders",
    "raw_product_reference": "Product reference",
    "raw_product_snapshots": "Product snapshots",
    "clean_customers": "Customer orders",
    "clean_pickup_orders": "Pickup-point orders",
    "clean_product_snapshots": "Product snapshots",
    "clean_product_reference": "Product reference",
    "prep_customers": "Customer orders",
    "prep_pickup_orders": "Pickup-point orders",
    "prep_product_snapshots": "Product snapshots",
    "prep_product_reference": "Product reference",
}

_FONT = "'Nunito Sans', 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif"
_PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}
_PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        colorway=[INK, AMBER, WARM_GREY, GREEN, RED],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": _FONT, "color": "#45453f", "size": 12},
        margin={"l": 12, "r": 24, "t": 16, "b": 40},
        bargap=0.3,
        hoverlabel={
            "bgcolor": CHARCOAL,
            "font": {"color": "#ffffff", "family": _FONT, "size": 12},
            "bordercolor": CHARCOAL,
        },
        legend={"font": {"size": 12}, "title": {"font": {"size": 12}}},
        xaxis={
            "gridcolor": "#EFEDE6",
            "linecolor": WARM_GREY_LIGHT,
            "zerolinecolor": WARM_GREY_LIGHT,
            "automargin": True,
            "title": {"font": {"size": 12, "color": MUTED}},
        },
        yaxis={
            "gridcolor": "#EFEDE6",
            "linecolor": WARM_GREY_LIGHT,
            "zerolinecolor": WARM_GREY_LIGHT,
            "automargin": True,
            "title": {"font": {"size": 12, "color": MUTED}},
        },
    )
)

_SKIP_KEYS = {"rows_before", "rows_after", "rows_removed_total"}
_WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def pretty(name: str) -> str:
    """Human-readable label for a dataset key."""
    return PRETTY_NAMES.get(name, name.replace("_", " ").title())


def profile_raw_table(df: pd.DataFrame, key_cols: list[str]) -> dict[str, Any]:
    """Basic quality profile of a table: size, missingness, duplicate keys."""
    missing = df.isna().sum()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_key_rows": int(df.duplicated(subset=key_cols).sum()),
        "missing_per_column": {c: int(v) for c, v in missing.items()},
    }


def _missing_share(profile: dict[str, Any]) -> float:
    """Share (%) of all cells that are missing, from a ``profile_raw_table`` dict."""
    cells = profile["rows"] * profile["columns"]
    return 100.0 * sum(profile["missing_per_column"].values()) / cells if cells else 0.0


def _ops_counts(issues: dict[str, Any]) -> dict[str, int]:
    """Per-rule counts of rules that actually change data (non-info, > 0)."""
    return {
        k: int(v)
        for k, v in issues.items()
        if k not in _SKIP_KEYS
        and isinstance(v, (int, np.integer))
        and int(v) > 0
        and rule_category(k) != "info"
    }


# ---------------------------------------------------------------------------
# Small HTML building blocks (hero, KPI cards, stat chips, callouts)
# ---------------------------------------------------------------------------


def hero_html(items: list[tuple[str, str, str]]) -> str:
    """Dark KPI strip for the page header. Items are ``(value, label, tone)``.

    ``tone`` is ``"ok"``, ``"watch"`` or ``""`` and only colours the value.
    """
    cards = "".join(
        f'<div class="hero-card"><div class="hero-val {tone}{" sm" if len(value) > 12 else ""}">{html.escape(value)}</div>'
        f'<div class="hero-label">{html.escape(label)}</div></div>'
        for value, label, tone in items
    )
    return f'<div class="hero-grid">{cards}</div>'


def kpi_cards_html(overview: list[dict[str, Any]]) -> str:
    """Row of KPI cards: one per dataset, raw -> clean rows with a kept-share bar."""
    cards = []
    for r in overview:
        removed_cls = "down" if r["rows_removed"] > 0 else "up"
        removed_txt = (
            f"−{r['rows_removed']:,} rows ({r['pct_removed']:.2f}%) removed"
            if r["rows_removed"] > 0
            else "no rows removed"
        )
        kept = 100.0 * r["rows_after"] / r["rows_before"] if r["rows_before"] else 100.0
        cards.append(
            f'<div class="kpi-card">'
            f'<div class="name">{html.escape(pretty(r["dataset"]))}</div>'
            f'<div class="big">{r["rows_after"]:,}</div>'
            f'<div class="sub">clean rows, from {r["rows_before"]:,} raw</div>'
            f'<div class="keepbar" title="{kept:.2f}% of raw rows kept"><span style="width:{kept:.2f}%"></span></div>'
            f'<div class="sub {removed_cls}">{removed_txt}</div>'
            f"</div>"
        )
    return f'<div class="kpi-grid">{"".join(cards)}</div>'


def stat_html(value: int, label: str) -> str:
    """Compact inline statistic (big number + label), green when zero."""
    cls = "stat-num" if value > 0 else "stat-num zero"
    return (
        f'<div class="stat"><div class="{cls}">{value:,}</div>'
        f'<div class="stat-label">{html.escape(label)}</div></div>'
    )


def callout_html(text_html: str) -> str:
    """Yellow-edged note box (text_html is trusted HTML)."""
    return f'<div class="callout">{text_html}</div>'


# ---------------------------------------------------------------------------
# Cleaning-effect figures
# ---------------------------------------------------------------------------


_CHIP_TEXT = {
    "removed": "rows dropped",
    "aggregated": "rows merged into another record",
    "corrected": "rows with a value corrected",
}


def category_chips_html(issues: dict[str, Any]) -> str:
    """Chips: Removed / Aggregated / Corrected rows affected.

    These are sums of per-rule counts and can overlap (one row may trigger
    several rules); the true unique row reduction is the KPI card's
    "rows removed".
    """
    totals = category_totals(issues)
    parts = []
    for cat in ("removed", "aggregated", "corrected"):
        parts.append(
            f'<div class="chip"><span class="dot" style="background:{CATEGORY_COLORS[cat]}"></span>'
            f'<span class="chip-num">{totals[cat]:,}</span>'
            f'<span class="chip-label">{_CHIP_TEXT[cat]}</span></div>'
        )
    return f'<div class="chips">{"".join(parts)}</div>'


def info_notes_html(issues: dict[str, Any]) -> str:
    """Small text line listing audit-only counts (conflicts, imputations, ...)."""
    items = [
        f"{_rule(k)}: {int(v):,}"
        for k, v in issues.items()
        if k not in _SKIP_KEYS
        and isinstance(v, (int, np.integer))
        and int(v) > 0
        and rule_category(k) == "info"
    ]
    if not items:
        return ""
    return f'<p class="note">For information only (these change no rows): {" · ".join(items)}</p>'


def validation_section_html(validation: pd.DataFrame) -> str:
    """Post-cleaning validation: summary banner + one PASS/FAIL card per dataset."""
    total = len(validation)
    n_failed = int((~validation["passed"]).sum())
    if n_failed == 0:
        banner = (
            f'<div class="banner ok"><b>All {total} checks passed</b> — '
            "every check on the cleaned tables returned zero failing rows.</div>"
        )
    else:
        banner = (
            f'<div class="banner watch"><b>{n_failed} of {total} checks failed</b> — '
            "details below.</div>"
        )
    cards = []
    for dataset, grp in validation.groupby("dataset", sort=True):
        failed = grp[~grp["passed"]]
        label = html.escape(pretty(dataset))
        if failed.empty:
            cards.append(
                f'<div class="val-card"><div class="val-top"><h4>{label}</h4>'
                f'<span class="pill ok">PASS</span></div>'
                f'<p class="sub">All {len(grp)} checks passed</p></div>'
            )
        else:
            detail = "".join(
                f"<li>{html.escape(str(r['check']).replace('_', ' ').capitalize())}: <b>{int(r['failing_rows']):,}</b> failing rows</li>"
                for _, r in failed.iterrows()
            )
            cards.append(
                f'<div class="val-card fail"><div class="val-top"><h4>{label}</h4>'
                f'<span class="pill watch">FAIL</span></div>'
                f'<p class="sub">{len(failed)} of {len(grp)} checks failed</p>'
                f'<ul class="val-list">{detail}</ul></div>'
            )
    return f'{banner}<div class="val-grid">{"".join(cards)}</div>'


def fig_cleaning_rules(issues: dict[str, Any]) -> go.Figure | None:
    """Bar chart of rows affected per cleaning rule, colored by operation type.

    Audit-only counts ("info") are excluded; residual missingness is shown in
    the "Quality after cleaning" section instead. Log scale on the value axis
    when counts span a wide range, so small rules stay visible.
    """
    rows = [
        {"rule": _rule(k), "rows": v, "cat": rule_category(k)}
        for k, v in _ops_counts(issues).items()
    ]
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("rows", ascending=True)
    log_x = df["rows"].max() / max(df["rows"].min(), 1) > 50
    fig = px.bar(
        df,
        x="rows",
        y="rule",
        color="cat",
        orientation="h",
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"cat": ["removed", "aggregated", "corrected", "info"]},
        labels={"rows": "rows affected", "rule": "", "cat": "operation"},
        text=df["rows"].map("{:,}".format),
        title="Rows affected per cleaning rule"
        + (
            "<br><sup>log scale · a row can trigger several rules, so bars overlap</sup>"
            if log_x
            else ""
        ),
        log_x=log_x,
    )
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        textfont_size=11,
        hovertemplate="<b>%{y}</b><br>%{x:,} rows<extra></extra>",
    )
    fig.update_layout(
        height=max(240, 30 * len(df) + 110),
        margin=dict(l=10, r=70, t=16, b=70),
        legend=dict(title="", orientation="h", yanchor="top", y=-0.16, x=0),
    )
    if log_x:
        fig.update_xaxes(
            type="log",
            tickmode="array",
            tickvals=[1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000],
            ticktext=["1", "10", "100", "1k", "10k", "100k", "1M", "10M"],
        )
    return fig


def fig_rows_removed(overview: list[dict[str, Any]]) -> go.Figure:
    """Share of raw rows removed by cleaning, per dataset."""
    df = pd.DataFrame(overview).sort_values("pct_removed", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=df["pct_removed"],
            y=[pretty(d) for d in df["dataset"]],
            orientation="h",
            marker_color=RED,
            text=[
                f"{p:.2f}% · −{n:,} rows" if n else "none removed"
                for p, n in zip(df["pct_removed"], df["rows_removed"])
            ],
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([df["rows_before"], df["rows_after"]], axis=-1),
            hovertemplate="<b>%{y}</b><br>%{x:.2f}% removed<br>%{customdata[0]:,} → %{customdata[1]:,} rows<extra></extra>",
        )
    )
    fig.update_layout(
        title=None,
        height=max(220, 56 * len(df) + 80),
        margin=dict(l=10, r=120, t=16, b=44),
        xaxis_title="% of raw rows",
    )
    fig.update_xaxes(rangemode="tozero")
    return fig


def fig_missing_before_after(
    raw_profiles: dict[str, dict[str, Any]],
    clean_profiles: dict[str, dict[str, Any]],
) -> go.Figure:
    """Share of missing cells before vs after cleaning, per dataset.

    ``raw_profiles`` is keyed by raw name, ``clean_profiles`` by prep name;
    the raw twin of ``prep_x`` is ``raw_x``. Share = missing cells / all cells.
    """
    labels, before, after = [], [], []
    for clean_name, prof in clean_profiles.items():
        raw_name = clean_name.removeprefix("prep_").removeprefix("clean_")
        raw_prof = raw_profiles.get(f"raw_{raw_name}")
        if raw_prof is None:
            continue
        labels.append(pretty(clean_name))
        before.append(_missing_share(raw_prof))
        after.append(_missing_share(prof))
    fig = go.Figure()
    fig.add_bar(
        x=labels,
        y=before,
        name="Raw",
        marker_color=WARM_GREY,
        text=[f"{v:.2f}%" for v in before],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>raw: %{y:.3f}% of cells missing<extra></extra>",
    )
    fig.add_bar(
        x=labels,
        y=after,
        name="Cleaned",
        marker_color=GREEN,
        text=[f"{v:.2f}%" for v in after],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>clean: %{y:.3f}% of cells missing<extra></extra>",
    )
    fig.update_layout(
        title=None,
        barmode="group",
        height=max(280, 300),
        margin=dict(l=10, r=20, t=16, b=70),
        legend=dict(orientation="h", yanchor="top", y=-0.14, x=0, title=""),
        yaxis_title="% of all cells",
    )
    fig.update_yaxes(rangemode="tozero")
    return fig


def interpretation_html(
    overview: list[dict[str, Any]],
    clean_profiles: dict[str, dict[str, Any]],
    issues_by_dataset: dict[str, dict[str, Any]],
) -> str:
    """One plain-language card per dataset, for the operations team."""
    cards = []
    for r in overview:
        name = r["dataset"]
        label = html.escape(pretty(name))
        removed, pct = r["rows_removed"], r["pct_removed"]
        ops = _ops_counts(issues_by_dataset.get(name, {}))
        top = max(ops, key=ops.get) if ops else None
        prof = clean_profiles.get(name)
        residual_missing = sum(prof["missing_per_column"].values()) if prof else 0
        residual_dups = prof["duplicate_key_rows"] if prof else 0
        clean = not (residual_missing or residual_dups)
        pill = (
            '<span class="pill ok">Clean</span>'
            if clean
            else '<span class="pill watch">Review</span>'
        )
        lines = [
            f'<p class="interp-main"><b>{removed:,}</b> rows dropped <span class="sub">({pct:.2f}% of raw)</span></p>'
        ]
        if top is not None:
            lines.append(
                f'<p class="sub">Most frequent rule: {html.escape(_rule(top))} ({ops[top]:,} rows)</p>'
            )
        if prof:
            if clean:
                lines.append(
                    '<p class="sub good">No missing values or duplicate keys remain.</p>'
                )
            else:
                bits = []
                if residual_missing:
                    bits.append(f"{residual_missing:,} missing values remain")
                if residual_dups:
                    bits.append(f"{residual_dups:,} duplicate keys remain")
                lines.append(
                    f'<p class="sub warn">{"; ".join(bits)} — see “Quality after cleaning”.</p>'
                )
        cards.append(
            f'<div class="interp-card"><div class="val-top"><h4>{label}</h4>{pill}</div>'
            f'{"".join(lines)}</div>'
        )
    return f'<div class="interp-grid">{"".join(cards)}</div>'


# ---------------------------------------------------------------------------
# Raw-table quality figures
# ---------------------------------------------------------------------------


def fig_missing_per_column(
    df: pd.DataFrame, title: str = "Columns with missing values"
) -> go.Figure | None:
    """Bar chart of missing values, only for columns that actually have any.

    Bars are yellow, orange from 5% and red from 20% of rows missing. Returns
    None when no column has missing values, so the caller can show a
    "no missing values" note instead.
    """
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=True)
    if miss.empty:
        return None
    pct = (miss / len(df) * 100).round(2)
    colors = [RED if p >= 20 else AMBER if p >= 5 else GREEN_MID for p in pct.values]
    fig = go.Figure(
        go.Bar(
            x=miss.values,
            y=list(miss.index),
            orientation="h",
            marker_color=colors,
            text=[f"{c:,} ({p}%)" for c, p in zip(miss.values, pct.values)],
            textposition="outside",
            cliponaxis=False,
            customdata=pct.values,
            hovertemplate="<b>%{y}</b><br>%{x:,} rows missing (%{customdata}%)<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{title}<br><sup>green &lt; 5% · amber ≥ 5% · red ≥ 20% of rows</sup>",
        height=max(190, 30 * len(miss) + 80),
        margin=dict(l=10, r=100, t=16, b=44),
        xaxis_title="rows missing",
    )
    return fig


# ---------------------------------------------------------------------------
# Daily availability figures
# ---------------------------------------------------------------------------


def _status_counts(availability: pd.DataFrame) -> pd.Series:
    """Status counts ordered by the canonical availability-status order."""
    counts = availability["status"].value_counts()
    ordered = [s for s in AVAILABILITY_STATUS_ORDER if s in counts.index]
    extra = [s for s in counts.index if s not in ordered]
    return counts.reindex(ordered + extra)


def _status_donut(counts: pd.Series, unit_label: str, title: str) -> go.Figure:
    """Donut of the status mix; the legend carries count AND percentage."""
    total = int(counts.sum()) or 1
    fig = go.Figure(
        go.Pie(
            labels=[
                f"{STATUS_DISPLAY.get(s, s)} — {v:,} ({100 * v / total:.1f}%)"
                for s, v in zip(counts.index, counts.values)
            ],
            values=counts.values,
            hole=0.62,
            sort=False,
            direction="clockwise",
            marker=dict(
                colors=[STATUS_COLORS.get(s, WARM_GREY) for s in counts.index],
                line=dict(color="#ffffff", width=2),
            ),
            textinfo="none",
            customdata=[STATUS_DISPLAY.get(s, str(s)) for s in counts.index],
            hovertemplate="<b>%{customdata}</b><br>%{value:,} "
            + unit_label
            + "<br>%{percent}<extra></extra>",
            domain=dict(x=[0, 0.46]),
        )
    )
    fig.update_layout(
        title=f"{title}<br><sup>{total:,} observed {unit_label}</sup>",
        height=320,
        margin=dict(l=4, r=4, t=8, b=8),
        legend=dict(
            orientation="v", x=0.5, y=0.5, yanchor="middle", font=dict(size=12)
        ),
    )
    return fig


def availability_note_html() -> str:
    """Return the shared availability-coverage caveat as an HTML fragment."""
    return callout_html(
        "<b>How to read this section.</b> Only product-days that appear in the snapshots are observed. "
        "A product with no snapshot on a given date has no row here, and that gap cannot be told apart "
        "from the product simply not being on the app that day. Statuses describe observed stock and "
        "sales, not demand: <b>Zero starting stock</b> is a recorded zero, <b>Stock unknown</b> means the "
        "stock fields were missing in the source, and <b>Sold out</b> means demand was at least what was sold."
    )


def availability_stats_html(avail: pd.DataFrame, branch: pd.DataFrame) -> str:
    """Header KPI chips for the availability section + the coverage limitation note."""
    stats = [
        (f"{len(avail):,}", "observed product-days"),
        (
            f"{avail['snapshot_date'].min().date()} → {avail['snapshot_date'].max().date()}",
            "period covered",
        ),
        (f"{avail['ean_code'].nunique():,}", "distinct products (EANs)"),
        (f"{branch['shop_branch'].nunique():,}", "shop branches"),
        (
            f"{int(avail['stock_data_incomplete'].sum()):,}",
            "product-days with unknown stock (source values missing)",
        ),
        (
            f"{int(avail['stock_unbalanced'].sum()):,}",
            "product-days where stock does not balance (start ≠ sold + end)",
        ),
    ]
    small = ' style="font-size:16px;line-height:2rem"'
    chips = "".join(
        f'<div class="kpi-card compact"><div class="big"{small if len(value) > 14 else ""}>{html.escape(value)}</div>'
        f'<div class="sub">{html.escape(label)}</div></div>'
        for value, label in stats
    )
    return f'<div class="kpi-grid">{chips}</div>{availability_note_html()}'


def fig_status_counts(availability: pd.DataFrame) -> go.Figure:
    """Product-day status distribution with counts and percentages."""
    return _status_donut(
        _status_counts(availability),
        "product-days",
        "Availability status, share of product-days",
    )


def fig_branch_status_counts(branch: pd.DataFrame) -> go.Figure:
    """Branch-day status distribution — what the product-day aggregate hides."""
    return _status_donut(
        _status_counts(branch),
        "branch-days",
        "Availability status, share of branch-days",
    )


def _add_range_selector(
    fig: go.Figure, row: int | None = None, y: float = 1.05
) -> None:
    """Quick 1M / 3M / 6M / 1Y / All buttons on a date axis."""
    fig.update_xaxes(
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ],
            bgcolor=GREEN_SOFT,
            activecolor="#BBD8C6",
            bordercolor=LINE,
            borderwidth=1,
            font=dict(size=11, color=INK),
            x=0,
            y=y,
            yanchor="bottom",
        ),
        row=row,
        col=1 if row else None,
    )


def fig_status_share_over_time(availability: pd.DataFrame) -> go.Figure:
    """Weekly share (%) of each availability status over time."""
    wk = (
        availability.groupby([pd.Grouper(key="snapshot_date", freq="W"), "status"])
        .size()
        .unstack(fill_value=0)
    )
    cols = [c for c in AVAILABILITY_STATUS_ORDER if c in wk.columns]
    wk = wk[cols + [c for c in wk.columns if c not in cols]]
    share = wk.div(wk.sum(axis=1).replace(0, np.nan), axis=0) * 100
    share = share.rename(columns=STATUS_DISPLAY)
    fig = px.area(
        share,
        labels={
            "snapshot_date": "week",
            "value": "share of product-days (%)",
            "status": "status",
        },
        title="Availability status over time (weekly)"
        "<br><sup>shares are only comparable while snapshot coverage is stable; read with the coverage chart below</sup>",
        color_discrete_map=STATUS_COLORS_DISPLAY,
    )
    fig.for_each_trace(
        lambda t: t.update(
            fillcolor=STATUS_COLORS_DISPLAY.get(t.name, WARM_GREY),
            line=dict(width=0.6, color="#ffffff"),
            hovertemplate="%{y:.1f}%<extra>%{fullData.name}</extra>",
        )
    )
    fig.update_layout(
        height=440,
        margin=dict(l=10, r=20, t=56, b=70),
        yaxis_title="share of product-days (%)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0, title=""),
    )
    fig.update_yaxes(range=[0, 100])
    _add_range_selector(fig)
    return fig


def fig_status_by_weekday(availability: pd.DataFrame) -> go.Figure:
    """Share of each status per weekday — are some pickup days structurally thin?"""
    day = availability["snapshot_date"].dt.day_name()
    tab = pd.crosstab(day, availability["status"]).reindex(_WEEKDAYS).fillna(0)
    cols = [c for c in AVAILABILITY_STATUS_ORDER if c in tab.columns]
    tab = tab[cols + [c for c in tab.columns if c not in cols]]
    share = tab.div(tab.sum(axis=1).replace(0, np.nan), axis=0) * 100
    fig = go.Figure()
    for status in share.columns:
        fig.add_bar(
            x=[d[:3] for d in share.index],
            y=share[status],
            name=STATUS_DISPLAY.get(status, status),
            marker_color=STATUS_COLORS.get(status, WARM_GREY),
            customdata=tab[status],
            hovertemplate="<b>%{x}</b><br>%{y:.1f}% · %{customdata:,.0f} product-days<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(
        title="Availability by weekday"
        "<br><sup>mix of observed product-days within each weekday (each bar sums to 100%)</sup>",
        barmode="stack",
        height=380,
        margin=dict(l=10, r=20, t=16, b=70),
        yaxis_title="share of product-days (%)",
        legend=dict(orientation="h", yanchor="top", y=-0.14, x=0, title=""),
    )
    fig.update_yaxes(range=[0, 100])
    return fig


def fig_observation_volume(availability: pd.DataFrame) -> go.Figure:
    """Weekly observed product-days and distinct products — snapshot coverage.

    A status share is only comparable across weeks if the number of observed
    product-days is stable; this chart exposes coverage changes.
    """
    wk = (
        availability.groupby(pd.Grouper(key="snapshot_date", freq="W"))
        .agg(
            product_days=("ean_code", "size"), distinct_products=("ean_code", "nunique")
        )
        .reset_index()
    )
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(
        x=wk["snapshot_date"],
        y=wk["product_days"],
        name="product-days observed",
        marker_color=WARM_GREY_LIGHT,
        hovertemplate="%{y:,}<extra>product-days</extra>",
    )
    fig.add_scatter(
        x=wk["snapshot_date"],
        y=wk["distinct_products"],
        name="distinct products (EANs)",
        mode="lines",
        line=dict(color=CHARCOAL, width=2),
        hovertemplate="%{y:,}<extra>distinct products</extra>",
        yaxis="y2",
    )
    fig.update_layout(
        title="Snapshot coverage per week"
        "<br><sup>observed product-days (bars) and distinct products (line)</sup>",
        height=380,
        margin=dict(l=10, r=20, t=56, b=70),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0),
    )
    fig.update_yaxes(title_text="product-days", secondary_y=False)
    fig.update_yaxes(title_text="distinct products", secondary_y=True, showgrid=False)
    _add_range_selector(fig)
    return fig


def fig_stock_flow_over_time(availability: pd.DataFrame) -> go.Figure:
    """Weekly units SOLD (sum) vs AVERAGE DAILY start/end stock levels.

    Start/end stock are daily stock LEVELS, not flows: summing them across a
    week would count the same inventory once per day. Units sold are a flow
    and are summed; stock levels are averaged within each week.
    """
    res = availability.set_index("snapshot_date").resample("W")
    sold = res["units_sold"].sum()
    daily = availability.groupby("snapshot_date")[["start_stock", "end_stock"]].sum()
    start_avg = daily["start_stock"].resample("W").mean()
    end_avg = daily["end_stock"].resample("W").mean()
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Weekly units sold (sum)",
            "Average total stock per observed day",
        ),
    )
    fig.add_bar(
        x=sold.index,
        y=sold.values,
        name="units sold",
        marker_color=GREEN,
        hovertemplate="%{y:,.0f}<extra>units sold</extra>",
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=start_avg.index,
        y=start_avg.values,
        mode="lines",
        name="avg start-of-day stock",
        line=dict(color=CHARCOAL, width=2),
        hovertemplate="%{y:,.1f}<extra>avg start stock</extra>",
        row=2,
        col=1,
    )
    fig.add_scatter(
        x=end_avg.index,
        y=end_avg.values,
        mode="lines",
        name="avg end-of-day stock",
        line=dict(color=GREEN, width=2),
        fill="tonexty",
        fillcolor="rgba(94, 158, 120, .15)",
        hovertemplate="%{y:,.1f}<extra>avg end stock</extra>",
        row=2,
        col=1,
    )
    fig.update_layout(
        title="Weekly sales and average daily stock levels"
        "<br><sup>stock levels are averaged within a week, not summed</sup>",
        height=600,
        margin=dict(l=10, r=20, t=96, b=70),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.1, x=0),
    )
    fig.update_annotations(font=dict(size=12, color=MUTED), xanchor="left", x=0)
    _add_range_selector(fig, row=1, y=1.12)
    return fig


def fig_sellthrough_by_category(
    availability: pd.DataFrame, top_n: int | None = None
) -> go.Figure:
    """Stock-weighted DAILY sell-through ratio per category (top N by stock volume).

    ratio = sum(units_sold) / sum(start_stock) over observed product-days.
    Because each product appears on many days, the denominator counts daily
    starting stock repeatedly — this is NOT the share of one batch that was
    eventually sold. The dashed line is the all-category ratio.
    """
    if top_n is None:
        top_n = settings.data_quality.availability_sellthrough_top_n
    total_start = float(availability["start_stock"].sum())
    overall = (
        100 * float(availability["units_sold"].sum()) / total_start
        if total_start > 0
        else float("nan")
    )
    cat = availability.groupby("main_category", dropna=False).agg(
        sold=("units_sold", "sum"),
        start=("start_stock", "sum"),
        product_days=("ean_code", "size"),
    )
    cat = cat[cat["start"] > 0].sort_values("start", ascending=False).head(top_n)
    cat["ratio_pct"] = 100 * cat["sold"] / cat["start"]
    cat = cat.sort_values("ratio_pct", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=cat["ratio_pct"],
            y=[str(i) for i in cat.index],
            orientation="h",
            marker=dict(
                color=cat["ratio_pct"],
                colorscale=[[0, GREEN_SOFT], [1, GREEN]],
                line=dict(color=GREEN, width=0.5),
            ),
            text=[
                f"{r.ratio_pct:.1f}% · {int(r.product_days):,} product-days"
                for r in cat.itertuples()
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>%{x:.1f}% daily sell-through<extra></extra>",
        )
    )
    if not np.isnan(overall):
        _ref_line(fig, overall, f"all categories {overall:.1f}%")
    fig.update_layout(
        title=f"Daily sell-through by category (top {top_n} by stock volume)"
        "<br><sup>Σ units sold ÷ Σ starting stock over observed product-days: a stock-weighted daily ratio, "
        "not the share of one batch that sold</sup>",
        height=max(320, 30 * len(cat) + 140),
        margin=dict(l=10, r=150, t=36, b=44),
        xaxis_title="daily sell-through ratio (%)",
    )
    return fig


def fig_no_stock_hotspots(
    availability: pd.DataFrame,
    top_n: int | None = None,
    min_product_days: int | None = None,
) -> go.Figure:
    """Concepts ranked by the RATE of no-stock/unknown-stock product-days.

    Ranking by raw counts would let popular concepts dominate; the rate
    (with a minimum number of observed product-days) shows which concepts
    actually have availability/data problems.
    """
    dq = settings.data_quality
    if top_n is None:
        top_n = dq.availability_hotspot_top_n
    if min_product_days is None:
        min_product_days = dq.availability_hotspot_min_product_days
    g = availability.groupby("product_concept", dropna=False).agg(
        total=("ean_code", "size"),
        bad=("status", lambda s: int(s.isin(["No Stock", "Unknown Stock"]).sum())),
    )
    g = g[g["total"] >= min_product_days]
    g["rate_pct"] = 100 * g["bad"] / g["total"]
    g = g.sort_values("rate_pct", ascending=False).head(top_n)
    g = g.sort_values("rate_pct", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=g["rate_pct"],
            y=[str(i) for i in g.index],
            orientation="h",
            marker=dict(
                color=g["rate_pct"],
                colorscale=[[0, "#D9D6CC"], [1, RED]],
                cmin=0,
                cmax=max(100.0, float(g["rate_pct"].max()) if len(g) else 100.0),
            ),
            text=[
                f"{r.rate_pct:.1f}% ({int(r.bad):,}/{int(r.total):,})"
                for r in g.itertuples()
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>%{x:.1f}% of its product-days<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Concepts most often at zero or unknown stock (top {top_n})"
        f"<br><sup>concepts with ≥ {min_product_days} observed product-days; "
        "label = affected product-days / observed product-days</sup>",
        height=max(320, 30 * len(g) + 110),
        margin=dict(l=10, r=150, t=16, b=44),
        xaxis_title="share of the concept's product-days (%)",
    )
    return fig


def _discount_pct(df: pd.DataFrame) -> pd.Series:
    """Discount vs old price in %, clipped to [0, 100]; old price 0 = unknown."""
    old = df["avg_old_price"].replace(0, np.nan)
    return ((old - df["avg_new_price"]) / old).clip(0, 1) * 100


def fig_discount_distribution(
    availability: pd.DataFrame, sample: int = 200_000
) -> go.Figure:
    """Distribution of the daily discount depth, with median and sample size."""
    df = availability.dropna(subset=["avg_old_price", "avg_new_price"])
    sampled = len(df) > sample
    if sampled:
        df = df.sample(sample, random_state=42)
    disc = _discount_pct(df).dropna()
    n = int(len(disc))
    median = float(disc.median()) if n else float("nan")
    sampled_note = " (sampled)" if sampled else ""
    fig = go.Figure(
        go.Histogram(
            x=disc,
            nbinsx=50,
            marker=dict(color=GREEN_MID, line=dict(color=GREEN, width=0.5)),
            hovertemplate="discount %{x}%<br>%{y:,} product-days<extra></extra>",
        )
    )
    if n:
        _ref_line(fig, median, f"median {median:.1f}%")
    fig.update_layout(
        title=f"Discount depth distribution on listed product-days{sampled_note}"
        f"<br><sup>n = {n:,} product-days · median {median:.1f}%</sup>",
        height=400,
        margin=dict(l=10, r=20, t=36, b=44),
        bargap=0.05,
        xaxis_title="discount vs old price (%)",
        yaxis_title="product-days",
    )
    return fig


def fig_discount_by_category(
    availability: pd.DataFrame, top_n: int | None = None, sample: int = 300_000
) -> go.Figure:
    """Box plot of discount depth by category (top N categories by volume).

    Prices are averaged across branches BEFORE the discount is computed, so
    this is a company-level view, not the per-branch discount.
    """
    if top_n is None:
        top_n = settings.data_quality.availability_discount_top_categories
    df = availability.dropna(subset=["avg_old_price", "avg_new_price", "main_category"])
    df = df.assign(disc=_discount_pct(df)).dropna(subset=["disc"])
    top_cats = df.groupby("main_category").size().nlargest(top_n).index
    df = df[df["main_category"].isin(top_cats)]
    if len(df) > sample:
        df = df.sample(sample, random_state=42)
    fig = px.box(
        df,
        x="main_category",
        y="disc",
        category_orders={"main_category": list(top_cats)},
        labels={"disc": "discount vs old price (%)", "main_category": "main category"},
        title=f"Discount depth by category — top {top_n} categories"
        "<br><sup>prices averaged across branches before the discount is computed</sup>",
        points=False,
    )
    fig.update_traces(
        marker_color=GREEN,
        line_color=GREEN,
        fillcolor=GREEN_SOFT,
        line_width=1.2,
    )
    fig.update_layout(height=440, margin=dict(l=10, r=20, t=16, b=90))
    fig.update_xaxes(tickangle=-30)
    return fig


# ---------------------------------------------------------------------------
# Branch-level availability and automatic key findings
# ---------------------------------------------------------------------------

_UNAVAILABLE = ("Sold Out (Censored Demand)", "No Stock")


def _branch_table(branch: pd.DataFrame, min_days: int) -> pd.DataFrame:
    """Per-branch observed days and shares of sold-out / zero-stock days."""
    tab = pd.crosstab(branch["shop_branch"], branch["status"])
    for status in _UNAVAILABLE:
        if status not in tab.columns:
            tab[status] = 0
    tab["total"] = tab.sum(axis=1)
    tab = tab[tab["total"] >= min_days].copy()
    tab["sold_out_pct"] = 100 * tab["Sold Out (Censored Demand)"] / tab["total"]
    tab["zero_stock_pct"] = 100 * tab["No Stock"] / tab["total"]
    tab["unavailable_pct"] = tab["sold_out_pct"] + tab["zero_stock_pct"]
    return tab


def fig_branch_unavailability(
    branch: pd.DataFrame, top_n: int = 15, min_days: int = 200
) -> go.Figure:
    """Branches with the highest share of sold-out or zero-stock days.

    The all-branch product-day view averages these differences away; this
    chart shows where unavailability concentrates operationally.
    """
    tab = _branch_table(branch, min_days)
    overall = 100 * float(branch["status"].isin(_UNAVAILABLE).mean())
    top = tab.sort_values("unavailable_pct", ascending=False).head(top_n)
    top = top.sort_values("unavailable_pct", ascending=True)
    labels = [str(i) for i in top.index]
    fig = go.Figure()
    fig.add_bar(
        y=labels,
        x=top["sold_out_pct"],
        orientation="h",
        name=STATUS_DISPLAY["Sold Out (Censored Demand)"],
        marker_color=STATUS_COLORS["Sold Out (Censored Demand)"],
        customdata=top["total"],
        hovertemplate="<b>%{y}</b><br>sold out: %{x:.1f}% of %{customdata:,} observed days<extra></extra>",
    )
    fig.add_bar(
        y=labels,
        x=top["zero_stock_pct"],
        orientation="h",
        name=STATUS_DISPLAY["No Stock"],
        marker_color=STATUS_COLORS["No Stock"],
        customdata=top["total"],
        hovertemplate="<b>%{y}</b><br>zero starting stock: %{x:.1f}% of %{customdata:,} observed days<extra></extra>",
    )
    _ref_line(fig, overall, f"all branches {overall:.1f}%")
    fig.update_layout(
        title=f"Branches with the highest share of unavailable days (top {top_n})"
        f"<br><sup>share of observed branch-days that are sold out or start with zero stock; "
        f"branches with ≥ {min_days} observed days only</sup>",
        barmode="stack",
        height=max(340, 28 * len(top) + 150),
        margin=dict(l=10, r=30, t=36, b=70),
        xaxis_title="share of observed branch-days (%)",
        legend=dict(orientation="h", yanchor="top", y=-0.14, x=0, title=""),
    )
    return fig


def _insight_card(tone: str, title: str, body: str) -> str:
    return (
        f'<div class="insight {tone}"><h4>{html.escape(title)}</h4>'
        f"<p>{html.escape(body)}</p></div>"
    )


def _insight_record(tone: str, title: str, body: str) -> dict[str, str]:
    return {"tone": tone, "title": title, "body": body}


def _reliability_findings(
    overview: list[dict[str, Any]],
    clean_profiles: dict[str, dict[str, Any]],
    issues_by_dataset: dict[str, dict[str, Any]],
    validation: pd.DataFrame,
) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []

    # 1. Overall retention.
    total_raw = sum(r["rows_before"] for r in overview)
    total_removed = sum(r["rows_removed"] for r in overview)
    if total_raw and total_removed > 0:
        largest = max(overview, key=lambda r: r["rows_removed"])
        cards.append(
            _insight_record(
                "info",
                f"{100 * (total_raw - total_removed) / total_raw:.1f}% of raw rows were kept",
                f"Cleaning dropped {total_removed:,} of {total_raw:,} rows across the source tables. "
                f"The largest loss is {pretty(largest['dataset'])} "
                f"({largest['rows_removed']:,} rows, {largest['pct_removed']:.1f}% of the table).",
            )
        )

    # 2. How much of the loss is merged duplicates rather than invalid data.
    merged = []
    for r in overview:
        agg = category_totals(issues_by_dataset.get(r["dataset"], {}))["aggregated"]
        if agg > 0 and r["rows_removed"] > 0:
            merged.append((min(agg, r["rows_removed"]), r))
    if merged:
        agg, r = max(merged, key=lambda t: t[0])
        rem = r["rows_removed"]
        cards.append(
            _insight_record(
                "info",
                f"{pretty(r['dataset'])}: about {agg / rem:.0%} of dropped rows are merged duplicates",
                f"Roughly {agg:,} of the {rem:,} rows dropped were duplicate records folded into a single row, "
                f"not discarded as invalid; about {rem - agg:,} were excluded by quality rules. "
                "Rule counts overlap, so these figures are approximate.",
            )
        )

    # 3. Conflicting values inside duplicate groups.
    best: tuple[int, str, list[tuple[int, str]]] | None = None
    for name, issues in issues_by_dataset.items():
        items = [
            (int(v), _rule(k).replace("Duplicate groups with ", ""))
            for k, v in issues.items()
            if k.startswith("dup_conflict")
            and isinstance(v, (int, np.integer))
            and int(v) > 0
        ]
        if items:
            total = sum(v for v, _ in items)
            if best is None or total > best[0]:
                best = (total, name, sorted(items, reverse=True))
    if best:
        _, name, items = best
        listed = "; ".join(f"{label}: {v:,}" for v, label in items[:3])
        cards.append(
            _insight_record(
                "watch",
                f"{pretty(name)}: duplicate records often disagree on key values",
                f"Duplicate groups whose copies carried different values: {listed}. "
                "A merge keeps one value, so these fields are the least reliable in merged rows.",
            )
        )

    # 4. Validation outcome (+ stock-balance audit when available).
    total_checks = int(len(validation))
    failed = validation[~validation["passed"]]
    if total_checks:
        if failed.empty:
            cards.append(
                _insight_record(
                    "good",
                    f"All {total_checks} validation checks passed",
                    "Independent checks on the cleaned tables found no failing rows.",
                )
            )
        else:
            detail = "; ".join(
                f"{str(r['check']).replace('_', ' ')} in {pretty(r['dataset'])} ({int(r['failing_rows']):,} rows)"
                for _, r in failed.iterrows()
            )
            body = f"Failing: {detail}."
            for issues in issues_by_dataset.values():
                b = issues.get("unbalanced_stock_rows_before_correction")
                a = issues.get("unbalanced_stock_rows_after_correction")
                if b is not None and a is not None:
                    body += (
                        f" Rows where start ≠ sold + end: {int(b):,} before the stock correction, "
                        f"{int(a):,} after"
                        + (
                            "; the correction does not reduce them, so that rule deserves a review."
                            if int(a) >= int(b)
                            else "."
                        )
                    )
                    break
            cards.append(
                _insight_record(
                    "alert",
                    f"{len(failed)} of {total_checks} validation checks failed",
                    body,
                )
            )

    # 5. Residual missing values / duplicate keys after cleaning.
    for name, prof in clean_profiles.items():
        miss = {c: v for c, v in prof["missing_per_column"].items() if v > 0}
        if miss:
            top = ", ".join(
                f"{c} ({v:,})"
                for c, v in sorted(miss.items(), key=lambda kv: -kv[1])[:3]
            )
            cards.append(
                _insight_record(
                    "watch",
                    f"{pretty(name)}: {sum(miss.values()):,} values are still missing",
                    f"Mostly in {top}. Cleaning leaves these blank, so models and reports built on "
                    "this table need to handle them explicitly.",
                )
            )
        if prof["duplicate_key_rows"]:
            cards.append(
                _insight_record(
                    "alert",
                    f"{pretty(name)}: {prof['duplicate_key_rows']:,} duplicate keys remain",
                    "The business key should be unique after cleaning; investigate before using this table.",
                )
            )
    return cards


def _availability_findings(avail: pd.DataFrame, branch: pd.DataFrame) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []

    def guarded(fn) -> None:
        try:
            card = fn()
            if card:
                cards.append(card)
        except Exception:  # an insight must never break the report
            logger.warning("Skipped key finding %s", fn.__name__, exc_info=True)

    def status_mix() -> dict[str, str]:
        share = avail["status"].value_counts(normalize=True) * 100
        so = float(share.get("Sold Out (Censored Demand)", 0))
        zs = float(share.get("No Stock", 0))
        ns = float(share.get("No Sales / Stock Remaining", 0))
        return _insight_record(
            "info",
            f"{so:.1f}% of product-days end sold out",
            f"On those days sales are capped by supply, so observed sales understate demand. "
            f"A further {zs:.1f}% start with zero stock, and {ns:.1f}% sell nothing while stock remains; "
            "those are the days where weak demand, not missing stock, is the more plausible explanation.",
        )

    def coverage() -> dict[str, str] | None:
        wk = avail.groupby(pd.Grouper(key="snapshot_date", freq="W")).size()
        if len(wk) < 6:
            return None
        inner = wk.iloc[1:-1]  # first and last weeks are usually partial
        lo, hi = int(inner.min()), int(inner.max())
        ratio = hi / max(lo, 1)
        if ratio <= 1.5:
            return _insight_record(
                "good",
                "Weekly snapshot coverage is stable",
                f"Between {lo:,} and {hi:,} observed product-days per week (partial first and last weeks "
                "excluded), so status shares can be compared from week to week.",
            )
        return _insight_record(
            "watch",
            f"Weekly snapshot coverage varies {ratio:.1f}-fold",
            f"Observed product-days per week range from {lo:,} to {hi:,}. A drop in coverage can look like "
            "a change in availability, so read the status-over-time chart together with the coverage chart.",
        )

    def weekday() -> dict[str, str]:
        day = avail["snapshot_date"].dt.day_name()
        rate = (
            avail["status"].isin(_UNAVAILABLE).groupby(day).mean().reindex(_WEEKDAYS)
            * 100
        ).dropna()
        hi_d, lo_d = rate.idxmax(), rate.idxmin()
        if rate.max() - rate.min() >= 2:
            return _insight_record(
                "info",
                f"Unavailability is highest on {hi_d}s",
                f"{rate[hi_d]:.1f}% of product-days on {hi_d}s are sold out or at zero stock, against "
                f"{rate[lo_d]:.1f}% on {lo_d}s. Worth comparing with supplier delivery days.",
            )
        return _insight_record(
            "info",
            "Unavailability is similar on every weekday",
            f"Between {rate.min():.1f}% and {rate.max():.1f}% of product-days are sold out or at zero stock, "
            "with no weekday standing out.",
        )

    def branches() -> dict[str, str] | None:
        tab = _branch_table(branch, 200)
        if len(tab) < 10:
            return None
        med = float(tab["unavailable_pct"].median())
        p90 = float(tab["unavailable_pct"].quantile(0.9))
        worst = tab["unavailable_pct"].idxmax()
        return _insight_record(
            "watch" if p90 > 1.5 * med else "info",
            "Unavailability differs widely between branches",
            f"The median branch is sold out or at zero stock on {med:.1f}% of its observed days; "
            f"one branch in ten exceeds {p90:.1f}%. The highest is {worst} at "
            f"{tab.loc[worst, 'unavailable_pct']:.1f}% over {int(tab.loc[worst, 'total']):,} days. "
            "The all-branch view hides these differences.",
        )

    def sellthrough() -> dict[str, str] | None:
        top_n = settings.data_quality.availability_sellthrough_top_n
        cat = avail.groupby("main_category", dropna=False).agg(
            sold=("units_sold", "sum"), start=("start_stock", "sum")
        )
        cat = cat[cat["start"] > 0].sort_values("start", ascending=False).head(top_n)
        if len(cat) < 2:
            return None
        ratio = 100 * cat["sold"] / cat["start"]
        return _insight_record(
            "info",
            f"Daily sell-through ranges from {ratio.min():.1f}% to {ratio.max():.1f}% across categories",
            f"{ratio.idxmax()} sells through the largest share of its daily stock and {ratio.idxmin()} the "
            f"smallest (top {len(cat)} categories by stock volume). Low sell-through is where unsold stock "
            "builds up.",
        )

    def discounts() -> dict[str, str] | None:
        df = avail.dropna(subset=["avg_old_price", "avg_new_price", "main_category"])
        if len(df) > 200_000:
            df = df.sample(200_000, random_state=42)
        df = df.assign(disc=_discount_pct(df)).dropna(subset=["disc"])
        if df.empty:
            return None
        by_cat = df.groupby("main_category")["disc"].agg(["median", "size"])
        by_cat = by_cat[by_cat["size"] >= 500]
        text = f"The typical listed product-day is discounted {df['disc'].median():.0f}% off the original price. "
        if len(by_cat) >= 2:
            text += (
                f"Deepest median discount: {by_cat['median'].idxmax()} ({by_cat['median'].max():.0f}%); "
                f"shallowest: {by_cat['median'].idxmin()} ({by_cat['median'].min():.0f}%). "
            )
        text += "Prices are averaged across branches before the discount is computed."
        return _insight_record(
            "info", f"Median discount is {df['disc'].median():.0f}% off the original price", text
        )

    for fn in (status_mix, coverage, weekday, branches, sellthrough, discounts):
        guarded(fn)
    return cards


def key_findings_data(
    overview: list[dict[str, Any]],
    clean_profiles: dict[str, dict[str, Any]],
    issues_by_dataset: dict[str, dict[str, Any]],
    validation: pd.DataFrame,
    avail: pd.DataFrame,
    branch: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Return auto-generated findings as structured data for UI renderers.

    Every figure is derived at build time, so the text updates with each
    pipeline run. Tone values are good, info, watch or alert.
    """
    groups = (
        ("Data reliability", _reliability_findings(overview, clean_profiles, issues_by_dataset, validation)),
        ("Availability", _availability_findings(avail, branch)),
    )
    return [{"heading": heading, "cards": cards} for heading, cards in groups if cards]


def key_findings_html(
    overview: list[dict[str, Any]],
    clean_profiles: dict[str, dict[str, Any]],
    issues_by_dataset: dict[str, dict[str, Any]],
    validation: pd.DataFrame,
    avail: pd.DataFrame,
    branch: pd.DataFrame,
) -> str:
    """Render the data-derived key findings in the standalone HTML report.

    Args:
        overview: Raw-to-clean row counts by dataset.
        clean_profiles: Missingness and duplicate-key profiles after cleaning.
        issues_by_dataset: Per-rule counts from each cleaning asset.
        validation: Independent post-cleaning validation results.
        avail: Product-day availability table.
        branch: Branch-day availability table.

    Process:
        Render the same structured finding records used by the Streamlit UI.

    Returns:
        HTML fragments for the findings section.
    """
    out = []
    for group in key_findings_data(overview, clean_profiles, issues_by_dataset, validation, avail, branch):
        cards = "".join(_insight_card(**card) for card in group["cards"])
        out.append(
            f'<div class="insight-group">{html.escape(group["heading"])}</div>'
            f'<div class="insight-grid">{cards}</div>'
        )
    return "".join(out)


# ---------------------------------------------------------------------------
# Effect of cleaning on results, and weak demand vs missing stock
# ---------------------------------------------------------------------------


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def _snapshot_metrics(df: pd.DataFrame) -> dict[str, float]:
    sold = _num(df, "quantity_sold").sum()
    start = _num(df, "quantity_put_on_sale_start_of_day").sum()
    old = _num(df, "old_price").replace(0, np.nan)
    return {
        "Units sold": sold,
        "Units put on sale": start,
        "Daily sell-through (%)": 100 * sold / start if start else np.nan,
        "Median discount (%)": (100 * (old - _num(df, "new_price")) / old).median(),
    }


def _customer_metrics(df: pd.DataFrame) -> dict[str, float]:
    qty = _num(df, "quantity")
    return {
        "Units ordered": qty.sum(),
        "Order value (EUR)": (qty * _num(df, "new_price")).sum(),
        "Distinct orders": df["order_id"].nunique(),
    }


def _pickup_metrics(df: pd.DataFrame) -> dict[str, float]:
    if "quantity_ordered" not in df.columns:
        return {}
    return {"Units ordered": _num(df, "quantity_ordered").sum()}


def cleaning_effect_table(
    raw_tables: dict[str, pd.DataFrame], clean_tables: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """The same business figures computed on the raw and on the cleaned tables."""
    specs = (
        ("customers", _customer_metrics),
        ("pickup_orders", _pickup_metrics),
        ("product_snapshots", _snapshot_metrics),
    )
    rows = []
    for name, metrics in specs:
        before = metrics(raw_tables[f"raw_{name}"])
        after = metrics(clean_tables[f"prep_{name}"])
        for metric, raw_value in before.items():
            clean_value = after[metric]
            if "(%)" in metric:
                change, unit = clean_value - raw_value, "points"
            else:
                change = (
                    100 * (clean_value - raw_value) / raw_value if raw_value else np.nan
                )
                unit = "%"
            rows.append(
                {
                    "dataset": pretty(f"clean_{name}"),
                    "metric": metric,
                    "raw": float(raw_value),
                    "clean": float(clean_value),
                    "change": float(change),
                    "change_unit": unit,
                }
            )
    return pd.DataFrame(rows)


def cleaning_effect_html(effect: pd.DataFrame) -> str:
    def fmt(v: float, metric: str) -> str:
        return f"{v:,.1f}" if "(%)" in metric else f"{v:,.0f}"

    body = "".join(
        f"<tr><td>{html.escape(r.dataset)}</td><td>{html.escape(r.metric)}</td>"
        f"<td>{fmt(r.raw, r.metric)}</td><td>{fmt(r.clean, r.metric)}</td>"
        f"<td><b>{r.change:+.1f} {r.change_unit}</b></td></tr>"
        for r in effect.itertuples()
    )
    return (
        '<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:13.5px" '
        'cellpadding="7" border="1" bordercolor="#E5E2D9"><tr><th align="left">Dataset</th>'
        '<th align="left">Figure</th><th align="left">Raw</th><th align="left">Cleaned</th>'
        f'<th align="left">Change</th></tr>{body}</table></div>'
    )


def fig_demand_vs_stock(branch: pd.DataFrame, min_days: int | None = None) -> go.Figure:
    """Per concept: how often it runs out vs how often it sits unsold.

    Computed on branch-days with known stock. The dashed lines are medians
    across the plotted concepts, so "high" means high relative to the others.
    """
    if min_days is None:
        min_days = settings.data_quality.availability_hotspot_min_product_days
    known = branch[~branch["stock_data_incomplete"].astype(bool)]
    known = known.assign(
        out=known["status"].isin(_UNAVAILABLE),
        unsold=known["status"].eq("No Sales / Stock Remaining"),
    )
    g = known.groupby("product_concept").agg(
        days=("out", "size"), out=("out", "mean"), unsold=("unsold", "mean")
    )
    g = g[g["days"] >= min_days]
    x, y = 100 * g["out"], 100 * g["unsold"]
    x_mid, y_mid = x.median(), y.median()
    groups = (
        ("Check supply: often out of stock", (x > x_mid) & (y <= y_mid), RED),
        ("Weak demand: often unsold", (x <= x_mid) & (y > y_mid), AMBER),
        ("Check branch allocation: both", (x > x_mid) & (y > y_mid), CHARCOAL),
        ("No action", (x <= x_mid) & (y <= y_mid), GREEN_MID),
    )
    fig = go.Figure()
    for name, mask, color in groups:
        fig.add_scatter(
            x=x[mask],
            y=y[mask],
            mode="markers",
            name=name,
            marker=dict(color=color, size=9),
            text=[str(i) for i in g.index[mask]],
            customdata=g["days"][mask],
            hovertemplate="<b>%{text}</b><br>out of stock %{x:.1f}%<br>unsold %{y:.1f}%"
            "<br>%{customdata:,} branch-days<extra></extra>",
        )
    if len(g):
        fig.add_vline(x=x_mid, line_dash="dash", line_color=WARM_GREY)
        fig.add_hline(y=y_mid, line_dash="dash", line_color=WARM_GREY)
    fig.update_layout(
        title="Weak demand or missing stock? (by product concept)"
        f"<br><sup>concepts with ≥ {min_days} branch-days of known stock; dashed lines are medians</sup>",
        height=520,
        xaxis_title="branch-days sold out or at zero stock (%)",
        yaxis_title="branch-days with stock but no sale (%)",
        legend=dict(orientation="h", yanchor="top", y=-0.16, x=0),
    )
    return fig


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------

_PAGE_CSS = """
:root {
  color-scheme: light;
  --green-dark: #17402B;
  --green: #2F7D52;
  --green-mid: #5E9E78;
  --green-soft: #E5F0E9;
  --accent: #F2C200;
  --charcoal: #2B2D2B;
  --ink: #2A2B29;
  --muted: #6B6963;
  --line: #E5E2D9;
  --surface: #ffffff;
  --page: #F5F4EF;
  --amber: #D9A21B;
  --red: #C4553F;
  --radius: 16px;
  --font: 'Nunito Sans', 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { font-family: var(--font); margin: 0; background: var(--page); color: var(--ink); line-height: 1.5; }

/* ---- header ---- */
header { background: var(--green-dark); color: #fff; padding: 26px 32px 28px; border-bottom: 4px solid var(--accent); }
.head-inner { max-width: 1360px; margin: 0 auto; }
.brand { display: flex; align-items: center; gap: 14px; }
.brand svg { flex: none; }
header h1 { margin: 0; font-size: 25px; letter-spacing: -.02em; font-weight: 800; }
header .tagline { margin: 2px 0 0; color: #B4CBBB; font-size: 13px; }
.hero-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-top: 22px; }
.hero-card { background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14); border-radius: 12px; padding: 14px 16px; }
.hero-val { font-size: 26px; font-weight: 800; color: #fff; letter-spacing: -.01em; }
.hero-val.sm { font-size: 19px; line-height: 2.05rem; }
.hero-val.ok { color: #9BE0B3; }
.hero-val.watch { color: #FFC9A8; }
.hero-label { font-size: 12px; color: #B4CBBB; margin-top: 2px; }

/* ---- layout ---- */
main { padding: 24px 32px 40px; max-width: 1360px; margin: 0 auto; }
section { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
          padding: 24px 26px; margin-bottom: 26px; box-shadow: 0 1px 6px rgba(38,38,35,.04); }
h2 { margin: 0 0 4px; font-size: 20px; font-weight: 800; letter-spacing: -.01em; color: var(--green-dark);
     display: inline-block; padding-bottom: 6px; box-shadow: inset 0 -3px 0 var(--green); }
h3 { font-size: 15px; font-weight: 800; color: var(--ink); margin: 0 0 2px; }
h4 { font-size: 14px; font-weight: 800; margin: 0; }
.note { color: var(--muted); font-size: 13.5px; margin: 8px 0 14px; max-width: 980px; }
.sub { font-size: 13px; color: var(--muted); margin: 2px 0; }
.sub.good { color: var(--green); font-weight: 600; }
.sub.warn { color: #9A6200; font-weight: 600; }
.ok { color: var(--green); font-size: 13px; font-weight: 700; margin: 6px 0; }

/* ---- navigation ---- */
.section-nav { position: sticky; top: 0; z-index: 20; display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  margin: 0 0 20px; padding: 10px 12px; border: 1px solid var(--line); border-radius: 999px;
  background: rgba(245,244,239,.95); backdrop-filter: blur(8px); box-shadow: 0 4px 14px rgba(38,38,35,.07); }
.section-nav-label { padding: 0 8px 0 10px; color: var(--muted); font-size: 11px; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; }
.section-nav a { display: inline-block; padding: 7px 14px; border: 1px solid var(--line); border-radius: 999px;
  background: var(--surface); color: var(--ink); font-size: 12.5px; font-weight: 700; text-decoration: none; white-space: nowrap; transition: all .15s ease; }
.section-nav a:hover { background: var(--green-soft); border-color: var(--green-mid); }
.section-nav a.active { background: var(--green); border-color: var(--green); color: #fff; }
.section-nav a:focus-visible { outline: 3px solid var(--charcoal); outline-offset: 2px; }
section[id] { scroll-margin-top: 80px; }

/* ---- key findings ---- */
.insight-group { margin: 16px 0 8px; font-size: 11.5px; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }
.insight-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }
.insight { border: 1px solid var(--line); border-left: 5px solid #B5B2A8; border-radius: 12px; padding: 14px 16px; background: #FBFBF8; }
.insight.good { border-left-color: var(--green); }
.insight.watch { border-left-color: var(--amber); background: #FFFBF0; }
.insight.alert { border-left-color: var(--red); background: #FFF7F4; }
.insight h4 { font-size: 15px; margin: 0 0 6px; line-height: 1.3; }
.insight p { margin: 0; font-size: 13px; color: #4A4944; }

/* ---- KPI cards ---- */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin: 14px 0 18px; }
.kpi-card { background: var(--surface); border: 1px solid var(--line); border-top: 4px solid var(--green); border-radius: 12px; padding: 14px 16px; }
.kpi-card .name { font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; font-weight: 800; }
.kpi-card .big { font-size: 28px; font-weight: 800; margin: 6px 0 2px; color: var(--ink); letter-spacing: -.01em; }
.kpi-card.compact .big { font-size: 20px; }
.kpi-card .sub { font-size: 13px; color: var(--muted); }
.kpi-card .down { color: #A8402E; font-weight: 700; }
.kpi-card .up { color: var(--green); font-weight: 700; }
.keepbar { height: 8px; border-radius: 999px; background: #E9E7DF; margin: 10px 0 8px; overflow: hidden; }
.keepbar span { display: block; height: 100%; background: var(--green); border-radius: 999px; }

/* ---- panels & chart cards ---- */
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin: 6px 0 16px; }
.panel { background: #FBFBF8; border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; min-width: 0; }
.panel .meta { font-size: 12px; color: var(--muted); margin-bottom: 8px; }
.chart { min-width: 0; }
.chart.card { background: #FBFBF8; border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px 8px; margin: 0 0 16px; }
.chart-head { margin-bottom: 6px; }
.chart-head h4 { font-size: 14px; }
.chart-head p { margin: 2px 0 0; font-size: 12px; color: var(--muted); max-width: 900px; }
.chart.in-panel { margin-top: 8px; }
.stat { display: flex; align-items: baseline; gap: 10px; margin: 8px 0 2px; }
.stat-num { font-size: 24px; font-weight: 800; color: #A8402E; }
.stat-num.zero { color: var(--green); }
.stat-label { font-size: 12px; color: var(--muted); }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.chip { display: inline-flex; align-items: baseline; gap: 8px; padding: 6px 12px; border-radius: 999px; background: #fff; border: 1px solid var(--line); }
.chip .dot { width: 9px; height: 9px; border-radius: 50%; align-self: center; }
.chip-num { font-weight: 800; font-size: 14px; }
.chip-label { font-size: 12px; color: var(--muted); }

/* ---- status pills, banners, callouts ---- */
.status-ok { color: var(--green); font-weight: 700; font-size: 12px; }
.status-watch { color: #9A6200; font-weight: 700; font-size: 12px; }
.pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 800; letter-spacing: .04em; text-transform: uppercase; }
.pill.ok { background: var(--green-soft); color: #1F6B42; }
.pill.watch { background: #FBEFD0; color: #8A5A00; }
.banner { padding: 12px 16px; border-radius: 10px; font-size: 14px; margin: 8px 0 14px; }
.banner.ok { background: var(--green-soft); color: #1F6B42; border: 1px solid #BFD9C9; }
.banner.watch { background: #FBEFD0; color: #8A5A00; border: 1px solid #EBD39A; }
.callout { background: var(--green-soft); border-left: 5px solid var(--green); border-radius: 8px; padding: 12px 16px; font-size: 13px; margin: 4px 0 18px; max-width: 1000px; }

/* ---- summary & validation cards ---- */
.interp-grid, .val-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin-top: 10px; }
.interp-card, .val-card { border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; background: #FBFBF8; }
.val-card.fail { border-color: #EBD39A; background: #FFFBF0; }
.val-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
.interp-main { margin: 2px 0; font-size: 15px; }
.val-list { margin: 6px 0 0; padding-left: 18px; font-size: 12.5px; color: var(--muted); }

footer { max-width: 1360px; margin: 0 auto; padding: 0 32px 40px; color: var(--muted); font-size: 12px; }
footer b { color: var(--ink); }

.js-plotly-plot .plotly .modebar { display: none; }
@media (max-width: 1050px) { .grid2 { grid-template-columns: 1fr; } }
@media (max-width: 640px) {
  header { padding: 20px 18px; }
  header h1 { font-size: 21px; }
  main { padding: 16px 14px 32px; }
  section { padding: 16px; }
  footer { padding: 0 14px 32px; }
  .section-nav { flex-wrap: nowrap; overflow-x: auto; margin: 0 -14px 14px; border-radius: 0; }
}
@media print { .section-nav { display: none; } section { break-inside: avoid-page; box-shadow: none; } }
"""

_SCROLLSPY_JS = """
(function () {
  var links = document.querySelectorAll('.section-nav a');
  var byId = {};
  links.forEach(function (a) { byId[a.getAttribute('href').slice(1)] = a; });
  if (!('IntersectionObserver' in window)) { return; }
  var obs = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (!e.isIntersecting) { return; }
      links.forEach(function (l) { l.classList.remove('active'); });
      var a = byId[e.target.id];
      if (a) { a.classList.add('active'); }
    });
  }, { rootMargin: '-15% 0px -75% 0px' });
  document.querySelectorAll('section[id]').forEach(function (s) { obs.observe(s); });
})();
"""

# Smiley mark (original, not the brand logo): white disc, green face.
_BRAND_MARK = (
    '<svg width="44" height="44" viewBox="0 0 46 46" aria-hidden="true">'
    '<circle cx="23" cy="23" r="22" fill="#ffffff"/>'
    f'<circle cx="16" cy="18" r="2.6" fill="{GREEN_DARK}"/><circle cx="30" cy="18" r="2.6" fill="{GREEN_DARK}"/>'
    f'<path d="M12 27 Q23 38 34 27" stroke="{GREEN}" stroke-width="3.4" fill="none" stroke-linecap="round"/>'
    "</svg>"
)


def _format_generated(generated_at: str) -> str:
    """ISO timestamp -> '04 Dec 2026, 20:29 UTC' (falls back to the raw text)."""
    try:
        return datetime.fromisoformat(generated_at).strftime("%d %b %Y, %H:%M UTC")
    except ValueError:
        return generated_at


def _split_title(fig: go.Figure) -> tuple[str, str]:
    """(heading, subtitle) from a figure's Plotly title; both HTML-escaped."""
    text = fig.layout.title.text if fig.layout.title is not None else None
    if not text:
        return "", ""
    main, _, sub = text.partition("<br>")
    main = html.unescape(re.sub(r"<[^>]+>", "", main)).strip()
    sub = html.unescape(re.sub(r"<[^>]+>", "", sub)).strip()
    return html.escape(main), html.escape(sub)


def _render_item(
    item: Any, plotly_inlined: bool, in_panel: bool = False
) -> tuple[str, bool]:
    """Render one section item; returns (html_fragment, plotly_inlined)."""
    if isinstance(item, str):
        return item, plotly_inlined
    if isinstance(item, tuple) and item and item[0] == "panel":
        _, heading, meta, sub_items = item
        inner: list[str] = [f"<h3>{html.escape(heading)}</h3>"]
        if meta:
            inner.append(f'<div class="meta">{html.escape(meta)}</div>')
        for sub in sub_items:
            frag, plotly_inlined = _render_item(sub, plotly_inlined, in_panel=True)
            inner.append(frag)
        return f'<div class="panel">{"".join(inner)}</div>', plotly_inlined
    if item is not None:
        item.update_layout(template=_PLOTLY_TEMPLATE)
        heading, sub = _split_title(item)
        item.update_layout(title=None)
        head = ""
        if heading:
            head = (
                f'<div class="chart-head"><h4>{heading}</h4>'
                + (f"<p>{sub}</p>" if sub else "")
                + "</div>"
            )
        plot = item.to_html(
            full_html=False,
            include_plotlyjs=(not plotly_inlined),
            config=_PLOTLY_CONFIG,
        )
        cls = "chart in-panel" if in_panel else "chart card"
        return f'<div class="{cls}">{head}{plot}</div>', True
    return "", plotly_inlined


def assemble_html(
    title: str,
    generated_at: str,
    sections: list[tuple[str, str, list[Any]]],
    hero: str = "",
) -> str:
    """Assemble sections into one self-contained dashboard page.

    Each section is ``(heading, intro_html, items)``. Items are Plotly
    figures, raw HTML strings, or ``("panel", heading, meta, [items...])``
    tuples rendered as cards inside a two-column grid wrapper. ``hero`` is an
    optional HTML fragment (see ``hero_html``) shown in the header band.
    plotly.js is inlined exactly once, in the first figure of the page.
    """
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{html.escape(title)}</title>",
        f"<style>{_PAGE_CSS}</style>",
        "</head><body>",
        '<header><div class="head-inner">'
        f'<div class="brand">{_BRAND_MARK}<div><h1>{html.escape(title)}</h1>'
        f'<p class="tagline">Happy Hours Market · Workstream 1: data quality &amp; availability · Generated {html.escape(_format_generated(generated_at))}</p></div></div>'
        f"{hero}</div></header>",
        "<main>",
    ]
    plotly_inlined = False
    nav_links = "".join(
        f'<a href="#section-{index}">{html.escape(heading)}</a>'
        for index, (heading, _, _) in enumerate(sections)
    )
    parts.append(
        f'<nav class="section-nav" aria-label="Report sections">'
        f'<span class="section-nav-label">Jump to</span>{nav_links}</nav>'
    )
    for index, (heading, intro, items) in enumerate(sections):
        parts.append(
            f'<section id="section-{index}" aria-labelledby="section-title-{index}">'
        )
        parts.append(f'<h2 id="section-title-{index}">{html.escape(heading)}</h2>')
        if intro:
            parts.append(f'<p class="note">{intro}</p>')
        # Wrap consecutive panels in a grid for a dashboard look.
        rendered: list[str] = []
        panel_buf: list[str] = []

        def flush_panels() -> None:
            if panel_buf:
                rendered.append(f'<div class="grid2">{"".join(panel_buf)}</div>')
                panel_buf.clear()

        for item in items:
            if isinstance(item, tuple) and item and item[0] == "panel":
                frag, plotly_inlined = _render_item(item, plotly_inlined)
                panel_buf.append(frag)
            else:
                flush_panels()
                frag, plotly_inlined = _render_item(item, plotly_inlined)
                rendered.append(frag)
        flush_panels()
        parts.extend(rendered)
        parts.append("</section>")
    parts.append("</main>")
    parts.append(
        "<footer><b>Confidential.</b> Contains private Happy Hours Market data, for the INFOH423 "
        "project only — do not share or republish.</footer>"
    )
    parts.append(f"<script>{_SCROLLSPY_JS}</script>")
    parts.append("</body></html>")
    return "\n".join(parts)
