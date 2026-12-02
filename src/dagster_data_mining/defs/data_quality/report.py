"""HTML data-quality dashboard builders for workstream 1.

Pure functions: they take the raw/clean DataFrames plus the per-rule issue
counts recorded by the ``clean_*`` assets (``dq_issues_*.json``) and return
Plotly figures / HTML fragments. The ``data_quality_dashboard`` asset
assembles them into one self-contained HTML file (plotly.js is inlined in
the first figure, so the file also works offline).

Page design: a single dashboard-style page — KPI cards up top, per-table
panels in a two-column grid, no data tables, plotly modebar hidden.
"""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dagster_data_mining.defs.data_quality.data_quality import (
    AVAILABILITY_STATUS_ORDER,
    CATEGORY_COLORS,
    CATEGORY_LABELS,
    category_totals,
    rule_category,
    rule_label,
)
from dagster_data_mining.load_config import settings

STATUS_COLORS = {
    "Sales with Stock Remaining": "#2ca02c",
    "No Sales / Stock Remaining": "#ff7f0e",
    "Sold Out (Censored Demand)": "#d62728",
    "No Stock": "#636363",
    "Unknown Stock": "#9467bd",
}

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
}

_PLOTLY_CONFIG = {"displayModeBar": False}

_SKIP_KEYS = {"rows_before", "rows_after", "rows_removed_total"}


def pretty(name: str) -> str:
    """Human-readable label for a dataset key."""
    return PRETTY_NAMES.get(name, name.replace("_", " ").title())


def profile_raw_table(df: pd.DataFrame, key_cols: list[str]) -> dict[str, Any]:
    """Basic quality profile of a raw table: size, missingness, duplicate keys."""
    missing = df.isna().sum()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_key_rows": int(df.duplicated(subset=key_cols).sum()),
        "missing_per_column": {c: int(v) for c, v in missing.items()},
    }


# ---------------------------------------------------------------------------
# Small HTML building blocks (KPI cards, stat chips, panels)
# ---------------------------------------------------------------------------


def kpi_cards_html(overview: list[dict[str, Any]]) -> str:
    """Row of KPI cards: one per dataset, raw -> clean rows and % removed."""
    cards = []
    for r in overview:
        removed_cls = "down" if r["rows_removed"] > 0 else "up"
        removed_txt = (
            f"−{r['rows_removed']:,} rows ({r['pct_removed']:.2f}%) removed"
            if r["rows_removed"] > 0
            else "no rows removed"
        )
        cards.append(
            f'<div class="kpi-card">'
            f'<div class="name">{html.escape(pretty(r["dataset"]))}</div>'
            f'<div class="big">{r["rows_after"]:,}</div>'
            f'<div class="sub">clean rows, from {r["rows_before"]:,} raw</div>'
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


# ---------------------------------------------------------------------------
# Cleaning-effect figures
# ---------------------------------------------------------------------------


def category_chips_html(issues: dict[str, Any]) -> str:
    """Inline stat chips: Removed / Aggregated / Corrected rows affected.

    These are sums of per-rule counts and can overlap (one row may trigger
    several rules); the true unique row reduction is the KPI card's
    "rows removed".
    """
    totals = category_totals(issues)
    parts = []
    for cat in ("removed", "aggregated", "corrected"):
        parts.append(
            f'<div class="stat"><div class="stat-num" style="color:{CATEGORY_COLORS[cat]}">'
            f'{totals[cat]:,}</div><div class="stat-label">{CATEGORY_LABELS[cat].lower()}'
            f" rows affected (rules overlap)"
            f"</div></div>"
        )
    return "".join(parts)


def info_notes_html(issues: dict[str, Any]) -> str:
    """Small text line listing audit-only counts (conflicts, imputations, ...)."""
    items = [
        f"{rule_label(k)}: {int(v):,}"
        for k, v in issues.items()
        if k not in _SKIP_KEYS
        and isinstance(v, (int, np.integer))
        and int(v) > 0
        and rule_category(k) == "info"
    ]
    if not items:
        return ""
    return f'<p class="note">Audit counts (no rows changed by these): {" · ".join(items)}</p>'


def validation_section_html(validation: pd.DataFrame) -> str:
    """Post-cleaning validation results as colored status lines (no table)."""
    lines = []
    for dataset, grp in validation.groupby("dataset", sort=True):
        failed = grp[~grp["passed"]]
        label = pretty(dataset)
        if failed.empty:
            lines.append(
                f'<div class="stat"><span class="status-ok">PASS</span>'
                f'<div class="stat-label">{html.escape(label)} — all {len(grp)} checks passed</div></div>'
            )
        else:
            detail = ", ".join(
                f"{r['check']}={r['failing_rows']:,}" for _, r in failed.iterrows()
            )
            lines.append(
                f'<div class="stat"><span class="status-watch">FAIL</span>'
                f'<div class="stat-label">{html.escape(label)} — {detail}</div></div>'
            )
    return "".join(lines)


def fig_cleaning_rules(issues: dict[str, Any]) -> go.Figure | None:
    """Bar chart of rows affected per cleaning rule, colored by operation type.

    Audit-only counts ("info") are excluded from the chart; residual
    missingness is shown in the "Quality after cleaning" section instead.
    Log scale on the value axis when counts span a wide range, so small rules
    stay visible next to large ones.
    """
    rows = [
        {"rule": rule_label(k), "rows": int(v), "cat": rule_category(k)}
        for k, v in issues.items()
        if k not in _SKIP_KEYS
        and isinstance(v, (int, np.integer))
        and int(v) > 0
        and rule_category(k) != "info"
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
        log_x=log_x,
    )
    fig.update_traces(textposition="auto", textfont_size=11)
    fig.update_layout(
        height=max(220, 26 * len(df) + 110),
        margin=dict(l=10, r=60, t=46, b=40),
        legend=dict(title="operation", orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    if log_x:
        fig.update_xaxes(
            type="log",
            tickmode="array",
            tickvals=[1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000],
            ticktext=["1", "10", "100", "1k", "10k", "100k", "1M", "10M"],
        )
    return fig


def interpretation_html(
    overview: list[dict[str, Any]],
    clean_profiles: dict[str, dict[str, Any]],
    issues_by_dataset: dict[str, dict[str, Any]],
) -> str:
    """Short plain-language bullets per dataset, for the operations team."""
    bullets = []
    for r in overview:
        name = r["dataset"]
        label = pretty(name)
        removed, pct = r["rows_removed"], r["pct_removed"]
        issues = issues_by_dataset.get(name, {})
        ops = {
            k: int(v)
            for k, v in issues.items()
            if k not in _SKIP_KEYS
            and isinstance(v, (int, np.integer))
            and int(v) > 0
            and rule_category(k) != "info"
        }
        top = max(ops, key=ops.get) if ops else None
        parts = [f"<b>{html.escape(label)}</b>: {removed:,} rows removed ({pct:.2f}%)"]
        if top is not None:
            parts.append(f"main operation: {rule_label(top)} ({ops[top]:,})")
        prof = clean_profiles.get(name)
        if prof:
            residual_missing = sum(prof["missing_per_column"].values())
            residual_dups = prof["duplicate_key_rows"]
            if residual_missing or residual_dups:
                bits = []
                if residual_missing:
                    bits.append(f"{residual_missing:,} missing values remain")
                if residual_dups:
                    bits.append(f"{residual_dups:,} duplicate keys remain")
                parts.append("; ".join(bits) + " — see “Quality after cleaning”")
            else:
                parts.append("no missing values or duplicate keys remain")
        bullets.append(f"<li>{' — '.join(parts)}.</li>")
    return f'<ul class="interp">{"".join(bullets)}</ul>'


# ---------------------------------------------------------------------------
# Raw-table quality figures
# ---------------------------------------------------------------------------


def fig_missing_per_column(
    df: pd.DataFrame, title: str = "Columns with missing values"
) -> go.Figure | None:
    """Bar chart of missing values, only for columns that actually have any.

    Returns None when no column has missing values, so the caller can show a
    "no missing values" note instead.
    """
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=True)
    if miss.empty:
        return None
    pct = (miss / len(df) * 100).round(2)
    fig = px.bar(
        x=miss.values,
        y=miss.index,
        orientation="h",
        labels={"x": "rows missing", "y": ""},
        title=title,
        text=[f"{c:,} ({p}%)" for c, p in zip(miss.values, pct.values)],
        custom_data=[pct.values],
    )
    fig.update_traces(textposition="auto", textfont_size=11)
    fig.update_layout(
        height=max(180, 26 * len(miss) + 90),
        margin=dict(l=10, r=90, t=50, b=40),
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


def _status_bar(counts: pd.Series, unit_label: str, title: str) -> go.Figure:
    """Horizontal-count bar chart with count AND percentage per status."""
    total = int(counts.sum()) or 1
    fig = px.bar(
        x=counts.values,
        y=counts.index,
        orientation="h",
        color=counts.index,
        color_discrete_map=STATUS_COLORS,
        labels={"x": unit_label, "y": "status"},
        title=f"{title} — {int(counts.sum()):,} observed {unit_label} (count and % of total)",
        text=[f"{v:,} · {100 * v / total:.1f}%" for v in counts.values],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=max(300, 30 * len(counts) + 130), showlegend=False)
    return fig


def availability_stats_html(avail: pd.DataFrame, branch: pd.DataFrame) -> str:
    """Header KPI chips for the availability section + the coverage limitation note."""
    stats = [
        (f"{len(avail):,}", "observed product-days"),
        (
            f"{avail['snapshot_date'].min().date()} → {avail['snapshot_date'].max().date()}",
            "date range",
        ),
        (f"{avail['ean_code'].nunique():,}", "distinct products (EANs)"),
        (f"{branch['shop_branch'].nunique():,}", "shop branches"),
        (
            f"{int(avail['stock_data_incomplete'].sum()):,}",
            "product-days with UNKNOWN stock (source values missing/imputed)",
        ),
        (
            f"{int(avail['stock_unbalanced'].sum()):,}",
            "product-days flagged unbalanced (start ≠ sold + end)",
        ),
    ]
    chips = "".join(
        f'<div class="kpi-card"><div class="big" style="font-size:19px">{value}</div>'
        f'<div class="sub">{html.escape(label)}</div></div>'
        for value, label in stats
    )
    note = (
        '<p class="note" style="margin-top:12px">Only product-days present in the snapshots are '
        "observed: a product with no snapshot row on a date has no row here, and that absence "
        "cannot be distinguished from the product not being listed on the app that day. "
        "Statuses describe observed stock and sales, not inferred demand: <b>No Stock</b> is a "
        "recorded zero starting stock, <b>Unknown Stock</b> means the stock fields were missing "
        "in the source data.</p>"
    )
    return f'<div class="kpi-grid">{chips}</div>{note}'


def fig_status_counts(availability: pd.DataFrame) -> go.Figure:
    """Product-day status distribution with counts and percentages."""
    return _status_bar(
        _status_counts(availability),
        "product-days",
        "Status distribution (product-days)",
    )


def fig_branch_status_counts(branch: pd.DataFrame) -> go.Figure:
    """Branch-day status distribution — what the product-day aggregate hides."""
    return _status_bar(
        _status_counts(branch), "branch-days", "Status distribution (branch-days)"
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
    fig = px.area(
        share,
        labels={
            "snapshot_date": "week",
            "value": "share of product-days (%)",
            "status": "status",
        },
        title="Status share over time (weekly) — read together with the coverage chart below",
        color_discrete_map=STATUS_COLORS,
    )
    fig.update_layout(height=420, yaxis_title="share of product-days (%)")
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
        marker_color="#93c5fd",
    )
    fig.add_scatter(
        x=wk["snapshot_date"],
        y=wk["distinct_products"],
        name="distinct products (EANs)",
        mode="lines",
        line=dict(color="#1d4ed8"),
        yaxis="y2",
    )
    fig.update_layout(
        title="Snapshot coverage per week — observed product-days and distinct products",
        height=340,
        legend=dict(orientation="h", y=-0.28),
    )
    fig.update_yaxes(title_text="product-days", secondary_y=False)
    fig.update_yaxes(title_text="distinct products", secondary_y=True)
    return fig


def fig_stock_flow_over_time(availability: pd.DataFrame) -> go.Figure:
    """Weekly units SOLD (sum) vs AVERAGE DAILY start/end stock levels.

    Start/end stock are daily stock LEVELS, not flows: summing them across a
    week would count the same inventory once per day. Units sold are a flow
    and are summed; stock levels are averaged within each week.
    """
    res = availability.set_index("snapshot_date").resample("W")
    sold = res["units_sold"].sum()
    start_avg = res["start_stock"].mean()
    end_avg = res["end_stock"].mean()
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=(
            "Weekly units sold (sum)",
            "Average daily stock level within the week",
        ),
    )
    fig.add_bar(
        x=sold.index,
        y=sold.values,
        name="units sold",
        marker_color="#2ca02c",
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=start_avg.index,
        y=start_avg.values,
        mode="lines",
        name="avg start-of-day stock",
        line=dict(color="#1d4ed8"),
        row=2,
        col=1,
    )
    fig.add_scatter(
        x=end_avg.index,
        y=end_avg.values,
        mode="lines",
        name="avg end-of-day stock",
        line=dict(color="#d62728"),
        row=2,
        col=1,
    )
    fig.update_layout(
        height=580,
        title_text="Weekly sales and average daily stock levels (stock levels are averaged, not summed)",
    )
    return fig


def fig_sellthrough_by_category(
    availability: pd.DataFrame, top_n: int | None = None
) -> go.Figure:
    """Stock-weighted DAILY sell-through ratio per category (top N by stock volume).

    ratio = sum(units_sold) / sum(start_stock) over observed product-days.
    Because each product appears on many days, the denominator counts daily
    starting stock repeatedly — this is NOT the share of one batch that was
    eventually sold.
    """
    if top_n is None:
        top_n = settings.data_quality.availability_sellthrough_top_n
    cat = availability.groupby("main_category", dropna=False).agg(
        sold=("units_sold", "sum"),
        start=("start_stock", "sum"),
        product_days=("ean_code", "size"),
    )
    cat = cat[cat["start"] > 0].sort_values("start", ascending=False).head(top_n)
    cat["ratio_pct"] = 100 * cat["sold"] / cat["start"]
    cat = cat.sort_values("ratio_pct", ascending=True)
    text = [
        f"{r.ratio_pct:.1f}% · {int(r.product_days):,} product-days"
        for r in cat.itertuples()
    ]
    fig = px.bar(
        x=cat["ratio_pct"],
        y=cat.index,
        orientation="h",
        labels={"x": "daily sell-through ratio (%)", "y": "main category"},
        title=(
            f"Daily sell-through ratio by category — top {top_n} by stock volume"
            "<br><sup>ratio = Σ units sold / Σ starting stock over observed product-days "
            "(stock-weighted daily ratio, not the share of one batch sold)</sup>"
        ),
        text=text,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=max(300, 26 * len(cat) + 150))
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
    text = [
        f"{r.rate_pct:.1f}% ({int(r.bad):,}/{int(r.total):,} product-days)"
        for r in g.itertuples()
    ]
    fig = px.bar(
        x=g["rate_pct"],
        y=g.index,
        orientation="h",
        labels={"x": "share of the concept's product-days (%)", "y": "product concept"},
        title=(
            f"No-stock & unknown-stock hotspots — top {top_n} concepts by rate "
            f"(concepts with ≥ {min_product_days} observed product-days)"
        ),
        text=text,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=max(300, 26 * len(g) + 130))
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
    fig = px.histogram(
        x=disc,
        nbins=50,
        labels={"x": "discount vs old price (%)", "y": "product-days"},
        title=f"Discount depth distribution on listed product-days{sampled_note} — n={n:,}, median {median:.1f}%",
    )
    if n:
        fig.add_vline(
            x=median,
            line_dash="dash",
            line_color="#111827",
            annotation_text=f"median {median:.1f}%",
        )
    fig.update_layout(height=380)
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
        title=(
            f"Discount depth by category — top {top_n} categories "
            "(prices averaged across branches before the discount)"
        ),
        points=False,
    )
    fig.update_layout(height=420, xaxis_tickangle=-30)
    return fig


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------

_PAGE_CSS = """
body { font-family: -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
       margin: 0; background: #eef1f5; color: #1f2937; }
header { background: #111827; color: #fff; padding: 18px 32px; }
header h1 { margin: 0 0 4px 0; font-size: 22px; }
header p { margin: 0; color: #9ca3af; font-size: 13px; }
main { padding: 20px 32px 56px 32px; max-width: 1240px; margin: 0 auto; }
section { background: #fff; border: 1px solid #e5e7eb; border-radius: 10px;
          padding: 18px 22px; margin-bottom: 24px;
          box-shadow: 0 1px 2px rgba(16,24,40,.05); }
h2 { margin: 0 0 4px 0; font-size: 18px; border-bottom: 2px solid #2563eb; padding-bottom: 8px; }
h3 { font-size: 14px; color: #374151; margin: 0 0 6px 0; }
.note { color: #6b7280; font-size: 13px; margin: 4px 0 12px 0; }
.ok { color: #15803d; font-size: 13px; font-weight: 600; margin: 6px 0; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
            gap: 14px; margin-top: 14px; }
.kpi-card { background: #f8fafc; border: 1px solid #e5e7eb; border-radius: 10px;
            padding: 14px 16px; }
.kpi-card .name { font-size: 12px; color: #6b7280; text-transform: uppercase;
                  letter-spacing: .05em; font-weight: 600; }
.kpi-card .big { font-size: 28px; font-weight: 700; margin: 6px 0 2px; color: #111827; }
.kpi-card .sub { font-size: 13px; color: #6b7280; }
.kpi-card .down { color: #b91c1c; font-weight: 600; }
.kpi-card .up { color: #15803d; font-weight: 600; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 6px; }
.panel { background: #f8fafc; border: 1px solid #e5e7eb; border-radius: 10px;
         padding: 12px 14px; }
.panel h3 { margin-bottom: 2px; }
.panel .meta { font-size: 12px; color: #6b7280; margin-bottom: 8px; }
.stat { display: flex; align-items: baseline; gap: 10px; margin: 6px 0 2px; }
.stat-num { font-size: 24px; font-weight: 700; color: #b91c1c; }
.stat-num.zero { color: #15803d; }
.stat-label { font-size: 12px; color: #6b7280; }
ul.interp { margin: 10px 0 4px 0; padding-left: 20px; font-size: 14px; line-height: 1.7; }
.status-ok { color: #15803d; font-weight: 600; font-size: 12px; }
.status-watch { color: #b45309; font-weight: 600; font-size: 12px; }
.js-plotly-plot .plotly .modebar { display: none; }
@media (max-width: 1050px) { .grid2 { grid-template-columns: 1fr; } }
"""


def _render_item(item: Any, plotly_inlined: bool) -> tuple[str, bool]:
    """Render one section item; returns (html_fragment, plotly_inlined)."""
    if isinstance(item, str):
        return item, plotly_inlined
    if isinstance(item, tuple) and item and item[0] == "panel":
        _, heading, meta, sub_items = item
        inner: list[str] = [f"<h3>{html.escape(heading)}</h3>"]
        if meta:
            inner.append(f'<div class="meta">{html.escape(meta)}</div>')
        for sub in sub_items:
            frag, plotly_inlined = _render_item(sub, plotly_inlined)
            inner.append(frag)
        return f'<div class="panel">{"".join(inner)}</div>', plotly_inlined
    if item is not None:
        return (
            item.to_html(
                full_html=False,
                include_plotlyjs=(not plotly_inlined),
                config=_PLOTLY_CONFIG,
            ),
            True,
        )
    return "", plotly_inlined


def assemble_html(
    title: str,
    generated_at: str,
    sections: list[tuple[str, str, list[Any]]],
) -> str:
    """Assemble sections into one self-contained dashboard page.

    Each section is ``(heading, intro_html, items)``. Items are Plotly
    figures, raw HTML strings, or ``("panel", heading, meta, [items...])``
    tuples rendered as cards inside a two-column grid wrapper. plotly.js is
    inlined exactly once, in the first figure of the page.
    """
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>{html.escape(title)}</title>",
        f"<style>{_PAGE_CSS}</style>",
        "</head><body>",
        f"<header><h1>{html.escape(title)}</h1>"
        f"<p>Generated {html.escape(generated_at)} · Happy Hours Market — workstream 1 (data quality &amp; availability)</p></header>",
        "<main>",
    ]
    plotly_inlined = False
    for heading, intro, items in sections:
        parts.append("<section>")
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        if intro:
            parts.append(f'<p class="note">{intro}</p>')
        # Wrap panels in a grid for a dashboard look.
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
    parts.append("</main></body></html>")
    return "\n".join(parts)
