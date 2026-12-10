"""Combined demand-outlook dashboard: pickup-point regression + category classification.

One self-contained HTML report that puts the two production models side by side:

* **Pickup-point regressor** (``pickup_point``, served by ``infer_forecast``):
  how many units each pickup point is forecast to sell per day over the
  ``[inference].horizon_days`` horizon (``forecast_xgboost`` per
  ``pickup_point`` x ``date``).
* **Main-category demand classifier** (``demand_classification_main_category``,
  served by ``infer_demand_classification``): the demand class
  (Low/Medium/High/...) of each main category per day, with per-class
  probabilities (``predicted_class`` + ``p_<class>`` per ``main_category`` x
  ``date``), for both the ``global`` and ``per_series`` variants.

The business view joins the two with the RECENT ACTUAL pickup_point x
main_category sales mix (last ``mix_window_days`` of ``prep_daily_sales``):
the regressor says WHERE the volume will be, the classifier says WHAT will be
in demand, and the historical mix says how to split each pickup point's
forecast across categories (staffing / replenishment per point).

Model quality is shown next to the forecasts so the numbers can be checked at
a glance: the regressor's holdout WAPE/MAE and the classifier's holdout
accuracy/F1 are read from the model-store metadata sidecars (``latest.json``
pointers — no joblib load).

Outputs (per run + stable copies, same convention as the data-quality
dashboard):

* ``<sales_forecasting_output_dir>/runs/<run>/outlook_dashboard/demand_outlook_dashboard.html``
* ``<sales_forecasting_output_dir>/demand_outlook_dashboard.html`` (latest)
* ``<sales_forecasting_output_dir>/demand_outlook_dashboard_latest.json`` (KPIs
  + model versions + paths, for programmatic checks)
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dagster import AssetExecutionContext, Output, asset

from dagster_data_mining.defs.sales_forecasting.assets import (
    _output_dir,
    _run_stamp,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

PP_GRAIN = "pickup_point"
CATEGORY_GRAIN = "main_category"
# Days of recent actuals used for the pickup_point x main_category mix.
MIX_WINDOW_DAYS = 28
# Discrete colors per demand class (lowest -> highest demand).
CLASS_COLORS = ["#2ca02c", "#bcbd22", "#ff7f0e", "#d62728", "#7f0000"]
# Colors are matched by CLASS NAME, not position: a 3-class grain (pickup_point)
# must still show Low=green, Normal=orange, High=red, not the positional
# palette which would shift Normal to yellow and High to orange.
CLASS_COLORS_BY_NAME = {
    "Low (green)": "#2ca02c",
    "Normal (orange)": "#ff7f0e",
    "High (red)": "#d62728",
    "Very high (dark red)": "#7f0000",
}


def _class_color(name: str, position: int) -> str:
    """Color for a demand-class name; positional palette as fallback."""
    return CLASS_COLORS_BY_NAME.get(name, CLASS_COLORS[position % len(CLASS_COLORS)])


def _pp_label(code: Any) -> str:
    """Human-readable pickup-point label from config (raw code if unmapped)."""
    return settings.forecasting.pickup_point_label(code)


# ---------------------------------------------------------------------------
# Extraction helpers (pure: dict/DataFrame in, DataFrame out)
# ---------------------------------------------------------------------------

def extract_pp_forecasts(infer_forecast_value: dict[str, Any]) -> pd.DataFrame:
    """Pickup-point regression predictions from the ``infer_forecast`` output."""
    models = infer_forecast_value.get("models", {})
    entry = models.get(PP_GRAIN)
    if not entry or "predictions" not in entry:
        raise ValueError(
            f"infer_forecast has no '{PP_GRAIN}' predictions; "
            "materialize infer_forecast with pickup_point in models_to_train"
        )
    preds = entry["predictions"][["date", PP_GRAIN, "forecast_xgboost"]].copy()
    preds["date"] = pd.to_datetime(preds["date"])
    return preds


def extract_category_classes(
    infer_clf_value: dict[str, Any], grain: str = CATEGORY_GRAIN
) -> dict[str, pd.DataFrame]:
    """Per-variant classification predictions from ``infer_demand_classification``."""
    grains = infer_clf_value.get("grains", {})
    entry = grains.get(grain, {})
    out: dict[str, pd.DataFrame] = {}
    for variant, res in entry.items():
        if "predictions" not in res:
            continue
        df = res["predictions"].copy()
        df["date"] = pd.to_datetime(df["date"])
        out[variant] = df
    if not out:
        raise ValueError(
            f"infer_demand_classification has no '{grain}' predictions; "
            f"materialize it with '{grain}' in classification.grains"
        )
    return out


def recent_pp_category_mix(
    daily_sales: pd.DataFrame, window_days: int = MIX_WINDOW_DAYS
) -> pd.DataFrame:
    """Actual units per pickup_point x main_category over the last ``window_days``.

    Returns one row per (pickup_point, main_category) with ``units`` and the
    ``share`` of that category within its pickup point, plus per-pickup-point
    totals in ``pp_units`` (repeated) — the "what sells where" split used to
    allocate each point's forecast across categories.
    """
    df = daily_sales.copy()
    df["date"] = pd.to_datetime(df["date"])
    cutoff = df["date"].max() - pd.Timedelta(days=window_days - 1)
    df = df[df["date"] >= cutoff]
    mix = (
        df.groupby([PP_GRAIN, "main_category"], observed=True)["units_sold"]
        .sum()
        .reset_index()
        .rename(columns={"units_sold": "units"})
    )
    pp_totals = mix.groupby(PP_GRAIN, observed=True)["units"].transform("sum")
    mix["share"] = mix["units"] / pp_totals.clip(lower=1)
    mix["pp_units"] = pp_totals
    return mix.sort_values([PP_GRAIN, "units"], ascending=[True, False])


def read_model_quality() -> dict[str, Any]:
    """Holdout quality of the served model versions, from model-store metadata.

    Reads only the JSON sidecars via the ``latest.json`` pointers — the joblib
    payloads are never loaded. Missing models are reported as ``None`` so the
    dashboard still renders.
    """
    quality: dict[str, Any] = {"regressor": None, "classifiers": {}}
    root = settings.paths.model_storage_dir

    def _latest_metadata(model_name: str) -> dict[str, Any] | None:
        pointer_file = root / model_name / "latest.json"
        if not pointer_file.exists():
            return None
        pointer = json.loads(pointer_file.read_text(encoding="utf-8"))
        meta_file = root / model_name / pointer["metadata_file"]
        if not meta_file.exists():
            return None
        return json.loads(meta_file.read_text(encoding="utf-8"))

    reg = _latest_metadata(PP_GRAIN)
    if reg is not None:
        quality["regressor"] = {
            "model_name": PP_GRAIN,
            "version": reg.get("version"),
            "holdout": reg.get("targets", {}).get("point", {}).get("holdout_metrics"),
            "data_end": reg.get("data", {}).get("end_date"),
        }
    for variant in ("global", "per_series"):
        name = f"demand_classification_{CATEGORY_GRAIN}"
        if variant != "global":
            name = f"{name}_per_series"
        meta = _latest_metadata(name)
        if meta is not None:
            quality["classifiers"][variant] = {
                "model_name": name,
                "version": meta.get("version"),
                "metrics": meta.get("metrics"),
                "class_names": meta.get("class_names"),
                "data_end": meta.get("data", {}).get("end_date"),
            }
    return quality


# ---------------------------------------------------------------------------
# Figure builders (pure: DataFrame in, plotly Figure out)
# ---------------------------------------------------------------------------

def _total_daily_forecast_fig(pp: pd.DataFrame) -> go.Figure:
    daily = pp.groupby("date", observed=True)["forecast_xgboost"].sum()
    fig = go.Figure(
        go.Bar(x=daily.index, y=daily.values, marker_color="#1f77b4",
               text=daily.values.round(0), textposition="outside")
    )
    fig.update_layout(
        title="Total forecast units per day (all pickup points, regressor)",
        xaxis_title="date", yaxis_title="forecast units", template="plotly_white",
        height=320,
    )
    return fig


def _expected_demand_per_day_fig(clf: pd.DataFrame) -> go.Figure:
    """Total expected demand per forecast day, all categories summed.

    Uses the ``predicted_units`` column emitted by inference (probability-
    weighted midpoints of each category's demand-class bins).
    """
    daily = clf.groupby("date", observed=True)["predicted_units"].sum()
    fig = go.Figure(
        go.Bar(x=daily.index, y=daily.values, marker_color="#9467bd",
               text=daily.values.round(0), textposition="outside")
    )
    fig.update_layout(
        title="Expected demand per day — all main categories summed "
              "(class-weighted units from the classifier)",
        xaxis_title="date", yaxis_title="expected units", template="plotly_white",
        height=320,
    )
    return fig


def _top_pickup_points_fig(pp: pd.DataFrame, top_n: int = 10) -> go.Figure:
    totals = (
        pp.groupby(PP_GRAIN, observed=True)["forecast_xgboost"].sum()
        .sort_values(ascending=False).head(top_n)
    )
    totals.index = [_pp_label(i) for i in totals.index]
    fig = go.Figure(
        go.Bar(y=totals.index[::-1], x=totals.values[::-1], orientation="h",
               marker_color="#1f77b4", text=totals.values[::-1].round(0),
               textposition="outside")
    )
    fig.update_layout(
        title=f"Top {len(totals)} pickup points by forecast units over the horizon",
        xaxis_title="forecast units (horizon total)", template="plotly_white",
        height=max(280, 26 * len(totals) + 90),
    )
    return fig


def _pp_date_heatmap_fig(pp: pd.DataFrame) -> go.Figure:
    pivot = pp.pivot_table(
        index=PP_GRAIN, columns="date", values="forecast_xgboost", observed=True
    )
    pivot = pivot.sort_values(by=pivot.columns[0], ascending=False)
    pivot.index = [_pp_label(i) for i in pivot.index]
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values, x=[f"{d:%Y-%m-%d}" for d in pivot.columns],
            y=pivot.index, colorscale="Blues",
            hovertemplate="pickup point=%{y}<br>date=%{x}<br>forecast=%{z:.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Forecast units per pickup point x day (regressor)",
        xaxis_title="date", yaxis_title="pickup point", template="plotly_white",
        height=max(320, 24 * len(pivot) + 120),
    )
    return fig


def _class_heatmap_fig(
    clf: pd.DataFrame, class_names: list[str], title_variant: str,
    dimension: str = "main_category",
) -> go.Figure:
    pivot = clf.pivot_table(
        index=dimension, columns="date",
        values="predicted_class_id", observed=True,
    )
    n_classes = len(class_names)
    colorscale = [
        [i / max(n_classes - 1, 1), _class_color(class_names[i], i)]
        for i in range(n_classes)
    ]
    text = np.array(
        [[class_names[int(v)] if pd.notna(v) else "" for v in row] for row in pivot.values]
    )
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values, x=[f"{d:%Y-%m-%d}" for d in pivot.columns],
            y=pivot.index, zmin=0, zmax=n_classes - 1, colorscale=colorscale,
            text=text, texttemplate="%{text}",
            hovertemplate=f"{dimension}=%{{y}}<br>date=%{{x}}<br>class=%{{text}}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Predicted demand class per {dimension} x day ({title_variant} variant)",
        xaxis_title="date", yaxis_title=dimension, template="plotly_white",
        height=max(320, 26 * len(pivot) + 120),
    )
    return fig


def _class_share_fig(
    clf: pd.DataFrame, class_names: list[str], title_variant: str,
    label: str = "categories",
) -> go.Figure:
    counts = (
        clf.groupby(["date", "predicted_class"], observed=True)
        .size().unstack(fill_value=0)
        .reindex(columns=class_names, fill_value=0)
    )
    fig = go.Figure()
    for i, name in enumerate(class_names):
        fig.add_bar(
            x=[f"{d:%Y-%m-%d}" for d in counts.index], y=counts[name],
            name=name, marker_color=_class_color(name, i),
        )
    fig.update_layout(
        barmode="stack",
        title=f"Number of {label} per demand class per day ({title_variant} variant)",
        xaxis_title="date", yaxis_title=label, template="plotly_white",
        height=320, legend_title="class",
    )
    return fig


def _next_day_proba_fig(
    clf: pd.DataFrame, class_names: list[str], title_variant: str, top_n: int = 12
) -> go.Figure:
    """Stacked class probabilities for the first forecast day, top categories."""
    first_day = clf["date"].min()
    day = clf[clf["date"] == first_day].copy()
    proba_cols = [f"p_{name}" for name in class_names if f"p_{name}" in day.columns]
    day = day.sort_values(
        by=proba_cols[-1] if proba_cols else "predicted_class_id", ascending=False
    ).head(top_n)
    fig = go.Figure()
    for i, name in enumerate(class_names):
        proba = day[f"p_{name}"] if f"p_{name}" in day.columns else pd.Series(0.0, index=day.index)
        fig.add_bar(
            y=day["main_category"][::-1], x=proba[::-1], orientation="h",
            name=name, marker_color=_class_color(name, i),
        )
    fig.update_layout(
        barmode="stack",
        title=f"Class probabilities for {first_day:%Y-%m-%d} — top {len(day)} categories "
              f"({title_variant} variant)",
        xaxis_title="probability", yaxis_title="main category",
        template="plotly_white", height=max(300, 26 * len(day) + 110),
        legend_title="class", xaxis=dict(range=[0, 1]),
    )
    return fig


def _pp_category_mix_fig(mix: pd.DataFrame) -> go.Figure:
    pivot = mix.pivot_table(
        index=PP_GRAIN, columns="main_category", values="units", observed=True,
        fill_value=0,
    )
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
    pivot.index = [_pp_label(i) for i in pivot.index]
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values, x=pivot.columns, y=pivot.index, colorscale="Greens",
            hovertemplate="pickup point=%{y}<br>category=%{x}<br>units (last "
                          + str(MIX_WINDOW_DAYS) + "d)=%{z:.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Actual units per pickup point x main category (last {MIX_WINDOW_DAYS} days)",
        xaxis_title="main category", yaxis_title="pickup point",
        template="plotly_white", height=max(360, 24 * len(pivot) + 140),
    )
    return fig


# ---------------------------------------------------------------------------
# Combined business tables (pure)
# ---------------------------------------------------------------------------

def build_pickup_point_allocation(
    pp: pd.DataFrame, mix: pd.DataFrame, top_categories: int = 3
) -> pd.DataFrame:
    """Next-day forecast per pickup point split across its top actual categories.

    One row per pickup point: next-day forecast units, recent daily average,
    uplift ratio, and the top categories by recent share with the expected
    units (forecast x share) — the replenishment/staffing suggestion.
    """
    first_day = pp["date"].min()
    nxt = pp[pp["date"] == first_day].set_index(PP_GRAIN)["forecast_xgboost"]
    recent_daily = (
        mix.groupby(PP_GRAIN, observed=True)["pp_units"].first() / MIX_WINDOW_DAYS
    )
    rows = []
    for point in nxt.index:
        top = mix[mix[PP_GRAIN] == point].head(top_categories)
        rows.append(
            {
                "pickup_point": _pp_label(point),
                "forecast_units_next_day": round(float(nxt[point]), 1),
                "recent_daily_units": round(float(recent_daily.get(point, np.nan)), 1),
                "uplift_vs_recent": round(
                    float(nxt[point] / recent_daily[point]) if recent_daily.get(point) else np.nan, 2
                ),
                "top_categories": " | ".join(
                    f"{r.main_category} ({r.share:.0%} -> {r.share * nxt[point]:.0f} u)"
                    for r in top.itertuples()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("forecast_units_next_day", ascending=False)


def build_category_outlook(
    clf: pd.DataFrame, mix: pd.DataFrame, class_names: list[str], top_points: int = 3
) -> pd.DataFrame:
    """Next-day demand class per category with its main pickup points.

    One row per main category: predicted class + its probability for the first
    forecast day, recent daily units across all pickup points, and the top
    pickup points by recent share — where the high-demand categories sell.
    """
    first_day = clf["date"].min()
    day = clf[clf["date"] == first_day].set_index("main_category")
    cat_units = mix.groupby("main_category", observed=True)["units"].sum()
    has_units = "predicted_units" in day.columns
    rows = []
    for cat in day.index:
        p_col = f"p_{day.loc[cat, 'predicted_class']}"
        top = mix[mix["main_category"] == cat].nlargest(top_points, "share")
        row = {
            "main_category": cat,
            "predicted_class_next_day": day.loc[cat, "predicted_class"],
            "p_class": round(float(day.loc[cat, p_col]), 3) if p_col in day.columns else np.nan,
            "recent_daily_units": round(float(cat_units.get(cat, 0)) / MIX_WINDOW_DAYS, 1),
            "top_pickup_points": " | ".join(
                f"{_pp_label(r.pickup_point)} ({r.share:.0%})" for r in top.itertuples()
            ),
        }
        if has_units:
            row["predicted_units_next_day"] = round(float(day.loc[cat, "predicted_units"]), 1)
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(
        ["predicted_class_next_day", "recent_daily_units"],
        ascending=[False, False],
        key=lambda s: s.map({n: i for i, n in enumerate(class_names)})
        if s.name == "predicted_class_next_day" else s,
    )


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------

def _kpi_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>{sub_html}</div>'
    )


def _fig_div(fig: go.Figure, include_plotlyjs: bool) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=include_plotlyjs, div_id=None)


_CSS = """
body{font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;
margin:24px;color:#222;background:#fafafa}
h1{font-size:22px;margin-bottom:4px}
h2{font-size:17px;margin:28px 0 8px;border-bottom:2px solid #1f77b4;padding-bottom:4px}
h2.group{font-size:15px;margin:32px 0 4px;border-bottom:2px solid #888;color:#444;
background:#eef3f8;padding:6px 10px;border-radius:6px}
h3{font-size:14px;margin:16px 0 6px;color:#333}
.meta{color:#666;font-size:12px;margin-bottom:16px}
.kpis{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}
.kpi{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 16px;min-width:150px}
.kpi-label{font-size:11px;color:#666;text-transform:uppercase;letter-spacing:.04em}
.kpi-value{font-size:20px;font-weight:600;margin-top:2px}
.kpi-sub{font-size:11px;color:#888;margin-top:2px}
table{border-collapse:collapse;font-size:12px;background:#fff;margin:8px 0}
th,td{border:1px solid #ddd;padding:4px 8px;text-align:left}
th{background:#f0f4f8}
.alert{background:#fff4e5;border:1px solid #ff7f0e;border-radius:8px;
padding:8px 12px;margin:6px 0;font-size:13px}
.section{background:#fff;border:1px solid #e3e3e3;border-radius:8px;
padding:8px 16px 16px;margin:12px 0}
"""


def render_dashboard_html(
    *,
    kpis: list[tuple[str, str, str]],
    figures: list[tuple[str, go.Figure]],
    tables: list[tuple[str, pd.DataFrame]],
    alerts: list[str],
    meta_line: str,
) -> str:
    """Assemble one self-contained HTML page (plotly.js embedded once)."""
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>Demand outlook dashboard</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>Demand outlook — pickup points x main categories</h1>",
        f'<div class="meta">{meta_line}</div>',
        '<div class="kpis">' + "".join(_kpi_card(*k) for k in kpis) + "</div>",
    ]
    if alerts:
        parts.append("<h2>Attention</h2>")
        parts.extend(f'<div class="alert">{a}</div>' for a in alerts)
    plotlyjs_embedded = False
    for item in figures:
        # Entries are (title, fig) or (section, title, fig); a section label
        # renders a group header separating forecast vs. historical content.
        section = None
        if len(item) == 3:
            section, title, fig = item
        else:
            title, fig = item
        if section is not None:
            parts.append(f'<h2 class="group">{section}</h2>')
        parts.append(f'<div class="section"><h3>{title}</h3>')
        parts.append(_fig_div(fig, include_plotlyjs=not plotlyjs_embedded))
        plotlyjs_embedded = True
        parts.append("</div>")
    for item in tables:
        section = None
        if len(item) == 3:
            section, title, df = item
        else:
            title, df = item
        if section is not None:
            parts.append(f'<h2 class="group">{section}</h2>')
        parts.append(f'<div class="section"><h3>{title}</h3>')
        parts.append(df.to_html(index=False, escape=True, border=0))
        parts.append("</div>")
    parts.append("</body></html>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Asset
# ---------------------------------------------------------------------------

@asset(name="demand_outlook_dashboard", group_name="sales_forecasting")
def demand_outlook_dashboard(
    context: AssetExecutionContext,
    infer_forecast: dict[str, Any],
    infer_demand_classification: dict[str, Any],
    prep_daily_sales: dict[str, pd.DataFrame],
) -> Output[dict[str, Any]]:
    """Build the single combined demand-outlook HTML dashboard.

    Combines the served pickup-point regression forecasts (``infer_forecast``)
    with the served main-category demand classes (``infer_demand_classification``)
    and the recent actual pickup_point x main_category mix (``prep_daily_sales``),
    plus the holdout quality of the served model versions. Writes a per-run
    HTML under the run folder and refreshes the stable copy at
    ``<sales_forecasting_output_dir>/demand_outlook_dashboard.html``.
    """
    run_stamp = _run_stamp(context)
    output_dir = _output_dir(context)
    dash_dir = output_dir / "outlook_dashboard"
    dash_dir.mkdir(parents=True, exist_ok=True)

    try:
        pp = extract_pp_forecasts(infer_forecast)
    except ValueError:
        # No regressor served (model.models_to_train empty — classification is
        # the default output): render a classification-only outlook.
        pp = None
    variants = extract_category_classes(infer_demand_classification)
    primary = variants["global"] if "global" in variants else next(iter(variants.values()))
    # Pickup-point classifier predictions (same inference output, other grain);
    # absent when classification.grains does not include pickup_point.
    try:
        variants_pp = extract_category_classes(infer_demand_classification, grain=PP_GRAIN)
    except ValueError:
        variants_pp = {}
    primary_pp = (
        variants_pp.get("global") if "global" in variants_pp
        else (next(iter(variants_pp.values())) if variants_pp else None)
    )
    daily_sales = prep_daily_sales["daily_sales"]
    mix = (
        recent_pp_category_mix(daily_sales)
        if "main_category" in daily_sales.columns
        else pd.DataFrame(columns=[PP_GRAIN, "main_category", "units", "share", "pp_units"])
    )
    quality = read_model_quality()

    # Coverage check for the pickup-point label dictionary: warn about
    # observed codes with no label (they render as raw codes) and configured
    # labels that no longer exist in the data.
    observed_pp = set(daily_sales[PP_GRAIN].unique()) if PP_GRAIN in daily_sales.columns else set()
    if primary_pp is not None:
        observed_pp |= set(primary_pp[PP_GRAIN].unique())
    if pp is not None and len(pp):
        observed_pp |= set(pp[PP_GRAIN].unique())
    unmapped = sorted(observed_pp - set(settings.forecasting.pickup_point_labels))
    stale = sorted(set(settings.forecasting.pickup_point_labels) - observed_pp)
    if unmapped:
        logger.warning(
            "pickup-point codes without a label in forecasting.pickup_point_labels "
            "(shown as raw codes): %s", unmapped,
        )
    if stale:
        logger.info("pickup_point_labels entries not present in current data: %s", stale)

    # Class names come from the served predictions' own id->name mapping — the
    # same payload produced the p_<name> columns, so this always lines up with
    # them. Gaps (a class absent from the predictions) are filled from the
    # configured names for the grain (config is what training used), so colors
    # stay name-based even then.
    def _names_from_ids(id_name: dict[int, str], cfg_names: list[str]) -> list[str]:
        if not id_name:
            return list(cfg_names)
        return [
            id_name.get(i) or (cfg_names[i] if i < len(cfg_names) else f"class_{i}")
            for i in range(max(max(id_name) + 1, len(cfg_names)))
        ]

    id_name: dict[int, str] = {}
    for df in variants.values():
        for cid, cname in zip(df["predicted_class_id"], df["predicted_class"]):
            id_name[int(cid)] = cname
    class_names = _names_from_ids(id_name, settings.classification.classes_for(CATEGORY_GRAIN)[1])
    # Class names for the pickup-point classifier (its class count can differ
    # from main_category's, e.g. 3 vs 4).
    pp_class_names: list[str] = []
    if primary_pp is not None:
        pp_id_name = {}
        for df in variants_pp.values():
            for cid, cname in zip(df["predicted_class_id"], df["predicted_class"]):
                pp_id_name[int(cid)] = cname
        pp_class_names = _names_from_ids(pp_id_name, settings.classification.classes_for(PP_GRAIN)[1])

    has_regressor = pp is not None and len(pp)
    ref = pp if has_regressor else primary
    period = f"{ref['date'].min():%Y-%m-%d} to {ref['date'].max():%Y-%m-%d}"
    first_day = ref["date"].min()
    horizon_days = int(ref["date"].nunique())
    next_day_total = (
        float(pp.loc[pp["date"] == first_day, "forecast_xgboost"].sum())
        if has_regressor else float("nan")
    )
    horizon_total = float(pp["forecast_xgboost"].sum()) if has_regressor else float("nan")

    first_clf = primary[primary["date"] == primary["date"].min()]
    high_ids = set(range(len(class_names) - 2, len(class_names)))
    high_share = float(first_clf["predicted_class_id"].isin(high_ids).mean())

    agreement = None
    if len(variants) > 1:
        other = next(v for v in variants if v != "global") if "global" in variants \
            else next(iter(variants))
        merged = primary.merge(
            variants[other], on=["date", "main_category"], suffixes=("_a", "_b")
        )
        agreement = float(
            (merged["predicted_class_id_a"] == merged["predicted_class_id_b"]).mean()
        )

    reg = quality.get("regressor") or {}
    reg_holdout = reg.get("holdout") or {}
    clf_q = quality.get("classifiers", {})

    kpis: list[tuple[str, str, str]] = [
        ("Forecast period", period, f"{horizon_days}-day horizon"),
        ("Main categories", f"{primary['main_category'].nunique()}", "classifier grain"),
        ("High-demand categories next day", f"{high_share:.0%}",
         "top-2 classes: " + ", ".join(class_names[-2:])),
        ("Regressor holdout WAPE",
         f"{reg_holdout.get('wape', float('nan')):.1%}" if reg_holdout else "n/a",
         f"model {reg.get('version') or 'n/a'}"),
        ("Classifier holdout accuracy",
         f"{(clf_q.get('global', {}).get('metrics') or {}).get('accuracy', float('nan')):.1%}"
         if clf_q.get("global") else "n/a",
         f"global variant, model {clf_q.get('global', {}).get('version') or 'n/a'}"),
    ]
    if has_regressor:
        kpis.insert(1, ("Forecast units next day", f"{next_day_total:,.0f}",
                        f"{horizon_total:,.0f} over horizon"))
        kpis.insert(2, ("Pickup points", f"{pp[PP_GRAIN].nunique()}", "regressor grain"))
    if agreement is not None:
        kpis.append(("Variant agreement", f"{agreement:.0%}", "global vs per_series"))

    alerts: list[str] = []
    high_cats = first_clf[first_clf["predicted_class_id"].isin(high_ids)]
    if len(high_cats):
        alerts.append(
            "Categories in high demand on "
            f"{first_day:%Y-%m-%d}: " + ", ".join(sorted(high_cats["main_category"]))
        )
    if len(mix) and has_regressor:
        alloc = build_pickup_point_allocation(pp, mix)
        hot = alloc[alloc["uplift_vs_recent"] >= 1.5]
        if len(hot):
            alerts.append(
                "Pickup points forecast >=1.5x their recent daily average: "
                + ", ".join(f"{r.pickup_point} ({r.uplift_vs_recent:.1f}x)"
                            for r in hot.itertuples())
            )

    if primary_pp is not None:
        # Show human-readable labels (config dictionary) instead of raw codes
        # in all pickup-point figures/tables below.
        primary_pp = primary_pp.assign(**{PP_GRAIN: primary_pp[PP_GRAIN].map(_pp_label)})

    variant_label = "global" if "global" in variants else next(iter(variants))
    group_forecast = f"FORECAST — next {horizon_days} days (served model)"
    group_actuals = f"RECENT ACTUALS — last {MIX_WINDOW_DAYS} days of observed sales"
    figures: list[tuple] = []
    if has_regressor:
        figures.extend([
            (group_forecast, "Pickup-point demand — how much per point per day (regressor)",
             _pp_date_heatmap_fig(pp)),
            (group_forecast, "Total forecast volume", _total_daily_forecast_fig(pp)),
            (group_forecast, "Top pickup points over the horizon", _top_pickup_points_fig(pp)),
        ])
    figures.extend([
        (group_forecast, f"Main-category demand class per day ({variant_label} variant)",
         _class_heatmap_fig(primary, class_names, variant_label)),
    ])
    if "predicted_units" in primary.columns:
        figures.append(
            (group_forecast, "Expected demand per day (all categories summed)",
             _expected_demand_per_day_fig(primary))
        )
    figures.extend([
        (group_forecast, "Categories per demand class per day",
         _class_share_fig(primary, class_names, variant_label)),
        (group_forecast, "Class probabilities for the first forecast day",
         _next_day_proba_fig(primary, class_names, variant_label)),
    ])
    if primary_pp is not None:
        pp_variant_label = "global" if "global" in variants_pp else next(iter(variants_pp))
        figures.extend([
            (group_forecast, f"Pickup-point demand class per day ({pp_variant_label} variant)",
             _class_heatmap_fig(primary_pp, pp_class_names, pp_variant_label, dimension=PP_GRAIN)),
            (group_forecast, "Pickup points per demand class per day",
             _class_share_fig(primary_pp, pp_class_names, pp_variant_label, label="pickup points")),
        ])
        if "predicted_units" in primary_pp.columns:
            figures.append(
                (group_forecast, "Expected demand per day (all pickup points summed)",
                 _expected_demand_per_day_fig(primary_pp))
            )
    if len(mix):
        figures.append(
            (group_actuals, f"What sells where — actual units, last {MIX_WINDOW_DAYS} days",
             _pp_category_mix_fig(mix))
        )

    tables: list[tuple] = []
    if len(mix) and has_regressor:
        tables.append(
            (group_forecast,
             f"Suggested allocation per pickup point for {first_day:%Y-%m-%d} "
             "(forecast x recent category mix)",
             build_pickup_point_allocation(pp, mix))
        )
    if len(mix):
        tables.append(
            (group_forecast,
             f"Category outlook for {first_day:%Y-%m-%d} (class + where it sells)",
             build_category_outlook(primary, mix, class_names))
        )
    if primary_pp is not None:
        day_pp = primary_pp[primary_pp["date"] == primary_pp["date"].min()].copy()
        day_pp[PP_GRAIN] = day_pp[PP_GRAIN].map(_pp_label)
        cols = [PP_GRAIN, "predicted_class"]
        if "predicted_units" in day_pp.columns:
            cols.append("predicted_units")
        tables.append(
            (group_forecast,
             f"Pickup-point outlook for {first_day:%Y-%m-%d} (predicted class per point)",
             day_pp[cols].sort_values(cols[1:], key=lambda s: s.map(
                 {n: i for i, n in enumerate(pp_class_names)}) if s.name == "predicted_class" else s))
        )

    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta_line = (
        f"Generated {generated_at} | run {run_stamp['run_id']} | "
        f"regressor {reg.get('version') or 'n/a'} (data until {reg.get('data_end') or 'n/a'}) | "
        f"classifier versions: "
        + ", ".join(f"{v}={q.get('version') or 'n/a'}" for v, q in clf_q.items())
    )
    html = render_dashboard_html(
        kpis=kpis, figures=figures, tables=tables, alerts=alerts, meta_line=meta_line
    )

    run_html = dash_dir / "demand_outlook_dashboard.html"
    run_html.write_text(html, encoding="utf-8")
    base = settings.paths.sales_forecasting_output_dir
    stable_html = base / "demand_outlook_dashboard.html"
    stable_html.write_text(html, encoding="utf-8")

    snapshot_dir = dash_dir / f"snapshot_{run_stamp['run_id']}"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_files = {
        "categories": "categories.parquet",
        "mix": "recent_mix.parquet",
    }
    primary.to_parquet(snapshot_dir / snapshot_files["categories"], index=False)
    mix.to_parquet(snapshot_dir / snapshot_files["mix"], index=False)
    if primary_pp is not None:
        snapshot_files["pickup_points"] = "pickup_points.parquet"
        primary_pp.to_parquet(snapshot_dir / snapshot_files["pickup_points"], index=False)
    if has_regressor:
        snapshot_files["regression"] = "regression.parquet"
        pp.to_parquet(snapshot_dir / snapshot_files["regression"], index=False)

    summary = {
        "generated_at": generated_at,
        "run_id": run_stamp["run_id"],
        "run_timestamp": run_stamp["run_timestamp"],
        "period": period,
        "horizon_days": horizon_days,
        "kpis": {k[0]: k[1] for k in kpis},
        "model_quality": quality,
        "dashboard_html": str(run_html),
        "latest_copy": str(stable_html),
        "snapshot_dir": str(snapshot_dir),
        "snapshot_files": snapshot_files,
        "category_variant": variant_label,
        "pickup_point_variant": pp_variant_label if primary_pp is not None else None,
        "category_class_names": class_names,
        "pickup_point_class_names": pp_class_names,
    }
    pointer_file = base / "demand_outlook_dashboard_latest.json"
    temporary_pointer = pointer_file.with_name(f"{pointer_file.name}.{run_stamp['run_id']}.tmp")
    temporary_pointer.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    temporary_pointer.replace(pointer_file)

    context.log.info(
        "Demand outlook dashboard -> %s (stable copy %s, %.1f MB)",
        run_html, stable_html, run_html.stat().st_size / 1e6,
    )
    return Output(
        value=summary,
        metadata={
            "dashboard_file": str(run_html),
            "latest_copy": str(stable_html),
            "pointer_json": str(pointer_file),
            "period": period,
            "horizon_days": horizon_days,
            "forecast_units_next_day": round(next_day_total, 1) if has_regressor else None,
            "high_demand_category_share": round(high_share, 4),
            "size_mb": round(run_html.stat().st_size / 1e6, 2),
            "run_id": run_stamp["run_id"],
        },
    )
