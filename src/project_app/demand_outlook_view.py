"""Read and display the inputs captured by the demand outlook asset."""

import html
import json
import math
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dagster_data_mining.defs.sales_forecasting import outlook_dashboard as outlook
from dagster_data_mining.load_config import settings
from project_app.theme import apply_plotly_theme


def pickup_point_sort_key(label: str) -> list:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", label)]


def _class_color(position: int, n_classes: int) -> str:
    """Traffic-light color: lowest class green, highest class (dark) red, middle classes orange."""
    if position == 0:
        return "#2ca02c"
    if position == n_classes - 1:
        return "#7f0000" if n_classes > 3 else "#d62728"
    return "#ff7f0e"


def _display_name(name: str) -> str:
    """Class name without the color hint: 'Very high (dark red)' -> 'Very high'."""
    return re.sub(r"\s*\(.*\)\s*$", "", name).strip()


def _class_word(name: str, position: int, n_classes: int) -> str:
    """Class name rendered as a colored, bold, capitalized word (e.g. HIGH in red)."""
    color = _class_color(position, n_classes)
    return f'<span style="color:{color};font-weight:700">{html.escape(_display_name(name).upper())}</span>'


def _legend_html(class_names: list[str]) -> str:
    parts = [_class_word(name, position, len(class_names)) for position, name in enumerate(class_names)]
    return f'<div style="margin:2px 0 8px 0">{"&nbsp;&nbsp;".join(parts)}</div>'


def _progress_bar(value: float, color: str, width: int = 90) -> str:
    """Small inline HTML progress bar for a probability (0..1)."""
    pct = max(0.0, min(1.0, float(value))) * 100
    return (
        f'<div style="background:#e6e6e6;border-radius:4px;width:{width}px;height:16px;display:inline-block">'
        f'<div style="background:{color};border-radius:4px;width:{pct:.0f}%;height:16px"></div></div>'
        f' <span style="font-size:13px">{pct:.0f}%</span>'
    )


_SHARE_PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756"]


def _top_points_html(text: str) -> str:
    """Render 'Pickup point 23 (38%) | Pickup point 13 (37%)' as a segmented share bar plus per-point labels."""
    entries = []
    for part in text.split(" | "):
        match = re.match(r"^(.*)\s+\((\d+)%\)$", part.strip())
        if match:
            entries.append((match.group(1), int(match.group(2))))
    if not entries:
        return html.escape(text)
    # Bar width = the share itself (out of 100%), so segment lengths are directly comparable across rows.
    # The segments wrapper gets an explicit width so the % widths resolve against it, not the table cell.
    segments = "".join(
        f'<div style="background:{color};width:{share:.1f}%;height:12px;display:inline-block" '
        f'title="{html.escape(name)}: {share}% of this pickup point\'s recent units"></div>'
        for (name, share), color in zip(entries, _SHARE_PALETTE)
    )
    segments = f'<div style="width:230px;white-space:nowrap;overflow:hidden">{segments}</div>'
    # One line per pickup point, name left / percentage right in its own column so they cannot be mixed up.
    labels = "".join(
        '<div style="display:flex;justify-content:space-between;gap:12px;font-size:12px">'
        f'<span><span style="color:{color}">&#9632;</span> {html.escape(name)}</span>'
        f"<b>{share}%</b></div>"
        for (name, share), color in zip(entries, _SHARE_PALETTE)
    )
    return f'<div style="width:240px"><div>{segments}</div><div style="margin-top:3px">{labels}</div></div>'


def _html_table(headers: list[str], body_rows: list[str]) -> str:
    header_row = "".join(
        f"<th style='text-align:left;border-bottom:2px solid #888;padding:6px'>{html.escape(str(header))}</th>"
        for header in headers
    )
    return (
        '<table style="border-collapse:collapse;width:100%"><thead><tr>'
        + header_row
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table>"
    )


def _cell(content: str, center: bool = False) -> str:
    align = "text-align:center;" if center else ""
    return f"<td style='padding:4px 10px;{align}'>{content}</td>"


def _kpi_cards_html(kpis: dict) -> str:
    """Flex row of KPI cards: big value, small label."""
    cards = "".join(
        '<div style="background:#f6f8fa;border:1px solid #d0d7de;border-radius:8px;'
        'padding:10px 16px;min-width:150px">'
        f'<div style="font-size:22px;font-weight:700">{html.escape(str(value))}</div>'
        f'<div style="font-size:12px;color:#57606a">{html.escape(str(name))}</div></div>'
        for name, value in kpis.items()
    )
    return f'<div style="display:flex;flex-wrap:wrap;gap:12px;margin:8px 0">{cards}</div>'


def _model_card_html(title: str, model_name: str, version: str, data_end: str, metrics: str, classes: str = "") -> str:
    """One model-quality card: title, model/version/data-end line, holdout metrics, optional class legend."""
    classes_html = f'<div style="margin-top:6px;font-size:13px">{classes}</div>' if classes else ""
    return (
        '<div style="background:#f6f8fa;border:1px solid #d0d7de;border-radius:8px;'
        'padding:12px 16px;min-width:320px;flex:1">'
        f'<div style="font-size:15px;font-weight:700">{html.escape(title)}</div>'
        f'<div style="font-size:12px;color:#57606a;margin:2px 0 6px">model <code>{html.escape(model_name)}</code>'
        f' · version <code>{html.escape(str(version))}</code> · trained on data until {html.escape(data_end)}</div>'
        f'<div style="font-size:13px">{metrics}</div>'
        f"{classes_html}</div>"
    )


def load_snapshot(output_dir: Path) -> tuple[dict, dict[str, pd.DataFrame]]:
    pointer = output_dir / "demand_outlook_dashboard_latest.json"
    if not pointer.exists():
        raise FileNotFoundError("No demand outlook snapshot is available.")
    summary = json.loads(pointer.read_text(encoding="utf-8"))
    if not summary.get("snapshot_dir") or not summary.get("snapshot_files"):
        raise ValueError("The latest dashboard predates snapshots.")
    snapshot_dir = Path(summary["snapshot_dir"])
    frames = {
        name: pd.read_parquet(snapshot_dir / filename)
        for name, filename in summary["snapshot_files"].items()
    }
    if "categories" not in frames or "mix" not in frames:
        raise ValueError("The demand outlook snapshot is incomplete.")
    for name in ("categories", "pickup_points", "regression"):
        if name in frames:
            frames[name]["date"] = pd.to_datetime(frames[name]["date"])
    return summary, frames


def timeline_figure(frame: pd.DataFrame, dimension: str, class_names: list[str]) -> go.Figure:
    dates = sorted(frame["date"].unique())
    labels = sorted(frame[dimension].astype(str).unique(), key=pickup_point_sort_key if dimension == "pickup_point" else None)
    fig = go.Figure()
    for position, name in enumerate(class_names):
        rows = frame[frame["predicted_class"] == name]
        fig.add_scatter(
            x=rows["date"], y=rows[dimension].astype(str), mode="markers", name=name,
            marker={"size": 20, "color": outlook._class_color(name, position)},
            customdata=rows["predicted_class"],
            hovertemplate="%{y}<br>%{x|%a %d %b %Y}<br>%{customdata}<extra></extra>",
        )
    fig.update_layout(
        height=max(250, len(labels) * 42 + 130),
        margin={"l": 10, "r": 20, "t": 15, "b": 20},
        legend={"orientation": "h", "y": 1.08, "x": 0},
        xaxis={"tickmode": "array", "tickvals": dates, "tickformat": "%a %d %b", "side": "bottom"},
        yaxis={"categoryorder": "array", "categoryarray": labels[::-1], "title": None, "tickfont": {"size": 16}},
    )
    apply_plotly_theme(fig)
    return fig


def pickup_map_figure(frame: pd.DataFrame, class_names: list[str], coordinates: dict, forecast_date: pd.Timestamp) -> tuple[go.Figure, list[str]]:
    frame = frame[frame["date"] == forecast_date]
    locations = {settings.forecasting.pickup_point_label(code): location for code, location in coordinates.items()}
    missing = sorted(set(frame["pickup_point"].astype(str)) - locations.keys(), key=pickup_point_sort_key)
    mapped = frame[frame["pickup_point"].astype(str).isin(locations)].copy()
    mapped["latitude"] = mapped["pickup_point"].map(lambda point: locations[str(point)][0])
    mapped["longitude"] = mapped["pickup_point"].map(lambda point: locations[str(point)][1])
    location_names = {settings.forecasting.pickup_point_label(code): name for code, name in settings.forecasting.pickup_point_location_names.items()}
    mapped["location_name"] = mapped["pickup_point"].map(location_names).fillna("")
    fig = go.Figure()
    for position, name in enumerate(class_names):
        rows = mapped[mapped["predicted_class"] == name]
        fig.add_trace(go.Scattermap(
            lat=rows["latitude"], lon=rows["longitude"], mode="markers", name=name,
            marker={"size": 20, "color": outlook._class_color(name, position), "opacity": 0.9},
            text=rows["pickup_point"], hovertext=rows["location_name"],
            hovertemplate="%{text}<br>%{hovertext}<br>" + name + "<extra></extra>",
        ))
    center = {"lat": float(mapped["latitude"].mean()), "lon": float(mapped["longitude"].mean())} if not mapped.empty else {"lat": 50.85, "lon": 4.35}
    span = max(mapped["longitude"].max() - mapped["longitude"].min(), (mapped["latitude"].max() - mapped["latitude"].min()) * 1.6, 0.12) if not mapped.empty else 0.12
    zoom = max(5, min(12, math.log2(360 / span) - 1.5))
    fig.update_layout(
        map={"style": "carto-positron", "center": center, "zoom": zoom},
        height=450, margin={"l": 0, "r": 0, "t": 35, "b": 0},
        legend={"orientation": "h", "y": 1.08, "x": 0},
    )
    apply_plotly_theme(fig)
    return fig, missing


def next_day_table(frame: pd.DataFrame, dimension: str, class_names: list[str], day_date=None) -> pd.DataFrame:
    target = pd.Timestamp(day_date) if day_date is not None else frame["date"].min()
    day = frame.loc[frame["date"] == target].copy()
    probability_columns = [f"p_{name}" for name in class_names if f"p_{name}" in day.columns]
    columns = [dimension, "predicted_class"]
    if "predicted_units" in day.columns:
        columns.append("predicted_units")
    columns.extend(probability_columns)
    order = {name: position for position, name in enumerate(class_names)}
    day["_order"] = day["predicted_class"].map(order)
    return day.sort_values(["_order", dimension], ascending=[False, True])[columns]


def render_next_day(frame: pd.DataFrame, dimension: str, class_names: list[str], day_date=None) -> None:
    day = next_day_table(frame, dimension, class_names, day_date)
    label = "Category" if dimension == "main_category" else "Pickup point"
    probability_names = [name for name in class_names if f"p_{name}" in day.columns]
    headers = [label, "Predicted class"]
    headers.extend(probability_names)
    headers.append("Confidence (top1 − top2)")
    order = {name: position for position, name in enumerate(class_names)}
    body = []
    for record in day.to_dict("records"):
        cells = [_cell(html.escape(str(record[dimension])))]
        position = order.get(record["predicted_class"], 0)
        cells.append(_cell(_class_word(record["predicted_class"], position, len(class_names))))
        probs = []
        for name in probability_names:
            color = _class_color(order[name], len(class_names))
            value = float(record[f"p_{name}"])
            probs.append(value)
            cells.append(_cell(_progress_bar(value, color)))
        probs.sort(reverse=True)
        margin = probs[0] - probs[1] if len(probs) > 1 else probs[0]
        margin_color = "#2ca02c" if margin >= 0.2 else "#ff7f0e"
        cells.append(_cell(_progress_bar(margin, margin_color, width=60)))
        body.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown(_html_table(headers, body), unsafe_allow_html=True)
    st.markdown(_legend_html(class_names), unsafe_allow_html=True)
    st.caption("Class probabilities are the classifier's softmax outputs for the selected day. Confidence = top class probability minus runner-up; orange means the model is unsure (margin < 20 pts).")


def pick_items(options: list[str], label: str, key: str) -> list[str]:
    """Render the options as a plain tick-list (checkboxes in columns), not a searchable dropdown."""
    st.markdown(f"**{label}**")
    if st.button("Select all", key=f"{key}_all"):
        for index in range(len(options)):
            st.session_state[f"{key}_cb_{index}"] = True
    selected = []
    columns = st.columns(3)
    for index, option in enumerate(options):
        with columns[index % 3]:
            if st.checkbox(option, value=True, key=f"{key}_cb_{index}"):
                selected.append(option)
    return selected


def render_week(frame: pd.DataFrame, dimension: str, class_names: list[str], key: str) -> None:
    options = sorted(frame[dimension].dropna().astype(str).unique(), key=pickup_point_sort_key if dimension == "pickup_point" else None)
    selected = pick_items(options, "Categories" if dimension == "main_category" else "Pickup points", key)
    filtered = frame[frame[dimension].astype(str).isin(selected)]
    if filtered.empty:
        st.info("Select at least one item to see its forecast.")
        return
    if dimension == "pickup_point":
        st.subheader("Demand by location")
        if settings.forecasting.pickup_point_locations_simulated:
            st.warning("Simulated locations: pickup-point IDs are randomly assigned to addresses. Map forecasts do not represent actual demand at these locations.")
        dates = sorted(filtered["date"].unique())
        selected_date = st.selectbox("Forecast date", dates, format_func=lambda date: pd.Timestamp(date).strftime("%a %d %b %Y"), key="pickup_map_date")
        map_figure, missing = pickup_map_figure(filtered, class_names, settings.forecasting.pickup_point_coordinates, selected_date)
        st.plotly_chart(map_figure, use_container_width=True, key="pickup_map")
        if missing:
            st.warning(f"Locations unavailable for {len(missing)} pickup point(s): {', '.join(missing)}.")
    st.plotly_chart(timeline_figure(filtered, dimension, class_names), use_container_width=True, key=f"{key}_timeline")
    counts = outlook._class_share_fig(filtered, class_names, "", label="categories" if dimension == "main_category" else "pickup points")
    counts.update_layout(title=None, height=280)
    counts.update_xaxes(tickfont={"size": 15})
    apply_plotly_theme(counts)
    st.markdown("**Demand class distribution**")
    st.plotly_chart(counts, use_container_width=True, key=f"{key}_counts")


def _band_description(edges: list[float], class_names: list[str]) -> str:
    """Human-readable band boundaries for one series, e.g. 'LOW ≤ 64 · NORMAL ≤ 108 · HIGH > 108'."""
    n = len(class_names)
    parts = []
    for position in range(n):
        label = f'<span style="color:{_class_color(position, n)};font-weight:700">{html.escape(_display_name(class_names[position]).upper())}</span>'
        upper = edges[position] if position < len(edges) else None
        lower = edges[position - 1] if position > 0 else None
        if lower is not None and upper is not None:
            parts.append(f"{label} {lower:.1f}–{upper:.1f}")
        elif upper is not None:
            parts.append(f"{label} ≤ {upper:.1f}")
        else:
            parts.append(f"{label} &gt; {lower:.1f}")
    return " &nbsp; ".join(parts)


def _bin_edges_table(model_name: str, dimension: str, class_names: list[str]) -> str | None:
    """HTML table of the per-series bin edges stored in the served model version, or None if unavailable."""
    try:
        import joblib

        pointer = Path(settings.paths.model_storage_dir) / model_name / "latest.json"
        if not pointer.exists():
            return None
        latest = json.loads(pointer.read_text(encoding="utf-8"))
        payload = joblib.load(Path(settings.paths.model_storage_dir) / model_name / latest["model_file"])
        edges = payload.get("bin_edges") or {}
    except Exception:
        return None
    if not edges:
        return None
    label = settings.forecasting.pickup_point_label if dimension == "pickup_point" else (lambda value: str(value))
    rows = []
    global_edges = edges.get("__global__")
    if global_edges is not None:
        rows.append("<tr>" + _cell("<i>All series (fallback for series with no training history)</i>") + _cell(_band_description([float(e) for e in global_edges], class_names)) + "</tr>")
    for series in sorted((k for k in edges if k != "__global__"), key=lambda value: label(value)):
        rows.append("<tr>" + _cell(f"<b>{html.escape(label(series))}</b>") + _cell(_band_description([float(e) for e in edges[series]], class_names)) + "</tr>")
    return _html_table(["Series", "Demand bands (daily units sold)"], rows)


def render_class_explainer(category_classes: list[str], point_classes: list[str]) -> None:
    """Explain at the top of the page what the demand classes mean, with the real bin edges."""
    with st.expander("How to read the demand classes", expanded=False):
        st.markdown(
            "The demand classes are **relative to each series' own history**, not absolute volumes. "
            "For every pickup point — and every main category — separately, the daily units sold during the "
            "**training period only** (never the holdout) are split into equal-frequency **quantile bands**: "
            "e.g. with 3 classes, LOW = the bottom third of that pickup point's own training days, "
            "NORMAL = the middle third, HIGH = the top third. "
            "A series with no training history at all (e.g. a newly opened pickup point) falls back to the "
            "**global** quantile bands computed over all series. "
            "So HIGH for a small pickup point can be far fewer units than LOW for a large one — compare classes "
            "only within the same series. The tables below show the exact unit boundaries of the served models:"
        )
        for model_name, dimension, names, title in (
            ("demand_classification_main_category", "main_category", category_classes, "Main categories (4 classes)"),
            ("demand_classification_pickup_point", "pickup_point", point_classes, "Pickup points (3 classes)"),
        ):
            if not names:
                continue
            table = _bin_edges_table(model_name, dimension, names)
            if table:
                st.markdown(f"**{title}** — version from the model store")
                st.markdown(table, unsafe_allow_html=True)


def _attention_banner(categories: pd.DataFrame, points: pd.DataFrame | None, class_names: list[str], point_classes: list[str]) -> None:
    """Chips with the series predicted in the top demand classes for the first forecast day."""
    chips = []
    for frame, dimension, names, top_n in (
        (categories, "main_category", class_names, 2),
        (points, "pickup_point", point_classes, 1),
    ):
        if frame is None or frame.empty or not names:
            continue
        day = frame.loc[frame["date"] == frame["date"].min()]
        order = {name: position for position, name in enumerate(names)}
        hot = day.loc[day["predicted_class"].map(order) >= len(names) - top_n]
        for record in hot.to_dict("records"):
            position = order[record["predicted_class"]]
            color = _class_color(position, len(names))
            chips.append(
                f'<span style="background:{color};color:#fff;border-radius:12px;padding:3px 10px;margin:2px 4px 2px 0;'
                f'display:inline-block;font-size:13px;font-weight:600">{html.escape(str(record[dimension]))} · {_display_name(record["predicted_class"]).upper()}</span>'
            )
    if chips:
        st.markdown('<div style="margin:6px 0"><b>Needs attention next day (top demand classes):</b><br>' + "".join(chips) + "</div>", unsafe_allow_html=True)
    else:
        st.caption("No series is predicted in the top demand classes for the first forecast day.")


def render_demand_outlook(output_dir: Path) -> None:
    st.title("Daily sales forecasting")
    try:
        summary, frames = load_snapshot(output_dir)
    except (OSError, ValueError, KeyError) as error:
        st.info(f"{error} Materialize the demand outlook dashboard asset to generate a snapshot.")
        return

    categories = frames["categories"]
    points = frames.get("pickup_points")
    mix = frames["mix"]
    class_names = summary["category_class_names"]
    point_classes = summary.get("pickup_point_class_names", [])
    if categories.empty:
        st.warning("The snapshot contains no category forecasts.")
        return
    first_day = categories["date"].min()
    last_day = categories["date"].max()
    st.caption(f"Forecast: {first_day:%d %b %Y} to {last_day:%d %b %Y} | Generated: {summary.get('generated_at', 'unknown')} | Run: {summary.get('run_id', 'unknown')}")
    render_class_explainer(class_names, point_classes)
    _attention_banner(categories, points, class_names, point_classes)
    st.header(f"Next forecast day · {first_day:%d %b %Y}")
    table_days = sorted(categories["date"].unique())
    table_day = st.selectbox(
        "Show table for day", table_days, index=0,
        format_func=lambda date: pd.Timestamp(date).strftime("%a %d %b %Y"), key="next_day_table_date",
    )
    category_tab, point_tab = st.tabs(["Main categories", "Pickup points"])
    with category_tab:
        render_next_day(categories, "main_category", class_names, day_date=table_day)
    with point_tab:
        if points is None or points.empty:
            st.info("No pickup-point classifier forecast is available in this snapshot.")
        else:
            point_day = points["date"].min()
            if point_day != first_day:
                st.warning(f"Pickup-point forecasts start on {point_day:%d %b %Y}.")
            render_next_day(points, "pickup_point", point_classes, day_date=table_day)

    st.header("Forecast over time")
    category_week, point_week = st.tabs(["Main categories", "Pickup points"])
    with category_week:
        render_week(categories, "main_category", class_names, "category")
    with point_week:
        if points is None or points.empty:
            st.info("No pickup-point classifier forecast is available in this snapshot.")
        else:
            render_week(points, "pickup_point", point_classes, "point")

    with st.expander("Recent sales (historical data — not a forecast)"):
        if not mix.empty:
            st.caption(
                f"Historical view only: observed units over the last {outlook.MIX_WINDOW_DAYS} days. "
                "This is past sales data, not forecast demand — use it as context for where demand has recently concentrated."
            )
            st.subheader("Recent sales by pickup point and category")
            fig = outlook._pp_category_mix_fig(mix)
            fig.update_layout(title=None)
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True, key="recent_mix")
            st.subheader("Category outlook")
            st.caption(
                "One row per main category for the next forecast day: the predicted demand class and its probability "
                "(P(class), from the classifier), recent daily units and share of all recent units (observed, last 28 days). "
                "Top pickup points: the 3 points where the category sells most, each shown as the % of that point's "
                "recent (last 28 days) units sold in this category — bar length is that percentage out of 100. "
                "Only the top 3 are shown, so the percentages do not need to sum to 100%."
            )
            outlook_table = outlook.build_category_outlook(categories, mix, class_names)
            order = {name: position for position, name in enumerate(class_names)}
            category_recent = mix.groupby("main_category", observed=True)["units"].sum()
            recent_total = float(category_recent.sum()) or 1.0
            headers = ["Category", "Next-day class", "P(class)", "Recent daily units", "Share of recent units (28d)", "Top pickup points — % of each point's recent units sold in this category"]
            rows = []
            for record in outlook_table.to_dict("records"):
                predicted = record["predicted_class_next_day"]
                position = order.get(predicted, 0)
                recent_share = float(category_recent.get(record["main_category"], 0)) / recent_total
                cells = [
                    _cell(f"<b>{html.escape(str(record['main_category']))}</b>"),
                    _cell(_class_word(predicted, position, len(class_names))),
                    _cell(_progress_bar(record.get("p_class") or 0, _class_color(position, len(class_names)))),
                    _cell(f"{record['recent_daily_units']:,.1f}"),
                    _cell(_progress_bar(recent_share, "#4c78a8", width=70)),
                    _cell(_top_points_html(str(record["top_pickup_points"]))),
                ]
                rows.append("<tr>" + "".join(cells) + "</tr>")
            st.markdown(_html_table(headers, rows), unsafe_allow_html=True)
        regression = frames.get("regression")
        if regression is not None and not regression.empty:
            st.subheader("Pickup-point unit forecast")
            fig = outlook._pp_date_heatmap_fig(regression)
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True, key="regression")
            if not mix.empty:
                st.dataframe(outlook.build_pickup_point_allocation(regression, mix), hide_index=True, use_container_width=True)
    with st.expander("Model quality and forecast details"):
        st.caption(
            "Everything on this page — tables, charts, KPIs and the model quality below — is read from the same "
            f"Dagster run snapshot (Run {summary.get('run_id', 'unknown')}, generated {summary.get('generated_at', 'unknown')})."
        )
        kpis = summary.get("kpis", {})
        if kpis:
            st.markdown(_kpi_cards_html(kpis), unsafe_allow_html=True)
        quality = summary.get("model_quality", {})
        model_cards = []
        regressor = quality.get("regressor")
        if regressor:
            holdout = regressor.get("holdout", {})
            metrics = (
                f"WAPE <b>{holdout.get('wape', float('nan')):.1%}</b> &nbsp; MAE <b>{holdout.get('mae', float('nan')):.2f}</b>"
                f" &nbsp; bias <b>{holdout.get('bias', float('nan')):+.2%}</b>"
            )
            model_cards.append(_model_card_html(
                "Unit regressor · pickup points", regressor.get("model_name", ""),
                regressor.get("version", ""), str(regressor.get("data_end", "")), metrics,
            ))
        for variant, info in quality.get("classifiers", {}).items():
            metrics_info = info.get("metrics", {})
            metrics = (
                f"accuracy <b>{metrics_info.get('accuracy', 0):.1%}</b> &nbsp; F1 macro <b>{metrics_info.get('f1_macro', 0):.3f}</b>"
                f" &nbsp; F1 weighted <b>{metrics_info.get('f1_weighted', 0):.3f}</b>"
            )
            classes = ", ".join(_class_word(name, position, len(info.get("class_names", []))) for position, name in enumerate(info.get("class_names", [])))
            model_cards.append(_model_card_html(
                f"Demand classifier · {variant}", info.get("model_name", ""),
                info.get("version", ""), str(info.get("data_end", "")), metrics, classes,
            ))
        if model_cards:
            st.markdown(
                '<div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:6px">'
                + "".join(model_cards)
                + "</div>",
                unsafe_allow_html=True,
            )