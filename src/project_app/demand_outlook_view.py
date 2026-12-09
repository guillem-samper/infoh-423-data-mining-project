"""Read and display the inputs captured by the demand outlook asset."""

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
        yaxis={"categoryorder": "array", "categoryarray": labels[::-1], "title": None},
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
        units = rows["predicted_units"] if "predicted_units" in rows else None
        fig.add_trace(go.Scattermap(
            lat=rows["latitude"], lon=rows["longitude"], mode="markers", name=name,
            marker={"size": 20, "color": outlook._class_color(name, position), "opacity": 0.9},
            text=rows["pickup_point"], hovertext=rows["location_name"], customdata=units,
            hovertemplate="%{text}<br>%{hovertext}<br>" + name + ("<br>Expected units: %{customdata:.1f}" if units is not None else "") + "<extra></extra>",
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


def next_day_table(frame: pd.DataFrame, dimension: str, class_names: list[str]) -> pd.DataFrame:
    day = frame.loc[frame["date"] == frame["date"].min()].copy()
    probability_columns = [f"p_{name}" for name in class_names if f"p_{name}" in day.columns]
    columns = [dimension, "predicted_class"]
    if "predicted_units" in day.columns:
        columns.append("predicted_units")
    columns.extend(probability_columns)
    order = {name: position for position, name in enumerate(class_names)}
    day["_order"] = day["predicted_class"].map(order)
    return day.sort_values(["_order", dimension], ascending=[False, True])[columns]


def render_next_day(frame: pd.DataFrame, dimension: str, class_names: list[str]) -> None:
    day = next_day_table(frame, dimension, class_names)
    labels = {
        dimension: "Category" if dimension == "main_category" else "Pickup point",
        "predicted_class": "Predicted class",
        "predicted_units": "Expected units",
    }
    config = {name: st.column_config.TextColumn(label) for name, label in labels.items() if name != "predicted_units"}
    config["predicted_units"] = st.column_config.NumberColumn("Expected units", format="%.1f")
    for name in class_names:
        column = f"p_{name}"
        if column in day.columns:
            day[column] = day[column] * 100
            config[column] = st.column_config.ProgressColumn(name, min_value=0, max_value=100, format="%.0f%%")
    st.dataframe(day, column_config=config, hide_index=True, use_container_width=True)


def render_week(frame: pd.DataFrame, dimension: str, class_names: list[str], key: str) -> None:
    options = sorted(frame[dimension].dropna().astype(str).unique(), key=pickup_point_sort_key if dimension == "pickup_point" else None)
    state_key = f"{key}_selection"
    if st.button("Select all", key=f"{key}_all"):
        st.session_state[state_key] = options
    selected = st.multiselect(
        "Categories" if dimension == "main_category" else "Pickup points",
        options, default=options, key=state_key,
    )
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
    apply_plotly_theme(counts)
    st.markdown("**Demand class distribution**")
    st.plotly_chart(counts, use_container_width=True, key=f"{key}_counts")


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
    st.header(f"Next forecast day · {first_day:%d %b %Y}")
    category_tab, point_tab = st.tabs(["Main categories", "Pickup points"])
    with category_tab:
        render_next_day(categories, "main_category", class_names)
    with point_tab:
        if points is None or points.empty:
            st.info("No pickup-point classifier forecast is available in this snapshot.")
        else:
            point_day = points["date"].min()
            if point_day != first_day:
                st.warning(f"Pickup-point forecasts start on {point_day:%d %b %Y}.")
            render_next_day(points, "pickup_point", point_classes)

    st.header("Forecast over time")
    category_week, point_week = st.tabs(["Main categories", "Pickup points"])
    with category_week:
        render_week(categories, "main_category", class_names, "category")
    with point_week:
        if points is None or points.empty:
            st.info("No pickup-point classifier forecast is available in this snapshot.")
        else:
            render_week(points, "pickup_point", point_classes, "point")

    with st.expander("Forecast totals and recent sales"):
        for label, frame in (("Main categories", categories), ("Pickup points", points)):
            if frame is not None and not frame.empty and "predicted_units" in frame.columns:
                st.subheader(f"Expected demand by day · {label}")
                fig = outlook._expected_demand_per_day_fig(frame)
                fig.update_layout(title=None)
                apply_plotly_theme(fig)
                st.plotly_chart(fig, use_container_width=True, key=f"total_{label}")
        if not mix.empty:
            st.subheader("Recent sales by pickup point and category")
            fig = outlook._pp_category_mix_fig(mix)
            fig.update_layout(title=None)
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True, key="recent_mix")
            st.caption(f"Observed units over the last {outlook.MIX_WINDOW_DAYS} days, not forecast demand.")
            st.subheader("Category outlook")
            st.dataframe(outlook.build_category_outlook(categories, mix, class_names), hide_index=True, use_container_width=True)
        regression = frames.get("regression")
        if regression is not None and not regression.empty:
            st.subheader("Pickup-point unit forecast")
            fig = outlook._pp_date_heatmap_fig(regression)
            apply_plotly_theme(fig)
            st.plotly_chart(fig, use_container_width=True, key="regression")
            if not mix.empty:
                st.dataframe(outlook.build_pickup_point_allocation(regression, mix), hide_index=True, use_container_width=True)
    with st.expander("Model quality and forecast details"):
        st.json({"kpis": summary.get("kpis", {}), "model_quality": summary.get("model_quality", {})})