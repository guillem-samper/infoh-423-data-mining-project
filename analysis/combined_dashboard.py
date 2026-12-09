"""Combined workstream-3 dashboard: pickup-point regression + main-category demand classification.

Read-only: reads the latest Dagster run outputs under data/results/workstream_3/
(runs/<run>/ for training metrics/predictions, inference/<model>/ for served
forecasts). The production pipeline is never modified.

Run:
    .venv/bin/streamlit run analysis/combined_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parents[1]
WS3 = REPO / "data" / "results" / "workstream_3"
RUNS = WS3 / "runs"
INFER = WS3 / "inference"

st.set_page_config(page_title="Workstream 3 — combined forecast dashboard", layout="wide")


# --------------------------------------------------------------------------- data loading
@st.cache_data(show_spinner=False)
def list_train_runs() -> list[str]:
    if not RUNS.is_dir():
        return []
    return sorted(
        (d.name for d in RUNS.iterdir() if d.is_dir() and (d / "run_summary.json").exists()),
        reverse=True,
    )


@st.cache_data(show_spinner=False)
def load_run(run: str) -> dict:
    d = RUNS / run
    out = {"dir": d}
    for name in ("run_summary.json", "_run_info.json", "classification_run_summary.json"):
        p = d / name
        out[name.replace(".json", "")] = json.loads(p.read_text()) if p.exists() else None
    for name in ("test_predictions.parquet", "next_day_forecasts.parquet", "forecast_metrics.csv"):
        p = d / name
        if p.exists():
            out[name.split(".")[0]] = (
                pd.read_parquet(p) if name.endswith("parquet") else pd.read_csv(p)
            )
    # classification predictions: new grain-prefixed names, else old plain names
    clf = {}
    for p in sorted(d.glob("classification_predictions*.parquet")):
        variant = p.stem.replace("classification_predictions", "").strip("_")
        if "main_category" in variant:
            variant = variant.replace("main_category", "").strip("_")
        clf[variant] = pd.read_parquet(p)
    out["classification_predictions"] = clf
    return out


@st.cache_data(show_spinner=False)
def latest_inference(model: str) -> tuple[pd.DataFrame | None, dict | None]:
    """Newest inference predictions + metadata for a model name."""
    root = INFER / model
    if not root.is_dir():
        return None, None
    cands = sorted((p for p in root.glob("*/*/predictions.parquet")), key=str)
    if not cands:
        return None, None
    df = pd.read_parquet(cands[-1])
    meta_p = cands[-1].parent / "metadata.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
    return df, meta


def confusion_matrix_fig(actual, predicted, labels) -> plt.Figure:
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(actual, predicted, labels=labels)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("Workstream 3 dashboard")
runs = list_train_runs()
if not runs:
    st.error(f"No training runs found under {RUNS} — materialize train_forecast first.")
    st.stop()
run = st.sidebar.selectbox("Training run", runs, index=0)
data = load_run(run)
st.sidebar.caption(f"run dir: `{data['dir'].name}`")
rs = data.get("run_summary") or {}
if rs:
    st.sidebar.caption(
        f"data {rs.get('first_order_date', '?')} → {rs.get('last_order_date', '?')} | "
        f"holdout audit: {'PASS' if (rs.get('audit') or {}).get('passed') else 'CHECK'}"
    )

tab_over, tab_reg, tab_clf, tab_comb = st.tabs(
    ["Overview", "Pickup points — units sold (regression)", "Main categories — demand class (classifier)", "Combined view"]
)

# --------------------------------------------------------------------------- overview
with tab_over:
    st.header("Overview — latest run")
    col1, col2, col3, col4 = st.columns(4)
    m = data.get("forecast_metrics")
    if m is not None and "grain" in m:
        all_row = m[(m["grain"] == "pickup_point") & (m["pickup_point"] == "ALL") & (m["model"] == "xgboost")]
        if len(all_row):
            col1.metric("pickup_point WAPE (holdout)", f"{all_row.iloc[0]['wape']:.1%}")
            col2.metric("pickup_point MAE", f"{all_row.iloc[0]['mae']:.1f} units/day")
    cs = data.get("classification_run_summary") or {}
    g = (cs.get("grains") or {}).get("main_category") or cs.get("variants") or {}
    acc = (g.get("global") or {}).get("accuracy")
    acc_ps = (g.get("per_series") or {}).get("accuracy")
    if acc is not None:
        col3.metric("demand-class accuracy (global)", f"{acc:.1%}")
    if acc_ps is not None:
        col4.metric("demand-class accuracy (per category)", f"{acc_ps:.1%}")
    st.caption("Regressor: pooled `pickup_point` XGBoost (count:poisson). Classifier: 4 demand classes per main category.")
    if data.get("classification_predictions"):
        st.subheader("Demand-class confusion matrix (holdout, global variant)")
        pred = data["classification_predictions"].get("global")
        if pred is not None:
            names = sorted(pred["actual_class"].unique())
            st.pyplot(confusion_matrix_fig(pred["actual_class"], pred["predicted_class"], names))

# --------------------------------------------------------------------------- regression tab
with tab_reg:
    st.header("Pickup points — units sold (regression)")
    tp = data.get("test_predictions")
    if tp is None or "grain" not in tp:
        st.warning("No test_predictions.parquet in this run.")
    else:
        tp = tp[tp["grain"] == "pickup_point"].copy()
        daily = tp.groupby("date").agg(actual=("actual", "sum"), xgboost=("xgboost", "sum")).reset_index()
        st.subheader("Holdout daily totals — all pickup points")
        st.line_chart(daily.set_index("date")[["actual", "xgboost"]])

        points = sorted(tp["pickup_point"].unique())
        sel = st.selectbox("Pickup point", points)
        s = tp[tp["pickup_point"] == sel].sort_values("date")
        st.subheader(f"Holdout series — {sel}")
        st.line_chart(s.set_index("date")[["actual", "xgboost", "lag_7", "rolling_mean_28"]])

        m = data.get("forecast_metrics")
        if m is not None:
            pp = m[(m["grain"] == "pickup_point") & (m["model"] == "xgboost") & (m["pickup_point"] != "ALL")]
            vol = tp.groupby("pickup_point")["actual"].sum()
            pp = pp[pp["pickup_point"].isin(vol[vol > 0].index)]  # skip closed points
            st.subheader("Holdout WAPE per pickup point (active only)")
            st.bar_chart(pp.set_index("pickup_point")[["wape"]].sort_values("wape", ascending=False))

        st.subheader("Next-horizon forecast (served model)")
        fdf, fmeta = latest_inference("pickup_point")
        if fdf is None:
            nf = data.get("next_day_forecasts")
            if nf is not None and "grain" in nf:
                nf = nf[nf["grain"] == "pickup_point"]
                st.dataframe(nf[["date", "pickup_point", "forecast_xgboost"]].sort_values(["date", "pickup_point"]))
            else:
                st.info("No inference output yet — run infer_forecast after training.")
        else:
            if fmeta:
                st.caption(
                    f"model `{fmeta.get('model_name')}` v{fmeta.get('model_version')} | "
                    f"period {fmeta.get('period')} | trained until {fmeta.get('model_trained_until')}"
                )
            fsel = st.selectbox("Forecast pickup point", sorted(fdf["pickup_point"].unique()), key="fpp")
            fs = fdf[fdf["pickup_point"] == fsel]
            st.line_chart(fs.set_index("date")[["forecast_xgboost"]])
            st.dataframe(fs.assign(forecast_xgboost=fs["forecast_xgboost"].round(1)))

# --------------------------------------------------------------------------- classification tab
with tab_clf:
    st.header("Main categories — demand class (classifier)")
    preds = data.get("classification_predictions") or {}
    if not preds:
        st.warning("No classification predictions in this run (train_demand_classification).")
    else:
        variant = st.selectbox("Variant", sorted(preds), index=0)
        pred = preds[variant]
        names = sorted(pred["actual_class"].unique())
        c1, c2 = st.columns(2)
        with c1:
            st.subheader(f"Confusion matrix — {variant}")
            st.pyplot(confusion_matrix_fig(pred["actual_class"], pred["predicted_class"], names))
        with c2:
            acc = pred.groupby("main_category").apply(
                lambda g: (g["actual_class"] == g["predicted_class"]).mean(), include_groups=False
            ).sort_values(ascending=False)
            st.subheader("Accuracy per main category")
            st.bar_chart(acc.to_frame("accuracy"))
        cat = st.selectbox("Category time series", sorted(pred["main_category"].unique()), key="clfcat")
        csdf = pred[pred["main_category"] == cat].sort_values("date")
        st.subheader(f"Holdout class series — {cat}")
        st.line_chart(csdf.set_index("date")[["actual_class_id", "predicted_class_id"]])

        st.subheader("Next-horizon demand classes (served model)")
        cdf, cmeta = latest_inference("demand_classification_main_category")
        if cdf is None:
            st.info("No inference output yet — run infer_demand_classification after training.")
        else:
            if cmeta:
                st.caption(f"model `{cmeta.get('model_name')}` v{cmeta.get('model_version')} | period {cmeta.get('period')}")
            cdf = cdf[cdf.get("variant", "global") == variant] if "variant" in cdf else cdf
            dsel = st.selectbox("Forecast date", sorted(cdf["date"].unique()), key="clfdate")
            day = cdf[cdf["date"] == dsel].sort_values("predicted_class_id")
            pcols = [c for c in day.columns if c.startswith("p_")]
            if pcols:
                st.caption("Class probabilities per category (recursive horizon — probabilities are more informative than the hard class, which can collapse to the lowest bin).")
                st.bar_chart(day.set_index("main_category")[pcols])
            st.dataframe(day[["main_category", "predicted_class"] + pcols])

# --------------------------------------------------------------------------- combined tab
with tab_comb:
    st.header("Combined view — both streams, one place")
    st.caption(
        "Left: units-sold forecast per pickup point (regression). "
        "Right: demand class per main category (classifier). Same run, same horizon."
    )
    fdf, fmeta = latest_inference("pickup_point")
    cdf, cmeta = latest_inference("demand_classification_main_category")
    tp = data.get("test_predictions")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Pickup-point units forecast")
        if fdf is not None:
            dates = sorted(fdf["date"].unique())
            dsel = st.selectbox("Date", dates, key="comb_date")
            day = fdf[fdf["date"] == dsel].sort_values("forecast_xgboost", ascending=False)
            st.metric("Total forecast units (all points)", f"{day['forecast_xgboost'].sum():,.0f}")
            st.bar_chart(day.set_index("pickup_point")[["forecast_xgboost"]].round(0))
            st.dataframe(day[["pickup_point", "forecast_xgboost"]].round(1), use_container_width=True)
        elif tp is not None:
            st.info("No served forecast yet; showing holdout totals instead.")
            daily = tp[tp["grain"] == "pickup_point"].groupby("date")["actual"].sum()
            st.line_chart(daily.to_frame("actual"))
        else:
            st.warning("No regression outputs.")
    with c2:
        st.subheader("Category demand class")
        if cdf is not None:
            cdates = sorted(cdf["date"].unique())
            cd = cdf[cdf["date"] == cdates[-1]] if "date" in cdf else cdf
            cls_counts = cd.groupby("predicted_class").size()
            st.bar_chart(cls_counts.to_frame("categories"))
            st.dataframe(cd[["main_category", "predicted_class"]].sort_values("predicted_class"),
                         use_container_width=True)
        else:
            st.warning("No classifier inference output yet.")

    st.subheader("Model quality snapshot (holdout)")
    q1, q2 = st.columns(2)
    m = data.get("forecast_metrics")
    if m is not None:
        with q1:
            all_row = m[(m["grain"] == "pickup_point") & (m["pickup_point"] == "ALL") & (m["model"] == "xgboost")]
            if len(all_row):
                st.metric("pickup_point WAPE", f"{all_row.iloc[0]['wape']:.1%}")
    cs = data.get("classification_run_summary") or {}
    with q2:
        g = (cs.get("grains") or {}).get("main_category") or cs.get("variants") or {}
        acc = (g.get("global") or {}).get("accuracy")
        if acc is not None:
            st.metric("category class accuracy", f"{acc:.1%}")
