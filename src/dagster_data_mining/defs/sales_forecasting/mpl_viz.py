"""Matplotlib (PNG-friendly) visualizations for workstream 3.

Light static figures used for the production run outputs: holdout time
series, per-series time series, feature importance, WAPE bars, and the
demand-classification confusion matrices / class time series. Pure
matplotlib so figures render fast and export as small PNGs; plotly versions
of the regressor charts remain available in visualization.py.
"""

import logging
import math

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved, never shown

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from dagster_data_mining.defs.sales_forecasting.model import calculate_metrics

logger = logging.getLogger(__name__)

ACTUAL_COLOR = "#1f1f1f"
PREDICTED_COLOR = "#d62728"


def mpl_test_predictions_figure(
    predictions: pd.DataFrame,
    grain: str,
    dimensions: list[str],
    model: str = "xgboost",
) -> plt.Figure:
    """Pooled daily actual-vs-predicted totals for one model."""
    daily = (
        predictions.groupby("date", as_index=False)[["actual", model]]
        .sum()
        .sort_values("date")
    )
    wape = calculate_metrics(predictions["actual"], predictions[model].clip(lower=0))["wape"]
    wape_txt = f"{wape:.1%}" if not math.isnan(wape) else "n/a"
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily["date"], daily["actual"], color=ACTUAL_COLOR, lw=1.5, label="actual")
    ax.plot(daily["date"], daily[model].clip(lower=0), color=PREDICTED_COLOR, lw=1.5,
            label=f"predicted ({model})")
    ax.set_title(f"[{grain}] holdout actual vs predicted, ALL series (WAPE {wape_txt})")
    ax.set_ylabel("units sold")
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig


def mpl_series_prediction_figure(
    series_frame: pd.DataFrame,
    label: str,
    grain: str,
    model: str = "xgboost",
) -> plt.Figure:
    """One holdout time series for a single series (e.g. one pickup point)."""
    df = series_frame.sort_values("date")
    wape = calculate_metrics(df["actual"], df[model].clip(lower=0))["wape"]
    wape_txt = f"{wape:.1%}" if not math.isnan(wape) else "n/a"
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(df["date"], df["actual"], color=ACTUAL_COLOR, lw=1.5, label="actual")
    ax.plot(df["date"], df[model].clip(lower=0), color=PREDICTED_COLOR, lw=1.5,
            label=f"predicted ({model})")
    ax.set_title(f"[{grain}] {label} — holdout (WAPE {wape_txt})")
    ax.set_ylabel("units sold")
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig


def mpl_feature_importance_figure(model, label: str, grain: str, top_n: int = 15) -> plt.Figure:
    """Top-N gain-based feature importance bar chart (no SHAP — fast)."""
    names = list(model.get_booster().feature_names)
    top = pd.Series(model.feature_importances_, index=names).sort_values().tail(top_n)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * top_n)))
    top.plot.barh(ax=ax)
    ax.set_title(f"[{grain}] top {top_n} features — {label}")
    fig.tight_layout()
    return fig


def mpl_wape_figure(wape_df: pd.DataFrame) -> plt.Figure:
    """Grouped bar chart of holdout WAPE per model and grain."""
    fig, ax = plt.subplots(figsize=(8, 4))
    wape_df.pivot(index="model", columns="grain", values="wape").plot.bar(ax=ax)
    ax.set_title("Holdout WAPE by model and grain (lower is better)")
    ax.set_ylabel("WAPE")
    fig.tight_layout()
    return fig


def mpl_confusion_matrix_figure(cm: np.ndarray, class_names: list[str], title: str) -> plt.Figure:
    """One confusion-matrix heatmap (rows = actual, cols = predicted)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def mpl_per_category_confusion_figure(
    test_out: pd.DataFrame,
    dimension: str,
    class_names: list[str],
    grain: str,
    ncols: int = 3,
) -> plt.Figure:
    """Grid of per-category confusion matrices (one heatmap per series).

    Series with zero holdout sales (closed pickup points) are skipped: their
    confusion matrix is degenerate and would only add noise panels.
    """
    active = test_out.groupby(dimension, observed=True)["units_sold"].sum()
    cats = sorted(str(c) for c, v in active.items() if v > 0)
    nrows = int(np.ceil(len(cats) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for i, cat in enumerate(cats):
        g = test_out[test_out[dimension].astype(str) == cat]
        cm = confusion_matrix(g["actual_class"], g["predicted_class"], labels=class_names)
        ax = axes[i]
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(class_names)), class_names, fontsize=7)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=7)
        ax.set_title(str(cat), fontsize=9)
    for j in range(len(cats), len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"[{grain}] per-category demand-class confusion matrices (holdout)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def mpl_class_timeseries_figure(
    test_out: pd.DataFrame,
    dimension: str,
    class_names: list[str],
    grain: str,
    max_panels: int = 12,
) -> plt.Figure:
    """Holdout actual-vs-predicted demand-class time series, one panel per series.

    Series with zero holdout sales (closed pickup points) are excluded.
    """
    volume = test_out.groupby(dimension, observed=True, dropna=False)["units_sold"].sum()
    ranked = sorted(
        ((len(grp), str(key), grp.sort_values("date"))
         for key, grp in test_out.groupby(dimension, observed=True, dropna=False)
         if volume.get(key, 0) > 0),
        key=lambda t: t[0], reverse=True,
    )[:max_panels]
    n = len(ranked)
    fig, axes = plt.subplots(n, 1, figsize=(10, max(3, 1.8 * n)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (_, label, daily) in zip(axes, ranked):
        ax.step(daily["date"], daily["actual_class_id"], where="mid",
                color=ACTUAL_COLOR, lw=1.5, label="actual")
        ax.step(daily["date"], daily["predicted_class_id"], where="mid",
                color=PREDICTED_COLOR, lw=1.5, ls="--", label="predicted")
        ax.set_yticks(range(len(class_names)), class_names, fontsize=7)
        ax.set_title(label, fontsize=9, loc="left")
        ax.legend(fontsize="small", loc="upper right")
    fig.suptitle(f"[{grain}] holdout demand-class time series: actual vs predicted "
                 f"({n} series shown)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig
