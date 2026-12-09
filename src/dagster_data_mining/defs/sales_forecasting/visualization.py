"""Plotly visualizations for the sales-forecasting holdout (test) set.

Pure: pandas DataFrame in, plotly Figure out — no file I/O here. Serializing
the figures to HTML belongs to the pipeline's output stage
(``forecast_run_outputs``), the only stage allowed to touch the filesystem.

DESIGN RULES (what each chart shows)
------------------------------------
* ONE figure per (grain, model): the title and legend always name the exact
  model being visualized (``xgboost``, ``xgboost_p15``, ``lag_7``, ...), and the
  only traces drawn are ``actual`` vs that model's ``predicted`` line.
* Clear dates: the title carries the exact holdout date range and the x axes
  are formatted ``%Y-%m-%d``.
* Grains with many series per day (``pickup_point_main_category``,
  ``pickup_point_product_concept``, ...) get one subplot panel per series —
  a single summed timeline would mix every series into one meaningless line.
  The first panel is the ALL-series daily total, then the top-N series by
  holdout volume (``max_panels``); the full per-series rows remain available in
  ``test_predictions.parquet``.

DATA-LEAKAGE RULE — read before reusing these helpers
----------------------------------------------------
The figures must be built only from the temporal-holdout frame returned by
``model.evaluate_grain``: one row per series per holdout day, scored by the
models fit on the training history alone (the train-only XGBoost fit plus the
shifted lag/rolling baselines). The all-data XGBoost refit inside
``model.generate_next_day_forecasts`` exists for next-day forecasts only and
must NEVER be scored on the holdout to produce these charts — that would be
data leakage. ``evaluate_grain`` enforces the temporal boundary
(train ends strictly before the holdout starts) before any prediction is
made, so any frame it returns is leakage-free by construction.
"""

import logging
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import xgboost as xgb
from plotly.subplots import make_subplots

from dagster_data_mining.defs.sales_forecasting.model import calculate_metrics

logger = logging.getLogger(__name__)

ACTUAL_COLUMN = "actual"
# All prediction columns the pipeline can produce (mirrors model.append_metrics).
MODEL_COLUMNS = ("lag_7", "rolling_mean_28", "xgboost")
# Model charted by default: the XGBoost point estimate. Baselines (lag_7 /
# rolling_mean_28) are available on request via the ``models`` argument of
# build_model_figures.
DEFAULT_MODEL = "xgboost"

_ACTUAL_COLOR = "#1f1f1f"
_PREDICTED_COLOR = "#d62728"


def _model_columns_available(predictions: pd.DataFrame) -> list[str]:
    """Return the known model prediction columns present in a holdout frame."""
    return [c for c in MODEL_COLUMNS if c in predictions.columns]


def _score_suffix(predictions: pd.DataFrame, model: str) -> str:
    """Overall holdout WAPE for a model's legend/subplot label."""
    wape = calculate_metrics(
        predictions[ACTUAL_COLUMN], predictions[model].clip(lower=0)
    )["wape"]
    return f"WAPE {wape:.1%}" if not math.isnan(wape) else "WAPE n/a"


def _series_label(row: pd.Series, dimensions: list[str]) -> str:
    return " | ".join(str(row[d]) for d in dimensions) if dimensions else "ALL"


def build_test_predictions_figure(
    predictions: pd.DataFrame,
    grain: str,
    dimensions: list[str],
    model: str = DEFAULT_MODEL,
    max_panels: int = 12,
) -> go.Figure:
    """Build ONE holdout chart for ONE model: actual vs predicted, per series.

    Layout: the first subplot panel is the ALL-series daily total; the
    following panels are the top ``max_panels`` series by holdout actual
    volume (one panel per series, so multi-series grains like
    ``pickup_point_main_category`` stay readable). Each panel draws exactly
    two lines: ``actual`` and the selected ``model``'s prediction (clipped at
    zero, exactly as in the metric table).

    Args:
        predictions (pd.DataFrame): Temporal-holdout frame as returned by
            ``model.evaluate_grain`` — columns ``date``, the grain's
            ``dimensions``, ``actual`` and prediction columns. Must not contain
            training-period rows (see the module docstring).
        grain (str): Model/grain label used in the chart title.
        dimensions (list[str]): Series-identifying columns.
        model (str): Which prediction column to chart (``xgboost`` by default;
            any column present in the frame works, e.g. ``xgboost_p15``).
        max_panels (int): Maximum number of per-series panels (besides the
            ALL-series panel).

    Raises:
        ValueError: If the frame lacks ``date``/``actual`` or the requested
            ``model`` column.

    Returns:
        go.Figure: The ready-to-render Plotly figure.
    """
    missing = [
        c for c in ("date", ACTUAL_COLUMN, model) if c not in predictions.columns
    ]
    if missing:
        raise ValueError(
            f"[{grain}] Cannot plot test predictions for model {model!r}: "
            f"missing column(s) {missing} in the holdout frame "
            f"(available: {list(predictions.columns)})"
        )

    frame = predictions.copy()
    frame[model] = frame[model].clip(lower=0)

    # Panel 0: ALL series summed per day. Panels 1..K: top series by volume.
    daily_total = (
        frame.groupby("date", as_index=False)[[ACTUAL_COLUMN, model]]
        .sum()
        .sort_values("date")
    )
    series_frames: dict[str, pd.DataFrame] = {}
    if dimensions:
        ranked: list[tuple[float, str, pd.DataFrame]] = []
        for key, grp in frame.groupby(dimensions, observed=True, dropna=False):
            label = _series_label(
                pd.Series(key if isinstance(key, tuple) else (key,), index=dimensions),
                dimensions,
            )
            daily = (
                grp.groupby("date", as_index=False)[[ACTUAL_COLUMN, model]]
                .sum()
                .sort_values("date")
            )
            ranked.append((float(grp[ACTUAL_COLUMN].sum()), label, daily))
        ranked.sort(key=lambda t: t[0], reverse=True)
        series_frames = {label: daily for _, label, daily in ranked[:max_panels]}

    n_panels = 1 + len(series_frames)
    subplot_titles = [f"ALL series — daily total ({_score_suffix(frame, model)})"]
    for label, sdf in series_frames.items():
        wape = calculate_metrics(sdf[ACTUAL_COLUMN], sdf[model])["wape"]
        wape_txt = f"{wape:.1%}" if not math.isnan(wape) else "n/a"
        subplot_titles.append(f"{label} (WAPE {wape_txt})")

    fig = make_subplots(
        rows=n_panels,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035 if n_panels > 4 else 0.06,
        subplot_titles=subplot_titles,
    )

    panels = [("ALL series (daily total)", daily_total)]
    panels += list(series_frames.items())
    for row, (label, sdf) in enumerate(panels, start=1):
        fig.add_trace(
            go.Scatter(
                x=sdf["date"],
                y=sdf[ACTUAL_COLUMN],
                mode="lines",
                name="actual",
                line=dict(color=_ACTUAL_COLOR, width=2),
                legendgroup="actual",
                showlegend=(row == 1),
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sdf["date"],
                y=sdf[model],
                mode="lines",
                name=f"predicted ({model})",
                line=dict(color=_PREDICTED_COLOR, width=2),
                legendgroup="predicted",
                showlegend=(row == 1),
            ),
            row=row,
            col=1,
        )

    first_day = frame["date"].min()
    last_day = frame["date"].max()
    n_days = frame["date"].nunique()
    n_series = frame[dimensions].drop_duplicates().shape[0] if dimensions else 1
    shown = len(series_frames)
    panels_note = (
        f"{shown} of {n_series} series shown (top by holdout volume); "
        "full per-series rows in test_predictions.parquet"
        if n_series > shown
        else f"all {n_series} series shown"
    )
    fig.update_layout(
        title=dict(
            text=(
                f"[{grain}] model: {model} — actual vs predicted on the holdout"
                f"<br><sub>holdout {first_day:%Y-%m-%d} to {last_day:%Y-%m-%d} "
                f"({n_days} days) | {panels_note} | "
                f"model score on holdout: {_score_suffix(frame, model)} | "
                f"predictions clipped at 0; model trained on history before the "
                f"holdout only (no data leakage)</sub>"
            ),
            x=0.01,
        ),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(title="series", orientation="h", yanchor="bottom", y=1.02, x=0),
        width=1100,
        height=min(2600, 260 + 190 * n_panels),
        margin=dict(t=120),
    )
    fig.update_xaxes(tickformat="%Y-%m-%d", tickangle=-30)
    fig.update_yaxes(title_text="units sold")
    logger.info(
        "[%s] Built figure for model %s: %d panels (%d series shown of %d), "
        "%d holdout days",
        grain,
        model,
        n_panels,
        shown,
        n_series,
        n_days,
    )
    return fig


def build_model_figures(
    predictions: pd.DataFrame,
    grain: str,
    dimensions: list[str],
    models: list[str] | None = None,
    max_panels: int = 12,
) -> list[tuple[str, go.Figure]]:
    """Build one figure per model for a grain.

    Args:
        predictions: Holdout frame from ``model.evaluate_grain``.
        grain: Model/grain label.
        dimensions: Series-identifying columns.
        models: Prediction columns to chart. None = the XGBoost point model
            (baselines excluded by default — pass
            ``["lag_7", "rolling_mean_28", "xgboost", ...]`` explicitly to
            include them).
        max_panels: Per-series panel cap forwarded to
            :func:`build_test_predictions_figure`.

    Returns:
        list of ``(model_label, figure)`` pairs, one per requested model that is
        present in the frame.
    """
    if models is None:
        models = (
            [DEFAULT_MODEL]
            if DEFAULT_MODEL in predictions.columns
            else _model_columns_available(predictions)
        )
    figures: list[tuple[str, go.Figure]] = []
    for model in models:
        if model not in predictions.columns:
            logger.warning(
                "[%s] model column %r not in the holdout frame; skipping its figure",
                grain,
                model,
            )
            continue
        figures.append(
            (
                model,
                build_test_predictions_figure(
                    predictions, grain, dimensions, model=model, max_panels=max_panels
                ),
            )
        )
    return figures


# ---------------------------------------------------------------------------
# Feature importance of a trained (final) model — SHAP-style, two panels
# ---------------------------------------------------------------------------


def _tree_shap_contributions(
    model: Any,
    X: pd.DataFrame,
    *,
    sample_rows: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Exact TreeSHAP per-feature contributions for an XGBoost model.

    Uses the booster's ``pred_contribs`` (exact SHAP values for trees): each
    row of the returned matrix is one sample's per-feature contribution to the
    raw model output — positive pushes the prediction UP, negative DOWN. The
    last booster column (bias) is dropped.

    Args:
        model: Fitted ``XGBRegressor``.
        X: Feature frame exactly as the model was trained (same columns/order,
            categorical dimensions as category dtype).
        sample_rows: Cap on rows scored (contributions are computed on a
            deterministic sample to keep this fast on large panels).
        seed: Sampling seed.

    Returns:
        (sampled X, contributions matrix of shape (n_rows, n_features)).
    """
    if not hasattr(model, "get_booster"):
        raise TypeError(
            f"Feature-importance contributions need a fitted XGBRegressor, got {type(model)}"
        )
    Xs = (
        X.sample(min(sample_rows, len(X)), random_state=seed)
        if len(X) > sample_rows
        else X
    )
    dm = xgb.DMatrix(Xs, enable_categorical=True)
    contribs = model.get_booster().predict(dm, pred_contribs=True)
    return Xs, np.asarray(contribs)[:, :-1]


def build_feature_importance_figure(
    model: Any,
    X: pd.DataFrame,
    grain: str,
    target: str,
    *,
    top_n: int = 20,
    sample_rows: int = 2000,
    seed: int = 42,
) -> go.Figure:
    """SHAP-style feature-importance chart for one trained final model.

    Two side-by-side panels over the top ``top_n`` features:

    * **left — importance**: horizontal bars of mean |SHAP contribution|
      (how much each feature matters on average).
    * **right — direction (beeswarm)**: one dot per sampled row per feature,
      x = that feature's contribution (negative = shrinks the prediction,
      positive = grows it), color = the feature's own value (blue = low,
      red = high). This is the panel that shows HOW a feature changes the
      output, not just how much.

    Contributions are exact TreeSHAP values in the model's raw output space.

    Args:
        model: Fitted ``XGBRegressor`` (a final all-data refit).
        X: Training feature frame (columns = ``model.feature_names_in_``).
        grain: Model/grain label for the title.
        target: Target label for the title (``xgboost``, ``xgboost_p15``, ...).
        top_n: Number of top features shown.
        sample_rows: Row cap for the contribution computation.
        seed: Sampling seed.

    Returns:
        go.Figure: The ready-to-render Plotly figure.
    """
    Xs, contribs = _tree_shap_contributions(
        model, X, sample_rows=sample_rows, seed=seed
    )
    feature_names = list(Xs.columns)
    mean_abs = np.abs(contribs).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n]
    shown = [feature_names[i] for i in order]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.42, 0.58],
        subplot_titles=(
            f"importance — mean |SHAP| (top {len(shown)})",
            "direction — SHAP beeswarm (dot = 1 sampled row; color = feature value)",
        ),
        horizontal_spacing=0.16,
    )

    # Left: importance bars (most important at top).
    fig.add_trace(
        go.Bar(
            x=mean_abs[order][::-1],
            y=shown[::-1],
            orientation="h",
            name="mean |SHAP|",
            marker_color="#1f77b4",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Right: beeswarm. One trace per feature (shared coloraxis = feature value).
    rng = np.random.default_rng(seed)
    for pos, feat_idx in enumerate(order):
        feat = feature_names[feat_idx]
        values = Xs[feat]
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().all():
            color_vals = numeric.to_numpy(dtype="float64")
        else:  # categorical dimension: map levels to codes for coloring
            color_vals = values.astype("category").cat.codes.to_numpy(dtype="float64")
        y = np.full(len(Xs), len(order) - 1 - pos) + rng.uniform(
            -0.35, 0.35, size=len(Xs)
        )
        fig.add_trace(
            go.Scatter(
                x=contribs[:, feat_idx],
                y=y,
                mode="markers",
                name=feat,
                marker=dict(
                    size=3.5,
                    opacity=0.55,
                    color=color_vals,
                    colorscale="RdBu_r",
                    reversescale=True,
                    showscale=(pos == 0),
                    colorbar=dict(title="feature<br>value", x=1.02, len=0.9),
                ),
                showlegend=False,
                hovertemplate=(
                    f"{feat}<br>contribution=%{{x:.4f}}<br>value=%{{marker.color:.4g}}<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )
    fig.update_yaxes(
        tickmode="array",
        tickvals=list(range(len(order)))[::-1],
        ticktext=shown,
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text=(
                f"[{grain}] feature importance — model: {target} "
                f"(final all-data refit, exact TreeSHAP)"
                f"<br><sub>left: mean |contribution| = importance | right: each dot is one "
                f"sampled row; x = contribution to the raw model output "
                f"(left/negative = smaller prediction, right/positive = bigger); "
                f"color = feature value (blue low, red high) | {len(Xs)} sampled rows</sub>"
            ),
            x=0.01,
        ),
        template="plotly_white",
        height=520 + 22 * len(shown),
        width=1250,
        margin=dict(t=110, r=110),
    )
    fig.update_xaxes(title_text="mean |SHAP contribution|", row=1, col=1)
    fig.update_xaxes(title_text="SHAP contribution (raw model output)", row=1, col=2)
    logger.info(
        "[%s] Built feature-importance figure for %s: top %d of %d features (%d rows)",
        grain,
        target,
        len(shown),
        len(feature_names),
        len(Xs),
    )
    return fig


# ---------------------------------------------------------------------------
# Demand-classification figures (holdout confusion matrices + class time series)
# ---------------------------------------------------------------------------


def build_confusion_matrix_figure(
    cm: np.ndarray,
    class_names: list[str],
    *,
    title: str,
) -> go.Figure:
    """One confusion-matrix heatmap (rows = actual, cols = predicted)."""
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues",
        )
    )
    fig.update_layout(
        title=dict(text=title, x=0.01),
        template="plotly_white",
        xaxis_title="predicted",
        yaxis_title="actual",
        width=640,
        height=560,
        margin=dict(t=90),
    )
    return fig


def build_per_category_confusion_matrices_figure(
    test_out: pd.DataFrame,
    dimension: str,
    class_names: list[str],
    *,
    grain: str,
    ncols: int = 3,
) -> go.Figure:
    """Grid of per-category confusion matrices (one heatmap per series)."""
    from sklearn.metrics import confusion_matrix

    cats = sorted(test_out[dimension].unique())
    nrows = int(np.ceil(len(cats) / ncols))
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[str(c) for c in cats])
    for i, cat in enumerate(cats):
        g = test_out[test_out[dimension] == cat]
        cm = confusion_matrix(
            g["actual_class"], g["predicted_class"], labels=class_names
        )
        fig.add_trace(
            go.Heatmap(
                z=cm,
                x=class_names,
                y=class_names,
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=(i == 0),
            ),
            row=i // ncols + 1,
            col=i % ncols + 1,
        )
    fig.update_layout(
        title=dict(
            text=f"[{grain}] per-category demand-class confusion matrices (holdout)",
            x=0.01,
        ),
        template="plotly_white",
        height=320 * nrows,
        width=340 * ncols,
        margin=dict(t=90),
    )
    return fig


def build_class_timeseries_figure(
    test_out: pd.DataFrame,
    dimension: str,
    class_names: list[str],
    *,
    grain: str,
    max_panels: int = 12,
) -> go.Figure:
    """Holdout time series of actual vs predicted demand class, one panel per series.

    ``test_out`` must carry ``date``, ``dimension``, ``actual_class_id`` and
    ``predicted_class_id``. The first panel is omitted (classes are per
    series); panels are the top ``max_panels`` series by holdout volume.
    """
    ranked: list[tuple[float, str, pd.DataFrame]] = []
    for key, grp in test_out.groupby(dimension, observed=True, dropna=False):
        label = str(key)
        daily = grp.sort_values("date")
        ranked.append((float(len(daily)), label, daily))
    ranked.sort(key=lambda t: t[0], reverse=True)
    panels = ranked[:max_panels]

    n_panels = len(panels)
    fig = make_subplots(
        rows=n_panels,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035 if n_panels > 4 else 0.06,
        subplot_titles=[label for _, label, _ in panels],
    )
    ytickvals = list(range(len(class_names)))
    for row, (_, label, daily) in enumerate(panels, start=1):
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["actual_class_id"],
                mode="lines+markers",
                name="actual class",
                line=dict(color=_ACTUAL_COLOR, width=2),
                legendgroup="actual",
                showlegend=(row == 1),
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["predicted_class_id"],
                mode="lines+markers",
                name="predicted class",
                line=dict(color=_PREDICTED_COLOR, width=2, dash="dot"),
                legendgroup="predicted",
                showlegend=(row == 1),
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(
            tickmode="array", tickvals=ytickvals, ticktext=class_names, row=row, col=1
        )
    fig.update_layout(
        title=dict(
            text=(
                f"[{grain}] holdout demand-class time series: actual vs predicted"
                f"<br><sub>{n_panels} of {len(ranked)} series shown (top by holdout rows); "
                f"full rows in classification_predictions.parquet</sub>"
            ),
            x=0.01,
        ),
        template="plotly_white",
        hovermode="x unified",
        width=1100,
        height=min(2600, 260 + 190 * n_panels),
        margin=dict(t=110),
    )
    fig.update_xaxes(tickformat="%Y-%m-%d", tickangle=-30)
    return fig
