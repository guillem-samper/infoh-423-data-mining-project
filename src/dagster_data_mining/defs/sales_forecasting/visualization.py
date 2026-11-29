"""Plotly visualizations for the sales-forecasting holdout (test) set.

Pure: pandas DataFrame in, plotly Figure out — no file I/O here. Serializing
the figures to HTML belongs to the pipeline's output stage
(``pipeline.write_outputs``), the only stage allowed to touch the filesystem.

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

import pandas as pd
import plotly.graph_objects as go

from dagster_data_mining.defs.sales_forecasting.model import calculate_metrics

logger = logging.getLogger(__name__)

ACTUAL_COLUMN = "actual"
# The three models the pipeline trains per taxonomy level, in evaluation
# order (mirrors model.append_metrics). The last entry is the final model whose
# test-set predictions the figure highlights.
MODEL_COLUMNS = ("lag_7", "rolling_mean_28", "xgboost")

_FINAL_MODEL_COLOR = "#d62728"
_BASELINE_COLOR = "#7f7f7f"
_ACTUAL_COLOR = "#1f1f1f"


def _model_columns_available(predictions: pd.DataFrame) -> list[str]:
    """Return the model prediction columns present in a holdout frame."""
    return [column for column in MODEL_COLUMNS if column in predictions.columns]


def _wape_suffix(predictions: pd.DataFrame, method: str) -> str:
    """Format a model's overall holdout WAPE for its legend label."""
    wape = calculate_metrics(
        predictions[ACTUAL_COLUMN], predictions[method].clip(lower=0)
    )["wape"]
    return f"{wape:.1%}" if not math.isnan(wape) else "n/a"


def build_test_predictions_figure(
    predictions: pd.DataFrame,
    grain: str,
    dimensions: list[str],
) -> go.Figure:
    """Build the per-level Plotly chart of holdout predictions vs actuals.

    One row per series per holdout day is summed to a daily total so a single
    chart stays readable at every taxonomy grain. All trained models are
    drawn (the level trains three: ``lag_7``, ``rolling_mean_28`` and
    XGBoost); the final model's line is drawn last, on top, and emphasized.
    Negative predictions are clipped to zero, exactly as in the metric table.

    Args:
        predictions (pd.DataFrame): Temporal-holdout frame as returned by
            ``model.evaluate_grain`` — columns ``date``, the grain's
            ``dimensions``, ``actual`` and the model prediction columns.
            Must not contain training-period rows (see the module docstring).
        grain (str): Taxonomy-level label used in the chart title.
        dimensions (list[str]): Series-identifying columns, used only to count
            how many series the holdout covers.

    Raises:
        ValueError: If the frame lacks the date/actual columns or any model
            prediction column.

    Returns:
        go.Figure: The ready-to-render Plotly figure.
    """
    methods = _model_columns_available(predictions)
    missing = [
        column
        for column in ("date", ACTUAL_COLUMN)
        if column not in predictions.columns
    ]
    if missing or not methods:
        raise ValueError(
            f"[{grain}] Cannot plot test predictions: missing columns "
            f"{missing + ([m for m in MODEL_COLUMNS if m not in methods])} "
            f"in the holdout frame."
        )
    final_model = methods[-1]

    # Quantile columns present in the holdout frame (xgboost_p10, ...)
    quantile_cols = sorted(
        (c for c in predictions.columns if c.startswith("xgboost_p")),
        key=lambda c: float(c.removeprefix("xgboost_p")) / 100,
    )

    # Same clipping as the metrics: Poisson XGBoost can go slightly negative.
    clip_cols = methods + quantile_cols
    daily = (
        predictions.assign(**{m: predictions[m].clip(lower=0) for m in clip_cols})
        .groupby("date", as_index=False)[[ACTUAL_COLUMN, *clip_cols]]
        .sum()
        .sort_values("date")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily[ACTUAL_COLUMN],
            mode="lines",
            name="actual",
            line=dict(color=_ACTUAL_COLOR, width=3),
        )
    )

    # Quantile band: fill between lowest and highest quantile
    if len(quantile_cols) >= 2:
        low_col, high_col = quantile_cols[0], quantile_cols[-1]
        band_color = "rgba(214, 39, 40, 0.15)"
        fig.add_trace(
            go.Scatter(
                x=daily["date"].tolist() + daily["date"].tolist()[::-1],
                y=daily[high_col].tolist() + daily[low_col].tolist()[::-1],
                fill="toself",
                fillcolor=band_color,
                line=dict(color="rgba(0,0,0,0)"),
                name=f"quantile band [{low_col}, {high_col}]",
                hoverinfo="skip",
                showlegend=True,
            )
        )
        # Draw each quantile line (thin, semi-transparent)
        for qc in quantile_cols:
            is_median = qc == quantile_cols[len(quantile_cols) // 2]
            fig.add_trace(
                go.Scatter(
                    x=daily["date"],
                    y=daily[qc],
                    mode="lines",
                    name=f"{qc} (WAPE {_wape_suffix(predictions, qc)})",
                    line=dict(
                        color=_FINAL_MODEL_COLOR
                        if is_median
                        else "rgba(214,39,40,0.5)",
                        width=2.5 if is_median else 1,
                        dash="solid" if is_median else "dash",
                    ),
                )
            )

    for method in methods:
        if method == final_model and quantile_cols:
            continue  # point xgboost is superseded by quantile lines when present
        is_final = method == final_model
        label = f"{method} (WAPE {_wape_suffix(predictions, method)})"
        if is_final:
            label = f"{method} - final model (WAPE {_wape_suffix(predictions, method)})"
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily[method],
                mode="lines",
                name=label,
                line=(
                    dict(color=_FINAL_MODEL_COLOR, width=3)
                    if is_final
                    else dict(color=_BASELINE_COLOR, width=1.5, dash="dot")
                ),
            )
        )

    first_day = daily["date"].min()
    last_day = daily["date"].max()
    n_series = predictions[dimensions].drop_duplicates().shape[0]
    n_days = predictions["date"].nunique()
    quantile_note = (
        f"quantiles: {', '.join(quantile_cols)}" if quantile_cols else "point estimate"
    )
    fig.update_layout(
        title=dict(
            text=(
                f"[{grain}] Test-set (holdout) predictions - final model vs baselines"
                f"<br><sub>holdout {first_day:%Y-%m-%d} to {last_day:%Y-%m-%d} "
                f"({n_days} days, {n_series} series) - {quantile_note} - "
                f"predictions clipped at 0; "
                f"trained on history before the holdout only (no data leakage)</sub>"
            ),
            x=0.01,
        ),
        xaxis_title="date",
        yaxis_title="units sold per day (total across series)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(title="model", orientation="h", yanchor="bottom", y=1.02, x=0),
        width=1100,
        height=520,
        margin=dict(t=110),
    )
    logger.info(
        "[%s] Built test-prediction figure: %d models + %d quantiles, %d holdout days, %d series",
        grain,
        len(methods),
        len(quantile_cols),
        n_days,
        n_series,
    )
    return fig
