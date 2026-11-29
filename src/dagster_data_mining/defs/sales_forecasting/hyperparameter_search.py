"""Hyperparameter search for the sales-forecasting XGBoost models.

Runs as its own Dagster asset (``forecast_hyperparameter_search``) so it can
be materialized independently and left running overnight. Everything is
controlled from ``[hyperparameter_search]`` in config.toml.

Design:
- For each (grain, mode, quantile) combination, the panel is built once and
  split into ``cv_splits`` expanding-window temporal folds.
- Each parameter combination (grid or random sample) is trained on every
  fold with early stopping, scored on the fold's holdout, and the mean score
  across folds is the trial's score.
- Results are returned as a DataFrame (one row per trial) plus a dict of
  best params per (grain, mode, quantile), both saved to the output dir.
"""

import itertools
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from dagster_data_mining.defs.sales_forecasting.data_preparation import (
    PanelSizeLimitError,
    build_daily_panel,
)
from dagster_data_mining.defs.sales_forecasting.feature_engineering import (
    add_time_features,
)
from dagster_data_mining.defs.sales_forecasting.model import (
    calculate_metrics,
    pinball_loss,
    select_model_features,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

HPS = settings.hyperparameter_search


def _iter_param_combos() -> list[dict[str, Any]]:
    """Yield parameter combinations according to the configured search type."""
    params = HPS.params
    if not params:
        return [{}]
    keys = list(params.keys())
    value_lists = [params[k] for k in keys]

    if HPS.search_type == "grid":
        combos = [
            dict(zip(keys, values))
            for values in itertools.product(*value_lists)
        ]
        logger.info("Grid search: %d combinations", len(combos))
        return combos

    # Random search: sample n_trials unique combos from the product space.
    rng = np.random.default_rng(HPS.random_seed)
    all_combos = list(itertools.product(*value_lists))
    n = min(HPS.n_trials, len(all_combos))
    indices = rng.choice(len(all_combos), size=n, replace=False)
    combos = [dict(zip(keys, all_combos[i])) for i in indices]
    logger.info("Random search: %d of %d possible combinations", n, len(all_combos))
    return combos


def _temporal_folds(
    featured: pd.DataFrame, grain: str, n_splits: int, holdout_days: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Create expanding-window temporal train/test folds.

    Each fold uses a holdout of the configured size, stepping back through
    history so later folds have more training data.
    """
    end_date = featured["date"].max()
    distinct_days = featured["date"].nunique()
    test_days = min(holdout_days, max(7, int(np.ceil(distinct_days * 0.2))))
    step = max(test_days, (distinct_days - test_days) // max(n_splits, 1))

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for i in range(n_splits):
        cutoff = end_date - pd.Timedelta(days=test_days - 1 + i * step)
        train = featured.loc[featured["date"] < cutoff].copy()
        test = featured.loc[
            (featured["date"] >= cutoff)
            & (featured["date"] < cutoff + pd.Timedelta(days=test_days))
        ].copy()
        if train.empty or test.empty:
            continue
        folds.append((train, test))
    if not folds:
        # Fallback: single split
        cutoff = end_date - pd.Timedelta(days=test_days - 1)
        folds.append(
            (
                featured.loc[featured["date"] < cutoff].copy(),
                featured.loc[featured["date"] >= cutoff].copy(),
            )
        )
    logger.info("[%s] %d temporal folds (holdout %d days each)", grain, len(folds), test_days)
    return folds


def _build_model(params: dict[str, Any], quantile: float | None) -> XGBRegressor:
    """Build an XGBRegressor from base config overridden by search params.

    In quick_mode the trial budget is shrunk to ``quick_n_estimators`` so the
    whole search can be sanity-checked in minutes before the long run.
    """
    base = settings.model.xgboost_parameters.model_dump()
    base["n_estimators"] = (
        settings.forecasting.quick_n_estimators
        if settings.forecasting.quick_mode
        else HPS.max_n_estimators
    )
    base.update(params)
    if quantile is not None:
        base["objective"] = "reg:quantileerror"
        base["quantile_alpha"] = quantile
        base["eval_metric"] = "mae"
    if settings.forecasting.quick_mode:
        base.pop("early_stopping_rounds", None)
    elif HPS.early_stopping_rounds is not None:
        base["early_stopping_rounds"] = HPS.early_stopping_rounds
    return XGBRegressor(**base)


def _score_fold(
    model: XGBRegressor,
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    test_x: pd.DataFrame,
    test_y: np.ndarray,
    quantile: float | None,
) -> float:
    """Train on one fold and return the configured score on its holdout.

    Pinball loss only exists for quantile models; for point-estimate models
    it falls back to WAPE so a ``scoring = "pinball"`` config does not crash
    the point-mode trials.
    """
    model.fit(
        train_x,
        train_y,
        eval_set=[(train_x, train_y), (test_x, test_y)],
        verbose=False,
    )
    preds = np.maximum(0, model.predict(test_x))
    actual = pd.Series(test_y)
    pred = pd.Series(preds)
    if HPS.scoring == "pinball" and quantile is not None:
        return pinball_loss(actual, pred, quantile)
    metrics = calculate_metrics(actual, pred)
    key = HPS.scoring if HPS.scoring in metrics else "wape"
    if HPS.scoring == "pinball" and quantile is None and key != HPS.scoring:
        logger.debug("pinball scoring not applicable to point model; using WAPE")
    return metrics[key]


def _append_trial_csv(row: dict[str, Any], path: Path) -> None:
    """Append one trial row to a CSV, writing the header only on first write."""
    import csv

    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in row.items()})


def _write_json_atomic(data: dict[str, Any], path: Path) -> None:
    """Write JSON atomically (temp file + rename) so readers never see a partial file."""
    import json as _json

    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        _json.dump(data, f, indent=2, default=str)
    tmp.replace(path)


def search_grain(
    daily_sales: pd.DataFrame,
    pp_features: pd.DataFrame,
    supply_features: pd.DataFrame | None,
    grain: str,
    dimensions: list[str],
    *,
    progress_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run the hyperparameter search for one grain across all configured modes.

    Returns (trial_rows, best_params) where best_params is keyed by
    (mode, quantile) and maps to the best parameter dict found.

    When ``progress_dir`` is given, every completed trial is immediately
    appended to ``progress_dir/trials_partial.csv`` and the running best
    params are updated in ``progress_dir/best_so_far.json``, plus a
    ``progress.json`` heartbeat — so results survive even if the run is
    interrupted.
    """
    level_sales = daily_sales
    if grain == "pickup_point_product_concept":
        cutoff = daily_sales["date"].max() - pd.Timedelta(
            days=settings.forecasting.concept_lookback_days - 1
        )
        level_sales = daily_sales.loc[daily_sales["date"] >= cutoff]

    daily = level_sales.groupby(
        ["date", *dimensions], as_index=False, observed=True, dropna=False
    ).agg(units_sold=("units_sold", "sum"))
    try:
        panel = build_daily_panel(
            daily, dimensions, max_rows=settings.forecasting.max_rows_panel
        )
    except PanelSizeLimitError as exc:
        logger.warning("[%s] Panel too large for HPO, skipping: %s", grain, exc)
        return [], {}

    if "pickup_point" in dimensions:
        panel = panel.merge(pp_features, on=["date", "pickup_point"], how="left")
    if supply_features is not None:
        panel = panel.merge(supply_features, on="date", how="left")
    featured = add_time_features(panel, dimensions)
    folds = _temporal_folds(featured, grain, HPS.cv_splits, HPS.holdout_days)

    # Pre-compute feature matrices per fold (shared across all trials).
    fold_data = []
    for train, test in folds:
        train_x, test_x = select_model_features(train, test, dimensions)
        fold_data.append(
            (
                train_x,
                train["units_sold"].to_numpy(dtype="float64"),
                test_x,
                test["units_sold"].to_numpy(dtype="float64"),
            )
        )

    combos = _iter_param_combos()
    trial_rows: list[dict[str, Any]] = []
    best_params: dict[str, dict[str, Any]] = {}
    best_scores: dict[str, float] = {}

    # Build the list of (mode, quantile) targets to search.
    targets: list[tuple[str, float | None]] = []
    if "point" in HPS.modes:
        targets.append(("point", None))
    if "quantile" in HPS.modes:
        for q in HPS.quantile_levels:
            targets.append(("quantile", q))

    total_trials = len(combos) * len(targets)
    logger.info(
        "[%s] Starting HPO: %d param combos x %d targets = %d trials, %d folds each",
        grain,
        len(combos),
        len(targets),
        total_trials,
        len(folds),
    )

    trial_idx = 0
    partial_csv = progress_dir / "trials_partial.csv" if progress_dir else None
    best_json = progress_dir / "best_so_far.json" if progress_dir else None
    heartbeat = progress_dir / "progress.json" if progress_dir else None

    def _heartbeat(**extra: Any) -> None:
        if heartbeat is not None:
            _write_json_atomic(
                {
                    "grain": grain,
                    "trial": trial_idx,
                    "total_trials": total_trials,
                    "best_scores": {k: round(v, 6) for k, v in best_scores.items()},
                    **extra,
                },
                heartbeat,
            )

    for mode, quantile in targets:
        target_label = mode if quantile is None else f"quantile_p{int(round(quantile * 100))}"
        for combo in combos:
            trial_idx += 1
            fold_scores: list[float] = []
            for train_x, train_y, test_x, test_y in fold_data:
                model = _build_model(combo, quantile)
                score = _score_fold(model, train_x, train_y, test_x, test_y, quantile)
                if math.isnan(score):
                    score = float("inf")
                fold_scores.append(score)
            mean_score = float(np.mean(fold_scores))
            row: dict[str, Any] = {
                "grain": grain,
                "mode": mode,
                "quantile": quantile,
                "trial": trial_idx,
                "score": mean_score,
                "fold_scores": fold_scores,
                **combo,
            }
            trial_rows.append(row)

            key = f"{mode}:{quantile}"
            if key not in best_scores or mean_score < best_scores[key]:
                best_scores[key] = mean_score
                best_params[key] = combo

            # Incremental persistence: append the trial + refresh best/heartbeat
            # so partial results are on disk even if the run is interrupted.
            if partial_csv is not None:
                _append_trial_csv(row, partial_csv)
            if best_json is not None:
                merged_best: dict[str, Any] = {}
                if best_json.exists():
                    try:
                        merged_best = json.loads(best_json.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        merged_best = {}
                merged_best.update({f"{grain}|{k}": v for k, v in best_params.items()})
                _write_json_atomic(merged_best, best_json)
            _heartbeat(target=target_label, last_score=round(mean_score, 6))

            if trial_idx % 10 == 0 or trial_idx == total_trials:
                logger.info(
                    "[%s] %s trial %d/%d | score=%.4f | best so far=%.4f",
                    grain,
                    target_label,
                    trial_idx,
                    total_trials,
                    mean_score,
                    best_scores.get(key, float("inf")),
                )

        logger.info(
            "[%s] %s DONE | best score %.4f | best params %s",
            grain,
            target_label,
            best_scores.get(f"{mode}:{quantile}", float("inf")),
            best_params.get(f"{mode}:{quantile}", {}),
        )

    return trial_rows, best_params
