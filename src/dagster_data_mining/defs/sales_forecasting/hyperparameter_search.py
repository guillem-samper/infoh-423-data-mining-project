"""Hyperparameter search for the sales-forecasting XGBoost models.

Runs as its own Dagster asset (``forecast_hyperparameter_search``) so it can
be materialized independently and left running overnight. Everything is
controlled from ``[hyperparameter_search]`` in config.toml.

Design:
- For each grain (model name), the panel is built once and split into
  ``cv_splits`` expanding-window temporal folds.
- Each parameter combination (grid or random sample) is trained on every
  fold with early stopping, scored on the fold's holdout, and the mean score
  across folds is the trial's score. Only the point-estimate model is
  searched (quantile regressors are not supported anymore).
- Results are returned as a DataFrame (one row per trial) plus a dict of
  best params per grain (keyed ``"point:None"``, prefixed with the grain in
  the on-disk best_so_far.json), both saved to the output dir.
"""

import gc
import itertools
import json
import logging
import math
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from dagster_data_mining.defs.sales_forecasting.data_preparation import (
    PanelSizeLimitError,
    build_daily_panel,
    build_main_category_daily_features,
)
from dagster_data_mining.defs.sales_forecasting.feature_engineering import (
    add_time_features,
)
from dagster_data_mining.defs.sales_forecasting.model import (
    _series_key,
    calculate_metrics,
    is_per_series_grain,
    select_model_features,
)
from dagster_data_mining.load_config import settings

logger = logging.getLogger(__name__)

HPS = settings.hyperparameter_search


def format_duration(seconds: float | None) -> str:
    """Human-readable duration, e.g. ``1h 04m 12s``; ``None``/NaN -> ``"?"``."""
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return "?"
    seconds = max(0.0, float(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours >= 1:
        return f"{int(hours)}h {int(minutes):02d}m {int(secs):02d}s"
    if minutes >= 1:
        return f"{int(minutes)}m {int(secs):02d}s"
    return f"{secs:.1f}s"


def _log_fn(log: Any) -> Any:
    """Return the given logger-like object, or the module logger as fallback."""
    return log if log is not None else logger


def _iter_param_combos(log: Any = None) -> list[dict[str, Any]]:
    """Yield parameter combinations according to the configured search type."""
    log_fn = _log_fn(log)
    params = HPS.params
    if not params:
        return [{}]
    keys = list(params.keys())
    value_lists = [params[k] for k in keys]

    if HPS.search_type == "grid":
        combos = [dict(zip(keys, values)) for values in itertools.product(*value_lists)]
        log_fn.info("Grid search: %d combinations", len(combos))
        return combos

    # Random search: sample n_trials unique combos from the product space.
    rng = np.random.default_rng(HPS.random_seed)
    all_combos = list(itertools.product(*value_lists))
    n = min(HPS.n_trials, len(all_combos))
    indices = rng.choice(len(all_combos), size=n, replace=False)
    combos = [dict(zip(keys, all_combos[i])) for i in indices]
    log_fn.info("Random search: %d of %d possible combinations", n, len(all_combos))
    return combos


def _temporal_folds(
    featured: pd.DataFrame,
    grain: str,
    n_splits: int,
    holdout_days: int,
    log: Any = None,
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
    _log_fn(log).info(
        "[%s] %d temporal folds (holdout %d days each)", grain, len(folds), test_days
    )
    return folds


def _build_model(params: dict[str, Any]) -> XGBRegressor:
    """Build a point-estimate XGBRegressor from base config overridden by
    search params.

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
) -> float:
    """Train on one fold and return the configured score (wape/mae) on its
    holdout."""
    model.fit(
        train_x,
        train_y,
        eval_set=[(train_x, train_y), (test_x, test_y)],
        verbose=False,
    )
    preds = np.maximum(0, model.predict(test_x))
    metrics = calculate_metrics(pd.Series(test_y), pd.Series(preds))
    key = HPS.scoring if HPS.scoring in metrics else "wape"
    return metrics[key]


def _score_fold_per_series(
    params: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    dimensions: list[str],
) -> float:
    """Score one fold for a PER-SERIES grain: one XGBRegressor per series.

    Each series' model uses the same searched params; the fold score is the
    pooled metric over ALL holdout rows (so series with more volume weigh
    more, matching how the pooled model is scored).
    """
    all_preds = pd.Series(np.nan, index=test.index, dtype="float64")
    train_groups = {
        _series_key(key, dimensions): idx
        for key, idx in train.groupby(
            dimensions, observed=True, dropna=False
        ).indices.items()
    }
    for key, test_idx in test.groupby(
        dimensions, observed=True, dropna=False
    ).indices.items():
        skey = _series_key(key, dimensions)
        train_idx = train_groups.get(skey)
        test_sub = test.iloc[test_idx]
        if train_idx is None:
            all_preds.iloc[test_idx] = (
                test_sub["rolling_mean_28"].clip(lower=0).to_numpy()
            )
            continue
        train_sub = train.iloc[train_idx]
        train_x, test_x = select_model_features(train_sub, test_sub, [])
        model = _build_model(params)
        model.fit(
            train_x,
            train_sub["units_sold"].to_numpy(dtype="float64"),
            eval_set=[
                (train_x, train_sub["units_sold"].to_numpy(dtype="float64")),
                (test_x, test_sub["units_sold"].to_numpy(dtype="float64")),
            ],
            verbose=False,
        )
        all_preds.iloc[test_idx] = np.maximum(0, model.predict(test_x))
        # Free the booster immediately: per-series folds fit one model per
        # series and the OOM killer has hit long runs otherwise.
        del model, train_x, test_x, train_sub, test_sub
        gc.collect()
    metrics = calculate_metrics(pd.Series(test["units_sold"]), all_preds)
    key = HPS.scoring if HPS.scoring in metrics else "wape"
    return metrics[key]


def _append_trial_csv(row: dict[str, Any], path: Path) -> None:
    """Append one trial row to a CSV, writing the header only on first write."""
    import csv

    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(
            {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in row.items()}
        )


def _append_trial_jsonl(row: dict[str, Any], path: Path) -> None:
    """Append one trial as a JSON line (JSONL) — crash-safe experiment log."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _trial_key(
    grain: str,
    mode: str,
    combo: dict[str, Any],
    quick_mode: bool,
) -> tuple:
    """Identity of a trial: grain + mode + exact params + training budget.

    (The key keeps ``mode`` so point trials can never be confused with the
    quantile-mode trials still present in older on-disk run folders.)
    """
    params_json = json.dumps(combo, sort_keys=True, default=str)
    return (grain, mode, params_json, quick_mode)


RUN_FOLDER_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]{8}$")
"""Run folder name pattern: ``YYYY-MM-DD_HH-MM-SS_<run_id[:8]>``."""


def find_resume_trials(
    runs_root: Path, resume_from_dir: str, repo: Path | None = None
) -> list[Path]:
    """Locate ``trials.jsonl`` files referenced by ``resume_from_dir``.

    The reference may be a full/relative path (resolved against ``repo`` and
    ``runs_root``), a bare run-folder name, a grain folder, or the runs root.
    All on-disk layouts are matched — grain-first ``runs/<grain>/<run>/``,
    run-first ``runs/<run>/<grain>/`` and flat ``runs/<run>/`` — so resuming
    works no matter which layout the referenced run used.

    Args:
        runs_root (Path): The ``<base>/runs`` directory.
        resume_from_dir (str): Config-style reference (path or folder name).
        repo (Path | None): Repo root used to resolve relative references.

    Returns:
        list[Path]: Deduplicated, sorted ``trials.jsonl`` paths.
    """
    if not resume_from_dir:
        return []
    ref = Path(resume_from_dir)
    bases: list[Path] = []
    if ref.is_absolute():
        bases.append(ref)
    else:
        if repo is not None:
            bases.append(repo / ref)
        bases.append(runs_root / ref)
        if ref.parts and ref.parts[0] == "runs":
            # ref given relative to the base, e.g. "runs/pickup_point"
            bases.append(runs_root / Path(*ref.parts[1:]))
        bases.append(runs_root.parent / ref)
    found: list[Path] = []
    for base in bases:
        if base.is_dir():
            found.extend(base.rglob("trials.jsonl"))
    # Bare run-folder name referenced under a different layout axis.
    name = ref.name
    if RUN_FOLDER_RE.match(name):
        found.extend(runs_root.glob(f"*/{name}/trials.jsonl"))  # runs/<grain>/<run>/
        found.extend(runs_root.glob(f"{name}/trials.jsonl"))  # runs/<run>/ (flat)
    return sorted(set(found))


def load_resume_rows(resume_dir: Path) -> dict[tuple, dict[str, Any]]:
    """Load completed trials from a previous run's ``trials.jsonl``.

    Returns a dict keyed by :func:`_trial_key` so a new run can reuse any
    trial that was already fully evaluated (same grain, mode, params and
    quick_mode) instead of refitting it.
    """
    path = resume_dir / "trials.jsonl"
    rows: dict[tuple, dict[str, Any]] = {}
    if not path.exists():
        logger.warning("Resume dir %s has no trials.jsonl; starting fresh", resume_dir)
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        combo = {k: row[k] for k in HPS.params if k in row}
        key = _trial_key(
            row.get("grain", ""),
            row.get("mode", ""),
            combo,
            bool(row.get("quick_mode", False)),
        )
        rows[key] = row
    logger.info("Resume: loaded %d completed trials from %s", len(rows), path)
    return rows


def hpo_config_fingerprint() -> dict[str, Any]:
    """Config fingerprint identifying "the same search" for auto-resume.

    Two runs are interchangeable (completed trials reusable) only when every
    knob that changes the trial space or the fit matches: the sampled combos
    (search_type, n_trials, random_seed, params grid), the folds (cv_splits,
    holdout_days), the budget (max_n_estimators, early_stopping_rounds),
    scoring, grains and quick_mode.
    """
    return {
        "search_type": HPS.search_type,
        "n_trials": HPS.n_trials,
        "random_seed": HPS.random_seed,
        "scoring": HPS.scoring,
        "cv_splits": HPS.cv_splits,
        "holdout_days": HPS.holdout_days,
        "grains": list(HPS.grains),
        "early_stopping_rounds": HPS.early_stopping_rounds,
        "max_n_estimators": HPS.max_n_estimators,
        "params_grid": {k: list(v) for k, v in HPS.params.items()},
        "quick_mode": bool(settings.forecasting.quick_mode),
        # Changes the training panel itself, so trials computed under a
        # different lookback are not comparable and must not be resumed.
        "concept_lookback_days": settings.forecasting.concept_lookback_days,
    }


def find_auto_resume_trials(runs_root: Path) -> list[Path]:
    """Locate ``trials.jsonl`` files of the most recent interrupted matching run.

    A run counts as a candidate when each of its per-grain folders holds a
    ``hpo_config.json`` whose stored fingerprint equals the current config and
    a ``trials.jsonl``, but the run never COMPLETED. Completion markers:
    ``best_hyperparameters.json`` or ``experiments.json`` in the folder itself
    (flat / notebook per-grain layout), or ``experiments.json`` in the run-level
    sibling ``runs/<run_name>/`` (grain-first layout writes the final artifacts
    at run level, not per grain).

    Only interrupted runs NEWER than the most recent COMPLETED run are
    candidates — an interrupted run that predates a finished search is stale
    (the finished run supersedes it), so the next run trains fresh. Among the
    remaining candidates only the newest run folder (by timestamp name) is
    returned, across all layout variants (grain-first, run-first, flat).
    """
    fp = hpo_config_fingerprint()
    by_run: dict[str, list[Path]] = {}
    completed_runs: list[str] = []
    for cfg_path in runs_root.rglob("hpo_config.json"):
        run_dir = cfg_path.parent
        run_name = run_dir.name
        if not RUN_FOLDER_RE.match(run_name):
            continue
        run_level = runs_root / run_name
        completed = (
            (run_dir / "best_hyperparameters.json").exists()
            or (run_dir / "experiments.json").exists()
            or (run_level / "experiments.json").exists()
        )
        if completed:
            completed_runs.append(run_name)
            continue  # run finished; nothing to resume
        trials = run_dir / "trials.jsonl"
        if not trials.exists():
            continue
        try:
            stored = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if stored.get("config") != fp:
            continue
        by_run.setdefault(run_name, []).append(trials)
    if not by_run:
        return []
    # Ignore interrupted runs that predate the last completed run — the
    # completed search supersedes them, so a fresh full search is intended.
    # Run-level folders (runs/<run>/) with experiments.json also mark a
    # completed run, including runs from before hpo_config.json existed.
    if runs_root.is_dir():
        for child in runs_root.iterdir():
            if (
                RUN_FOLDER_RE.match(child.name)
                and (child / "experiments.json").exists()
            ):
                completed_runs.append(child.name)
    if completed_runs:
        last_completed = max(completed_runs)
        by_run = {
            name: files for name, files in by_run.items() if name > last_completed
        }
        if not by_run:
            return []
    newest = sorted(by_run, reverse=True)[0]
    return sorted(by_run[newest])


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
    po_features: pd.DataFrame | None = None,
    taxonomy_static: pd.DataFrame | None = None,
    pp_static: pd.DataFrame | None = None,
    progress_dir: Path | None = None,
    log: Any = None,
    on_trial: Callable[[dict[str, Any]], None] | None = None,
    resume_rows: dict[tuple, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run the hyperparameter search for one grain (point-estimate model).

    Returns (trial_rows, best_params) where best_params is keyed by
    ``"point:None"`` and maps to the best parameter dict found.

    Logging: pass the Dagster ``context.log`` as ``log`` so progress lines
    appear live in the UI/CLI event log. Every ``log_every_n_trials``-th trial
    is logged with its params, mean score, per-trial time, elapsed time and
    ETA; new best scores and per-target/per-grain milestones always log.
    ``log_fold_details = true`` additionally logs each fold's score and the
    early-stopping best iteration.

    When ``progress_dir`` is given, every completed trial is immediately
    appended to ``progress_dir/trials_partial.csv``, the running best params
    to ``progress_dir/best_so_far.json``, and a ``progress.json`` heartbeat
    (with timing/ETA) — so results survive even if the run is interrupted.
    ``on_trial`` (if given) is called with each trial row for cross-grain
    progress tracking.
    """
    log_fn = _log_fn(log)
    t_start = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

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
        log_fn.warning("[%s] Panel too large for HPO, skipping: %s", grain, exc)
        return [], {}

    if "pickup_point" in dimensions:
        panel = panel.merge(pp_features, on=["date", "pickup_point"], how="left")
        if po_features is not None:
            panel = panel.merge(po_features, on=["date", "pickup_point"], how="left")
        if pp_static is not None:
            panel = panel.merge(pp_static, on="pickup_point", how="left")
    if "main_category" in dimensions:
        panel = panel.merge(
            build_main_category_daily_features(level_sales),
            on=["date", "main_category"],
            how="left",
        )
        if taxonomy_static is not None:
            panel = panel.merge(taxonomy_static, on="main_category", how="left")
    if supply_features is not None:
        panel = panel.merge(supply_features, on="date", how="left")
    featured = add_time_features(panel, dimensions)
    folds = _temporal_folds(
        featured, grain, HPS.cv_splits, HPS.holdout_days, log=log_fn
    )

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
                train,
                test,
            )
        )

    combos = _iter_param_combos(log=log_fn)
    trial_rows: list[dict[str, Any]] = []
    best_params: dict[str, dict[str, Any]] = {}
    best_scores: dict[str, float] = {}

    # Only the point-estimate model is searched (no quantile regressors).
    targets: list[tuple[str, float | None]] = [("point", None)]

    total_trials = len(combos) * len(targets)
    log_fn.info(
        "[%s] Starting HPO: %d param combos x %d targets = %d trials, %d folds each",
        grain,
        len(combos),
        len(targets),
        total_trials,
        len(folds),
    )

    trial_idx = 0
    trial_times: list[float] = []
    partial_csv = progress_dir / "trials_partial.csv" if progress_dir else None
    partial_jsonl = progress_dir / "trials.jsonl" if progress_dir else None
    best_json = progress_dir / "best_so_far.json" if progress_dir else None
    heartbeat = progress_dir / "progress.json" if progress_dir else None

    def _heartbeat(**extra: Any) -> None:
        if heartbeat is not None:
            elapsed = time.perf_counter() - t_start
            remaining = total_trials - trial_idx
            eta = (
                (sum(trial_times) / len(trial_times)) * remaining
                if trial_times and remaining
                else 0.0
            )
            _write_json_atomic(
                {
                    "grain": grain,
                    "trial": trial_idx,
                    "total_trials": total_trials,
                    "pct_done": (
                        round(100.0 * trial_idx / total_trials, 1)
                        if total_trials
                        else 100.0
                    ),
                    "best_scores": {k: round(v, 6) for k, v in best_scores.items()},
                    "elapsed_seconds": round(elapsed, 1),
                    "eta_seconds": round(eta, 1),
                    "started_at": started_at,
                    "updated_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                    **extra,
                },
                heartbeat,
            )

    for mode, quantile in targets:
        target_label = (
            mode if quantile is None else f"quantile_p{int(round(quantile * 100))}"
        )
        log_fn.info(
            "[%s] target %s START (mode=%s, %d combos x %d folds)",
            grain,
            target_label,
            mode,
            len(combos),
            len(folds),
        )
        for combo in combos:
            trial_idx += 1
            rkey = _trial_key(grain, mode, combo, settings.forecasting.quick_mode)
            resumed_from = resume_rows.get(rkey) if resume_rows else None
            t_trial = time.perf_counter()
            if resumed_from is not None:
                # Trial already fully evaluated in a previous (interrupted)
                # run — reuse its score instead of refitting.
                fold_scores = list(resumed_from.get("fold_scores", []))
                mean_score = float(resumed_from["score"])
                trial_seconds = 0.0
                log_fn.info(
                    "[%s] %s trial %d/%d | RESUMED from previous run (score=%.6f, params=%s)",
                    grain,
                    target_label,
                    trial_idx,
                    total_trials,
                    mean_score,
                    json.dumps(combo, sort_keys=True, default=str),
                )
            else:
                fold_scores = []
                per_series = is_per_series_grain(grain)
                for fold_idx, fold in enumerate(fold_data, start=1):
                    train_x, train_y, test_x, test_y = fold[:4]
                    if per_series:
                        score = _score_fold_per_series(
                            combo, fold[4], fold[5], dimensions
                        )
                    else:
                        model = _build_model(combo)
                        score = _score_fold(model, train_x, train_y, test_x, test_y)
                    if math.isnan(score):
                        score = float("inf")
                    fold_scores.append(score)
                    if HPS.log_fold_details:
                        log_fn.info(
                            "[%s] %s trial %d fold %d/%d | score=%.6f | best_iteration=%s",
                            grain,
                            target_label,
                            trial_idx,
                            fold_idx,
                            len(fold_data),
                            score,
                            getattr(model, "best_iteration", None),
                        )
                mean_score = float(np.mean(fold_scores))
                trial_seconds = time.perf_counter() - t_trial
                trial_times.append(trial_seconds)
            elapsed = time.perf_counter() - t_start
            remaining = total_trials - trial_idx
            eta = (
                (sum(trial_times) / len(trial_times)) * remaining
                if trial_times and remaining
                else 0.0
            )
            row: dict[str, Any] = {
                "grain": grain,
                "mode": mode,
                "quantile": quantile,
                "trial": trial_idx,
                "score": mean_score,
                "fold_scores": fold_scores,
                "trial_seconds": round(trial_seconds, 3),
                "elapsed_seconds": round(elapsed, 1),
                "quick_mode": settings.forecasting.quick_mode,
                "resumed": resumed_from is not None,
                **combo,
            }
            trial_rows.append(row)

            key = f"{mode}:{quantile}"
            is_new_best = key not in best_scores or mean_score < best_scores[key]
            if is_new_best:
                best_scores[key] = mean_score
                best_params[key] = combo

            # Incremental persistence: append the trial + refresh best/heartbeat
            # so partial results are on disk even if the run is interrupted.
            if partial_csv is not None:
                _append_trial_csv(row, partial_csv)
            if partial_jsonl is not None:
                _append_trial_jsonl(row, partial_jsonl)
            if best_json is not None:
                merged_best: dict[str, Any] = {}
                if best_json.exists():
                    try:
                        merged_best = json.loads(best_json.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        merged_best = {}
                merged_best.update({f"{grain}|{k}": v for k, v in best_params.items()})
                _write_json_atomic(merged_best, best_json)
            _heartbeat(
                target=target_label,
                last_params=combo,
                last_score=round(mean_score, 6),
                fold_scores=[round(s, 6) for s in fold_scores],
                trial_seconds=round(trial_seconds, 2),
            )
            if on_trial is not None:
                on_trial(row)

            if (
                trial_idx % HPS.log_every_n_trials == 0
                or trial_idx == total_trials
                or is_new_best
            ):
                params_str = ",".join(f"{k}={v}" for k, v in combo.items()) or "{}"
                log_fn.info(
                    "[%s] %s trial %d/%d (%.0f%%) | score=%.6f%s | %s | trial %s | elapsed %s | ETA %s",
                    grain,
                    target_label,
                    trial_idx,
                    total_trials,
                    100.0 * trial_idx / total_trials,
                    mean_score,
                    " NEW BEST" if is_new_best else "",
                    params_str,
                    format_duration(trial_seconds),
                    format_duration(elapsed),
                    format_duration(eta),
                )

        log_fn.info(
            "[%s] target %s DONE | best score %.6f | best params %s | grain elapsed %s",
            grain,
            target_label,
            best_scores.get(f"{mode}:{quantile}", float("inf")),
            best_params.get(f"{mode}:{quantile}", {}),
            format_duration(time.perf_counter() - t_start),
        )

    log_fn.info(
        "[%s] grain DONE | %d trials in %s",
        grain,
        total_trials,
        format_duration(time.perf_counter() - t_start),
    )
    return trial_rows, best_params
