# Workstream 3 — Demand classification ("traffic light" forecasting): full report

Workstream 3 explained as a pure demand-classification pipeline, exactly as the current
`config/config.toml` configures it (`models_to_train = []` — no regressor is trained;
`[classification].enabled = true` is the only model output).

## 1. What the pipeline does

Instead of predicting a number of units, workstream 3 predicts **which demand level each
series will have tomorrow**, as a small number of ordered classes per series:

- **Grains** (`[classification].grains = ["main_category", "pickup_point"]`): one model per
  **main category** (units sold per category per day across all pickup points) and one per
  **pickup point** (units sold per point per day). These are separate models, not a
  pickup_point × category cross.
- **Classes** (`n_classes`, `class_names`): each series' daily `units_sold` is binned into
  demand bands using **per-series quantiles computed on the training split only**
  (`binning = "quantile"`). Default: 3 classes — `Low (green)`, `Normal (orange)`,
  `High (red)`. Main category gets a 4th class, `Very high (dark red)`
  (`[classification.per_grain.main_category]`).
- **Horizon**: next day, extendable recursively to `horizon_days = 7` at inference
  (`[inference]`).

## 2. Data used

Four raw parquet files, configured in `[paths]` and loaded by the `raw_*` assets via the
`DataPaths` resource:

| File | Used for |
|---|---|
| `customer_orders_2024-01_2026-08.parquet` | the actual target series: order lines (`order_datetime`, `pickup_point`, `ean_code`, `quantity`, prices, `date_type`, `expiry_date`, `timeslot`, `regular_client`, …) |
| `pickup_point_orders_2024-01_2026-08.parquet` | a separate, ~10× larger pickup-point order stream → `po_*` lagged features |
| `product_reference.parquet` | taxonomy (`main_category`, `product_concept`), bio flag, unit info → category-level features and the `main_category` grain |
| `product_snapshots_bruxelles_2024-01_2026-08.parquet` | daily stock/sell-through per EAN → date-level supply features (`day_total_stock`, `day_stockout_rate`, `day_sell_through`, …) |

## 3. Transformations (lineage)

```
raw_* ─► prep_* (data quality, workstream 1) ─► WS3 prep assets ─► panel ─► features ─► classes ─► model
```

1. **Cleaning** (`prep_customers`, `prep_pickup_orders`, `prep_product_reference`,
   `prep_product_snapshots`): EAN normalization, date flooring, far-future expiry capped at
   +365 days (`max_reasonable_expiry_days`), validity rules — price
   `0 < new_price < old_price`, quantity > 0, `date_type ∈ {DLC, DDM}` with DLC invalid
   after expiry and DDM allowed a 90-day grace (`ddm_grace_days`), valid-first/max-quantity
   dedup on `(order_id, ean_code)`, quantity capped at 100; snapshot duplicates aggregated
   on `(snapshot_date, ean_code, shop_branch)` with stock-balance enforcement. Each returns
   `{"data", "issues"}` and writes `data/processed/clean_*.parquet`.
2. **`prep_order_lines`**: re-validates the cleaned orders idempotently and derives
   per-line fields: `discount_pct`, `days_to_expiry`, `is_urgent` (≤ `urgent_expiry_days = 3`),
   `is_dlc`, `days_past_ddm`, `is_hot_deal` (discount ≥ `hot_deal_threshold = 0.3`),
   `is_evening`, `regular_client`.
3. **`prep_daily_sales`**: aggregates to `daily_sales_by_pickup_product.parquet`
   (date × pickup_point × ean: `units_sold`, plus taxonomy), and builds the side feature
   tables: `pickup_point_daily_features.parquet` (16 columns: orders, unique customers,
   basket size, discount stats, hot-deal/urgent/DLC/DDM ratios, evening/regular ratios…),
   `pickup_order_daily_features.parquet` (`po_*`), `main_category_static_features.parquet`,
   `discount_summary.csv`.
4. **`prep_supply_features`**: `daily_supply_features.parquet` (one row per date).

## 4. Panel and features

`prepare_grain_features` (shared verbatim by training and inference, so serving can't
drift) builds a **dense daily panel** per grain: aggregate `daily_sales` to
`(date, dimension)` → `units_sold`; zero-fill missing days from each series' first sale;
hard cap `max_rows_panel = 5,000,000` rows. Then merge the pp/po/category/supply feature
tables and run `add_time_features`:

- **History** (all strictly lagged, per series): `lag_{1,2,3,5,6,7,8,13,14,21,28}`
  (`feature_lags`), `rolling_{mean,std,min,max}_{3,7,14,28}`, `trend_7/14`, `ewma_7/28`,
  `momentum_3_7`, `momentum_7_28`, `history_days`, demand-shape (`lag_delta_*`,
  `lag_pct_change_7`, `days_since_sale`, `zero_streak`).
- **Calendar**: weekday/weekend/month/quarter, sin/cos annual and weekly cycles, Belgian
  holidays (`is_holiday`, `days_to_holiday`), `is_payday`.
- **Business context, lagged only**: same-day columns (orders, discounts, stock…) are
  excluded because they leak the target (measured on the holdout: error 0.02 with vs 0.36
  without); they enter only as `*_lag1/lag2/lag3/lag7`, plus a `_lag24h` copy of every
  numeric feature (`lag_24h_features = true`, valid because same-day data is assumed
  available when predicting tomorrow).
- **Statics, unlagged**: category attributes (`mc_*`) and per-pickup-point history stats
  (`pp_static_*`) — the latter computed **as of the training cutoff** during training so the
  holdout never leaks; on all history at serving time.

## 5. Target: demand classes

`demand_bin_edges` computes per-series quantile edges `[i/n_classes]` of `units_sold` **on
training rows only**, plus a `"__global__"` fallback for unseen series;
`assign_demand_classes` maps each row to class id 0..k−1 via `np.digitize`. Quantile ties
can collapse a series' classes; labels are remapped to contiguous ids, and single-class
series get a constant classifier.

## 6. Model, training, evaluation (`train_demand_classification`)

- **Model**: `XGBClassifier`, `objective = "multi:softprob"`, `eval_metric = "mlogloss"`,
  `num_class` set from `n_classes`. Params from `[classification.xgboost_parameters]`: 5,000
  rounds, depth 3, lr 0.05, subsample/colsample 0.7, λ = 5.0, min_child_weight 5, γ = 0.5,
  `tree_method="hist"`, seed 42 — deliberately strongly regularized because an early run
  overfit (train mlogloss 0.66 vs holdout 1.04); early stopping on the holdout
  (`early_stopping_rounds = 50`) trims the budget.
- **Split**: strictly chronological holdout of `holdout_days = 56` trailing days
  (`test_days = min(56, max(7, ⌈20% of span⌉))`), with a hard guard
  `train.date.max() < test.date.min()`.
- **Two variants per grain** (`VARIANTS = ("global", "per_series")`):
  - `global` — one pooled classifier over all series (model-store name
    `demand_classification_<grain>`);
  - `per_series` — one classifier per series with ≥ `per_series_min_train_days = 180`
    training days; shorter/unseen series fall back to the pooled `"__global__"` model
    (stored as `demand_classification_<grain>_per_series`).
- **Evaluation on the holdout**: accuracy, macro and weighted F1, per-class
  `classification_report`, confusion matrix; figures per variant: confusion matrix,
  per-category confusion heatmaps, class time-series (actual vs predicted).
- **Final refit for serving**: refit on all data with early stopping off and
  `n_estimators = best_iteration + 1`; saved as an immutable version in the model store
  `data/models/<model_name>/<ts>_<run_id8>__<name>.{joblib,json}` (payload: feature list,
  class names, variant, bin edges, fitted classifiers; metadata: metrics, data range,
  config, library versions) with a `latest.json` pointer. Quick mode (`quick_mode`,
  10 estimators) never saves to the store.
- **Notebook mirror**: `notebooks/demand_classification_pickup_point.ipynb` runs the same
  production functions on the `pickup_point` grain for both variants; its export cell
  (cell 24) writes per variant to `data/results/debug/notebook_classification_pickup_point/`:
  `holdout_predictions_<variant>.parquet` (actual/predicted class + per-class
  probabilities), `next_day_demand_classes_<variant>.parquet`,
  `per_class_report_<variant>.csv`, `train_bin_edges_<variant>.csv` (per-point quantile
  edges), and `run_summary.json` (metrics + split per variant).

## 7. Inference (`infer_demand_classification`)

Same upstream assets rebuild the panel (`raw_*` → `prep_*` → `prep_daily_sales` →
`prep_supply_features`), so serving on new data means only replacing the raw files and
materializing the asset. The asset loads `[inference].model_version` (`"latest"` or a
version prefix), **validates** the panel against the saved metadata (dimensions present,
all trained features present/non-NaN, data not older than the model's training end —
failure aborts the run), then predicts **recursively for `horizon_days = 7`**: each
predicted day is fed back as `units_sold` (the class's bin midpoint as the units proxy) so
the next day's lag/rolling features see it. Output per series and day:
`predicted_class_id`, `predicted_class`, per-class probabilities `p_<class>`,
`predicted_units`.

Outputs (never overwritten, `_2` suffix on collision, `latest.json` pointer):

```
data/results/workstream_3/inference/demand_classification_<grain>[_per_series]/
    <start>_to_<end>/<ts>_<run_id8>/{predictions.parquet, metadata.json}
```

Training-run artifacts go to `data/results/workstream_3/runs/<YYYY-MM-DD_HH-MM-SS>_<run_id8>/`:
`classification_predictions_<grain>_<variant>.parquet`,
`classification_metrics_<grain>_<variant>.csv`, `classification_run_summary.json`, and
figures under `figures/` (confusion matrices, class time series).

## 8. Dashboards

- **`demand_outlook_dashboard` asset** → self-contained HTML at
  `data/results/workstream_3/demand_outlook_dashboard.html` (+ `demand_outlook_dashboard_latest.json`):
  KPIs (period, horizon days, classifier holdout accuracy per variant, global-vs-per-series
  agreement), main-category × day class heatmap, expected demand per day, stacked
  class-probability bars, recent actual pickup-point × category mix, category outlook table
  (next-day class + probabilities), and alerts for categories in the top classes.
- **`analysis/combined_dashboard.py`** (read-only Streamlit): reads `runs/<latest>/` and
  `inference/<model>/` — Overview (KPIs + confusion matrix), Pickup points (next-day classes +
  served horizon), Main categories (confusion matrix, per-category accuracy, class series,
  served class probabilities), Combined view. Refresh by materializing
  `train_demand_classification` then `infer_demand_classification`.

## 9. Key knobs (from `config/config.toml`)

- `[classification]`: `enabled`, `grains`, `n_classes`/`class_names` (+ per-grain override),
  `binning = "quantile"`, full `xgboost_parameters` table.
- `[feature_engineering]`: `feature_lags`, `rolling_windows`, `lag_24h_features`,
  `excluded_features`, and the ~110-name `numeric_features` list (lagged context only;
  same-day columns excluded as leakage).
- `[inference]`: `enabled`, `model_version = "latest"`, `horizon_days = 7`.
- `[forecasting]`: `holdout_days = 56`, `max_rows_panel = 5M`, `quick_mode`,
  `per_run_output_dirs`, figure knobs; `[model]`: `early_stopping_rounds = 50`,
  `per_series_min_train_days = 180`.
- `[paths]`: the four raw inputs, `sales_forecasting_output_dir = "data/results/workstream_3"`,
  `model_storage_dir = "data/models"`, `inference_output_dir = "data/results/workstream_3/inference"`.

## 10. Caveat

Classes are relative: bin edges are per-series quantiles, so "High (red)" means high *for
that pickup point/category*, not an absolute volume. And the target is observed sales —
zero-filled days may partly be stockouts, so a "Low" class can mean "not offered" rather
than "no demand".
