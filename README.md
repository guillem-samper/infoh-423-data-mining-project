# dagster-data-mining

Data-mining pipeline for **Happy Hours Market** (Brussels): a Dagster project that
cleans the raw supply/order data, mines product associations, and forecasts next-day
demand per pickup point and per main category.

Everything runs as **Dagster assets** — the whole pipeline can be rerun on fresh raw
data by replacing the parquet files and materializing the assets (see
[Running Dagster](#running-dagster)).

## The three workstreams

The project implements three of the course workstreams, one per package under
`src/dagster_data_mining/defs/`:

| Workstream | Package | What it does | Main outputs |
|---|---|---|---|
| **1 — Data quality & availability** | `defs/data_quality/` | Cleans the four raw tables (`prep_customers`, `prep_pickup_orders`, `prep_product_reference`, `prep_product_snapshots`), counting how many rows each rule affects; reconstructs daily product availability; produces a data-quality report, an independent validation of the cleaned tables, and an HTML dashboard. Runs daily via the `data_quality_daily` schedule. | `data/processed/clean_*.parquet`, `data_quality_report.{csv,json}`, `data_quality_validation.{csv,json}`, `daily_availability*.parquet`, HTML dashboard under `data/results/workstream_1/` |
| **6 — Products bought together** | `defs/product_associations/` | Mines association rules from baskets (one `order_id` = one basket) at product / concept / category levels with statistical tests (hypergeometric, Fisher, Mantel-Haenszel) and stability checks; evaluates a rule-based recommender; serves temporary recommendations for the dashboard. Analysis scripts live in `analysis/products_bought_together/`. | versioned rule runs under `data/processed/products_bought_together/`, evaluation artifacts, recommendation outputs |
| **3 — Daily sales forecasting** | `defs/sales_forecasting/` | Builds a dense daily panel per series (pickup point, main category) with lag/rolling/calendar and lagged business-context features, then trains an XGBoost **demand classifier** ("traffic light": Low / Normal / High, + Very high for categories) per grain, in a pooled (`global`) and a `per_series` variant; serves a recursive 7-day class forecast from the saved model versions. Full report: `documentation/workstream_3_demand_classification_report.md`. | run artifacts in `data/results/workstream_3/runs/<run>/`, models in `data/models/<model>/`, served forecasts in `data/results/workstream_3/inference/<model>/`, HTML outlook dashboard + Streamlit app |

Shared raw ingestion (`defs/shared/raw_ingestion.py`) defines the `raw_*` assets and
the `DataPaths` resource; all paths, thresholds, features, and model parameters are
configured in **`config/config.toml`** (loaded by `src/dagster_data_mining/load_config.py`).

### Workstream 3 asset graph

```
raw_customers ─► prep_customers ─► prep_order_lines ─┐
raw_pickup_orders ─► prep_pickup_orders ──────────────┼─► prep_daily_sales ─┬─► train_demand_classification ─┐
raw_product_reference ─► prep_product_reference ──────┤                      ├─► infer_demand_classification ─┼─► demand_outlook_dashboard
raw_product_snapshots ─► prep_product_snapshots ─► prep_supply_features ──┘                                    │
                                            (optional regressor: train_forecast / hpo_forecast / infer_forecast / report_forecast_run)
```

> **Note on the regressor:** the code also contains a units-sold *regressor*
> (`train_forecast` / `infer_forecast` / `hpo_forecast`, XGBoost `count:poisson`),
> but it is **not used**: `[model].models_to_train = []` in `config/config.toml`
> disables it by default. The **validated pipeline is the demand-classification
> one** (`train_demand_classification` → `infer_demand_classification`, under
> `[classification]`) — use that for results and dashboards.

Detailed documentation per workstream is in `documentation/`
(`3.data_cleaning.md`, `4.daily_sales_forecasting.md`, `5.products_bought_together.md`,
plus the classification-focused `workstream_3_demand_classification_report.md`).

## Getting started

### Installing dependencies

**Option 1: uv**

Ensure [`uv`](https://docs.astral.sh/uv/) is installed following their [official documentation](https://docs.astral.sh/uv/getting-started/installation/).

Create a virtual environment and install the required dependencies using _sync_:

```bash
uv sync --extra forecasting
```

The `forecasting` extra is needed because Dagster loads the sales-forecasting
definitions, which import XGBoost.

Then activate the virtual environment:

| OS | Command |
| --- | --- |
| macOS / Linux | `source .venv/bin/activate` |
| Windows | `.venv\Scripts\activate` |

**Option 2: pip**

```bash
python3 -m venv .venv
pip install -e ".[forecasting]" dagster-dg-cli dagster-webserver
```

### Running Dagster

Start the Dagster UI (all assets, jobs, the daily schedule, and sensors are
auto-discovered from `src/dagster_data_mining/defs/`):

```bash
dg dev
```

Open http://localhost:3000. Run from the activated virtual environment
(`source .venv/bin/activate`), or prefix with the venv, e.g.
`.venv/bin/dg dev`.

### Running Dagster + the Streamlit UI together

To also get the project-wide Streamlit app (sidebar pages for product
associations, the data-quality report, and daily sales forecasting), start
both with one command:

```bash
python -m project_app.run_app
```

This launches `dg dev` and Streamlit together: Dagster at
http://localhost:3000 and Streamlit at http://localhost:8501. Press Ctrl+C to
stop both. (Both commands verified working: Dagster and Streamlit answered
HTTP 200 on their ports.) Run it with the project's virtual environment
activated so `project_app` is importable, e.g. `.venv/bin/python -m
project_app.run_app`.

Add a workstream page as a new Python file under `src/project_app/pages/`;
Streamlit discovers pages in that directory automatically. Dagster remains
the orchestrator for data assets and jobs.

To run the demand-classification flow end to end (Dagster executes upstream assets in
dependency order automatically):

```bash
dagster asset materialize -m dagster_data_mining.definitions --select train_demand_classification
dagster asset materialize -m dagster_data_mining.definitions --select infer_demand_classification
```

To serve forecasts on new raw data, replace the parquet files at the `[paths]` in
`config/config.toml` and materialize `infer_demand_classification` — it rebuilds the
panel through the same preparation assets as training, so features cannot drift.

Other useful entry points: `data_quality_job` (workstream 1, also scheduled daily at
06:00 Europe/Brussels), `mine_product_associations` (workstream 6 rules),
`evaluate_association_rules`, `evaluate_recommendations`,
`generate_temporary_recommendations`, and `hpo_forecast` (overnight hyperparameter
search for the forecasting models).

To validate forecasts over multiple historical windows without Dagster, run:

```bash
uv run --extra forecasting python -m analysis.workstream_3_rolling_backtest \
  --daily-sales data/results/workstream_3/runs/<latest run>/daily_sales_by_pickup_product.parquet \
  --output data/results/workstream_3/rolling_backtest \
  --require-xgboost
```

The rolling backtest applies early stopping within each training fold and
writes fold metrics, predictions, and the settings/selected round counts to
the output directory.

## Combined forecast dashboard (workstream 3)

A demand outlook is available in the project app's **Daily Sales Forecasting**
page. Materializing `demand_outlook_dashboard` writes the HTML report and a
matching snapshot; the Streamlit page reads that snapshot rather than mixing
independent latest inference outputs. See
[Daily Sales Forecasting](documentation/4.daily_sales_forecasting.md) for details.

## Tests

```bash
.venv/bin/python -m pytest tests -q
```

## Dashboards

- **Workstream 3 combined dashboard** (read-only Streamlit app over the latest Dagster
  run and served inference outputs):

  ```bash
  .venv/bin/streamlit run analysis/combined_dashboard.py
  ```

  Tabs: Overview (KPIs + confusion matrix), Pickup points (next-day classes + served
  7-day horizon), Main categories (confusion matrix, per-category accuracy, class
  series, served class probabilities), Combined view. It reads
  `data/results/workstream_3/runs/<latest run>/` and
  `data/results/workstream_3/inference/<model>/`; materialize
  `train_demand_classification` then `infer_demand_classification` to refresh.
- **Workstream 1** produces a self-contained HTML data-quality/availability dashboard
  as a Dagster asset output under `data/results/workstream_1/`; **workstream 3** also
  writes a standalone `demand_outlook_dashboard.html` under
  `data/results/workstream_3/`.

## Repository layout

```
config/config.toml                          all paths, thresholds, features, model params
src/dagster_data_mining/
  definitions.py                            Dagster entry point (loads defs/)
  load_config.py                            pydantic-settings wrapper around config.toml
  defs/shared/raw_ingestion.py              raw_* assets + DataPaths resource
  defs/data_quality/                        workstream 1
  defs/product_associations/                workstream 6 (+ pbt/ mining library)
  defs/sales_forecasting/                   workstream 3
analysis/                                   standalone scripts (backtests, dashboards, WS6 tasks)
notebooks/                                  exploratory notebooks (e.g. demand classification)
documentation/                              per-workstream documentation
tests/                                      pytest suite
data/raw/  data/processed/  data/results/  data/models/   inputs and generated artifacts
```

## Learn more

- [Dagster Documentation](https://docs.dagster.io/)
- [Dagster University](https://courses.dagster.io/)
- [Dagster Slack Community](https://dagster.io/slack)
