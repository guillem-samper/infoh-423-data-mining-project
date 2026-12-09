# dagster_data_mining

## Getting started

### Installing dependencies

**Option 1: uv**

Ensure [`uv`](https://docs.astral.sh/uv/) is installed following their [official documentation](https://docs.astral.sh/uv/getting-started/installation/).

Create a virtual environment, and install the required dependencies using _sync_:

```bash
uv sync --extra forecasting
```

The forecasting extra is needed at startup because Dagster loads the sales-forecasting definitions, which import XGBoost.

Then, activate the virtual environment:

| OS | Command |
| --- | --- |
| MacOS | ```source .venv/bin/activate``` |
| Windows | ```.venv\Scripts\activate``` |

**Option 2: pip**

Install the python dependencies with [pip](https://pypi.org/project/pip/):

```bash
python3 -m venv .venv
```

Then activate the virtual environment:

| OS | Command |
| --- | --- |
| MacOS | ```source .venv/bin/activate``` |
| Windows | ```.venv\Scripts\activate``` |

Install the required dependencies:

```bash
pip install -e ".[forecasting]" dagster-dg-cli dagster-webserver
```

### Running the project UI

Start Dagster and the project-wide Streamlit app together:

```bash
python -m project_app.run_app
```

Dagster is available at http://localhost:3000 and Streamlit at
http://localhost:8501. The Streamlit sidebar contains separate pages for
product associations, the data-quality report, and daily sales forecasting.
Add a workstream page as a new Python file under `src/project_app/pages/`;
Streamlit discovers pages in that directory automatically. Dagster remains
the orchestrator for data assets and jobs.

To run the sales-forecasting flow, materialize one of its result assets:
`next_day_forecasts`, `forecast_metrics`, or `forecast_test_predictions`.
Include the upstream assets (`raw_customers`, `raw_product_reference`,
`forecast_order_lines`, `forecast_order_audit`, and `forecast_daily_sales`) in
the materialization selection. Dagster will execute them in dependency order.
The daily sales table and forecast result files are written to the output
directory configured in `config/config.toml`.

To validate forecasts over multiple historical windows, run:

```bash
uv run --extra forecasting python -m analysis.workstream_3_rolling_backtest \
  --daily-sales data/results/figures/workstream_3/daily_sales_by_pickup_product.parquet \
  --output data/results/figures/workstream_3/rolling_backtest \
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

A read-only Streamlit dashboard combining both workstream-3 streams — pickup-point
units-sold regression and main-category demand classification — from the latest
Dagster run and served inference outputs:

```bash
.venv/bin/streamlit run analysis/combined_dashboard.py
```

Tabs: Overview (KPIs + confusion matrix), Pickup points (holdout actual vs predicted,
per-point WAPE, served 7-day forecast), Main categories (confusion matrix, per-category
accuracy, class series, served class probabilities), Combined view (both streams side
by side for the same horizon). It reads `data/results/workstream_3/runs/<latest run>/`
and `data/results/workstream_3/inference/<model>/`; materialize `train_forecast`,
`train_demand_classification` and then `infer_forecast`, `infer_demand_classification`
to refresh the data.

## Learn more

To learn more about this template and Dagster in general:

- [Dagster Documentation](https://docs.dagster.io/)
- [Dagster University](https://courses.dagster.io/)
- [Dagster Slack Community](https://dagster.io/slack)
