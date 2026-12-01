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

### Running Dagster

Start the Dagster UI web server:

```bash
dg dev
```

Open http://localhost:3000 in your browser to see the project.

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

## Learn more

To learn more about this template and Dagster in general:

- [Dagster Documentation](https://docs.dagster.io/)
- [Dagster University](https://courses.dagster.io/)
- [Dagster Slack Community](https://dagster.io/slack)
