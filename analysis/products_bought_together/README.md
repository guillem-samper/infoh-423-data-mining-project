# Products Bought Together: Task 1

## Task 3: Dagster and dashboard

Install the project with its development and forecasting dependencies, then run Dagster and the dashboard in separate terminals from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[forecasting]" dagster-dg-cli dagster-webserver
.\.venv\Scripts\dg.exe dev
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\dagster_data_mining\defs\product_associations\dashboard.py
```

After changing the dashboard's imported Python modules, restart the Streamlit server so it loads the new module definitions. A running server can otherwise retain an older module and report an import error even when the symbol exists on disk.

In Dagster, materialize the shared `raw_customers`, `raw_product_reference`, `raw_product_snapshots`, and `clean_customers` assets first, then manually materialize `mine_associations` or launch `mine_product_associations`. The mining configuration defaults to [the production configuration](../../src/dagster_data_mining/defs/product_associations/config.yaml); override `config_path` in the asset configuration for another YAML file. There is no automatic mining schedule. The asset saves a new complete, versioned directory under `data/processed/products_bought_together` and records its path and counts in Dagster. Set `DAGSTER_HOME` to an existing persistent directory before starting Dagster if run history and the default asset IO manager's data should survive restarts; otherwise `dg dev` uses temporary storage and the upstream assets must be materialized again after restarting.

To run evaluations, launch `evaluate_association_rules` or `evaluate_recommendations` in Dagster with the selected mining directory:

```yaml
ops:
	evaluate_rules: # use evaluate_recommender for the recommender job
		config:
			rule_dir: 'C:/path/to/data/processed/products_bought_together/<run>'
```

Rule evaluation saves under `rule_evaluations/`; recommender evaluation saves under `task2/`. Each job logs an asset materialization with the output path and selected rule run; these independently selected artifacts do not imply a dependency on the most recent mining materialization. Recommender evaluation settings are in [the production evaluation configuration](../../src/dagster_data_mining/defs/product_associations/recommender_config.yaml). Evaluation is manual and never changes frozen training rules. The 2026 test period was previously examined and is not an untouched holdout. Full-data mining and evaluation can exhaust memory, especially with the default 1,000 bootstrap samples.

Popularity is counted once during mining and saved in the selected run's training catalogue. There is no daily popularity refresh. Current stock and stock-dependent backfill remain disabled.

In the dashboard, choose a completed mining run, then browse the main rule measures or build a basket of up to ten products and concepts by name or EAN. Choose the recommendation intent, method and output type before generating a view. Only the requested view is computed in a separate process, and the first ten results are displayed. Searching again, changing the basket or settings, or navigating away cancels the active process and clears its result. A 90-second watchdog terminates abandoned workers and removes temporary files. Dashboard requests do not appear in Dagster run history. The independent Dagster recommendation job still generates all six lists in memory.

Older runs without a saved catalogue reconstruct it from current raw inputs. Only the recorded training basket count can be checked; matching input contents and the static reference's historical provenance cannot be verified. New runs save the training catalogue and taxonomy; their input contents are not fingerprinted either. Direct product-to-own-concept rules in legacy runs are removed when displayed or recommended without modifying their files. Old evaluations reflect the previous policy.

Validate the integration with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/product_associations analysis/products_bought_together/test_task1.py analysis/products_bought_together/test_task2.py tests/data_quality/test_clean_customers.py
```

## Task 1: Analysis command

Run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe analysis\products_bought_together\run_task1.py
```

Use `--config <path>` to select a YAML configuration, or `--output-root <path>` to choose an output directory. Settings and defaults are in [config.yaml](config.yaml). Each run creates a new timestamped directory under `data/processed/products_bought_together/`; it does not overwrite prior rule runs. The shared cleaning assets also write their normal `clean_customers.parquet` and `clean_product_reference.parquet` outputs in `data/processed`.

The analysis command requires the repository environment and the tested statistical helpers in [products_bought_together_2/src/pbt](../products_bought_together_2/src/pbt). The Dagster package contains its own copies of the required helpers. Available memory is checked against `minimum_available_gib` before loading data and before intensive mining. The default is currently `0.0` to disable the preflight floor for the requested run; the full-data workload can still exhaust system memory.

Outputs in each run directory:

| File | Contents |
| --- | --- |
| `full_rules.parquet` | Directed positive-association rules, including same-parent pairs at the same level but excluding direct product-to-own-concept pairs; scored by directional confidence. |
| `interesting_rules.parquet` | Directed product, concept, and category rules with their composite score and clearest-level mapping. |
| `clearest_rules.parquet` | One actual rule at the most general verified clear level per combination. |
| `item_cosine.parquet` | Every observed unordered product and concept pair, including one-user pairs, with exact cosine and counts. |
| `training_candidates.parquet` | Pair-level evidence, test-family q-values, component percentiles, eligibility and clear-level flags. |
| `catalogue.parquet`, `taxonomy.parquet`, `ancestors.parquet` | Frozen training popularity, names, and taxonomy. |
| `evaluation_full_rules.parquet`, `evaluation_interesting_rules.parquet` | Frozen rules with test measures, directional predictive gain, bootstrap intervals, and persistence. |
| `evaluation_summary.parquet` | Test lift agreement, persistence and top-K comparison by level and rule set. |
| `level_comparison.parquet` | Coverage, FDR survival, stability, distinct rules and redundancy by taxonomy level. |
| `sensitivity.parquet` | Comparisons for support, R, and removing single-product baskets. |
| `manifest.json` | Configuration, windows, output counts, provenance and decisions. |

Run the focused checks from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q analysis/products_bought_together/test_task1.py tests/data_quality/test_clean_customers.py
```

The detailed statistical definitions, interpretation and limitations are in [the workstream documentation](../../documentation/5.products_bought_together.md). A successful synthetic test does not imply that a full-data run has been completed.

## Task 2: Recommender

Choose a completed Task 1 run directory, then search its reconstructed catalogue or request recommendations. Identifiers are entered explicitly as `product:EAN` or `concept:NAME`; search shows valid identifiers, including known products not sold in training.

```powershell
$run = 'data/processed/products_bought_together/<task1-run>'
.\.venv\Scripts\python.exe analysis\products_bought_together\run_task2.py --rule-run $run --search 'apple'
.\.venv\Scripts\python.exe analysis\products_bought_together\run_task2.py --rule-run $run --item 'product:<EAN>' --item 'concept:<CONCEPT>'
```

The command saves six complete ranked lists under a new `data/processed/products_bought_together/task2/` run: `rule_product.parquet`, `rule_concept.parquet`, `interesting_product.parquet`, `interesting_concept.parquet`, `cosine_product.parquet`, and `cosine_concept.parquet`. Select the rule or cosine file for the most-likely view; interestingness is always rule-based. Scores are labeled as confidence, interestingness or cosine, and the winning supporting rule or cosine evidence and catalogue metadata are retained. Popularity rows have `source=backfill`, no rule score, and `stock_verified=false`. `--no-backfill` disables fill; `--top-k` changes its target (default 10). Scored lists are not truncated to ten. `--evaluation-run <evaluation-directory>` applies that matching evaluation's separately tuned product and concept cosine thresholds; alternatively, `--cosine-min-cooccurrence` sets one shared manual threshold. Without either, the threshold is 1.

Only explicitly entered typed items are antecedents. Outputs exclude those items, products belonging to a selected concept, and concepts containing a selected product; this also applies to popularity backfill. Known but training-unseen inputs may be entered; they have no training rule and can use unfiltered training-popularity backfill. A current stock feed is unavailable: `--current-stock` fails explicitly, and neither live stock filtering nor stock-dependent backfill is enabled.

Evaluate using the periods recorded in the chosen Task 1 manifest:

```powershell
.\.venv\Scripts\python.exe analysis\products_bought_together\run_task2.py --rule-run $run --evaluate
.\.venv\Scripts\python.exe -m pytest -q analysis/products_bought_together/test_task1.py analysis/products_bought_together/test_task2.py tests/data_quality/test_clean_customers.py
```

Evaluation settings are in [task2_config.yaml](task2_config.yaml), including cutoffs, validation grid, bootstrap count and an available-memory preflight. The memory floor is currently disabled (`0.0`); full-data evaluation can exhaust available memory. The shared cleaning assets write their normal processed outputs. Full-data evaluation can be expensive. The new evaluation run contains `cosine_tuning.parquet`, `evaluation_metrics.parquet`, `evaluation_differences.parquet`, `evaluation_query_coverage.parquet`, `evaluation_item_coverage.parquet`, `evaluation_counts.parquet`, and `manifest.json`. If a stock regime has no covered queries, its counts are recorded and its metric rows are absent. See the workstream documentation for definitions and caveats.