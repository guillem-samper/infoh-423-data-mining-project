# Products bought together

This stream rebuilds same-order association rules from the configured raw
Parquet inputs. It compares EAN, product concept and main category, including
directional pairs, triples and quadruples. It is a standalone Python analysis,
not the Dagster pipeline required by the wider project.
See the [glossary](glossary.md) for definitions of the analysis terms.

## Interactive showcase

The [showcase notebook](products_bought_together.ipynb) walks through the
configured analysis from validated raw inputs to rule, temporal and snapshot
summaries. It calls the existing pipeline rather than duplicating its logic.
Open it from the project root with the project Python environment selected.
The notebook writes its six aggregate Parquet outputs to a temporary directory
and does not replace the configured processed tables. It reads the configured
raw inputs, so execution can take time. Outputs contain product identifiers
and labels and are confidential; do not save or share executed notebook output.

## Setup and execution

From the project root, install the locked project environment with `uv sync`.
Configure paths, date windows and thresholds in `config/config.toml`. The
customer orders, product reference and product snapshots Parquet files must
exist and contain the fields expected by the analysis. Dates use inclusive
starts and exclusive ends; the default windows are 2024-12-02 to 2026-03-01
and 2026-03-01 to 2026-09-01.

```powershell
.\.venv\Scripts\python.exe -m analysis.products_bought_together.run
```

The configured output directory need not exist. To use a different directory
without changing the project configuration:

```powershell
.\.venv\Scripts\python.exe -m analysis.products_bought_together.run --output-dir C:\path\to\output
```

The analysis generates all six tables in a temporary staging directory first.
Once generation succeeds, those files replace existing files of the same names;
unrelated files are left untouched. Publication replaces files individually:
if an I/O failure occurs during publication, some earlier files may already
have been replaced. The command reports the failure and must be rerun after
the cause is addressed. Concurrent runs targeting the same directory are not
supported. Missing inputs, inconsistent basket keys, unsupported windows and
other invalid data cause an error rather than a successful partial result.

## Aggregate outputs

| File in the configured output directory | Contents |
|---|---|
| `pbt_rules.parquet` | Ranked rules of lengths 2–4, labels and pooled validation |
| `pbt_rule_windows.parquet` | Pooled and monthly metrics for each frozen rule |
| `pbt_taxonomy_comparison.parquet` | Profiles and comparisons by taxonomy and length |
| `pbt_monthly_summary.parquet` | Monthly rule summaries by taxonomy and length |
| `pbt_item_snapshot_context.parquet` | Per-item monthly and pooled stock/price context |
| `pbt_snapshot_audit.parquet` | Monthly snapshot, taxonomy and label audit |

Aggregate tables contain product identifiers and labels, but not direct
customer or order identifier columns. All rule sides and their labels are
JSON lists, including single-item sides; `rule_id` joins the rules and window
tables. Ranks are within each taxonomy and itemset length. Window `period`
is `validation` for the pooled later period or `YYYY-MM` for a month. Join
item context by taxonomy, period and each item in a rule side. Discovery
metrics and labels for each monthly window are available through the rules
table; monthly snapshot audit counts are available through the audit table.
Pair-only side-level monthly stock summaries are null for longer itemsets
because a multi-item side has no single corresponding item. The Parquet files
are confidential project data and must not
be republished.

**Migration:** The four reused names (`pbt_rules.parquet`,
`pbt_taxonomy_comparison.parquet`, `pbt_monthly_summary.parquet` and
`pbt_snapshot_audit.parquet`) now have incompatible unified schemas. Update
consumers before running into an existing output directory. Legacy files with
other names, such as `pbt_monthly_rules.parquet`, `pbt_multi_*.parquet` and
`pbt_multi_validation_rates.png`, are neither updated nor deleted; they are
stale after a run and must not be interpreted as current output. No plot is
generated. The two former maximum-length settings are replaced by the single
`maximum_itemset_length = 4` setting.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s analysis\products_bought_together\tests -v
```

The tests use temporary inputs and output directories. For errors, check the
configured raw paths and required columns, basket-key consistency, nonempty
discovery and validation windows, and filesystem permissions. Levels and
lengths without passing rules retain zero rule counts and actual basket
counts in summaries; rates without a denominator are null. Every validation
month must contain at least one basket.

## Interpretation

Each basket is a validated `order_id` with distinct item presence; quantities
do not weight itemsets. Sparse FP-Growth mines discovery rules at the three
separate levels. The default filters are at least 50 joint discovery baskets,
confidence at least 0.10 and lift greater than 1.0; rules rank by leverage,
joint count, lift and confidence. Frozen rules are evaluated in the later
period using a scaled count floor and monthly diagnostics.

Taxonomy imputation and product names use available snapshot history,
including later dates; the later period was also used in earlier analysis.
Snapshot stock and prices describe observed branch-level data, not verified
customer exposure. Missing snapshot context is not a stockout. Co-occurrence
does not prove causation or recurring seasonality. See
[the stream overview](../../documentation/5.products_bought_together.md).
