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
The notebook writes its ten aggregate Parquet outputs to a temporary directory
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

The analysis generates all ten tables in a temporary staging directory first.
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
| `pbt_hypothesis_tests.parquet` | Full pooled hypothesis family, counts, testability and adjusted p-values |
| `pbt_rule_hypotheses.parquet` | Mapping from every frozen directional rule to its hypothesis |
| `pbt_significant_rules.parquet` | Discovery rules passing the pooled significance filter, with test evidence |
| `pbt_interesting_rules.parquet` | All significant directions also passing pooled practical thresholds, with review evidence |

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

## Significance and correction

The existing later-period analysis is **exploratory** because that period was
previously examined and the current taxonomy uses later snapshot history.
For each discovery-selected rule, the pooled later baskets supply a 2-by-2
table for the presence of the entire antecedent and entire consequent.
A one-sided Fisher exact test tests for positive association. The global
family comprises the distinct unordered side partitions of all selected rules
across levels and lengths; reverse directions map to the same hypothesis.
Different partitions of a triple or quadruple remain distinct. No later-period
count, confidence or lift threshold filters this family before correction.

Benjamini-Yekutieli adjusts the p-values across that full family at the
configured `significance_alpha` (default 0.05). Degenerate margins are
marked `degenerate_margin`, have a null raw p-value, and remain in the family
with a correction input of 1. The filtered export contains testable directions
whose adjusted p-value is at most alpha. It does not additionally require
`validation_status` to be `meets_thresholds`; that practical status remains
available. Existing exports, rankings and summaries still cover all
discovery-selected rules. The mapping table joins `rule_id` to `hypothesis_id`,
and the audit joins on `hypothesis_id`. Monthly tests are not performed.

Fisher's nominal p-values assume independent, identically distributed baskets
under the null. Repeated customers, shared day/location conditions and
changing purchase probabilities may violate those assumptions. BY allows
dependence between valid p-values but does not correct invalid p-values from
dependent baskets; neither nominal significance nor FDR control is assured
when the assumptions fail. The FDR family counts hypotheses, not directional
rows. A significant association is not a causal or intervention effect.

## Interesting-rule candidates

The candidate dataset contains exactly the discovery-selected directions
that pass both pooled practical validation (`validation_status` is
`meets_thresholds`) and exploratory Fisher/BY significance. It includes all
taxonomy levels and lengths, without a cap or removal of related directions.
Ranks remain discovery ranks within each taxonomy and length; they do not
compare levels or lengths directly. All existing rule and significance
exports remain unchanged.

Each row retains discovery and later-period rule metrics, thresholds, labels,
significance evidence and identifiers. `consequent_baseline` and
`validation_consequent_baseline` are the fractions of all baskets containing
the whole consequent in the corresponding period. `itemset_group_id` is a
JSON list of the taxonomy level and sorted complete itemset: it groups related
directions for review without treating distinct splits as one hypothesis.

`monthly_evidence` is a JSON list ordered by month, with each month's
`period`, `transaction_count`, `joint_count`, `confidence` and `lift`.
`item_snapshot_evidence` is a JSON list ordered by rule side and item, with
`side`, `item`, `item_label`, `snapshot_days`, `in_stock_days`,
`in_stock_rate` and `has_snapshot_context`. Unknown values are JSON null.
These are observed per-item snapshot summaries, not simultaneous availability
or customer exposure; absent context is not a stockout. Monthly variation
does not establish seasonality or independent validation.

Selection is exploratory and conditional on Fisher's assumptions, as
described above. The dataset marks every row for business review; it does not
prove that a recommendation is actionable or that an intervention will
increase sales. These additions apply only to the default exploratory run,
not the separate future-holdout workflow.

## Freeze and evaluate a future holdout

Only use this workflow when the operator can attest that the reference and
selection inputs were available before the future holdout was observed, and
the future holdout has not been inspected or used for tuning. Date checks and
hashes cannot prove these statements. The supplied data end in August 2026;
they do not provide a new future holdout for this workflow.

1. Before observing future holdout data, freeze candidates into a new directory:

   ```powershell
   .\.venv\Scripts\python.exe -m analysis.products_bought_together.run --mode freeze --freeze-dir C:\path\to\freeze --attest
   ```

   The command mines the configured discovery period afresh and freezes its
   rules, the entire EAN-to-concept/category mapping, thresholds, alpha and a
   provenance manifest. Snapshot category imputation uses observations
   strictly before `validation_end_exclusive`, the taxonomy cutoff. The
   reference version and source files are hashed; the operator must verify
   that the reference is appropriate for the freeze. This freeze may differ
   from the exploratory run because its category history is cutoff-limited.
   The manifest and Parquet artifacts remain confidential.

2. After an untouched period has fully ended, configure `customer_path` to
   include its order data and evaluate in a **new output directory**:

   ```powershell
   .\.venv\Scripts\python.exe -m analysis.products_bought_together.run --mode holdout --freeze-dir C:\path\to\freeze --output-dir C:\path\to\holdout-output --holdout-start YYYY-MM-DD --holdout-end YYYY-MM-DD --attest
   ```

   Dates are inclusive start and exclusive end. The start must be on a
   calendar date after the freeze UTC date and no earlier than the taxonomy
   cutoff; the end must be no later than the current UTC date. The command
   verifies artifact hashes, uses the frozen mapping and family without
   remining, and emits the same three significance tables. Unmapped new EANs
   are reported in the aggregate basket audit, not assigned a new taxonomy.
   The audit records the manifest and evaluation-order hashes and the
   attestation. EAN display labels in the holdout filtered export are null
   because later names are not used; product identifiers remain available.

Neither operation overwrites its output files. Publication is staged but
individual file replacements can leave a partial set on failure. Use a new
directory if a partial set exists, and do not run concurrently into one
directory. A holdout is only confirmatory conditional on the attestation,
prespecified procedure and the statistical assumptions above.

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
