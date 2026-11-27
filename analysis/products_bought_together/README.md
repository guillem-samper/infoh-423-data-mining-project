# Products bought together

This standalone analysis mines directional association rules from distinct
items in validated customer-order baskets. Edit the `AnalysisConfig` defaults
in [run.py](run.py), then run from the project root:

```powershell
.\.venv\Scripts\python.exe -m analysis.products_bought_together.run
```

The configured customer orders, product reference and product snapshots are
raw Parquet inputs. Paths are absolute or relative to the project root.
The runner stages and verifies one output before replacing
`data/processed/pbt_rules.parquet`; it does not delete other files. The
output contains product identifiers and labels, but no direct customer or
order identifiers. Treat it as confidential.

## Settings

The only persistent analysis configuration is in `run.py`:

- Input and output paths; half-open training and validation date ranges.
  The ranges may be in either chronological order, but must not overlap.
  Gaps and data outside either range are allowed. Each period must contain
  eligible baskets, so recent training can be compared with an earlier
  validation period.
- Taxonomy levels (`product_ean`, `product_concept`, `main_category`) and
  final itemset lengths (2, 3 and 4). Shorter subsets needed for metrics are
  still mined even when their output length is disabled.
- Independently enabled minimum joint count, confidence and lift. Defaults
  are count >= 50, confidence >= 0.1 and lift > 1.0. Disabling the count
  threshold mines down to one occurrence and can be very expensive.
- `filter_validation`: optionally require enabled practical thresholds in
  validation. The validation count floor is
  `ceil(training minimum count * validation baskets / training baskets)`.
- `use_fisher`, `use_by` and `significance_alpha`: enable one-sided Fisher
  testing and optionally Benjamini-Yekutieli correction. Enabled tests filter
  at alpha; BY without Fisher is invalid. With Fisher off, test fields are
  null. Untestable hypotheses do not pass an enabled test.
- DLC and DDM expiry, discounted-price and positive-quantity filters, and
  the DDM grace period. Order/product keys, valid dates, basket identity,
  exact support recounting and output privacy remain mandatory.
- Missing-category imputation, snapshot history (`all` or `training`),
  EAN-label policy (`unique_mode` or `none`), snapshot scan batch size,
  and ranking metrics with ascending/descending directions. Category
  imputation fills missing main categories only when snapshots agree on
  exactly one category for an EAN. `unique_mode` labels EANs with a unique
  most-frequent nonempty snapshot name; ties and missing names are unlabeled.
  `none` omits EAN product-name labels; other taxonomy labels are unchanged.

The default snapshot history uses **all** observations, including validation
dates. `training` restricts category and name observations to dates before
the end of training. This cutoff can reduce leakage when validation follows
training, but it does not guarantee a point-in-time product reference. If
validation precedes training, the training cutoff can include snapshots from
the validation period; use of snapshot-derived taxonomy or labels is therefore
not validation-time point-in-time.

## Output and interpretation

The output contains JSON rule sides and labels, rank, training and pooled
validation counts and metrics, validation status, significance evidence,
period boundaries and a serialized configuration. Training columns use the
`training_` prefix; validation columns use `validation_`. Ranks are within
each taxonomy level and itemset length, assigned before validation and
significance filtering. An empty result retains the same typed schema.

Fisher's hypothesis family contains unique unordered partitions across all
training-selected rules and enabled levels and lengths, before practical
validation filtering. Reverse directions share a hypothesis. Untestable
partitions remain in the BY family with correction input one.

The current validation period and all-history taxonomy were previously
examined, so results are exploratory, not an untouched test. Fisher assumes
appropriate independent baskets; BY cannot fix invalid p-values from
dependent baskets. Association does not establish causation or business
impact. Monthly and stock/price evidence and the former separate prospective
freeze workflow are no longer produced.

The schema and default row selection differ from the former
`pbt_rules.parquet`: update downstream readers and rerun before treating an
old file as current. Other legacy output files are not regenerated.

## Tests and archived notebook

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s analysis\products_bought_together\tests -v
```

The [earlier analysis notebook](../../knowledge/products_bought_together.ipynb)
documents the former multi-phase workflow and depends on modules and APIs not
included in the current standalone analysis. It is not a runnable guide to this
pipeline; use the runner above for the current workflow. See the
[glossary](glossary.md) and
[historical report](../../documentation/5.products_bought_together.md).
