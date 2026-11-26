# Products bought together: Glossary

This glossary explains Stream 6 terminology and the current unified analysis
of pairs, triples and quadruples. The numerical examples describe the supplied
data under the default configuration; they are not universal thresholds.
See the [stream README](README.md) and [report](../../documentation/5.products_bought_together.md)
for operation, results and limitations.

Throughout, `N` is the number of baskets in the relevant period, and `n(S)`
is the number containing every item in set `S`.

## A

### Antecedent

The left-hand side of a directional association rule. For
`{bread, cheese} -> {tomato}`, the antecedent is `{bread, cheese}`. Every
item on that side must occur in a basket for it to count toward the
antecedent count.

### Anti-monotonicity

An itemset cannot occur in more baskets than any of its subsets. If a subset
is below the support floor, its supersets cannot be frequent. This property
allows support-based pruning.

### Apriori

A frequent-itemset algorithm that generates candidates and prunes supersets
of infrequent itemsets. It was considered but not benchmarked: sparse
FP-Growth already completed on the measured workload.

### Association rule

A directional statement `A -> B` relating two disjoint, nonempty itemsets.
It describes same-basket co-occurrence, not causation or the effect of a
placement intervention.

## B

### Basket

The distinct items associated with one validated `order_id`. Repeated
order/EAN lines count once. Quantity is used for eligibility, not to weight
the basket. EAN, concept and category baskets are analysed separately.

### Basket profile

A summary of one taxonomy level, including mapped transactions, distinct
items and presences, basket-size and item-frequency distributions, and matrix
density and sparsity.

### Basket-size percentile / p95

A percentile summarizes the distribution of distinct items per basket. The
p95 is the estimated 95th percentile, not a maximum. For the supplied
discovery data, the p95 basket sizes were 17 EANs, 16 concepts and 6 main
categories.

## C

### Category / main category

The existing `main_category` product-reference field, one of the three mined
taxonomy levels. A missing value can be filled from snapshot categories only
when the EAN has one unambiguous category.

### Co-occurrence

Items appearing in the same basket. Co-occurrence alone does not establish
which item caused another or whether an intervention would increase sales.

### Confidence

The fraction of baskets containing the entire antecedent that also contain
the entire consequent:

`confidence(A -> B) = n(A union B) / n(A)`

Confidence is directional. It is undefined when the antecedent count is
zero and can be high simply because the consequent is common.

### Consequent

The right-hand side of a directional rule. In
`{bread, cheese} -> {tomato}`, the consequent is `{tomato}`. A multi-item
consequent requires all its items to occur in the basket.

### Consequent coverage

The fraction of consequent-containing baskets that also contain the entire
antecedent: `n(A union B) / n(B)`. Its denominator differs from confidence's
antecedent count.

### Conviction

A rule measure calculated as `(1 - support(B)) / (1 - confidence(A -> B))`.
The implementation reports infinity when confidence is 1. Conviction is not
the primary ranking key.

## D

### Data provenance

The origin and processing history of the evidence: input sources, key and
date checks, exclusions, taxonomy mapping, periods and generated outputs.
The stream cleans the configured raw order and snapshot inputs rather than
assuming the persisted Stream 1 frames are filtered.

### Dense matrix

A basket-item representation storing a value for every cell, including
zeros. The discovery EAN Boolean matrix was estimated at about 3,034.6 MiB if
dense; the analysis uses a sparse representation instead.

### Density

The fraction of possible basket-item matrix cells that are present:
`basket-item presences / (basket rows * unique items)`. The supplied discovery
EAN profile had density approximately 0.000216, or 0.0216%. Profile density
uses mapped basket rows; the mining support denominator includes the full
eligible basket universe, including baskets without a mapped item.

### Directional rule

A rule with an antecedent and consequent. A pair `{A, B}` can produce
`A -> B` and `B -> A`; longer itemsets allow multi-item sides.

### Discovery baskets / discovery denominator

The eligible baskets in the rule-selection period. Under the default dates,
2024-12-02 through 2026-02-28 inclusive, there were 104,599 baskets. This
full basket count is the denominator for discovery support at every level.

### Discovery presences

Distinct basket-item pairs after deduplication and mapping. In the supplied
discovery data:

| Level | Presences |
|---|---:|
| EAN | 688,085 |
| Product concept | 648,132 |
| Main category | 321,574 |

### Discovery rules

Directional rules passing the discovery joint-count, confidence and lift
filters. For the supplied data:

| Level | Pair rules | Triple rules | Quadruple rules |
|---|---:|---:|---:|
| EAN | 212 | 39 | 0 |
| Product concept | 2,310 | 9,082 | 174 |
| Main category | 82 | 615 | 2,179 |

## E

### EAN

The product identifier used at the finest taxonomy level in this stream.

### Eclat

A vertical frequent-itemset method based on transaction-set intersections or
difference sets. It was considered but was not demonstrated to improve on
the measured sparse FP-Growth workload. The independent recount uses
intersections; that is not an Eclat benchmark.

### Endpoint / rule side

An antecedent or consequent. A side can contain more than one item; its
count requires all items on that side to co-occur.

### Exact frequent-itemset mining

Mining based on actual itemset supports rather than approximate estimates.
The stream independently checks frequent subset counts against sparse basket
indices.

## F

### False discovery rate / Benjamini-Yekutieli correction

The false discovery rate is the expected proportion of false rejections among
rejected hypotheses. Benjamini-Yekutieli adjusts valid p-values for a defined
family under arbitrary dependence between tests. It cannot fix invalid
p-values. This stream's family contains distinct unordered side partitions
across all levels and lengths, including degenerate tests.

### Fisher exact test

A test based on a 2-by-2 table of basket-level presence of both complete rule
sides. The stream tests positive association against independence, conditional
on the margins. Its nominal p-values assume independent, identically
distributed baskets under the null; repeated customers, shared conditions or
changing purchase probabilities can invalidate those assumptions.

### FP-Growth

Frequent Pattern Growth compresses transactions into an FP-tree and mines
conditional patterns without the traditional breadth-first candidate
generation used by Apriori. The stream uses sparse Boolean input and mines
itemsets through length four.

### Frequent itemset / frequent pair

An itemset occurring in at least the configured minimum number of discovery
baskets. A frequent pair contains exactly two items. The current analysis
also mines frequent triples and quadruples and generates their directional
splits.

### Frozen rule

A discovery rule retained unchanged for later-period evaluation. Its later
counts and measures are recalculated without mining a new later-period rule.
The later period had also been examined in earlier work, so it is not a
wholly untouched independent test for all study decisions.

### Frozen future-holdout artifacts

The selected rules, exact taxonomy mapping, settings and provenance manifest
saved before a future evaluation. A genuinely untouched future holdout and
valid statistical assumptions are needed for confirmatory interpretation;
hashes and dates alone cannot prove that the holdout was untouched.

## H

### Holdout / later validation period

The later period used to evaluate frozen discovery rules. The default is
2026-03-01 through 2026-08-31 inclusive, with 36,547 eligible baskets in the
supplied data. Because this period was reused in the study, its results
should be described as later-period checks rather than an untouched holdout.

### Later-period rules meeting thresholds

Frozen rules that meet the scaled pooled joint-count floor, confidence and
lift thresholds. For pairs in the supplied data, the counts were 46/212 EAN,
1,631/2,310 concept and 70/82 category rules. The pooled joint-count floor
was `ceil(50 * 36,547 / 104,599) = 18`.

## I

### Imputation

Filling a missing value using another source. The stream fills missing
`main_category` values only when the EAN has one distinct snapshot category.
It does not impute product concepts or create a shared unknown category.
Snapshot history used for imputation includes later dates.

### Itemset

A set of distinct items considered together, such as `{bread}`,
`{bread, cheese}`, `{bread, cheese, tomato}` or a four-item set.

### Itemset length

The number of distinct items in the full itemset, counting both sides of a
rule. The configured maximum is 4; exported directional rules have lengths
2, 3 or 4.

## J

### Joint count / joint support

Joint count is the number of baskets containing all items on both sides of a
rule, `n(A union B)`. Joint support is that count divided by `N`.

## L

### LCM

Linear time Closed itemset Miner, a method for mining closed frequent
itemsets. Closed output was not required for this ordinary rule analysis.

### Leverage

The difference between observed and independence-expected joint support:

`leverage(A, B) = support(A union B) - support(A) * support(B)`

Leverage is the primary ranking measure because it describes absolute excess
co-occurrence.

### Lift

The ratio of observed joint support to independence-expected joint support:

`lift(A -> B) = support(A union B) / (support(A) * support(B))`

A lift of 1 corresponds to independence; above 1 indicates positive excess
co-occurrence and below 1 indicates negative co-occurrence. High lift from a
small joint count can be unstable and does not prove causation.

## M

### Main category versus snapshot category

`main_category` is an existing product-reference field. Snapshot `category`
is used to fill missing main categories for unambiguous EANs; it is not
analysed as a separate taxonomy level.

### Many-to-one join

A join allowing many basket-item rows to match one catalog row. The catalog
EAN key is checked to prevent ambiguous mappings and many-to-many row
multiplication.

### Median discovery lift

The median lift among passing discovery rules in a group. For pairs in the
supplied data it was approximately 3.188 for EAN, 1.786 for concept and
1.161 for category. Medians for different itemset lengths and levels have
different side-set baselines and should not be compared as proof of impact.

### MLxtend

The Python library providing the FP-Growth implementation used by the stream.

## P

### Period

A pooled later validation window or a clipped calendar-month window. Each
period has its own basket denominator and snapshot context. In exports,
`validation` denotes the pooled window and `YYYY-MM` a monthly window.

### Privacy-safe aggregate output

An output checked for direct customer, user, order and basket identifier
columns. Product/catalog identifiers and labels are retained, and the
aggregate files remain confidential.

### Product concept

The existing intermediate catalog label used to group EANs. In the supplied
reference, all 63,997 EAN rows had a concept; complete coverage does not
prove that every concept is equally specific or useful.

### Product-level rule

A rule at EAN granularity. Such rules are specific but can be sparse or
absent in later data.

### Provenance

See **Data provenance**.

## R

### Ranked

Ordered by leverage, joint count, lift and confidence. Ranks are assigned
within each taxonomy level and itemset length; they are not a composite
interest score.

### Relative support

The fraction of the full period's basket universe containing an itemset.
The 50-basket discovery floor corresponds to `50 / 104,599` for the supplied
discovery period.

### Rule ID

A JSON-encoded identifier containing the taxonomy level and ordered
antecedent and consequent item lists. It joins frozen rules to their window
metrics. Exported rule sides and labels are JSON lists even for pairs.

## S

### Snapshot

Product-day stock and price observations used to describe context for each
rule item. Missing snapshot context is not a confirmed stockout. Branch
stock is not verified customer-level availability, and no verified
branch-to-pickup mapping or promotion field supports exposure adjustment.

### Sparse matrix / sparse FP-Growth

A sparse matrix stores nonzero basket-item presences rather than every zero
cell. Sparse FP-Growth uses this representation as input to frequent-itemset
mining.

### Sparsity

The fraction of matrix cells that are not populated: `1 - density`. The
supplied discovery EAN profile had sparsity approximately 0.999784, or
99.9784%.

### Support

The fraction of baskets containing every item in an itemset. High support
indicates broad occurrence, not necessarily directional strength or excess
over independence.

### Support floor

The minimum joint count required for an itemset. The default discovery floor
is 50 baskets. For each later window it is scaled using
`ceil(discovery floor * window baskets / discovery baskets)`; for the
supplied pooled later period this gives 18.

## T

### Taxonomy join

Mapping basket EANs to existing product concepts and main categories, with
cardinality checks and explicit handling of unmatched or missing values.

### Taxonomy level

The granularity used to represent basket items: EAN, product concept or main
category. Levels are analysed separately; no new taxonomy is generated.

### Temporal validation

Recalculating frozen discovery rules in a later pooled window and monthly
windows, using each window's basket denominator. It describes persistence
and variation; it does not establish causality or recurring seasonality.

### Threshold

A filtering value used to retain itemsets and rules. Defaults are at least
50 discovery joint baskets, confidence at least 0.10, lift greater than 1.0,
and maximum itemset length 4. These are project settings, not universal
values.

## V

### Validation status

For the pooled later window, a frozen rule is classified as
`meets_thresholds`, `below_support_floor`, `below_confidence_or_lift`,
`item_absent` or `side_not_cooccurring`. The last status means each constituent
appears somewhere in the window, but at least one complete side never
co-occurs. Monthly rows report metrics without a pooled validation status.
