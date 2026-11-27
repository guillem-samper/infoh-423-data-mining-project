# Products bought together: glossary

- **Basket:** distinct eligible products in one validated customer order.
- **Taxonomy level:** EAN, product concept or main category; levels are mined
  separately.
- **Itemset length:** number of distinct items across both rule sides.
- **Antecedent / consequent:** nonempty left and right sides of a directional
  rule; all items on a side must occur in the same basket.
- **Training:** configured period in which candidate itemsets and rules are
  mined and ranked.
- **Validation:** configured period in which training rules are recounted,
  optionally filtered by practical thresholds and tested. It may be before or
  after training, but the two date ranges must not overlap.
- **Joint count:** number of baskets containing every item on both rule sides.
- **Support:** joint count divided by all baskets in the period.
- **Confidence:** joint count divided by the number of antecedent baskets.
- **Lift:** confidence divided by the fraction of baskets containing the
  consequent. Above one indicates positive excess association.
- **Leverage:** joint support minus the product of the two side supports.
- **Fisher test:** one-sided test of positive association using a 2-by-2
  validation-basket contingency table.
- **Benjamini-Yekutieli (BY):** correction across the family of unique
  unordered rule-side partitions. It cannot repair invalid p-values.
- **Snapshot history:** product observations used for category imputation
  and EAN display names. Missing context is not evidence of a stockout.

See the [README](README.md) for settings, interpretation and limitations.
