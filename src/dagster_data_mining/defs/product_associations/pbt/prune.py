"""Stage 6: pruning (R-interestingness), clearest taxonomy level, composite ranking.

Pure functions; the orchestration (windows, tables, files) is in `stage06_prune_rank`.

Vocabulary. A *rule* is an unordered item pair at one of four levels: L0 (EAN x EAN), L1 (concept x concept),
L2 (category x category) and cross (EAN x concept). A pair is described by `SPEC_COLS`: the taxonomy level and
label of each side. The *ancestors* of a rule replace one or both sides by their parent (EAN -> concept ->
modal main category, decision 11), so an ancestor is itself a pair that can be counted in any window.

Functions: canonicalize_pair_specs, build_rule_specs, build_ancestor_specs,
count_window_pairs, count_window_triples, encode_size_strata,
calculate_size_adjusted_expectation, calculate_adjusted_lift_columns,
calculate_size_adjusted_pairs, calculate_size_adjusted_triples,
calculate_lift_interval, calculate_lift_retention, calculate_expected_is,
calculate_ancestor_ratios, check_r_interestingness, find_limiting_ancestor,
select_clearest_level, calculate_percentile_rank, calculate_component_ranks,
normalise_weights, calculate_composite_score, find_covered_baskets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import measures as ms
from .cooccur import count_item_baskets, count_joint_presences
from .levels import LevelView
from .stats import _build_conjunctive_presence, build_strata_incidence

LEVEL_PAIR = {"L0": ("L0", "L0"), "L1": ("L1", "L1"), "L2": ("L2", "L2"), "cross": ("L0", "L1")}
SPECIFICITY = {"L2": 0, "L1": 1, "cross": 2, "L0": 3}        # larger = more specific
SPEC_COLS = ["lvl_i", "item_i", "lvl_j", "item_j"]
COMPONENTS = ["strength", "stability", "materiality", "balance", "significance"]


# ------------------------------------------------------------------------------------------ pair specs


def canonicalize_pair_specs(specs: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize unordered same-level pairs.

    Args: specs: Pair specifications with levels and item labels.
    Process: Sort labels within each same-level pair.
    Returns: Canonicalized pair specifications.
    """
    out = specs.copy()
    swap = ((out["lvl_i"] == out["lvl_j"]) & (out["item_i"] > out["item_j"])).to_numpy()
    if swap.any():
        i, j = out["item_i"].to_numpy().copy(), out["item_j"].to_numpy().copy()
        i[swap], j[swap] = out["item_j"].to_numpy()[swap], out["item_i"].to_numpy()[swap]
        out["item_i"], out["item_j"] = i, j
    return out


def build_rule_specs(level: str, rules: pd.DataFrame) -> pd.DataFrame:
    """Build pair specifications from a rule table.

    Args: level: Pair level; rules: Rules with item labels.
    Process: Assign side levels and canonicalize same-level labels.
    Returns: Pair specification table.
    """
    li, lj = LEVEL_PAIR[level]
    return canonicalize_pair_specs(pd.DataFrame({"lvl_i": li, "item_i": rules["item_i"].to_numpy(),
                                   "lvl_j": lj, "item_j": rules["item_j"].to_numpy()}))


def build_ancestor_specs(level: str, rules: pd.DataFrame, concept_of_ean: pd.Series, modal: pd.Series,
                   unknown: str) -> pd.DataFrame:
    """Ancestor pairs of the rules of one level (long table, one row per rule x ancestor).

    Columns: rule_pos (row position in `rules`), anc_level ('cross', 'L1' or 'L2'), the four spec columns, `nearest`
    (the next mined level up from the rule) and `trivial` (the ancestor is a same-parent pair: two concepts with the same
    modal category, which the rule tables exclude). Trivial ancestors still take part in the R-interestingness check
    but never count as a level at which a combination is shown. L2 ancestors exist only when the two categories differ.

    Args: level: Rule level; rules: Pair rules; concept_of_ean: Product-concept mapping;
        modal: Concept-category mapping; unknown: Unknown-category label.
    Process: Resolve parent labels and build comparable ancestor specifications.
    Returns: Long table of rule ancestors and eligibility flags.
    """
    if level == "L2":
        return pd.DataFrame(columns=["rule_pos", "anc_level", *SPEC_COLS, "nearest", "trivial"])
    ii, jj = rules["item_i"].to_numpy(), rules["item_j"].to_numpy()
    pos = np.arange(len(rules))
    parts: list[pd.DataFrame] = []

    def resolve_concepts(eans):
        """Resolve product concepts.

        Args: eans: Product identifiers.
        Process: Look up each product and reject missing mappings.
        Returns: Concept labels aligned with the products.
        """
        c = concept_of_ean.reindex(eans)
        if c.isna().any():
            raise KeyError("EAN missing from the taxonomy")
        return c.to_numpy()

    def resolve_categories(concepts):
        """Resolve concept categories.

        Args: concepts: Concept labels.
        Process: Look up modal categories and substitute the unknown label.
        Returns: Category labels aligned with the concepts.
        """
        return modal.reindex(concepts).fillna(unknown).to_numpy()

    def append_ancestors(mask, anc_level, li, xi, lj, xj, nearest, trivial):
        """Append one set of ancestor specifications.

        Args: mask: Eligible rules; anc_level: Ancestor level; li, lj: Side levels;
            xi, xj: Side labels; nearest: Nearest flag; trivial: Trivial flags.
        Process: Select eligible rules and append their ancestor records.
        Returns: None.
        """
        mask = np.asarray(mask, dtype=bool)
        parts.append(pd.DataFrame({"rule_pos": pos[mask], "anc_level": anc_level, "lvl_i": li, "item_i": np.asarray(xi)[mask],
                                   "lvl_j": lj, "item_j": np.asarray(xj)[mask], "nearest": nearest,
                                   "trivial": np.broadcast_to(trivial, len(rules))[mask]}))

    def append_concept_and_category_ancestors(ci, cj, l1_nearest):
        """Append concept and category ancestor specifications.

        Args: ci, cj: Concept labels; l1_nearest: Whether concepts are nearest.
        Process: Resolve categories and append eligible ancestors.
        Returns: None.
        """
        mi, mj = resolve_categories(ci), resolve_categories(cj)
        same = (mi == mj) | (mi == unknown) | (mj == unknown)
        everything = np.ones(len(rules), dtype=bool)
        append_ancestors(everything, "L1", "L1", ci, "L1", cj, l1_nearest, same)
        append_ancestors(~same, "L2", "L2", mi, "L2", mj, False, False)

    if level == "L0":
        ci, cj = resolve_concepts(ii), resolve_concepts(jj)
        own = ci == cj                                           # cannot happen for non-trivial L0 rules
        append_ancestors(~own, "cross", "L0", ii, "L1", cj, True, False)
        append_ancestors(~own, "cross", "L0", jj, "L1", ci, True, False)
        append_concept_and_category_ancestors(ci, cj, False)
    elif level == "cross":
        append_concept_and_category_ancestors(resolve_concepts(ii), jj, True)
    elif level == "L1":
        mi, mj = resolve_categories(ii), resolve_categories(jj)
        ok = (mi != mj) & (mi != unknown) & (mj != unknown)
        append_ancestors(ok, "L2", "L2", mi, "L2", mj, True, False)
    else:
        raise ValueError(level)
    out = pd.concat(parts, ignore_index=True)
    out = pd.concat([out[SPEC_COLS].pipe(canonicalize_pair_specs), out.drop(columns=SPEC_COLS)], axis=1)
    return out[["rule_pos", "anc_level", *SPEC_COLS, "nearest", "trivial"]]


# ----------------------------------------------------------------------------------------- window counts


def count_window_pairs(views: dict[str, LevelView], specs: pd.DataFrame, ci_level: float = 0.95) -> pd.DataFrame:
    """a, item counts, n and every measure of each pair in `specs` (RangeIndex), counted in one window's views.

    A label absent from the window has count 0, so a pair with a missing side gets a = 0.

    Args: views: Window taxonomy views; specs: Pair specifications; ci_level: Confidence level.
    Process: Match item labels, recount pair presences and calculate measures.
    Returns: Pair counts, measures and lift lower bounds.
    """
    n = next(iter(views.values())).n_baskets
    cnt = {lv: count_item_baskets(v.X) for lv, v in views.items()}
    labels = {lv: pd.Index(v.items) for lv, v in views.items()}
    a = np.zeros(len(specs), dtype=np.int64)
    ci_ = np.zeros(len(specs), dtype=np.int64)
    cj_ = np.zeros(len(specs), dtype=np.int64)
    for (li, lj), g in specs.groupby(["lvl_i", "lvl_j"], sort=False):
        pos = g.index.to_numpy()
        ix, jx = labels[li].get_indexer(g["item_i"]), labels[lj].get_indexer(g["item_j"])
        ci_[pos] = np.where(ix >= 0, cnt[li][np.maximum(ix, 0)], 0)
        cj_[pos] = np.where(jx >= 0, cnt[lj][np.maximum(jx, 0)], 0)
        ok = (ix >= 0) & (jx >= 0)
        if ok.any():
            a[pos[ok]] = count_joint_presences([(views[li].X, ix[ok]), (views[lj].X, jx[ok])])[0]
    m = ms.calculate_pair_measures(a, ci_, cj_, n, ci_level)
    m["count_i"], m["count_j"], m["n"] = ci_, cj_, n
    m["lift_lcb"] = calculate_lift_interval(a, ci_, cj_, n, ci_level)[0]
    return m


def count_window_triples(view: LevelView, t: pd.DataFrame, ci_level: float = 0.95) -> pd.DataFrame:
    """Recount triple rules in an analysis window.

    Args: view: Window taxonomy view; t: Triple rules; ci_level: Confidence level.
    Process: Match labels, count antecedent and triple presences, and calculate measures.
    Returns: Triple rule counts and measures.
    """
    lab = pd.Index(view.items)
    ia, ib, ic = (lab.get_indexer(t[f"item_{c}"]) for c in "abc")
    cnt = count_item_baskets(view.X)
    ok = (ia >= 0) & (ib >= 0) & (ic >= 0)
    a3 = np.zeros(len(t), dtype=np.int64)
    ant = np.zeros(len(t), dtype=np.int64)
    ok2 = (ia >= 0) & (ib >= 0)
    if ok2.any():
        ant[ok2] = count_joint_presences([(view.X, ia[ok2]), (view.X, ib[ok2])])[0]
    if ok.any():
        a3[ok] = count_joint_presences([(view.X, ia[ok]), (view.X, ib[ok]), (view.X, ic[ok])])[0]
    cc = np.where(ic >= 0, cnt[np.maximum(ic, 0)], 0)
    m = ms.calculate_pair_measures(a3, ant, cc, view.n_baskets, ci_level)
    m["lift_lcb"] = calculate_lift_interval(a3, ant, cc, view.n_baskets, ci_level)[0]
    return m


# --------------------------------------------------------------------------------------- lift interval


def encode_size_strata(sizes, bins) -> np.ndarray:
    """Encode basket-size strata.

    Args: sizes: Basket item counts; bins: Left edges of size bins.
    Process: Assign each count to an open-ended size bin.
    Returns: Integer stratum codes.
    """
    return np.maximum(np.digitize(np.asarray(sizes), bins) - 1, 0)


def calculate_size_adjusted_expectation(S, antecedent: list, consequent: tuple, chunk: int = 4000) -> np.ndarray:
    """Expected co-occurrence given basket size: sum over size strata of (antecedent baskets x consequent baskets) / stratum size.

    This is the independence expectation inside each basket-size stratum, an analytic stand-in for the swap null of
    Stage 5 (which preserves basket sizes and item frequencies). `S` is the strata x baskets incidence matrix;
    `antecedent` is a list of (CSC matrix, column indices) factors, `consequent` one such factor, as in
    `stats.calculate_mantel_haenszel`.

    Args: S: Size-stratum incidence; antecedent: Antecedent factors;
        consequent: Consequent factor; chunk: Maximum rules per chunk.
    Process: Sum the independent co-occurrence expectation across size strata.
    Returns: Expected counts for each rule.
    """
    ns = np.asarray(S.sum(axis=1)).ravel().astype(np.float64)
    ns = np.where(ns > 0, ns, 1.0)[:, None]
    m = len(consequent[1])
    out = np.zeros(m)
    for s in range(0, m, chunk):
        sl = slice(s, min(s + chunk, m))
        ant, con = _build_conjunctive_presence(antecedent, sl), _build_conjunctive_presence([consequent], sl)
        r, c = (S @ ant).toarray().astype(np.float64), (S @ con).toarray().astype(np.float64)
        out[sl] = (r * c / ns).sum(axis=0)
    return out


def calculate_adjusted_lift_columns(a, expected, ci_level: float = 0.95) -> pd.DataFrame:
    """Lift against the size-adjusted expectation and its lower bound (log-Poisson interval on the observed count; the
    expectation comes from all baskets and is far less noisy than a).

    Args: a: Observed co-purchases; expected: Adjusted expectations; ci_level: Confidence level.
    Process: Divide observed counts by expectations and calculate lower limits.
    Returns: Expectations, adjusted lifts and lower confidence bounds.
    """
    a, e = np.asarray(a, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    z = sps.norm.ppf(0.5 + ci_level / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = a / e
        lcb = lift * np.exp(-z / np.sqrt(a))
    bad = ~((a > 0) & (e > 0))
    return pd.DataFrame({"expected_size": e, "lift_adj": np.where(bad, np.nan, lift), "lift_adj_lcb": np.where(bad, np.nan, lcb)})


def calculate_size_adjusted_pairs(views: dict[str, LevelView], specs: pd.DataFrame, sizes: dict[str, np.ndarray], bins,
                        ci_level: float = 0.95) -> pd.DataFrame:
    """Calculate adjusted lift for every pair of `specs` in the window of `views`.

    The size stratum is the distinct-item count at the level of the pair's first item (L0 for the cross level).
    `sizes[level]` holds each basket's item count at that level (rows follow the views).

    Args: views: Window taxonomy views; specs: Pair specifications; sizes: Basket sizes by level;
        bins: Size-bin edges; ci_level: Confidence level.
    Process: Count each pair and compare with its size-stratified expectation.
    Returns: Adjusted expectation and lift columns.
    """
    a = np.zeros(len(specs), dtype=np.int64)
    e = np.full(len(specs), np.nan)
    labels = {lv: pd.Index(v.items) for lv, v in views.items()}
    csc = {lv: v.X.tocsc() for lv, v in views.items()}
    for (li, lj), g in specs.groupby(["lvl_i", "lvl_j"], sort=False):
        pos = g.index.to_numpy()
        ix, jx = labels[li].get_indexer(g["item_i"]), labels[lj].get_indexer(g["item_j"])
        ok = (ix >= 0) & (jx >= 0)
        if not ok.any():
            continue
        S = build_strata_incidence(encode_size_strata(sizes[li], bins))
        a[pos[ok]] = count_joint_presences([(views[li].X, ix[ok]), (views[lj].X, jx[ok])])[0]
        e[pos[ok]] = calculate_size_adjusted_expectation(S, [(csc[li], ix[ok])], (csc[lj], jx[ok]))
    return calculate_adjusted_lift_columns(a, e, ci_level)


def calculate_size_adjusted_triples(view: LevelView, t: pd.DataFrame, sizes: np.ndarray, bins, ci_level: float = 0.95) -> pd.DataFrame:
    """Calculate size-adjusted measures for triple rules.

    Args: view: Window taxonomy view; t: Triple rules; sizes: Basket sizes;
        bins: Size-bin edges; ci_level: Confidence level.
    Process: Count triple presences and size-stratified independent expectations.
    Returns: Adjusted expectation and lift columns.
    """
    lab = pd.Index(view.items)
    ia, ib, ic = (lab.get_indexer(t[f"item_{c}"]) for c in "abc")
    ok = (ia >= 0) & (ib >= 0) & (ic >= 0)
    a = np.zeros(len(t), dtype=np.int64)
    e = np.full(len(t), np.nan)
    if ok.any():
        X = view.X.tocsc()
        S = build_strata_incidence(encode_size_strata(sizes, bins))
        a[ok] = count_joint_presences([(view.X, ia[ok]), (view.X, ib[ok]), (view.X, ic[ok])])[0]
        e[ok] = calculate_size_adjusted_expectation(S, [(X, ia[ok]), (X, ib[ok])], (X, ic[ok]))
    return calculate_adjusted_lift_columns(a, e, ci_level)


def calculate_lift_interval(a, count_i, count_j, n, ci_level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper limit of lift = n a / (count_i count_j), delta method on the multinomial 2x2 table.

    Var(ln lift) = 1/a - 1/count_i - 1/count_j - 1/n + 2a / (count_i count_j). Near independence it reduces to the
    familiar 1/a - 1/count_i - 1/count_j + 1/n; in the degenerate case a = count_i = count_j it is the binomial
    variance 1/a - 1/n. Pairs with a = 0 or an empty margin give NaN.

    Args: a: Co-purchases; count_i, count_j: Item counts; n: Baskets; ci_level: Confidence level.
    Process: Calculate a delta-method interval on log lift.
    Returns: Lower and upper lift bounds.
    """
    a, ci, cj = (np.asarray(x, dtype=np.float64) for x in (a, count_i, count_j))
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = n * a / (ci * cj)
        var = 1 / a - 1 / ci - 1 / cj - 1 / n + 2 * a / (ci * cj)
        se = np.sqrt(np.maximum(var, 0.0))
        z = sps.norm.ppf(0.5 + ci_level / 2)
        lo, hi = lift * np.exp(-z * se), lift * np.exp(z * se)
    bad = ~((a > 0) & (ci > 0) & (cj > 0))
    return np.where(bad, np.nan, lo), np.where(bad, np.nan, hi)


# ------------------------------------------------------------------------------------ interestingness


def calculate_lift_retention(lift_a, lift_b) -> np.ndarray:
    """Share of the lift excess (lift - 1) in window A that window B keeps, clipped to [0, 1].

    0 when A shows no positive excess or B is undefined (a pair that vanished is not stable).

    Args: lift_a: Earlier-window lift; lift_b: Later-window lift.
    Process: Compare lift excess and clip the ratio to zero through one.
    Returns: Retention values, with undefined comparisons set to zero.
    """
    la, lb = np.asarray(lift_a, dtype=np.float64), np.asarray(lift_b, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(la > 1, (lb - 1) / (la - 1), 0.0)
    return np.clip(np.nan_to_num(ratio, nan=0.0), 0.0, 1.0)


def calculate_expected_is(lift_ancestor, count_i, count_j, n) -> np.ndarray:
    """IS (cosine) a specialized rule is expected to have given its ancestor rule (Srikant and Agrawal).

    The expected co-occurrence is E[a] = a_anc x (count_i / count_i_anc) x (count_j / count_j_anc), so the expected
    IS is E[a] / sqrt(count_i count_j) = lift_ancestor x sqrt(count_i count_j) / n. Observed IS over expected IS is then
    exactly lift over lift_ancestor: the R-interestingness test on IS and on lift is the same test.

    Args: lift_ancestor: Ancestor lift; count_i, count_j: Item counts; n: Basket count.
    Process: Apply ancestor lift to the normalized specialized item frequencies.
    Returns: Expected IS values.
    """
    ci, cj = np.asarray(count_i, dtype=np.float64), np.asarray(count_j, dtype=np.float64)
    return np.asarray(lift_ancestor, dtype=np.float64) * np.sqrt(ci * cj) / n


def calculate_ancestor_ratios(n_rules: int, anc: pd.DataFrame, spec_value, anc_value) -> tuple[np.ndarray, np.ndarray]:
    """Smallest ratio spec / ancestor over all ancestors and over the nearest ones; NaN where there is none.

    `spec_value` is per rule, `anc_value` per row of the long ancestor table.

    Args: n_rules: Number of rules; anc: Ancestor table; spec_value: Rule values;
        anc_value: Ancestor values.
    Process: Calculate ratios and find per-rule minima for all and nearest ancestors.
    Returns: Arrays of all-ancestor and nearest-ancestor minimum ratios.
    """
    if not len(anc):
        return np.full(n_rules, np.nan), np.full(n_rules, np.nan)
    pos = anc["rule_pos"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.asarray(spec_value, dtype=np.float64)[pos] / np.asarray(anc_value, dtype=np.float64)
    d = pd.DataFrame({"pos": pos, "r": r, "nearest": anc["nearest"].to_numpy()})
    allr = d.groupby("pos")["r"].min().reindex(range(n_rules))
    near = d[d["nearest"]].groupby("pos")["r"].min().reindex(range(n_rules))
    return allr.to_numpy(), near.to_numpy()


def check_r_interestingness(ratio, r: float) -> np.ndarray:
    """Check R-interestingness against ancestors.

    Args: ratio: Minimum ancestor ratios; r: Required ratio.
    Process: Accept undefined comparisons or ratios at least the threshold.
    Returns: Boolean eligibility flags.
    """
    ratio = np.asarray(ratio, dtype=np.float64)
    return np.isnan(ratio) | (ratio >= r)


def find_limiting_ancestor(n_rules: int, anc: pd.DataFrame, ratio) -> pd.DataFrame:
    """Find the limiting ancestor for each rule.

    Args: n_rules: Number of rules; anc: Ancestor table; ratio: Rule-to-ancestor ratios.
    Process: Select the smallest finite ratio for each rule.
    Returns: Limiting ancestor levels and labels.
    """
    out = pd.DataFrame({"limiting_level": pd.Series([None] * n_rules, dtype="object"),
                        "limiting_i": pd.Series([None] * n_rules, dtype="object"),
                        "limiting_j": pd.Series([None] * n_rules, dtype="object")})
    if not len(anc):
        return out
    d = anc.assign(r=np.asarray(ratio, dtype=np.float64)).dropna(subset=["r"])
    best = d.sort_values(["rule_pos", "r"]).drop_duplicates("rule_pos").set_index("rule_pos")
    out.loc[best.index, "limiting_level"] = best["anc_level"].to_numpy()
    out.loc[best.index, "limiting_i"] = best["item_i"].to_numpy()
    out.loc[best.index, "limiting_j"] = best["item_j"].to_numpy()
    return out


# -------------------------------------------------------------------------------------- clearest level


def select_clearest_level(rules_level: np.ndarray, self_clear, self_lcb, self_spec: pd.DataFrame, anc: pd.DataFrame,
                   anc_clear, anc_lcb) -> pd.DataFrame:
    """The most general level at which each rule's combination is clear.

    Candidates for rule r: the rule itself and its non-trivial ancestors. A candidate is *clear* when it is strong,
    significant after FDR and stable (the caller supplies the flags). The clearest level is the most general clear
    candidate (L2 before L1 before cross before L0); among candidates of the same level, the one with the larger
    lower bound of lift. Rules with no clear candidate get 'none'.

    Args: rules_level: Rule levels; self_clear: Rule flags; self_lcb: Rule bounds;
        self_spec: Rule specifications; anc: Ancestor table; anc_clear: Ancestor flags;
        anc_lcb: Ancestor bounds.
    Process: Rank clear nontrivial candidates by generality and lower lift bound.
    Returns: Clearest levels and item labels per rule.
    """
    n = len(rules_level)
    me = pd.DataFrame({"rule_pos": np.arange(n), "level": rules_level, "clear": np.asarray(self_clear, dtype=bool),
                       "lcb": np.asarray(self_lcb, dtype=np.float64)})
    me = pd.concat([me, self_spec.reset_index(drop=True)], axis=1)
    if len(anc):
        other = anc.loc[~anc["trivial"], ["rule_pos", "anc_level", *SPEC_COLS]].rename(columns={"anc_level": "level"})
        other = other.assign(clear=np.asarray(anc_clear, dtype=bool)[~anc["trivial"].to_numpy()],
                             lcb=np.asarray(anc_lcb, dtype=np.float64)[~anc["trivial"].to_numpy()])
        me = pd.concat([me, other], ignore_index=True)
    me = me[me["clear"]].copy()
    me["spec"] = me["level"].map(SPECIFICITY)
    best = (me.sort_values(["rule_pos", "spec", "lcb"], ascending=[True, True, False]).drop_duplicates("rule_pos")
            .set_index("rule_pos"))
    out = pd.DataFrame({"clearest_level": "none", "clearest_item_i": None, "clearest_item_j": None},
                       index=range(n), dtype="object")
    out.loc[best.index, "clearest_level"] = best["level"].to_numpy()
    out.loc[best.index, "clearest_item_i"] = best["item_i"].to_numpy()
    out.loc[best.index, "clearest_item_j"] = best["item_j"].to_numpy()
    return out


# ------------------------------------------------------------------------------------------- ranking


def calculate_percentile_rank(x) -> np.ndarray:
    """Calculate percentile ranks with average ties.

    Args: x: Numeric values to rank.
    Process: Rank finite values and assign zero to missing values.
    Returns: Percentile ranks.
    """
    return pd.Series(np.asarray(x, dtype=np.float64)).rank(pct=True, method="average").fillna(0.0).to_numpy()


def calculate_component_ranks(strength, stability, materiality, balance, significance) -> pd.DataFrame:
    """Within-population percentile rank of each ranking component (higher is better for all five).

    strength = shrunk IS, stability = lift-excess retention in validation, materiality = excess co-purchase baskets
    (n x PS), balance = all-confidence, significance = -log10 of the one-sided Fisher p-value.

    Args: strength, stability, materiality, balance, significance: Aligned component values.
    Process: Calculate a percentile rank for each component.
    Returns: Data frame of component percentile ranks.
    """
    return pd.DataFrame({"strength": calculate_percentile_rank(strength), "stability": calculate_percentile_rank(stability),
                         "materiality": calculate_percentile_rank(materiality), "balance": calculate_percentile_rank(balance),
                         "significance": calculate_percentile_rank(significance)})


def normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    """Normalize composite-score weights.

    Args: weights: Component weights keyed by name.
    Process: Validate names and nonnegative values, then divide by their sum.
    Returns: Normalized weights for all components.
    """
    bad = set(weights) - set(COMPONENTS)
    if bad:
        raise KeyError(f"unknown ranking components {sorted(bad)}")
    total = float(sum(weights.values()))
    if total <= 0 or any(v < 0 for v in weights.values()):
        raise ValueError("weights must be non-negative with a positive sum")
    return {k: float(weights.get(k, 0.0)) / total for k in COMPONENTS}


def calculate_composite_score(ranks: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    """Calculate weighted composite scores.

    Args: ranks: Component percentile ranks; weights: Component weights.
    Process: Normalize weights and sum weighted ranks.
    Returns: Composite scores.
    """
    w = normalise_weights(weights)
    return sum(w[k] * ranks[k].to_numpy() for k in COMPONENTS)


# --------------------------------------------------------------------------------------------- coverage


def find_covered_baskets(vi: LevelView, vj: LevelView, idx_i: np.ndarray, idx_j: np.ndarray,
                    chunk: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """(basket holds at least one item of the rules, basket holds both items of at least one rule).

    `idx_i` / `idx_j` are the column indices of each rule's two sides in `vi.X` / `vj.X` (the same matrix for
    within-level rules).

    Args: vi, vj: Item views; idx_i, idx_j: Rule-side column indices;
        chunk: Maximum rules processed per chunk.
    Process: Find baskets containing any rule item and both items of any rule.
    Returns: Boolean masks for item coverage and pair coverage.
    """
    n = vi.X.shape[0]
    if len(idx_i) == 0:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    ci, cj = np.unique(idx_i), np.unique(idx_j)
    item = (np.asarray(vi.X[:, ci].sum(axis=1)).ravel() > 0) | (np.asarray(vj.X[:, cj].sum(axis=1)).ravel() > 0)
    Xi, Xj = vi.X.tocsc(), vj.X.tocsc()
    both = np.zeros(n, dtype=bool)
    for s in range(0, len(idx_i), chunk):
        sl = slice(s, s + chunk)
        m = Xi[:, idx_i[sl]].multiply(Xj[:, idx_j[sl]])
        both |= np.asarray(m.sum(axis=1)).ravel() > 0
    return item, both
