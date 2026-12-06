"""Stage 4: candidate pairs with the full measure set, itemsets of size 3, threshold tuning, redundancy.

Pairs come from exact sparse counting (`cooccur`); itemsets of size 3 from FP-Growth (mlxtend), whose
counts are re-derived exactly from the same sparse matrices. Nothing here reads the test window: callers
pass views built on training or validation windows only.

Functions: _label_pairs, mine_pairs, mine_cross, split_trivial,
calculate_spearman_matrix, group_redundant_measures, build_validation_table,
build_tuning_grid, select_setting, mine_triples, crosscheck_apriori,
count_itemsets_by_size.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from mlxtend.frequent_patterns import apriori, fpgrowth

from . import measures as ms
from .cooccur import count_item_baskets, count_joint_presences
from .levels import LevelView, build_cross_pair_table, build_pair_table

# Measures compared in the redundancy check. Confidence is directional and the pair order (i < j) is
# arbitrary, so the two directions enter as their min (= all-confidence) and max.
REDUNDANCY_MEASURES = ["support", "conf_max", "all_conf", "kulczynski", "jaccard", "is_cosine", "lift",
                       "odds_ratio", "phi", "excess_baskets", "imbalance", "kappa", "collective_strength"]


# ---------------------------------------------------------------------------------------------- pairs


def _label_pairs(p: pd.DataFrame, level: str, vi: LevelView, vj: LevelView, n: int, ci_level: float) -> pd.DataFrame:
    """Attach labels and measures to counted pairs.

    Args: p: Pair counts; level: Taxonomy level; vi, vj: Item views;
        n: Basket count; ci_level: Confidence level.
    Process: Resolve item labels and calculate pair measures.
    Returns: Labeled pair table with evidence.
    """
    m = ms.calculate_pair_measures(p["a"], p["count_i"], p["count_j"], n, ci_level)
    out = pd.DataFrame({
        "level": level, "item_i": vi.items[p["i"]], "item_j": vj.items[p["j"]],
        "name_i": vi.names[p["i"]], "name_j": vj.names[p["j"]],
        "count_i": p["count_i"].to_numpy(), "count_j": p["count_j"].to_numpy(), "n": n,
        "users": p["users"].to_numpy(), "top_user_share": p["top_user_share"].to_numpy(),
        "same_parent": p["same_parent"].to_numpy(),
        "i": p["i"].to_numpy(), "j": p["j"].to_numpy()})
    out = pd.concat([out, m], axis=1)
    out["conf_max"] = out["a"] / np.minimum(out["count_i"], out["count_j"])
    return out


def mine_pairs(view: LevelView, min_baskets: int, min_users: int, ci_level: float = 0.95) -> pd.DataFrame:
    """Mine threshold-qualified within-level pairs.

    Args: view: Taxonomy view; min_baskets: Pair threshold; min_users: User threshold;
        ci_level: Confidence level.
    Process: Count eligible pairs and attach labels and measures.
    Returns: Scored within-level candidate pairs.
    """
    p = build_pair_table(view, min_baskets, min_users)
    return _label_pairs(p, view.name, view, view, view.n_baskets, ci_level)


def mine_cross(v0: LevelView, v1: LevelView, concept_of_product: np.ndarray, min_baskets: int, min_users: int,
               ci_level: float = 0.95) -> pd.DataFrame:
    """Mine product-to-concept candidate pairs.

    Args: v0: Product view; v1: Concept view; concept_of_product: Parent indices;
        min_baskets: Pair threshold; min_users: User threshold; ci_level: Confidence level.
    Process: Count cross-level pairs and attach labels and measures.
    Returns: Scored product-concept candidates.
    """
    p = build_cross_pair_table(v0, v1, concept_of_product, min_baskets, min_users)
    return _label_pairs(p, "cross", v0, v1, v0.n_baskets, ci_level)


def split_trivial(pairs: pd.DataFrame, exclude_same_parent: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate same-parent pairs when requested.

    Args: pairs: Candidate pairs; exclude_same_parent: Whether to split trivial pairs.
    Process: Partition by the same-parent flag when enabled.
    Returns: Main and trivial pair tables.
    """
    if not exclude_same_parent:
        return pairs, pairs.iloc[0:0]
    return pairs[~pairs["same_parent"]].reset_index(drop=True), pairs[pairs["same_parent"]].reset_index(drop=True)


# ------------------------------------------------------------------------------------------ redundancy


def calculate_spearman_matrix(pairs: pd.DataFrame, measures: Sequence[str] = REDUNDANCY_MEASURES) -> pd.DataFrame:
    """Calculate rank correlations among pair measures.

    Args: pairs: Candidate pairs; measures: Measure columns to compare.
    Process: Replace nonfinite values and calculate pairwise Spearman correlations.
    Returns: Correlation matrix.
    """
    x = pairs[list(measures)].replace([np.inf, -np.inf], np.nan)
    return x.corr(method="spearman")


def group_redundant_measures(corr: pd.DataFrame, threshold: float) -> list[list[str]]:
    """Group strongly correlated measures.

    Args: corr: Correlation matrix; threshold: Minimum absolute correlation.
    Process: Join measures connected above the threshold.
    Returns: Connected groups of measure names.
    """
    names = list(corr.columns)
    parent = {k: k for k in names}

    def find(k):
        """Find the representative of a correlation group.

        Args: k: Measure name.
        Process: Follow and compress parent links.
        Returns: Group representative.
        """
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in itertools.combinations(names, 2):
        if abs(corr.loc[a, b]) > threshold:
            parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for k in names:
        groups.setdefault(find(k), []).append(k)
    return [g for g in groups.values()]


# --------------------------------------------------------------------------------------------- tuning


def build_validation_table(p: pd.DataFrame, tr_i: LevelView, tr_j: LevelView, va_i: LevelView, va_j: LevelView,
                     ci_level: float = 0.95) -> pd.DataFrame:
    """Measures of training-window pairs re-computed in a validation window, matched on item labels.

    A pair whose item is absent from the validation window gets zero counts (NaN lift: not persisted).

    Args: p: Training pairs; tr_i, tr_j: Training views; va_i, va_j: Validation views;
        ci_level: Confidence level.
    Process: Match item labels, recount pairs and calculate validation measures.
    Returns: Validation measure table with item-presence flags.
    """
    ci = pd.Index(va_i.items).get_indexer(tr_i.items[p["i"]])
    cj = pd.Index(va_j.items).get_indexer(tr_j.items[p["j"]])
    ok = (ci >= 0) & (cj >= 0)
    a = np.zeros(len(p), dtype=np.int64)
    if ok.any():
        a[ok] = count_joint_presences([(va_i.X, ci[ok]), (va_j.X, cj[ok])])[0]
    cnt_i = np.where(ok, count_item_baskets(va_i.X)[np.where(ci >= 0, ci, 0)], 0)
    cnt_j = np.where(ok, count_item_baskets(va_j.X)[np.where(cj >= 0, cj, 0)], 0)
    # a cannot exceed either count; both come from the same matrix so this always holds
    out = ms.calculate_pair_measures(a, cnt_i, cnt_j, va_i.n_baskets, ci_level)
    out["alive"] = ok
    return out


def build_tuning_grid(p: pd.DataFrame, val: pd.DataFrame, grid_baskets: Sequence[int], grid_users: Sequence[int]) -> pd.DataFrame:
    """Out-of-time behaviour of every (min_baskets, min_users) setting.

    `p` are non-trivial candidate pairs from the tuning-train window mined at the loosest setting, `val` the
    same pairs measured in the validation window (same row order). For each setting:
      persisted  = share of pairs still positively associated in validation (lift > 1; needs both items alive)
      alive      = share of pairs whose two items are both sold in validation
      is_rho     = Spearman correlation of IS between the windows over the pairs (absent pairs count as IS 0)

    Args: p: Training candidates; val: Aligned validation measures;
        grid_baskets: Basket thresholds; grid_users: User thresholds.
    Process: Filter candidates for each threshold pair and summarize validation behavior.
    Returns: Threshold tuning grid.
    """
    rows = []
    is_val = val["is_cosine"].fillna(0.0)
    for tb, tu in itertools.product(grid_baskets, grid_users):
        m = ((p["a"] >= tb) & (p["users"] >= tu)).to_numpy()
        k = int(m.sum())
        if k == 0:
            rows.append({"min_baskets": tb, "min_users": tu, "pairs": 0, "alive": np.nan, "persisted": np.nan,
                         "is_rho": np.nan})
            continue
        rho = stats.spearmanr(p.loc[m, "is_cosine"], is_val[m]).statistic if k > 2 else np.nan
        rows.append({"min_baskets": tb, "min_users": tu, "pairs": k, "alive": float(val.loc[m, "alive"].mean()),
                     "persisted": float((val.loc[m, "lift"] > 1).mean()), "is_rho": float(rho)})
    return pd.DataFrame(rows)


def select_setting(grid: pd.DataFrame, target_persistence: float) -> pd.Series:
    """Select a threshold setting by validation persistence.

    Args: grid: Threshold results; target_persistence: Required persistence share.
    Process: Prefer the qualifying setting retaining the most pairs, or the best fallback.
    Returns: Selected grid row.
    """
    ok = grid[grid["persisted"] >= target_persistence]
    if len(ok):
        return ok.sort_values(["pairs", "min_baskets", "min_users"], ascending=[False, False, False]).iloc[0]
    return grid.sort_values(["persisted", "pairs"], ascending=[False, True]).iloc[0]


# ------------------------------------------------------------------------------------------- triples


def mine_triples(view: LevelView, pairs: pd.DataFrame, min_baskets: int, min_users: int, min_all_conf: float,
                 ci_level: float = 0.95, max_len: int = 3) -> tuple[pd.DataFrame, dict]:
    """Frequent itemsets of size 3 with FP-Growth, as rules {A, B} -> C (three rows per itemset).

    `pairs` is the full within-level pair table (trivial pairs included) mined at the same or looser
    thresholds. All-confidence is anti-monotone, so a triple with all-confidence >= min_all_conf only
    contains pairs with all-confidence >= min_all_conf; items outside such pairs are dropped before FP-Growth.
    Counts of the reported triples are recomputed exactly from the sparse matrix and checked against FP-Growth.

    Args: view: Taxonomy view; pairs: Candidate pairs; min_baskets: Basket threshold;
        min_users: User threshold; min_all_conf: Minimum all-confidence;
        ci_level: Confidence level; max_len: Maximum itemset size.
    Process: Mine frequent triples, recount and filter them, then expand directions.
    Returns: Directed triple rules and mining counts.
    """
    info: dict = {"pairs_in": len(pairs)}
    ok = pairs[pairs["all_conf"] >= min_all_conf]
    info["pairs_allconf_ok"] = len(ok)
    cols = np.unique(np.concatenate([ok["i"].to_numpy(), ok["j"].to_numpy()]))
    info["items_kept"] = len(cols)
    empty = pd.DataFrame()
    if len(cols) < 3:
        info.update(fp_itemsets=0, triples=0)
        return empty, info
    sub = view.X[:, cols].tocsr()
    rows = np.asarray(sub.sum(axis=1)).ravel() >= 3
    sub = sub[rows]
    info["baskets_used"] = int(rows.sum())
    df = pd.DataFrame(sub.toarray().astype(bool))
    fi = fpgrowth(df, min_support=(min_baskets - 0.5) / sub.shape[0], use_colnames=True, max_len=max_len)
    fi = fi[fi["itemsets"].map(len) == 3]
    info["fp_itemsets"] = len(fi)
    if fi.empty:
        info["triples"] = 0
        return empty, info
    sets = np.array([sorted(s) for s in fi["itemsets"]])
    t = cols[sets]                                                    # (m, 3) columns of view.X
    cnt3, usr3, top3 = count_joint_presences([(view.X, t[:, 0]), (view.X, t[:, 1]), (view.X, t[:, 2])], view.G,
                                    with_max_user=True)
    fp_cnt = np.rint(fi["support"].to_numpy() * sub.shape[0]).astype(np.int64)
    if (fp_cnt != cnt3).any():
        raise AssertionError("FP-Growth counts disagree with the sparse recount")
    cnt = count_item_baskets(view.X)
    allc = cnt3 / cnt[t].max(axis=1)
    keep = (cnt3 >= min_baskets) & (usr3 >= min_users) & (allc >= min_all_conf)
    info["triples"] = int(keep.sum())
    info["dropped_by_all_conf"] = int(((cnt3 >= min_baskets) & (usr3 >= min_users) & ~(allc >= min_all_conf)).sum())
    t, cnt3, usr3, allc, top3 = t[keep], cnt3[keep], usr3[keep], allc[keep], top3[keep]
    if len(t) == 0:
        return empty, info

    pair_a = {(x, y): count_joint_presences([(view.X, t[:, x]), (view.X, t[:, y])])[0]
              for x, y in [(0, 1), (0, 2), (1, 2)]}
    par = view.parent[t]
    same = (((par[:, 0] == par[:, 1]) & (par[:, 0] >= 0)).astype(int) + ((par[:, 0] == par[:, 2]) & (par[:, 0] >= 0)).astype(int)
            + ((par[:, 1] == par[:, 2]) & (par[:, 1] >= 0)).astype(int))
    out = []
    for c in range(3):
        ant = [x for x in range(3) if x != c]
        key = (min(ant), max(ant))
        a_ant = pair_a[key]
        base = pd.DataFrame({
            "level": view.name,
            "item_a": view.items[t[:, ant[0]]], "item_b": view.items[t[:, ant[1]]], "item_c": view.items[t[:, c]],
            "name_a": view.names[t[:, ant[0]]], "name_b": view.names[t[:, ant[1]]], "name_c": view.names[t[:, c]],
            "itemset_baskets": cnt3, "itemset_users": usr3, "top_user_share": top3 / cnt3,
            "all_conf3": allc,
            "n_same_parent_pairs": same, "count_antecedent": a_ant, "count_consequent": cnt[t[:, c]], "n": view.n_baskets})
        m = ms.calculate_pair_measures(cnt3, a_ant, cnt[t[:, c]], view.n_baskets, ci_level)
        base = pd.concat([base, m.drop(columns=["a"])], axis=1)
        # improvement: confidence of {A,B} -> C over the best single-antecedent confidence of A -> C or B -> C
        ac = pair_a[(min(ant[0], c), max(ant[0], c))] / cnt[t[:, ant[0]]]
        bc = pair_a[(min(ant[1], c), max(ant[1], c))] / cnt[t[:, ant[1]]]
        base["conf_best_single"] = np.maximum(ac, bc)
        base["improvement"] = base["conf_ab"] / base["conf_best_single"]
        out.append(base)
    return pd.concat(out, ignore_index=True), info




def crosscheck_apriori(X, min_count: int, sample_baskets: int, seed: int, max_len: int = 3) -> dict:
    """Mine a random basket sample with Apriori and FP-Growth and compare with the sparse exact counts.

    Checks: (1) Apriori and FP-Growth return the same itemsets; (2) the size-2 itemsets equal the pairs of
    the sparse engine; (3) every size-3 count equals the sparse recount.

    Args: X: Basket-item matrix; min_count: Count threshold; sample_baskets: Sample size;
        seed: Random seed; max_len: Maximum itemset size.
    Process: Mine a reproducible sample with both algorithms and compare exact counts.
    Returns: Cross-check counts and agreement flags.
    """
    from .cooccur import count_item_pairs

    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(X.shape[0], size=min(sample_baskets, X.shape[0]), replace=False))
    s = X[idx]
    keep = np.flatnonzero(count_item_baskets(s) >= min_count)
    s = s[:, keep].tocsr()
    df = pd.DataFrame(s.toarray().astype(bool))
    sup = (min_count - 0.5) / s.shape[0]
    fa = apriori(df, min_support=sup, use_colnames=True, max_len=max_len)
    ff = fpgrowth(df, min_support=sup, use_colnames=True, max_len=max_len)
    sa = {frozenset(x) for x in fa["itemsets"]}
    sf = {frozenset(x) for x in ff["itemsets"]}
    pairs_ap = {tuple(sorted(x)) for x in sa if len(x) == 2}
    pc = count_item_pairs(s, min_count)
    pairs_sp = set(zip(pc["i"].tolist(), pc["j"].tolist(), strict=True))
    triples = np.array([sorted(x) for x in sa if len(x) == 3])
    triples_ok = True
    if len(triples):
        cnt, _ = count_joint_presences([(s, triples[:, 0]), (s, triples[:, 1]), (s, triples[:, 2])])
        ap_cnt = {frozenset(x): int(round(v * s.shape[0])) for x, v in zip(fa["itemsets"], fa["support"], strict=True)}
        triples_ok = all(ap_cnt[frozenset(t)] == c for t, c in zip(triples.tolist(), cnt.tolist(), strict=True))
    return {"sample_baskets": s.shape[0], "items": s.shape[1], "min_count": min_count,
            "apriori_itemsets": len(sa), "fpgrowth_itemsets": len(sf), "apriori_equals_fpgrowth": sa == sf,
            "pairs": len(pairs_ap), "pairs_equal_sparse_engine": pairs_ap == pairs_sp,
            "triples": len(triples), "triple_counts_equal_sparse": triples_ok}


def count_itemsets_by_size(view: LevelView, pairs: pd.DataFrame, min_baskets: int, min_users: int,
                           min_all_conf: float, max_len: int) -> dict[int, int]:
    """Number of frequent itemsets of each size 3..max_len that also pass the user and all-confidence floors.

    Used to decide whether `max_len` above 3 adds anything (brief: try 4 only if it adds value).

    Args: view: Taxonomy view; pairs: Candidate pairs; min_baskets: Basket threshold;
        min_users: User threshold; min_all_conf: Minimum all-confidence; max_len: Maximum size.
    Process: Mine itemsets and recount user and basket support by size.
    Returns: Qualifying itemset counts keyed by size.
    """
    ok = pairs[pairs["all_conf"] >= min_all_conf]
    cols = np.unique(np.concatenate([ok["i"].to_numpy(), ok["j"].to_numpy()]))
    sub = view.X[:, cols].tocsr()
    sub = sub[np.asarray(sub.sum(axis=1)).ravel() >= 3]
    fi = fpgrowth(pd.DataFrame(sub.toarray().astype(bool)), min_support=(min_baskets - 0.5) / sub.shape[0],
                  use_colnames=True, max_len=max_len)
    cnt = count_item_baskets(view.X)
    out: dict[int, int] = {}
    for k in range(3, max_len + 1):
        sets = np.array([sorted(s) for s in fi["itemsets"] if len(s) == k])
        if len(sets) == 0:
            out[k] = 0
            continue
        t = cols[sets]
        c, u = count_joint_presences([(view.X, t[:, r]) for r in range(k)], view.G)
        out[k] = int(((c >= min_baskets) & (u >= min_users) & (c / cnt[t].max(axis=1) >= min_all_conf)).sum())
    return out
