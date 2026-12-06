"""Stage 7: out-of-time validation of the mined rules.

Pure functions; the orchestration (windows, tables, files) is in `stage07_validate`.

Every rule is re-measured on the test window (2026), which no earlier stage has read. Uncertainty uses a *cluster
bootstrap over users*: the data hold about 1,000 customers with about 50 baskets each in the test window, so baskets of
one customer are far from independent and analytic intervals would be too narrow. A single matrix of resample weights
(resamples x users) is shared by every rule, so rules, sets of rules and segments are all resampled consistently.

Vocabulary follows Stage 6: a *spec* is a pair described by `prune.SPEC_COLS` (taxonomy level and label of each side).

Functions: calculate_wilson_interval, calculate_log10_p_greater,
calculate_spearman_correlation, calculate_log_slope, calculate_topk_overlap,
restrict_view, restrict_views, measure_specs, calculate_expected_power_count,
resample_weights, _convert_to_dense, build_user_matrices, _calculate_lift,
bootstrap_chunk, _calculate_percentile_bounds, bootstrap_specs,
calculate_pooled_uplift, _bootstrap_segment_comparison, build_segment_table,
build_bio_segment_table, flag_segments, map_months_to_seasons, summarize_persistence.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import sparse, stats as sps

from . import prune as pr
from .levels import LevelView
from .stats import adjust_bh_pvalues

LN10 = np.log(10.0)


# ---------------------------------------------------------------------------------------------- small helpers


def calculate_wilson_interval(k, n, ci_level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Calculate Wilson intervals for proportions.

    Args: k: Success counts; n: Trial counts; ci_level: Confidence level.
    Process: Calculate Wilson score bounds and mask zero denominators.
    Returns: Lower and upper interval arrays.
    """
    k, n = np.asarray(k, dtype=np.float64), np.asarray(n, dtype=np.float64)
    z = sps.norm.ppf(0.5 + ci_level / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        den = 1 + z ** 2 / n
        centre = (p + z ** 2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return np.where(n > 0, np.maximum(centre - half, 0.0), np.nan), np.where(n > 0, np.minimum(centre + half, 1.0), np.nan)


def calculate_log10_p_greater(a, count_i, count_j, n) -> np.ndarray:
    """Calculate log probabilities for positive association.

    Args: a: Co-purchases; count_i, count_j: Item counts; n: Basket count.
    Process: Evaluate the one-sided hypergeometric log survival function.
    Returns: Base-ten log p-values.
    """
    a, ci, cj = (np.asarray(x, dtype=np.int64) for x in (a, count_i, count_j))
    return sps.hypergeom.logsf(a - 1, int(n), ci, cj) / LN10


def calculate_spearman_correlation(x, y) -> float:
    """Calculate rank correlation for finite pairs.

    Args: x, y: Aligned numeric values.
    Process: Remove nonfinite pairs and calculate Spearman correlation.
    Returns: Correlation or NaN when fewer than three pairs remain.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(sps.spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 2 else float("nan")


def calculate_log_slope(x, y) -> tuple[float, float]:
    """(slope, pearson r) of ln y on ln x over the pairs where both are positive and finite.

    A slope below 1 is regression to the mean: rules chosen for a high training lift fall back on average.

    Args: x, y: Aligned numeric values.
    Process: Filter positive finite pairs and fit their logarithmic relationship.
    Returns: Slope and Pearson correlation, or NaN when undefined.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    lx, ly = np.log(x[ok]), np.log(y[ok])
    if lx.std() == 0 or ly.std() == 0:
        return float("nan"), float("nan")
    r = float(np.corrcoef(lx, ly)[0, 1])
    return float(r * ly.std() / lx.std()), r


def calculate_topk_overlap(score_a, score_b, k: int) -> float:
    """Calculate overlap between two top-k rankings.

    Args: score_a, score_b: Scores for aligned items; k: Ranking cutoff.
    Process: Select top indices in both rankings and compare their sets.
    Returns: Overlap share, or NaN for an empty ranking.
    """
    a, b = np.asarray(score_a, dtype=np.float64), np.asarray(score_b, dtype=np.float64)
    k = min(k, len(a))
    if k == 0:
        return float("nan")
    ta = set(np.argsort(-np.nan_to_num(a, nan=-np.inf), kind="stable")[:k])
    tb = set(np.argsort(-np.nan_to_num(b, nan=-np.inf), kind="stable")[:k])
    return len(ta & tb) / k


def restrict_view(view: LevelView, mask: np.ndarray) -> LevelView:
    """Restrict a taxonomy view to selected baskets.

    Args: view: Original taxonomy view; mask: Basket selection.
    Process: Restrict basket rows while preserving item columns and labels.
    Returns: Restricted taxonomy view.
    """
    mask = np.asarray(mask, dtype=bool)
    X = view.X[mask]
    G = view.G[:, mask]
    return LevelView(view.name, X, view.items, view.names, view.parent, view.parent_labels, view.U, G,
                     int(mask.sum()), view.n_users)


def restrict_views(views: dict[str, LevelView], mask: np.ndarray) -> dict[str, LevelView]:
    """Restrict all taxonomy views to selected baskets.

    Args: views: Views keyed by level; mask: Basket selection.
    Process: Apply the same restriction to each view.
    Returns: Restricted views keyed by level.
    """
    return {k: restrict_view(v, mask) for k, v in views.items()}


# ---------------------------------------------------------------------------------------- measures in a window


def measure_specs(views: dict[str, LevelView], specs: pd.DataFrame, sizes: dict[str, np.ndarray], bins,
                  ci_level: float = 0.95) -> pd.DataFrame:
    """Calculate pair measures in one analysis window.

    Args: views: Window views; specs: Pair specifications; sizes: Basket sizes by level;
        bins: Size-bin edges; ci_level: Confidence level.
    Process: Recount pairs and combine crude and size-adjusted measures.
    Returns: Pair measure table.
    """
    m = pr.count_window_pairs(views, specs, ci_level)
    adj = pr.calculate_size_adjusted_pairs(views, specs, sizes, bins, ci_level)
    m["lift_ucb"] = pr.calculate_lift_interval(m["a"], m["count_i"], m["count_j"], m["n"], ci_level)[1]
    return pd.concat([m, adj], axis=1)


def calculate_expected_power_count(lift_adj_train, expected_size_test) -> np.ndarray:
    """Co-purchases expected in the test window if the training size-adjusted lift held: lift_adj_train x E_size_test.

    A rule with a small expectation cannot be confirmed whatever its truth, so persistence is also reported among the
    rules where this expectation reaches `validate.power_min_expected`.

    Args: lift_adj_train: Training adjusted lift; expected_size_test: Test expectations.
    Process: Multiply training lift by the test-window expectation.
    Returns: Expected test co-purchase counts.
    """
    return np.asarray(lift_adj_train, dtype=np.float64) * np.asarray(expected_size_test, dtype=np.float64)


# -------------------------------------------------------------------------------------------- cluster bootstrap


def resample_weights(n_users: int, resamples: int, seed: int) -> np.ndarray:
    """Draw user-cluster bootstrap weights.

    Args: n_users: User count; resamples: Number of draws; seed: Random seed.
    Process: Sample user counts with a seeded multinomial generator.
    Returns: Resample-by-user weight matrix.
    """
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_users, np.full(n_users, 1.0 / n_users), size=resamples).astype(np.float64)


def _convert_to_dense(m) -> np.ndarray:
    """Convert a sparse matrix to a dense floating-point array.

    Args: m: Sparse matrix.
    Process: Materialize the matrix and convert to float64.
    Returns: Dense array.
    """
    return np.asarray(m.toarray(), dtype=np.float64)


def build_user_matrices(G: sparse.spmatrix, Xi: sparse.spmatrix, ii: np.ndarray, Xj: sparse.spmatrix, jj: np.ndarray):
    """Dense users x rules counts (co-purchase baskets a, baskets with i, baskets with j) of each user, for G restricted
    to some baskets (a users x baskets incidence matrix).

    Args: G: User-basket matrix; Xi, Xj: Item matrices; ii, jj: Rule-side indices.
    Process: Aggregate joint and individual item presences per user.
    Returns: Dense co-purchase and two item-presence matrices.
    """
    Ai, Bj = Xi[:, ii], Xj[:, jj]
    both = Ai.multiply(Bj).tocsr()
    return _convert_to_dense(G @ both), _convert_to_dense(G @ Ai.tocsr()), _convert_to_dense(G @ Bj.tocsr())


def _calculate_lift(a, A, B, n):
    """Calculate lift from resampled basket counts.

    Args: a: Co-purchases; A, B: Item counts; n: Basket counts.
    Process: Divide observed co-purchases by independent expectations.
    Returns: Lift values, with undefined margins masked as NaN.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        out = n * a / (A * B)
    return np.where((A > 0) & (B > 0), out, np.nan)


def bootstrap_chunk(W: np.ndarray, a_u, A_u, B_u, n_u, strata=None) -> dict[str, np.ndarray]:
    """One bootstrap pass over a chunk of rules: arrays (resamples x rules) of the resampled counts and measures.

    `strata` = (As_u, Bs_u, ns_u) with shapes (users, K, rules), (users, K, rules), (users, K) holds the user-level counts
    by basket-size stratum and gives the size-adjusted expectation `e_size` and lift (`lift_adj`).

    Args: W: Bootstrap weights; a_u, A_u, B_u: Per-user rule counts;
        n_u: Per-user basket counts; strata: Optional size-stratified counts.
    Process: Resample counts and calculate crude and optional adjusted measures.
    Returns: Dictionary of resampled count and measure arrays.
    """
    a, A, B = W @ a_u, W @ A_u, W @ B_u
    n = W @ n_u
    if n.ndim == 1:
        n = n[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"a": a, "A": A, "B": B, "n": n, "lift": _calculate_lift(a, A, B, n), "e_ind": A * B / n,
               "diff_ab": np.where(A > 0, a / A - B / n, np.nan), "diff_ba": np.where(B > 0, a / B - A / n, np.nan)}
    if strata is not None:
        As_u, Bs_u, ns_u = strata
        U, K, m = As_u.shape
        As = (W @ As_u.reshape(U, K * m)).reshape(-1, K, m)
        Bs = (W @ Bs_u.reshape(U, K * m)).reshape(-1, K, m)
        ns = W @ ns_u
        with np.errstate(divide="ignore", invalid="ignore"):
            e = (As * Bs / np.where(ns > 0, ns, 1.0)[:, :, None]).sum(axis=1)
            out["e_size"] = e
            out["lift_adj"] = np.where(e > 0, a / e, np.nan)
    return out


def _calculate_percentile_bounds(x: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Calculate bootstrap percentile bounds per rule.

    Args: x: Resample-by-rule values; level: Confidence level.
    Process: Calculate finite-value percentiles where enough samples exist.
    Returns: Lower and upper bounds.
    """
    lo, hi = 50 * (1 - level), 100 - 50 * (1 - level)
    out = np.full((2, x.shape[1]), np.nan)
    ok = np.isfinite(x).sum(axis=0) >= max(20, x.shape[0] // 4)
    if ok.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[:, ok] = np.nanpercentile(np.where(np.isfinite(x[:, ok]), x[:, ok], np.nan), [lo, hi], axis=0)
    return out[0], out[1]


def bootstrap_specs(views: dict[str, LevelView], specs: pd.DataFrame, sizes: dict[str, np.ndarray], bins, W: np.ndarray,
                    ci_level: float = 0.95, pools: dict[str, np.ndarray] | None = None, chunk: int = 300):
    """User-cluster bootstrap of every spec's test-window measures.

    Returns (per-rule table, pooled results). The per-rule table has percentile limits of the crude lift
    (`lift_boot_lo/hi`), the size-adjusted lift (`lift_adj_boot_lo/hi`) and of the two directional gains
    P(B|A) - P(B) and P(A|B) - P(A) (`gain_ab_boot_lo/hi`, `gain_ba_boot_lo/hi`).
    `pools` maps a name to a boolean mask over `specs`; for each pool the resampled sums are returned: `a`, `e_ind`,
    `e_size` (co-purchases and their expectations under independence and given basket size) and `fire` (rule firings,
    A + B, both directions) as arrays over resamples.

    Args: views: Test views; specs: Pair specifications; sizes: Basket sizes by level;
        bins: Size-bin edges; W: User bootstrap weights; ci_level: Confidence level;
        pools: Optional named rule masks; chunk: Maximum rules per chunk.
    Process: Resample user counts, calculate intervals and aggregate requested pools.
    Returns: Per-rule interval table and pooled resample arrays.
    """
    m = len(specs)
    cols = ["lift", "lift_adj", "diff_ab", "diff_ba"]
    lo = {c: np.full(m, np.nan) for c in cols}
    hi = {c: np.full(m, np.nan) for c in cols}
    pools = pools or {}
    R = W.shape[0]
    sums = {p: {k: np.zeros(R) for k in ("a", "e_ind", "e_size", "fire")} for p in pools}
    labels = {lv: pd.Index(v.items) for lv, v in views.items()}
    csc = {lv: v.X.tocsc() for lv, v in views.items()}
    for (li, lj), g in specs.groupby(["lvl_i", "lvl_j"], sort=False):
        pos = g.index.to_numpy()
        ix, jx = labels[li].get_indexer(g["item_i"]), labels[lj].get_indexer(g["item_j"])
        ok = (ix >= 0) & (jx >= 0)
        pos, ix, jx = pos[ok], ix[ok], jx[ok]
        if not len(pos):
            continue
        G = views[li].G
        S = pr.encode_size_strata(sizes[li], bins)
        K = int(S.max()) + 1
        Gk = [G @ sparse.diags((S == k).astype(np.float64)) for k in range(K)]
        n_u = np.asarray(G.sum(axis=1)).ravel().astype(np.float64)
        ns_u = np.column_stack([np.asarray(g_.sum(axis=1)).ravel() for g_ in Gk]).astype(np.float64)
        for s in range(0, len(pos), chunk):
            sl = slice(s, s + chunk)
            p_, i_, j_ = pos[sl], ix[sl], jx[sl]
            a_u, A_u, B_u = build_user_matrices(G, csc[li], i_, csc[lj], j_)
            As_u = np.stack([_convert_to_dense(g_ @ csc[li][:, i_].tocsr()) for g_ in Gk], axis=1)
            Bs_u = np.stack([_convert_to_dense(g_ @ csc[lj][:, j_].tocsr()) for g_ in Gk], axis=1)
            res = bootstrap_chunk(W, a_u, A_u, B_u, n_u, (As_u, Bs_u, ns_u))
            for c in cols:
                l_, h_ = _calculate_percentile_bounds(res[c], ci_level)
                lo[c][p_], hi[c][p_] = l_, h_
            for name, mask in pools.items():
                sel = mask[p_]
                if sel.any():
                    sums[name]["a"] += res["a"][:, sel].sum(axis=1)
                    sums[name]["e_ind"] += res["e_ind"][:, sel].sum(axis=1)
                    sums[name]["e_size"] += res["e_size"][:, sel].sum(axis=1)
                    sums[name]["fire"] += (res["A"][:, sel] + res["B"][:, sel]).sum(axis=1)
    out = pd.DataFrame({"lift_boot_lo": lo["lift"], "lift_boot_hi": hi["lift"],
                        "lift_adj_boot_lo": lo["lift_adj"], "lift_adj_boot_hi": hi["lift_adj"],
                        "gain_ab_boot_lo": lo["diff_ab"], "gain_ab_boot_hi": hi["diff_ab"],
                        "gain_ba_boot_lo": lo["diff_ba"], "gain_ba_boot_hi": hi["diff_ba"]})
    return out, sums


def calculate_pooled_uplift(point: pd.DataFrame, mask: np.ndarray, boot: dict[str, np.ndarray] | None, ci_level: float = 0.95) -> dict:
    """Pooled rule-level predictive check of a set of rules.

    Over all rule firings (item A present, predicting B; and B present, predicting A): the hit rate is
    sum(2a) / sum(A + B), the base rate the same with the expectation (independence, or given basket size) in place of a.
    `point` has a, count_i, count_j, n, expected_size per rule. Returns point values and, when `boot` (the resampled sums
    of `bootstrap_specs`) is given, percentile intervals.

    Args: point: Point estimates; mask: Selected rules; boot: Optional pooled resamples;
        ci_level: Confidence level.
    Process: Aggregate rule firings and expected co-purchases, then derive intervals.
    Returns: Pooled predictive measures and available interval bounds.
    """
    p = point.loc[mask]
    fire = float((p["count_i"] + p["count_j"]).sum())
    a = float(p["a"].sum())
    e_ind = float((p["count_i"] * p["count_j"] / p["n"]).sum())
    e_size = float(p["expected_size"].sum())
    out = {"rules": int(mask.sum()), "firings": fire, "hit_rate": 2 * a / fire if fire else np.nan,
           "base_rate": 2 * e_ind / fire if fire else np.nan, "base_rate_size": 2 * e_size / fire if fire else np.nan,
           "uplift": a / e_ind if e_ind else np.nan, "uplift_size": a / e_size if e_size else np.nan}
    out["gain_pp"] = 100 * (out["hit_rate"] - out["base_rate"])
    out["gain_pp_size"] = 100 * (out["hit_rate"] - out["base_rate_size"])
    if boot is not None and mask.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            f = boot["fire"]
            up, ups = boot["a"] / boot["e_ind"], boot["a"] / boot["e_size"]
            gp, gps = 100 * 2 * (boot["a"] - boot["e_ind"]) / f, 100 * 2 * (boot["a"] - boot["e_size"]) / f
        for name, x in (("uplift", up), ("uplift_size", ups), ("gain_pp", gp), ("gain_pp_size", gps)):
            out[f"{name}_lo"], out[f"{name}_hi"] = np.nanpercentile(x, [50 * (1 - ci_level), 100 - 50 * (1 - ci_level)])
    return out


# ---------------------------------------------------------------------------------------- segment heterogeneity


def _bootstrap_segment_comparison(W: np.ndarray, seg: tuple, tot: tuple, ci_level: float) -> dict[str, np.ndarray]:
    """Segment-versus-rest comparison of lift with a user-cluster bootstrap.

    `seg` and `tot` are (a_u, A_u, B_u, n_u) tuples of user-level counts (users x rules; n_u users x 1 or x rules) for the
    segment and for all baskets; the rest is their difference. Returns the segment's point counts and lift, the rest's lift,
    the log ratio of the two, its bootstrap standard error and two-sided p-value, and the segment lift's percentile limits.

    Args: W: User bootstrap weights; seg: Segment counts; tot: Total counts;
        ci_level: Confidence level.
    Process: Compare segment and remaining counts across resamples.
    Returns: Point estimates, uncertainty and significance arrays.
    """
    rest = tuple(t - s for t, s in zip(tot, seg, strict=True))
    pt = [x.sum(axis=0) for x in seg]
    pr_ = [x.sum(axis=0) for x in rest]
    shape = pt[0].shape
    a_s, A_s, B_s, n_s = pt[0], pt[1], pt[2], np.broadcast_to(pt[3], shape)
    lift_s = _calculate_lift(a_s, A_s, B_s, n_s)
    lift_r = _calculate_lift(pr_[0], pr_[1], pr_[2], np.broadcast_to(pr_[3], shape))
    bs = bootstrap_chunk(W, *seg)
    br = bootstrap_chunk(W, *rest)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.log(bs["lift"]) - np.log(br["lift"])
    lr = np.where(np.isfinite(lr), lr, np.nan)
    enough = np.isfinite(lr).sum(axis=0) >= max(50, W.shape[0] // 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = np.nanstd(lr, axis=0, ddof=1)
    se = np.where(enough, sd, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log(lift_s) - np.log(lift_r)
        z = ratio / se
    lo, hi = _calculate_percentile_bounds(bs["lift"], ci_level)
    return {"a_s": a_s, "A_s": A_s, "B_s": B_s, "n_s": n_s, "a_rest": pr_[0], "lift_s": lift_s, "lift_rest": lift_r,
            "ln_ratio": ratio, "se": se, "p": 2 * sps.norm.sf(np.abs(z)), "lift_s_lo": lo, "lift_s_hi": hi}


def build_segment_table(G, masks: dict[str, np.ndarray], Xi, ii, Xj, jj, W: np.ndarray, ci_level: float = 0.95,
                  min_cell: int = 10) -> pd.DataFrame:
    """Long table (segment level x rule) of one segment variable whose levels are the baskets masks in `masks`.

    A cell is *testable* when the segment and the rest both hold at least `min_cell` co-purchase baskets. The comparison
    is the segment's lift against the lift of all other baskets (log ratio, user-cluster bootstrap).

    Args: G: User-basket matrix; masks: Segment masks; Xi, Xj: Item matrices;
        ii, jj: Rule-side indices; W: Bootstrap weights; ci_level: Confidence level;
        min_cell: Minimum co-purchases per comparison cell.
    Process: Aggregate user counts and bootstrap each segment against the rest.
    Returns: Segment-rule comparison table with testability flags.
    """
    tot = build_user_matrices(G, Xi, ii, Xj, jj)
    tot = (*tot, np.asarray(G.sum(axis=1)).astype(np.float64))
    parts = []
    for name, mask in masks.items():
        Gk = G @ sparse.diags(np.asarray(mask, dtype=np.float64))
        seg = (*build_user_matrices(Gk, Xi, ii, Xj, jj), np.asarray(Gk.sum(axis=1)).astype(np.float64))
        r = _bootstrap_segment_comparison(W, seg, tot, ci_level)
        t = pd.DataFrame({"rule_pos": np.arange(len(ii)), "segment": name, **{k: v for k, v in r.items()}})
        parts.append(t)
    out = pd.concat(parts, ignore_index=True)
    out["testable"] = (out["a_s"] >= min_cell) & (out["a_rest"] >= min_cell) & np.isfinite(out["se"])
    return out


def build_bio_segment_table(G, user_codes: np.ndarray, Xi, ii, Xj, jj, bio_total: np.ndarray, bio_i, bio_j, W: np.ndarray,
                      ci_level: float = 0.95, min_cell: int = 10) -> pd.DataFrame:
    """The bio segment, which depends on the rule: a basket is a *bio basket* for a rule when it holds a bio product
    that is not part of the rule's own items (so a bio item cannot define its own segment).

    `bio_total` is the number of bio EANs of each basket; `bio_i` / `bio_j` are the (sparse, baskets x items) counts of
    bio EANs inside each item of the two sides; the rule's own bio EANs are subtracted.

    Args: G: User-basket matrix; user_codes: Basket users; Xi, Xj: Item matrices;
        ii, jj: Rule indices; bio_total: Organic product counts per basket;
        bio_i, bio_j: Organic counts per item; W: Bootstrap weights;
        ci_level: Confidence level; min_cell: Minimum co-purchases per cell.
    Process: Assign rule-specific organic segments and bootstrap comparisons.
    Returns: Organic-segment comparison table.
    """
    U = G.shape[0]
    m = len(ii)
    n_b = G.shape[1]
    cols = {k: [np.zeros((U, m)) for _ in range(4)] for k in ("bio basket", "no bio basket")}
    Xi_c, Xj_c = Xi.tocsc(), Xj.tocsc()
    for r in range(m):
        xi = np.asarray(Xi_c[:, ii[r]].toarray()).ravel() > 0
        xj = np.asarray(Xj_c[:, jj[r]].toarray()).ravel() > 0
        own = np.asarray(bio_i[:, ii[r]].toarray()).ravel() + np.asarray(bio_j[:, jj[r]].toarray()).ravel()
        is_bio = (bio_total - own) > 0
        for name, seg in (("bio basket", is_bio), ("no bio basket", ~is_bio)):
            c = cols[name]
            c[0][:, r] = np.bincount(user_codes[seg & xi & xj], minlength=U)
            c[1][:, r] = np.bincount(user_codes[seg & xi], minlength=U)
            c[2][:, r] = np.bincount(user_codes[seg & xj], minlength=U)
            c[3][:, r] = np.bincount(user_codes[seg], minlength=U)
    tot = (*[sum(cols[k][t] for k in cols) for t in range(4)],)
    parts = []
    for name, c in cols.items():
        r = _bootstrap_segment_comparison(W, tuple(c), tot, ci_level)
        parts.append(pd.DataFrame({"rule_pos": np.arange(m), "segment": name, **r}))
    out = pd.concat(parts, ignore_index=True)
    out["testable"] = (out["a_s"] >= min_cell) & (out["a_rest"] >= min_cell) & np.isfinite(out["se"])
    return out


def flag_segments(cells: pd.DataFrame, fdr_q: float) -> pd.DataFrame:
    """Add `q` (Benjamini-Hochberg over the testable cells of one window) and `specific` (q < fdr_q): the segment's lift
    differs from the rest's by more than the user-clustered noise. `direction` is 'stronger' or 'weaker'.

    Args: cells: Segment comparisons; fdr_q: False-discovery threshold.
    Process: Adjust testable p-values and flag significant direction and persistence.
    Returns: Segment table with adjusted results.
    """
    out = cells.copy()
    out["q"] = np.nan
    t = out["testable"].to_numpy()
    if t.any():
        out.loc[t, "q"] = adjust_bh_pvalues(out.loc[t, "p"].to_numpy())
    out["specific"] = out["testable"] & (out["q"] < fdr_q)
    out["direction"] = np.where(out["ln_ratio"] > 0, "stronger", "weaker")
    out["holds"] = out["testable"] & (out["lift_s"] > 1)
    out["holds_confirmed"] = out["testable"] & (out["lift_s_lo"] > 1)
    return out


def map_months_to_seasons(months, mapping: dict[str, list[int]]) -> np.ndarray:
    """Map calendar months to configured seasons.

    Args: months: Month numbers; mapping: Season names and month lists.
    Process: Invert the configured mapping and look up each month.
    Returns: Season labels.
    """
    inv = {m: s for s, ms_ in mapping.items() for m in ms_}
    return np.asarray([inv[int(m)] for m in months], dtype=object)


# ----------------------------------------------------------------------------------------------- tables


def summarize_persistence(df: pd.DataFrame, ci_level: float = 0.95) -> dict:
    """Summarize persistence for a group of validated rules.

    Args: df: Validated rules; ci_level: Confidence level.
    Process: Aggregate persistence shares and lift medians, with a Wilson interval.
    Returns: Dictionary of summary statistics.
    """
    k = len(df)
    pw = df["power_ok"].to_numpy(dtype=bool)

    def calculate_share(col, sub=None):
        """Calculate a flag share for the selected rules.

        Args: col: Flag column; sub: Optional row mask.
        Process: Average the selected boolean values.
        Returns: Share or NaN for an empty selection.
        """
        d = df if sub is None else df[sub]
        return float(d[col].mean()) if len(d) else np.nan

    n_pw = int(pw.sum())
    lo, hi = calculate_wilson_interval(int(df.loc[pw, "persisted"].sum()), n_pw, ci_level)
    return {"rules": k, "testable (power)": n_pw, "direction held (lift > 1)": calculate_share("direction"),
            "confirmed (bootstrap lcb > 1)": calculate_share("persisted"), "confirmed crude": calculate_share("persisted_crude"),
            "confirmed, testable only": calculate_share("persisted", pw), "confirmed testable lo": float(lo), "confirmed testable hi": float(hi),
            "retention >= min": calculate_share("retained"), "median lift train": float(df["lift"].median()) if k else np.nan,
            "median lift test": float(df["lift_test"].median()) if k else np.nan,
            "median size-adj. lift train": float(df["lift_adj"].median()) if k else np.nan,
            "median size-adj. lift test": float(df["lift_adj_test"].median()) if k else np.nan}
