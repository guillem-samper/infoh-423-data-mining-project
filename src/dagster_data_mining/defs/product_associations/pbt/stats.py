"""Stage 5 statistics: Fisher exact tests with Benjamini-Hochberg FDR, Mantel-Haenszel stratified odds
ratios, and shrinkage of lift, IS and the odds ratio.

A rule is a 2x2 table over baskets: antecedent present / absent x consequent present / absent. For a pair
the antecedent is item i, for a triple rule {A, B} -> C it is "A and B". Counts come from the sparse
basket x item matrices; strata are a partition of the baskets (pickup_point x week by default).

Functions: calculate_fisher_pvalues, adjust_bh_pvalues, build_strata_incidence,
encode_stratum_codes, _build_conjunctive_presence, calculate_mantel_haenszel,
calculate_stratification_drop, calculate_shrunk_lift, calculate_shrunk_is,
calculate_empirical_bayes, calculate_rank_correlation, tune_shrinkage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse, stats
from statsmodels.stats.multitest import multipletests

# ------------------------------------------------------------------------------------------ Fisher + FDR


def calculate_fisher_pvalues(a, b, c, d) -> pd.DataFrame:
    """Fisher exact test per 2x2 table.

    p_fisher: two-sided exact p-value (scipy). p_greater: one-sided, positive association (hypergeometric
    survival function). log10_p_greater: the same on the log scale, which does not underflow (the L2 tables
    have p-values far below 1e-308), used to break ties among p-values that print as 0.

    Args: a, b, c, d: Both, first-only, second-only and neither basket counts.
    Process: Compute two-sided Fisher and one-sided hypergeometric probabilities.
    Returns: Data frame of p-values and log probabilities.
    """
    a, b, c, d = (np.asarray(x, dtype=np.int64) for x in (a, b, c, d))
    n = a + b + c + d
    p2 = np.array([stats.fisher_exact([[x, y], [z, w]])[1] for x, y, z, w in zip(a, b, c, d, strict=True)])
    args = (a - 1, n, a + b, a + c)
    return pd.DataFrame({"p_fisher": p2, "p_greater": stats.hypergeom.sf(*args),
                         "log10_p_greater": stats.hypergeom.logsf(*args) / np.log(10.0)})


def adjust_bh_pvalues(p) -> np.ndarray:
    """Adjust one family of p-values using Benjamini-Hochberg.

    Args: p: Raw p-values, including possible missing values.
    Process: Adjust finite values and retain missing entries.
    Returns: Array of adjusted q-values.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return q


# ------------------------------------------------------------------------------------ Mantel-Haenszel


def build_strata_incidence(codes: np.ndarray) -> sparse.csr_matrix:
    """Build a binary stratum-basket incidence matrix.

    Args: codes: Dense integer stratum code for each basket.
    Process: Encode each basket's stratum as a sparse entry.
    Returns: Binary stratum-by-basket matrix.
    """
    codes = np.asarray(codes)
    n = len(codes)
    return sparse.csr_matrix((np.ones(n, dtype=np.int32), (codes, np.arange(n))), shape=(int(codes.max()) + 1, n))


def encode_stratum_codes(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Encode each basket's stratum.

    Args: df: Basket rows; cols: columns defining a stratum.
    Process: Group distinct combinations and assign dense integer codes.
    Returns: Stratum codes aligned with basket rows.
    """
    return df.groupby(cols, sort=True, observed=True).ngroup().to_numpy()


def _build_conjunctive_presence(factors: list[tuple[sparse.spmatrix, np.ndarray]], sl: slice) -> sparse.csc_matrix:
    """Build basket-presence indicators for rule antecedents.

    Args: factors: Sparse matrices and item indices; sl: selected rule slice.
    Process: Intersect the selected item-presence columns.
    Returns: Sparse basket-by-rule indicator matrix.
    """
    out = factors[0][0][:, factors[0][1][sl]]
    for X, idx in factors[1:]:
        out = out.multiply(X[:, idx[sl]])
    return out.tocsc()


def calculate_mantel_haenszel(S: sparse.csr_matrix, antecedent: list[tuple[sparse.spmatrix, np.ndarray]],
                    consequent: tuple[sparse.spmatrix, np.ndarray], ci_level: float = 0.95,
                    max_cells: int = 2_000_000) -> pd.DataFrame:
    """Mantel-Haenszel common odds ratio and Cochran-Mantel-Haenszel test for each rule, over strata `S`.

    `antecedent` is a list of (CSC matrix, column indices) factors (one per antecedent item; the antecedent is
    present when all are), `consequent` one such factor; all matrices share the baskets of `S` as rows and
    every factor holds one column index per rule. Per stratum s with table (a, b, c, d) and total n_s:

      OR_MH = sum(a d / n) / sum(b c / n);  variance of log OR_MH by Robins-Breslow-Greenland;
      CMH   = (|sum(a - E)| - 0.5)^2 / sum(V), E = (a+b)(a+c)/n, V = (a+b)(c+d)(a+c)(b+d) / (n^2 (n-1)),
              compared with chi-square(1) (strata with n < 2 contribute nothing).

    Returns mh_or, mh_ci_low, mh_ci_high, mh_p (two-sided CMH), mh_p_greater (one-sided, positive) and
    n_strata (strata that contribute to the odds ratio). Degenerate rules (no informative stratum) are NaN.

    Args: S: Stratum incidence; antecedent: antecedent factors; consequent: consequent factor;
        ci_level: confidence level; max_cells: target chunk size.
    Process: Compute stratum tables in chunks and combine their odds and test statistics.
    Returns: Data frame of common odds ratios, intervals, p-values and stratum counts.
    """
    m = len(consequent[1])
    n_s = np.asarray(S.sum(axis=1)).ravel().astype(np.float64)
    z = stats.norm.ppf(0.5 + ci_level / 2)
    cols = {k: np.full(m, np.nan) for k in ("mh_or", "mh_ci_low", "mh_ci_high", "mh_p", "mh_p_greater")}
    cols["n_strata"] = np.zeros(m, dtype=np.int64)
    chunk = max(25, int(max_cells // max(len(n_s), 1)))
    ns = n_s[:, None]
    for s in range(0, m, chunk):
        sl = slice(s, min(s + chunk, m))
        ant = _build_conjunctive_presence(antecedent, sl)
        con = _build_conjunctive_presence([consequent], sl)
        a_ = (S @ ant.multiply(con)).toarray().astype(np.float64)
        r_ = (S @ ant).toarray().astype(np.float64)
        c_ = (S @ con).toarray().astype(np.float64)
        b_, c2, d_ = r_ - a_, c_ - a_, ns - r_ - c_ + a_
        rs, ss = a_ * d_ / ns, b_ * c2 / ns                              # per-stratum R and S terms
        R, Sg = rs.sum(axis=0), ss.sum(axis=0)
        P, Q = (a_ + d_) / ns, (b_ + c2) / ns
        with np.errstate(divide="ignore", invalid="ignore"):
            var = ((P * rs).sum(axis=0) / (2 * R ** 2) + ((P * ss + Q * rs).sum(axis=0)) / (2 * R * Sg)
                   + (Q * ss).sum(axis=0) / (2 * Sg ** 2))
            or_ = R / Sg
            se = np.sqrt(var)
            lo, hi = np.exp(np.log(or_) - z * se), np.exp(np.log(or_) + z * se)
            multi = ns > 1
            e = r_ * c_ / ns
            v = np.where(multi, r_ * (ns - r_) * c_ * (ns - c_) / (ns ** 2 * np.where(multi, ns - 1, 1)), 0.0)
            dev, vs = (a_ - e).sum(axis=0), v.sum(axis=0)
            chi2 = (np.maximum(np.abs(dev) - 0.5, 0.0)) ** 2 / vs
            zz = (dev - 0.5) / np.sqrt(vs)
        valid = (R > 0) & (Sg > 0)
        cols["mh_or"][sl] = np.where(valid, or_, np.nan)
        cols["mh_ci_low"][sl] = np.where(valid, lo, np.nan)
        cols["mh_ci_high"][sl] = np.where(valid, hi, np.nan)
        cols["mh_p"][sl] = np.where(vs > 0, stats.chi2.sf(chi2, 1), np.nan)
        cols["mh_p_greater"][sl] = np.where(vs > 0, stats.norm.sf(zz), np.nan)
        cols["n_strata"][sl] = ((rs + ss) > 0).sum(axis=0)
    return pd.DataFrame(cols)


def calculate_stratification_drop(or_crude, or_mh, min_or: float = 1.0) -> np.ndarray:
    """Share of the log odds ratio lost after stratification: 1 - ln(OR_MH) / ln(OR_crude).

    Defined for a crude odds ratio above `min_or` (and above 1): the ratio of two logs is unstable when the crude
    association is near zero, where the share carries no information. 0 means no change, 1 all of the association is
    explained by the strata (pickup point and week), negative values mean the strata hid some association.

    Args: or_crude: Unstratified odds ratios; or_mh: stratified ratios; min_or: minimum crude ratio.
    Process: Compare log odds ratios where the crude association exceeds the threshold.
    Returns: Fractional changes, with NaN for undefined comparisons.
    """
    or_crude, or_mh = np.asarray(or_crude, dtype=np.float64), np.asarray(or_mh, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        drop = 1 - np.log(or_mh) / np.log(or_crude)
    return np.where(or_crude > max(min_or, 1.0), drop, np.nan)


# ---------------------------------------------------------------------------------------------- shrinkage


def calculate_shrunk_lift(a, count_i, count_j, n, k: float) -> np.ndarray:
    """Additive smoothing of lift: (a + k) / (E + k) with E = count_i count_j / n the expected co-occurrence.

    k pseudo co-occurrences are added to the observed and to the expected count, so lift is pulled toward 1
    and a rule built on few baskets cannot rank above a well-supported one; k = 0 is plain lift.

    Args: a: Co-purchases; count_i, count_j: item counts; n: baskets; k: pseudo-count.
    Process: Add the pseudo-count to observed and expected co-purchases.
    Returns: Smoothed lift values.
    """
    a, ci, cj = (np.asarray(x, dtype=np.float64) for x in (a, count_i, count_j))
    return (a + k) / (ci * cj / n + k)


def calculate_shrunk_is(a, count_i, count_j, lam: float) -> np.ndarray:
    """Calculate shrunk IS cosine.

    Args: a: Co-purchases; count_i, count_j: item counts; lam: shrinkage parameter.
    Process: Add the shrinkage parameter to the cosine denominator.
    Returns: Shrunk IS values.
    """
    a, ci, cj = (np.asarray(x, dtype=np.float64) for x in (a, count_i, count_j))
    return a / (np.sqrt(ci * cj) + lam)


def calculate_empirical_bayes(theta, se) -> dict:
    """Normal-normal empirical-Bayes shrinkage of effect estimates (here the log of the MH odds ratio).

    theta_i ~ N(mu, tau^2) with tau^2 from the DerSimonian-Laird moment estimator over all rules; each
    estimate has known standard error se_i. Posterior mean = mu + tau^2 / (tau^2 + se_i^2) (theta_i - mu);
    posterior variance = B se_i^2 with B the shrinkage factor. Rules with an undefined estimate stay NaN.

    Args: theta: Effect estimates; se: standard errors.
    Process: Estimate between-rule variance and posterior effect distributions.
    Returns: Posterior means, deviations, shrinkage factors and fitted parameters.
    """
    theta, se = np.asarray(theta, dtype=np.float64), np.asarray(se, dtype=np.float64)
    ok = np.isfinite(theta) & np.isfinite(se) & (se > 0)
    w = np.where(ok, 1.0 / np.where(ok, se, 1.0) ** 2, 0.0)
    k = int(ok.sum())
    mu0 = (w * np.where(ok, theta, 0.0)).sum() / w.sum()
    q = (w * (np.where(ok, theta, 0.0) - mu0) ** 2).sum()
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w2 = np.where(ok, 1.0 / (np.where(ok, se, 1.0) ** 2 + tau2), 0.0)
    mu = (w2 * np.where(ok, theta, 0.0)).sum() / w2.sum()
    bfac = np.where(ok, tau2 / (tau2 + np.where(ok, se, 1.0) ** 2), np.nan)
    post = np.where(ok, mu + bfac * (theta - mu), np.nan)
    return {"mean": post, "sd": np.sqrt(bfac) * np.where(ok, se, np.nan), "factor": bfac, "mu": float(mu),
            "tau2": float(tau2), "k": k}


def calculate_rank_correlation(x, y) -> float:
    """Calculate a finite-pair Spearman correlation.

    Args: x, y: Aligned numeric values.
    Process: Exclude nonfinite pairs and correlate when at least three remain.
    Returns: Correlation or NaN.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(stats.spearmanr(x[ok], y[ok]).statistic) if ok.sum() > 2 else float("nan")


def tune_shrinkage(train: pd.DataFrame, val: pd.DataFrame, n_train: int, lift_ks, is_lams) -> dict:
    """Pick the lift pseudo-count and the IS lambda that best carry over to the validation window.

    `train` are candidate pairs mined on the tuning-train window (columns a, count_i, count_j), `val` the same pairs
    measured in validation (same row order; columns lift, is_cosine, alive). Score = Spearman correlation between
    the shrunk training measure and the plain validation measure over pairs whose items are both still sold.
    The smallest value wins ties (less shrinkage).

    Args: train: Training pairs; val: validation pairs; n_train: basket count;
        lift_ks: lift pseudo-counts; is_lams: IS shrinkage values.
    Process: Score each shrinkage setting by validation rank correlation.
    Returns: Tuning grids, selected values and comparable pair count.
    """
    alive = val["alive"].to_numpy()
    lift_rows = [{"k": k, "rho": calculate_rank_correlation(calculate_shrunk_lift(train["a"], train["count_i"], train["count_j"], n_train, k)[alive],
                                           val["lift"].to_numpy()[alive])} for k in lift_ks]
    is_rows = [{"lambda": lam, "rho": calculate_rank_correlation(calculate_shrunk_is(train["a"], train["count_i"], train["count_j"], lam)[alive],
                                                val["is_cosine"].to_numpy()[alive])} for lam in is_lams]
    lt, it = pd.DataFrame(lift_rows), pd.DataFrame(is_rows)
    return {"lift_grid": lt, "is_grid": it, "lift_k": float(lt.loc[lt["rho"].idxmax(), "k"]),
            "is_lambda": float(it.loc[it["rho"].idxmax(), "lambda"]), "pairs": int(alive.sum())}
