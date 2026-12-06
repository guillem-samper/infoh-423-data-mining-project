"""Association measures from the 2x2 table of a pair (brief section 6).

Notation for items A and B: a = baskets with both, b = A only, c = B only, d = neither, n = a+b+c+d.
Every function takes array-likes (or scalars) and returns float64 arrays; undefined values
(empty margins, zero denominators) are NaN, never silently 0.

Functions: _convert_to_float_array, _divide_or_nan, calculate_support,
calculate_confidence, calculate_lift, calculate_is_cosine, calculate_jaccard,
calculate_all_confidence, calculate_kulczynski, calculate_imbalance_ratio,
calculate_odds_ratio, calculate_phi, calculate_phi_sign,
calculate_piatetsky_shapiro, calculate_excess_baskets, calculate_kappa,
calculate_collective_strength, calculate_pair_measures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MEASURE_COLUMNS = ["support", "conf_ab", "conf_ba", "lift", "is_cosine", "jaccard", "all_conf", "kulczynski",
                   "imbalance", "odds_ratio", "or_ci_low", "or_ci_high", "phi", "phi_sign", "ps", "excess_baskets",
                   "kappa", "collective_strength"]


# -------------------------------------------------------------------------------------- Pair measures


def _convert_to_float_array(x) -> np.ndarray:
    """Convert values to floating-point arrays.

    Args: x: Scalar or array-like values.
    Process: Convert values to NumPy float64.
    Returns: Floating-point array.
    """
    return np.asarray(x, dtype=np.float64)


def _divide_or_nan(num, den) -> np.ndarray:
    """Divide values without producing infinite zero-denominator results.

    Args: num: Numerator; den: denominator.
    Process: Divide after replacing zero denominators and mask them as NaN.
    Returns: Floating-point ratios.
    """
    num, den = _convert_to_float_array(num), _convert_to_float_array(den)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den == 0, np.nan, num / np.where(den == 0, 1.0, den))


def calculate_support(a, n):
    """Calculate pair support.

    Args: a: Co-purchase count; n: total basket count.
    Process: Divide co-purchases by all baskets.
    Returns: Pair support.
    """
    return _divide_or_nan(a, n)


def calculate_confidence(a, margin):
    """Calculate directional confidence.

    Args: a: Co-purchase count; margin: antecedent basket count.
    Process: Divide co-purchases by antecedent baskets.
    Returns: Directional confidence.
    """
    return _divide_or_nan(a, margin)


def calculate_lift(a, b, c, d):
    """Calculate lift from pair contingency-table cells.

    Args: a, b, c, d: Both, first-only, second-only and neither basket counts.
    Process: Compare observed co-purchases with the independent expectation.
    Returns: Pair lift.
    """
    a, b, c, d = map(_convert_to_float_array, (a, b, c, d))
    return _divide_or_nan((a + b + c + d) * a, (a + b) * (a + c))


def calculate_is_cosine(a, b, c):
    """Calculate the IS cosine association measure.

    Args: a, b, c: Both, first-only and second-only basket counts.
    Process: Normalize co-purchases by the geometric mean of item counts.
    Returns: IS cosine values.
    """
    a, b, c = map(_convert_to_float_array, (a, b, c))
    return _divide_or_nan(a, np.sqrt((a + b) * (a + c)))


def calculate_jaccard(a, b, c):
    """Calculate Jaccard similarity.

    Args: a, b, c: Both, first-only and second-only basket counts.
    Process: Divide co-purchases by baskets containing either item.
    Returns: Jaccard similarities.
    """
    a, b, c = map(_convert_to_float_array, (a, b, c))
    return _divide_or_nan(a, a + b + c)


def calculate_all_confidence(a, b, c):
    """Calculate all-confidence for pairs.

    Args: a, b, c: Both, first-only and second-only basket counts.
    Process: Divide co-purchases by the larger item count.
    Returns: All-confidence values.
    """
    a, b, c = map(_convert_to_float_array, (a, b, c))
    return _divide_or_nan(a, np.maximum(a + b, a + c))


def calculate_kulczynski(a, b, c):
    """Calculate the Kulczynski association measure.

    Args: a, b, c: Both, first-only and second-only basket counts.
    Process: Average the two directional confidences.
    Returns: Kulczynski values.
    """
    a, b, c = map(_convert_to_float_array, (a, b, c))
    return 0.5 * (_divide_or_nan(a, a + b) + _divide_or_nan(a, a + c))


def calculate_imbalance_ratio(a, b, c):
    """Calculate pair frequency imbalance.

    Args: a, b, c: Both, first-only and second-only basket counts.
    Process: Normalize the absolute difference in exclusive counts.
    Returns: Imbalance ratios.
    """
    a, b, c = map(_convert_to_float_array, (a, b, c))
    return _divide_or_nan(np.abs(b - c), a + b + c)


def calculate_odds_ratio(a, b, c, d, ci_level: float = 0.95):
    """Calculate odds ratios and confidence intervals.

    Args:
        a, b, c, d: Both, first-only, second-only and neither basket counts.
        ci_level: Confidence level for the interval.

    Process:
        Apply a continuity correction to tables with zero cells and calculate
        a log-scale Wald interval.

    Returns:
        Odds ratios and their lower and upper confidence limits.
    """
    a, b, c, d = map(_convert_to_float_array, (a, b, c, d))
    zero = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    k = np.where(zero, 0.5, 0.0)
    a, b, c, d = a + k, b + k, c + k, d + k
    log_or = np.log(a) + np.log(d) - np.log(b) - np.log(c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    z = stats.norm.ppf(0.5 + ci_level / 2)
    return np.exp(log_or), np.exp(log_or - z * se), np.exp(log_or + z * se)


def calculate_phi(a, b, c, d):
    """Calculate phi correlation for each contingency table.

    Args: a, b, c, d: Both, first-only, second-only and neither counts.
    Process: Normalize the difference between diagonal cell products.
    Returns: Phi correlations.
    """
    a, b, c, d = map(_convert_to_float_array, (a, b, c, d))
    return _divide_or_nan(a * d - b * c, np.sqrt((a + b) * (c + d) * (a + c) * (b + d)))


def calculate_phi_sign(a, b, c, d):
    """Calculate the sign of the pair association.

    Args: a, b, c, d: Both, first-only, second-only and neither counts.
    Process: Take the sign of the difference between diagonal products.
    Returns: Positive, negative or zero association signs.
    """
    a, b, c, d = map(_convert_to_float_array, (a, b, c, d))
    return np.sign(a * d - b * c)


def calculate_piatetsky_shapiro(a, b, c, d):
    """Calculate Piatetsky-Shapiro association.

    Args: a, b, c, d: Both, first-only, second-only and neither counts.
    Process: Normalize the difference between diagonal products by squared baskets.
    Returns: Piatetsky-Shapiro values.
    """
    a, b, c, d = map(_convert_to_float_array, (a, b, c, d))
    return _divide_or_nan(a * d - b * c, (a + b + c + d) ** 2)


def calculate_excess_baskets(a, b, c, d):
    """Calculate co-purchase baskets above the independence expectation.

    Args: a, b, c, d: Both, first-only, second-only and neither counts.
    Process: Multiply Piatetsky-Shapiro association by the basket count.
    Returns: Excess basket counts.
    """
    a, b, c, d = map(_convert_to_float_array, (a, b, c, d))
    return (a + b + c + d) * calculate_piatetsky_shapiro(a, b, c, d)


def calculate_kappa(a, b, c, d):
    """Calculate Cohen's kappa for pair presence.

    Args: a, b, c, d: Both, first-only, second-only and neither counts.
    Process: Normalize observed agreement beyond expected agreement.
    Returns: Kappa values.
    """
    a, b, c, d = map(_convert_to_float_array, (a, b, c, d))
    return _divide_or_nan(2 * (a * d - b * c), (a + b) * (b + d) + (a + c) * (c + d))


def calculate_collective_strength(a, b, c, d):
    """Calculate collective strength as a diagnostic measure.

    Args: a, b, c, d: Both, first-only, second-only and neither counts.
    Process: Compare observed and expected agreement and disagreement.
    Returns: Collective-strength values.
    """
    a, b, c, d = map(_convert_to_float_array, (a, b, c, d))
    n = a + b + c + d
    pa, pb = (a + b) / n, (a + c) / n
    o = (a + d) / n
    e = pa * pb + (1 - pa) * (1 - pb)
    return _divide_or_nan(o, e) * _divide_or_nan(1 - e, 1 - o)


def calculate_pair_measures(a, count_i, count_j, n, ci_level: float = 0.95) -> pd.DataFrame:
    """Calculate the complete pair measure table.

    Args:
        a: Pair co-purchase counts.
        count_i: First-item basket counts.
        count_j: Second-item basket counts.
        n: Total basket count.
        ci_level: Confidence level for odds-ratio intervals.

    Process:
        Derive contingency cells, validate them, and calculate pair measures.

    Returns:
        Data frame of contingency counts and association measures.
    """
    a, ci, cj = _convert_to_float_array(a), _convert_to_float_array(count_i), _convert_to_float_array(count_j)
    b, c = ci - a, cj - a
    d = n - a - b - c
    if (b < 0).any() or (c < 0).any() or (d < 0).any():
        raise ValueError("inconsistent counts: a exceeds an item count or a+b+c exceeds n")
    or_, lo, hi = calculate_odds_ratio(a, b, c, d, ci_level)
    return pd.DataFrame({
        "a": a.astype(np.int64), "b": b.astype(np.int64), "c": c.astype(np.int64), "d": d.astype(np.int64),
        "support": calculate_support(a, n), "conf_ab": calculate_confidence(a, a + b), "conf_ba": calculate_confidence(a, a + c),
        "lift": calculate_lift(a, b, c, d), "is_cosine": calculate_is_cosine(a, b, c), "jaccard": calculate_jaccard(a, b, c),
        "all_conf": calculate_all_confidence(a, b, c), "kulczynski": calculate_kulczynski(a, b, c),
        "imbalance": calculate_imbalance_ratio(a, b, c), "odds_ratio": or_, "or_ci_low": lo, "or_ci_high": hi,
        "phi": calculate_phi(a, b, c, d), "phi_sign": calculate_phi_sign(a, b, c, d).astype(np.int8),
        "ps": calculate_piatetsky_shapiro(a, b, c, d), "excess_baskets": calculate_excess_baskets(a, b, c, d),
        "kappa": calculate_kappa(a, b, c, d), "collective_strength": calculate_collective_strength(a, b, c, d),
    })
