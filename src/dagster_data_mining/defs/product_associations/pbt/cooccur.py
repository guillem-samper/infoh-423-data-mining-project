"""Exact co-occurrence counting on binary basket x item CSR matrices.

Core engine for pairs (brief section 4.1): with X binary (baskets x items), X.T @ X holds the
number of baskets containing both items. Items below the minimum count are pruned first, since
no pair containing them can qualify. Distinct-user counts use the users x baskets incidence matrix.

Functions: prune_items, count_item_pairs, count_cross_level_pairs, count_item_baskets,
build_user_basket_matrix, build_user_item_matrix, count_pair_users, count_joint_presences.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


# -------------------------------------------------------------------------------------- Sparse counts


def prune_items(X: sparse.csr_matrix, min_count: int) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Keep item columns present in enough baskets.

    Args:
        X: Binary basket-item matrix.
        min_count: Minimum item basket count.

    Process:
        Count item occurrences and select qualifying columns.

    Returns:
        Pruned matrix and original column indices.
    """
    counts = np.asarray(X.sum(axis=0)).ravel()
    keep = np.flatnonzero(counts >= min_count)
    return X[:, keep].tocsr(), keep


def count_item_pairs(X: sparse.csr_matrix, min_count: int) -> pd.DataFrame:
    """Count unordered pairs within one item level.

    Args:
        X: Binary basket-item matrix.
        min_count: Minimum co-purchase basket count.

    Process:
        Prune infrequent items, multiply the sparse matrix and filter pairs.

    Returns:
        Pair column indices and exact co-purchase counts.
    """
    Xp, keep = prune_items(X, min_count)
    C = sparse.triu((Xp.T @ Xp).tocsr(), k=1).tocoo()
    m = C.data >= min_count
    return pd.DataFrame({"i": keep[C.row[m]], "j": keep[C.col[m]], "a": C.data[m].astype(np.int64)})


def count_cross_level_pairs(XA: sparse.csr_matrix, XB: sparse.csr_matrix, min_count: int) -> pd.DataFrame:
    """Count co-occurrences between two item levels.

    Args:
        XA: First binary basket-item matrix.
        XB: Second binary basket-item matrix with the same basket rows.
        min_count: Minimum co-purchase basket count.

    Process:
        Prune infrequent items, multiply the sparse matrices and filter pairs.

    Returns:
        Cross-level column indices and exact co-purchase counts.
    """
    Ap, ka = prune_items(XA, min_count)
    Bp, kb = prune_items(XB, min_count)
    C = (Ap.T @ Bp).tocoo()
    m = C.data >= min_count
    return pd.DataFrame({"i": ka[C.row[m]], "j": kb[C.col[m]], "a": C.data[m].astype(np.int64)})


def count_item_baskets(X: sparse.csr_matrix) -> np.ndarray:
    """Count baskets containing each item.

    Args:
        X: Binary basket-item matrix.

    Process:
        Sum basket presences for each item column.

    Returns:
        Integer counts aligned with the matrix columns.
    """
    return np.asarray(X.sum(axis=0)).ravel().astype(np.int64)


def build_user_basket_matrix(user_codes: np.ndarray, n_users: int) -> sparse.csr_matrix:
    """Build the user-basket incidence matrix.

    Args:
        user_codes: User index for each basket.
        n_users: Number of distinct users.

    Process:
        Encode each basket's user as a sparse binary entry.

    Returns:
        Binary user-by-basket matrix.
    """
    n = len(user_codes)
    return sparse.csr_matrix((np.ones(n, dtype=np.int32), (user_codes, np.arange(n))), shape=(n_users, n))


def build_user_item_matrix(X: sparse.csr_matrix, G: sparse.csr_matrix) -> sparse.csr_matrix:
    """Build the user-item incidence matrix.

    Args:
        X: Binary basket-item matrix.
        G: Binary user-basket matrix.

    Process:
        Multiply the incidence matrices and convert positive counts to one.

    Returns:
        Binary user-by-item matrix.
    """
    U = (G @ X).tocsr()
    U.data[:] = 1
    return U


def count_pair_users(XA: sparse.csr_matrix, XB: sparse.csr_matrix, G: sparse.csr_matrix,
                     i: np.ndarray, j: np.ndarray, chunk: int = 4000) -> np.ndarray:
    """Count distinct users who bought each item pair in one basket.

    Args:
        XA: First binary basket-item matrix.
        XB: Second binary basket-item matrix.
        G: Binary user-basket matrix.
        i: First item column indices.
        j: Second item column indices.
        chunk: Maximum pairs processed per chunk.

    Process:
        Count pair presences per basket and aggregate distinct users.

    Returns:
        Distinct same-basket user counts for each pair.
    """
    return count_joint_presences([(XA, i), (XB, j)], G, chunk)[1]


def count_joint_presences(factors: list[tuple[sparse.spmatrix, np.ndarray]], G: sparse.csr_matrix | None = None,
                 chunk: int = 4000, with_max_user: bool = False):
    """Count basket and user presences for itemsets.

    Args:
        factors: Matrix and aligned item indices for each itemset position.
        G: Optional binary user-basket matrix.
        chunk: Maximum itemsets processed per chunk.
        with_max_user: Whether to include the largest per-user basket count.

    Process:
        Intersect item columns in chunks and optionally aggregate by user.

    Returns:
        Basket counts and optional user counts, plus maximum user counts when requested.
    """
    cols = [(X.tocsc(), np.asarray(idx)) for X, idx in factors]
    m = len(cols[0][1])
    baskets = np.zeros(m, dtype=np.int64)
    users = np.zeros(m, dtype=np.int64) if G is not None else None
    top = np.zeros(m, dtype=np.int64)
    for s in range(0, m, chunk):
        sl = slice(s, s + chunk)
        both = cols[0][0][:, cols[0][1][sl]]
        for X, idx in cols[1:]:
            both = both.multiply(X[:, idx[sl]])
        both = both.tocsr()
        baskets[sl] = np.asarray(both.sum(axis=0)).ravel()
        if G is not None:
            u = (G @ both).tocsc()                               # users x itemsets, basket counts
            users[sl] = np.asarray((u > 0).sum(axis=0)).ravel()
            if with_max_user:
                top[sl] = u.max(axis=0).toarray().ravel()
    return (baskets, users, top) if with_max_user else (baskets, users)
