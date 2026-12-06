"""Taxonomy level views for mining: L0 (EAN), L1 (concept), L2 (main category) and the cross level.

A view is a binary basket x item matrix over the baskets of one time window (single-item baskets
included in the denominator), plus the parent of every item, used to tag trivial pairs.

Functions: _encode_labels, build_views, _count_users_and_top, build_pair_table,
build_cross_pair_table, build_product_concept_index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from .baskets import build_presence_matrix
from .cooccur import (count_cross_level_pairs, count_item_baskets, count_joint_presences, count_item_pairs, build_user_basket_matrix,
                      build_user_item_matrix)


# -------------------------------------------------------------------------------------- Taxonomy views


@dataclass
class LevelView:
    name: str
    X: sparse.csr_matrix
    items: np.ndarray            # item labels (ean_code / product_concept / category_l2)
    names: np.ndarray            # display names
    parent: np.ndarray           # integer parent code per item, -1 when the item has no parent
    parent_labels: np.ndarray    # label of each parent code
    U: sparse.csr_matrix         # binary users x items (user bought the item at least once)
    G: sparse.csr_matrix         # binary users x baskets incidence
    n_baskets: int
    n_users: int


def _encode_labels(labels: pd.Series, universe: np.ndarray) -> np.ndarray:
    """Encode labels against an item universe.

    Args: labels: Labels to encode; universe: ordered unique labels.
    Process: Look up each label's position.
    Returns: Integer codes, with -1 for absent labels.
    """
    return pd.Index(universe).get_indexer(labels)


def build_views(items_df: pd.DataFrame, baskets: pd.DataFrame, tax: pd.DataFrame, anc: pd.DataFrame,
                window: str, unknown: str) -> dict[str, LevelView]:
    """Build taxonomy views for one analysis window.

    Args: items_df: Item presences; baskets: basket metadata; tax: product taxonomy;
        anc: concept ancestors; window: window name; unknown: unknown category label.
    Process: Filter baskets, build incidence matrices and resolve parent codes.
    Returns: Product, concept and category views.
    """
    b = baskets.loc[baskets[f"in_{window}"]]
    order_ids = b["order_id"].to_numpy()
    it = items_df.loc[items_df["order_id"].isin(set(order_ids))]
    user_codes, users = pd.factorize(b["user_id"], sort=True)
    n_users = len(users)
    G = build_user_basket_matrix(user_codes, n_users)

    def build_level_presence(column, exclude=()):
        """Build aligned basket and user incidence matrices for a level.

        Args: column: Item column; exclude: labels to omit.
        Process: Encode basket presences and aggregate them by user.
        Returns: Basket matrix, item labels and user matrix.
        """
        X, labels = build_presence_matrix(it, order_ids, column, exclude)
        return X, labels, build_user_item_matrix(X, G)

    X0, l0, U0 = build_level_presence("ean_code")
    X1, l1, U1 = build_level_presence("product_concept")
    X2, l2, U2 = build_level_presence("category_l2", (unknown,))

    t = tax.drop_duplicates("ean_code").set_index("ean_code")
    concept_of = t.loc[l0, "product_concept"]
    parent_labels0 = np.sort(concept_of.unique())
    names0 = t.loc[l0, "product_name"].fillna(pd.Series(l0, index=l0)).to_numpy()
    a = anc.set_index("product_concept").loc[l1, "modal_category"]
    parent_labels1 = np.sort(a[a != unknown].unique())
    p1 = np.where(a.to_numpy() == unknown, -1, _encode_labels(a, parent_labels1))
    return {
        "L0": LevelView("L0", X0, l0, names0, _encode_labels(concept_of, parent_labels0), parent_labels0, U0, G,
                        len(order_ids), n_users),
        "L1": LevelView("L1", X1, l1, l1, p1, parent_labels1, U1, G, len(order_ids), n_users),
        "L2": LevelView("L2", X2, l2, l2, np.full(len(l2), -1), np.array([], dtype=object), U2, G,
                        len(order_ids), n_users),
    }


def _count_users_and_top(XA, XB, G, i, j) -> tuple[np.ndarray, np.ndarray]:
    """Count distinct and maximum-user presences for item pairs.

    Args: XA, XB: Basket-item matrices; G: user-basket matrix; i, j: item indices.
    Process: Count joint presences and aggregate users and their basket counts.
    Returns: Distinct-user and maximum-user counts.
    """
    _, users, top = count_joint_presences([(XA, i), (XB, j)], G, with_max_user=True)
    return users, top


def build_pair_table(view: LevelView, min_baskets: int, min_users: int) -> pd.DataFrame:
    """Candidate pairs within one level: a, distinct users, and the same-parent (trivial) tag.

    Pairs need a >= min_baskets and u >= min_users; the counts of both items are attached, plus the
    share of the pair's baskets that come from its heaviest user (`top_user_share`).

    Args: view: Taxonomy view; min_baskets: pair count threshold; min_users: user threshold.
    Process: Count pairs and users, filter thresholds and flag shared parents.
    Returns: Candidate pairs with counts and parent flags.
    """
    p = count_item_pairs(view.X, min_baskets)
    p["users"], top = _count_users_and_top(view.X, view.X, view.G, p["i"].to_numpy(), p["j"].to_numpy())
    p["top_user_share"] = top / p["a"]
    p = p[p["users"] >= min_users].reset_index(drop=True)
    cnt = count_item_baskets(view.X)
    p["count_i"], p["count_j"] = cnt[p["i"]], cnt[p["j"]]
    pi, pj = view.parent[p["i"]], view.parent[p["j"]]
    p["same_parent"] = (pi == pj) & (pi >= 0)
    return p


def build_cross_pair_table(v0: LevelView, v1: LevelView, concept_of_product: np.ndarray, min_baskets: int,
                     min_users: int) -> pd.DataFrame:
    """Product-to-concept pairs (i = EAN column of L0, j = concept column of L1).

    A pair is trivial (`same_parent`) when the concept is the product's own concept: the product
    is contained in that concept, so the pair says nothing beyond the definition.

    Args: v0: Product view; v1: concept view; concept_of_product: concept indices;
        min_baskets: pair threshold; min_users: user threshold.
    Process: Count cross-level pairs and users, filter and flag direct ancestors.
    Returns: Cross-level candidates with counts and parent flags.
    """
    p = count_cross_level_pairs(v0.X, v1.X, min_baskets)
    p["users"], top = _count_users_and_top(v0.X, v1.X, v0.G, p["i"].to_numpy(), p["j"].to_numpy())
    p["top_user_share"] = top / p["a"]
    p = p[p["users"] >= min_users].reset_index(drop=True)
    c0, c1 = count_item_baskets(v0.X), count_item_baskets(v1.X)
    p["count_i"], p["count_j"] = c0[p["i"]], c1[p["j"]]
    p["same_parent"] = concept_of_product[p["i"]] == p["j"]
    return p


def build_product_concept_index(v0: LevelView, v1: LevelView, tax: pd.DataFrame) -> np.ndarray:
    """Map product columns to concept columns.

    Args: v0: Product view; v1: concept view; tax: product taxonomy.
    Process: Look up each product's concept in the concept-view labels.
    Returns: Concept column indices, or -1 when absent.
    """
    t = tax.drop_duplicates("ean_code").set_index("ean_code")
    concepts = t.loc[v0.items, "product_concept"]
    return pd.Index(v1.items).get_indexer(concepts)

