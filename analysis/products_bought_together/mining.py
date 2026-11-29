"""Build sparse basket representations and mine directional association rules.

The module creates one Boolean presence matrix per taxonomy, mines frequent
itemsets, verifies their counts, and derives ranked directional rules.
"""

import math
from itertools import combinations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from scipy.sparse import coo_matrix, csc_matrix


RULE_COLUMNS = [
    "taxonomy_level",
    "itemset_length",
    "antecedent",
    "consequent",
    "transaction_count",
    "antecedent_count",
    "consequent_count",
    "joint_count",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
    "consequent_coverage",
]


# ---------------------------------------------------------------------------
# Sparse basket representation and exact itemset counts
# ---------------------------------------------------------------------------


def build_presence_matrix(
    items: pd.DataFrame,
    metadata: pd.DataFrame,
    item_column: str,
    minimum_frequency: int = 1,
) -> tuple[csc_matrix, list[str]]:
    """Create a sparse item-presence matrix with one row per supplied basket.

    Args:
        items: Basket/item rows containing ``order_id`` and ``item_column``.
        metadata: One row per basket, including baskets without mapped items.
        item_column: Column holding the string identifiers for this taxonomy.
        minimum_frequency: Minimum distinct basket count for retained items.

    Returns:
        A CSC Boolean matrix and its sorted item-column names.

    Raises:
        ValueError: If basket IDs are duplicated, identifiers are not strings
            or the frequency floor is not positive.
        AssertionError: If the resulting matrix contains duplicate presences.
    """
    if metadata["order_id"].duplicated().any():
        raise ValueError("Basket metadata must contain one row per order.")

    if minimum_frequency < 1:
        raise ValueError("Minimum frequency must be positive.")

    pairs = (
        items.loc[
            items["order_id"].isin(metadata["order_id"]), ["order_id", item_column]
        ]
        .dropna()
        .drop_duplicates()
    )
    if not pairs[item_column].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Multi-item analysis requires string item identifiers.")

    counts = pairs.groupby(item_column)["order_id"].size()
    names = sorted(counts[counts.ge(minimum_frequency)].index.tolist())
    pairs = pairs.loc[pairs[item_column].isin(names)]
    row_index = {value: index for index, value in enumerate(metadata["order_id"])}
    column_index = {value: index for index, value in enumerate(names)}
    matrix = coo_matrix(
        (
            np.ones(len(pairs), dtype=np.bool_),
            (
                pairs["order_id"].map(row_index).to_numpy(dtype=np.int32),
                pairs[item_column].map(column_index).to_numpy(dtype=np.int32),
            ),
        ),
        shape=(len(metadata), len(names)),
        dtype=np.bool_,
    ).tocsc()
    if matrix.nnz != len(pairs):
        raise AssertionError("Presence matrix contains duplicate basket-item entries.")

    return matrix, names


def count_candidate_sets(
    matrix: csc_matrix, names: list[str], candidates: set[tuple[str, ...]]
) -> dict[tuple[str, ...], int]:
    """Count baskets containing each complete candidate itemset.

    Args:
        matrix: CSC basket-by-item presence matrix.
        names: Item names corresponding to matrix columns.
        candidates: Nonempty tuples of item names to count.

    Returns:
        A mapping from each candidate to its exact basket count. Candidates
        containing an absent item receive a count of zero.

    Raises:
        ValueError: If a candidate itemset is empty.
    """
    columns = {name: index for index, name in enumerate(names)}
    result = {}
    for candidate in candidates:
        if not candidate:
            raise ValueError("Cannot count an empty itemset.")

        if any(item not in columns for item in candidate):
            result[candidate] = 0
            continue
        # Intersect the shortest posting lists first to limit intermediate work.
        indices = sorted(
            (columns[item] for item in candidate),
            key=lambda index: matrix.indptr[index + 1] - matrix.indptr[index],
        )
        first = indices[0]
        rows = matrix.indices[matrix.indptr[first] : matrix.indptr[first + 1]]
        for index in indices[1:]:
            other = matrix.indices[matrix.indptr[index] : matrix.indptr[index + 1]]
            rows = np.intersect1d(rows, other, assume_unique=True)
            if not len(rows):
                break

        result[candidate] = int(len(rows))

    return result


# ---------------------------------------------------------------------------
# Directional rule derivation and taxonomy-level mining
# ---------------------------------------------------------------------------


def derive_rules(
    supports: dict[tuple[str, ...], int],
    transaction_count: int,
    level: str,
    min_count: int,
    min_confidence: float | None,
    min_lift: float | None,
    itemset_lengths: tuple[int, ...],
    ranking: tuple[tuple[str, bool], ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate, filter and rank directional rules from frequent subset counts.

    Args:
        supports: Sorted item tuples mapped to their exact basket counts,
            including the subsets needed to evaluate each rule side.
        transaction_count: Positive number of baskets in the training period.
        level: Taxonomy-level label attached to each rule.
        min_count: Inclusive minimum joint basket count.
        min_confidence: Inclusive minimum confidence.
        min_lift: Exclusive minimum lift.
        itemset_lengths: Itemset lengths to include in the output.
        ranking: Ordered metric names and sort directions.

    Returns:
        A tuple of all candidate rules and the filtered, ranked rules. Both
        DataFrames retain their columns when no rules are found.

    Raises:
        ValueError: If thresholds or support counts are inconsistent.
        KeyError: If a required subset support is missing.
    """
    if transaction_count <= 0 or min_count < 1:
        raise ValueError("A positive transaction count and minimum count are required.")

    if (min_confidence is not None and not 0 <= min_confidence <= 1) or (
        min_lift is not None and min_lift < 0
    ):
        raise ValueError("Invalid confidence or lift threshold.")

    rows = []
    # Keep pair traversal order for historical tie ranks; longer rules use
    # explicit item-side ordering to make ties reproducible.
    pair_itemsets = [
        itemset for itemset in supports if len(itemset) == 2 and 2 in itemset_lengths
    ]
    longer_itemsets = sorted(
        itemset
        for itemset in supports
        if len(itemset) in itemset_lengths and len(itemset) > 2
    )
    for itemset in pair_itemsets + longer_itemsets:
        joint = supports[itemset]
        for size in range(1, len(itemset)):
            for antecedent in combinations(itemset, size):
                consequent = tuple(item for item in itemset if item not in antecedent)
                antecedent_count = supports[antecedent]
                consequent_count = supports[consequent]
                if (
                    not 0
                    < joint
                    <= min(antecedent_count, consequent_count)
                    <= transaction_count
                ):
                    raise ValueError("Itemset support counts are inconsistent.")

                support = joint / transaction_count
                confidence = joint / antecedent_count
                consequent_support = consequent_count / transaction_count
                rows.append(
                    {
                        "taxonomy_level": level,
                        "itemset_length": len(itemset),
                        "antecedent": antecedent,
                        "consequent": consequent,
                        "transaction_count": transaction_count,
                        "antecedent_count": antecedent_count,
                        "consequent_count": consequent_count,
                        "joint_count": joint,
                        "support": support,
                        "confidence": confidence,
                        "lift": confidence / consequent_support,
                        "leverage": support
                        - antecedent_count / transaction_count * consequent_support,
                        "conviction": (
                            (1 - consequent_support) / (1 - confidence)
                            if confidence < 1
                            else math.inf
                        ),
                        "consequent_coverage": joint / consequent_count,
                    }
                )

    all_rules = pd.DataFrame(rows, columns=RULE_COLUMNS)
    if all_rules.empty:
        return all_rules, all_rules.copy()

    mask = all_rules["joint_count"].ge(min_count)
    if min_confidence is not None:
        mask &= all_rules["confidence"].ge(min_confidence)
    if min_lift is not None:
        mask &= all_rules["lift"].gt(min_lift)
    selected = all_rules.loc[mask]
    pairs = selected.loc[selected["itemset_length"].eq(2)].sort_values(
        [key for key, _ in ranking],
        ascending=[ascending for _, ascending in ranking],
        kind="stable",
    )
    longer = selected.loc[selected["itemset_length"].gt(2)].sort_values(
        ["itemset_length"] + [key for key, _ in ranking] + ["antecedent", "consequent"],
        ascending=[True] + [ascending for _, ascending in ranking] + [True, True],
        kind="stable",
    )
    selected = pd.concat([pairs, longer], ignore_index=True)
    return all_rules, selected


def mine_level(
    level: str,
    item_column: str,
    items: pd.DataFrame,
    metadata: pd.DataFrame,
    min_count: int,
    min_confidence: float | None,
    min_lift: float | None,
    max_itemset_length: int,
    itemset_lengths: tuple[int, ...],
    ranking: tuple[tuple[str, bool], ...],
) -> tuple[pd.DataFrame, dict]:
    """Mine one taxonomy level and independently verify frequent itemsets.

    Args:
        level: Taxonomy label assigned to rules and report fields.
        item_column: Item identifier column in ``items``.
        items: Basket-item rows, potentially including unmapped items.
        metadata: Training basket metadata defining the full denominator.
        min_count: Inclusive minimum training joint count.
        min_confidence: Inclusive minimum rule confidence.
        min_lift: Exclusive minimum rule lift.
        max_itemset_length: Maximum itemset length, from 2 through 4.
        itemset_lengths: Itemset sizes included in the output rules.
        ranking: Ordered metric names and sort directions.

    Returns:
        A tuple containing filtered rules and a concise mining report.

    Raises:
        ValueError: If the basket universe or configured thresholds are invalid.
        AssertionError: If mined supports disagree with exact recounts.
    """
    if metadata.empty or min_count < 1:
        raise ValueError("Training requires baskets and a positive minimum count.")

    if max_itemset_length not in (2, 3, 4):
        raise ValueError("Maximum itemset length must be 2, 3 or 4.")

    matrix, names = build_presence_matrix(items, metadata, item_column, min_count)
    support_counts = {}
    if len(names) >= 2:
        sparse = pd.DataFrame.sparse.from_spmatrix(matrix, columns=names)
        # Move the floating-point threshold down by one step, then verify the
        # integer count floor to avoid losing boundary itemsets to rounding.
        frequent = fpgrowth(
            sparse,
            min_support=float(np.nextafter(min_count / len(metadata), 0.0)),
            max_len=max_itemset_length,
            use_colnames=True,
        )
        for support, itemset in frequent[["support", "itemsets"]].itertuples(
            index=False, name=None
        ):
            count = int(round(float(support) * len(metadata)))
            if not math.isclose(count / len(metadata), float(support), abs_tol=1e-10):
                raise AssertionError(
                    "FP-Growth support does not map to a basket count."
                )

            if count < min_count:
                raise AssertionError(
                    "FP-Growth returned an itemset below the count floor."
                )

            support_counts[tuple(sorted(itemset))] = count

        del sparse, frequent
    # Recount each mined subset independently before deriving directional rules.
    direct_counts = count_candidate_sets(matrix, names, set(support_counts))
    if support_counts != direct_counts:
        raise AssertionError(f"Direct support recount disagrees for {level}.")

    all_rules, selected = derive_rules(
        support_counts,
        len(metadata),
        level,
        min_count,
        min_confidence,
        min_lift,
        itemset_lengths,
        ranking,
    )
    return selected, {
        "taxonomy_level": level,
        "training_baskets": len(metadata),
        "candidate_rules": len(all_rules),
        "training_rules": len(selected),
    }
