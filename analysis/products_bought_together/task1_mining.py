"""Count and score Task 1 pair candidates using existing statistical helpers.

Functions: build_level_views, mine_level_candidates, calculate_period_counts,
calculate_log_p_greater, calculate_candidate_scores,
calculate_ancestor_lift, assign_clearest_levels, build_directed_rules,
build_cosine_pairs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logsumexp
from scipy.stats import hypergeom, norm

from task1 import calculate_composite, calculate_retention

from dagster_data_mining.defs.product_associations.pbt import cooccur, measures, mining, prune, stats
from dagster_data_mining.defs.product_associations.pbt.levels import LevelView

UNKNOWN_CATEGORY = "__unknown_category__"
COMPONENTS = ("strength", "stability", "materiality", "balance", "significance")


# -------------------------------------------------------------------------------------- Sparse views


def build_level_views(items: pd.DataFrame, baskets: pd.DataFrame, taxonomy: pd.DataFrame, ancestors: pd.DataFrame) -> dict[str, LevelView]:
    """Construct aligned binary basket matrices and parent mappings.

    Args:
        items: Deduplicated order-item presences with taxonomy.
        baskets: Ordered basket metadata for one period.
        taxonomy: Cutoff-specific product mapping.
        ancestors: Modal category per concept.

    Process:
        Encode each non-null level separately while retaining all basket rows.

    Returns:
        Product, concept, and category views keyed by L0, L1, and L2.
    """
    order_ids = pd.Index(baskets["order_id"])
    users, user_labels = pd.factorize(baskets["user_id"], sort=True)
    membership = cooccur.build_user_basket_matrix(users, len(user_labels))
    taxonomy_by_ean = taxonomy.set_index("ean_code")
    ancestor_by_concept = ancestors.set_index("product_concept")["modal_category"]
    result = {}
    for level, column in (("L0", "ean_code"), ("L1", "product_concept"), ("L2", "category_l2")):
        selected = items.loc[items["order_id"].isin(order_ids) & items[column].notna(), ["order_id", column]].drop_duplicates()
        if level == "L2":
            selected = selected[selected[column] != UNKNOWN_CATEGORY]
        row_codes = order_ids.get_indexer(selected["order_id"])
        column_codes, labels = pd.factorize(selected[column], sort=True)
        matrix = sparse.csr_matrix((np.ones(len(selected), dtype=np.int32), (row_codes, column_codes)), shape=(len(baskets), len(labels)), dtype=np.int32)
        if level == "L0":
            parents = taxonomy_by_ean.reindex(labels)["product_concept"]
        elif level == "L1":
            parents = ancestor_by_concept.reindex(labels).replace(UNKNOWN_CATEGORY, np.nan)
        else:
            parents = pd.Series(np.nan, index=range(len(labels)))
        parent_codes, parent_labels = pd.factorize(parents, sort=True)
        result[level] = LevelView(level, matrix, np.asarray(labels), np.asarray(labels), parent_codes,
                                  np.asarray(parent_labels), cooccur.build_user_item_matrix(matrix, membership),
                                  membership, len(baskets), len(user_labels))
    return result


def mine_level_candidates(views: dict[str, LevelView], taxonomy: pd.DataFrame, min_baskets: int, min_users: int) -> dict[str, pd.DataFrame]:
    """Mine threshold-qualified unordered pairs at each requested level.

    Args:
        views: Aligned training-period level views.
        taxonomy: Product-to-concept mapping.
        min_baskets: Minimum co-purchase baskets.
        min_users: Minimum distinct users with a co-purchase.

    Process:
        Count exact sparse pairs, including same-parent and product-concept pairs.

    Returns:
        Candidate pair tables for product, concept, category, and cross levels.
    """
    results = {level: mining.mine_pairs(views[level], min_baskets, min_users) for level in ("L0", "L1", "L2")}
    concepts = taxonomy.set_index("ean_code")["product_concept"].reindex(views["L0"].items)
    concept_codes = pd.Index(views["L1"].items).get_indexer(concepts)
    results["cross"] = mining.mine_cross(views["L0"], views["L1"], concept_codes, min_baskets, min_users)
    for level in results:
        results[level] = results[level].drop(columns=["phi"], errors="ignore")
        invalid = (results[level]["count_i"] == results[level]["n"]) | (results[level]["count_j"] == results[level]["n"])
        results[level].loc[invalid, "phi_sign"] = np.nan
    return results


# -------------------------------------------------------------------------------------- Candidate inference


def calculate_period_counts(views: dict[str, LevelView], specs: pd.DataFrame) -> pd.DataFrame:
    """Recount pairs in a period, including entirely empty taxonomy levels.

    Args:
        views: Aligned basket matrices for the requested period.
        specs: Pair levels and labels in row order.

    Process:
        Match each item independently, count known margins and joint presences,
        then calculate measures with undefined values for missing margins.

    Returns:
        Pair counts, measures, and the plain-lift lower confidence bound.
    """
    total = views["L0"].n_baskets
    joint = np.zeros(len(specs), dtype=np.int64)
    count_first = np.zeros(len(specs), dtype=np.int64)
    count_second = np.zeros(len(specs), dtype=np.int64)
    for (left, right), group in specs.groupby(["lvl_i", "lvl_j"], sort=False):
        positions = group.index.to_numpy()
        first = pd.Index(views[left].items).get_indexer(group["item_i"])
        second = pd.Index(views[right].items).get_indexer(group["item_j"])
        first_known, second_known = first >= 0, second >= 0
        first_counts = cooccur.count_item_baskets(views[left].X)
        second_counts = cooccur.count_item_baskets(views[right].X)
        count_first[positions[first_known]] = first_counts[first[first_known]]
        count_second[positions[second_known]] = second_counts[second[second_known]]
        both = first_known & second_known
        if both.any():
            joint[positions[both]] = cooccur.count_joint_presences([(views[left].X, first[both]), (views[right].X, second[both])])[0]
    result = measures.calculate_pair_measures(joint, count_first, count_second, total).drop(columns=["phi"])
    invalid = (count_first == 0) | (count_second == 0) | (count_first == total) | (count_second == total)
    result.loc[invalid, "phi_sign"] = np.nan
    result["count_i"], result["count_j"], result["n"] = count_first, count_second, total
    result["lift_lcb"] = prune.calculate_lift_interval(joint, count_first, count_second, total)[0]
    return result


def calculate_log_p_greater(a: np.ndarray, count_i: np.ndarray, count_j: np.ndarray, n: int) -> np.ndarray:
    """Compute one-sided hypergeometric log probabilities without underflow.

    Args:
        a: Pair co-purchase counts.
        count_i: Basket counts for the first item.
        count_j: Basket counts for the second item.
        n: Number of baskets.

    Process:
        Evaluate the survival function and sum log probabilities when it underflows.

    Returns:
        Base-ten logarithms of one-sided p-values.
    """
    a = np.asarray(a, dtype=np.int64)
    count_i = np.asarray(count_i, dtype=np.int64)
    count_j = np.asarray(count_j, dtype=np.int64)
    result = hypergeom.logsf(a - 1, n, count_i, count_j) / np.log(10.0)
    for index in np.flatnonzero(~np.isfinite(result)):
        support = np.arange(a[index], min(count_i[index], count_j[index]) + 1)
        result[index] = logsumexp(hypergeom.logpmf(support, n, count_i[index], count_j[index])) / np.log(10.0)
    return result


def calculate_candidate_scores(level: str, candidates: pd.DataFrame, views: dict[str, LevelView], tuning: dict[str, LevelView], validation: dict[str, LevelView], baskets: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Calculate pair statistics, separate test families, and composite scores.

    Args:
        level: Pair level or cross-level identifier.
        candidates: Final-training threshold-qualified unordered pairs.
        views: Final-training matrices.
        tuning: Tuning-training matrices.
        validation: Validation matrices.
        baskets: Final-training basket metadata in matrix row order.
        config: Thresholds, weights, bins, and inference settings.

    Process:
        Calculate exact p-values, BH families, stratified odds, adjusted lift,
        tuning-to-validation stability, and within-family component percentiles.

    Returns:
        One scored row per candidate pair, before interesting-rule filtering.
    """
    scored = candidates.reset_index(drop=True).copy()
    if scored.empty:
        for column in ("significant", "strong", "full_eligible", "stability_status", "composite"):
            scored[column] = pd.Series(dtype="object")
        return scored
    left, right = ("L0", "L1") if level == "cross" else (level, level)
    factors = [(views[left].X.tocsc(), scored["i"].to_numpy())]
    consequent = (views[right].X.tocsc(), scored["j"].to_numpy())
    probabilities = stats.calculate_fisher_pvalues(scored["a"], scored["b"], scored["c"], scored["d"])
    probabilities["log10_p_greater"] = calculate_log_p_greater(scored["a"], scored["count_i"], scored["count_j"], views[left].n_baskets)
    scored = pd.concat([scored, probabilities], axis=1)
    scored["q_greater"] = stats.adjust_bh_pvalues(scored["p_greater"])
    scored["q_fisher"] = np.nan
    scored["mh_q"] = np.nan
    nontrivial = ~scored["same_parent"].to_numpy() if level != "cross" else np.zeros(len(scored), dtype=bool)
    for column in ("mh_or", "mh_ci_low", "mh_ci_high", "mh_p", "mh_drop", "mh_or_date", "mh_ci_low_date", "mh_ci_high_date", "mh_p_date"):
        scored[column] = np.nan
    if nontrivial.any():
        strata = stats.build_strata_incidence(stats.encode_stratum_codes(baskets, ["pickup_point", "week"]))
        indexes = np.flatnonzero(nontrivial)
        mh = stats.calculate_mantel_haenszel(strata, [(factors[0][0], factors[0][1][indexes])], (consequent[0], consequent[1][indexes]))
        for column in ("mh_or", "mh_ci_low", "mh_ci_high", "mh_p"):
            scored.loc[indexes, column] = mh[column].to_numpy()
        scored.loc[indexes, "q_fisher"] = stats.adjust_bh_pvalues(scored.loc[indexes, "p_fisher"])
        scored.loc[indexes, "mh_q"] = stats.adjust_bh_pvalues(scored.loc[indexes, "mh_p"])
        scored.loc[indexes, "mh_drop"] = stats.calculate_stratification_drop(scored.loc[indexes, "odds_ratio"], scored.loc[indexes, "mh_or"], 1.0)
        counts = cooccur.count_item_baskets(views[left].X)
        top = np.argsort(-counts, kind="stable")[:config["date_sensitivity_top_items"]]
        date_indexes = indexes[np.isin(scored.loc[indexes, "i"], top) & np.isin(scored.loc[indexes, "j"], top)]
        if len(date_indexes) and config.get("date_sensitivity_enabled", True):
            date_strata = stats.build_strata_incidence(stats.encode_stratum_codes(baskets, ["pickup_point", "pick_up_date"]))
            daily = stats.calculate_mantel_haenszel(date_strata, [(factors[0][0], factors[0][1][date_indexes])], (consequent[0], consequent[1][date_indexes]))
            for column in ("mh_or", "mh_ci_low", "mh_ci_high", "mh_p"):
                scored.loc[date_indexes, f"{column}_date"] = daily[column].to_numpy()
    specs = prune.build_rule_specs(level, scored)
    tuning_counts = calculate_period_counts(tuning, specs)
    validation_counts = calculate_period_counts(validation, specs)
    scored["lift_tuning"] = tuning_counts["lift"]
    scored["lift_validation"] = validation_counts["lift"]
    scored["retention"] = calculate_retention(scored["lift_tuning"], scored["lift_validation"])
    scored["stability_status"] = np.where(scored["retention"].isna(), "unverified", np.where(scored["retention"] >= config["minimum_retention"], "stable", "unstable"))
    scored["is_shrunk"] = stats.calculate_shrunk_is(scored["a"], scored["count_i"], scored["count_j"], config["is_lambda"])
    sizes = {name: np.asarray(view.X.sum(axis=1)).ravel() for name, view in views.items()}
    adjusted = prune.calculate_size_adjusted_pairs(views, specs, sizes, config["basket_size_bins"])
    adjusted["lift_adj_ucb"] = adjusted["lift_adj"] * np.exp(norm.ppf(0.975) / np.sqrt(scored["a"].to_numpy()))
    scored = pd.concat([scored, adjusted], axis=1)
    scored["full_eligible"] = (scored["phi_sign"] > 0) & (scored["q_greater"] < config["fdr"])
    scored["significant"] = nontrivial & (scored["phi_sign"] > 0) & (scored["q_fisher"] < config["fdr"]) & (scored["mh_q"] < config["fdr"]) & (scored["mh_or"] > 1)
    scored["strong"] = scored["lift_adj_lcb"] >= config["minimum_adjusted_lift_lower"]
    components = pd.DataFrame({"strength": scored["is_shrunk"], "stability": scored["retention"], "materiality": scored["excess_baskets"], "balance": scored["all_conf"], "significance": -scored["log10_p_greater"]})
    ranks, scored["composite"] = calculate_composite(components, config["weights"])
    for component in COMPONENTS:
        scored[f"rank_{component}"] = ranks[component]
    return scored


def calculate_ancestor_lift(scored: dict[str, pd.DataFrame], views: dict[str, LevelView], taxonomy: pd.DataFrame, factor: float) -> None:
    """Apply product-to-concept ancestor lift comparison in place.

    Args:
        scored: Scored pair tables by level.
        views: Final-training views.
        taxonomy: Product-to-concept mapping.
        factor: Required product lift relative to concept-pair lift.

    Process:
        Recount comparable concept ancestors, including same-parent concepts.

    Returns:
        None; adds ancestor lift and R-interestingness flags to the tables.
    """
    for table in scored.values():
        table["ancestor_lift"] = np.nan
        table["r_interesting"] = True
    products = scored["L0"]
    if products.empty:
        return
    mapping = taxonomy.set_index("ean_code")["product_concept"]
    first = mapping.reindex(products["item_i"]).to_numpy()
    second = mapping.reindex(products["item_j"]).to_numpy()
    valid = pd.notna(first) & pd.notna(second) & (first != second)
    specs = prune.canonicalize_pair_specs(pd.DataFrame({"lvl_i": "L1", "item_i": first[valid], "lvl_j": "L1", "item_j": second[valid]}))
    if len(specs):
        ancestor = calculate_period_counts(views, specs)["lift"].to_numpy()
        products.loc[valid, "ancestor_lift"] = ancestor
        comparable = valid & products["ancestor_lift"].notna().to_numpy()
        products.loc[comparable, "r_interesting"] = products.loc[comparable, "lift"] >= factor * products.loc[comparable, "ancestor_lift"]


def assign_clearest_levels(scored: dict[str, pd.DataFrame], taxonomy: pd.DataFrame, ancestors: pd.DataFrame) -> None:
    """Attach the most general qualifying non-trivial ancestor to each pair.

    Args:
        scored: Scored pair tables by level.
        taxonomy: Product-to-concept mapping.
        ancestors: Concept-to-modal-category mapping.

    Process:
        Match each eligible pair and its concept and category ancestors against
        the set of strong, significant, stable candidates at the same level.

    Returns:
        None; modifies the scored tables with eligibility and clearest mappings.
    """
    lookup = {}
    for level in ("L0", "L1", "L2"):
        table = scored[level]
        if table.empty:
            table["interesting_eligible"] = pd.Series(dtype=bool)
            lookup[level] = {}
            continue
        table["interesting_eligible"] = table["significant"] & table["strong"] & table["r_interesting"] & (table["stability_status"] != "unstable")
        clear = table[table["interesting_eligible"] & (table["stability_status"] == "stable")]
        lookup[level] = {(str(row.item_i), str(row.item_j)): True for row in clear.itertuples()}
    product_concept = taxonomy.set_index("ean_code")["product_concept"].to_dict()
    modal_category = ancestors.set_index("product_concept")["modal_category"].to_dict()
    for level in ("L0", "L1", "L2"):
        table = scored[level]
        if table.empty:
            for column in ("clearest_level", "clearest_item_i", "clearest_item_j"):
                table[column] = pd.Series(dtype="object")
            continue
        values = []
        for row in table.itertuples():
            first, second = row.item_i, row.item_j
            choices = [(level, first, second)]
            if level == "L0":
                first, second = product_concept.get(first), product_concept.get(second)
                choices.append(("L1", first, second))
            if level in ("L0", "L1"):
                choices.append(("L2", modal_category.get(first), modal_category.get(second)))
            selected = (None, None, None)
            for candidate_level, left, right in reversed(choices):
                if pd.isna(left) or pd.isna(right) or left == right or UNKNOWN_CATEGORY in (left, right):
                    continue
                left, right = sorted((str(left), str(right)))
                if (left, right) in lookup[candidate_level]:
                    selected = (candidate_level, left, right)
                    break
            values.append(selected)
        table[["clearest_level", "clearest_item_i", "clearest_item_j"]] = pd.DataFrame(values, index=table.index)
    scored["cross"]["interesting_eligible"] = False


def build_directed_rules(scored: dict[str, pd.DataFrame], interesting: bool) -> pd.DataFrame:
    """Expand eligible unordered pairs into directional recommendation rules.

    Args:
        scored: Scored pair tables by level.
        interesting: Select interesting rather than purchase-likelihood rules.

    Process:
        Filter pair-level flags and assign directional confidence and score.

    Returns:
        A deterministically sorted table of directed rules and their evidence.
    """
    result = []
    labels = {"L0": "product", "L1": "concept", "L2": "category"}
    for level, pairs in scored.items():
        selected = pairs.loc[(pairs["interesting_eligible"] if interesting else pairs["full_eligible"]).astype(bool)]
        if level == "cross":
            selected = selected.loc[~selected["same_parent"]]
        for reverse in (False, True):
            output = selected.copy()
            first, second = ("j", "i") if reverse else ("i", "j")
            output["antecedent"] = output[f"item_{first}"]
            output["consequent"] = output[f"item_{second}"]
            left, right = ("product", "concept") if level == "cross" else (labels[level], labels[level])
            output["antecedent_type"], output["consequent_type"] = (right, left) if reverse else (left, right)
            output["confidence"] = output["conf_ba" if reverse else "conf_ab"]
            output["score"] = output["composite"] if interesting else output["confidence"]
            if "test_conf_ab" in output:
                direction = "ba" if reverse else "ab"
                output["test_confidence"] = output[f"test_conf_{direction}"]
                output["test_base_rate"] = output[f"test_base_{direction}"]
                output["test_gain"] = output[f"test_gain_{direction}"]
                output["test_gain_low"] = output[f"test_gain_{direction}_boot_lo"]
                output["test_gain_high"] = output[f"test_gain_{direction}_boot_hi"]
            result.append(output)
    return pd.concat(result, ignore_index=True).sort_values(["level", "score", "antecedent", "consequent"], ascending=[True, False, True, True], kind="stable").reset_index(drop=True)


def build_cosine_pairs(views: dict[str, LevelView]) -> pd.DataFrame:
    """Calculate all observed product and concept cosine pairs.

    Args:
        views: Final-training level views.

    Process:
        Compute sparse co-occurrences without rule or distinct-user thresholds.

    Returns:
        Unordered nonzero pairs with counts, type, and exact cosine similarity.
    """
    result = []
    for level in ("L0", "L1"):
        view = views[level]
        pairs = cooccur.count_item_pairs(view.X, 1)
        counts = cooccur.count_item_baskets(view.X)
        result.append(pd.DataFrame({"level": level, "item_i": view.items[pairs["i"]], "item_j": view.items[pairs["j"]], "a": pairs["a"], "count_i": counts[pairs["i"]], "count_j": counts[pairs["j"]], "cosine": pairs["a"] / np.sqrt(counts[pairs["i"]] * counts[pairs["j"]])}))
    return pd.concat(result, ignore_index=True)