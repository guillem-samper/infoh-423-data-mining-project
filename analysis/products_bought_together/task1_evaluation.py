"""Evaluate frozen Task 1 pair candidates on a separate test period.

Functions: evaluate_candidates, summarize_evaluation, summarize_levels,
calculate_sensitivity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from task1_mining import COMPONENTS, calculate_log_p_greater, calculate_period_counts
from dagster_data_mining.defs.product_associations.pbt import prune, stats, validate


# -------------------------------------------------------------------------------------- Evaluation


def evaluate_candidates(level: str, candidates: pd.DataFrame, test_views: dict, config: dict, weights: np.ndarray, baskets: pd.DataFrame | None = None) -> pd.DataFrame:
    """Recount frozen candidates and calculate test-only bootstrap evidence.

    Args:
        level: Pair level or cross-level identifier.
        candidates: Final-training pair table with frozen selection flags.
        test_views: Test-period basket matrices.
        config: Inference, bootstrap, and ranking settings.
        weights: Shared user-cluster bootstrap multiplicities.
        baskets: Optional test basket metadata for stratified odds ratios.

    Process:
        Recount every candidate, bootstrap surviving rules, and recompute test
        components while retaining the frozen training stability percentile.

    Returns:
        Candidate rows with test measures, uncertainty, persistence, and scores.
    """
    output = candidates.reset_index(drop=True).copy()
    if output.empty:
        return output
    specs = prune.build_rule_specs(level, output)
    sizes = {name: np.asarray(view.X.sum(axis=1)).ravel() for name, view in test_views.items()}
    measured = calculate_period_counts(test_views, specs)
    measured["lift_ucb"] = prune.calculate_lift_interval(measured["a"], measured["count_i"], measured["count_j"], measured["n"])[1]
    measured = pd.concat([measured, prune.calculate_size_adjusted_pairs(test_views, specs, sizes, config["basket_size_bins"])], axis=1)
    measured = measured.add_prefix("test_")
    output = pd.concat([output, measured], axis=1)
    selected = output["full_eligible"] | output["interesting_eligible"]
    bootstrap_columns = ["lift_boot_lo", "lift_boot_hi", "lift_adj_boot_lo", "lift_adj_boot_hi", "gain_ab_boot_lo", "gain_ab_boot_hi", "gain_ba_boot_lo", "gain_ba_boot_hi"]
    for column in bootstrap_columns:
        output[f"test_{column}"] = np.nan
    if selected.any():
        chosen = np.flatnonzero(selected.to_numpy())
        intervals, _ = validate.bootstrap_specs(test_views, specs.iloc[chosen].reset_index(drop=True), sizes, config["basket_size_bins"], weights, chunk=config["bootstrap_chunk"])
        for column in bootstrap_columns:
            output.loc[chosen, f"test_{column}"] = intervals[column].to_numpy()
    output["test_persistence"] = np.where(output["test_lift_adj_boot_lo"].isna(), "unverified", np.where(output["test_lift_adj_boot_lo"] > 1, "persisted", "not_confirmed"))
    output["test_base_ab"] = output["test_count_j"] / output["test_n"]
    output["test_base_ba"] = output["test_count_i"] / output["test_n"]
    output["test_gain_ab"] = output["test_conf_ab"] - output["test_base_ab"]
    output["test_gain_ba"] = output["test_conf_ba"] - output["test_base_ba"]
    output["test_uplift_ratio"] = output["test_lift"]
    output["test_uplift_ratio_low"] = output["test_lift_boot_lo"]
    output["test_uplift_ratio_high"] = output["test_lift_boot_hi"]
    output["test_p_fisher"] = np.nan
    output["test_p_greater"] = np.nan
    if selected.any():
        chosen = np.flatnonzero(selected.to_numpy())
        probabilities = stats.calculate_fisher_pvalues(output.loc[chosen, "test_a"], output.loc[chosen, "test_b"], output.loc[chosen, "test_c"], output.loc[chosen, "test_d"])
        output.loc[chosen, "test_p_fisher"] = probabilities["p_fisher"].to_numpy()
        output.loc[chosen, "test_p_greater"] = probabilities["p_greater"].to_numpy()
    for column in ("test_mh_or", "test_mh_ci_low", "test_mh_ci_high", "test_mh_p"):
        output[column] = np.nan
    if baskets is not None and selected.any():
        left, right = ("L0", "L1") if level == "cross" else (level, level)
        first = pd.Index(test_views[left].items).get_indexer(output["item_i"])
        second = pd.Index(test_views[right].items).get_indexer(output["item_j"])
        indexes = np.flatnonzero(selected.to_numpy() & (first >= 0) & (second >= 0))
        if len(indexes):
            strata = stats.build_strata_incidence(stats.encode_stratum_codes(baskets, ["pickup_point", "week"]))
            mh = stats.calculate_mantel_haenszel(strata, [(test_views[left].X.tocsc(), first[indexes])], (test_views[right].X.tocsc(), second[indexes]))
            for column in ("mh_or", "mh_ci_low", "mh_ci_high", "mh_p"):
                output.loc[indexes, f"test_{column}"] = mh[column].to_numpy()
    output["test_is_shrunk"] = stats.calculate_shrunk_is(output["test_a"], output["test_count_i"], output["test_count_j"], config["is_lambda"])
    output["test_log10_p_greater"] = calculate_log_p_greater(output["test_a"], output["test_count_i"], output["test_count_j"], test_views["L0"].n_baskets)
    components = pd.DataFrame({"strength": output["test_is_shrunk"], "materiality": output["test_excess_baskets"], "balance": output["test_all_conf"], "significance": -output["test_log10_p_greater"]})
    ranks = components.replace([np.inf, -np.inf], np.nan).rank(method="average", pct=True).fillna(0.0)
    ranks["stability"] = output["rank_stability"]
    output["test_blended_composite"] = sum(ranks[name] * config["weights"][name] for name in COMPONENTS) / sum(config["weights"].values())
    return output


def summarize_evaluation(evaluated: dict[str, pd.DataFrame], top_k: list[int]) -> pd.DataFrame:
    """Summarize lift agreement, persistence, and train-test top-K overlap.

    Args:
        evaluated: Pair tables with frozen training and test columns.
        top_k: Requested top-K values.

    Process:
        Compare same pair populations by full composite and full rule directions
        by confidence, reporting actual denominators for short lists.

    Returns:
        One summary row per level, rule set, and K.
    """
    rows = []
    for level, frame in evaluated.items():
        if frame.empty:
            continue
        for name, mask in (("interesting", frame["interesting_eligible"]), ("full", frame["full_eligible"])):
            selected = frame.loc[mask].copy()
            if selected.empty:
                continue
            valid = np.isfinite(selected["lift"]) & np.isfinite(selected["test_lift"])
            correlation = scipy_stats.spearmanr(selected.loc[valid, "lift"], selected.loc[valid, "test_lift"]).statistic if valid.sum() > 2 else np.nan
            if name == "full":
                training = np.concatenate([selected["conf_ab"], selected["conf_ba"]])
                testing = np.concatenate([selected["test_conf_ab"], selected["test_conf_ba"]])
            else:
                training = selected["composite"].to_numpy()
                testing = selected["test_blended_composite"].to_numpy()
            for count in top_k:
                actual = min(count, len(training))
                rows.append({"level": level, "rule_set": name, "k": count, "actual_k": actual, "population": len(training), "top_k_overlap": validate.calculate_topk_overlap(training, testing, actual), "lift_spearman": correlation, "persisted_pairs": int((selected["test_persistence"] == "persisted").sum()), "unverified_pairs": int((selected["test_persistence"] == "unverified").sum())})
    return pd.DataFrame(rows)


def summarize_levels(scored: dict[str, pd.DataFrame], views: dict) -> pd.DataFrame:
    """Compare taxonomy levels by rule coverage, significance, and redundancy.

    Args:
        scored: Frozen scored candidate pairs.
        views: Final-training matrices.

    Process:
        Measure basket coverage from surviving items and summarize mapped ancestors.

    Returns:
        One row per product, concept, and category level.
    """
    rows = []
    for level in ("L0", "L1", "L2"):
        table = scored[level]
        if table.empty:
            rows.append({"level": level, "candidates": 0, "rules": 0})
            continue
        selected = table[table["interesting_eligible"]]
        fdr_survivors = table[table["significant"]]
        indices = np.unique(np.concatenate([selected["i"].to_numpy(dtype=int), selected["j"].to_numpy(dtype=int)]))
        coverage = float((np.asarray(views[level].X[:, indices].sum(axis=1)).ravel() > 0).mean()) if len(indices) else 0.0
        clear = selected.dropna(subset=["clearest_level"])
        distinct_clear = len(clear.drop_duplicates(["clearest_level", "clearest_item_i", "clearest_item_j"]))
        rows.append({"level": level, "candidates": len(table), "rules": len(selected), "fdr_survival_share": float(table["significant"].mean()), "basket_coverage": coverage, "stability_denominator": len(fdr_survivors), "stable_share": float((fdr_survivors["stability_status"] == "stable").mean()) if len(fdr_survivors) else np.nan, "stability_unverified": int((fdr_survivors["stability_status"] == "unverified").sum()), "distinct_nontrivial_pairs": len(selected), "clear_combinations": distinct_clear, "redundancy_share": 1 - distinct_clear / len(clear) if len(clear) else np.nan})
    return pd.DataFrame(rows)


def calculate_sensitivity(level: str, evaluated: pd.DataFrame, training_views: dict, test_views: dict, config: dict, weights: np.ndarray) -> pd.DataFrame:
    """Summarize sensitivity to basket size, support, and ancestor factor.

    Args:
        level: Product, concept, or category level.
        evaluated: Frozen candidates with test-period measures.
        training_views: Final-training matrices.
        test_views: Test-period matrices.
        config: Baseline thresholds, size bins, and R values.
        weights: Shared user-cluster bootstrap multiplicities.

    Process:
        Recount without single-product baskets and compare stricter support and
        alternative R values using precomputed candidate and ancestor counts.

    Returns:
        Sensitivity rows that never modify the frozen rule list.
    """
    if evaluated.empty:
        return pd.DataFrame()
    rows = []
    base = evaluated["interesting_eligible"].to_numpy(dtype=bool)
    for multiplier in (1, 2, 4):
        mask = base & (evaluated["a"].to_numpy() >= multiplier * config["min_baskets"])
        rows.append({"level": level, "variant": f"support_x{multiplier}", "rules": int(mask.sum()), "median_test_lift": evaluated.loc[mask, "test_lift"].median(), "median_test_adjusted_lift": evaluated.loc[mask, "test_lift_adj"].median(), "confirmed_share": float((evaluated.loc[mask, "test_persistence"] == "persisted").mean()) if mask.any() else np.nan})
    for factor in config["sensitivity_r"]:
        ratio = evaluated["ancestor_lift"]
        passes = ratio.isna() | (evaluated["lift"] >= factor * ratio)
        mask = evaluated["significant"] & evaluated["strong"] & (evaluated["stability_status"] != "unstable") & passes
        rows.append({"level": level, "variant": f"R={factor:g}", "rules": int(mask.sum()), "median_test_lift": evaluated.loc[mask, "test_lift"].median(), "median_test_adjusted_lift": evaluated.loc[mask, "test_lift_adj"].median(), "unverified_pairs": int((evaluated.loc[mask, "test_persistence"] == "unverified").sum())})
    specs = prune.build_rule_specs(level, evaluated.loc[base].reset_index(drop=True))
    if len(specs):
        train_mask = np.asarray(training_views["L0"].X.sum(axis=1)).ravel() >= 2
        test_mask = np.asarray(test_views["L0"].X.sum(axis=1)).ravel() >= 2
        train_restricted = validate.restrict_views(training_views, train_mask)
        test_restricted = validate.restrict_views(test_views, test_mask)
        if train_mask.any() and test_mask.any():
            train_counts = calculate_period_counts(train_restricted, specs)
            test_counts = calculate_period_counts(test_restricted, specs)
            sizes = {name: np.asarray(view.X.sum(axis=1)).ravel() for name, view in test_restricted.items()}
            adjusted = prune.calculate_size_adjusted_pairs(test_restricted, specs, sizes, config["basket_size_bins"])
            intervals, _ = validate.bootstrap_specs(test_restricted, specs, sizes, config["basket_size_bins"], weights, chunk=config["bootstrap_chunk"])
            valid = np.isfinite(train_counts["lift"]) & np.isfinite(test_counts["lift"])
            correlation = scipy_stats.spearmanr(train_counts.loc[valid, "lift"], test_counts.loc[valid, "lift"]).statistic if valid.sum() > 2 else np.nan
            rows.append({"level": level, "variant": "remove_single_product_baskets", "rules": len(specs), "median_test_lift": test_counts["lift"].median(), "median_test_adjusted_lift": adjusted["lift_adj"].median(), "confirmed_share": float((intervals["lift_adj_boot_lo"] > 1).mean()), "unverified_pairs": int(intervals["lift_adj_boot_lo"].isna().sum()), "lift_spearman": correlation})
    return pd.DataFrame(rows)