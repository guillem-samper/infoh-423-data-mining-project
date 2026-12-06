"""Evaluate Task 2 recommenders with matched queries and user-cluster uncertainty.

Class: NeighbourIndex.
Functions: assign_popularity_bands, build_evaluation_queries,
build_historical_stock, build_neighbours, rank_query, tune_cosine,
rank_evaluation_queries, calculate_cluster_draws, summarize_rankings,
evaluate_pipeline.
"""

from __future__ import annotations

from itertools import islice

import numpy as np
import pandas as pd
from scipy import sparse


# -------------------------------------------------------------------------------------- Evaluation inputs


def assign_popularity_bands(catalogue: pd.DataFrame, item_type: str) -> dict[str, str]:
    """Assign training-seen items to head, torso and tail.

    Args:
        catalogue: Training catalogue with binary basket frequencies.
        item_type: Product or concept level.

    Process:
        Sort by descending frequency and catalogue identifier, and classify
        using the cumulative share after each item is included.

    Returns:
        Mapping of training identifiers to their popularity bands.
    """
    items = catalogue.loc[catalogue["item_type"].eq(item_type) & (catalogue["frequency"] > 0)].sort_values(["frequency", "item"], ascending=[False, True], kind="stable")
    cumulative = items["frequency"].cumsum() / items["frequency"].sum()
    bands = np.select([cumulative <= 0.5, cumulative <= 0.8], ["head", "torso"], default="tail")
    return dict(zip(items["item"], bands, strict=True))


def build_evaluation_queries(items: pd.DataFrame, baskets: pd.DataFrame, item_type: str, bands: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """Create exhaustive leave-one-out queries at one taxonomy level.

    Args:
        items: Evaluation order-item records, enriched with concept labels.
        baskets: Evaluation basket metadata with user and order date.
        item_type: Product or concept level.
        bands: Training popularity bands for this level.

    Process:
        Deduplicate each order at the selected level, exclude orders with fewer
        than two known items, and hide every item once.

    Returns:
        Query rows and counts of orders and missing taxonomy records.
    """
    column = {"product": "ean_code", "concept": "product_concept"}[item_type]
    records = items[["order_id", column]].dropna().drop_duplicates()
    grouped = records.groupby("order_id", sort=True)[column].agg(lambda values: tuple(sorted(values)))
    orders = baskets[["order_id", "user_id", "order_date"]].merge(grouped.rename("items"), left_on="order_id", right_index=True, how="left", validate="one_to_one")
    eligible = orders["items"].map(lambda value: isinstance(value, tuple) and len(value) >= 2)
    result = []
    for order in orders.loc[eligible].itertuples(index=False):
        for position, hidden in enumerate(order.items):
            result.append({"order_id": order.order_id, "user_id": order.user_id, "order_date": order.order_date, "inputs": order.items[:position] + order.items[position + 1:], "hidden": hidden, "band": bands.get(hidden, "unseen")})
    counts = {"orders_in_window": len(orders), "eligible_orders": int(eligible.sum()), "excluded_fewer_than_two_items": int((~eligible).sum()), "queries": len(result), "missing_item_records": int(items[column].isna().sum())}
    return pd.DataFrame(result, columns=["order_id", "user_id", "order_date", "inputs", "hidden", "band"]), counts


def build_historical_stock(snapshots: pd.DataFrame, taxonomy: pd.DataFrame, start: str, end: str) -> tuple[dict, dict, set, set]:
    """Create day-level historical availability proxies and window denominators.

    Args:
        snapshots: Raw snapshot lots, including start quantities and branches.
        taxonomy: Cutoff-specific EAN-to-concept mapping.
        start: Inclusive evaluation start.
        end: Inclusive evaluation end.

    Process:
        Sum start quantities per date, branch and EAN, then union positive
        branch quantities by day and map available products to concepts.

    Returns:
        Product and concept sets by date, and their respective window unions.
    """
    columns = ["snapshot_date", "shop_branch", "ean_code", "quantity_put_on_sale_start_of_day"]
    stock = snapshots[columns].copy()
    stock["snapshot_date"] = pd.to_datetime(stock["snapshot_date"]).dt.normalize()
    stock = stock.loc[stock["snapshot_date"].between(pd.Timestamp(start), pd.Timestamp(end))]
    stock = stock.dropna(subset=["snapshot_date", "shop_branch", "ean_code"])
    stock["quantity_put_on_sale_start_of_day"] = pd.to_numeric(stock["quantity_put_on_sale_start_of_day"], errors="coerce")
    stock = stock.dropna(subset=["quantity_put_on_sale_start_of_day"])
    dates = stock["snapshot_date"].unique()
    stock = stock.groupby(["snapshot_date", "shop_branch", "ean_code"], observed=True)["quantity_put_on_sale_start_of_day"].sum(min_count=1).reset_index()
    stock = stock.loc[stock["quantity_put_on_sale_start_of_day"] > 0]
    product_days = {pd.Timestamp(date): set() for date in dates}
    for date, group in stock.groupby("snapshot_date", sort=False):
        product_days[pd.Timestamp(date)] = set(group["ean_code"])
    mapping = taxonomy.set_index("ean_code")["product_concept"].dropna().to_dict()
    concept_days = {date: {mapping[item] for item in products if item in mapping} for date, products in product_days.items()}
    return product_days, concept_days, set().union(*product_days.values()), set().union(*concept_days.values())


# -------------------------------------------------------------------------------------- Candidate ranking


class NeighbourIndex:
    """Store directed neighbours in contiguous arrays indexed by antecedent."""

    def __init__(self, antecedents: np.ndarray, consequents: np.ndarray, scores: np.ndarray, counts: np.ndarray):
        """Construct sorted neighbour arrays and per-antecedent offsets.

        Args:
            antecedents: Source identifiers for each directed pair.
            consequents: Target identifiers for each directed pair.
            scores: Directional confidence or symmetric cosine scores.
            counts: Shared-basket counts for the pairs.

        Process:
            Factorize sources, group rows and record each contiguous range.

        Returns:
            None.
        """
        codes, labels = pd.factorize(antecedents, sort=False)
        ordering = np.argsort(codes, kind="stable")
        grouped = codes[ordering]
        starts = np.r_[0, np.flatnonzero(np.diff(grouped)) + 1] if len(grouped) else np.array([], dtype=int)
        ends = np.r_[starts[1:], len(grouped)] if len(grouped) else np.array([], dtype=int)
        self.bounds = {labels[grouped[start]]: (int(start), int(end)) for start, end in zip(starts, ends, strict=True)}
        self.consequents = consequents[ordering]
        self.scores = scores[ordering]
        self.counts = counts[ordering]

    def get(self, antecedent: str, default=()):
        """Retrieve directed neighbours for one source identifier.

        Args:
            antecedent: Explicit input item.
            default: Value returned for an absent source.

        Process:
            Locate the source's contiguous array range.

        Returns:
            Iterator of target, score and shared-count triples, or default.
        """
        if antecedent not in self.bounds:
            return default
        start, end = self.bounds[antecedent]
        return zip(self.consequents[start:end], self.scores[start:end], self.counts[start:end], strict=True)


def build_neighbours(rules: pd.DataFrame, item_type: str, cosine: bool = False) -> NeighbourIndex:
    """Build compact same-level neighbours for offline evaluation.

    Args:
        rules: Directed Task 1 rules or unordered Task 1 cosine pairs.
        item_type: Product or concept level.
        cosine: Whether the input contains unordered cosine pairs.

    Process:
        Retain same-level evidence and index each antecedent; cosine pairs are
        added in both directions together with their co-occurrence counts.

    Returns:
        Compact index of consequent, score and shared-basket count triples.
    """
    if cosine:
        level = {"product": "L0", "concept": "L1"}[item_type]
        rows = rules.loc[rules["level"].eq(level), ["item_i", "item_j", "cosine", "a"]]
        left, right = rows["item_i"].to_numpy(), rows["item_j"].to_numpy()
        scores, counts = rows["cosine"].to_numpy(dtype=float), rows["a"].to_numpy(dtype=int)
        return NeighbourIndex(np.concatenate([left, right]), np.concatenate([right, left]), np.tile(scores, 2), np.tile(counts, 2))
    else:
        rows = rules.loc[rules["antecedent_type"].eq(item_type) & rules["consequent_type"].eq(item_type), ["antecedent", "consequent", "score", "a"]]
        rows = rows.dropna(subset=["antecedent", "consequent", "score", "a"])
        return NeighbourIndex(rows["antecedent"].to_numpy(), rows["consequent"].to_numpy(), rows["score"].to_numpy(dtype=float), rows["a"].to_numpy(dtype=int))


def rank_query(inputs: tuple, neighbours: dict | NeighbourIndex, candidates: set, popularity: list, frequencies: dict, limit: int, min_cooccurrence: int = 1, backfill: bool = True) -> tuple[list, int]:
    """Rank a query by maximum neighbour score and append popularity.

    Args:
        inputs: Visible same-level items, including any unseen identifiers.
        neighbours: Antecedent-to-consequent score and count mapping.
        candidates: Identical allowed candidate set for all models.
        popularity: Training items sorted by frequency and catalogue order.
        frequencies: Training frequency lookup for deterministic ties.
        limit: Maximum output size.
        min_cooccurrence: Minimum pair count for cosine.
        backfill: Whether to append popularity after scored candidates.

    Process:
        Exclude inputs, maximize qualifying scores, rank deterministically, then
        append eligible popular items without changing the scored prefix.

    Returns:
        Ranked list and number of scored items before popularity backfill.
    """
    excluded = set(inputs)
    scores = {}
    for item in inputs:
        for candidate, score, count in neighbours.get(item, ()):
            if count >= min_cooccurrence and candidate in candidates and candidate not in excluded:
                scores[candidate] = max(score, scores.get(candidate, -np.inf))
    ranked = sorted(scores, key=lambda item: (-scores[item], -frequencies[item], item))[:limit]
    scored_count = len(ranked)
    taken = excluded | set(ranked)
    for item in popularity if backfill else ():
        if len(ranked) >= limit:
            break
        if item in candidates and item not in taken:
            ranked.append(item)
            taken.add(item)
    return ranked, scored_count


def tune_cosine(queries: pd.DataFrame, catalogue: pd.DataFrame, item_type: str, neighbours: dict | NeighbourIndex, thresholds: list[int], headline_k: int) -> tuple[int, pd.DataFrame]:
    """Select a cosine co-occurrence threshold on validation queries only.

    Args:
        queries: Exhaustive validation queries at one level.
        catalogue: Tuning-training catalogue.
        item_type: Product or concept level.
        neighbours: Tuning-training cosine neighbours.
        thresholds: Candidate minimum shared-basket counts.
        headline_k: Ranking cutoff used for selection.

    Process:
        Measure unfiltered, no-backfill hit rate averaged within each order;
        select the smallest threshold among tied validation scores.

    Returns:
        Chosen threshold and a complete validation tuning table.
    """
    if queries.empty or not thresholds or any(value < 1 for value in thresholds):
        raise ValueError("Cosine tuning requires validation queries and positive thresholds")
    selected = catalogue.loc[catalogue["item_type"].eq(item_type) & (catalogue["frequency"] > 0)].sort_values(["frequency", "item"], ascending=[False, True], kind="stable")
    frequencies = selected.set_index("item")["frequency"].to_dict()
    candidates = set(frequencies)
    popularity = selected["item"].tolist()
    rows = []
    for threshold in sorted(set(thresholds)):
        hits = []
        for query in queries.itertuples(index=False):
            ranked, _ = rank_query(query.inputs, neighbours, candidates, popularity, frequencies, headline_k, threshold, False)
            hits.append(int(query.hidden in ranked))
        score = pd.DataFrame({"order_id": queries["order_id"].to_numpy(), "hit": hits}).groupby("order_id")["hit"].mean().mean()
        rows.append({"item_type": item_type, "min_cooccurrence": threshold, "validation_order_hit_at_k": float(score), "k": headline_k})
    tuning = pd.DataFrame(rows).sort_values(["validation_order_hit_at_k", "min_cooccurrence"], ascending=[False, True], kind="stable").reset_index(drop=True)
    tuning["selected"] = False
    tuning.loc[0, "selected"] = True
    return int(tuning.loc[0, "min_cooccurrence"]), tuning


def rank_evaluation_queries(queries: pd.DataFrame, catalogue: pd.DataFrame, item_type: str, rule_neighbours: dict | NeighbourIndex, cosine_neighbours: dict | NeighbourIndex, min_cooccurrence: int, max_k: int, stock_days: dict | None, seed: int) -> tuple[pd.DataFrame, dict]:
    """Rank all models on the same leave-one-out queries and candidate sets.

    Args:
        queries: Evaluation leave-one-out queries.
        catalogue: Final-training catalogue.
        item_type: Product or concept level.
        rule_neighbours: Same-level full-rule index.
        cosine_neighbours: Same-level cosine index.
        min_cooccurrence: Validation-selected cosine count threshold.
        max_k: Largest requested output cutoff.
        stock_days: Historical stock sets by day, or None for unfiltered runs.
        seed: Random baseline seed.

    Process:
        Skip missing stock dates only in the stock regime; exclude inputs from
        all models and produce scored prefixes with matched popularity fill.

    Returns:
        Per-query model lists and stock-coverage counts.
    """
    selected = catalogue.loc[catalogue["item_type"].eq(item_type) & (catalogue["frequency"] > 0)].sort_values(["frequency", "item"], ascending=[False, True], kind="stable")
    frequencies = selected.set_index("item")["frequency"].to_dict()
    popularity = selected["item"].tolist()
    universe = set(popularity)
    allowed_days = None if stock_days is None else {date: universe & items for date, items in stock_days.items()}
    candidate_lists = {} if allowed_days is None else {date: sorted(items) for date, items in allowed_days.items()}
    all_candidates = sorted(universe)
    generator = np.random.default_rng(seed)
    result = []
    excluded_dates = 0
    for query in queries.itertuples(index=False):
        date = pd.Timestamp(query.order_date).normalize()
        if allowed_days is not None and date not in allowed_days:
            excluded_dates += 1
            continue
        candidates = universe if allowed_days is None else allowed_days[date]
        candidate_list = all_candidates if allowed_days is None else candidate_lists[date]
        rule, rule_count = rank_query(query.inputs, rule_neighbours, candidates, popularity, frequencies, max_k)
        cosine, cosine_count = rank_query(query.inputs, cosine_neighbours, candidates, popularity, frequencies, max_k, min_cooccurrence)
        blocked = set(query.inputs)
        popular = list(islice((item for item in popularity if item in candidates and item not in blocked), max_k))
        eligible_count = len(candidates) - len(candidates & blocked)
        random_items = []
        chosen = set(blocked)
        while len(random_items) < min(max_k, eligible_count):
            item = candidate_list[int(generator.integers(len(candidate_list)))]
            if item not in chosen:
                random_items.append(item)
                chosen.add(item)
        result.append({"order_id": query.order_id, "user_id": query.user_id, "hidden": query.hidden, "band": query.band, "rule": rule, "rule_count": rule_count, "cosine": cosine, "cosine_count": cosine_count, "random": random_items, "popularity": popular})
    counts = {"input_queries": len(queries), "evaluated_queries": len(result), "missing_snapshot_queries": excluded_dates}
    return pd.DataFrame(result, columns=["order_id", "user_id", "hidden", "band", "rule", "rule_count", "cosine", "cosine_count", "random", "popularity"]), counts


# -------------------------------------------------------------------------------------- Clustered summaries


def calculate_cluster_draws(orders: pd.DataFrame, users: pd.Index, weights: np.ndarray) -> dict:
    """Calculate order-weighted and user-weighted estimates with shared draws.

    Args:
        orders: Per-order values with user_id and value columns.
        users: Fixed user index shared by all models.
        weights: Bootstrap multiplicities, one row per user sample.

    Process:
        Sum order values and counts by user; recompute each averaging scheme
        for every bootstrap sample while retaining all sampled users' orders.

    Returns:
        Point estimates and bootstrap draw arrays by averaging scheme.
    """
    grouped = orders.groupby("user_id")["value"].agg(["sum", "count"]).reindex(users, fill_value=0)
    sums = grouped["sum"].to_numpy(dtype=float)
    counts = grouped["count"].to_numpy(dtype=float)
    present = counts > 0
    user_means = np.divide(sums, counts, out=np.zeros_like(sums), where=present)
    output = {}
    for label, numerator, denominator in (("order", sums, counts), ("user", user_means, present.astype(float))):
        total = denominator.sum()
        point = float(numerator.sum() / total) if total else np.nan
        sample_denominator = weights @ denominator
        draws = np.divide(weights @ numerator, sample_denominator, out=np.full(len(weights), np.nan), where=sample_denominator > 0)
        output[label] = (point, draws)
    return output


def summarize_rankings(results: pd.DataFrame, item_type: str, regime: str, cutoffs: list[int], stock_denominator: set, sold_denominator: set, resamples: int, seed: int) -> dict[str, pd.DataFrame]:
    """Summarize matched recommendations and paired user-cluster intervals.

    Args:
        results: Per-query ranked lists from the same model comparison.
        item_type: Product or concept level.
        regime: Unfiltered or historical-stock label.
        cutoffs: Requested top-k values.
        stock_denominator: All items in stock at least once in the window.
        sold_denominator: All items sold at least once in the window.
        resamples: Number of user-cluster bootstrap replicates.
        seed: Random seed shared across model comparisons.

    Process:
        Average hidden-item hits within orders, summarize both averaging levels,
        compute paired differences and query and catalogue coverage using the
        same user multiplicities. Keep coverage denominator sets fixed.

    Returns:
        Data frames for metrics, differences, query coverage and item coverage.
    """
    if results.empty:
        raise ValueError(f"No eligible {item_type} queries in {regime} regime")
    users = pd.Index(sorted(results["user_id"].unique()))
    user_codes = users.get_indexer(results["user_id"])
    generator = np.random.default_rng(seed)
    weights = generator.multinomial(len(users), np.full(len(users), 1 / len(users)), size=resamples).astype(float)
    models = ("rule", "cosine", "random", "popularity")
    comparisons = (("rule", "cosine"), ("rule", "random"), ("rule", "popularity"), ("cosine", "random"), ("cosine", "popularity"), ("popularity", "random"))
    metric_rows, difference_rows, query_rows, coverage_rows = [], [], [], []
    common = {"item_type": item_type, "regime": regime}
    for cutoff in cutoffs:
        for backfill in (False, True):
            lists = {}
            for model in models:
                lists[model] = [values[:min(cutoff, count) if not backfill and model in {"rule", "cosine"} else cutoff] for values, count in zip(results[model], results[f"{model}_count"] if model in {"rule", "cosine"} else [cutoff] * len(results), strict=True)]
            for band in ("all", "head", "torso", "tail", "unseen"):
                selected = np.ones(len(results), dtype=bool) if band == "all" else results["band"].eq(band).to_numpy()
                if not selected.any():
                    continue
                summaries = {}
                for model in models:
                    hits = np.fromiter((hidden in shown for hidden, shown in zip(results["hidden"], lists[model], strict=True)), dtype=float, count=len(results))
                    query_values = results.loc[selected, ["order_id", "user_id"]].copy()
                    query_values["value"] = hits[selected]
                    orders = query_values.groupby(["order_id", "user_id"], as_index=False, sort=False)["value"].mean()
                    summaries[model] = calculate_cluster_draws(orders, users, weights)
                    for averaging, (point, draws) in summaries[model].items():
                        for metric, scale in (("hit_rate", 1.0), ("precision", 1 / cutoff), ("recall", 1.0)):
                            low, high = np.nanquantile(draws * scale, [0.025, 0.975]) if np.isfinite(draws).any() else (np.nan, np.nan)
                            metric_rows.append({**common, "k": cutoff, "backfill": backfill, "band": band, "model": model, "averaging": averaging, "metric": metric, "value": point * scale, "ci_low": low, "ci_high": high, "queries": int(selected.sum()), "orders": len(orders)})
                for left, right in comparisons:
                    for averaging in ("order", "user"):
                        left_point, left_draws = summaries[left][averaging]
                        right_point, right_draws = summaries[right][averaging]
                        for metric, scale in (("hit_rate", 1.0), ("precision", 1 / cutoff), ("recall", 1.0)):
                            draws = (left_draws - right_draws) * scale
                            low, high = np.nanquantile(draws, [0.025, 0.975]) if np.isfinite(draws).any() else (np.nan, np.nan)
                            difference_rows.append({**common, "k": cutoff, "backfill": backfill, "band": band, "model": left, "baseline": right, "averaging": averaging, "metric": metric, "difference": (left_point - right_point) * scale, "ci_low": low, "ci_high": high})
            for label, threshold in (("at_least_one", 1), ("fills_k", cutoff)):
                values = results["rule_count"].to_numpy() >= threshold
                numerators = np.bincount(user_codes, weights=values, minlength=len(users))
                counts = np.bincount(user_codes, minlength=len(users))
                denominator = weights @ counts
                draws = np.divide(weights @ numerators, denominator, out=np.full(resamples, np.nan), where=denominator > 0)
                low, high = np.nanquantile(draws, [0.025, 0.975])
                query_rows.append({**common, "k": cutoff, "measure": label, "value": float(values.mean()), "ci_low": low, "ci_high": high, "queries": len(results)})
            for denominator_name, denominator_set in (("in_stock", stock_denominator), ("sold", sold_denominator)):
                denominator_items = sorted(denominator_set)
                item_index = {item: position for position, item in enumerate(denominator_items)}
                coverage_draws = {}
                for model in models:
                    entries = {(int(user), item_index[item]) for user, shown in zip(user_codes, lists[model], strict=True) for item in shown if item in item_index}
                    if entries:
                        coordinates = np.asarray(list(entries), dtype=int)
                        matrix = sparse.csr_matrix((np.ones(len(coordinates)), (coordinates[:, 0], coordinates[:, 1])), shape=(len(users), len(denominator_items)))
                        point = float(matrix.getnnz(axis=0).astype(bool).sum() / len(denominator_items))
                        draws = np.concatenate([np.count_nonzero(weights[start:start + 32] @ matrix, axis=1) / len(denominator_items) for start in range(0, resamples, 32)])
                    else:
                        point = 0.0 if denominator_items else np.nan
                        draws = np.full(resamples, point)
                    low, high = np.nanquantile(draws, [0.025, 0.975]) if np.isfinite(draws).any() else (np.nan, np.nan)
                    coverage_rows.append({**common, "k": cutoff, "backfill": backfill, "model": model, "denominator": denominator_name, "denominator_size": len(denominator_items), "value": point, "ci_low": low, "ci_high": high})
                    coverage_draws[model] = (point, draws)
                for left, right in comparisons:
                    left_point, left_draws = coverage_draws[left]
                    right_point, right_draws = coverage_draws[right]
                    draws = left_draws - right_draws
                    low, high = np.nanquantile(draws, [0.025, 0.975]) if np.isfinite(draws).any() else (np.nan, np.nan)
                    difference_rows.append({**common, "k": cutoff, "backfill": backfill, "band": "all", "model": left, "baseline": right, "averaging": "catalogue", "metric": f"coverage_{denominator_name}", "difference": left_point - right_point, "ci_low": low, "ci_high": high})
    return {"evaluation_metrics": pd.DataFrame(metric_rows), "evaluation_differences": pd.DataFrame(difference_rows), "evaluation_query_coverage": pd.DataFrame(query_rows).drop_duplicates(), "evaluation_item_coverage": pd.DataFrame(coverage_rows)}


# -------------------------------------------------------------------------------------- Evaluation orchestration


def evaluate_pipeline(orders: pd.DataFrame, reference: pd.DataFrame, snapshots: pd.DataFrame, rule_run, manifest: dict, catalogue: pd.DataFrame, taxonomy: pd.DataFrame, ancestors: pd.DataFrame, training_items: pd.DataFrame, settings: dict) -> tuple[dict, dict]:
    """Tune cosine on validation and evaluate frozen indexes on test.

    Args:
        orders: Clean customer order lines.
        reference: Raw product reference.
        snapshots: Raw product snapshots.
        rule_run: Selected complete Task 1 run directory.
        manifest: Selected Task 1 provenance and windows.
        catalogue: Final-training catalogue.
        taxonomy: Final-training taxonomy.
        ancestors: Final-training concept ancestors.
        training_items: Final-training order-item presences.
        settings: Evaluation cutoffs, cosine grid, resamples and seed.

    Process:
        Rebuild a tuning-cutoff catalogue and cosine index, select thresholds on
        validation only, then evaluate the selected final artifacts on test in
        unfiltered and historical-stock regimes with shared model comparisons.

    Returns:
        Aggregate parquet tables and a provenance and limitations dictionary.
    """
    from task1 import build_basket_tables, build_taxonomy
    from task1_mining import build_cosine_pairs
    from run_task1 import build_period_views, check_available_memory
    from dagster import build_asset_context
    from dagster_data_mining.defs.data_quality.data_quality import clean_product_reference

    cutoffs = sorted(set(settings["cutoffs"]))
    thresholds = sorted(set(settings["cosine_min_cooccurrence"]))
    if not cutoffs or any(value < 1 for value in cutoffs) or settings["headline_k"] not in cutoffs or not thresholds or any(value < 1 for value in thresholds) or settings["bootstrap_resamples"] < 20:
        raise ValueError("Invalid evaluation cutoffs, thresholds, headline k or bootstrap count")
    check_available_memory(settings["minimum_available_gib"])
    windows = manifest["configuration"]["windows"]
    snapshot_dates = pd.to_datetime(snapshots["snapshot_date"]).dt.normalize()
    tuning_reference = clean_product_reference(build_asset_context(), reference, snapshots.loc[snapshot_dates <= pd.Timestamp(windows["tuning_end"])]).value["data"]
    tuning_taxonomy, tuning_ancestors = build_taxonomy(tuning_reference)
    tuning_views, _, tuning_items = build_period_views(orders, tuning_taxonomy, tuning_ancestors, windows["tuning_start"], windows["tuning_end"])
    tuning_orders = orders.loc[orders["order_date"].between(pd.Timestamp(windows["tuning_start"]), pd.Timestamp(windows["tuning_end"]))]
    names = tuning_orders.sort_values(["order_date", "order_id"]).drop_duplicates("ean_code", keep="last").set_index("ean_code")["product_name"]
    from task2 import build_catalogue

    tuning_catalogue = build_catalogue(tuning_items, tuning_taxonomy, tuning_ancestors, names)
    validation_orders = orders.loc[orders["order_date"].between(pd.Timestamp(windows["validation_start"]), pd.Timestamp(windows["validation_end"]))]
    validation_items, validation_baskets = build_basket_tables(validation_orders, tuning_taxonomy)
    tuning_cosine = build_cosine_pairs(tuning_views)
    choices, tuning_tables, tuning_counts = {}, [], {}
    for item_type in ("product", "concept"):
        bands = assign_popularity_bands(tuning_catalogue, item_type)
        queries, tuning_counts[item_type] = build_evaluation_queries(validation_items, validation_baskets, item_type, bands)
        neighbours = build_neighbours(tuning_cosine, item_type, cosine=True)
        choices[item_type], tuning = tune_cosine(queries, tuning_catalogue, item_type, neighbours, thresholds, settings["headline_k"])
        tuning_tables.append(tuning)
        del neighbours
    del tuning_views, tuning_cosine, tuning_items, tuning_reference, validation_items, validation_baskets
    check_available_memory(settings["minimum_available_gib"])
    test_orders = orders.loc[orders["order_date"].between(pd.Timestamp(windows["test_start"]), pd.Timestamp(windows["test_end"]))]
    test_items, test_baskets = build_basket_tables(test_orders, taxonomy)
    product_days, concept_days, product_stock, concept_stock = build_historical_stock(snapshots, taxonomy, windows["test_start"], windows["test_end"])
    stock_data = {"product": (product_days, product_stock), "concept": (concept_days, concept_stock)}
    sold = {"product": set(test_items["ean_code"].dropna()), "concept": set(test_items["product_concept"].dropna())}
    full_rules = pd.read_parquet(rule_run / "full_rules.parquet")
    output = {"cosine_tuning": [pd.concat(tuning_tables, ignore_index=True)]}
    counts = []
    for item_type, level in (("product", "L0"), ("concept", "L1")):
        queries, query_counts = build_evaluation_queries(test_items, test_baskets, item_type, assign_popularity_bands(catalogue, item_type))
        rule_neighbours = build_neighbours(full_rules, item_type)
        cosine_pairs = pd.read_parquet(rule_run / "item_cosine.parquet", filters=[("level", "=", level)])
        cosine_neighbours = build_neighbours(cosine_pairs, item_type, cosine=True)
        del cosine_pairs
        for regime, days in (("unfiltered", None), ("historical_stock", stock_data[item_type][0])):
            ranked, rank_counts = rank_evaluation_queries(queries, catalogue, item_type, rule_neighbours, cosine_neighbours, choices[item_type], max(cutoffs), days, settings["seed"])
            counts.append({"item_type": item_type, "regime": regime, **query_counts, **rank_counts})
            if ranked.empty:
                continue
            summaries = summarize_rankings(ranked, item_type, regime, cutoffs, stock_data[item_type][1], sold[item_type], settings["bootstrap_resamples"], settings["seed"])
            for name, table in summaries.items():
                output.setdefault(name, []).append(table)
        del cosine_neighbours, rule_neighbours
    output["evaluation_counts"] = [pd.DataFrame(counts)]
    details = {"operation": "evaluate", "evaluation_settings": settings, "cosine_thresholds": choices, "validation_counts": tuning_counts, "tuning_decision": "Unfiltered validation order-averaged hit rate at headline k without backfill; ties select the smallest count threshold separately per level.", "candidate_decision": "Training-seen catalogue; unseen hidden items are retained as misses. Historical stock candidates intersect that catalogue.", "stock_decision": "Historical start-of-day quantity summed by date, branch and EAN; union of positive branch quantities on order date. Missing snapshot dates are excluded from stock-filtered queries.", "coverage_decision": "Stock and sold window denominator sets are fixed during user-cluster bootstrap; query metrics average hidden-item queries within orders before order or user averaging.", "limitations": ["Historical stock is not a live stock feed and may not match what an individual customer saw.", "The 2026 test period was previously analyzed and is not an untouched holdout.", "Static taxonomy as-of provenance is unverified.", "Cross-level rule impact is not evaluated by same-level leave-one-out queries."]}
    return {name: pd.concat(frames, ignore_index=True) for name, frames in output.items()}, details