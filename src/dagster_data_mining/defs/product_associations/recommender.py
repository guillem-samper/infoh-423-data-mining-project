"""Generate product and concept recommendations from frozen rule-mining artifacts.

Functions: build_catalogue, build_cosine_rules, build_rule_index, recommend_items,
recommend_all.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# -------------------------------------------------------------------------------------- Catalogue


def build_catalogue(items: pd.DataFrame, taxonomy: pd.DataFrame, ancestors: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    """Build the training catalogue and binary basket popularity.

    Args:
        items: Training order-item presences with EAN and concept.
        taxonomy: Cutoff-specific EAN taxonomy.
        ancestors: Concept-to-modal-category mapping.
        names: Training-only product names indexed by EAN.

    Process:
        Count distinct order presences at each level and attach display metadata.

    Returns:
        One row per known typed item in deterministic catalogue order; items
        not sold in training have zero frequency.
    """
    products = items.drop_duplicates(["order_id", "ean_code"]).groupby("ean_code", sort=True).size().rename("frequency").reset_index()
    products = products.merge(taxonomy[["ean_code", "product_concept"]], on="ean_code", how="outer", validate="one_to_one")
    products["frequency"] = products["frequency"].fillna(0).astype(int)
    products["name"] = products["ean_code"].map(names).fillna(products["ean_code"])
    products = products.rename(columns={"ean_code": "item", "product_concept": "parent"})
    products["item_type"] = "product"
    concepts = items.dropna(subset=["product_concept"]).drop_duplicates(["order_id", "product_concept"]).groupby("product_concept", sort=True).size().rename("frequency").reset_index()
    concepts = concepts.merge(ancestors[["product_concept", "modal_category"]], on="product_concept", how="outer", validate="one_to_one")
    concepts["frequency"] = concepts["frequency"].fillna(0).astype(int)
    concepts["name"] = concepts["product_concept"]
    concepts = concepts.rename(columns={"product_concept": "item", "modal_category": "parent"})
    concepts["item_type"] = "concept"
    return pd.concat([products, concepts], ignore_index=True)[["item_type", "item", "name", "parent", "frequency"]].sort_values(["item_type", "item"], kind="stable").reset_index(drop=True)


def build_cosine_rules(pairs: pd.DataFrame, min_cooccurrence: int = 1) -> pd.DataFrame:
    """Turn unordered cosine pairs into a directed same-level index.

    Args:
        pairs: Rule-mining cosine table containing levels, items, counts and cosine.
        min_cooccurrence: Minimum shared training baskets.

    Process:
        Filter pair counts, expand both directions and identify score type.

    Returns:
        Directed cosine neighbours with their original pair evidence.
    """
    if min_cooccurrence < 1:
        raise ValueError("min_cooccurrence must be positive")
    pairs = pairs.loc[pairs["level"].isin(["L0", "L1"]) & (pairs["a"] >= min_cooccurrence)]
    result = []
    for left, right in (("item_i", "item_j"), ("item_j", "item_i")):
        frame = pairs.copy()
        frame["antecedent"] = frame[left]
        frame["consequent"] = frame[right]
        frame["antecedent_type"] = frame["level"].map({"L0": "product", "L1": "concept"})
        frame["consequent_type"] = frame["antecedent_type"]
        frame["score"] = frame["cosine"]
        result.append(frame)
    return pd.concat(result, ignore_index=True)


def build_rule_index(rules: pd.DataFrame) -> dict:
    """Index directed evidence by typed antecedent for repeated requests.

    Args:
        rules: Directed rule or cosine table.

    Process:
        Group the rows by antecedent type and identifier.

    Returns:
        Mapping from typed antecedents to matching evidence rows.
    """
    return {key: group for key, group in rules.groupby(["antecedent_type", "antecedent"], sort=False, observed=True)}


# -------------------------------------------------------------------------------------- Recommendations


def recommend_items(inputs: list[tuple[str, str]], rules: pd.DataFrame | dict, catalogue: pd.DataFrame, output_type: str, source: str, backfill: bool = True, backfill_target: int = 10, candidates: set[str] | None = None) -> pd.DataFrame:
    """Rank all matching consequents and optionally append popularity backfill.

    Args:
        inputs: Explicit (item type, identifier) pairs.
        rules: Directed rules, cosine neighbours, or a typed antecedent index.
        catalogue: Known typed items and training frequencies.
        output_type: Product or concept output.
        source: Rule, interesting, or cosine score label.
        backfill: Whether to append popularity when too few scored items exist.
        backfill_target: Minimum list length to try to fill.
        candidates: Optional allowed identifiers for historical evaluation.

    Process:
        Validate inputs, match typed antecedents, exclude typed inputs, keep the
        maximum scoring rule per consequent and append eligible popular items.

    Returns:
        All scored rows plus any backfill, with rank, evidence and metadata.
    """
    if output_type not in {"product", "concept"} or backfill_target < 1:
        raise ValueError("Invalid output type or backfill target")
    valid = set(zip(catalogue["item_type"], catalogue["item"], strict=True))
    selected = set(inputs)
    if not selected or not selected.issubset(valid):
        raise ValueError("Inputs must contain valid training catalogue items")
    if isinstance(rules, dict):
        frames = [rules[key] for key in sorted(selected) if key in rules]
        matched = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["antecedent_type", "antecedent", "consequent_type", "consequent", "score"])
    else:
        matched = rules.loc[[pair in selected for pair in zip(rules["antecedent_type"], rules["antecedent"], strict=True)]].copy()
    matched = matched.loc[matched["consequent_type"].eq(output_type)].copy()
    excluded = {item for kind, item in selected if kind == output_type}
    allowed = catalogue.loc[catalogue["item_type"].eq(output_type) & (catalogue["frequency"] > 0) & ~catalogue["item"].isin(excluded)].copy()
    selected_products = {item for kind, item in selected if kind == "product"}
    selected_concepts = {item for kind, item in selected if kind == "concept"}
    if output_type == "product":
        allowed = allowed.loc[~allowed["parent"].isin(selected_concepts)]
    else:
        product_parents = catalogue.loc[catalogue["item_type"].eq("product") & catalogue["item"].isin(selected_products), "parent"].dropna()
        allowed = allowed.loc[~allowed["item"].isin(product_parents)]
    if candidates is not None:
        allowed = allowed.loc[allowed["item"].isin(candidates)]
    matched["score"] = pd.to_numeric(matched["score"], errors="coerce").astype(float)
    matched = matched.loc[matched["consequent"].isin(allowed["item"]) & np.isfinite(matched["score"])].copy()
    matched = matched.sort_values(["score", "antecedent_type", "antecedent", "consequent"], ascending=[False, True, True, True], kind="stable").drop_duplicates("consequent")
    matched = matched.merge(allowed, left_on="consequent", right_on="item", how="left", validate="one_to_one")
    matched = matched.sort_values(["score", "frequency", "item"], ascending=[False, False, True], kind="stable")
    matched["source"] = source
    matched["score_type"] = {"rule": "confidence", "interesting": "interestingness", "cosine": "cosine"}[source]
    matched["stock_verified"] = False
    if backfill and source != "interesting" and len(matched) < backfill_target:
        fill = allowed.loc[~allowed["item"].isin(matched["item"])].sort_values(["frequency", "item"], ascending=[False, True], kind="stable").head(backfill_target - len(matched)).copy()
        fill["consequent"] = fill["item"]
        fill["consequent_type"] = output_type
        fill["source"] = "backfill"
        fill["score_type"] = "popularity"
        fill["score"] = np.nan
        fill["stock_verified"] = False
        matched = pd.concat([matched, fill], ignore_index=True)
    matched = matched.reset_index(drop=True)
    matched.insert(0, "rank", np.arange(1, len(matched) + 1))
    return matched


def recommend_all(inputs: list[tuple[str, str]], full_rules: pd.DataFrame, interesting_rules: pd.DataFrame, cosine_rules: pd.DataFrame, catalogue: pd.DataFrame, backfill: bool = True, backfill_target: int = 10) -> dict[str, pd.DataFrame]:
    """Produce six independent ranked recommendation lists.

    Args:
        inputs: Explicit typed catalogue items.
        full_rules: Frozen directed purchase-likelihood rules.
        interesting_rules: Frozen directed interestingness rules.
        cosine_rules: Directed cosine neighbours.
        catalogue: Training-seen typed items and frequencies.
        backfill: Whether to fill purchase-likelihood and cosine lists.
        backfill_target: Minimum list length to try to fill.

    Process:
        Apply each index independently to products and concepts.

    Returns:
        Six named data frames containing complete ranked lists.
    """
    return {f"{source}_{kind}": recommend_items(inputs, rules, catalogue, kind, source, backfill, backfill_target) for source, rules in (("rule", full_rules), ("interesting", interesting_rules), ("cosine", cosine_rules)) for kind in ("product", "concept")}