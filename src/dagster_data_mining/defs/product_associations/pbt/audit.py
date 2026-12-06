"""Stage 1 audit: pure analysis functions. Each returns small aggregate tables or dicts.

Nothing here returns or persists row-level order data; only aggregates leave
this module.

Functions: profile_table, compare_schema_columns, assess_order_consistency,
summarize_user_concentration, summarize_monthly_orders, count_window_orders,
analyze_sku_ean_mapping, normalize_label, assess_reference_coverage,
dedupe_snapshots_by_ean, _calculate_purity, audit_taxonomy, build_exclusion_flags,
summarize_line_exclusions, summarize_basket_sizes, reconcile_pickup_orders,
analyze_pickup_branch_crosstab, assess_availability, evaluate_stop_conditions.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats.contingency import association

from .windows import build_window_bounds

# --------------------------------------------------------------------------- profiling


def profile_table(df: pd.DataFrame, key_sets: dict[str, list[str]] | None = None) -> dict:
    """Profile a table's schema and data quality.

    Args: df: Input table; key_sets: Optional named key columns.
    Process: Summarize types, nulls, cardinalities, ranges and duplicate keys.
    Returns: Profile dictionary with aggregate schema and duplicate counts.
    """
    rows = []
    for col in df.columns:
        s = df[col]
        info = {"column": col, "dtype": str(s.dtype), "null_rate": float(s.isna().mean()),
                "n_unique": int(s.nunique(dropna=True))}
        if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_numeric_dtype(s):
            info["min"], info["max"] = str(s.min()), str(s.max())
        else:
            info["min"] = info["max"] = ""
        rows.append(info)
    out = {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "schema": pd.DataFrame(rows),
        "full_duplicate_rows": int(df.duplicated().sum()),
        "key_duplicates": {},
    }
    for name, cols in (key_sets or {}).items():
        out["key_duplicates"][name] = int(df.duplicated(cols).sum())
    return out


def compare_schema_columns(df: pd.DataFrame, expected: list[str]) -> dict[str, list[str]]:
    """Compare a table's columns with an expected schema.

    Args: df: Input table; expected: Expected column names.
    Process: Compare the two sets of column names.
    Returns: Sorted missing and extra column names.
    """
    return {"missing": sorted(set(expected) - set(df.columns)),
            "extra": sorted(set(df.columns) - set(expected))}


# --------------------------------------------------------------------------- order structure


def assess_order_consistency(orders: pd.DataFrame) -> dict:
    """Assess consistency of attributes within customer orders.

    Args: orders: Customer order lines.
    Process: Count distinct attributes and line counts per order.
    Returns: Aggregate consistency statistics and distributions.
    """
    g = orders.groupby("order_id", observed=True)
    n_orders = g.ngroups
    rows = []
    for col in ["shop_branch", "pickup_point", "pick_up_date", "order_date", "order_datetime",
                "timeslot", "user_id", "regular_client"]:
        k = g[col].nunique()
        rows.append({"column": col, "orders_with_multiple_values": int((k > 1).sum()),
                     "share": float((k > 1).mean()), "max_distinct_per_order": int(k.max())})
    branches = g["shop_branch"].nunique()
    lines = g.size()
    multi_line = lines > 1
    return {
        "n_orders": n_orders,
        "table": pd.DataFrame(rows),
        "branches_per_order": branches.describe().to_dict(),
        "branches_per_order_dist": branches.clip(upper=10).value_counts().sort_index(),
        "single_branch_orders": int((branches == 1).sum()),
        "multi_branch_share_multi_line_orders": float((branches[multi_line] > 1).mean()),
        "lines_per_order": lines.describe().to_dict(),
        "single_line_orders_share": float((lines == 1).mean()),
        "n_shop_branches": int(orders["shop_branch"].nunique()),
        "n_pickup_points": int(orders["pickup_point"].nunique()),
    }


def summarize_user_concentration(orders: pd.DataFrame) -> dict:
    """Summarize how orders are distributed across users.

    Args: orders: Customer order lines.
    Process: Count orders per user and calculate concentration statistics.
    Returns: User counts, order distribution, Gini and top-user shares.
    """
    per_user = orders.groupby("user_id", observed=True)["order_id"].nunique().sort_values(ascending=False)
    n = len(per_user)
    x = np.sort(per_user.to_numpy(dtype=float))
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))
    total = per_user.sum()
    return {
        "n_users": n,
        "orders_per_user": per_user.describe().to_dict(),
        "gini": gini,
        "top10_share": float(per_user.head(10).sum() / total),
        "top1pct_share": float(per_user.head(max(1, n // 100)).sum() / total),
        "regular_client_line_share": float(orders["regular_client"].mean()),
    }


def summarize_monthly_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """Summarize customer orders by month.

    Args: orders: Customer order lines with order dates.
    Process: Group order lines by calendar month.
    Returns: Monthly distinct orders, lines and users.
    """
    m = orders["order_date"].dt.to_period("M").astype(str)
    return (orders.assign(month=m).groupby("month")
            .agg(orders=("order_id", "nunique"), lines=("sku", "size"), users=("user_id", "nunique"))
            .reset_index())


def count_window_orders(orders: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Count orders and users in configured windows.

    Args: orders: Customer order lines; splits: configured date boundaries.
    Process: Build inclusive windows and aggregate order-date records.
    Returns: Window boundaries and order, line and user counts.
    """
    lo, hi = orders["order_date"].min(), orders["order_date"].max()
    wins = build_window_bounds(splits, lo, hi)
    rows = []
    for name, (a, b) in wins.items():
        w = orders[(orders["order_date"] >= a) & (orders["order_date"] <= b)]
        rows.append({"window": name, "start": a.date(), "end": b.date(),
                     "orders": w["order_id"].nunique(), "lines": len(w), "users": w["user_id"].nunique()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- identifiers


def analyze_sku_ean_mapping(orders: pd.DataFrame) -> dict:
    """Audit relationships between SKU and EAN identifiers.

    Args: orders: Customer order lines with SKU, EAN and product metadata.
    Process: Count mappings, duplicates and identifier characteristics.
    Returns: Aggregate mapping statistics and EAN length distribution.
    """
    s2e = orders.groupby("sku", observed=True)["ean_code"].nunique()
    e2s = orders.groupby("ean_code", observed=True)["sku"].nunique()
    s_multi_ean = s2e > 1
    e_multi_sku = e2s > 1
    # a sku/ean is "many-to-many" only if both directions fail for the same link
    many_to_many = int(orders.loc[orders["sku"].map(s_multi_ean).astype(bool)
                                  & orders["ean_code"].map(e_multi_sku).astype(bool), "sku"].nunique())
    g = orders.groupby("sku", observed=True)
    sku_branch = g["shop_branch"].nunique()
    sku_expiry = g["expiry_day"].nunique()
    names_per_ean = orders.groupby("ean_code", observed=True)["product_name"].nunique()
    dup = orders.duplicated(["order_id", "ean_code"], keep=False)
    dup_orders = orders.loc[dup, "order_id"].nunique()
    ean_len = orders["ean_code"].str.len()
    return {
        "n_skus": len(s2e),
        "n_eans": len(e2s),
        "skus_with_multiple_eans": int(s_multi_ean.sum()),
        "eans_with_multiple_skus": int(e_multi_sku.sum()),
        "eans_with_multiple_skus_share": float(e_multi_sku.mean()),
        "skus_per_ean": e2s.describe().to_dict(),
        "many_to_many_skus": many_to_many,
        "skus_with_multiple_branches": int((sku_branch > 1).sum()),
        "skus_with_multiple_expiry_days": int((sku_expiry > 1).sum()),
        "eans_with_multiple_product_names": int((names_per_ean > 1).sum()),
        "duplicate_order_ean_lines": int(orders.duplicated(["order_id", "ean_code"]).sum()),
        "orders_with_duplicate_ean": int(dup_orders),
        "ean_length_dist": ean_len.value_counts().sort_index(),
        "variable_weight_prefix2_line_share": float(orders["ean_code"].str.startswith("2").mean()),
        "all_zero_ean_lines": int(orders["ean_code"].str.fullmatch("0+").sum()),
    }


# --------------------------------------------------------------------------- taxonomy


def normalize_label(s: pd.Series) -> pd.Series:
    """Normalize taxonomy labels for comparisons.

    Args: s: Series of nullable labels.
    Process: Remove accents, casefold, replace separators and collapse whitespace.
    Returns: Normalized labels aligned with the input.
    """
    def normalize_value(v: str) -> str:
        """Normalize one taxonomy label.

        Args: v: Non-null label.
        Process: Remove accents, normalize case and separators, and trim spaces.
        Returns: Normalized label.
        """
        v = unicodedata.normalize("NFKD", v)
        v = "".join(ch for ch in v if not unicodedata.combining(ch)).casefold()
        v = re.sub(r"[/,]", " ", v)
        return re.sub(r"\s+", " ", v).strip()

    uniq = pd.Series(s.dropna().unique())
    mapping = dict(zip(uniq, uniq.map(normalize_value), strict=True))
    return s.map(mapping)


def assess_reference_coverage(orders: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Audit order coverage by the product reference.

    Args: orders: Customer order lines; ref: Product reference.
    Process: Match EANs and summarize missing and duplicate reference data.
    Returns: Coverage metrics and aggregate missing-EAN examples.
    """
    in_ref = orders["ean_code"].isin(ref["ean_code"])
    missing = orders.loc[~in_ref]
    m = orders.merge(ref[["ean_code", "main_category"]], on="ean_code", how="left")
    return {
        "reference_rows": len(ref),
        "reference_duplicate_eans": int(ref["ean_code"].duplicated().sum()),
        "reference_null_rates": ref.isna().mean().to_dict(),
        "order_eans": int(orders["ean_code"].nunique()),
        "order_eans_missing_from_reference": int(missing["ean_code"].nunique()),
        "lines_missing_from_reference": len(missing),
        "mapped_line_share": float(in_ref.mean()),
        "reference_eans_never_ordered": int((~ref["ean_code"].isin(orders["ean_code"])).sum()),
        "missing_examples": (missing.groupby("ean_code", observed=True)
                             .agg(lines=("sku", "size"), product_name=("product_name", "first"))
                             .reset_index()),
        "lines_with_null_main_category": float(m["main_category"].isna().mean()),
    }


def dedupe_snapshots_by_ean(snap: pd.DataFrame) -> pd.DataFrame:
    """Choose modal snapshot metadata for each EAN.

    Args: snap: Product snapshots already filtered to the applicable cutoff.
    Process: Count names and categories and choose deterministic modal values.
    Returns: One row per EAN with modal snapshot metadata.
    """
    out = None
    for col in ["product_name", "category"]:
        counts = (snap.groupby(["ean_code", col], observed=True).size().rename("n").reset_index()
                  .sort_values(["ean_code", "n", col], ascending=[True, False, True]))
        top = counts.drop_duplicates("ean_code")[["ean_code", col]]
        out = top if out is None else out.merge(top, on="ean_code", how="outer")
    return out


def _calculate_purity(df: pd.DataFrame, fine: str, coarse: str) -> float:
    """Calculate label-mapping purity.

    Args: df: Paired labels; fine: fine-label column; coarse: coarse-label column.
    Process: Count each mapping and sum modal coarse-label counts.
    Returns: Share of rows in each fine label's modal mapping.
    """
    ct = df.groupby([fine, coarse]).size().rename("n").reset_index()
    return float(ct.groupby(fine)["n"].max().sum() / ct["n"].sum())


def audit_taxonomy(orders: pd.DataFrame, ref: pd.DataFrame, snap_dedup: pd.DataFrame) -> dict:
    """Audit taxonomy consistency across references and snapshots.

    Args: orders: Order lines; ref: Product reference; snap_dedup: Snapshot metadata per EAN.
    Process: Normalize labels, compare mappings and quantify category conflicts.
    Returns: Aggregate taxonomy coverage, conflict and agreement statistics.
    """
    ref = ref.copy()
    ref["main_category_norm"] = normalize_label(ref["main_category"])
    line_counts = orders["ean_code"].value_counts().rename("lines")
    ref = ref.merge(line_counts, left_on="ean_code", right_index=True, how="left")
    ref["lines"] = ref["lines"].fillna(0).astype(int)

    cat_dist = (ref.assign(main_category_norm=ref["main_category_norm"].fillna("(missing)"))
                .groupby("main_category_norm")
                .agg(eans=("ean_code", "size"), order_lines=("lines", "sum"),
                     raw_variants=("main_category", "nunique")).reset_index()
                .sort_values("order_lines", ascending=False))
    cat_dist["line_share"] = cat_dist["order_lines"] / cat_dist["order_lines"].sum()

    # Is product_concept a strict child of main_category?
    r = ref.dropna(subset=["main_category"])
    cats_per_concept_raw = r.groupby("product_concept")["main_category"].nunique()
    cats_per_concept = r.groupby("product_concept")["main_category_norm"].nunique()
    modal_share = (r.groupby(["product_concept", "main_category_norm"])["lines"].sum()
                   .groupby("product_concept").agg(lambda x: x.max() / x.sum() if x.sum() else 1.0))
    multi = cats_per_concept[cats_per_concept > 1].index
    concept_lines = r.groupby("product_concept")["lines"].sum()

    ex = (r[r["product_concept"].isin(multi)]
          .groupby(["product_concept", "main_category_norm"], as_index=False)
          .agg(eans=("ean_code", "size"), order_lines=("lines", "sum")))
    ex = ex.sort_values(["product_concept", "order_lines"], ascending=[True, False])
    top_conflicts = (ex.groupby("product_concept").agg(
        categories=("main_category_norm", "nunique"), eans=("eans", "sum"),
        order_lines=("order_lines", "sum"),
        split=("main_category_norm", lambda s: " | ".join(s.head(3))))
        .sort_values("order_lines", ascending=False).head(15).reset_index())

    # Reference vs snapshot category
    snap = snap_dedup.copy()
    snap["snap_category_norm"] = normalize_label(snap["category"])
    both = ref.merge(snap[["ean_code", "snap_category_norm", "category"]], on="ean_code", how="inner")
    both = both.dropna(subset=["main_category_norm", "snap_category_norm"])
    agree = both["main_category_norm"] == both["snap_category_norm"]
    disagreements = (both.loc[~agree].groupby(["main_category_norm", "snap_category_norm"])
                     .agg(eans=("ean_code", "size"), order_lines=("lines", "sum")).reset_index()
                     .sort_values("eans", ascending=False).head(15))
    ref_only = ref[ref["main_category"].isna()].merge(
        snap[["ean_code", "snap_category_norm"]], on="ean_code", how="left")
    return {
        "reference_categories_raw": int(ref["main_category"].nunique()),
        "reference_categories_normalised": int(ref["main_category_norm"].nunique()),
        "snapshot_categories_raw": int(snap["category"].nunique()),
        "snapshot_categories_normalised": int(snap["snap_category_norm"].nunique()),
        "snapshot_dedup_eans": len(snap),
        "category_distribution": cat_dist,
        "concepts_total": int(ref["product_concept"].nunique()),
        "concepts_with_multiple_categories_raw": int((cats_per_concept_raw > 1).sum()),
        "concepts_with_multiple_categories_norm": int((cats_per_concept > 1).sum()),
        "line_share_in_multi_category_concepts": float(
            concept_lines[multi].sum() / concept_lines.sum()),
        "mean_modal_category_share_multi": float(modal_share[multi].mean()),
        "top_concept_conflicts": top_conflicts,
        "ean_main_category_null_share": float(ref["main_category"].isna().mean()),
        "null_main_category_fillable_from_snapshots": float(ref_only["snap_category_norm"].notna().mean())
        if len(ref_only) else 0.0,
        "compared_eans": len(both),
        "category_agreement_share": float(agree.mean()),
        "category_agreement_share_line_weighted": float(
            both.loc[agree, "lines"].sum() / max(both["lines"].sum(), 1)),
        "purity_reference_within_snapshot": _calculate_purity(both, "main_category_norm", "snap_category_norm"),
        "purity_snapshot_within_reference": _calculate_purity(both, "snap_category_norm", "main_category_norm"),
        "disagreements": disagreements,
    }


# --------------------------------------------------------------------------- exclusions


def build_exclusion_flags(orders: pd.DataFrame, cfg_audit: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Per-line exclusion flags and the mask of lines the configured rules drop.

    Shared by the audit (to count) and Stage 2 (to apply), so both use one definition.

    Args: orders: Customer order lines; cfg_audit: exclusion settings.
    Process: Flag invalid prices and expiry dates and combine enabled exclusions.
    Returns: Individual flags and the applied exclusion mask.
    """
    grace = pd.Timedelta(days=int(cfg_audit["ddm_grace_days"]))
    od, ex = orders["order_date"], orders["expiry_day"]
    flags = pd.DataFrame({
        "non_positive_new_price": orders["new_price"] <= 0,
        "expired_dlc": (orders["date_type"] == "DLC") & (od > ex),
        "expired_ddm": (orders["date_type"] == "DDM") & (od > ex + grace),
    })
    applied = pd.Series(False, index=orders.index)
    if cfg_audit["exclude_non_positive_new_price"]:
        applied |= flags["non_positive_new_price"]
    if cfg_audit["exclude_expired_lines"]:
        applied |= flags["expired_dlc"] | flags["expired_ddm"]
    return flags, applied


def summarize_line_exclusions(orders: pd.DataFrame, ref: pd.DataFrame, cfg_audit: dict) -> dict:
    """Summarize configured and diagnostic line exclusions.

    Args: orders: Order lines; ref: Product reference; cfg_audit: exclusion settings.
    Process: Apply exclusion flags and summarize affected orders and labels.
    Returns: Exclusion counts, diagnostics and kept-line mask.
    """
    flags, applied = build_exclusion_flags(orders, cfg_audit)
    info_only = pd.DataFrame({
        "non_positive_old_price": orders["old_price"] <= 0,
        "new_price_ge_old_price": orders["new_price"] >= orders["old_price"],
    })
    m = orders.merge(ref[["ean_code", "product_concept", "main_category"]], on="ean_code", how="left")
    name_hits, concept_hits = {}, {}
    for pat in cfg_audit["non_product_name_patterns"]:
        name_hits[pat] = int(m["product_name"].str.contains(pat, case=False, regex=True, na=False).sum())
    for pat in cfg_audit["non_product_concept_patterns"]:
        concept_hits[pat] = int(m["product_concept"].str.contains(pat, case=False, regex=True, na=False).sum())
    mn = normalize_label(m["main_category"])
    non_food_cats = ["hygiene", "divers", "non alimentaire", "produits d entretien", "entretien et menage",
                     "bebe", "animaux", "hygiene et soins"]

    kept = orders.loc[~applied]
    orders_before = orders["order_id"].nunique()
    orders_after = kept["order_id"].nunique()
    d_before = orders.groupby("order_id", observed=True)["ean_code"].nunique()
    d_after = kept.groupby("order_id", observed=True)["ean_code"].nunique()
    return {
        "flag_counts": pd.concat([flags.sum(), info_only.sum()]).rename("lines").to_frame()
        .assign(share=lambda d: d["lines"] / len(orders),
                applied=lambda d: d.index.isin(
                    [k for k, v in {"non_positive_new_price": cfg_audit["exclude_non_positive_new_price"],
                                    "expired_dlc": cfg_audit["exclude_expired_lines"],
                                    "expired_ddm": cfg_audit["exclude_expired_lines"]}.items() if v])),
        "lines_excluded": int(applied.sum()),
        "lines_excluded_share": float(applied.mean()),
        "orders_before": int(orders_before),
        "orders_emptied": int(orders_before - orders_after),
        "orders_ge2_distinct_before": int((d_before >= 2).sum()),
        "orders_ge2_distinct_after": int((d_after >= 2).sum()),
        "non_product_name_hits": pd.Series(name_hits, name="lines"),
        "non_product_concept_hits": pd.Series(concept_hits, name="lines"),
        "non_food_line_share": float(mn.isin(non_food_cats).mean()),
        "kept_mask": ~applied,
    }


# --------------------------------------------------------------------------- basket sizes


def summarize_basket_sizes(kept: pd.DataFrame, ref: pd.DataFrame, bins: list[int]) -> dict:
    """Summarize distinct basket sizes at each taxonomy level.

    Args: kept: Retained order lines; ref: Product reference; bins: histogram edges.
    Process: Count distinct items per order and aggregate distributions.
    Returns: Summary and histogram tables.
    """
    m = kept.merge(ref[["ean_code", "product_concept", "main_category"]], on="ean_code", how="left")
    m["main_category_norm"] = normalize_label(m["main_category"])
    levels = {"L0 ean_code": "ean_code", "L1 product_concept": "product_concept",
              "L2 main_category": "main_category_norm"}
    sizes = {name: m.groupby("order_id", observed=True)[col].nunique() for name, col in levels.items()}
    edges = list(bins) + [np.inf]
    labels = [f"{a}" if b - a == 1 else (f"{a}-{int(b) - 1}" if np.isfinite(b) else f"{a}+")
              for a, b in zip(edges[:-1], edges[1:], strict=True)]
    summary, hist = [], {}
    for name, s in sizes.items():
        summary.append({"level": name, "orders": len(s), "mean": s.mean(), "median": s.median(),
                        "p90": s.quantile(.9), "p95": s.quantile(.95), "p99": s.quantile(.99), "max": s.max(),
                        "orders_ge2": int((s >= 2).sum()), "share_ge2": float((s >= 2).mean()),
                        "pair_instances": int((s * (s - 1) // 2).sum())})
        hist[name] = pd.cut(s, bins=edges, labels=labels, right=False).value_counts().reindex(labels)
    return {"summary": pd.DataFrame(summary), "histogram": pd.DataFrame(hist).rename_axis("distinct_items")}


# --------------------------------------------------------------------------- pickup reconciliation


def reconcile_pickup_orders(orders: pd.DataFrame, pickup: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Compare customer order lines with pickup aggregates.

    Args: orders: Customer order lines; pickup: Pickup aggregates; ref: Product reference.
    Process: Align overlapping dates and compare quantities, keys and category mix.
    Returns: Reconciliation metrics and aggregate comparison tables.
    """
    lo, hi = orders["order_date"].min(), orders["order_date"].max()
    p_all = pickup
    p = pickup[(pickup["order_date"] >= lo) & (pickup["order_date"] <= hi)]
    p_dedup = p.groupby(["order_date", "pickup_point", "sku"], as_index=False).agg(
        qp=("quantity_ordered", "sum"), lp=("n_orders", "sum"))

    def compare_cells(key: str) -> dict:
        """Compare customer and pickup quantities by date, point and SKU.

        Args: key: Customer date column to compare.
        Process: Aggregate customer quantities and join pickup cells.
        Returns: Cell coverage and quantity agreement metrics.
        """
        c = (orders.groupby([key, "pickup_point", "sku"], observed=True)
             .agg(qc=("quantity", "sum")).reset_index().rename(columns={key: "order_date"}))
        j = c.merge(p_dedup, on=["order_date", "pickup_point", "sku"], how="left")
        found = j["qp"].notna()
        ok = found & (j["qc"] <= j["qp"])
        return {"customer_cells": len(c), "found_in_pickup": float(found.mean()),
                "customer_qty_le_pickup_qty": float(ok.mean()), "exact_match": float((j["qc"] == j["qp"]).mean())}

    by_key = {k: compare_cells(k) for k in ["order_date", "pick_up_date"]}

    def compare_daily(key: str) -> dict:
        """Compare daily customer and pickup quantities.

        Args: key: Customer date column to compare.
        Process: Align daily sums and calculate agreement statistics.
        Returns: Correlation, coverage and ratio metrics.
        """
        a = orders.groupby(key)["quantity"].sum()
        b = p.groupby("order_date")["quantity_ordered"].sum()
        j = pd.concat([a.rename("c"), b.rename("p")], axis=1, sort=True)
        both = j.dropna()
        return {"corr": float(both["c"].corr(both["p"])), "days_customer_only": int(j["p"].isna().sum()),
                "days_pickup_only": int(j["c"].isna().sum()),
                "days_customer_gt_pickup": int((both["c"] > both["p"]).sum()),
                "ratio_median": float((both["c"] / both["p"]).median())}

    daily_by_key = {k: compare_daily(k) for k in ["order_date", "pick_up_date"]}

    pp = pd.concat([
        orders.groupby("pickup_point", observed=True)["quantity"].sum().rename("customer_qty"),
        p.groupby("pickup_point")["quantity_ordered"].sum().rename("pickup_qty"),
        orders.groupby("pickup_point", observed=True)["order_id"].nunique().rename("customer_orders"),
    ], axis=1).fillna(0)
    pp["ratio"] = pp["customer_qty"] / pp["pickup_qty"].replace(0, np.nan)
    pp = pp.reset_index().sort_values("pickup_qty", ascending=False)

    monthly = pd.concat([
        orders.groupby(orders["order_date"].dt.to_period("M").astype(str))["quantity"].sum().rename("customer_qty"),
        p.groupby(p["order_date"].dt.to_period("M").astype(str))["quantity_ordered"].sum().rename("pickup_qty"),
    ], axis=1).fillna(0)
    monthly["ratio"] = monthly["customer_qty"] / monthly["pickup_qty"].replace(0, np.nan)

    # sample representativeness: category mix, quantity-weighted
    refc = ref[["ean_code", "main_category"]].copy()
    refc["cat"] = normalize_label(refc["main_category"]).fillna("(missing)")
    cc = orders.merge(refc, on="ean_code", how="left").groupby("cat")["quantity"].sum()
    pc = p.merge(refc, on="ean_code", how="left").groupby("cat")["quantity_ordered"].sum()
    mix = pd.concat([(cc / cc.sum()).rename("customer_share"), (pc / pc.sum()).rename("pickup_share")],
                    axis=1).fillna(0).sort_values("pickup_share", ascending=False)
    mix["diff_pp"] = (mix["customer_share"] - mix["pickup_share"]) * 100
    pp_share = pp.set_index("pickup_point")
    share_gap = (pp_share["customer_qty"] / pp_share["customer_qty"].sum()
                 - pp_share["pickup_qty"] / pp_share["pickup_qty"].sum()).abs().max()
    return {
        "overlap_window": (lo.date(), hi.date()),
        "pickup_rows_total": len(p_all),
        "pickup_rows_in_window": len(p),
        "pickup_duplicate_keys": int(p.duplicated(["order_date", "pickup_point", "sku"]).sum()),
        "pickup_points_pickup_only": sorted(set(p["pickup_point"]) - set(orders["pickup_point"])),
        "customer_qty": int(orders["quantity"].sum()),
        "pickup_qty": int(p["quantity_ordered"].sum()),
        "qty_ratio": float(orders["quantity"].sum() / p["quantity_ordered"].sum()),
        "customer_lines": len(orders),
        "pickup_order_lines": int(p["n_orders"].sum()),
        "line_ratio": float(len(orders) / p["n_orders"].sum()),
        "sku_overlap_share_of_customer": float(orders["sku"].drop_duplicates().isin(p["sku"]).mean()),
        "cell_compare": pd.DataFrame(by_key).T,
        "daily_compare": pd.DataFrame(daily_by_key).T,
        "by_pickup_point": pp,
        "monthly": monthly.reset_index().rename(columns={"index": "month", "order_date": "month"}),
        "category_mix": mix.reset_index().rename(columns={"cat": "category"}),
        "max_pickup_point_share_gap": float(share_gap),
    }


# --------------------------------------------------------------------------- pickup point x shop branch


def analyze_pickup_branch_crosstab(orders: pd.DataFrame) -> dict:
    """Summarize the relationship between pickup points and branches.

    Args: orders: Customer order lines.
    Process: Cross-tabulate point and branch and calculate association statistics.
    Returns: Cross-tabulation and distribution summaries.
    """
    ct = pd.crosstab(orders["pickup_point"], orders["shop_branch"])
    v = float(association(ct.to_numpy(), method="cramer"))
    per_pp_branches = (ct > 0).sum(axis=1)
    pp_share = ct.div(ct.sum(axis=1), axis=0)
    per_branch_pps = (ct.div(ct.sum(axis=0), axis=1) >= 0.01).sum(axis=0)
    daily = (orders.groupby(["pickup_point", "order_date"], observed=True)["shop_branch"].nunique())
    return {
        "crosstab": ct,
        "cramers_v": v,
        "branches_per_pickup_point": per_pp_branches.describe().to_dict(),
        "top_branch_share_per_pickup_point": pp_share.max(axis=1).describe().to_dict(),
        "pickup_points_per_branch_ge1pct": per_branch_pps.describe().to_dict(),
        "branches_per_pickup_point_day": daily.describe().to_dict(),
    }


# --------------------------------------------------------------------------- Stage 9 feasibility preview


def assess_availability(orders: pd.DataFrame, snap: pd.DataFrame, ddm_grace_days: int = 90) -> dict:
    """Diagnostic only (Stage 9 date-key choice). Not used for mining or ranking.

    Aggregates snapshots to (snapshot_date, shop_branch, ean_code) with the sum of
    start-of-day quantity (no end-of-day fields), then measures how many purchased
    (shop_branch, ean_code, date) triples are marked available under each date key.

    Args: orders: Customer order lines; snap: Historical snapshots; ddm_grace_days: unused compatibility argument.
    Process: Aggregate start-of-day quantities and compare purchases under each date key.
    Returns: Availability coverage diagnostics and best-matching date key.
    """
    avail = (snap.groupby(["snapshot_date", "shop_branch", "ean_code"], observed=True)
             ["quantity_put_on_sale_start_of_day"].sum().rename("start_qty").reset_index())
    snap_branches = set(snap["shop_branch"].unique())
    covered = orders["shop_branch"].isin(snap_branches)
    order_cov = covered.groupby(orders["order_id"], observed=True).agg(["all", "any"])
    any_branch = (avail.loc[avail["start_qty"] > 0].groupby(["snapshot_date", "ean_code"]).size()
                  .rename("n").reset_index())
    res = {}
    for key in ["pick_up_date", "order_date"]:
        t = (orders.loc[covered, ["shop_branch", "ean_code", key]].drop_duplicates()
             .rename(columns={key: "snapshot_date"}))
        j = t.merge(avail, on=["snapshot_date", "shop_branch", "ean_code"], how="left")
        row_exists = j["start_qty"].notna()
        avail_flag = j["start_qty"].fillna(0) > 0
        ta = (orders.loc[covered, ["ean_code", key]].drop_duplicates()
              .rename(columns={key: "snapshot_date"})
              .merge(any_branch, on=["snapshot_date", "ean_code"], how="left"))
        # Union-catalogue test on ALL lines (including branches absent from snapshots).
        lines = orders[["order_id", "ean_code", key]].rename(columns={key: "snapshot_date"}).merge(
            any_branch, on=["snapshot_date", "ean_code"], how="left")
        line_ok = lines["n"].notna()
        res[key] = {"triples": len(j), "row_in_snapshots": float(row_exists.mean()),
                    "marked_available": float(avail_flag.mean()),
                    "marked_unavailable": float(1 - avail_flag.mean()),
                    "row_with_zero_start_qty": float((row_exists & ~avail_flag).mean()),
                    "ean_date_available_any_branch": float(ta["n"].notna().mean()),
                    "lines_ean_date_available_any_branch_all_lines": float(line_ok.mean()),
                    "orders_all_lines_available_any_branch": float(
                        line_ok.groupby(lines["order_id"], observed=True).all().mean())}
    best = max(res, key=lambda k: res[k]["marked_available"])
    cat_any = (any_branch.groupby("snapshot_date").size().describe().to_dict())
    cat_branch = (avail.loc[avail["start_qty"] > 0].groupby(["snapshot_date", "shop_branch"]).size()
                  .describe().to_dict())
    return {
        "snapshot_branches": len(snap_branches),
        "pickup_points_matching_snapshot_branch_names": len(set(orders["pickup_point"].unique()) & snap_branches),
        "order_dates_missing_from_snapshots": len(set(orders["order_date"].unique()) - set(snap["snapshot_date"].unique())),
        "pick_up_dates_missing_from_snapshots": len(set(orders["pick_up_date"].unique()) - set(snap["snapshot_date"].unique())),
        "order_branches": int(orders["shop_branch"].nunique()),
        "order_branches_in_snapshots": int(orders.loc[covered, "shop_branch"].nunique()),
        "line_share_branch_in_snapshots": float(covered.mean()),
        "order_share_all_lines_covered": float(order_cov["all"].mean()),
        "order_share_any_line_covered": float(order_cov["any"].mean()),
        "by_date_key": pd.DataFrame(res).T,
        "best_key": best,
        "in_stock_eans_per_day_any_branch": cat_any,
        "in_stock_eans_per_branch_day": cat_branch,
        "snapshot_key_duplicate_rows": int(snap.duplicated(["snapshot_date", "shop_branch", "ean_code"]).sum()),
        "snapshot_rows": len(snap),
    }


def evaluate_stop_conditions(cfg_audit: dict, consistency: dict, coverage: dict, preview: dict) -> list[dict]:
    """Evaluate configured audit stop conditions.

    Args: cfg_audit: Thresholds; consistency: Order audit; coverage: Reference audit; preview: Availability audit.
    Process: Compare diagnostic shares with configured thresholds.
    Returns: List of conditions, observed values and fired flags.
    """
    t = consistency["table"].set_index("column")
    out = [
        {"condition": "order_id spans >1 shop_branch in more than "
                      f"{cfg_audit['max_multi_branch_order_share']:.0%} of orders",
         "value": float(t.loc["shop_branch", "share"]),
         "fired": bool(t.loc["shop_branch", "share"] > cfg_audit["max_multi_branch_order_share"])},
        {"condition": "order_id spans >1 pick_up_date in more than "
                      f"{cfg_audit['max_multi_date_order_share']:.0%} of orders",
         "value": float(t.loc["pick_up_date", "share"]),
         "fired": bool(t.loc["pick_up_date", "share"] > cfg_audit["max_multi_date_order_share"])},
        {"condition": "fewer than "
                      f"{cfg_audit['min_reference_mapped_line_share']:.0%} of order lines map to product_reference",
         "value": float(coverage["mapped_line_share"]),
         "fired": bool(coverage["mapped_line_share"] < cfg_audit["min_reference_mapped_line_share"])},
        {"condition": "fewer than "
                      f"{cfg_audit['min_available_triple_share']:.0%} of purchased triples marked available "
                      "(best date key; Stage 9 gate, preview)",
         "value": float(preview["by_date_key"].loc[preview["best_key"], "marked_available"]),
         "fired": bool(preview["by_date_key"].loc[preview["best_key"], "marked_available"]
                       < cfg_audit["min_available_triple_share"])},
    ]
    return out
