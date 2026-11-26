"""Shape and persist unified association outputs.

Functions:
    load_product_display_labels(snapshot_path, batch_size, expected_eans=None)
        -> (dict, dict)
    _validate_privacy_safe_columns(frame, table_name) -> None
    encode_items(items) -> str
    resolve_item_label(level, item, labels) -> str | None
    build_tables(rules, windows, mining_reports, context, snapshot_audit, labels,
        label_report, profiles, window_counts, options) -> dict[str, DataFrame]
    write_tables(tables, output_directory) -> dict
"""

from collections import Counter, defaultdict
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from analysis.products_bought_together.temporal import make_rule_id
from analysis.products_bought_together.significance import evaluate_significance
from analysis.products_bought_together.interestingness import build_interesting_rules


# ---------------------------------------------------------------------------
# Persisted schemas and shared report fields
# ---------------------------------------------------------------------------

STR = pa.string()
INT = pa.int64()
FLOAT = pa.float64()
BOOL = pa.bool_()

SCHEMAS = {
    "rules": pa.schema(
        [
            ("rule_id", STR),
            ("taxonomy_level", STR),
            ("itemset_length", INT),
            ("rule_rank", INT),
            ("antecedent", STR),
            ("consequent", STR),
            ("antecedent_labels", STR),
            ("consequent_labels", STR),
            ("transaction_count", INT),
            ("antecedent_count", INT),
            ("consequent_count", INT),
            ("joint_count", INT),
            ("support", FLOAT),
            ("confidence", FLOAT),
            ("lift", FLOAT),
            ("leverage", FLOAT),
            ("conviction", FLOAT),
            ("consequent_coverage", FLOAT),
            ("validation_transaction_count", INT),
            ("validation_support_count_floor", INT),
            ("validation_antecedent_count", INT),
            ("validation_consequent_count", INT),
            ("validation_joint_count", INT),
            ("validation_support", FLOAT),
            ("validation_confidence", FLOAT),
            ("validation_lift", FLOAT),
            ("validation_leverage", FLOAT),
            ("validation_status", STR),
            ("support_change", FLOAT),
            ("confidence_change", FLOAT),
            ("lift_change", FLOAT),
            ("leverage_change", FLOAT),
            ("minimum_joint_count", INT),
            ("minimum_confidence", FLOAT),
            ("minimum_lift", FLOAT),
            ("maximum_itemset_length", INT),
            ("discovery_start", STR),
            ("discovery_end_exclusive", STR),
            ("validation_start", STR),
            ("validation_end_exclusive", STR),
        ]
    ),
    "rule_windows": pa.schema(
        [
            ("rule_id", STR),
            ("taxonomy_level", STR),
            ("itemset_length", INT),
            ("period", STR),
            ("transaction_count", INT),
            ("support_count_floor", INT),
            ("antecedent_count", INT),
            ("consequent_count", INT),
            ("joint_count", INT),
            ("support", FLOAT),
            ("confidence", FLOAT),
            ("lift", FLOAT),
            ("leverage", FLOAT),
            ("validation_status", STR),
            ("absent_constituent_count", INT),
            ("antecedent_cooccurs", BOOL),
            ("consequent_cooccurs", BOOL),
        ]
    ),
    "taxonomy_comparison": pa.schema(
        [
            ("taxonomy_level", STR),
            ("itemset_length", INT),
            ("discovery_baskets", INT),
            ("profile_transactions", INT),
            ("profile_unique_items", INT),
            ("profile_basket_size_mean", FLOAT),
            ("profile_basket_size_p95", FLOAT),
            ("profile_density", FLOAT),
            ("profile_unmapped_item_pairs", INT),
            ("profile_orders_without_mapped_items", INT),
            ("eligible_items", INT),
            ("matrix_presences", INT),
            ("frequent_itemsets", INT),
            ("splits_before_filtering", INT),
            ("passing_rules", INT),
            ("distinct_itemsets_with_passing_rule", INT),
            ("median_discovery_lift", FLOAT),
            ("sensitivity_count_100", INT),
            ("sensitivity_confidence_0_05", INT),
            ("sensitivity_confidence_0_2", INT),
            ("validation_baskets", INT),
            ("meets_thresholds", INT),
            ("below_support_floor", INT),
            ("below_confidence_or_lift", INT),
            ("item_absent", INT),
            ("side_not_cooccurring", INT),
            ("median_validation_lift", FLOAT),
            ("unique_rule_items", INT),
            ("items_without_pooled_snapshot", INT),
            ("mining_runtime_seconds", FLOAT),
            ("available_memory_before_gib", FLOAT),
            ("available_memory_after_gib", FLOAT),
        ]
    ),
    "monthly_summary": pa.schema(
        [
            ("taxonomy_level", STR),
            ("itemset_length", INT),
            ("period", STR),
            ("transaction_count", INT),
            ("frozen_rules", INT),
            ("rules_with_antecedent_present", INT),
            ("rules_with_both_sides_present", INT),
            ("rules_with_joint_occurrence", INT),
            ("median_joint_count", FLOAT),
            ("median_confidence", FLOAT),
            ("median_lift", FLOAT),
        ]
    ),
    "item_snapshot_context": pa.schema(
        [
            ("taxonomy_level", STR),
            ("period", STR),
            ("item", STR),
            ("item_label", STR),
            ("snapshot_days", INT),
            ("in_stock_days", INT),
            ("in_stock_rate", FLOAT),
            ("mean_new_price", FLOAT),
            ("mean_discount_rate", FLOAT),
            ("has_snapshot_context", BOOL),
        ]
    ),
    "snapshot_audit": pa.schema(
        [
            ("period", STR),
            ("snapshot_input_rows", INT),
            ("snapshot_rows_in_window", INT),
            ("valid_snapshot_rows", INT),
            ("distinct_product_days", INT),
            ("unmatched_product_days", INT),
            ("product_reference_rows", INT),
            ("unique_reference_eans", INT),
            ("missing_product_concept_rows", INT),
            ("missing_main_category_before_imputation", INT),
            ("main_categories_imputed_from_unambiguous_snapshots", INT),
            ("missing_main_category_after_imputation", INT),
            ("snapshot_eans_with_conflicting_categories", INT),
        ]
    ),
}

PROFILE_FIELDS = [
    ("transactions", INT),
    ("transactions_vs_phase2_universe", STR),
    ("unmapped_order_item_pairs_excluded", INT),
    ("orders_without_mapped_items", INT),
    ("distinct_basket_item_pairs", INT),
    ("unique_items", INT),
    ("basket_size_min", INT),
    ("basket_size_mean", FLOAT),
    ("basket_size_median", FLOAT),
    ("basket_size_p90", FLOAT),
    ("basket_size_p95", FLOAT),
    ("basket_size_p99", FLOAT),
    ("basket_size_max", INT),
    ("singleton_baskets", INT),
    ("basket_size_pair_occurrences", INT),
    ("item_frequency_min", INT),
    ("item_frequency_p10", FLOAT),
    ("item_frequency_p25", FLOAT),
    ("item_frequency_median", FLOAT),
    ("item_frequency_p90", FLOAT),
    ("item_frequency_p95", FLOAT),
    ("item_frequency_p99", FLOAT),
    ("item_frequency_max", INT),
    ("items_seen_in_at_most_2_baskets", INT),
    ("items_seen_in_at_most_5_baskets", INT),
    ("binary_matrix_density", FLOAT),
    ("binary_matrix_sparsity", FLOAT),
    ("estimated_dense_boolean_matrix_mib", FLOAT),
]
LABEL_REPORT_FIELDS = [
    ("product_label_snapshot_rows_examined_for_labels", INT),
    ("product_label_eans_with_any_nonempty_product_name", INT),
    ("product_label_eans_with_multiple_product_names", INT),
    ("product_label_eans_with_unique_most_common_product_name", INT),
    ("product_label_eans_with_tied_most_common_product_names", INT),
    ("product_label_expected_catalog_eans", INT),
    ("product_label_catalog_eans_without_any_product_name", INT),
]
METADATA_FIELDS = [
    ("minimum_joint_count", INT),
    ("minimum_confidence", FLOAT),
    ("minimum_lift", FLOAT),
    ("maximum_itemset_length", INT),
    ("discovery_start", STR),
    ("discovery_end_exclusive", STR),
    ("validation_start", STR),
    ("validation_end_exclusive", STR),
]
COMPARISON_FIELDS = [
    ("median_discovery_joint_count", FLOAT),
    ("median_discovery_support", FLOAT),
    ("median_discovery_confidence", FLOAT),
    ("median_discovery_leverage", FLOAT),
    ("validation_rules_with_antecedent_present", INT),
    ("validation_rules_with_both_sides_present", INT),
    ("median_validation_confidence_change", FLOAT),
    ("snapshot_items_with_valid_context", INT),
    ("snapshot_item_coverage_rate", FLOAT),
    ("validation_threshold_pass_rate", FLOAT),
    ("validation_side_observation_rate", FLOAT),
]
MONTHLY_CONTEXT_FIELDS = [
    ("antecedent_items_observed", INT),
    ("consequent_items_observed", INT),
    ("median_antecedent_in_stock_rate", FLOAT),
    ("median_consequent_in_stock_rate", FLOAT),
    ("median_antecedent_discount_rate", FLOAT),
    ("median_consequent_discount_rate", FLOAT),
    ("monthly_side_observation_rate", FLOAT),
    ("monthly_joint_occurrence_rate", FLOAT),
]
for name, fields in (
    (
        "taxonomy_comparison",
        PROFILE_FIELDS + COMPARISON_FIELDS + LABEL_REPORT_FIELDS + METADATA_FIELDS,
    ),
    ("monthly_summary", MONTHLY_CONTEXT_FIELDS + METADATA_FIELDS),
    ("snapshot_audit", LABEL_REPORT_FIELDS + METADATA_FIELDS),
):
    schema = SCHEMAS[name]
    existing = set(schema.names)
    SCHEMAS[name] = pa.schema(
        list(schema)
        + [pa.field(key, kind) for key, kind in fields if key not in existing]
    )

SCHEMAS["hypothesis_tests"] = pa.schema(
    [
        ("hypothesis_id", STR),
        ("taxonomy_level", STR),
        ("itemset_length", INT),
        ("side_a", STR),
        ("side_b", STR),
        ("transaction_count", INT),
        ("side_a_count", INT),
        ("side_b_count", INT),
        ("joint_count", INT),
        ("testability", STR),
        ("raw_p_value", FLOAT),
        ("adjusted_p_value", FLOAT),
        ("significant", BOOL),
        ("family_size", INT),
        ("alpha", FLOAT),
        ("test", STR),
        ("correction", STR),
        ("evaluation_scope", STR),
        ("evaluation_start", STR),
        ("evaluation_end_exclusive", STR),
        ("freeze_manifest_sha256", STR),
        ("evaluation_orders_sha256", STR),
        ("untouched_attested", BOOL),
    ]
)
SIGNIFICANCE_FIELDS = [
    ("hypothesis_id", STR),
    ("raw_p_value", FLOAT),
    ("adjusted_p_value", FLOAT),
    ("family_size", INT),
    ("alpha", FLOAT),
    ("test", STR),
    ("correction", STR),
    ("evaluation_scope", STR),
    ("evaluation_start", STR),
    ("evaluation_end_exclusive", STR),
    ("freeze_manifest_sha256", STR),
    ("evaluation_orders_sha256", STR),
    ("untouched_attested", BOOL),
]
SCHEMAS["significant_rules"] = pa.schema(
    list(SCHEMAS["rules"])
    + [pa.field(name, kind) for name, kind in SIGNIFICANCE_FIELDS]
)
SCHEMAS["interesting_rules"] = pa.schema(
    list(SCHEMAS["significant_rules"])
    + [
        pa.field("itemset_group_id", STR),
        pa.field("consequent_baseline", FLOAT),
        pa.field("validation_consequent_baseline", FLOAT),
        pa.field("monthly_evidence", STR),
        pa.field("item_snapshot_evidence", STR),
        pa.field("selection_reason", STR),
        pa.field("review_status", STR),
        pa.field("availability_status", STR),
    ]
)
SCHEMAS["rule_hypotheses"] = pa.schema([("rule_id", STR), ("hypothesis_id", STR)])
OUTPUT_FILE_NAMES = {name: f"pbt_{name}.parquet" for name in SCHEMAS}


# ---------------------------------------------------------------------------
# Display labels and privacy checks
# ---------------------------------------------------------------------------


def load_product_display_labels(
    snapshot_path: Path,
    batch_size: int,
    expected_eans: set[object] | None = None,
) -> tuple[dict[object, str], dict[str, int | None]]:
    """Resolve EAN labels from snapshot names without choosing tied modes.

    Args:
        snapshot_path: Parquet file containing EAN and product-name columns.
        batch_size: Positive number of rows to scan per batch.
        expected_eans: Optional catalog EAN set used in aggregate label reporting.

    Returns:
        A mapping of EANs to unique most-common names and an aggregate audit.
        Tied modes and EANs without a nonempty name have no resolved label.

    Raises:
        FileNotFoundError: If the snapshot file does not exist.
        ValueError: If the batch size or required columns are invalid.
    """
    if batch_size < 1:
        raise ValueError("Snapshot label batch size must be positive.")

    if not snapshot_path.exists():
        raise FileNotFoundError(f"Snapshot input does not exist: {snapshot_path}")

    parquet = pq.ParquetFile(snapshot_path)
    if not {"ean_code", "product_name"}.issubset(parquet.schema_arrow.names):
        raise ValueError("Snapshot input lacks EAN or product-name columns.")

    name_counts: dict[object, Counter[str]] = defaultdict(Counter)
    rows_examined = 0
    for batch in parquet.iter_batches(
        columns=["ean_code", "product_name"], batch_size=batch_size, use_threads=True
    ):
        rows = batch.to_pandas()
        rows_examined += len(rows)
        rows["product_name"] = rows["product_name"].astype("string").str.strip()
        rows = rows.dropna(subset=["ean_code", "product_name"])
        rows = rows.loc[rows["product_name"].ne("")]
        for ean_code, product_name in rows.itertuples(index=False, name=None):
            name_counts[ean_code][str(product_name)] += 1

    labels = {}
    tied_modes = 0
    multiple_names = 0
    for ean_code, counts in name_counts.items():
        multiple_names += len(counts) > 1
        highest_count = max(counts.values())
        modes = [name for name, count in counts.items() if count == highest_count]
        if len(modes) == 1:
            labels[ean_code] = modes[0]
        else:
            tied_modes += 1

    expected_count = len(expected_eans) if expected_eans is not None else None
    named_count = len(name_counts)
    return labels, {
        "snapshot_rows_examined_for_labels": rows_examined,
        "eans_with_any_nonempty_product_name": named_count,
        "eans_with_multiple_product_names": multiple_names,
        "eans_with_unique_most_common_product_name": len(labels),
        "eans_with_tied_most_common_product_names": tied_modes,
        "expected_catalog_eans": expected_count,
        "catalog_eans_without_any_product_name": (
            max(expected_count - named_count, 0) if expected_count is not None else None
        ),
    }


def _validate_privacy_safe_columns(frame: pd.DataFrame, table_name: str) -> None:
    """Reject direct customer or order identifier columns before export.

    Args:
        frame: Candidate output DataFrame.
        table_name: Name used to identify the table in any error.

    Returns:
        None.

    Raises:
        ValueError: If a column matches a forbidden identifier name.
    """
    forbidden_names = {"basket_id", "customer", "customer_id", "order_id", "user_id"}
    forbidden = {
        column
        for column in frame.columns
        if str(column).strip().lower() in forbidden_names
    }
    if forbidden:
        raise ValueError(
            f"Table {table_name!r} contains customer/order keys: {sorted(forbidden)}"
        )


def encode_items(items: tuple[str, ...]) -> str:
    """Encode ordered item names as compact JSON without delimiter collisions.

    Args:
        items: Ordered tuple of item names.

    Returns:
        A JSON string representing the item sequence.
    """
    return json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def resolve_item_label(level: str, item: str, labels: dict) -> str | None:
    """Resolve an EAN display name or retain a non-EAN taxonomy label.

    Args:
        level: Taxonomy level of the item.
        item: Item identifier.
        labels: Mapping of EAN identifiers to resolved display names.

    Returns:
        The display name, original non-EAN item, or None for an unresolved EAN.
    """
    return labels.get(item) if level == "product_ean" else item


# ---------------------------------------------------------------------------
# Rule, validation, comparison and context table assembly
# ---------------------------------------------------------------------------


def build_tables(
    rules: pd.DataFrame,
    windows: pd.DataFrame,
    mining_reports: list[dict],
    context: pd.DataFrame,
    snapshot_audit: pd.DataFrame,
    labels: dict,
    label_report: dict,
    profiles: dict,
    window_counts: dict[str, int],
    options,
) -> dict[str, pd.DataFrame]:
    """Build matching rule, evidence and item-context tables, including empty groups.

    Args:
        rules: Frozen discovery rules with tuple-valued item sides.
        windows: Rule metrics for pooled and monthly validation periods.
        mining_reports: Per-taxonomy mining and sensitivity reports.
        context: Snapshot evidence for each rule item and period.
        snapshot_audit: Monthly snapshot eligibility and mapping audit.
        labels: Resolved EAN display labels.
        label_report: Aggregate label-resolution statistics.
        profiles: Per-taxonomy discovery basket profiles.
        window_counts: Basket counts keyed by validation period.
        options: Configured thresholds, maximum length and period boundaries.

    Returns:
        A mapping of output table names to DataFrames, including empty groups.

    Raises:
        ValueError: If rule or window identities are duplicated or inconsistent.
        AssertionError: If validation or snapshot keys fail to reconcile.
    """
    metadata = {
        "minimum_joint_count": options.minimum_joint_count,
        "minimum_confidence": options.minimum_confidence,
        "minimum_lift": options.minimum_lift,
        "maximum_itemset_length": options.maximum_itemset_length,
        "discovery_start": options.discovery_start.isoformat(),
        "discovery_end_exclusive": options.validation_start.isoformat(),
        "validation_start": options.validation_start.isoformat(),
        "validation_end_exclusive": options.validation_end_exclusive.isoformat(),
    }
    label_fields = {
        f"product_label_{key}": value for key, value in label_report.items()
    }
    prepared = rules.copy()
    prepared["rule_id"] = pd.Series(
        [
            make_rule_id(level, a, b)
            for level, a, b in zip(
                prepared.taxonomy_level, prepared.antecedent, prepared.consequent
            )
        ],
        index=prepared.index,
        dtype="object",
    )
    if prepared["rule_id"].duplicated().any():
        raise ValueError("Duplicate multi-item directional rules.")

    if windows.duplicated(["rule_id", "period"]).any():
        raise ValueError("Duplicate rule-window keys.")

    expected_ids = set(prepared["rule_id"])
    for period in window_counts:
        if set(windows.loc[windows.period.eq(period), "rule_id"]) != expected_ids:
            raise ValueError(f"Frozen rule identities disagree for {period}.")
    # Preserve discovery order for pairs; longer rules use explicit tie-breaks.
    pairs = prepared.loc[prepared.itemset_length.eq(2)]
    longer = prepared.loc[prepared.itemset_length.gt(2)].sort_values(
        [
            "taxonomy_level",
            "itemset_length",
            "leverage",
            "joint_count",
            "lift",
            "confidence",
            "rule_id",
        ],
        ascending=[True, True, False, False, False, False, True],
        kind="stable",
    )
    prepared = pd.concat([pairs, longer], ignore_index=True)
    prepared["rule_rank"] = (
        prepared.groupby(["taxonomy_level", "itemset_length"], sort=False).cumcount()
        + 1
    )
    for side in ("antecedent", "consequent"):
        prepared[f"{side}_labels"] = [
            json.dumps(
                [resolve_item_label(level, item, labels) for item in items],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for level, items in zip(prepared.taxonomy_level, prepared[side])
        ]
        prepared[side] = prepared[side].map(encode_items)
    # Join pooled validation evidence back to each frozen discovery rule.
    pooled = windows.loc[windows.period.eq("validation")].copy()
    validation_columns = [
        "transaction_count",
        "support_count_floor",
        "antecedent_count",
        "consequent_count",
        "joint_count",
        "support",
        "confidence",
        "lift",
        "leverage",
        "validation_status",
    ]
    pooled = pooled[["rule_id"] + validation_columns].rename(
        columns={
            column: f"validation_{column}"
            for column in validation_columns
            if column != "validation_status"
        }
    )
    prepared = prepared.merge(pooled, on="rule_id", how="left", validate="one_to_one")
    for metric in ("support", "confidence", "lift", "leverage"):
        prepared[f"{metric}_change"] = (
            prepared[f"validation_{metric}"] - prepared[metric]
        )

    for name, value in metadata.items():
        prepared[name] = value

    snapshot = context.copy()
    snapshot["item_label"] = [
        resolve_item_label(level, item, labels)
        for level, item in zip(snapshot.taxonomy_level, snapshot.item)
    ]
    # Keep one comparison per taxonomy/length, even when no rules pass.
    comparisons, monthly = [], []
    for report in mining_reports:
        level = report["taxonomy_level"]
        for length in (2, 3, 4):
            discovery = report["by_length"][str(length)]
            current = rules.loc[
                rules.taxonomy_level.eq(level) & rules.itemset_length.eq(length)
            ]
            selected = windows.loc[
                windows.taxonomy_level.eq(level) & windows.itemset_length.eq(length)
            ]
            validation = selected.loc[selected.period.eq("validation")]
            if len(validation) != len(current):
                raise AssertionError("Validation rule counts do not match discovery.")

            constituent_items = {
                item
                for rule in current.itertuples()
                for item in rule.antecedent + rule.consequent
            }
            observed = snapshot.loc[
                snapshot.taxonomy_level.eq(level)
                & snapshot.period.eq("validation")
                & snapshot.item.isin(constituent_items)
            ]
            if len(observed) != len(constituent_items):
                raise AssertionError("Snapshot context is missing rule-item keys.")

            sensitivity = discovery["sensitivity"]
            profile = profiles[level]
            comparison = {
                "taxonomy_level": level,
                "itemset_length": length,
                "discovery_baskets": report["discovery_baskets"],
                "profile_transactions": profile["transactions"],
                "profile_unique_items": profile["unique_items"],
                "profile_basket_size_mean": profile["basket_size_mean"],
                "profile_basket_size_p95": profile["basket_size_p95"],
                "profile_density": profile["binary_matrix_density"],
                "profile_unmapped_item_pairs": profile[
                    "unmapped_order_item_pairs_excluded"
                ],
                "profile_orders_without_mapped_items": profile[
                    "orders_without_mapped_items"
                ],
                "eligible_items": report["eligible_items"],
                "matrix_presences": report["matrix_presences"],
                "frequent_itemsets": discovery["frequent_itemsets"],
                "splits_before_filtering": discovery["splits_before_filtering"],
                "passing_rules": discovery["rules_after_filtering"],
                "distinct_itemsets_with_passing_rule": discovery[
                    "distinct_itemsets_with_passing_rule"
                ],
                "median_discovery_lift": discovery["median_lift"],
                "sensitivity_count_100": sensitivity[
                    f"count_100_confidence_{options.minimum_confidence:g}"
                ],
                "sensitivity_confidence_0_05": sensitivity[
                    f"count_{options.minimum_joint_count}_confidence_0.05"
                ],
                "sensitivity_confidence_0_2": sensitivity[
                    f"count_{options.minimum_joint_count}_confidence_0.2"
                ],
                "validation_baskets": window_counts["validation"],
                "median_validation_lift": validation["lift"].median(),
                "unique_rule_items": len(constituent_items),
                "items_without_pooled_snapshot": int(
                    (~observed.has_snapshot_context).sum()
                ),
                "mining_runtime_seconds": report["runtime_seconds"],
                "available_memory_before_gib": report["available_memory_before_gib"],
                "available_memory_after_gib": report["available_memory_after_gib"],
                "median_discovery_joint_count": current["joint_count"].median(),
                "median_discovery_support": current["support"].median(),
                "median_discovery_confidence": current["confidence"].median(),
                "median_discovery_leverage": current["leverage"].median(),
                "validation_rules_with_antecedent_present": int(
                    validation.confidence.notna().sum()
                ),
                "validation_rules_with_both_sides_present": int(
                    validation.lift.notna().sum()
                ),
                "snapshot_items_with_valid_context": int(
                    observed.has_snapshot_context.sum()
                ),
                "snapshot_item_coverage_rate": (
                    float(observed.has_snapshot_context.mean())
                    if len(observed)
                    else None
                ),
                "validation_threshold_pass_rate": (
                    int(validation.validation_status.eq("meets_thresholds").sum())
                    / len(current)
                    if len(current)
                    else None
                ),
                "validation_side_observation_rate": (
                    int(validation.lift.notna().sum()) / len(current)
                    if len(current)
                    else None
                ),
                **{name: profile[name] for name, _ in PROFILE_FIELDS},
                **label_fields,
                **metadata,
            }
            discovery_confidence = {
                make_rule_id(level, row.antecedent, row.consequent): row.confidence
                for row in current.itertuples()
            }
            changes = [
                row.confidence - discovery_confidence[row.rule_id]
                for row in validation.itertuples()
            ]
            comparison["median_validation_confidence_change"] = pd.Series(
                changes, dtype="float64"
            ).median()
            for status in (
                "meets_thresholds",
                "below_support_floor",
                "below_confidence_or_lift",
                "item_absent",
                "side_not_cooccurring",
            ):
                comparison[status] = int(
                    validation["validation_status"].eq(status).sum()
                )

            comparisons.append(comparison)
            for period, count in window_counts.items():
                if period == "validation":
                    continue

                frame = selected.loc[selected.period.eq(period)]
                month = {
                    "taxonomy_level": level,
                    "itemset_length": length,
                    "period": period,
                    "transaction_count": count,
                    "frozen_rules": len(frame),
                    "rules_with_antecedent_present": int(
                        frame.confidence.notna().sum()
                    ),
                    "rules_with_both_sides_present": int(frame.lift.notna().sum()),
                    "rules_with_joint_occurrence": int(frame.joint_count.gt(0).sum()),
                    "median_joint_count": frame.joint_count.median(),
                    "median_confidence": frame.confidence.median(),
                    "median_lift": frame.lift.median(),
                    "monthly_side_observation_rate": (
                        int(frame.lift.notna().sum()) / len(frame)
                        if len(frame)
                        else None
                    ),
                    "monthly_joint_occurrence_rate": (
                        int(frame.joint_count.gt(0).sum()) / len(frame)
                        if len(frame)
                        else None
                    ),
                    **metadata,
                }
                # Side-level monthly context is defined only for singleton
                # pair-rule sides, not multi-item antecedents or consequents.
                if length == 2:
                    month_context = snapshot.loc[
                        snapshot.taxonomy_level.eq(level) & snapshot.period.eq(period)
                    ].set_index("item")
                    for role in ("antecedent", "consequent"):
                        role_items = [
                            getattr(row, role)[0] for row in current.itertuples()
                        ]
                        role_context = month_context.reindex(role_items)
                        month[f"{role}_items_observed"] = int(
                            role_context["snapshot_days"].fillna(0).gt(0).sum()
                        )
                        month[f"median_{role}_in_stock_rate"] = role_context[
                            "in_stock_rate"
                        ].median()
                        month[f"median_{role}_discount_rate"] = role_context[
                            "mean_discount_rate"
                        ].median()
                else:
                    for name, _ in MONTHLY_CONTEXT_FIELDS[:6]:
                        month[name] = None

                monthly.append(month)

    audit = snapshot_audit.copy()
    for name, value in {**label_fields, **metadata}.items():
        audit[name] = value

    tables = {
        "rules": prepared,
        "rule_windows": windows,
        "taxonomy_comparison": pd.DataFrame(
            comparisons, columns=SCHEMAS["taxonomy_comparison"].names
        ),
        "monthly_summary": pd.DataFrame(
            monthly, columns=SCHEMAS["monthly_summary"].names
        ),
        "item_snapshot_context": snapshot,
        "snapshot_audit": audit,
    }
    tests, links = evaluate_significance(
        rules,
        windows,
        options.significance_alpha,
        "exploratory",
        options.validation_start.isoformat(),
        options.validation_end_exclusive.isoformat(),
    )
    tables.update(build_significance_tables(prepared, tests, links))
    tables["interesting_rules"] = build_interesting_rules(
        tables["significant_rules"],
        windows,
        snapshot,
        [period for period in window_counts if period != "validation"],
    )
    return tables


def build_significance_tables(
    prepared_rules: pd.DataFrame, tests: pd.DataFrame, links: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Build full-family audit tables and filter significant rule directions.

    Args:
        prepared_rules: Fully shaped rule table with one row per direction.
        tests: One result row for each unique partition hypothesis.
        links: Mapping from every directional rule to its hypothesis.

    Returns:
        The full hypothesis audit, rule mapping and significant-rule tables.

    Raises:
        pandas.errors.MergeError: If join cardinality violates the declared keys.
    """
    evidence = links.merge(
        tests, on="hypothesis_id", how="left", validate="many_to_one"
    )
    selected_columns = ["rule_id"] + [name for name, _ in SIGNIFICANCE_FIELDS]
    selected = evidence.loc[evidence.significant.eq(True), selected_columns]
    filtered = prepared_rules.merge(
        selected, on="rule_id", how="inner", validate="one_to_one"
    )
    return {
        "hypothesis_tests": tests,
        "rule_hypotheses": links,
        "significant_rules": filtered,
    }


# ---------------------------------------------------------------------------
# Typed, privacy-checked Parquet persistence
# ---------------------------------------------------------------------------


def write_tables(tables: dict[str, pd.DataFrame], output_directory: Path) -> dict:
    """Validate all tables, write typed Parquet, and verify schemas and row counts.

    Args:
        tables: Complete mapping from output table names to DataFrames.
        output_directory: Directory in which to write the configured filenames.

    Returns:
        A mapping from output table names to their persisted paths.

    Raises:
        ValueError: If the table set, columns or privacy checks are invalid.
        AssertionError: If a persisted schema or row count differs on readback.
        OSError: If a filesystem operation fails.
    """
    if set(tables) != set(SCHEMAS):
        raise ValueError("Association output table set is incomplete.")

    return write_table_subset(tables, output_directory)


def write_table_subset(
    tables: dict[str, pd.DataFrame], output_directory: Path
) -> dict[str, Path]:
    """Write a subset of known, typed and privacy-checked tables.

    Args:
        tables: Named DataFrames whose schemas are registered in ``SCHEMAS``.
        output_directory: Directory in which to write configured filenames.

    Returns:
        A mapping from each written table name to its persisted path.

    Raises:
        ValueError: If table names, required columns or privacy checks are invalid.
        AssertionError: If a Parquet schema or row count differs on readback.
        OSError: If a filesystem operation fails.
    """
    if not set(tables).issubset(SCHEMAS):
        raise ValueError("Unknown association output table.")

    encoded = {}
    for name, frame in tables.items():
        schema = SCHEMAS[name]
        _validate_privacy_safe_columns(frame, name)
        missing = set(schema.names).difference(frame.columns)
        if missing:
            raise ValueError(f"Output {name} lacks required columns: {sorted(missing)}")

        encoded[name] = pa.Table.from_pandas(
            frame[schema.names], schema=schema, preserve_index=False, safe=True
        ).replace_schema_metadata(None)
    # Convert every table first so schema or privacy errors cannot leave a
    # partially written set of outputs.
    output_directory.mkdir(parents=True, exist_ok=True)
    output = {}
    for name, table in encoded.items():
        path = output_directory / OUTPUT_FILE_NAMES[name]
        pq.write_table(table, path)
        persisted = pq.read_table(path)
        if persisted.schema != SCHEMAS[name] or persisted.num_rows != table.num_rows:
            raise AssertionError(f"Parquet round-trip failed for {name}.")

        output[name] = path

    return output
