"""Generate unified association outputs from configured raw inputs.

Functions:
    run_pipeline(configuration=None) -> dict
"""

import pandas as pd

from analysis.products_bought_together.baskets import (
    build_order_baskets,
    clean_customer_order_lines,
    load_snapshot_category_pairs,
    validate_order_key_metadata,
)
from analysis.products_bought_together.mining import mine_level
from analysis.products_bought_together.outputs import (
    build_tables,
    load_product_display_labels,
    write_tables,
)
from analysis.products_bought_together.temporal import (
    collect_item_snapshot_context,
    evaluate_rule_windows,
    make_windows,
)
from analysis.products_bought_together.profiling import (
    build_taxonomy_baskets,
    summarize_taxonomy_profile,
)
from src.dagster_data_mining.load_config import Settings, settings


# ---------------------------------------------------------------------------
# Input contract and pipeline orchestration
# ---------------------------------------------------------------------------

ORDER_INPUT_COLUMNS = [
    "order_id",
    "user_id",
    "order_datetime",
    "pick_up_date",
    "pickup_point",
    "timeslot",
    "ean_code",
    "quantity",
    "old_price",
    "new_price",
    "date_type",
    "expiry_date",
]
TAXONOMY_LEVELS = {
    "product_ean": "ean_code",
    "product_concept": "product_concept",
    "main_category": "main_category",
}


def run_pipeline(configuration: Settings | None = None) -> dict:
    """Run discovery, frozen temporal checks and privacy-safe exports.

    Args:
        configuration: Settings with raw input paths, output path and analysis
            options; defaults to the application's configured settings.

    Returns:
        An aggregate report of cleaning, basket counts, mining and output rows.

    Raises:
        ValueError: If basket IDs, periods or source data violate requirements.
        AssertionError: If window counts or computed denominators do not reconcile.
        OSError: If an input or output operation fails.
    """
    config = configuration or settings
    paths, options = config.paths, config.products_bought_together
    raw = pd.read_parquet(paths.customer_path, columns=ORDER_INPUT_COLUMNS)
    key_report = validate_order_key_metadata(raw)
    if key_report["raw_rows_with_missing_order_id"] or any(
        key_report["inconsistent_order_counts_by_field"].values()
    ):
        raise ValueError("Configured order IDs do not identify consistent baskets.")

    clean, cleaning_report = clean_customer_order_lines(raw)
    reference = pd.read_parquet(
        paths.product_reference_path,
        columns=["ean_code", "product_concept", "main_category"],
    )
    categories = load_snapshot_category_pairs(
        paths.snapshot_path, options.snapshot_category_batch_size
    )
    metadata, items, basket_report = build_order_baskets(clean, reference, categories)
    # The configured half-open discovery and validation periods must cover
    # every eligible basket, including baskets without mapped taxonomy items.
    discovery_start = pd.Timestamp(options.discovery_start)
    validation_start = pd.Timestamp(options.validation_start)
    validation_end = pd.Timestamp(options.validation_end_exclusive)
    discovery = metadata.loc[
        metadata.order_date.ge(discovery_start)
        & metadata.order_date.lt(validation_start)
    ]
    validation = metadata.loc[
        metadata.order_date.ge(validation_start)
        & metadata.order_date.lt(validation_end)
    ]
    if (
        discovery.empty
        or validation.empty
        or len(discovery) + len(validation) != len(metadata)
    ):
        raise ValueError(
            "Discovery and validation must be nonempty and cover all baskets."
        )

    windows = make_windows(validation_start, validation_end)
    window_counts = {
        period: int((metadata.order_date.ge(start) & metadata.order_date.lt(end)).sum())
        for period, (start, end) in windows.items()
    }
    if sum(
        count for period, count in window_counts.items() if period != "validation"
    ) != len(validation):
        raise AssertionError("Monthly baskets do not reconcile to pooled validation.")

    if any(count == 0 for count in window_counts.values()):
        raise ValueError("Each validation window must contain baskets.")

    # Freeze discovery rules before evaluating later windows and context.
    frames, reports, profiles = [], [], {}
    discovery_items = items.loc[items.order_id.isin(discovery.order_id)]
    for level, column in TAXONOMY_LEVELS.items():
        profile, _, _ = build_taxonomy_baskets(discovery_items, column)
        profiles[level] = summarize_taxonomy_profile(level, profile, len(discovery))
        rules, report = mine_level(
            level,
            column,
            items,
            discovery,
            options.minimum_joint_count,
            options.minimum_confidence,
            options.minimum_lift,
            options.maximum_itemset_length,
        )
        frames.append(rules)
        reports.append(report)

    rules = pd.concat(frames, ignore_index=True)
    temporal = evaluate_rule_windows(
        rules,
        items,
        metadata,
        TAXONOMY_LEVELS,
        windows,
        len(discovery),
        options.minimum_joint_count,
        options.minimum_confidence,
        options.minimum_lift,
    )
    if len(temporal) != len(rules) * len(windows):
        raise AssertionError("Frozen rule/window counts do not reconcile.")

    for period, count in window_counts.items():
        if (
            not temporal.loc[temporal.period.eq(period), "transaction_count"]
            .eq(count)
            .all()
        ):
            raise AssertionError(f"Incorrect temporal denominator for {period}.")

    context, snapshot_audit = collect_item_snapshot_context(
        rules, reference, categories, paths.snapshot_path, windows
    )
    labels, label_report = load_product_display_labels(
        paths.snapshot_path,
        options.snapshot_category_batch_size,
        expected_eans=set(reference.ean_code.dropna().unique()),
    )
    tables = build_tables(
        rules,
        temporal,
        reports,
        context,
        snapshot_audit,
        labels,
        label_report,
        profiles,
        window_counts,
        options,
    )
    output_paths = write_tables(tables, paths.output_processed_tables)
    return {
        "source_order_lines": len(raw),
        "eligible_order_lines": cleaning_report["eligible_order_lines"],
        "eligible_baskets": basket_report["eligible_orders"],
        "window_baskets": window_counts,
        "mining_reports": reports,
        "product_label_report": label_report,
        "taxonomy_comparison": tables["taxonomy_comparison"].to_dict(orient="records"),
        "output_rows": {
            output_paths[name].name: len(frame) for name, frame in tables.items()
        },
    }
