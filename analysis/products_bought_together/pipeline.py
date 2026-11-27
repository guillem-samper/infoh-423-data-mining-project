"""Coordinate input loading, rule mining, validation, and output creation.

The pipeline keeps the execution order in one place: it prepares eligible
baskets, mines rules using training baskets, scores them on validation baskets,
and writes the single configured aggregate output.
"""

from pathlib import Path

import pandas as pd

from analysis.products_bought_together.baskets import (
    build_order_baskets,
    clean_customer_order_lines,
    load_snapshot_category_pairs,
    normalize_calendar_day,
    validate_order_key_metadata,
)
from analysis.products_bought_together.mining import mine_level
from analysis.products_bought_together.outputs import (
    OUTPUT_NAME,
    build_rules,
    load_product_display_labels,
    write_rules,
)
from analysis.products_bought_together.temporal import evaluate_rule_windows


# ---------------------------------------------------------------------------
# Input fields and taxonomy configuration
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


def run_pipeline(config, output_directory: Path) -> dict:
    """Run the full analysis and write its aggregate rules table.

    Args:
        config: Validated settings for inputs, periods, thresholds, and output.
        output_directory: Directory where the completed rules table is written.

    Returns:
        A report containing input, basket, mining, and output counts.

    Raises:
        ValueError: If selected orders or analysis periods are invalid.
        FileNotFoundError: If a configured Parquet input is unavailable.
    """
    raw = pd.read_parquet(config.customer_path, columns=ORDER_INPUT_COLUMNS)
    order_dates = normalize_calendar_day(raw["order_datetime"])
    training_mask = order_dates.ge(pd.Timestamp(config.training_start)) & (
        order_dates.lt(pd.Timestamp(config.training_end_exclusive))
    )
    validation_mask = order_dates.ge(pd.Timestamp(config.validation_start)) & (
        order_dates.lt(pd.Timestamp(config.validation_end_exclusive))
    )
    selected_orders = raw.loc[training_mask | validation_mask]
    key_report = validate_order_key_metadata(selected_orders)
    if key_report["raw_rows_with_missing_order_id"]:
        raise ValueError("Selected order rows have missing order IDs.")
    eligible_lines, cleaning_report = clean_customer_order_lines(
        selected_orders,
        filter_dlc_expiry=config.filter_dlc_expiry,
        filter_ddm_expiry=config.filter_ddm_expiry,
        ddm_grace_days=config.ddm_grace_days,
        filter_discounted_price=config.filter_discounted_price,
        filter_positive_quantity=config.filter_positive_quantity,
    )
    reference = pd.read_parquet(
        config.product_reference_path,
        columns=["ean_code", "product_concept", "main_category"],
    )
    snapshot_cutoff = (
        config.training_end_exclusive
        if config.snapshot_history == "training"
        else None
    )
    categories = (
        load_snapshot_category_pairs(
            config.snapshot_path,
            config.snapshot_batch_size,
            end_exclusive=snapshot_cutoff,
        )
        if config.impute_categories
        else pd.DataFrame(columns=["ean_code", "category"])
    )
    metadata, items, basket_report = build_order_baskets(
        eligible_lines, reference, categories
    )
    training = metadata.loc[
        metadata["order_date"].ge(pd.Timestamp(config.training_start))
        & metadata["order_date"].lt(pd.Timestamp(config.training_end_exclusive))
    ]
    validation = metadata.loc[
        metadata["order_date"].ge(pd.Timestamp(config.validation_start))
        & metadata["order_date"].lt(pd.Timestamp(config.validation_end_exclusive))
    ]
    if training.empty or validation.empty:
        raise ValueError("Training and validation must each contain eligible baskets.")
    count_floor = config.minimum_joint_count if config.use_joint_count else 1
    confidence = config.minimum_confidence if config.use_confidence else None
    lift = config.minimum_lift if config.use_lift else None
    rule_frames = []
    mining_reports = []
    for level in config.taxonomy_levels:
        level_rules, level_report = mine_level(
            level,
            TAXONOMY_LEVELS[level],
            items,
            training,
            count_floor,
            confidence,
            lift,
            max(config.itemset_lengths),
            config.itemset_lengths,
            config.ranking,
        )
        rule_frames.append(level_rules)
        mining_reports.append(level_report)
    rules = pd.concat(rule_frames, ignore_index=True)
    windows = evaluate_rule_windows(
        rules,
        items,
        validation,
        TAXONOMY_LEVELS,
        len(training),
        config.minimum_joint_count if config.use_joint_count else None,
        confidence,
        lift,
    )
    labels = (
        load_product_display_labels(
            config.snapshot_path, config.snapshot_batch_size, snapshot_cutoff
        )
        if config.label_policy == "unique_mode"
        else {}
    )
    result = build_rules(rules, windows, labels, config)
    write_rules(result, output_directory / OUTPUT_NAME)
    return {
        "source_order_lines": len(raw),
        "unparseable_order_dates": int(order_dates.isna().sum()),
        "selected_order_lines": len(selected_orders),
        "eligible_order_lines": cleaning_report["eligible_order_lines"],
        "eligible_baskets": basket_report["eligible_orders"],
        "training_baskets": len(training),
        "validation_baskets": len(validation),
        "mining_reports": mining_reports,
        "output_rows": len(result),
    }
