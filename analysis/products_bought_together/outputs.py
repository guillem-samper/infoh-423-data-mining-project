"""Assemble, validate, and persist the aggregate rules output.

This module joins training, validation, and significance evidence, applies
configured filters, and writes the final privacy-checked Parquet table.
"""

from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from analysis.products_bought_together.baskets import normalize_calendar_day
from analysis.products_bought_together.significance import evaluate_significance
from analysis.products_bought_together.temporal import make_rule_id


# ---------------------------------------------------------------------------
# Output schema and presentation labels
# ---------------------------------------------------------------------------


STR, INT, FLOAT, BOOL = pa.string(), pa.int64(), pa.float64(), pa.bool_()
OUTPUT_NAME = "pbt_rules.parquet"


RULE_SCHEMA = pa.schema(
    [
        ("rule_id", STR),
        ("taxonomy_level", STR),
        ("itemset_length", INT),
        ("rule_rank", INT),
        ("antecedent", STR),
        ("consequent", STR),
        ("antecedent_labels", STR),
        ("consequent_labels", STR),
        *[
            (f"training_{name}", INT)
            for name in (
                "transaction_count",
                "antecedent_count",
                "consequent_count",
                "joint_count",
            )
        ],
        *[
            (f"training_{name}", FLOAT)
            for name in (
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
                "consequent_coverage",
            )
        ],
        *[
            (f"validation_{name}", INT)
            for name in (
                "transaction_count",
                "support_count_floor",
                "antecedent_count",
                "consequent_count",
                "joint_count",
            )
        ],
        *[
            (f"validation_{name}", FLOAT)
            for name in ("support", "confidence", "lift", "leverage")
        ],
        ("validation_status", STR),
        *[
            (f"{name}_change", FLOAT)
            for name in ("support", "confidence", "lift", "leverage")
        ],
        ("hypothesis_id", STR),
        ("testability", STR),
        ("raw_p_value", FLOAT),
        ("adjusted_p_value", FLOAT),
        ("significant", BOOL),
        ("family_size", INT),
        ("alpha", FLOAT),
        ("test", STR),
        ("correction", STR),
        ("training_start", STR),
        ("training_end_exclusive", STR),
        ("validation_start", STR),
        ("validation_end_exclusive", STR),
        ("configuration", STR),
    ]
)


# ---------------------------------------------------------------------------
# Product labels and final rule assembly
# ---------------------------------------------------------------------------


def load_product_display_labels(
    snapshot_path: Path, batch_size: int, end_exclusive=None
) -> dict:
    """Resolve unique modal product names from snapshot observations.

    Args:
        snapshot_path: Parquet file containing EANs and product names.
        batch_size: Positive number of rows to read per batch.
        end_exclusive: Optional date cutoff for snapshot observations.

    Returns:
        A mapping from EAN to its unique most-frequent nonempty product name.

    Raises:
        ValueError: If required label columns are absent or snapshot dates invalid.
    """
    parquet = pq.ParquetFile(snapshot_path)
    columns = ["ean_code", "product_name"]
    if end_exclusive is not None:
        columns.append("snapshot_date")
    missing = set(columns) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Snapshot input lacks label columns: {sorted(missing)}")
    counts = defaultdict(Counter)
    for batch in parquet.iter_batches(
        columns=columns, batch_size=batch_size, use_threads=True
    ):
        frame = batch.to_pandas()
        if end_exclusive is not None:
            dates = normalize_calendar_day(frame["snapshot_date"])
            if dates.isna().any():
                raise ValueError(
                    "Snapshot dates must be valid for training-only history."
                )
            frame = frame.loc[dates.lt(pd.Timestamp(end_exclusive))]
        frame["product_name"] = frame["product_name"].astype("string").str.strip()
        frame = frame.dropna(subset=["ean_code", "product_name"])
        frame = frame.loc[frame["product_name"].ne("")]
        for item, name in frame[["ean_code", "product_name"]].itertuples(
            index=False, name=None
        ):
            counts[item][str(name)] += 1
    labels = {}
    for item, names in counts.items():
        highest = max(names.values())
        modes = [name for name, count in names.items() if count == highest]
        if len(modes) == 1:
            labels[item] = modes[0]
    return labels


def build_rules(
    rules: pd.DataFrame,
    windows: pd.DataFrame,
    labels: dict,
    config,
) -> pd.DataFrame:
    """Assemble rule records with validation metrics and significance evidence.

    Args:
        rules: Ranked rules produced from training baskets.
        windows: Pooled validation evidence, with one row per rule.
        labels: Mapping of product EANs to display names.
        config: Analysis settings controlling thresholds and evaluation.

    Returns:
        Final rules with serialized sides, provenance, and configured filters.

    Raises:
        ValueError: If training rules and validation evidence do not match.
    """
    prepared = rules.copy()
    prepared["rule_id"] = pd.Series(
        [
            make_rule_id(r.taxonomy_level, r.antecedent, r.consequent)
            for r in prepared.itertuples(index=False)
        ],
        index=prepared.index,
        dtype="object",
    )
    if prepared.rule_id.duplicated().any() or windows.rule_id.duplicated().any():
        raise ValueError("Duplicate rule or validation identity.")
    if set(prepared.rule_id) != set(windows.rule_id):
        raise ValueError("Training rules and validation evidence do not match.")
    prepared["rule_rank"] = (
        prepared.groupby(["taxonomy_level", "itemset_length"], sort=False)
        .cumcount()
        + 1
    )
    for side in ("antecedent", "consequent"):
        prepared[f"{side}_labels"] = [
            json.dumps(
                [
                    labels.get(item) if level == "product_ean" else item
                    for item in items
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for level, items in zip(
                prepared.taxonomy_level, prepared[side]
            )
        ]
        prepared[side] = prepared[side].map(
            lambda items: json.dumps(
                items, ensure_ascii=False, separators=(",", ":")
            )
        )
    training_columns = [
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
    prepared = prepared.rename(
        columns={name: f"training_{name}" for name in training_columns}
    )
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
    ]
    pooled = windows[["rule_id", "validation_status"] + validation_columns].rename(
        columns={name: f"validation_{name}" for name in validation_columns}
    )
    prepared = prepared.merge(pooled, on="rule_id", how="left", validate="one_to_one")
    for metric in ("support", "confidence", "lift", "leverage"):
        prepared[f"{metric}_change"] = (
            prepared[f"validation_{metric}"] - prepared[f"training_{metric}"]
        )
    evidence_columns = [
        "hypothesis_id",
        "testability",
        "raw_p_value",
        "adjusted_p_value",
        "significant",
        "family_size",
        "alpha",
        "test",
        "correction",
    ]
    if config.use_fisher:
        tests, links = evaluate_significance(
            rules,
            windows,
            config.significance_alpha,
            "exploratory",
            config.validation_start.isoformat(),
            config.validation_end_exclusive.isoformat(),
            use_by=config.use_by,
        )
        evidence = links.merge(
            tests[["hypothesis_id"] + evidence_columns[1:]],
            on="hypothesis_id",
            validate="many_to_one",
        )
        prepared = prepared.merge(
            evidence, on="rule_id", how="left", validate="one_to_one"
        )
        prepared = prepared.loc[prepared["significant"].eq(True)].copy()
    else:
        for name in evidence_columns:
            prepared[name] = None
    if config.filter_validation:
        prepared = prepared.loc[
            prepared["validation_status"].eq("meets_thresholds")
        ].copy()
    for name in (
        "training_start",
        "training_end_exclusive",
        "validation_start",
        "validation_end_exclusive",
    ):
        prepared[name] = getattr(config, name).isoformat()
    prepared["configuration"] = json.dumps(
        asdict(config), default=str, sort_keys=True, separators=(",", ":")
    )
    return prepared.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Privacy checks and Parquet persistence
# ---------------------------------------------------------------------------


def write_rules(rules: pd.DataFrame, path: Path) -> None:
    """Persist the aggregate rules table and verify its Parquet round-trip.

    Args:
        rules: Final rules DataFrame containing the complete output schema.
        path: Destination Parquet file path.

    Returns:
        None.

    Raises:
        ValueError: If direct identifiers or required columns are present/absent.
        AssertionError: If the persisted schema or row count differs.
    """
    forbidden = {"basket_id", "customer", "customer_id", "order_id", "user_id"}
    if forbidden.intersection(str(name).strip().lower() for name in rules.columns):
        raise ValueError("Rules contain direct customer or order identifiers.")
    missing = set(RULE_SCHEMA.names) - set(rules.columns)
    if missing:
        raise ValueError(f"Rules lack required columns: {sorted(missing)}")
    table = (
        pa.Table.from_pandas(
            rules[RULE_SCHEMA.names],
            schema=RULE_SCHEMA,
            preserve_index=False,
            safe=True,
        )
        .replace_schema_metadata(None)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    persisted = pq.read_table(path)
    if persisted.schema != RULE_SCHEMA or persisted.num_rows != table.num_rows:
        raise AssertionError("Rules Parquet round-trip failed.")
