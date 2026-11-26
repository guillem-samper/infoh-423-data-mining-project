"""Freeze discovery inputs and evaluate an untouched future period."""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from analysis.products_bought_together.baskets import (
    build_order_baskets,
    clean_customer_order_lines,
    load_snapshot_category_pairs,
    normalize_calendar_day,
    prepare_product_taxonomy,
    validate_order_key_metadata,
)
from analysis.products_bought_together.mining import RULE_COLUMNS, mine_level
from analysis.products_bought_together.outputs import (
    OUTPUT_FILE_NAMES,
    _validate_privacy_safe_columns,
    build_significance_tables,
    write_table_subset,
)
from analysis.products_bought_together.pipeline import (
    ORDER_INPUT_COLUMNS,
    TAXONOMY_LEVELS,
)
from analysis.products_bought_together.significance import evaluate_significance
from analysis.products_bought_together.temporal import (
    evaluate_rule_windows,
    make_rule_id,
)


RULES_FILE = "pbt_frozen_rules.parquet"
TAXONOMY_FILE = "pbt_frozen_taxonomy.parquet"
MANIFEST_FILE = "pbt_freeze_manifest.json"


# ---------------------------------------------------------------------------
# Input provenance and staged publication helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    """Calculate a file's SHA-256 digest by reading bounded-size chunks.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _order_period(
    path: Path, start: pd.Timestamp, end: pd.Timestamp
) -> tuple[pd.DataFrame, dict]:
    """Load, validate and clean order lines within a half-open date interval.

    Args:
        path: Parquet source containing configured order fields.
        start: Inclusive start calendar date.
        end: Exclusive end calendar date.

    Returns:
        Eligible order lines and the cleaning report.

    Raises:
        ValueError: If order IDs do not identify consistent baskets.
    """
    raw = pd.read_parquet(path, columns=ORDER_INPUT_COLUMNS)
    dates = normalize_calendar_day(raw.order_datetime)
    selected = raw.loc[dates.ge(start) & dates.lt(end)]
    key_report = validate_order_key_metadata(selected)
    if key_report["raw_rows_with_missing_order_id"] or any(
        key_report["inconsistent_order_counts_by_field"].values()
    ):
        raise ValueError("Configured order IDs do not identify consistent baskets.")

    clean, report = clean_customer_order_lines(selected)
    report["input_rows_with_unparseable_order_date"] = int(dates.isna().sum())
    return clean, report


def _publish_new(
    staged: Path, destination: Path, names: list[str], inputs: set[Path]
) -> None:
    """Publish new staged files while protecting inputs and existing outputs.

    Args:
        staged: Directory containing all generated files.
        destination: New output directory.
        names: Filenames to publish from the staging directory.
        inputs: Resolved source paths that must not be overwritten.

    Returns:
        None.

    Raises:
        ValueError: If a destination target conflicts with an input.
        FileExistsError: If any target already exists.
        OSError: If an individual replacement fails.
    """
    destination.mkdir(parents=True, exist_ok=True)
    targets = [(destination / name).resolve() for name in names]
    if any(path in inputs for path in targets):
        raise ValueError("Output path conflicts with an input.")

    if any(path.exists() for path in targets):
        raise FileExistsError(
            "Output files already exist; select a new output directory."
        )

    for name in names:
        try:
            os.replace(staged / name, destination / name)
        except OSError as exc:
            raise OSError(
                "Publication failed; earlier files may already have been published."
            ) from exc


# ---------------------------------------------------------------------------
# Discovery freeze and future holdout evaluation
# ---------------------------------------------------------------------------


def freeze_candidates(config, destination: Path, attested: bool) -> dict:
    """Mine discovery rules and freeze taxonomy before future evaluation.

    Args:
        config: Project settings for paths and association thresholds.
        destination: New directory for frozen Parquet artifacts and manifest.
        attested: Operator attestation that selection inputs predate holdout.

    Returns:
        A report containing the freeze path, rule count and creation time.

    Raises:
        ValueError: If attestation, dates, inputs or basket data are invalid.
        FileExistsError: If any frozen artifact already exists at the target.
        OSError: If an artifact cannot be staged or published.
    """
    if not attested:
        raise ValueError("Freezing requires an explicit provenance attestation.")

    options, paths = config.products_bought_together, config.paths
    discovery_start = pd.Timestamp(options.discovery_start)
    discovery_end = pd.Timestamp(options.validation_start)
    cutoff = pd.Timestamp(options.validation_end_exclusive)
    if not discovery_start < discovery_end <= cutoff:
        raise ValueError("Invalid discovery or taxonomy cutoff dates.")

    if cutoff.date() > datetime.now(timezone.utc).date():
        raise ValueError("Taxonomy cutoff cannot be after the current UTC date.")

    clean, cleaning = _order_period(paths.customer_path, discovery_start, discovery_end)
    reference = pd.read_parquet(
        paths.product_reference_path,
        columns=["ean_code", "product_concept", "main_category"],
    )
    categories = load_snapshot_category_pairs(
        paths.snapshot_path, options.snapshot_category_batch_size, end_exclusive=cutoff
    )
    taxonomy, taxonomy_report = prepare_product_taxonomy(reference, categories)
    empty_categories = pd.DataFrame(columns=["ean_code", "category"])
    metadata, items, basket_report = build_order_baskets(
        clean, taxonomy, empty_categories
    )
    if metadata.empty:
        raise ValueError("Discovery period has no eligible baskets.")

    frames = []
    for level, column in TAXONOMY_LEVELS.items():
        rules, _ = mine_level(
            level,
            column,
            items,
            metadata,
            options.minimum_joint_count,
            options.minimum_confidence,
            options.minimum_lift,
            options.maximum_itemset_length,
        )
        frames.append(rules)

    rules = pd.concat(frames, ignore_index=True)
    pairs = rules.loc[rules.itemset_length.eq(2)]
    longer = rules.loc[rules.itemset_length.gt(2)].copy()
    longer["sort_id"] = [
        make_rule_id(r.taxonomy_level, r.antecedent, r.consequent)
        for r in longer.itertuples()
    ]
    longer = longer.sort_values(
        [
            "taxonomy_level",
            "itemset_length",
            "leverage",
            "joint_count",
            "lift",
            "confidence",
            "sort_id",
        ],
        ascending=[True, True, False, False, False, False, True],
        kind="stable",
    ).drop(columns="sort_id")
    rules = pd.concat([pairs, longer], ignore_index=True)
    rules["rule_rank"] = (
        rules.groupby(["taxonomy_level", "itemset_length"], sort=False).cumcount() + 1
    )
    rules["rule_id"] = [
        make_rule_id(r.taxonomy_level, r.antecedent, r.consequent)
        for r in rules.itertuples()
    ]
    for side in ("antecedent", "consequent"):
        rules[side] = rules[side].map(
            lambda value: json.dumps(value, ensure_ascii=False)
        )

    _validate_privacy_safe_columns(rules, RULES_FILE)
    _validate_privacy_safe_columns(taxonomy, TAXONOMY_FILE)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pbt-freeze-", dir=destination.parent) as temp:
        staged = Path(temp)
        rules.to_parquet(staged / RULES_FILE, index=False)
        taxonomy.to_parquet(staged / TAXONOMY_FILE, index=False)
        manifest = {
            "version": 1,
            "attestation": (
                "Inputs and selection were available before future holdout observation."
            ),
            "discovery_start": str(discovery_start.date()),
            "discovery_end_exclusive": str(discovery_end.date()),
            "taxonomy_cutoff_exclusive": str(cutoff.date()),
            "minimum_joint_count": options.minimum_joint_count,
            "minimum_confidence": options.minimum_confidence,
            "minimum_lift": options.minimum_lift,
            "maximum_itemset_length": options.maximum_itemset_length,
            "significance_alpha": options.significance_alpha,
            "discovery_baskets": len(metadata),
            "rule_count": len(rules),
            "artifact_sha256": {
                name: _sha256(staged / name) for name in (RULES_FILE, TAXONOMY_FILE)
            },
            "source_sha256": {
                "orders": _sha256(paths.customer_path),
                "product_reference": _sha256(paths.product_reference_path),
                "snapshots": _sha256(paths.snapshot_path),
            },
            "cleaning": cleaning,
            "basket_report": basket_report,
            "taxonomy_report": taxonomy_report,
        }
        manifest["created_utc"] = datetime.now(timezone.utc).isoformat()
        (staged / MANIFEST_FILE).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        inputs = {
            paths.customer_path.resolve(),
            paths.product_reference_path.resolve(),
            paths.snapshot_path.resolve(),
        }
        _publish_new(
            staged,
            destination,
            [RULES_FILE, TAXONOMY_FILE, MANIFEST_FILE],
            inputs,
        )

    return {
        "freeze_directory": str(destination.resolve()),
        "rule_count": len(rules),
        "discovery_baskets": len(metadata),
        "created_utc": manifest["created_utc"],
    }


def evaluate_holdout(
    config, freeze_dir: Path, destination: Path, start, end, attested: bool
) -> dict:
    """Evaluate frozen rules in an operator-attested, untouched later period.

    Args:
        config: Project settings containing the evaluation order source.
        freeze_dir: Directory containing the frozen rules, taxonomy and manifest.
        destination: New directory for the holdout significance tables.
        start: Inclusive holdout start date.
        end: Exclusive holdout end date.
        attested: Operator attestation that the holdout was not inspected.

    Returns:
        A report containing output location, test counts and audit summaries.

    Raises:
        ValueError: If dates, attestations, hashes or input evidence are invalid.
        FileExistsError: If any output file already exists at the destination.
        OSError: If an artifact cannot be read, staged or published.
    """
    if not attested:
        raise ValueError(
            "Holdout evaluation requires an explicit untouched-data attestation."
        )

    freeze_dir, destination = Path(freeze_dir), Path(destination)
    manifest_path = freeze_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != 1:
        raise ValueError("Unsupported freeze manifest version.")

    for name in (RULES_FILE, TAXONOMY_FILE):
        if _sha256(freeze_dir / name) != manifest["artifact_sha256"][name]:
            raise ValueError(f"Frozen artifact hash mismatch: {name}")

    start, end = pd.Timestamp(start), pd.Timestamp(end)
    created = pd.Timestamp(manifest["created_utc"])
    if created.tz is None:
        raise ValueError("Frozen manifest creation time lacks a timezone.")

    if (
        start.tz is not None
        or end.tz is not None
        or start != start.normalize()
        or end != end.normalize()
        or not pd.Timestamp(manifest["taxonomy_cutoff_exclusive"]) <= start < end
        or start.date() <= created.tz_convert("UTC").date()
        or end.date() > datetime.now(timezone.utc).date()
    ):
        raise ValueError(
            "Holdout must start after the freeze UTC date and taxonomy cutoff, "
            "and end by the current UTC date, with increasing calendar dates."
        )

    frozen = pd.read_parquet(freeze_dir / RULES_FILE)
    taxonomy = pd.read_parquet(freeze_dir / TAXONOMY_FILE)
    if len(frozen) != manifest["rule_count"] or frozen.rule_id.duplicated().any():
        raise ValueError("Frozen rules do not match the manifest.")

    frozen["rule_id"] = frozen["rule_id"].astype("object")
    rules = frozen.copy()
    for side in ("antecedent", "consequent"):
        rules[side] = rules[side].map(lambda value: tuple(json.loads(value)))

    clean, cleaning = _order_period(config.paths.customer_path, start, end)
    metadata, items, basket_report = build_order_baskets(
        clean, taxonomy, pd.DataFrame(columns=["ean_code", "category"])
    )
    if metadata.empty:
        raise ValueError("Holdout period has no eligible baskets.")

    windows = evaluate_rule_windows(
        rules,
        items,
        metadata,
        TAXONOMY_LEVELS,
        {"validation": (start, end)},
        manifest["discovery_baskets"],
        manifest["minimum_joint_count"],
        manifest["minimum_confidence"],
        manifest["minimum_lift"],
    )
    tests, links = evaluate_significance(
        rules,
        windows,
        manifest["significance_alpha"],
        "future_holdout",
        str(start.date()),
        str(end.date()),
        freeze_manifest_sha256=_sha256(manifest_path),
        evaluation_orders_sha256=_sha256(config.paths.customer_path),
    )
    prepared = frozen.copy()
    for side in ("antecedent", "consequent"):
        prepared[f"{side}_labels"] = [
            json.dumps(
                [
                    None if level == "product_ean" else item
                    for item in json.loads(value)
                ],
                ensure_ascii=False,
            )
            for level, value in zip(prepared.taxonomy_level, prepared[side])
        ]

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
    pooled = windows[["rule_id"] + validation_columns].rename(
        columns={
            name: f"validation_{name}"
            for name in validation_columns
            if name != "validation_status"
        }
    )
    prepared = prepared.merge(pooled, on="rule_id", how="left", validate="one_to_one")
    for metric in ("support", "confidence", "lift", "leverage"):
        prepared[f"{metric}_change"] = (
            prepared[f"validation_{metric}"] - prepared[metric]
        )

    for name in (
        "minimum_joint_count",
        "minimum_confidence",
        "minimum_lift",
        "maximum_itemset_length",
        "discovery_start",
        "discovery_end_exclusive",
    ):
        prepared[name] = manifest[name]

    prepared["validation_start"] = str(start.date())
    prepared["validation_end_exclusive"] = str(end.date())
    tables = build_significance_tables(prepared, tests, links)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pbt-holdout-", dir=destination.parent) as temp:
        staged = Path(temp)
        write_table_subset(tables, staged)
        names = [OUTPUT_FILE_NAMES[name] for name in tables]
        inputs = {
            config.paths.customer_path.resolve(),
            manifest_path.resolve(),
            (freeze_dir / RULES_FILE).resolve(),
            (freeze_dir / TAXONOMY_FILE).resolve(),
        }
        _publish_new(staged, destination, names, inputs)

    return {
        "output_directory": str(destination.resolve()),
        "scope": "future_holdout",
        "holdout_baskets": len(metadata),
        "hypotheses": len(tests),
        "significant_rules": len(tables["significant_rules"]),
        "cleaning": cleaning,
        "basket_report": basket_report,
    }
