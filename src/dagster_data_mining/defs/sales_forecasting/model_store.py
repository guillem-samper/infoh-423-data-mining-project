"""On-disk store for trained forecast models and their metadata.

Layout (timestamp-first file names sort chronologically)::

    <model_storage_dir>/<model_name>/
        <YYYY-MM-DD_HH-MM-SS>_<run_id8>__<model_name>.joblib   # model payload
        <YYYY-MM-DD_HH-MM-SS>_<run_id8>__<model_name>.json     # metadata
        <...>_2__<model_name>.joblib                           # only on name collision
        latest.json                                            # pointer to the newest version

A *version* is the ``<timestamp>_<run_id8>`` stem. The payload (joblib) holds
the fitted estimators plus the exact feature list they were trained on; the
metadata (JSON) holds everything needed to audit or serve the model: features,
per-target hyperparameters, holdout metrics, training data range, config
snapshot and library versions. ``latest.json`` is a pointer and is the only
file ever overwritten — model files themselves are never overwritten, a
collision gets a numeric suffix instead.

Serving (inference) resolves a version (``latest`` or an explicit prefix),
loads payload + metadata, and validates the prepared input panel against the
stored feature list before predicting — see :func:`validate_inference_input`.
"""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

logger = logging.getLogger(__name__)

VERSION_STEM_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]{8}(?:_\d+)?$"
)
"""Version stem pattern: ``YYYY-MM-DD_HH-MM-SS_<run_id[:8]>`` (+ optional collision suffix)."""


def _version_stem(run_timestamp: str, run_id: str) -> str:
    """Build the version stem from a run timestamp (ISO) and run id."""
    ts = datetime.fromisoformat(run_timestamp)
    return f"{ts.strftime('%Y-%m-%d_%H-%M-%S')}_{run_id[:8]}"


def _atomic_write_json(data: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def model_dir(models_root: Path | str, model_name: str) -> Path:
    """Directory holding all versions of one model."""
    return Path(models_root) / model_name


def save_model_version(
    models_root: Path | str,
    model_name: str,
    *,
    run_timestamp: str,
    run_id: str,
    payload: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Persist one trained-model version; never overwrites an existing file.

    Writes ``<stem>__<model_name>.joblib`` (payload) and ``<stem>__<model_name>.json``
    (metadata, with ``version``/``run_id``/``run_timestamp``/``created_at`` added)
    under ``<models_root>/<model_name>/`` and refreshes ``latest.json``.
    If the stem is already taken (same second + same run), a numeric suffix
    ``_2``, ``_3`` ... is appended so every version is kept.

    Returns the pointer dict (also written to ``latest.json``).
    """
    directory = model_dir(models_root, model_name)
    directory.mkdir(parents=True, exist_ok=True)
    base = _version_stem(run_timestamp, run_id)
    stem, n = base, 1
    while (directory / f"{stem}__{model_name}.json").exists() or (
        directory / f"{stem}__{model_name}.joblib"
    ).exists():
        n += 1
        stem = f"{base}_{n}"

    model_file = directory / f"{stem}__{model_name}.joblib"
    metadata_file = directory / f"{stem}__{model_name}.json"
    metadata = {
        **metadata,
        "model_name": model_name,
        "version": stem,
        "run_id": run_id,
        "run_timestamp": run_timestamp,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _atomic_write_json(metadata, metadata_file)
    tmp = model_file.with_suffix(model_file.suffix + ".tmp")
    joblib.dump(payload, tmp)
    tmp.replace(model_file)

    pointer = {
        "model_name": model_name,
        "version": stem,
        "run_id": run_id,
        "run_timestamp": run_timestamp,
        "model_file": model_file.name,
        "metadata_file": metadata_file.name,
    }
    _atomic_write_json(pointer, directory / "latest.json")
    logger.info(
        "Saved model version %s for %s (%d targets) -> %s",
        stem,
        model_name,
        len(payload.get("targets", {})),
        directory,
    )
    return pointer


def list_model_versions(
    models_root: Path | str, model_name: str
) -> list[dict[str, Any]]:
    """List all stored versions of a model, oldest first (names sort by timestamp)."""
    directory = model_dir(models_root, model_name)
    if not directory.is_dir():
        return []
    versions: list[dict[str, Any]] = []
    for meta_file in sorted(directory.glob(f"*__{model_name}.json")):
        stem = meta_file.name.removesuffix(f"__{model_name}.json")
        if not VERSION_STEM_RE.match(stem):
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        versions.append(
            {
                "version": stem,
                "run_id": meta.get("run_id"),
                "run_timestamp": meta.get("run_timestamp"),
                "created_at": meta.get("created_at"),
                "metadata_file": meta_file.name,
                "model_file": meta_file.name.removesuffix(".json") + ".joblib",
                # targets may be a dict (regressor) or a list (classifier)
                "targets": sorted(
                    meta.get("targets", {}).keys()
                    if isinstance(meta.get("targets"), dict)
                    else meta.get("targets", [])
                ),
            }
        )
    return versions


def resolve_version(
    models_root: Path | str, model_name: str, version: str = "latest"
) -> str:
    """Resolve a version reference to an exact version stem.

    ``latest`` reads the ``latest.json`` pointer. Any other value must match
    exactly one stored version (full stem or unique prefix).

    Raises:
        ValueError: If no versions exist, the reference matches nothing, or
            the prefix is ambiguous.
    """
    directory = model_dir(models_root, model_name)
    if version == "latest":
        pointer_file = directory / "latest.json"
        if not pointer_file.exists():
            raise ValueError(
                f"No saved model versions for {model_name!r} under {directory} "
                "(latest.json missing) — train a model first."
            )
        return json.loads(pointer_file.read_text(encoding="utf-8"))["version"]
    stems = [v["version"] for v in list_model_versions(models_root, model_name)]
    if version in stems:
        return version
    matches = [s for s in stems if s.startswith(version)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(
            f"Version {version!r} not found for model {model_name!r}; "
            f"available: {stems}"
        )
    raise ValueError(
        f"Version prefix {version!r} is ambiguous for model {model_name!r}: {matches}"
    )


def load_model(
    models_root: Path | str, model_name: str, version: str = "latest"
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load (payload, metadata) for one model version.

    Raises:
        ValueError: If the version cannot be resolved or the payload/metadata
            pair is incomplete.
    """
    stem = resolve_version(models_root, model_name, version)
    directory = model_dir(models_root, model_name)
    model_file = directory / f"{stem}__{model_name}.joblib"
    metadata_file = directory / f"{stem}__{model_name}.json"
    if not model_file.exists() or not metadata_file.exists():
        raise ValueError(
            f"Incomplete model version {stem!r} for {model_name!r} in {directory}: "
            f"model_file exists={model_file.exists()}, metadata_file exists={metadata_file.exists()}"
        )
    payload = joblib.load(model_file)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    return payload, metadata


def validate_inference_input(
    featured: pd.DataFrame,
    payload: dict[str, Any],
    metadata: dict[str, Any],
    *,
    horizon_days: int,
) -> dict[str, Any]:
    """Validate that a prepared panel has everything a saved model needs.

    Checks (all raise ValueError with a precise message on failure):
    the grain's dimension columns exist, every feature the model was trained
    on exists and is not entirely NaN, the date column is usable, the panel is
    non-empty, the data does not end before the model's training end, and the
    horizon is positive.

    Returns a dict with ``end_date``, ``predicted_dates`` and ``n_series``.
    """
    dimensions: list[str] = list(payload["dimensions"])
    feature_names: list[str] = list(payload["feature_names"])

    missing_dims = [d for d in dimensions if d not in featured.columns]
    if missing_dims:
        raise ValueError(
            f"Inference input is missing grain dimension column(s) {missing_dims} "
            f"for model {metadata.get('model_name')!r} (dimensions={dimensions}); "
            "the prepared panel does not match the model's grain."
        )
    if "date" not in featured.columns:
        raise ValueError("Inference input has no 'date' column.")
    if featured.empty:
        raise ValueError("Inference input panel is empty — no rows to predict from.")
    if not pd.api.types.is_datetime64_any_dtype(featured["date"]):
        raise ValueError("Inference input 'date' column is not datetime-typed.")

    missing_features = [f for f in feature_names if f not in featured.columns]
    if missing_features:
        raise ValueError(
            f"Inference input is missing {len(missing_features)} feature column(s) "
            f"the model {metadata.get('model_name')!r} was trained on: {missing_features}. "
            "The current data preparation did not produce them (check the raw inputs "
            "and the feature-engineering config)."
        )
    all_nan = [f for f in feature_names if featured[f].isna().all()]
    if all_nan:
        raise ValueError(
            f"Feature column(s) {all_nan} are entirely NaN in the inference input; "
            "the upstream merge that produces them failed."
        )

    if horizon_days < 1:
        raise ValueError(f"horizon_days must be >= 1, got {horizon_days}.")

    end_date = featured["date"].max()
    train_end = metadata.get("data", {}).get("end_date")
    if train_end is not None and end_date < pd.Timestamp(train_end):
        raise ValueError(
            f"Inference input ends {end_date.date()} but model "
            f"{metadata.get('model_name')!r} was trained up to {train_end}; "
            "the raw data looks stale — upload the newer files first."
        )

    predicted_dates = [
        end_date + pd.Timedelta(days=h) for h in range(1, horizon_days + 1)
    ]
    return {
        "end_date": end_date,
        "predicted_dates": predicted_dates,
        "n_series": int(featured.drop_duplicates(dimensions).shape[0]),
    }
