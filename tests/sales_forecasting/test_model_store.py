"""Tests for the trained-model store (save / list / resolve / load / validate)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dagster_data_mining.defs.sales_forecasting.model_store import (
    list_model_versions,
    load_model,
    resolve_version,
    save_model_version,
    validate_inference_input,
)


class ConstantModel:
    """Picklable stand-in for a fitted estimator."""

    def __init__(self, value: float = 3.0):
        self.value = value

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self.value)


def _payload() -> dict:
    return {
        "grain": "pickup_point",
        "model_name": "pickup_point",
        "dimensions": ["pickup_point"],
        "feature_names": ["lag_1", "day_of_week"],
        "targets": {"point": {"model": ConstantModel(), "kind": "point"}},
    }


def _metadata() -> dict:
    return {
        "grain": "pickup_point",
        "dimensions": ["pickup_point"],
        "features": ["lag_1", "day_of_week"],
        "targets": {"point": {"kind": "point", "holdout_metrics": {"wape": 0.1}}},
        "data": {"start_date": "2025-01-01", "end_date": "2025-02-10"},
    }


class SaveLoadTests(unittest.TestCase):
    def test_roundtrip_and_latest_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = save_model_version(
                root,
                "pickup_point",
                run_timestamp="2026-12-01T10:00:00+00:00",
                run_id="aaaa1111bbbb",
                payload=_payload(),
                metadata=_metadata(),
            )
            p2 = save_model_version(
                root,
                "pickup_point",
                run_timestamp="2026-12-02T11:00:00+00:00",
                run_id="cccc2222dddd",
                payload=_payload(),
                metadata=_metadata(),
            )
            self.assertEqual(p1["version"], "2026-12-01_10-00-00_aaaa1111")
            self.assertEqual(p2["version"], "2026-12-02_11-00-00_cccc2222")

            versions = list_model_versions(root, "pickup_point")
            self.assertEqual(
                [v["version"] for v in versions], [p1["version"], p2["version"]]
            )

            # latest.json points at the newer version; files exist on disk.
            latest = json.loads((root / "pickup_point" / "latest.json").read_text())
            self.assertEqual(latest["version"], p2["version"])
            for p in (p1, p2):
                self.assertTrue((root / "pickup_point" / p["model_file"]).exists())
                self.assertTrue((root / "pickup_point" / p["metadata_file"]).exists())

            payload, metadata = load_model(root, "pickup_point", "latest")
            self.assertEqual(metadata["version"], p2["version"])
            self.assertEqual(
                metadata["targets"]["point"]["holdout_metrics"]["wape"], 0.1
            )
            self.assertIsInstance(payload["targets"]["point"]["model"], ConstantModel)
            self.assertEqual(payload["feature_names"], ["lag_1", "day_of_week"])

    def test_no_overwrite_on_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kw = dict(
                run_timestamp="2026-12-01T10:00:00+00:00",
                run_id="aaaa1111bbbb",
                payload=_payload(),
                metadata=_metadata(),
            )
            p1 = save_model_version(root, "pickup_point", **kw)
            p2 = save_model_version(root, "pickup_point", **kw)
            self.assertEqual(p1["version"], "2026-12-01_10-00-00_aaaa1111")
            self.assertEqual(p2["version"], "2026-12-01_10-00-00_aaaa1111_2")
            files = sorted(f.name for f in (root / "pickup_point").iterdir())
            self.assertIn(f"{p1['version']}__pickup_point.joblib", files)
            self.assertIn(f"{p2['version']}__pickup_point.joblib", files)

    def test_resolve_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_model_version(
                root,
                "m",
                run_timestamp="2026-12-01T10:00:00+00:00",
                run_id="aaaa1111",
                payload=_payload(),
                metadata={"grain": "m"},
            )
            save_model_version(
                root,
                "m",
                run_timestamp="2026-12-02T10:00:00+00:00",
                run_id="bbbb2222",
                payload=_payload(),
                metadata={"grain": "m"},
            )
            save_model_version(
                root,
                "m",
                run_timestamp="2026-12-02T10:00:00+00:00",
                run_id="cccc3333",
                payload=_payload(),
                metadata={"grain": "m"},
            )
            self.assertEqual(
                resolve_version(root, "m", "latest"), "2026-12-02_10-00-00_cccc3333"
            )
            self.assertEqual(
                resolve_version(root, "m", "2026-12-01"), "2026-12-01_10-00-00_aaaa1111"
            )
            self.assertEqual(
                resolve_version(root, "m", "2026-12-02_10-00-00_bbbb2222"),
                "2026-12-02_10-00-00_bbbb2222",
            )
            with self.assertRaises(ValueError):  # ambiguous prefix
                resolve_version(root, "m", "2026-12-02_10-00-00")
            with self.assertRaises(ValueError):  # not found
                resolve_version(root, "m", "2027-01-01")
            with self.assertRaises(ValueError):  # no versions at all
                resolve_version(root, "other_model", "latest")

    def test_load_incomplete_version_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = save_model_version(
                root,
                "m",
                run_timestamp="2026-12-01T10:00:00+00:00",
                run_id="aaaa1111",
                payload=_payload(),
                metadata={"grain": "m"},
            )
            (root / "m" / p["model_file"]).unlink()
            with self.assertRaises(ValueError):
                load_model(root, "m", "latest")


class ValidateInferenceInputTests(unittest.TestCase):
    def _featured(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": pd.to_datetime(["2025-02-08", "2025-02-09", "2025-02-10"]),
                "pickup_point": ["A", "A", "A"],
                "units_sold": [1.0, 2.0, 3.0],
                "lag_1": [0.0, 1.0, 2.0],
                "day_of_week": [5, 6, 0],
            }
        )

    def _payload_meta(self):
        return _payload(), _metadata()

    def test_valid_input(self):
        payload, meta = self._payload_meta()
        info = validate_inference_input(self._featured(), payload, meta, horizon_days=7)
        self.assertEqual(info["end_date"], pd.Timestamp("2025-02-10"))
        self.assertEqual(len(info["predicted_dates"]), 7)
        self.assertEqual(info["predicted_dates"][0], pd.Timestamp("2025-02-11"))
        self.assertEqual(info["n_series"], 1)

    def test_missing_dimension_raises(self):
        payload, meta = self._payload_meta()
        df = self._featured().drop(columns=["pickup_point"])
        with self.assertRaises(ValueError) as ctx:
            validate_inference_input(df, payload, meta, horizon_days=7)
        self.assertIn("pickup_point", str(ctx.exception))

    def test_missing_feature_raises(self):
        payload, meta = self._payload_meta()
        df = self._featured().drop(columns=["lag_1"])
        with self.assertRaises(ValueError) as ctx:
            validate_inference_input(df, payload, meta, horizon_days=7)
        self.assertIn("lag_1", str(ctx.exception))

    def test_all_nan_feature_raises(self):
        payload, meta = self._payload_meta()
        df = self._featured()
        df["lag_1"] = np.nan
        with self.assertRaises(ValueError) as ctx:
            validate_inference_input(df, payload, meta, horizon_days=7)
        self.assertIn("lag_1", str(ctx.exception))

    def test_empty_panel_raises(self):
        payload, meta = self._payload_meta()
        with self.assertRaises(ValueError):
            validate_inference_input(
                self._featured().iloc[0:0], payload, meta, horizon_days=7
            )

    def test_stale_data_raises(self):
        payload, meta = self._payload_meta()
        df = self._featured()
        df["date"] = df["date"] - pd.Timedelta(days=30)  # ends before training end
        with self.assertRaises(ValueError) as ctx:
            validate_inference_input(df, payload, meta, horizon_days=7)
        self.assertIn("stale", str(ctx.exception))

    def test_bad_horizon_raises(self):
        payload, meta = self._payload_meta()
        with self.assertRaises(ValueError):
            validate_inference_input(self._featured(), payload, meta, horizon_days=0)


if __name__ == "__main__":
    unittest.main()
