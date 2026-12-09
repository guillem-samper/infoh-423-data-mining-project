"""Tests for the named-model configuration ([model] available_models / models_to_train)."""

import tomllib
import unittest

from pydantic import ValidationError

from dagster_data_mining.load_config import (
    AVAILABLE_MODEL_LABELS,
    CONFIG_PATH,
    ModelConfig,
    Settings,
    XGBoostParametersConfig,
    settings,
)


def _xgb(**overrides) -> XGBoostParametersConfig:
    base = dict(
        objective="count:poisson",
        eval_metric="mae",
        n_estimators=100,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        enable_categorical=True,
        random_state=42,
        n_jobs=-1,
    )
    base.update(overrides)
    return XGBoostParametersConfig(**base)


class ModelConfigSubsetTests(unittest.TestCase):
    def test_models_to_train_must_be_subset_of_available_models(self):
        with self.assertRaises(ValidationError) as ctx:
            ModelConfig(
                xgboost_parameters=_xgb(),
                available_models=["pickup_point"],
                models_to_train=["pickup_point", "main_category"],
            )
        self.assertIn("main_category", str(ctx.exception))

    def test_valid_subset_loads(self):
        cfg = ModelConfig(
            xgboost_parameters=_xgb(),
            available_models=list(AVAILABLE_MODEL_LABELS),
            models_to_train=["main_category", "product_concept"],
        )
        self.assertEqual(cfg.models_to_train, ["main_category", "product_concept"])

    def test_defaults_cover_all_available_models(self):
        cfg = ModelConfig(xgboost_parameters=_xgb())
        self.assertEqual(cfg.available_models, list(AVAILABLE_MODEL_LABELS))
        self.assertEqual(cfg.models_to_train, list(AVAILABLE_MODEL_LABELS))


class ShippedSettingsTests(unittest.TestCase):
    def test_simulated_pickup_point_locations_cover_22_ids(self):
        self.assertTrue(settings.forecasting.pickup_point_locations_simulated)
        self.assertEqual(len(settings.forecasting.pickup_point_coordinates), 22)
        self.assertEqual(set(settings.forecasting.pickup_point_coordinates), set(settings.forecasting.pickup_point_location_names))
        self.assertEqual(len(set(settings.forecasting.pickup_point_labels) - set(settings.forecasting.pickup_point_coordinates)), 2)

    def test_invalid_pickup_point_coordinates_rejected(self):
        data = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        data["forecasting"]["pickup_point_coordinates"] = {"test": [91, 4]}
        with self.assertRaises(ValidationError):
            Settings(**data)

    def test_shipped_settings_models_to_train_is_subset_of_available(self):
        self.assertLessEqual(
            set(settings.model.models_to_train), set(settings.model.available_models)
        )

    def test_shipped_settings_hpo_grains_are_available_models(self):
        self.assertLessEqual(
            set(settings.hyperparameter_search.grains),
            set(settings.model.available_models),
        )

    def test_hpo_grains_outside_available_models_rejected(self):
        data = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        data["hyperparameter_search"]["grains"] = ["not_a_model"]
        with self.assertRaises(ValidationError) as ctx:
            Settings(**data)
        self.assertIn("not_a_model", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()


class PerGrainTableTests(unittest.TestCase):
    def test_per_grain_key_must_be_an_available_model(self):
        with self.assertRaises(ValidationError) as ctx:
            ModelConfig(
                xgboost_parameters=_xgb(),
                available_models=["pickup_point"],
                models_to_train=["pickup_point"],
                per_grain={"not_a_model": {}},
            )
        self.assertIn("not_a_model", str(ctx.exception))

    def test_shipped_settings_have_a_table_per_available_model(self):
        self.assertEqual(
            set(settings.model.per_grain.keys()), set(settings.model.available_models)
        )
        for name, grain_cfg in settings.model.per_grain.items():
            self.assertIsNotNone(
                grain_cfg.xgboost_parameters, f"per_grain[{name}] has no full table"
            )
            self.assertIsInstance(grain_cfg.xgboost_parameters, XGBoostParametersConfig)

    def test_settings_reject_per_grain_table_for_unknown_model(self):
        data = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        data["model"]["per_grain"]["not_a_model"] = {
            "xgboost_parameters": {
                "objective": "count:poisson",
                "eval_metric": "mae",
                "n_estimators": 10,
                "max_depth": 3,
                "learning_rate": 0.1,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "reg_lambda": 1.0,
                "tree_method": "hist",
                "enable_categorical": True,
                "random_state": 42,
                "n_jobs": -1,
            }
        }
        with self.assertRaises(ValidationError) as ctx:
            Settings(**data)
        self.assertIn("not_a_model", str(ctx.exception))
