"""Easy-to-read offline unit tests for R33-T007 serializable configuration."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from fixture import DATASET_METADATA, FIXED_SEED, SYNTHETIC_FIXTURE
from pipeline import (
    build_default_config,
    fit_and_predict_from_config,
    load_config,
    save_config,
    validate_config,
)


class TestSyntheticFixture(unittest.TestCase):
    def test_literal_six_row_formula_fixture_and_metadata(self):
        self.assertEqual(len(SYNTHETIC_FIXTURE), 6)

        record_ids = []
        x1_vals = []
        x2_vals = []
        targets = []
        for row in SYNTHETIC_FIXTURE:
            record_ids.append(row["record_id"])
            x1_vals.append(row["x1"])
            x2_vals.append(row["x2"])
            targets.append(row["target"])
            self.assertEqual(row["target"], 2 * row["x1"] + 1)

        self.assertEqual(record_ids, ["r1", "r2", "r3", "r4", "r5", "r6"])
        self.assertEqual(x1_vals, [0, 1, 2, 3, 4, 5])
        self.assertEqual(x2_vals, [1, 1, 1, 1, 1, 1])
        self.assertEqual(targets, [1, 3, 5, 7, 9, 11])

        self.assertEqual(DATASET_METADATA["fixture_kind"], "deterministic formula fixture")
        self.assertTrue(DATASET_METADATA["is_synthetic"])
        self.assertFalse(DATASET_METADATA["is_real_dataset"])
        self.assertIn("pipeline verification", DATASET_METADATA["purpose"].lower())
        self.assertIn("not", DATASET_METADATA["performance_claim_warning"].lower())


class TestSerializableConfig(unittest.TestCase):
    def test_reloaded_config_reconstructs_same_split_and_predictions(self):
        cfg = build_default_config(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
        original_run = fit_and_predict_from_config(cfg, SYNTHETIC_FIXTURE)

        self.assertEqual(cfg["split_ids"]["train"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(cfg["split_ids"]["validation"], ["r5"])
        self.assertEqual(cfg["split_ids"]["test"], ["r6"])
        self.assertIn("python_version", cfg["environment"])
        self.assertIn("platform", cfg["environment"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg_path = Path(tmp_dir) / "config.json"
            save_config(cfg, cfg_path)
            reloaded_cfg = load_config(cfg_path, records=SYNTHETIC_FIXTURE)

        reloaded_run = fit_and_predict_from_config(reloaded_cfg, SYNTHETIC_FIXTURE)
        self.assertEqual(reloaded_cfg, cfg)
        self.assertEqual(reloaded_run, original_run)
        self.assertEqual(reloaded_run["predictions"]["validation"], [9.0])
        self.assertEqual(reloaded_run["predictions"]["test"], [11.0])

    def test_unknown_fields_are_rejected(self):
        bad_top = build_default_config(SYNTHETIC_FIXTURE)
        bad_top["unexpected_key"] = "oops"
        with self.assertRaises(ValueError):
            validate_config(bad_top)

        bad_algo = build_default_config(SYNTHETIC_FIXTURE)
        bad_algo["algorithm"]["unknown_param"] = 42
        with self.assertRaises(ValueError):
            validate_config(bad_algo)

    def test_contradictory_settings_are_rejected(self):
        # 1. ols_1d with non-zero l2_penalty is contradictory
        contradictory_algo = build_default_config(SYNTHETIC_FIXTURE)
        contradictory_algo["algorithm"]["l2_penalty"] = 0.5
        with self.assertRaises(ValueError):
            validate_config(contradictory_algo)

        # 2. Overlapping split IDs across train and test
        overlapping_splits = build_default_config(SYNTHETIC_FIXTURE)
        overlapping_splits["split_ids"]["test"] = ["r1", "r6"]
        with self.assertRaises(ValueError):
            validate_config(overlapping_splits, records=SYNTHETIC_FIXTURE)

        # 3. Duplicate feature in feature_ordering
        dup_features = build_default_config(SYNTHETIC_FIXTURE)
        dup_features["feature_ordering"] = ["x1", "x1"]
        with self.assertRaises(ValueError):
            validate_config(dup_features)

        # 4. Unsupported schema_version
        bad_version = build_default_config(SYNTHETIC_FIXTURE)
        bad_version["schema_version"] = "99.0"
        with self.assertRaises(ValueError):
            validate_config(bad_version)

    def test_incompatible_input_shape_is_rejected(self):
        cfg = build_default_config(SYNTHETIC_FIXTURE)

        # Missing feature x2 when feature_ordering expects ["x1", "x2"]
        missing_col_records = copy.deepcopy(SYNTHETIC_FIXTURE)
        del missing_col_records[0]["x2"]
        with self.assertRaises(ValueError):
            fit_and_predict_from_config(cfg, missing_col_records)

        # Wrong column count in raw_feature_matrix (3 instead of 2)
        wrong_shape_matrix = [[0, 1, 999], [1, 1, 999]]
        with self.assertRaises(ValueError):
            fit_and_predict_from_config(cfg, SYNTHETIC_FIXTURE, raw_feature_matrix=wrong_shape_matrix)


if __name__ == "__main__":
    unittest.main()
