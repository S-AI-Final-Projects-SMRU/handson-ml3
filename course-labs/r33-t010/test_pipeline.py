"""Easy-to-read offline unit tests for R33-T010 safe save/reload pipeline."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from fixture import DATASET_METADATA, FIXED_SEED, SYNTHETIC_FIXTURE, split_records
from pipeline import (
    DEFAULT_TOLERANCE,
    compare_predictions_within_tolerance,
    fit_cleaning_regression,
    load_artifact_json,
    predict_with_artifact,
    save_artifact_json,
)


class TestSyntheticFixtureAndSplits(unittest.TestCase):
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

    def test_explicit_train_validation_test_separation(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        self.assertEqual([r["record_id"] for r in splits["train"]], ["r1", "r2", "r3", "r4"])
        self.assertEqual([r["record_id"] for r in splits["validation"]], ["r5"])
        self.assertEqual([r["record_id"] for r in splits["test"]], ["r6"])


class TestSaveReloadInference(unittest.TestCase):
    def test_before_after_predictions_agree_without_training_data_or_creds(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        artifact = fit_cleaning_regression(splits["train"], seed=FIXED_SEED)

        self.assertFalse(artifact["requires_training_data_at_inference"])
        self.assertFalse(artifact["requires_credentials"])

        # Inference inputs do NOT contain target or training rows
        inference_rows = [
            {"record_id": "r5", "x1": 4, "x2": 1},
            {"record_id": "r6", "x1": 5, "x2": 1},
            {"record_id": "r-missing", "x1": None, "x2": 1},
        ]
        before_preds = predict_with_artifact(artifact, inference_rows)

        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact_path = Path(tmp_dir) / "model_artifact.json"
            save_artifact_json(artifact, artifact_path)
            reloaded = load_artifact_json(artifact_path)

        after_preds = predict_with_artifact(reloaded, inference_rows)
        cmp_res = compare_predictions_within_tolerance(
            before_preds, after_preds, tolerance=DEFAULT_TOLERANCE
        )
        self.assertTrue(cmp_res["within_tolerance"])
        self.assertEqual(cmp_res["max_abs_diff"], 0.0)

        # Concrete prediction values: r5->9.0, r6->11.0, missing x1->mean(1.5)->4.0
        self.assertEqual(after_preds[0]["prediction"], 9.0)
        self.assertEqual(after_preds[1]["prediction"], 11.0)
        self.assertEqual(after_preds[2]["prediction"], 4.0)

    def test_schema_version_mismatch_and_pickle_are_rejected(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        artifact = fit_cleaning_regression(splits["train"], seed=FIXED_SEED)

        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. Refusing untrusted pickle path
            pkl_path = Path(tmp_dir) / "unsafe.pkl"
            with self.assertRaises(ValueError):
                save_artifact_json(artifact, pkl_path)
            with self.assertRaises(ValueError):
                load_artifact_json(pkl_path)

            # 2. Schema version mismatch fails on load
            bad_ver_path = Path(tmp_dir) / "bad_version.json"
            bad_ver = copy.deepcopy(artifact)
            bad_ver["schema_version"] = "99.0"
            bad_ver_path.write_text(json.dumps(bad_ver), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_artifact_json(bad_ver_path)

            # 3. Feature schema mismatch fails on load
            bad_feat_path = Path(tmp_dir) / "bad_features.json"
            bad_feat = copy.deepcopy(artifact)
            bad_feat["feature_names"] = ["x2", "x1"]
            bad_feat_path.write_text(json.dumps(bad_feat), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_artifact_json(bad_feat_path)

    def test_inference_schema_failures_and_tolerance_mismatch(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        artifact = fit_cleaning_regression(splits["train"], seed=FIXED_SEED)

        # Missing feature x2 fails
        with self.assertRaises(ValueError):
            predict_with_artifact(artifact, [{"record_id": "r6", "x1": 5}])

        # Non-numeric string in x1 fails
        with self.assertRaises(ValueError):
            predict_with_artifact(artifact, [{"record_id": "r6", "x1": "bad", "x2": 1}])

        # Tolerance mismatch fails
        preds_a = [{"record_id": "r6", "prediction": 11.0}]
        preds_b = [{"record_id": "r6", "prediction": 11.5}]
        with self.assertRaises(ValueError):
            compare_predictions_within_tolerance(preds_a, preds_b, tolerance=DEFAULT_TOLERANCE)


if __name__ == "__main__":
    unittest.main()
