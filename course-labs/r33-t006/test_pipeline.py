"""Easy-to-read offline unit tests for R33-T006 CPU image pipeline smoke test."""

import copy
import math
import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from fixture import (
    ALL_ZERO_IMAGE,
    DATASET_METADATA,
    FIXED_SEED,
    SYNTHETIC_FIXTURE,
    WHITE_DIAGONAL_IMAGE,
    split_records,
)
from pipeline import (
    MAX_EPOCHS,
    MAX_SAMPLES,
    MAX_UPDATE_STEPS,
    check_split_separation,
    run_smoke_pipeline,
    validate_image_records,
)


class TestSmokeFixtureAndSplits(unittest.TestCase):
    def test_literal_six_image_fixture_values_and_labels(self):
        validate_image_records(SYNTHETIC_FIXTURE)
        self.assertEqual(len(SYNTHETIC_FIXTURE), 6)

        zeros = 0
        diagonals = 0
        record_ids = []
        group_ids = []
        for row in SYNTHETIC_FIXTURE:
            record_ids.append(row["record_id"])
            group_ids.append(row["group_id"])
            if row["label"] == 0:
                self.assertEqual(row["pixels"], ALL_ZERO_IMAGE)
                zeros += 1
            elif row["label"] == 1:
                self.assertEqual(row["pixels"], WHITE_DIAGONAL_IMAGE)
                diagonals += 1

        self.assertEqual(zeros, 3)
        self.assertEqual(diagonals, 3)
        self.assertEqual(len(record_ids), len(set(record_ids)))
        self.assertEqual(len(group_ids), 6)

        self.assertTrue(DATASET_METADATA["is_synthetic"])
        self.assertFalse(DATASET_METADATA["is_real_dataset"])
        self.assertIn("cpu smoke fixture", DATASET_METADATA["fixture_kind"].lower())
        self.assertIn("pipeline verification", DATASET_METADATA["purpose"].lower())
        self.assertIn("not", DATASET_METADATA["performance_claim_warning"].lower())

    def test_explicit_train_validation_test_separation(self):
        splits = split_records(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
        check_split_separation(splits["train"], splits["validation"], splits["test"])
        self.assertEqual(len(splits["train"]), 4)
        self.assertEqual(len(splits["validation"]), 1)
        self.assertEqual(len(splits["test"]), 1)


class TestSmokePipeline(unittest.TestCase):
    def test_bounded_smoke_run_finite_outputs_shape_and_step_count(self):
        splits = split_records(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
        held_out = splits["validation"] + splits["test"]

        res_a = run_smoke_pipeline(splits["train"], held_out, epochs=1, max_steps=20, seed=FIXED_SEED)
        res_b = run_smoke_pipeline(splits["train"], held_out, epochs=1, max_steps=20, seed=FIXED_SEED)

        # Deterministic across runs with fixed seed
        self.assertEqual(res_a, res_b)

        # Bounded constraints & recorded step count
        self.assertEqual(res_a["epochs_run"], 1)
        self.assertTrue(res_a["epochs_run"] <= MAX_EPOCHS)
        self.assertEqual(res_a["step_count"], 4)
        self.assertTrue(1 <= res_a["step_count"] <= MAX_UPDATE_STEPS)
        self.assertTrue(res_a["train_sample_count"] + res_a["held_out_sample_count"] <= MAX_SAMPLES)

        # Finite loss & outputs
        self.assertTrue(math.isfinite(res_a["final_train_loss"]))
        self.assertTrue(math.isfinite(res_a["held_out_loss"]))
        self.assertTrue(res_a["all_outputs_finite"])

        # Expected shapes
        self.assertEqual(res_a["prediction_shape"], (2,))
        self.assertEqual(res_a["reconstruction_shape"], (2, 4, 4))
        for pred in res_a["predictions"]:
            self.assertIn(pred, (0, 1))
        for grid in res_a["reconstructions"]:
            self.assertEqual(len(grid), 4)
            for row in grid:
                self.assertEqual(len(row), 4)
                for cell in row:
                    self.assertTrue(math.isfinite(cell))

        # Explicitly labelled naive/smoke interface check (no real accuracy claim)
        self.assertFalse(res_a["asserts_useful_accuracy"])
        self.assertIn("naive", res_a["model_kind"].lower())

    def test_failure_cases_reject_excess_bounds_and_bad_data(self):
        splits = split_records(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
        held_out = splits["validation"] + splits["test"]

        # Exceeding max epochs (1) fails
        with self.assertRaises(ValueError):
            run_smoke_pipeline(splits["train"], held_out, epochs=2, max_steps=20)

        # Exceeding max update steps (20) fails
        with self.assertRaises(ValueError):
            run_smoke_pipeline(splits["train"], held_out, epochs=1, max_steps=21)

        # Exceeding max samples (32) fails
        too_many = []
        for idx in range(33):
            row = copy.deepcopy(SYNTHETIC_FIXTURE[0])
            row["record_id"] = "extra-" + str(idx)
            row["group_id"] = "extra-grp-" + str(idx)
            too_many.append(row)
        with self.assertRaises(ValueError):
            validate_image_records(too_many)

        # Bad pixel shape or out-of-range pixel fails
        bad_shape = copy.deepcopy(splits["train"])
        bad_shape[0]["pixels"] = [[0, 0], [0, 0]]
        with self.assertRaises(ValueError):
            validate_image_records(bad_shape)

        bad_pixel = copy.deepcopy(splits["train"])
        bad_pixel[0]["pixels"][0][0] = 300
        with self.assertRaises(ValueError):
            validate_image_records(bad_pixel)

        # Overlapping record_id between train and held-out fails
        overlapping_held_out = copy.deepcopy(held_out)
        overlapping_held_out[0]["record_id"] = splits["train"][0]["record_id"]
        with self.assertRaises(ValueError):
            run_smoke_pipeline(splits["train"], overlapping_held_out)


if __name__ == "__main__":
    unittest.main()
