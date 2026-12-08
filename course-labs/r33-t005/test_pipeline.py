"""Easy-to-read offline unit tests for R33-T005 train-only preprocessing."""

import copy
import math
import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from fixture import DATASET_METADATA, SYNTHETIC_FIXTURE, split_records
from pipeline import TrainOnlyScaler, check_no_contamination


class TestSyntheticFixtureAndSplits(unittest.TestCase):
    def test_literal_six_row_formula_fixture_and_metadata(self):
        self.assertEqual(len(SYNTHETIC_FIXTURE), 6)

        record_ids = []
        x1_values = []
        x2_values = []
        targets = []
        for row in SYNTHETIC_FIXTURE:
            record_ids.append(row["record_id"])
            x1_values.append(row["x1"])
            x2_values.append(row["x2"])
            targets.append(row["target"])
            self.assertEqual(row["target"], 2 * row["x1"] + 1)

        self.assertEqual(record_ids, ["r1", "r2", "r3", "r4", "r5", "r6"])
        self.assertEqual(x1_values, [0, 1, 2, 3, 4, 5])
        self.assertEqual(x2_values, [1, 1, 1, 1, 1, 1])
        self.assertEqual(targets, [1, 3, 5, 7, 9, 11])

        self.assertEqual(DATASET_METADATA["fixture_kind"], "deterministic formula fixture")
        self.assertTrue(DATASET_METADATA["is_synthetic"])
        self.assertFalse(DATASET_METADATA["is_real_dataset"])
        self.assertIn("pipeline verification", DATASET_METADATA["purpose"].lower())
        self.assertIn("not", DATASET_METADATA["performance_claim_warning"].lower())

    def test_explicit_train_validation_test_separation(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        train_ids = [r["record_id"] for r in splits["train"]]
        val_ids = [r["record_id"] for r in splits["validation"]]
        test_ids = [r["record_id"] for r in splits["test"]]

        self.assertEqual(train_ids, ["r1", "r2", "r3", "r4"])
        self.assertEqual(val_ids, ["r5"])
        self.assertEqual(test_ids, ["r6"])


class TestTrainOnlyScaler(unittest.TestCase):
    def test_concrete_values_dtype_feature_order_and_shape(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        held_out = splits["validation"] + splits["test"]

        scaler = TrainOnlyScaler()
        scaler.fit(splits["train"], held_out_records=held_out)
        params = scaler.get_params()

        # Train x1 = [0,1,2,3] -> mean = 1.5, std = sqrt(1.25)
        # Train x2 = [1,1,1,1] -> mean = 1.0, std = 0 -> safe scale = 1.0
        expected_std_x1 = math.sqrt(1.25)
        self.assertEqual(params["feature_names"], ["x1", "x2"])
        self.assertAlmostEqual(params["means"]["x1"], 1.5)
        self.assertAlmostEqual(params["stds"]["x1"], expected_std_x1)
        self.assertAlmostEqual(params["means"]["x2"], 1.0)
        self.assertAlmostEqual(params["stds"]["x2"], 1.0)

        train_out = scaler.transform(splits["train"])
        val_out = scaler.transform(splits["validation"])
        test_out = scaler.transform(splits["test"])

        # Assert shape, dtype, and feature order
        self.assertEqual(train_out["shape"], (4, 2))
        self.assertEqual(val_out["shape"], (1, 2))
        self.assertEqual(test_out["shape"], (1, 2))
        self.assertEqual(train_out["dtype"], "float")
        self.assertEqual(train_out["feature_names"], ["x1", "x2"])

        for matrix in (train_out["values"], val_out["values"], test_out["values"]):
            for row in matrix:
                self.assertEqual(len(row), 2)
                for cell in row:
                    self.assertIs(type(cell), float)

        # Assert concrete transformed values
        expected_train_x1 = [
            (0 - 1.5) / expected_std_x1,
            (1 - 1.5) / expected_std_x1,
            (2 - 1.5) / expected_std_x1,
            (3 - 1.5) / expected_std_x1,
        ]
        for idx in range(4):
            self.assertAlmostEqual(train_out["values"][idx][0], expected_train_x1[idx])
            self.assertAlmostEqual(train_out["values"][idx][1], 0.0)

        self.assertAlmostEqual(val_out["values"][0][0], (4 - 1.5) / expected_std_x1)
        self.assertAlmostEqual(val_out["values"][0][1], 0.0)
        self.assertAlmostEqual(test_out["values"][0][0], (5 - 1.5) / expected_std_x1)
        self.assertAlmostEqual(test_out["values"][0][1], 0.0)

    def test_transform_cannot_fit_or_alter_params_on_held_out_input(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        scaler = TrainOnlyScaler().fit(splits["train"])
        params_before = copy.deepcopy(scaler.get_params())

        # Transform extreme held-out values and a missing value (None)
        extreme_held_out = [
            {"record_id": "r5", "x1": 1000, "x2": 500, "target": 9},
            {"record_id": "r6", "x1": None, "x2": float("nan"), "target": 11},
        ]
        out = scaler.transform(extreme_held_out)
        params_after = scaler.get_params()

        # Public transform() must leave fitted parameters completely untouched
        self.assertEqual(params_before, params_after)
        # Missing values in held-out r6 are imputed using training means (1.5, 1.0) -> 0.0 scaled
        self.assertAlmostEqual(out["values"][1][0], 0.0)
        self.assertAlmostEqual(out["values"][1][1], 0.0)

        # Public transform() before fit() must fail
        unfitted = TrainOnlyScaler()
        with self.assertRaises(ValueError):
            unfitted.transform(splits["test"])

    def test_deliberate_contamination_and_bad_inputs_are_rejected(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        held_out = splits["validation"] + splits["test"]

        # Deliberate contamination: sneak held-out r6 into training rows
        contaminated_train = copy.deepcopy(splits["train"])
        contaminated_train.append(copy.deepcopy(splits["test"][0]))

        with self.assertRaises(ValueError):
            check_no_contamination(contaminated_train, held_out)

        scaler = TrainOnlyScaler()
        with self.assertRaises(ValueError):
            scaler.fit(contaminated_train, held_out_records=held_out)

        # Invalid numeric type (string / bool) and all-missing training column must fail
        bad_num_rows = copy.deepcopy(splits["train"])
        bad_num_rows[0]["x1"] = "not-a-number"
        with self.assertRaises(ValueError):
            TrainOnlyScaler().fit(bad_num_rows)

        all_missing_rows = copy.deepcopy(splits["train"])
        for row in all_missing_rows:
            row["x1"] = None
        with self.assertRaises(ValueError):
            TrainOnlyScaler().fit(all_missing_rows)


if __name__ == "__main__":
    unittest.main()
