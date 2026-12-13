"""Easy-to-read offline unit tests for R33-T003 majority-class image baseline."""

import copy
import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from baseline import (
    check_split_separation,
    evaluate_baseline,
    fit_majority_baseline,
    predict_majority_baseline,
)
from fixture import (
    ALL_ZERO_IMAGE,
    DATASET_METADATA,
    SYNTHETIC_FIXTURE,
    WHITE_DIAGONAL_IMAGE,
    get_fixed_splits,
)


class TestSmokeFixtureAndSplits(unittest.TestCase):
    def test_literal_six_image_fixture_values(self):
        self.assertEqual(len(SYNTHETIC_FIXTURE), 6)

        zero_count = 0
        diag_count = 0
        record_ids = []
        group_ids = []

        for row in SYNTHETIC_FIXTURE:
            record_ids.append(row["record_id"])
            group_ids.append(row["group_id"])
            if row["label"] == 0:
                self.assertEqual(row["pixels"], ALL_ZERO_IMAGE)
                zero_count += 1
            elif row["label"] == 1:
                self.assertEqual(row["pixels"], WHITE_DIAGONAL_IMAGE)
                diag_count += 1

        self.assertEqual(zero_count, 3)
        self.assertEqual(diag_count, 3)
        self.assertEqual(len(record_ids), len(set(record_ids)))
        self.assertEqual(len(group_ids), 6)

    def test_synthetic_fixture_labelled_pipeline_verification_only(self):
        self.assertTrue(DATASET_METADATA["is_synthetic"])
        self.assertFalse(DATASET_METADATA["is_real_dataset"])
        self.assertIn("cpu smoke fixture", DATASET_METADATA["fixture_kind"].lower())
        self.assertIn("pipeline verification", DATASET_METADATA["purpose"].lower())
        self.assertIn("not", DATASET_METADATA["performance_claim_warning"].lower())

    def test_train_validation_test_separation_is_explicit_and_disjoint(self):
        splits = get_fixed_splits(SYNTHETIC_FIXTURE)
        check_split_separation(splits["train"], splits["validation"], splits["test"])

        self.assertEqual(len(splits["train"]), 3)
        self.assertEqual(len(splits["validation"]), 1)
        self.assertEqual(len(splits["test"]), 2)


class TestMajorityBaseline(unittest.TestCase):
    def test_concrete_fit_on_train_and_eval_on_held_out_test(self):
        splits = get_fixed_splits(SYNTHETIC_FIXTURE)
        model = fit_majority_baseline(splits["train"])

        # Train has two 0s and one 1 -> majority_label must be 0
        self.assertEqual(model["model_type"], "majority_class")
        self.assertEqual(model["train_class_counts"], {0: 2, 1: 1})
        self.assertEqual(model["majority_label"], 0)

        # Held-out test has img-03 (0) and img-06 (1) -> predictions [0, 0], accuracy 0.5
        test_eval = evaluate_baseline(model, splits["test"])
        self.assertEqual(test_eval["predictions"], [0, 0])
        self.assertEqual(test_eval["actual_labels"], [0, 1])
        self.assertEqual(test_eval["accuracy"], 0.5)

        # Validation has img-05 (1) -> prediction [0], accuracy 0.0
        val_eval = evaluate_baseline(model, splits["validation"])
        self.assertEqual(val_eval["predictions"], [0])
        self.assertEqual(val_eval["accuracy"], 0.0)

    def test_baseline_uses_only_training_data(self):
        splits = get_fixed_splits(SYNTHETIC_FIXTURE)

        # Flipping held-out test labels must NOT change the fitted model
        altered_test = copy.deepcopy(splits["test"])
        altered_test[0]["label"] = 1
        model_a = fit_majority_baseline(splits["train"])
        preds_a = predict_majority_baseline(model_a, altered_test)
        self.assertEqual(model_a["majority_label"], 0)
        self.assertEqual(preds_a, [0, 0])

        # Changing train data so 1 is the majority MUST change the fitted model to 1
        train_majority_one = copy.deepcopy(splits["train"])
        train_majority_one[0]["label"] = 1
        model_b = fit_majority_baseline(train_majority_one)
        self.assertEqual(model_b["train_class_counts"], {0: 1, 1: 2})
        self.assertEqual(model_b["majority_label"], 1)

    def test_failure_cases_reject_invalid_inputs_and_split_leakage(self):
        splits = get_fixed_splits(SYNTHETIC_FIXTURE)

        # 1. Empty training data fails
        with self.assertRaises(ValueError):
            fit_majority_baseline([])

        # 2. Missing record_id or duplicate record_id fails
        bad_id_rows = copy.deepcopy(splits["train"])
        del bad_id_rows[0]["record_id"]
        with self.assertRaises(ValueError):
            fit_majority_baseline(bad_id_rows)

        dup_id_rows = copy.deepcopy(splits["train"])
        dup_id_rows[1]["record_id"] = dup_id_rows[0]["record_id"]
        with self.assertRaises(ValueError):
            fit_majority_baseline(dup_id_rows)

        # 3. Bad 4x4 pixel grid shape or out-of-range pixel value fails
        bad_shape_rows = copy.deepcopy(splits["train"])
        bad_shape_rows[0]["pixels"] = [[0, 0], [0, 0]]
        with self.assertRaises(ValueError):
            fit_majority_baseline(bad_shape_rows)

        bad_pixel_rows = copy.deepcopy(splits["train"])
        bad_pixel_rows[0]["pixels"][0][0] = 300
        with self.assertRaises(ValueError):
            fit_majority_baseline(bad_pixel_rows)

        # 4. Invalid label fails
        bad_label_rows = copy.deepcopy(splits["train"])
        bad_label_rows[0]["label"] = 2
        with self.assertRaises(ValueError):
            fit_majority_baseline(bad_label_rows)

        # 5. Group overlap between train and test fails split separation check
        leaking_test = copy.deepcopy(splits["test"])
        leaking_test[0]["group_id"] = splits["train"][0]["group_id"]
        with self.assertRaises(ValueError):
            check_split_separation(splits["train"], splits["validation"], leaking_test)


if __name__ == "__main__":
    unittest.main()
