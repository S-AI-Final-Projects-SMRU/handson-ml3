"""Easy-to-read offline unit tests for R33-T009 robustness fixture."""

import copy
import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from fixture import (
    DATASET_METADATA,
    FIXED_SEED,
    FIXED_STRATIFIED_SPLIT,
    SYNTHETIC_FIXTURE,
    build_stratified_split,
)
from pipeline import (
    evaluate_order_invariance,
    fit_threshold_classifier,
    permute_records_safely,
    predict_aligned_by_id,
    validate_records,
)


class TestSyntheticFixtureAndSplit(unittest.TestCase):
    def test_literal_eight_row_fixture_and_metadata(self):
        validate_records(SYNTHETIC_FIXTURE)
        self.assertEqual(len(SYNTHETIC_FIXTURE), 8)
        self.assertEqual([r["x1"] for r in SYNTHETIC_FIXTURE], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([r["x2"] for r in SYNTHETIC_FIXTURE], [1] * 8)
        self.assertEqual([r["label"] for r in SYNTHETIC_FIXTURE], [0, 0, 0, 0, 1, 1, 1, 1])

        record_ids = [r["record_id"] for r in SYNTHETIC_FIXTURE]
        self.assertEqual(len(record_ids), len(set(record_ids)))

        self.assertTrue(DATASET_METADATA["is_synthetic"])
        self.assertFalse(DATASET_METADATA["is_real_dataset"])
        self.assertFalse(DATASET_METADATA["claims_broad_adversarial_robustness"])
        self.assertIn("pipeline verification", DATASET_METADATA["purpose"].lower())
        self.assertIn("not", DATASET_METADATA["performance_claim_warning"].lower())

    def test_fixed_stratified_split_is_deterministic_disjoint_and_balanced(self):
        split_a = build_stratified_split(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
        split_b = build_stratified_split(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
        self.assertEqual(split_a, split_b)
        self.assertEqual(split_a, FIXED_STRATIFIED_SPLIT)

        self.assertEqual(len(split_a["train"]), 4)
        self.assertEqual(len(split_a["validation"]), 2)
        self.assertEqual(len(split_a["test"]), 2)

        for split_name in ("train", "validation", "test"):
            zeros = sum(1 for r in split_a[split_name] if r["label"] == 0)
            ones = sum(1 for r in split_a[split_name] if r["label"] == 1)
            self.assertEqual(zeros, ones)

        # Verify stratification works per class even with all-unique, unpaired group_ids
        unpaired_rows = copy.deepcopy(SYNTHETIC_FIXTURE)
        for idx, row in enumerate(unpaired_rows):
            row["group_id"] = "solo-grp-" + str(idx)
        unpaired_split = build_stratified_split(unpaired_rows, seed=FIXED_SEED + 1)
        for split_name in ("train", "validation", "test"):
            zeros = sum(1 for r in unpaired_split[split_name] if r["label"] == 0)
            ones = sum(1 for r in unpaired_split[split_name] if r["label"] == 1)
            self.assertEqual(zeros, ones)


class TestRobustnessProperty(unittest.TestCase):
    def test_record_order_permutation_preserves_result_after_id_alignment(self):
        splits = FIXED_STRATIFIED_SPLIT
        held_out = splits["validation"] + splits["test"]

        res = evaluate_order_invariance(splits["train"], held_out, seed=FIXED_SEED)
        self.assertTrue(res["preserved_after_id_alignment"])
        self.assertFalse(res["claims_broad_adversarial_robustness"])
        self.assertEqual(res["original_predictions_by_id"], res["permuted_predictions_by_id"])
        self.assertEqual(res["original_accuracy"], res["permuted_accuracy"])
        self.assertEqual(res["original_accuracy"], 1.0)

    def test_time_order_must_not_be_randomized(self):
        timed_rows = copy.deepcopy(SYNTHETIC_FIXTURE)
        for idx in range(len(timed_rows)):
            timed_rows[idx]["timestamp"] = 100 + idx

        with self.assertRaises(ValueError):
            permute_records_safely(timed_rows, seed=FIXED_SEED)

    def test_unsupported_inputs_are_rejected(self):
        splits = FIXED_STRATIFIED_SPLIT
        model = fit_threshold_classifier(splits["train"])

        # 1. Missing field fails
        missing_field_rows = copy.deepcopy(splits["test"])
        del missing_field_rows[0]["x2"]
        with self.assertRaises(ValueError):
            predict_aligned_by_id(model, missing_field_rows)

        # 2. Unseen category/token in feature or label fails
        unseen_feature_token = copy.deepcopy(splits["test"])
        unseen_feature_token[0]["x1"] = "unseen_token"
        with self.assertRaises(ValueError):
            predict_aligned_by_id(model, unseen_feature_token)

        unseen_label_token = copy.deepcopy(splits["test"])
        unseen_label_token[0]["label"] = "unseen_class"
        with self.assertRaises(ValueError):
            predict_aligned_by_id(model, unseen_label_token)

        # 3. Shape mismatch in raw_feature_matrix (3 columns instead of 2) fails
        bad_shape_matrix = [[3, 1, 999], [7, 1, 999]]
        with self.assertRaises(ValueError):
            predict_aligned_by_id(model, splits["test"], raw_feature_matrix=bad_shape_matrix)


if __name__ == "__main__":
    unittest.main()
