"""Easy-to-read offline unit tests for R33-T004 classification evaluation."""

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
    cross_check_evaluation,
    evaluate_classification,
    validate_fixture_records,
)


class TestSyntheticFixtureAndStratifiedSplit(unittest.TestCase):
    def test_literal_eight_row_fixture_and_metadata(self):
        validate_fixture_records(SYNTHETIC_FIXTURE)
        self.assertEqual(len(SYNTHETIC_FIXTURE), 8)

        x1_values = []
        x2_values = []
        labels = []
        record_ids = []
        for row in SYNTHETIC_FIXTURE:
            x1_values.append(row["x1"])
            x2_values.append(row["x2"])
            labels.append(row["label"])
            record_ids.append(row["record_id"])

        self.assertEqual(x1_values, [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(x2_values, [1, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(labels, [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(len(record_ids), len(set(record_ids)))

        self.assertTrue(DATASET_METADATA["is_synthetic"])
        self.assertFalse(DATASET_METADATA["is_real_dataset"])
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
            zeros = 0
            ones = 0
            for row in split_a[split_name]:
                if row["label"] == 0:
                    zeros += 1
                else:
                    ones += 1
            self.assertEqual(zeros, ones)

        seen_ids = []
        for split_name in ("train", "validation", "test"):
            for row in split_a[split_name]:
                self.assertNotIn(row["record_id"], seen_ids)
                seen_ids.append(row["record_id"])
        self.assertEqual(len(seen_ids), 8)


class TestClassificationEvaluation(unittest.TestCase):
    def test_concrete_required_metric_example(self):
        # Required check: truth=[1,1,0,0], prediction=[1,0,1,0] -> precision=recall=0.5
        truth = [1, 1, 0, 0]
        prediction = [1, 0, 1, 0]

        for avg_mode in ("binary", "macro"):
            checked = cross_check_evaluation(truth, prediction, average=avg_mode)
            result = checked["primary"]
            self.assertTrue(checked["cross_check_passed"])
            self.assertEqual(result["precision"], 0.5)
            self.assertEqual(result["recall"], 0.5)
            self.assertEqual(result["f1"], 0.5)
            self.assertEqual(result["accuracy"], 0.5)
            self.assertFalse(result["zero_denominator"]["precision"])
            self.assertFalse(result["zero_denominator"]["recall"])

    def test_averaging_modes_binary_vs_macro_cross_check(self):
        # Imbalanced example where binary and macro differ:
        # Class 1: tp=1, fp=1, fn=0 -> P=0.5, R=1.0
        # Class 0: tp=2, fp=0, fn=1 -> P=1.0, R=2/3
        truth = [1, 0, 0, 0]
        prediction = [1, 1, 0, 0]

        bin_checked = cross_check_evaluation(truth, prediction, average="binary")
        self.assertEqual(bin_checked["primary"]["precision"], 0.5)
        self.assertEqual(bin_checked["primary"]["recall"], 1.0)

        macro_checked = cross_check_evaluation(truth, prediction, average="macro")
        self.assertAlmostEqual(macro_checked["primary"]["precision"], 0.75)
        self.assertAlmostEqual(macro_checked["primary"]["recall"], (1.0 + (2.0 / 3.0)) / 2.0)

    def test_zero_denominator_behavior_returns_zero_and_flags_safely(self):
        # Case 1: no predicted positives -> TP+FP = 0 -> precision=0.0, flagged True
        res_no_pred_pos = evaluate_classification([1, 1, 0, 0], [0, 0, 0, 0], average="binary")
        self.assertEqual(res_no_pred_pos["precision"], 0.0)
        self.assertEqual(res_no_pred_pos["recall"], 0.0)
        self.assertEqual(res_no_pred_pos["f1"], 0.0)
        self.assertTrue(res_no_pred_pos["zero_denominator"]["precision"])
        self.assertFalse(res_no_pred_pos["zero_denominator"]["recall"])
        self.assertTrue(res_no_pred_pos["zero_denominator"]["f1"])

        # Case 2: no actual positives -> TP+FN = 0 -> recall=0.0, flagged True
        res_no_true_pos = evaluate_classification([0, 0, 0, 0], [1, 0, 0, 0], average="binary")
        self.assertEqual(res_no_true_pos["precision"], 0.0)
        self.assertEqual(res_no_true_pos["recall"], 0.0)
        self.assertFalse(res_no_true_pos["zero_denominator"]["precision"])
        self.assertTrue(res_no_true_pos["zero_denominator"]["recall"])

        # Independent cross-check still matches on zero-denominator cases
        checked = cross_check_evaluation([1, 1, 0, 0], [0, 0, 0, 0], average="macro")
        self.assertTrue(checked["cross_check_passed"])

    def test_held_out_fixture_evaluation_smoke_check(self):
        held_out = FIXED_STRATIFIED_SPLIT["test"]
        truth = []
        for row in held_out:
            truth.append(row["label"])
        # Simple pipeline verification check with a fixed prediction
        prediction = [1, 0]
        checked = cross_check_evaluation(truth, prediction, average="binary")
        self.assertTrue(checked["cross_check_passed"])
        self.assertEqual(checked["primary"]["total"], 2)

    def test_failure_cases_raise_value_error(self):
        # Empty inputs
        with self.assertRaises(ValueError):
            evaluate_classification([], [])

        # Length mismatch
        with self.assertRaises(ValueError):
            evaluate_classification([1, 0], [1])

        # Invalid label (2 or bool)
        with self.assertRaises(ValueError):
            evaluate_classification([1, 2], [1, 0])
        with self.assertRaises(ValueError):
            evaluate_classification([True, False], [1, 0])

        # Invalid average mode
        with self.assertRaises(ValueError):
            evaluate_classification([1, 0], [1, 0], average="weighted")

        # Invalid fixture record (missing field / duplicate ID)
        bad_rows = copy.deepcopy(SYNTHETIC_FIXTURE)
        bad_rows[1]["record_id"] = bad_rows[0]["record_id"]
        with self.assertRaises(ValueError):
            validate_fixture_records(bad_rows)


if __name__ == "__main__":
    unittest.main()
