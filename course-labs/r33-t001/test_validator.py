"""Easy-to-read unit tests for the R33-T001 schema validator and fixture."""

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
from validator import validate_records, validate_tensor_batch


class TestSyntheticFixtureAndSplit(unittest.TestCase):
    def test_literal_eight_row_fixture_values(self):
        self.assertEqual(len(SYNTHETIC_FIXTURE), 8)

        x1_values = []
        x2_values = []
        label_values = []
        record_ids = []
        for row in SYNTHETIC_FIXTURE:
            x1_values.append(row["x1"])
            x2_values.append(row["x2"])
            label_values.append(row["label"])
            record_ids.append(row["record_id"])

        self.assertEqual(x1_values, [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(x2_values, [1, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(label_values, [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(len(record_ids), len(set(record_ids)))

    def test_synthetic_fixture_is_explicitly_labelled_non_real(self):
        self.assertTrue(DATASET_METADATA["is_synthetic"])
        self.assertFalse(DATASET_METADATA["is_real_mnist"])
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
            rows = split_a[split_name]
            zeros = 0
            ones = 0
            for r in rows:
                if r["label"] == 0:
                    zeros += 1
                elif r["label"] == 1:
                    ones += 1
            self.assertEqual(zeros, ones)

        # Check no record_id or group_id appears in more than one split
        seen_ids = []
        for split_name in ("train", "validation", "test"):
            for r in split_a[split_name]:
                self.assertNotIn(r["record_id"], seen_ids)
                seen_ids.append(r["record_id"])
        self.assertEqual(len(seen_ids), 8)

        train_groups = set(r["group_id"] for r in split_a["train"])
        val_groups = set(r["group_id"] for r in split_a["validation"])
        test_groups = set(r["group_id"] for r in split_a["test"])
        self.assertEqual(len(train_groups & val_groups), 0)
        self.assertEqual(len(train_groups & test_groups), 0)
        self.assertEqual(len(val_groups & test_groups), 0)


class TestSchemaValidator(unittest.TestCase):
    def make_fixture_copy(self):
        return copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_valid_fixture_passes(self):
        result = validate_records(SYNTHETIC_FIXTURE)
        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_records"], 8)
        self.assertEqual(result["valid_records"], 8)
        self.assertEqual(result["errors"], [])

    def test_valid_fixture_with_matching_feature_tensor_passes(self):
        tensor = []
        for row in SYNTHETIC_FIXTURE:
            tensor.append([row["x1"], row["x2"]])

        result = validate_records(SYNTHETIC_FIXTURE, feature_tensor=tensor)
        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_records"], 8)
        self.assertEqual(result["valid_records"], 8)
        self.assertEqual(result["errors"], [])

    def test_missing_ids_fail_with_specific_fields_and_reasons(self):
        rows = self.make_fixture_copy()
        del rows[1]["record_id"]
        rows[2]["group_id"] = None

        result = validate_records(rows)
        self.assertFalse(result["is_valid"])
        self.assertEqual(result["total_records"], 8)
        self.assertEqual(result["valid_records"], 6)
        self.assertEqual(len(result["errors"]), 2)

        err1 = result["errors"][0]
        self.assertEqual(err1["row_index"], 1)
        self.assertIsNone(err1["record_id"])
        self.assertEqual(err1["field"], "record_id")
        self.assertIn("missing", err1["reason"].lower())

        err2 = result["errors"][1]
        self.assertEqual(err2["row_index"], 2)
        self.assertEqual(err2["record_id"], "rec-03")
        self.assertEqual(err2["field"], "group_id")
        self.assertIn("missing", err2["reason"].lower())

    def test_duplicate_record_id_fails_with_specific_reason(self):
        rows = self.make_fixture_copy()
        rows[5]["record_id"] = "rec-01"

        result = validate_records(rows)
        self.assertFalse(result["is_valid"])
        self.assertEqual(len(result["errors"]), 1)

        err = result["errors"][0]
        self.assertEqual(err["row_index"], 5)
        self.assertEqual(err["record_id"], "rec-01")
        self.assertEqual(err["field"], "record_id")
        self.assertIn("duplicate", err["reason"].lower())

    def test_malformed_text_fails_with_specific_reason(self):
        rows = self.make_fixture_copy()
        rows[0]["record_id"] = "   "
        rows[3]["group_id"] = 404
        rows[4]["group_id"] = "grp-01\n"
        rows[5]["group_id"] = " grp-02"

        result = validate_records(rows)
        self.assertFalse(result["is_valid"])
        self.assertEqual(len(result["errors"]), 4)

        self.assertEqual(result["errors"][0]["field"], "record_id")
        self.assertEqual(result["errors"][1]["field"], "group_id")
        self.assertIn("malformed text", result["errors"][1]["reason"].lower())
        self.assertIn("control", result["errors"][2]["reason"].lower())
        self.assertIn("spaces", result["errors"][3]["reason"].lower())

    def test_malformed_numeric_data_fails_with_specific_reason(self):
        rows = self.make_fixture_copy()
        rows[0]["x1"] = "not-a-number"
        rows[1]["x2"] = float("nan")
        rows[2]["x1"] = float("inf")
        rows[3]["x2"] = True
        rows[4]["label"] = 0.5
        rows[5]["label"] = 2

        result = validate_records(rows)
        self.assertFalse(result["is_valid"])
        self.assertEqual(result["total_records"], 8)
        self.assertEqual(result["valid_records"], 2)
        self.assertEqual(len(result["errors"]), 6)

        self.assertEqual(result["errors"][0]["field"], "x1")
        self.assertIn("malformed numeric", result["errors"][0]["reason"].lower())
        self.assertEqual(result["errors"][1]["field"], "x2")
        self.assertIn("nan", result["errors"][1]["reason"].lower())
        self.assertEqual(result["errors"][2]["field"], "x1")
        self.assertIn("nan or infinity", result["errors"][2]["reason"].lower())
        self.assertEqual(result["errors"][3]["field"], "x2")
        self.assertIn("bool", result["errors"][3]["reason"].lower())
        self.assertEqual(result["errors"][4]["field"], "label")
        self.assertIn("malformed numeric", result["errors"][4]["reason"].lower())
        self.assertEqual(result["errors"][5]["field"], "label")
        self.assertIn("invalid label", result["errors"][5]["reason"].lower())

    def test_malformed_tensor_data_fails_with_specific_reason(self):
        rows = self.make_fixture_copy()
        rows[0]["x1"] = [0, 1]
        rows[1]["tensor"] = [1]
        rows[2]["tensor"] = [2, "bad"]

        result = validate_records(rows)
        self.assertFalse(result["is_valid"])
        self.assertEqual(len(result["errors"]), 3)
        self.assertEqual(result["errors"][0]["record_id"], "rec-01")
        self.assertEqual(result["errors"][0]["field"], "x1")
        self.assertIn("tensor", result["errors"][0]["reason"].lower())
        self.assertEqual(result["errors"][1]["record_id"], "rec-02")
        self.assertEqual(result["errors"][1]["field"], "tensor")
        self.assertIn("length 2", result["errors"][1]["reason"].lower())
        self.assertEqual(result["errors"][2]["record_id"], "rec-03")
        self.assertEqual(result["errors"][2]["field"], "tensor")
        self.assertIn("malformed numeric", result["errors"][2]["reason"].lower())

        bad_batch = []
        for row in SYNTHETIC_FIXTURE:
            bad_batch.append([row["x1"], row["x2"]])
        bad_batch[3] = [3]
        bad_batch[6] = [6, float("nan")]

        batch_result = validate_records(SYNTHETIC_FIXTURE, feature_tensor=bad_batch)
        self.assertFalse(batch_result["is_valid"])
        self.assertEqual(len(batch_result["errors"]), 2)
        self.assertEqual(batch_result["errors"][0]["record_id"], "rec-04")
        self.assertIn("width 2", batch_result["errors"][0]["reason"].lower())
        self.assertEqual(batch_result["errors"][1]["record_id"], "rec-07")
        self.assertIn("nan", batch_result["errors"][1]["reason"].lower())

        empty_errors = validate_tensor_batch([])
        self.assertEqual(len(empty_errors), 1)
        self.assertIn("empty", empty_errors[0]["reason"].lower())

    def test_no_silent_dropping_across_multiple_invalid_records(self):
        rows = self.make_fixture_copy()
        rows[0]["x1"] = "bad"
        rows[7]["x2"] = None

        result = validate_records(rows)
        self.assertFalse(result["is_valid"])
        self.assertEqual(result["total_records"], 8)
        self.assertEqual(result["valid_records"], 6)

        reported_ids = []
        for err in result["errors"]:
            reported_ids.append(err["record_id"])
        self.assertEqual(reported_ids, ["rec-01", "rec-08"])


if __name__ == "__main__":
    unittest.main()
