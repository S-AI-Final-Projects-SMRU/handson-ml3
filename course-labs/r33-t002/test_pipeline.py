"""Easy-to-read offline unit tests for the R33-T002 deterministic split manifest."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from fixture import (
    DATASET_METADATA,
    EXPECTED_SPLIT_IDS,
    FIXED_SEED,
    SYNTHETIC_FIXTURE,
)
from pipeline import (
    build_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)


class TestDeterministicFormulaFixture(unittest.TestCase):
    def test_literal_six_row_formula_fixture(self):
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

    def test_fixture_is_explicitly_labelled_deterministic_formula_and_non_real(self):
        self.assertEqual(DATASET_METADATA["fixture_kind"], "deterministic formula fixture")
        self.assertTrue(DATASET_METADATA["is_synthetic"])
        self.assertFalse(DATASET_METADATA["is_real_dataset"])
        self.assertIn("pipeline verification", DATASET_METADATA["purpose"].lower())
        self.assertIn("not", DATASET_METADATA["performance_claim_warning"].lower())


class TestSplitManifest(unittest.TestCase):
    def test_exact_record_ids_and_repeatability(self):
        manifest_a = build_split_manifest(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
        manifest_b = build_split_manifest(SYNTHETIC_FIXTURE, seed=FIXED_SEED)

        self.assertEqual(manifest_a, manifest_b)
        self.assertEqual(manifest_a["splits"], EXPECTED_SPLIT_IDS)
        self.assertEqual(manifest_a["splits"]["train"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(manifest_a["splits"]["validation"], ["r5"])
        self.assertEqual(manifest_a["splits"]["test"], ["r6"])

        seen_ids = []
        for split_name in ("train", "validation", "test"):
            for rid in manifest_a["splits"][split_name]:
                self.assertNotIn(rid, seen_ids)
                seen_ids.append(rid)
        self.assertEqual(len(seen_ids), 6)

    def test_default_split_derives_from_data_without_hardcoding_r_ids(self):
        custom_rows = []
        custom_ids = ["a1", "a2", "a3", "a4", "a5", "a6"]
        for idx in range(len(custom_ids)):
            custom_rows.append(
                {
                    "record_id": custom_ids[idx],
                    "x1": idx,
                    "x2": 1,
                    "target": 2 * idx + 1,
                }
            )

        custom_a = build_split_manifest(custom_rows, seed=FIXED_SEED)
        custom_b = build_split_manifest(custom_rows, seed=FIXED_SEED)
        self.assertEqual(custom_a, custom_b)
        self.assertEqual(custom_a["splits"]["train"], ["a1", "a2", "a3", "a4"])
        self.assertEqual(custom_a["splits"]["validation"], ["a5"])
        self.assertEqual(custom_a["splits"]["test"], ["a6"])

    def test_write_split_manifest_writes_exact_ids_to_disk(self):
        manifest = build_split_manifest(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "split_manifest.json"
            written_path = write_split_manifest(manifest, out_file)
            loaded = json.loads(written_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, manifest)
            self.assertEqual(loaded["splits"], EXPECTED_SPLIT_IDS)

    def test_rejects_overlapping_record_ids(self):
        bad_splits = {
            "train": ["r1", "r2", "r3", "r4"],
            "validation": ["r2", "r5"],
            "test": ["r6"],
        }
        errors = validate_split_manifest(SYNTHETIC_FIXTURE, bad_splits)
        self.assertTrue(len(errors) > 0)
        self.assertIn("overlapping record_id", errors[0].lower())

        with self.assertRaises(ValueError):
            build_split_manifest(SYNTHETIC_FIXTURE, split_assignments=bad_splits)

    def test_preserves_and_enforces_group_and_user_isolation(self):
        grouped_rows = copy.deepcopy(SYNTHETIC_FIXTURE)
        grouped_rows[0]["group_id"] = "gA"
        grouped_rows[1]["group_id"] = "gA"
        grouped_rows[2]["group_id"] = "gB"
        grouped_rows[3]["group_id"] = "gB"
        grouped_rows[4]["group_id"] = "gC"
        grouped_rows[5]["group_id"] = "gD"

        grouped_manifest = build_split_manifest(grouped_rows, seed=FIXED_SEED)

        rows_by_id = {}
        for row in grouped_rows:
            rows_by_id[row["record_id"]] = row

        train_groups = set()
        val_groups = set()
        test_groups = set()
        for rid in grouped_manifest["splits"]["train"]:
            train_groups.add(rows_by_id[rid]["group_id"])
        for rid in grouped_manifest["splits"]["validation"]:
            val_groups.add(rows_by_id[rid]["group_id"])
        for rid in grouped_manifest["splits"]["test"]:
            test_groups.add(rows_by_id[rid]["group_id"])

        self.assertEqual(len(train_groups & val_groups), 0)
        self.assertEqual(len(train_groups & test_groups), 0)
        self.assertEqual(len(val_groups & test_groups), 0)

        leaking_group_splits = {
            "train": ["r1", "r3", "r4"],
            "validation": ["r2", "r5"],
            "test": ["r6"],
        }
        with self.assertRaises(ValueError):
            build_split_manifest(grouped_rows, split_assignments=leaking_group_splits)

        user_rows = copy.deepcopy(SYNTHETIC_FIXTURE)
        for idx in range(len(user_rows)):
            user_rows[idx]["user_id"] = "u" + str(idx + 1)
        user_rows[5]["user_id"] = "u1"

        leaking_user_splits = {
            "train": ["r1", "r2", "r3", "r4"],
            "validation": ["r5"],
            "test": ["r6"],
        }
        errors = validate_split_manifest(user_rows, leaking_user_splits)
        found_user_error = False
        for err in errors:
            if "overlapping user_id" in err.lower():
                found_user_error = True
        self.assertTrue(found_user_error)

    def test_chronological_time_series_passes_and_non_chronological_fails(self):
        time_rows = copy.deepcopy(SYNTHETIC_FIXTURE)
        for idx in range(len(time_rows)):
            time_rows[idx]["timestamp"] = 100 + idx

        ts_manifest = build_split_manifest(time_rows, seed=FIXED_SEED)
        self.assertEqual(ts_manifest["splits"]["train"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(ts_manifest["splits"]["validation"], ["r5"])
        self.assertEqual(ts_manifest["splits"]["test"], ["r6"])

        out_of_order_splits = {
            "train": ["r1", "r2", "r3", "r4"],
            "validation": ["r6"],
            "test": ["r5"],
        }
        with self.assertRaises(ValueError):
            build_split_manifest(time_rows, split_assignments=out_of_order_splits)

    def test_rejects_missing_or_invalid_schema_fields(self):
        bad_rows = copy.deepcopy(SYNTHETIC_FIXTURE)
        del bad_rows[2]["target"]
        bad_rows[0]["x1"] = "bad-number"
        with self.assertRaises(ValueError):
            build_split_manifest(bad_rows)


if __name__ == "__main__":
    unittest.main()

