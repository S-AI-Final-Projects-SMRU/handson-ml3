"""Easy-to-read offline unit tests for R33-T008 error-analysis report."""

import copy
import sys
import unittest
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from fixture import DATASET_METADATA, SYNTHETIC_FIXTURE, split_records
from pipeline import (
    build_error_analysis_report,
    fit_train_only_linear_model,
    predict_records,
    run_error_analysis_smoke,
    validate_records,
)


class TestSyntheticFixtureAndSplits(unittest.TestCase):
    def test_literal_six_row_formula_fixture_and_metadata(self):
        validate_records(SYNTHETIC_FIXTURE)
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


class TestErrorAnalysisReport(unittest.TestCase):
    def test_injected_wrong_prediction_appears_and_correct_does_not(self):
        # Held-out rows are r5 (expected 9.0) and r6 (expected 11.0).
        # Inject wrong prediction 20.0 for r6; r5 keeps exact 9.0.
        outcome = run_error_analysis_smoke(
            SYNTHETIC_FIXTURE,
            wrong_record_id="r6",
            wrong_prediction=20.0,
        )
        report = outcome["report"]

        self.assertEqual(report["total_records"], 2)
        self.assertEqual(report["correct_count"], 1)
        self.assertEqual(report["error_count"], 1)
        self.assertEqual(report["reason_counts"], {"over_prediction": 1})
        self.assertEqual(len(report["error_rows"]), 1)

        err = report["error_rows"][0]
        self.assertEqual(err["record_id"], "r6")
        self.assertEqual(err["expected"], 11.0)
        self.assertEqual(err["predicted"], 20.0)
        self.assertEqual(err["residual"], 9.0)
        self.assertEqual(err["reason"], "over_prediction")

        # Confirm correct prediction r5 does not appear in error_rows
        reported_ids = [row["record_id"] for row in report["error_rows"]]
        self.assertNotIn("r5", reported_ids)

    def test_aggregate_counts_match_detailed_rows_across_reasons(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        train_rows = splits["train"]  # r1(1), r2(3), r3(5), r4(7)
        # r1 exact, r2 under-predicted, r3 over-predicted, r4 non-finite
        preds = [1.0, 0.0, 9.0, float("nan")]
        report = build_error_analysis_report(train_rows, preds)

        self.assertEqual(report["total_records"], 4)
        self.assertEqual(report["correct_count"], 1)
        self.assertEqual(report["error_count"], 3)
        self.assertEqual(len(report["error_rows"]), report["error_count"])

        # Sum of reason_counts must equal error_count and total_records == correct + errors
        self.assertEqual(sum(report["reason_counts"].values()), report["error_count"])
        self.assertEqual(report["correct_count"] + report["error_count"], report["total_records"])
        self.assertEqual(
            report["reason_counts"],
            {
                "under_prediction": 1,
                "over_prediction": 1,
                "non_finite_prediction": 1,
            },
        )
        self.assertEqual([r["record_id"] for r in report["error_rows"]], ["r2", "r3", "r4"])

    def test_all_correct_predictions_produce_empty_error_report(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        model = fit_train_only_linear_model(splits["train"])
        held_out = splits["validation"] + splits["test"]
        preds = predict_records(model, held_out)

        report = build_error_analysis_report(held_out, preds)
        self.assertEqual(report["correct_count"], 2)
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(report["reason_counts"], {})
        self.assertEqual(report["error_rows"], [])

    def test_failure_cases_reject_bad_inputs(self):
        splits = split_records(SYNTHETIC_FIXTURE)
        model = fit_train_only_linear_model(splits["train"])

        # Unknown override record_id fails
        with self.assertRaises(ValueError):
            predict_records(model, splits["test"], override_predictions={"r99": 5.0})

        # Prediction length mismatch fails
        with self.assertRaises(ValueError):
            build_error_analysis_report(splits["test"], [1.0, 2.0])

        # Negative tolerance fails
        with self.assertRaises(ValueError):
            build_error_analysis_report(splits["test"], [11.0], tolerance=-0.1)

        # Duplicate record_id in records fails
        dup_rows = copy.deepcopy(SYNTHETIC_FIXTURE)
        dup_rows[1]["record_id"] = "r1"
        with self.assertRaises(ValueError):
            validate_records(dup_rows)


if __name__ == "__main__":
    unittest.main()
