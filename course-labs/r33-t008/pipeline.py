"""Simple regression error-analysis report builder for R33-T008.

Reports failing predictions with (record_id, expected, predicted, reason) and
computes aggregate counts that strictly match the detailed error rows.
"""

import math

from fixture import SYNTHETIC_FIXTURE, split_records

REQUIRED_FIELDS = ("record_id", "x1", "x2", "target")


def is_finite_number(value):
    """Return True if value is a finite int or float (excluding bool/NaN/inf)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_records(records):
    """Validate that records match (record_id, x1, x2, target) with unique IDs."""
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ValueError("Records must be a non-empty list.")

    seen_ids = []
    for idx in range(len(records)):
        row = records[idx]
        if not isinstance(row, dict):
            raise ValueError("Row " + str(idx) + " must be a dictionary.")

        for field in REQUIRED_FIELDS:
            if field not in row:
                raise ValueError("Row " + str(idx) + " is missing field '" + field + "'.")

        rid = row["record_id"]
        if not isinstance(rid, str) or rid.strip() == "":
            raise ValueError("Row " + str(idx) + " has invalid record_id.")
        if rid in seen_ids:
            raise ValueError("Duplicate record_id: '" + rid + "'.")
        seen_ids.append(rid)

        for num_field in ("x1", "x2", "target"):
            if not is_finite_number(row[num_field]):
                raise ValueError("Row " + str(idx) + " has invalid number in '" + num_field + "'.")


def fit_train_only_linear_model(train_records):
    """Fit target = slope_x1 * x1 + intercept using training rows only."""
    validate_records(train_records)

    x_vals = [float(r["x1"]) for r in train_records]
    y_vals = [float(r["target"]) for r in train_records]

    mean_x = sum(x_vals) / len(x_vals)
    mean_y = sum(y_vals) / len(y_vals)

    sxx = 0.0
    sxy = 0.0
    for i in range(len(x_vals)):
        dx = x_vals[i] - mean_x
        dy = y_vals[i] - mean_y
        sxx += dx * dx
        sxy += dx * dy

    if sxx == 0.0:
        slope = 0.0
    else:
        slope = sxy / sxx
    intercept = mean_y - slope * mean_x

    return {
        "slope_x1": float(slope),
        "intercept": float(intercept),
        "train_record_ids": [r["record_id"] for r in train_records],
    }


def predict_records(model, records, override_predictions=None):
    """Predict target values for records, optionally injecting overrides by record_id."""
    validate_records(records)

    record_ids = [r["record_id"] for r in records]
    overrides = {}
    if override_predictions is not None:
        if not isinstance(override_predictions, dict):
            raise ValueError("override_predictions must be a dictionary.")
        for rid in override_predictions:
            if rid not in record_ids:
                raise ValueError("Unknown record_id in override_predictions: '" + str(rid) + "'.")
        overrides = dict(override_predictions)

    predictions = []
    for row in records:
        rid = row["record_id"]
        if rid in overrides:
            predictions.append(overrides[rid])
        else:
            pred = model["slope_x1"] * float(row["x1"]) + model["intercept"]
            predictions.append(float(pred))
    return predictions


def categorize_error_reason(expected, predicted, tolerance=1e-9):
    """Return a reason category string if prediction is wrong, or None if correct."""
    if not is_finite_number(predicted):
        return "non_finite_prediction"

    residual = float(predicted) - float(expected)
    if abs(residual) <= tolerance:
        return None
    if residual > tolerance:
        return "over_prediction"
    return "under_prediction"


def build_error_analysis_report(records, predictions, tolerance=1e-9):
    """Build an error-analysis report listing only wrong predictions."""
    validate_records(records)
    if not is_finite_number(tolerance) or float(tolerance) < 0.0:
        raise ValueError("tolerance must be a non-negative finite number.")
    if not isinstance(predictions, (list, tuple)) or len(predictions) != len(records):
        raise ValueError("predictions must match the number of records.")

    error_rows = []
    reason_counts = {}
    correct_count = 0

    for idx in range(len(records)):
        row = records[idx]
        expected = float(row["target"])
        predicted = predictions[idx]
        reason = categorize_error_reason(expected, predicted, tolerance=float(tolerance))

        if reason is None:
            correct_count += 1
            continue

        if is_finite_number(predicted):
            pred_out = float(predicted)
            residual = float(predicted) - expected
        else:
            pred_out = predicted
            residual = None

        error_rows.append(
            {
                "record_id": row["record_id"],
                "expected": expected,
                "predicted": pred_out,
                "residual": residual,
                "reason": reason,
            }
        )
        if reason not in reason_counts:
            reason_counts[reason] = 0
        reason_counts[reason] = reason_counts[reason] + 1

    return {
        "is_synthetic": True,
        "purpose": "pipeline verification only",
        "tolerance": float(tolerance),
        "total_records": len(records),
        "correct_count": correct_count,
        "error_count": len(error_rows),
        "reason_counts": reason_counts,
        "error_rows": error_rows,
    }


def run_error_analysis_smoke(
    records=SYNTHETIC_FIXTURE,
    wrong_record_id="r6",
    wrong_prediction=20.0,
):
    """Fit on train, evaluate held-out records with one deliberate wrong prediction."""
    splits = split_records(records)
    model = fit_train_only_linear_model(splits["train"])
    held_out = splits["validation"] + splits["test"]

    predictions = predict_records(
        model,
        held_out,
        override_predictions={wrong_record_id: wrong_prediction},
    )
    report = build_error_analysis_report(held_out, predictions)
    return {
        "model": model,
        "held_out_record_ids": [r["record_id"] for r in held_out],
        "predictions": predictions,
        "report": report,
    }
