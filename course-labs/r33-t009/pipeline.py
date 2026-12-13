"""Bounded interface robustness pipeline for R33-T009.

Stated robustness property:
- Valid transformation: record-order permutation (with stable record_ids) on
  non-temporal tabular records preserves identical predictions and accuracy
  after aligning by record_id.
- Time-order protection: records carrying 'timestamp' must NOT be randomized.
- Unsupported inputs rejected: missing field, unseen category/token, and input
  shape mismatch raise ValueError.

Note: This checks bounded interface robustness only, not broad adversarial robustness.
"""

import math
import random

from fixture import FIXED_SEED

REQUIRED_FIELDS = ("record_id", "group_id", "x1", "x2", "label")
ALLOWED_LABELS = (0, 1)


def is_finite_number(value):
    """Return True if value is a finite int or float (excluding bool/NaN/inf)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_records(records):
    """Validate required fields, unique IDs, numeric features, and binary labels."""
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ValueError("Records must be a non-empty list.")

    seen_ids = []
    for idx in range(len(records)):
        row = records[idx]
        if not isinstance(row, dict):
            raise ValueError("Row " + str(idx) + " must be a dictionary.")

        for field in REQUIRED_FIELDS:
            if field not in row:
                raise ValueError("Missing required field '" + field + "' at row " + str(idx) + ".")

        rid = row["record_id"]
        if not isinstance(rid, str) or rid.strip() == "":
            raise ValueError("Invalid record_id at row " + str(idx) + ".")
        if rid in seen_ids:
            raise ValueError("Duplicate record_id: '" + rid + "'.")
        seen_ids.append(rid)

        gid = row["group_id"]
        if not isinstance(gid, str) or gid.strip() == "":
            raise ValueError("Invalid group_id at row " + str(idx) + ".")

        for num_field in ("x1", "x2"):
            val = row[num_field]
            if not is_finite_number(val):
                raise ValueError(
                    "Unsupported/unseen token or non-numeric value in '"
                    + num_field
                    + "' at row "
                    + str(idx)
                    + ": "
                    + repr(val)
                )

        lbl = row["label"]
        if isinstance(lbl, bool) or not isinstance(lbl, int) or lbl not in ALLOWED_LABELS:
            raise ValueError(
                "Unsupported/unseen category in 'label' at row "
                + str(idx)
                + ": "
                + repr(lbl)
            )


def validate_feature_matrix_shape(matrix, expected_cols=2):
    """Reject feature matrices with empty rows or mismatched feature column count."""
    if not isinstance(matrix, (list, tuple)) or len(matrix) == 0:
        raise ValueError("Shape mismatch: feature matrix cannot be empty.")
    for idx in range(len(matrix)):
        row = matrix[idx]
        if not isinstance(row, (list, tuple)) or len(row) != expected_cols:
            raise ValueError(
                "Shape mismatch at row "
                + str(idx)
                + ": expected "
                + str(expected_cols)
                + " columns."
            )
        for cell in row:
            if not is_finite_number(cell):
                raise ValueError("Invalid non-numeric entry in feature matrix at row " + str(idx) + ".")


def permute_records_safely(records, seed=FIXED_SEED):
    """Shuffle record order with stable IDs; reject if time-series timestamps exist."""
    validate_records(records)
    for row in records:
        if "timestamp" in row:
            raise ValueError("Time order must not be randomized when 'timestamp' is present.")

    copied = [dict(row) for row in records]
    rng = random.Random(seed)
    rng.shuffle(copied)
    return copied


def sort_key_record_id(row):
    """Sort key helper for deterministic ID-order canonicalization."""
    return row["record_id"]


def fit_threshold_classifier(train_records):
    """Fit a deterministic midpoint threshold on x1 using training rows only."""
    validate_records(train_records)

    # Canonicalize by record_id so record order in train_records cannot change the model
    ordered = sorted(train_records, key=sort_key_record_id)
    class0_x1 = []
    class1_x1 = []
    for row in ordered:
        if row["label"] == 0:
            class0_x1.append(float(row["x1"]))
        else:
            class1_x1.append(float(row["x1"]))

    if len(class0_x1) == 0 or len(class1_x1) == 0:
        raise ValueError("Training records must include both class 0 and class 1.")

    mean0 = sum(class0_x1) / len(class0_x1)
    mean1 = sum(class1_x1) / len(class1_x1)
    threshold = (mean0 + mean1) / 2.0

    return {
        "model_type": "deterministic_1d_threshold",
        "threshold_x1": float(threshold),
        "train_record_ids": [r["record_id"] for r in ordered],
    }


def predict_aligned_by_id(model, records, raw_feature_matrix=None):
    """Predict binary labels and align outputs by stable record_id."""
    validate_records(records)
    if raw_feature_matrix is not None:
        validate_feature_matrix_shape(raw_feature_matrix, expected_cols=2)
        if len(raw_feature_matrix) != len(records):
            raise ValueError(
                "Shape mismatch: raw_feature_matrix row count ("
                + str(len(raw_feature_matrix))
                + ") != records ("
                + str(len(records))
                + ")."
            )

    threshold = model["threshold_x1"]
    predictions_in_order = []
    predictions_by_id = {}
    correct = 0

    for row in records:
        pred = 1 if float(row["x1"]) >= threshold else 0
        rid = row["record_id"]
        predictions_in_order.append((rid, pred))
        predictions_by_id[rid] = pred
        if pred == row["label"]:
            correct += 1

    # Store predictions_by_id sorted by record_id for deterministic comparison
    sorted_by_id = {}
    for rid in sorted(predictions_by_id.keys()):
        sorted_by_id[rid] = predictions_by_id[rid]

    return {
        "predictions_in_input_order": predictions_in_order,
        "predictions_by_id": sorted_by_id,
        "accuracy": correct / len(records),
    }


def evaluate_order_invariance(train_records, held_out_records, seed=FIXED_SEED):
    """Verify record-order permutation preserves results after record_id alignment."""
    model_orig = fit_threshold_classifier(train_records)
    out_orig = predict_aligned_by_id(model_orig, held_out_records)

    perm_train = permute_records_safely(train_records, seed=seed)
    perm_held_out = permute_records_safely(held_out_records, seed=seed + 1)

    model_perm = fit_threshold_classifier(perm_train)
    out_perm = predict_aligned_by_id(model_perm, perm_held_out)

    preserved = (
        model_orig["threshold_x1"] == model_perm["threshold_x1"]
        and out_orig["predictions_by_id"] == out_perm["predictions_by_id"]
        and out_orig["accuracy"] == out_perm["accuracy"]
    )

    return {
        "is_synthetic": True,
        "purpose": "pipeline verification only",
        "claims_broad_adversarial_robustness": False,
        "original_order_ids": [r["record_id"] for r in held_out_records],
        "permuted_order_ids": [r["record_id"] for r in perm_held_out],
        "original_predictions_by_id": out_orig["predictions_by_id"],
        "permuted_predictions_by_id": out_perm["predictions_by_id"],
        "original_accuracy": out_orig["accuracy"],
        "permuted_accuracy": out_perm["accuracy"],
        "preserved_after_id_alignment": preserved,
    }
