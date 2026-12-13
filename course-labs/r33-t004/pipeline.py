"""Simple classification evaluation with explicit averaging and zero-denominator rules.

Averaging modes:
- "binary": precision, recall, and F1 for positive class (label = 1).
- "macro": unweighted average of class 0 and class 1 precision, recall, and F1.

Zero-denominator behavior:
- Whenever a denominator (TP+FP, TP+FN, or Precision+Recall) is 0, this module
  returns 0.0 instead of raising ZeroDivisionError and sets the matching flag
  in "zero_denominator" to True.
"""

import math

REQUIRED_FIELDS = ("record_id", "group_id", "x1", "x2", "label")
ALLOWED_LABELS = (0, 1)
ALLOWED_AVERAGES = ("binary", "macro")


def is_valid_number(value):
    """Return True if value is a normal finite int or float (not bool/NaN/inf)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_fixture_records(records):
    """Validate that records match (record_id, group_id, x1, x2, label)."""
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ValueError("Records must be a non-empty list.")

    seen_ids = []
    for idx in range(len(records)):
        row = records[idx]
        if not isinstance(row, dict):
            raise ValueError("Row " + str(idx) + " must be a dictionary.")

        for field in REQUIRED_FIELDS:
            if field not in row:
                raise ValueError("Row " + str(idx) + " is missing '" + field + "'.")

        rid = row["record_id"]
        if not isinstance(rid, str) or rid.strip() == "":
            raise ValueError("Row " + str(idx) + " has invalid record_id.")
        if rid in seen_ids:
            raise ValueError("Duplicate record_id: '" + rid + "'.")
        seen_ids.append(rid)

        gid = row["group_id"]
        if not isinstance(gid, str) or gid.strip() == "":
            raise ValueError("Row " + str(idx) + " has invalid group_id.")

        if not is_valid_number(row["x1"]) or not is_valid_number(row["x2"]):
            raise ValueError("Row " + str(idx) + " has invalid numeric feature x1 or x2.")

        lbl = row["label"]
        if isinstance(lbl, bool) or not isinstance(lbl, int) or lbl not in ALLOWED_LABELS:
            raise ValueError("Row " + str(idx) + " label must be integer 0 or 1.")


def validate_classification_inputs(truth, prediction):
    """Validate truth and prediction lists contain equal-length binary labels (0 or 1)."""
    if not isinstance(truth, (list, tuple)) or not isinstance(prediction, (list, tuple)):
        raise ValueError("truth and prediction must be lists or tuples.")
    if len(truth) == 0:
        raise ValueError("truth and prediction cannot be empty.")
    if len(truth) != len(prediction):
        raise ValueError(
            "Length mismatch: truth has "
            + str(len(truth))
            + " items, prediction has "
            + str(len(prediction))
            + "."
        )

    for idx in range(len(truth)):
        t_val = truth[idx]
        p_val = prediction[idx]
        if isinstance(t_val, bool) or not isinstance(t_val, int) or t_val not in ALLOWED_LABELS:
            raise ValueError("Invalid truth label at index " + str(idx) + ": " + repr(t_val))
        if isinstance(p_val, bool) or not isinstance(p_val, int) or p_val not in ALLOWED_LABELS:
            raise ValueError("Invalid prediction label at index " + str(idx) + ": " + repr(p_val))


def safe_divide(numerator, denominator):
    """Divide numerator by denominator; return (0.0, True) when denominator is 0."""
    if denominator == 0:
        return 0.0, True
    return numerator / denominator, False


def metrics_for_class(truth, prediction, target_class):
    """Compute precision, recall, F1, and zero-denominator flags for one class."""
    tp = 0
    fp = 0
    fn = 0
    tn = 0

    for idx in range(len(truth)):
        y_true = truth[idx]
        y_pred = prediction[idx]
        if y_true == target_class and y_pred == target_class:
            tp += 1
        elif y_true != target_class and y_pred == target_class:
            fp += 1
        elif y_true == target_class and y_pred != target_class:
            fn += 1
        else:
            tn += 1

    precision, prec_zero = safe_divide(tp, tp + fp)
    recall, rec_zero = safe_divide(tp, tp + fn)
    f1, f1_zero = safe_divide(2 * precision * recall, precision + recall)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "zero_denominator": {
            "precision": prec_zero,
            "recall": rec_zero,
            "f1": f1_zero,
        },
    }


def evaluate_classification(truth, prediction, average="binary"):
    """Evaluate binary classification predictions with explicit averaging and zero rules."""
    validate_classification_inputs(truth, prediction)
    if average not in ALLOWED_AVERAGES:
        raise ValueError("average must be 'binary' or 'macro', got " + repr(average))

    correct = 0
    for idx in range(len(truth)):
        if truth[idx] == prediction[idx]:
            correct += 1
    accuracy = correct / len(truth)

    pos_metrics = metrics_for_class(truth, prediction, 1)

    if average == "binary":
        return {
            "average": "binary",
            "zero_denominator_policy": "return 0.0 and flag True",
            "total": len(truth),
            "accuracy": accuracy,
            "precision": pos_metrics["precision"],
            "recall": pos_metrics["recall"],
            "f1": pos_metrics["f1"],
            "confusion": {
                "tp": pos_metrics["tp"],
                "fp": pos_metrics["fp"],
                "fn": pos_metrics["fn"],
                "tn": pos_metrics["tn"],
            },
            "zero_denominator": pos_metrics["zero_denominator"],
        }

    neg_metrics = metrics_for_class(truth, prediction, 0)
    return {
        "average": "macro",
        "zero_denominator_policy": "return 0.0 per class and flag True when any class hits 0",
        "total": len(truth),
        "accuracy": accuracy,
        "precision": (neg_metrics["precision"] + pos_metrics["precision"]) / 2.0,
        "recall": (neg_metrics["recall"] + pos_metrics["recall"]) / 2.0,
        "f1": (neg_metrics["f1"] + pos_metrics["f1"]) / 2.0,
        "confusion": {
            "tp": pos_metrics["tp"],
            "fp": pos_metrics["fp"],
            "fn": pos_metrics["fn"],
            "tn": pos_metrics["tn"],
        },
        "zero_denominator": {
            "precision": neg_metrics["zero_denominator"]["precision"]
            or pos_metrics["zero_denominator"]["precision"],
            "recall": neg_metrics["zero_denominator"]["recall"]
            or pos_metrics["zero_denominator"]["recall"],
            "f1": neg_metrics["zero_denominator"]["f1"] or pos_metrics["zero_denominator"]["f1"],
        },
    }


def independent_cross_check(truth, prediction, average="binary"):
    """Independent second calculation of accuracy, precision, recall, and F1."""
    validate_classification_inputs(truth, prediction)
    if average not in ALLOWED_AVERAGES:
        raise ValueError("average must be 'binary' or 'macro', got " + repr(average))

    # Build confusion matrix counts directly by (actual, predicted) cell
    counts = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0}
    for y_true, y_pred in zip(truth, prediction):
        counts[(y_true, y_pred)] += 1

    total = len(truth)
    accuracy = (counts[(0, 0)] + counts[(1, 1)]) / total

    p1 = 0.0 if (counts[(1, 1)] + counts[(0, 1)]) == 0 else counts[(1, 1)] / (counts[(1, 1)] + counts[(0, 1)])
    r1 = 0.0 if (counts[(1, 1)] + counts[(1, 0)]) == 0 else counts[(1, 1)] / (counts[(1, 1)] + counts[(1, 0)])
    f1_1 = 0.0 if (p1 + r1) == 0.0 else (2.0 * p1 * r1) / (p1 + r1)

    p0 = 0.0 if (counts[(0, 0)] + counts[(1, 0)]) == 0 else counts[(0, 0)] / (counts[(0, 0)] + counts[(1, 0)])
    r0 = 0.0 if (counts[(0, 0)] + counts[(0, 1)]) == 0 else counts[(0, 0)] / (counts[(0, 0)] + counts[(0, 1)])
    f1_0 = 0.0 if (p0 + r0) == 0.0 else (2.0 * p0 * r0) / (p0 + r0)

    if average == "binary":
        return {"accuracy": accuracy, "precision": p1, "recall": r1, "f1": f1_1}
    return {
        "accuracy": accuracy,
        "precision": (p0 + p1) / 2.0,
        "recall": (r0 + r1) / 2.0,
        "f1": (f1_0 + f1_1) / 2.0,
    }


def cross_check_evaluation(truth, prediction, average="binary"):
    """Run evaluate_classification and verify it matches independent_cross_check."""
    primary = evaluate_classification(truth, prediction, average=average)
    reference = independent_cross_check(truth, prediction, average=average)

    for key in ("accuracy", "precision", "recall", "f1"):
        if abs(primary[key] - reference[key]) > 1e-12:
            raise AssertionError(
                "Cross-check mismatch on "
                + key
                + ": primary="
                + str(primary[key])
                + " vs reference="
                + str(reference[key])
            )

    return {
        "primary": primary,
        "reference": reference,
        "cross_check_passed": True,
    }
