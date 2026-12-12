"""Safe JSON save/reload regression pipeline with schema validation for R33-T010.

- Fits data-cleaning fill values (training mean) and regression weights strictly
  on training rows.
- Saves and reloads parameters using JSON only (never loads untrusted pickle).
- Exposes predict_with_artifact() with schema validation and no training data or
  credentials required at inference time.
"""

import json
import math
from pathlib import Path

try:
    from .fixture import FIXED_SEED
except ImportError:
    from fixture import FIXED_SEED

SCHEMA_VERSION = "1.0"
FEATURE_NAMES = ("x1", "x2")
TRAIN_REQUIRED_FIELDS = ("record_id", "x1", "x2", "target")
INFERENCE_REQUIRED_FIELDS = ("record_id", "x1", "x2")
ALLOWED_ARTIFACT_KEYS = (
    "schema_version",
    "seed",
    "feature_names",
    "fill_values",
    "weights",
    "requires_training_data_at_inference",
    "requires_credentials",
)
DEFAULT_TOLERANCE = 1e-9


def is_missing_feature(value):
    """Return True if value is None or float('nan')."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def is_finite_number(value):
    """Return True if value is a finite int or float (excluding bool/NaN/inf)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_training_records(records):
    """Validate training rows (record_id, x1, x2, target)."""
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ValueError("Training records must be a non-empty list.")

    seen_ids = []
    for idx in range(len(records)):
        row = records[idx]
        if not isinstance(row, dict):
            raise ValueError("Training row " + str(idx) + " must be a dictionary.")

        for field in TRAIN_REQUIRED_FIELDS:
            if field not in row:
                raise ValueError("Training row " + str(idx) + " is missing '" + field + "'.")

        rid = row["record_id"]
        if not isinstance(rid, str) or rid.strip() == "":
            raise ValueError("Training row " + str(idx) + " has invalid record_id.")
        if rid in seen_ids:
            raise ValueError("Duplicate record_id: '" + rid + "'.")
        seen_ids.append(rid)

        for feat in FEATURE_NAMES:
            val = row[feat]
            if not is_missing_feature(val) and not is_finite_number(val):
                raise ValueError("Training row " + str(idx) + " has invalid number in '" + feat + "'.")

        if not is_finite_number(row["target"]):
            raise ValueError("Training row " + str(idx) + " has invalid target value.")


def validate_inference_records(records, expected_features=FEATURE_NAMES):
    """Validate inference rows (record_id, x1, x2); target is NOT required."""
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ValueError("Inference records must be a non-empty list.")

    seen_ids = []
    for idx in range(len(records)):
        row = records[idx]
        if not isinstance(row, dict):
            raise ValueError("Inference row " + str(idx) + " must be a dictionary.")

        if "record_id" not in row:
            raise ValueError("Inference row " + str(idx) + " is missing 'record_id'.")
        rid = row["record_id"]
        if not isinstance(rid, str) or rid.strip() == "":
            raise ValueError("Inference row " + str(idx) + " has invalid record_id.")
        if rid in seen_ids:
            raise ValueError("Duplicate inference record_id: '" + rid + "'.")
        seen_ids.append(rid)

        for feat in expected_features:
            if feat not in row:
                raise ValueError("Inference row " + str(idx) + " is missing feature '" + feat + "'.")
            val = row[feat]
            if not is_missing_feature(val) and not is_finite_number(val):
                raise ValueError(
                    "Inference row " + str(idx) + " has invalid number in '" + feat + "'."
                )


def fit_cleaning_regression(train_records, seed=FIXED_SEED):
    """Fit missing-value fill values and OLS regression weights on train_records only."""
    validate_training_records(train_records)

    fill_values = {}
    cleaned_x1 = []
    for feat in FEATURE_NAMES:
        non_missing = []
        for row in train_records:
            if not is_missing_feature(row[feat]):
                non_missing.append(float(row[feat]))
        if len(non_missing) == 0:
            raise ValueError("All training values are missing for feature '" + feat + "'.")
        fill_values[feat] = float(sum(non_missing) / len(non_missing))

    for row in train_records:
        if is_missing_feature(row["x1"]):
            cleaned_x1.append(fill_values["x1"])
        else:
            cleaned_x1.append(float(row["x1"]))

    y_vals = [float(r["target"]) for r in train_records]
    mean_x = sum(cleaned_x1) / len(cleaned_x1)
    mean_y = sum(y_vals) / len(y_vals)

    sxx = 0.0
    sxy = 0.0
    for i in range(len(cleaned_x1)):
        dx = cleaned_x1[i] - mean_x
        dy = y_vals[i] - mean_y
        sxx += dx * dx
        sxy += dx * dy

    slope = 0.0 if sxx == 0.0 else (sxy / sxx)
    intercept = mean_y - slope * mean_x

    artifact = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "feature_names": list(FEATURE_NAMES),
        "fill_values": fill_values,
        "weights": {"slope_x1": float(slope), "intercept": float(intercept)},
        "requires_training_data_at_inference": False,
        "requires_credentials": False,
    }
    validate_artifact(artifact)
    return artifact


def validate_artifact(artifact):
    """Validate saved pipeline artifact schema, version, and numeric parameters."""
    if not isinstance(artifact, dict):
        raise ValueError("Artifact must be a dictionary.")

    for key in artifact:
        if key not in ALLOWED_ARTIFACT_KEYS:
            raise ValueError("Unknown artifact key: '" + str(key) + "'.")

    for req_key in ALLOWED_ARTIFACT_KEYS:
        if req_key not in artifact:
            raise ValueError("Missing artifact key: '" + req_key + "'.")

    if artifact["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            "Schema version mismatch: expected '"
            + SCHEMA_VERSION
            + "', got "
            + repr(artifact["schema_version"])
        )

    if artifact["feature_names"] != list(FEATURE_NAMES):
        raise ValueError(
            "Feature schema mismatch: expected "
            + repr(list(FEATURE_NAMES))
            + ", got "
            + repr(artifact["feature_names"])
        )

    fill_values = artifact["fill_values"]
    if not isinstance(fill_values, dict):
        raise ValueError("fill_values must be a dictionary.")
    for feat in FEATURE_NAMES:
        if feat not in fill_values or not is_finite_number(fill_values[feat]):
            raise ValueError("Invalid fill_value for '" + feat + "'.")

    weights = artifact["weights"]
    if not isinstance(weights, dict):
        raise ValueError("weights must be a dictionary.")
    for w_name in ("slope_x1", "intercept"):
        if w_name not in weights or not is_finite_number(weights[w_name]):
            raise ValueError("Invalid weight '" + w_name + "'.")


def _check_json_path(path):
    """Reject pickle paths and require .json extension."""
    suffix = path.suffix.lower()
    if suffix in (".pkl", ".pickle"):
        raise ValueError("Refusing untrusted pickle file (" + path.name + "); use .json only.")
    if suffix != ".json":
        raise ValueError("Artifact file must use .json extension, got '" + suffix + "'.")


def save_artifact_json(artifact, output_path):
    """Validate and save artifact as JSON (never pickle)."""
    validate_artifact(artifact)
    path = Path(output_path)
    _check_json_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return path


def load_artifact_json(input_path):
    """Load artifact from JSON and validate schema/version (never pickle)."""
    path = Path(input_path)
    _check_json_path(path)
    raw = path.read_text(encoding="utf-8")
    artifact = json.loads(raw)
    validate_artifact(artifact)
    return artifact


def predict_with_artifact(artifact, records):
    """Clean missing values and predict using ONLY the saved artifact (no train data/creds)."""
    validate_artifact(artifact)
    validate_inference_records(records, expected_features=artifact["feature_names"])

    fill_x1 = float(artifact["fill_values"]["x1"])
    slope_x1 = float(artifact["weights"]["slope_x1"])
    intercept = float(artifact["weights"]["intercept"])

    outputs = []
    for row in records:
        if is_missing_feature(row["x1"]):
            clean_x1 = fill_x1
        else:
            clean_x1 = float(row["x1"])

        pred = float(slope_x1 * clean_x1 + intercept)
        outputs.append({"record_id": row["record_id"], "prediction": pred})
    return outputs


def compare_predictions_within_tolerance(before_preds, after_preds, tolerance=DEFAULT_TOLERANCE):
    """Verify before/after predictions match record_id and stay within tolerance."""
    if not is_finite_number(tolerance) or float(tolerance) < 0.0:
        raise ValueError("tolerance must be a non-negative finite number.")
    if len(before_preds) != len(after_preds):
        raise ValueError("Prediction count mismatch.")

    max_diff = 0.0
    for idx in range(len(before_preds)):
        b = before_preds[idx]
        a = after_preds[idx]
        if b["record_id"] != a["record_id"]:
            raise ValueError(
                "record_id mismatch at index " + str(idx) + ": " + b["record_id"] + " vs " + a["record_id"]
            )
        diff = abs(float(b["prediction"]) - float(a["prediction"]))
        if diff > max_diff:
            max_diff = diff
        if diff > float(tolerance):
            raise ValueError(
                "Prediction difference "
                + str(diff)
                + " exceeds tolerance "
                + str(tolerance)
                + " at record_id '"
                + b["record_id"]
                + "'."
            )

    return {
        "within_tolerance": True,
        "tolerance": float(tolerance),
        "max_abs_diff": float(max_diff),
    }
