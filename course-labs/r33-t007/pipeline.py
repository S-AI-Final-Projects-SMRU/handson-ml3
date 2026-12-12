"""Serializable config validation and reconstruction pipeline for R33-T007.

Supports JSON serialization/deserialization of:
- seed
- schema_version
- feature_ordering
- split_ids (train, validation, test)
- algorithm settings
- recorded environment versions

Rejects unknown keys, contradictory settings, and incompatible input shapes.
"""

import json
import math
import platform
import sys
from pathlib import Path

from fixture import FIXED_SEED, SYNTHETIC_FIXTURE, split_records

ALLOWED_CONFIG_KEYS = (
    "seed",
    "schema_version",
    "feature_ordering",
    "split_ids",
    "algorithm",
    "environment",
)
REQUIRED_CONFIG_KEYS = (
    "seed",
    "schema_version",
    "feature_ordering",
    "split_ids",
    "algorithm",
)
ALLOWED_SCHEMA_VERSIONS = ("1.0",)
ALLOWED_FEATURES = ("x1", "x2")
ALLOWED_ALGO_KEYS = ("name", "fit_intercept", "l2_penalty")
ALLOWED_ALGO_NAMES = ("ols_1d", "ridge_1d")
SPLIT_NAMES = ("train", "validation", "test")


def is_finite_number(value):
    """Return True if value is a finite int or float (excluding bool/NaN/inf)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def get_environment_versions():
    """Return a JSON-serializable dictionary of Python/OS environment versions."""
    return {
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def validate_config(config, records=None):
    """Validate configuration structure and reject unknown or contradictory settings."""
    if not isinstance(config, dict):
        raise ValueError("Config must be a dictionary.")

    for key in config:
        if key not in ALLOWED_CONFIG_KEYS:
            raise ValueError("Unknown config field: '" + str(key) + "'.")

    for req_key in REQUIRED_CONFIG_KEYS:
        if req_key not in config:
            raise ValueError("Missing required config field: '" + req_key + "'.")

    # 1. Seed check
    seed = config["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    # 2. Schema version check
    if config["schema_version"] not in ALLOWED_SCHEMA_VERSIONS:
        raise ValueError("Unsupported schema_version: " + repr(config["schema_version"]))

    # 3. Feature ordering check
    features = config["feature_ordering"]
    if not isinstance(features, list) or len(features) == 0:
        raise ValueError("feature_ordering must be a non-empty list.")
    seen_features = []
    for feat in features:
        if feat not in ALLOWED_FEATURES:
            raise ValueError("Unknown feature in feature_ordering: '" + str(feat) + "'.")
        if feat in seen_features:
            raise ValueError("Duplicate feature in feature_ordering: '" + feat + "'.")
        seen_features.append(feat)
    if "x1" not in seen_features:
        raise ValueError("feature_ordering must include 'x1'.")

    # 4. Split IDs check (disjoint and complete)
    split_ids = config["split_ids"]
    if not isinstance(split_ids, dict):
        raise ValueError("split_ids must be a dictionary.")
    for split_key in split_ids:
        if split_key not in SPLIT_NAMES:
            raise ValueError("Unknown split name in split_ids: '" + str(split_key) + "'.")

    assigned = {}
    for split_name in SPLIT_NAMES:
        if split_name not in split_ids:
            raise ValueError("split_ids is missing '" + split_name + "'.")
        id_list = split_ids[split_name]
        if not isinstance(id_list, list) or len(id_list) == 0:
            raise ValueError("split_ids['" + split_name + "'] must be a non-empty list.")
        for rid in id_list:
            if not isinstance(rid, str) or rid.strip() == "":
                raise ValueError("Invalid record_id in split '" + split_name + "'.")
            if rid in assigned:
                raise ValueError(
                    "Contradictory split_ids: '"
                    + rid
                    + "' appears in both '"
                    + assigned[rid]
                    + "' and '"
                    + split_name
                    + "'."
                )
            assigned[rid] = split_name

    if records is not None:
        record_id_set = []
        for row in records:
            record_id_set.append(row["record_id"])
        for rid in assigned:
            if rid not in record_id_set:
                raise ValueError("Unknown record_id in split_ids: '" + rid + "'.")
        for rid in record_id_set:
            if rid not in assigned:
                raise ValueError("Record '" + rid + "' is missing from split_ids.")

    # 5. Algorithm settings check (reject unknown or contradictory options)
    algo = config["algorithm"]
    if not isinstance(algo, dict):
        raise ValueError("algorithm must be a dictionary.")
    for algo_key in algo:
        if algo_key not in ALLOWED_ALGO_KEYS:
            raise ValueError("Unknown algorithm setting: '" + str(algo_key) + "'.")
    for req_algo_key in ALLOWED_ALGO_KEYS:
        if req_algo_key not in algo:
            raise ValueError("Missing algorithm setting: '" + req_algo_key + "'.")

    if algo["name"] not in ALLOWED_ALGO_NAMES:
        raise ValueError("Unknown algorithm name: '" + str(algo["name"]) + "'.")
    if not isinstance(algo["fit_intercept"], bool):
        raise ValueError("algorithm['fit_intercept'] must be a boolean.")
    if not is_finite_number(algo["l2_penalty"]) or float(algo["l2_penalty"]) < 0.0:
        raise ValueError("algorithm['l2_penalty'] must be a finite number >= 0.")

    # Contradictory check: ols_1d cannot have non-zero l2_penalty
    if algo["name"] == "ols_1d" and float(algo["l2_penalty"]) != 0.0:
        raise ValueError(
            "Contradictory algorithm settings: 'ols_1d' requires l2_penalty == 0.0."
        )


def build_default_config(records=SYNTHETIC_FIXTURE, seed=FIXED_SEED):
    """Build and validate a serializable configuration dictionary for the fixture."""
    splits = split_records(records)
    config = {
        "seed": seed,
        "schema_version": "1.0",
        "feature_ordering": ["x1", "x2"],
        "split_ids": {
            "train": [row["record_id"] for row in splits["train"]],
            "validation": [row["record_id"] for row in splits["validation"]],
            "test": [row["record_id"] for row in splits["test"]],
        },
        "algorithm": {
            "name": "ols_1d",
            "fit_intercept": True,
            "l2_penalty": 0.0,
        },
        "environment": get_environment_versions(),
    }
    validate_config(config, records=records)
    return config


def save_config(config, output_path):
    """Validate and write configuration to a JSON file."""
    validate_config(config)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


def load_config(input_path, records=None):
    """Load configuration from JSON and validate it strictly."""
    raw = Path(input_path).read_text(encoding="utf-8")
    config = json.loads(raw)
    validate_config(config, records=records)
    return config


def validate_feature_matrix(matrix, expected_cols):
    """Reject incompatible input shapes (empty, wrong column count, non-numeric)."""
    if not isinstance(matrix, (list, tuple)) or len(matrix) == 0:
        raise ValueError("Incompatible input shape: feature matrix cannot be empty.")
    for idx in range(len(matrix)):
        row = matrix[idx]
        if not isinstance(row, (list, tuple)) or len(row) != expected_cols:
            raise ValueError(
                "Incompatible input shape at row "
                + str(idx)
                + ": expected "
                + str(expected_cols)
                + " features."
            )
        for val in row:
            if not is_finite_number(val):
                raise ValueError("Incompatible input value at row " + str(idx) + ": non-numeric.")


def extract_feature_matrix(rows, feature_ordering):
    """Extract numeric feature matrix in exact feature_ordering and validate shape."""
    if not isinstance(rows, (list, tuple)) or len(rows) == 0:
        raise ValueError("Incompatible input shape: rows cannot be empty.")

    matrix = []
    for idx in range(len(rows)):
        row = rows[idx]
        if not isinstance(row, dict):
            raise ValueError("Incompatible input shape: row " + str(idx) + " must be a dict.")
        vec = []
        for feat in feature_ordering:
            if feat not in row:
                raise ValueError(
                    "Incompatible input shape at row "
                    + str(idx)
                    + ": missing feature '"
                    + feat
                    + "'."
                )
            val = row[feat]
            if not is_finite_number(val):
                raise ValueError("Invalid feature value in '" + feat + "' at row " + str(idx) + ".")
            vec.append(float(val))
        matrix.append(vec)
    validate_feature_matrix(matrix, len(feature_ordering))
    return matrix


def fit_and_predict_from_config(config, records, raw_feature_matrix=None):
    """Reconstruct splits from config, fit on train only, and return predictions."""
    validate_config(config, records=records)

    if raw_feature_matrix is not None:
        validate_feature_matrix(raw_feature_matrix, len(config["feature_ordering"]))

    rows_by_id = {}
    for row in records:
        rows_by_id[row["record_id"]] = dict(row)

    splits = {}
    for split_name in SPLIT_NAMES:
        split_rows = []
        for rid in config["split_ids"][split_name]:
            split_rows.append(rows_by_id[rid])
        splits[split_name] = split_rows

    # Verify feature extraction & exact shape on each split
    feature_ordering = config["feature_ordering"]
    for split_name in SPLIT_NAMES:
        extract_feature_matrix(splits[split_name], feature_ordering)

    train_rows = splits["train"]
    x1_train = [float(r["x1"]) for r in train_rows]
    y_train = [float(r["target"]) for r in train_rows]

    algo = config["algorithm"]
    l2 = float(algo["l2_penalty"])
    fit_intercept = algo["fit_intercept"]

    if fit_intercept:
        mean_x = sum(x1_train) / len(x1_train)
        mean_y = sum(y_train) / len(y_train)
        sxx = 0.0
        sxy = 0.0
        for i in range(len(x1_train)):
            dx = x1_train[i] - mean_x
            dy = y_train[i] - mean_y
            sxx += dx * dx
            sxy += dx * dy
        slope = sxy / (sxx + l2)
        intercept = mean_y - slope * mean_x
    else:
        sxx = sum(x * x for x in x1_train)
        sxy = sum(x1_train[i] * y_train[i] for i in range(len(x1_train)))
        slope = sxy / (sxx + l2)
        intercept = 0.0

    predictions = {}
    for split_name in SPLIT_NAMES:
        preds = []
        for row in splits[split_name]:
            preds.append(float(slope * float(row["x1"]) + intercept))
        predictions[split_name] = preds

    return {
        "seed": config["seed"],
        "schema_version": config["schema_version"],
        "feature_ordering": list(feature_ordering),
        "split_ids": {
            "train": list(config["split_ids"]["train"]),
            "validation": list(config["split_ids"]["validation"]),
            "test": list(config["split_ids"]["test"]),
        },
        "weights": {"slope_x1": float(slope), "intercept": float(intercept)},
        "predictions": predictions,
        "environment": config.get("environment", get_environment_versions()),
    }
