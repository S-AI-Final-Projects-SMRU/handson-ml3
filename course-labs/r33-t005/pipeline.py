"""Train-only missing-value imputer and standard scaler for R33-T005.

- Fits missing-value fill (training mean) and scale (training mean & std) ONLY
  on training rows.
- Retains numeric float dtype and exact feature order ("x1", "x2").
- Public transform() cannot fit or alter parameters on held-out rows.
- Rejects deliberate contamination (overlapping record_ids across train & held-out).
"""

import math

REQUIRED_FIELDS = ("record_id", "x1", "x2", "target")
FEATURE_NAMES = ("x1", "x2")


def is_missing_feature(value):
    """Return True if a feature value is None or float('nan')."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def is_valid_finite_number(value):
    """Return True if value is a finite int or float (excluding bool/NaN/inf)."""
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def validate_records(records, allow_missing_features=True):
    """Validate schema (record_id, x1, x2, target) and unique record_ids."""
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
            raise ValueError("Duplicate record_id found: '" + rid + "'.")
        seen_ids.append(rid)

        for feat in FEATURE_NAMES:
            val = row[feat]
            if is_missing_feature(val):
                if not allow_missing_features:
                    raise ValueError("Row " + str(idx) + " has missing value in '" + feat + "'.")
            elif not is_valid_finite_number(val):
                raise ValueError("Row " + str(idx) + " has invalid number in '" + feat + "'.")

        if not is_valid_finite_number(row["target"]):
            raise ValueError("Row " + str(idx) + " has invalid target value.")


def check_no_contamination(train_records, held_out_records):
    """Reject if any record_id in held_out_records also appears in train_records."""
    held_out_ids = []
    for row in held_out_records:
        held_out_ids.append(row["record_id"])

    for row in train_records:
        rid = row["record_id"]
        if rid in held_out_ids:
            raise ValueError(
                "Contamination detected: held-out record_id '"
                + rid
                + "' found inside training rows."
            )


class TrainOnlyScaler:
    """Fits missing-value fill and mean/std scaling strictly on training rows."""

    def __init__(self, feature_names=FEATURE_NAMES):
        self.feature_names = tuple(feature_names)
        self._is_fitted = False
        self._fill_values = {}
        self._means = {}
        self._stds = {}
        self._train_record_ids = ()

    def fit(self, train_records, held_out_records=None):
        """Fit imputer and scaler parameters on train_records only."""
        validate_records(train_records, allow_missing_features=True)
        if held_out_records is not None:
            validate_records(held_out_records, allow_missing_features=True)
            check_no_contamination(train_records, held_out_records)

        fill_values = {}
        means = {}
        stds = {}

        for feat in self.feature_names:
            non_missing = []
            for row in train_records:
                val = row[feat]
                if not is_missing_feature(val):
                    non_missing.append(float(val))

            if len(non_missing) == 0:
                raise ValueError(
                    "Cannot fit feature '" + feat + "': all training values are missing."
                )

            feat_mean = sum(non_missing) / len(non_missing)
            fill_values[feat] = float(feat_mean)
            means[feat] = float(feat_mean)

            # Impute any missing training cells with training mean before computing std
            imputed_col = []
            for row in train_records:
                val = row[feat]
                if is_missing_feature(val):
                    imputed_col.append(float(feat_mean))
                else:
                    imputed_col.append(float(val))

            sq_diffs = 0.0
            for v in imputed_col:
                diff = v - feat_mean
                sq_diffs += diff * diff
            feat_std = math.sqrt(sq_diffs / len(imputed_col))

            # If a feature is constant (std == 0), keep scale 1.0 to avoid division by 0
            if feat_std == 0.0:
                stds[feat] = 1.0
            else:
                stds[feat] = float(feat_std)

        train_ids = []
        for row in train_records:
            train_ids.append(row["record_id"])

        self._fill_values = fill_values
        self._means = means
        self._stds = stds
        self._train_record_ids = tuple(train_ids)
        self._is_fitted = True
        return self

    def transform(self, records):
        """Transform records using frozen training parameters (never re-fits)."""
        if not self._is_fitted:
            raise ValueError("TrainOnlyScaler must be fitted on training data before transform().")

        validate_records(records, allow_missing_features=True)

        matrix = []
        for row in records:
            out_row = []
            for feat in self.feature_names:
                raw_val = row[feat]
                if is_missing_feature(raw_val):
                    clean_val = self._fill_values[feat]
                else:
                    clean_val = float(raw_val)

                scaled_val = float((clean_val - self._means[feat]) / self._stds[feat])
                out_row.append(scaled_val)
            matrix.append(out_row)

        return {
            "values": matrix,
            "feature_names": list(self.feature_names),
            "dtype": "float",
            "shape": (len(matrix), len(self.feature_names)),
        }

    def get_params(self):
        """Return a copy of fitted training parameters."""
        if not self._is_fitted:
            raise ValueError("Scaler is not fitted yet.")
        return {
            "feature_names": list(self.feature_names),
            "fill_values": dict(self._fill_values),
            "means": dict(self._means),
            "stds": dict(self._stds),
            "train_record_ids": list(self._train_record_ids),
        }
