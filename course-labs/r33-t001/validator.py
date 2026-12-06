"""Simple schema validator for: record_id, group_id, x1, x2, label.

Checks every row in the input list and records (row_index, record_id, field, reason)
for every problem found. Broken rows are never quietly skipped.
"""

import math

REQUIRED_FIELDS = ("record_id", "group_id", "x1", "x2", "label")
ALLOWED_LABELS = (0, 1)


def make_error(row_index, record_id, field, reason):
    """Build a plain dictionary describing one validation failure."""
    return {
        "row_index": row_index,
        "record_id": record_id,
        "field": field,
        "reason": reason,
    }


def check_number(value):
    """Return (True, None) if value is a normal finite number, else (False, reason)."""
    # In Python, True/False count as ints, so reject booleans first.
    if isinstance(value, bool):
        return False, "malformed numeric: expected number, got bool (" + repr(value) + ")"
    if isinstance(value, (list, tuple)):
        return False, "malformed numeric: expected single number, got list/tensor"
    if not isinstance(value, (int, float)):
        return False, "malformed numeric: expected int or float, got " + type(value).__name__
    if not math.isfinite(float(value)):
        return False, "malformed numeric: value is NaN or infinity (" + repr(value) + ")"
    return True, None


def check_id_text(value, field_name):
    """Return an error reason string if an ID is missing/bad text, else None."""
    if value is None:
        return "missing " + field_name + ": value is None"
    if not isinstance(value, str):
        return "malformed text: expected str for " + field_name + ", got " + type(value).__name__
    if value.strip() == "":
        return "missing " + field_name + ": blank text"
    if "\n" in value or "\r" in value or "\t" in value:
        return "malformed text: " + field_name + " contains newline or tab control characters"
    if value != value.strip():
        return "malformed text: " + field_name + " has extra spaces at start or end"
    return None


def validate_tensor_batch(tensor, records=None, expected_width=2, field_name="tensor"):
    """Validate a 2D list/tensor of numbers with shape [num_rows, expected_width]."""
    errors = []

    if tensor is None:
        errors.append(make_error(0, None, field_name, "malformed tensor: value is None"))
        return errors

    if not isinstance(tensor, (list, tuple)):
        errors.append(
            make_error(0, None, field_name, "malformed tensor: expected list/tuple of rows")
        )
        return errors

    if len(tensor) == 0:
        errors.append(make_error(0, None, field_name, "malformed tensor: tensor is empty"))
        return errors

    if records is not None and len(tensor) != len(records):
        errors.append(
            make_error(
                0,
                None,
                field_name,
                "malformed tensor: expected " + str(len(records)) + " rows, got " + str(len(tensor)),
            )
        )

    for idx in range(len(tensor)):
        row = tensor[idx]
        rec_id = None
        if records is not None and idx < len(records) and isinstance(records[idx], dict):
            raw_id = records[idx].get("record_id")
            if isinstance(raw_id, str) and raw_id.strip() != "":
                rec_id = raw_id

        if not isinstance(row, (list, tuple)):
            errors.append(
                make_error(idx, rec_id, field_name, "malformed tensor: row is not a list/tuple")
            )
            continue

        if len(row) != expected_width:
            errors.append(
                make_error(
                    idx,
                    rec_id,
                    field_name,
                    "malformed tensor: expected row width "
                    + str(expected_width)
                    + ", got "
                    + str(len(row)),
                )
            )
            continue

        for col in range(len(row)):
            ok, reason = check_number(row[col])
            if not ok:
                errors.append(
                    make_error(
                        idx,
                        rec_id,
                        field_name,
                        "malformed tensor at col " + str(col) + ": " + reason,
                    )
                )

    return errors


def validate_records(records, feature_tensor=None):
    """Check every record and return a summary dictionary with all errors."""
    record_list = list(records)
    errors = []
    seen_record_ids = {}
    valid_row_count = 0

    for idx in range(len(record_list)):
        row = record_list[idx]
        if not isinstance(row, dict):
            errors.append(
                make_error(
                    idx,
                    None,
                    "__record__",
                    "malformed record: expected dict, got " + type(row).__name__,
                )
            )
            continue

        row_errors = []
        raw_id = row.get("record_id")
        if isinstance(raw_id, str) and raw_id.strip() != "":
            reported_id = raw_id
        else:
            reported_id = None

        # 1. Check record_id exists, is valid text, and is not a duplicate
        if "record_id" not in row:
            row_errors.append(make_error(idx, None, "record_id", "missing record_id field"))
        else:
            id_err = check_id_text(raw_id, "record_id")
            if id_err is not None:
                row_errors.append(make_error(idx, reported_id, "record_id", id_err))
            elif raw_id in seen_record_ids:
                first_row = seen_record_ids[raw_id]
                row_errors.append(
                    make_error(
                        idx,
                        raw_id,
                        "record_id",
                        "duplicate record_id '" + raw_id + "' (first seen at row " + str(first_row) + ")",
                    )
                )
            else:
                seen_record_ids[raw_id] = idx

        # 2. Check group_id exists and is valid text
        if "group_id" not in row:
            row_errors.append(make_error(idx, reported_id, "group_id", "missing group_id field"))
        else:
            gid_err = check_id_text(row["group_id"], "group_id")
            if gid_err is not None:
                row_errors.append(make_error(idx, reported_id, "group_id", gid_err))

        # 3. Check x1 and x2 are normal finite numbers
        for field in ("x1", "x2"):
            if field not in row:
                row_errors.append(make_error(idx, reported_id, field, "missing " + field + " field"))
            else:
                ok, reason = check_number(row[field])
                if not ok:
                    row_errors.append(make_error(idx, reported_id, field, reason))

        # 4. Check label is an integer 0 or 1
        if "label" not in row:
            row_errors.append(make_error(idx, reported_id, "label", "missing label field"))
        else:
            label_val = row["label"]
            if isinstance(label_val, bool):
                row_errors.append(
                    make_error(
                        idx,
                        reported_id,
                        "label",
                        "malformed numeric: expected int 0 or 1, got bool",
                    )
                )
            elif not isinstance(label_val, int):
                row_errors.append(
                    make_error(
                        idx,
                        reported_id,
                        "label",
                        "malformed numeric: expected int 0 or 1, got " + type(label_val).__name__,
                    )
                )
            elif label_val not in ALLOWED_LABELS:
                row_errors.append(
                    make_error(
                        idx,
                        reported_id,
                        "label",
                        "invalid label " + str(label_val) + ": allowed values are 0 or 1",
                    )
                )

        # 5. Optional 1D tensor check if a row includes a "tensor" field
        if "tensor" in row:
            tensor_val = row["tensor"]
            if not isinstance(tensor_val, (list, tuple)):
                row_errors.append(
                    make_error(
                        idx,
                        reported_id,
                        "tensor",
                        "malformed tensor: expected list/tuple of length 2",
                    )
                )
            elif len(tensor_val) != 2:
                row_errors.append(
                    make_error(
                        idx,
                        reported_id,
                        "tensor",
                        "malformed tensor: expected length 2, got " + str(len(tensor_val)),
                    )
                )
            else:
                for col in range(len(tensor_val)):
                    ok, reason = check_number(tensor_val[col])
                    if not ok:
                        row_errors.append(
                            make_error(
                                idx,
                                reported_id,
                                "tensor",
                                "malformed tensor at col " + str(col) + ": " + reason,
                            )
                        )

        if len(row_errors) == 0:
            valid_row_count += 1
        for err in row_errors:
            errors.append(err)

    if feature_tensor is not None:
        tensor_errors = validate_tensor_batch(
            feature_tensor,
            records=record_list,
            expected_width=2,
            field_name="tensor",
        )
        for err in tensor_errors:
            errors.append(err)

        bad_rows = []
        for err in errors:
            if err["row_index"] not in bad_rows:
                bad_rows.append(err["row_index"])
        valid_row_count = len(record_list) - len(bad_rows)
        if valid_row_count < 0:
            valid_row_count = 0

    return {
        "is_valid": len(errors) == 0,
        "total_records": len(record_list),
        "valid_records": valid_row_count,
        "errors": errors,
    }
