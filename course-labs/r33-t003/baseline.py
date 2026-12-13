"""Simple schema validation and majority-class image baseline for R33-T003."""

REQUIRED_FIELDS = ("record_id", "group_id", "pixels", "label")
ALLOWED_LABELS = (0, 1)
IMAGE_HEIGHT = 4
IMAGE_WIDTH = 4


def find_record_errors(records):
    """Check (record_id, group_id, pixels, label) for every row and return error strings."""
    errors = []
    seen_ids = []

    if not isinstance(records, (list, tuple)) or len(records) == 0:
        errors.append("Records must be a non-empty list.")
        return errors

    for idx in range(len(records)):
        row = records[idx]
        if not isinstance(row, dict):
            errors.append("Row " + str(idx) + " must be a dictionary.")
            continue

        for field in REQUIRED_FIELDS:
            if field not in row:
                errors.append("Row " + str(idx) + " is missing field '" + field + "'.")

        if "record_id" in row:
            rid = row["record_id"]
            if not isinstance(rid, str) or rid.strip() == "":
                errors.append("Row " + str(idx) + " has invalid record_id.")
            elif rid in seen_ids:
                errors.append("Duplicate record_id: '" + rid + "'.")
            else:
                seen_ids.append(rid)

        if "group_id" in row:
            gid = row["group_id"]
            if not isinstance(gid, str) or gid.strip() == "":
                errors.append("Row " + str(idx) + " has invalid group_id.")

        if "pixels" in row:
            pixels = row["pixels"]
            if not isinstance(pixels, (list, tuple)) or len(pixels) != IMAGE_HEIGHT:
                errors.append("Row " + str(idx) + " pixels must be a 4x4 grid.")
            else:
                for r in range(IMAGE_HEIGHT):
                    grid_row = pixels[r]
                    if not isinstance(grid_row, (list, tuple)) or len(grid_row) != IMAGE_WIDTH:
                        errors.append(
                            "Row " + str(idx) + " pixels row " + str(r) + " must have length 4."
                        )
                    else:
                        for c in range(IMAGE_WIDTH):
                            px = grid_row[c]
                            if isinstance(px, bool) or not isinstance(px, int):
                                errors.append(
                                    "Row " + str(idx) + " pixel at (" + str(r) + "," + str(c) + ") must be an int."
                                )
                            elif px < 0 or px > 255:
                                errors.append(
                                    "Row " + str(idx) + " pixel at (" + str(r) + "," + str(c) + ") must be in 0..255."
                                )

        if "label" in row:
            label_val = row["label"]
            if isinstance(label_val, bool) or not isinstance(label_val, int):
                errors.append("Row " + str(idx) + " label must be integer 0 or 1.")
            elif label_val not in ALLOWED_LABELS:
                errors.append("Row " + str(idx) + " label must be 0 or 1, got " + str(label_val) + ".")

    return errors


def check_split_separation(train_records, val_records, test_records):
    """Ensure train, validation, and test splits are non-empty and have no ID/group overlap."""
    splits = {
        "train": train_records,
        "validation": val_records,
        "test": test_records,
    }

    seen_record_ids = {}
    seen_group_ids = {}

    for split_name in ("train", "validation", "test"):
        rows = splits[split_name]
        errors = find_record_errors(rows)
        if len(errors) > 0:
            raise ValueError(split_name + " invalid: " + "; ".join(errors))

        for row in rows:
            rid = row["record_id"]
            gid = row["group_id"]
            if rid in seen_record_ids:
                raise ValueError(
                    "record_id '" + rid + "' overlaps between " + seen_record_ids[rid] + " and " + split_name
                )
            seen_record_ids[rid] = split_name

            if gid in seen_group_ids and seen_group_ids[gid] != split_name:
                raise ValueError(
                    "group_id '" + gid + "' overlaps between " + seen_group_ids[gid] + " and " + split_name
                )
            seen_group_ids[gid] = split_name


def fit_majority_baseline(train_records):
    """Fit the majority-class baseline using ONLY training records."""
    errors = find_record_errors(train_records)
    if len(errors) > 0:
        raise ValueError("; ".join(errors))

    counts = {0: 0, 1: 0}
    for row in train_records:
        label_val = row["label"]
        counts[label_val] = counts[label_val] + 1

    if counts[0] >= counts[1]:
        majority_label = 0
    else:
        majority_label = 1

    return {
        "model_type": "majority_class",
        "majority_label": majority_label,
        "train_class_counts": counts,
        "train_size": len(train_records),
    }


def predict_majority_baseline(model, records):
    """Predict the learned majority class for each record without reading target labels."""
    errors = find_record_errors(records)
    if len(errors) > 0:
        raise ValueError("; ".join(errors))

    predictions = []
    for _ in records:
        predictions.append(model["majority_label"])
    return predictions


def evaluate_baseline(model, held_out_records):
    """Evaluate predictions and accuracy on a held-out split."""
    predictions = predict_majority_baseline(model, held_out_records)

    correct = 0
    actual_labels = []
    record_ids = []
    for idx in range(len(held_out_records)):
        actual_label = held_out_records[idx]["label"]
        actual_labels.append(actual_label)
        record_ids.append(held_out_records[idx]["record_id"])
        if predictions[idx] == actual_label:
            correct += 1

    accuracy = correct / len(held_out_records)

    return {
        "is_synthetic": True,
        "purpose": "pipeline verification only",
        "record_ids": record_ids,
        "predictions": predictions,
        "actual_labels": actual_labels,
        "correct": correct,
        "total": len(held_out_records),
        "accuracy": accuracy,
    }
