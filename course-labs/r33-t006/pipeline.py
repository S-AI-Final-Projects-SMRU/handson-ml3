"""Tiny bounded CPU tied-weight image smoke pipeline for R33-T006.

Enforces strict smoke-test limits:
- at most 32 total samples
- at most 1 training epoch
- at most 20 update steps
- fixed random seed, offline, CPU-only, no downloads

Explicitly labelled as a tiny/naive smoke model verifying interface correctness,
not useful accuracy or real-world performance.
"""

import math
import random

from fixture import FIXED_SEED

REQUIRED_FIELDS = ("record_id", "group_id", "pixels", "label")
ALLOWED_LABELS = (0, 1)
IMAGE_HEIGHT = 4
IMAGE_WIDTH = 4
MAX_SAMPLES = 32
MAX_EPOCHS = 1
MAX_UPDATE_STEPS = 20


def validate_image_records(records):
    """Validate schema (record_id, group_id, pixels, label) and unique IDs."""
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        raise ValueError("Records must be a non-empty list.")
    if len(records) > MAX_SAMPLES:
        raise ValueError("Too many samples: max allowed is " + str(MAX_SAMPLES) + ".")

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

        pixels = row["pixels"]
        if not isinstance(pixels, (list, tuple)) or len(pixels) != IMAGE_HEIGHT:
            raise ValueError("Row " + str(idx) + " pixels must be a 4x4 grid.")
        for r in range(IMAGE_HEIGHT):
            grid_row = pixels[r]
            if not isinstance(grid_row, (list, tuple)) or len(grid_row) != IMAGE_WIDTH:
                raise ValueError("Row " + str(idx) + " pixels row " + str(r) + " must have length 4.")
            for c in range(IMAGE_WIDTH):
                px = grid_row[c]
                if isinstance(px, bool) or not isinstance(px, int) or px < 0 or px > 255:
                    raise ValueError("Row " + str(idx) + " pixel must be an int in 0..255.")

        lbl = row["label"]
        if isinstance(lbl, bool) or not isinstance(lbl, int) or lbl not in ALLOWED_LABELS:
            raise ValueError("Row " + str(idx) + " label must be integer 0 or 1.")


def check_split_separation(train_records, val_records, test_records):
    """Ensure train, validation, and test splits have no overlapping record or group IDs."""
    splits = {
        "train": train_records,
        "validation": val_records,
        "test": test_records,
    }

    seen_record_ids = {}
    seen_group_ids = {}

    for split_name in ("train", "validation", "test"):
        rows = splits[split_name]
        validate_image_records(rows)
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


def flatten_pixels(pixels):
    """Flatten a 4x4 grid of ints (0..255) into 16 normalized floats in [0.0, 1.0]."""
    flat = []
    for r in range(IMAGE_HEIGHT):
        for c in range(IMAGE_WIDTH):
            flat.append(float(pixels[r][c]) / 255.0)
    return flat


def unflatten_pixels(flat):
    """Convert 16 floats back into a 4x4 list of floats."""
    grid = []
    for r in range(IMAGE_HEIGHT):
        start = r * IMAGE_WIDTH
        grid.append(list(flat[start : start + IMAGE_WIDTH]))
    return grid


def run_smoke_pipeline(
    train_records,
    held_out_records,
    epochs=1,
    max_steps=20,
    seed=FIXED_SEED,
    learning_rate=0.05,
):
    """Run a bounded 1-epoch CPU tied-weight smoke check and verify finite outputs."""
    if epochs < 1 or epochs > MAX_EPOCHS:
        raise ValueError("epochs must be 1 (at most " + str(MAX_EPOCHS) + ").")
    if max_steps < 1 or max_steps > MAX_UPDATE_STEPS:
        raise ValueError("max_steps must be between 1 and " + str(MAX_UPDATE_STEPS) + ".")

    validate_image_records(train_records)
    validate_image_records(held_out_records)

    total_samples = len(train_records) + len(held_out_records)
    if total_samples > MAX_SAMPLES:
        raise ValueError("Total samples (" + str(total_samples) + ") exceed max " + str(MAX_SAMPLES) + ".")

    # Reject any overlap between training and held-out records
    train_ids = [r["record_id"] for r in train_records]
    for row in held_out_records:
        if row["record_id"] in train_ids:
            raise ValueError("Contamination: record_id '" + row["record_id"] + "' is in both splits.")

    # Initialize 16 tied weights (shared between encoder and decoder) with fixed seed
    rng = random.Random(seed)
    weights = []
    for _ in range(IMAGE_HEIGHT * IMAGE_WIDTH):
        weights.append(rng.uniform(-0.1, 0.1))

    # Run at most 1 epoch and at most max_steps (<= 20) update steps on train_records only
    step_count = 0
    final_train_loss = 0.0

    for _ in range(epochs):
        for row in train_records:
            if step_count >= max_steps:
                break
            x = flatten_pixels(row["pixels"])

            # Encoder: z = sum(w[i] * x[i])
            z = 0.0
            for i in range(16):
                z += weights[i] * x[i]

            # Tied decoder: x_hat[i] = w[i] * z
            loss = 0.0
            for i in range(16):
                x_hat_i = weights[i] * z
                err_i = x_hat_i - x[i]
                loss += err_i * err_i
                # Simple bounded SGD step on tied weight w[i]
                grad_i = (2.0 / 16.0) * err_i * z
                weights[i] = weights[i] - learning_rate * grad_i

            final_train_loss = loss / 16.0
            if not math.isfinite(final_train_loss):
                raise ValueError("Non-finite training loss encountered.")
            step_count += 1

    # Predict and reconstruct on held_out_records
    predictions = []
    reconstructions = []
    held_out_loss_sum = 0.0

    for row in held_out_records:
        x = flatten_pixels(row["pixels"])
        z = 0.0
        for i in range(16):
            z += weights[i] * x[i]

        x_hat = []
        sample_loss = 0.0
        for i in range(16):
            val = float(weights[i] * z)
            if not math.isfinite(val):
                raise ValueError("Non-finite reconstruction output encountered.")
            x_hat.append(val)
            diff = val - x[i]
            sample_loss += diff * diff

        held_out_loss_sum += sample_loss / 16.0
        reconstructions.append(unflatten_pixels(x_hat))

        # Tiny naive threshold head for binary prediction interface check
        if abs(z) >= 0.05:
            predictions.append(1)
        else:
            predictions.append(0)

    held_out_loss = held_out_loss_sum / len(held_out_records)
    if not math.isfinite(held_out_loss):
        raise ValueError("Non-finite held-out loss encountered.")

    return {
        "model_kind": "tiny CPU tied-weight smoke model (naive/bounded, interface check only)",
        "is_synthetic": True,
        "is_real_dataset": False,
        "purpose": "pipeline verification only",
        "asserts_useful_accuracy": False,
        "seed": seed,
        "epochs_run": epochs,
        "step_count": step_count,
        "train_sample_count": len(train_records),
        "held_out_sample_count": len(held_out_records),
        "final_train_loss": float(final_train_loss),
        "held_out_loss": float(held_out_loss),
        "predictions": predictions,
        "prediction_shape": (len(predictions),),
        "reconstructions": reconstructions,
        "reconstruction_shape": (len(reconstructions), IMAGE_HEIGHT, IMAGE_WIDTH),
        "all_outputs_finite": True,
    }
