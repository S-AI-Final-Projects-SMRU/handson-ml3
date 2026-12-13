"""6-row deterministic formula fixture and explicit splits for R33-T005.

IMPORTANT: This is a deterministic formula fixture for pipeline verification only.
It is NOT a real dataset and does NOT show real-world or clinical performance.
"""

FIXED_SEED = 33

DATASET_METADATA = {
    "task_id": "R33-T005",
    "inspired_by": "04_training_linear_models.ipynb / Stochastic Gradient Descent",
    "fixture_kind": "deterministic formula fixture",
    "formula": "target = 2 * x1 + 1",
    "is_synthetic": True,
    "is_real_dataset": False,
    "purpose": "pipeline verification only",
    "performance_claim_warning": (
        "Synthetic fixture results are for pipeline verification only, not "
        "evidence of real-world or clinical performance."
    ),
    "seed": FIXED_SEED,
    "num_records": 6,
}

# Literal 6-row synthetic regression fixture:
#   x1 = [0, 1, 2, 3, 4, 5]
#   x2 = 1
#   target = 2 * x1 + 1 = [1, 3, 5, 7, 9, 11]
SYNTHETIC_FIXTURE = [
    {"record_id": "r1", "x1": 0, "x2": 1, "target": 1},
    {"record_id": "r2", "x1": 1, "x2": 1, "target": 3},
    {"record_id": "r3", "x1": 2, "x2": 1, "target": 5},
    {"record_id": "r4", "x1": 3, "x2": 1, "target": 7},
    {"record_id": "r5", "x1": 4, "x2": 1, "target": 9},
    {"record_id": "r6", "x1": 5, "x2": 1, "target": 11},
]


def split_records(records=SYNTHETIC_FIXTURE):
    """Split records by position using 4/1/1 proportions into train, validation, test."""
    n = len(records)
    if n < 3:
        raise ValueError("Need at least 3 records for train, validation, and test.")

    test_count = max(1, n // 6)
    val_count = max(1, n // 6)
    train_end = n - val_count - test_count
    if train_end < 1:
        raise ValueError("Not enough records for non-empty splits.")

    train_rows = []
    for row in records[:train_end]:
        train_rows.append(dict(row))

    val_rows = []
    for row in records[train_end : train_end + val_count]:
        val_rows.append(dict(row))

    test_rows = []
    for row in records[train_end + val_count :]:
        test_rows.append(dict(row))

    return {
        "train": train_rows,
        "validation": val_rows,
        "test": test_rows,
    }
