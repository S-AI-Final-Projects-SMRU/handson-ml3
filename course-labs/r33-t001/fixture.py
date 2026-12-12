"""8-row fake (synthetic) dataset and fixed split for R33-T001.

IMPORTANT: These 8 rows are only for testing our code pipeline.
They are NOT real MNIST digit images and do NOT show real-world performance.
"""

import random

FIXED_SEED = 33

DATASET_METADATA = {
    "task_id": "R33-T001",
    "inspired_by": "03_classification.ipynb / MNIST",
    "is_synthetic": True,
    "is_real_mnist": False,
    "purpose": "pipeline verification only",
    "performance_claim_warning": (
        "Synthetic fixture results are for pipeline verification only, not "
        "evidence of real-world or clinical performance."
    ),
    "seed": FIXED_SEED,
    "num_records": 8,
}

# 8 synthetic rows:
#   x1 = [0, 1, 2, 3, 4, 5, 6, 7]
#   x2 = 1
#   label = [0, 0, 0, 0, 1, 1, 1, 1]
# Each group_id has one label=0 row and one label=1 row.
SYNTHETIC_FIXTURE = [
    {"record_id": "rec-01", "group_id": "grp-01", "x1": 0, "x2": 1, "label": 0},
    {"record_id": "rec-02", "group_id": "grp-02", "x1": 1, "x2": 1, "label": 0},
    {"record_id": "rec-03", "group_id": "grp-03", "x1": 2, "x2": 1, "label": 0},
    {"record_id": "rec-04", "group_id": "grp-04", "x1": 3, "x2": 1, "label": 0},
    {"record_id": "rec-05", "group_id": "grp-01", "x1": 4, "x2": 1, "label": 1},
    {"record_id": "rec-06", "group_id": "grp-02", "x1": 5, "x2": 1, "label": 1},
    {"record_id": "rec-07", "group_id": "grp-03", "x1": 6, "x2": 1, "label": 1},
    {"record_id": "rec-08", "group_id": "grp-04", "x1": 7, "x2": 1, "label": 1},
]


def build_stratified_split(records=SYNTHETIC_FIXTURE, seed=FIXED_SEED):
    """Split records into train, validation, and test using a fixed seed.

    Groups stay separated (no group appears in two splits), and each split
    keeps an equal number of label=0 and label=1 rows.
    """
    # Collect all unique group_ids in sorted order
    unique_groups = []
    for row in records:
        gid = str(row["group_id"])
        if gid not in unique_groups:
            unique_groups.append(gid)
    unique_groups.sort()

    if len(unique_groups) < 3:
        raise ValueError("Need at least 3 groups for train, validation, and test.")

    # Shuffle deterministically using the fixed seed
    rng = random.Random(seed)
    rng.shuffle(unique_groups)

    test_groups = [unique_groups[0]]
    val_groups = [unique_groups[1]]
    train_groups = unique_groups[2:]

    train = []
    validation = []
    test = []

    for row in records:
        gid = str(row["group_id"])
        row_copy = dict(row)
        if gid in train_groups:
            train.append(row_copy)
        elif gid in val_groups:
            validation.append(row_copy)
        elif gid in test_groups:
            test.append(row_copy)

    return {
        "train": train,
        "validation": validation,
        "test": test,
    }


FIXED_STRATIFIED_SPLIT = build_stratified_split(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
