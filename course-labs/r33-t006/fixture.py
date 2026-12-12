"""6 synthetic 4x4 grayscale images and explicit splits for R33-T006.

IMPORTANT: This is a CPU smoke fixture for pipeline verification only.
It is NOT a real image dataset and does NOT show real-world or clinical performance.
"""

import random

FIXED_SEED = 33

DATASET_METADATA = {
    "task_id": "R33-T006",
    "inspired_by": "17_autoencoders_gans_and_diffusion_models.ipynb / Tying weights",
    "fixture_kind": "CPU smoke fixture",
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

ALL_ZERO_IMAGE = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
]

WHITE_DIAGONAL_IMAGE = [
    [255, 0, 0, 0],
    [0, 255, 0, 0],
    [0, 0, 255, 0],
    [0, 0, 0, 255],
]


def copy_image(grid):
    """Return a fresh copy of a 4x4 pixel grid."""
    copied = []
    for row in grid:
        copied.append(list(row))
    return copied


# Literal 6-image synthetic smoke fixture:
#   - 3 all-zero 4x4 images labelled 0
#   - 3 white-diagonal (255) 4x4 images labelled 1
#   - Unique record_id and declared group_id for every image
SYNTHETIC_FIXTURE = [
    {
        "record_id": "img-01",
        "group_id": "grp-01",
        "pixels": copy_image(ALL_ZERO_IMAGE),
        "label": 0,
    },
    {
        "record_id": "img-02",
        "group_id": "grp-02",
        "pixels": copy_image(ALL_ZERO_IMAGE),
        "label": 0,
    },
    {
        "record_id": "img-03",
        "group_id": "grp-03",
        "pixels": copy_image(ALL_ZERO_IMAGE),
        "label": 0,
    },
    {
        "record_id": "img-04",
        "group_id": "grp-04",
        "pixels": copy_image(WHITE_DIAGONAL_IMAGE),
        "label": 1,
    },
    {
        "record_id": "img-05",
        "group_id": "grp-05",
        "pixels": copy_image(WHITE_DIAGONAL_IMAGE),
        "label": 1,
    },
    {
        "record_id": "img-06",
        "group_id": "grp-06",
        "pixels": copy_image(WHITE_DIAGONAL_IMAGE),
        "label": 1,
    },
]


def split_records(records=SYNTHETIC_FIXTURE, seed=FIXED_SEED):
    """Split records deterministically by group_id into train, validation, and test."""
    unique_groups = []
    for row in records:
        gid = str(row["group_id"])
        if gid not in unique_groups:
            unique_groups.append(gid)
    unique_groups.sort()

    if len(unique_groups) < 3:
        raise ValueError("Need at least 3 distinct groups for train, validation, and test.")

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
        row_copy = {
            "record_id": row["record_id"],
            "group_id": row["group_id"],
            "pixels": copy_image(row["pixels"]),
            "label": row["label"],
        }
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
