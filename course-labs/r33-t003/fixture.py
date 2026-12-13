"""6 synthetic 4x4 grayscale images and explicit splits for R33-T003.

IMPORTANT: This is a CPU smoke fixture for pipeline verification only.
It is NOT a real image dataset and does NOT show real-world or clinical performance.
"""

FIXED_SEED = 33

DATASET_METADATA = {
    "task_id": "R33-T003",
    "inspired_by": "19_training_and_deploying_at_scale.ipynb / Exporting SavedModels",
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


# Literal 6-image synthetic fixture:
#   - 3 all-zero 4x4 images labelled 0
#   - 3 white-diagonal (255) 4x4 images labelled 1
#   - Unique record_id and declared group_id for each image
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

# Explicit fixed split keeping train, validation, and test completely separate:
#   - train: img-01 (0), img-02 (0), img-04 (1) -> clear training majority = 0
#   - validation: img-05 (1)
#   - test: img-03 (0), img-06 (1) -> balanced held-out pair
FIXED_SPLIT_IDS = {
    "train": ["img-01", "img-02", "img-04"],
    "validation": ["img-05"],
    "test": ["img-03", "img-06"],
}


def get_fixed_splits(records=SYNTHETIC_FIXTURE):
    """Return separate train, validation, and test record lists."""
    by_id = {}
    for row in records:
        by_id[row["record_id"]] = row

    train_rows = []
    for rid in FIXED_SPLIT_IDS["train"]:
        train_rows.append(by_id[rid])

    val_rows = []
    for rid in FIXED_SPLIT_IDS["validation"]:
        val_rows.append(by_id[rid])

    test_rows = []
    for rid in FIXED_SPLIT_IDS["test"]:
        test_rows.append(by_id[rid])

    return {
        "train": train_rows,
        "validation": val_rows,
        "test": test_rows,
    }
