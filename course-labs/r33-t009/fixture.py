"""8-row synthetic classification fixture and real label-stratified split for R33-T009.

IMPORTANT: These 8 rows are synthetic pipeline-verification data only.
They are NOT observations from any named real dataset and are NOT evidence
of real-world or clinical performance.
"""

import random

FIXED_SEED = 33

DATASET_METADATA = {
    "task_id": "R33-T009",
    "inspired_by": "07_ensemble_learning_and_random_forests.ipynb / Gradient Boosting",
    "is_synthetic": True,
    "is_real_dataset": False,
    "purpose": "pipeline verification only",
    "claims_broad_adversarial_robustness": False,
    "performance_claim_warning": (
        "Synthetic fixture results are for pipeline verification only, not "
        "evidence of real-world or clinical performance."
    ),
    "seed": FIXED_SEED,
    "num_records": 8,
}

# Literal 8-row synthetic fixture:
#   x1 = [0, 1, 2, 3, 4, 5, 6, 7]
#   x2 = 1
#   label = [0, 0, 0, 0, 1, 1, 1, 1]
SYNTHETIC_FIXTURE = [
    {"record_id": "rec-01", "group_id": "grp-01", "x1": 0, "x2": 1, "label": 0},
    {"record_id": "rec-02", "group_id": "grp-02", "x1": 1, "x2": 1, "label": 0},
    {"record_id": "rec-03", "group_id": "grp-03", "x1": 2, "x2": 1, "label": 0},
    {"record_id": "rec-04", "group_id": "grp-04", "x1": 3, "x2": 1, "label": 0},
    {"record_id": "rec-05", "group_id": "grp-05", "x1": 4, "x2": 1, "label": 1},
    {"record_id": "rec-06", "group_id": "grp-06", "x1": 5, "x2": 1, "label": 1},
    {"record_id": "rec-07", "group_id": "grp-07", "x1": 6, "x2": 1, "label": 1},
    {"record_id": "rec-08", "group_id": "grp-08", "x1": 7, "x2": 1, "label": 1},
]


def build_stratified_split(records=SYNTHETIC_FIXTURE, seed=FIXED_SEED):
    """Stratify by label: shuffle and assign rows per class to train, validation, and test."""
    rows_by_label = {}
    for row in records:
        lbl = row["label"]
        if lbl not in rows_by_label:
            rows_by_label[lbl] = []
        rows_by_label[lbl].append(dict(row))

    rng = random.Random(seed)
    train = []
    validation = []
    test = []

    for lbl in sorted(rows_by_label.keys()):
        class_rows = sorted(rows_by_label[lbl], key=lambda r: r["record_id"])
        if len(class_rows) < 3:
            raise ValueError("Need at least 3 rows in class " + str(lbl) + " for stratified split.")
        rng.shuffle(class_rows)

        test_count = max(1, len(class_rows) // 4)
        val_count = max(1, len(class_rows) // 4)
        train_end = len(class_rows) - val_count - test_count
        if train_end < 1:
            raise ValueError("Not enough rows in class " + str(lbl) + " for train/val/test.")

        for row in class_rows[:train_end]:
            train.append(row)
        for row in class_rows[train_end : train_end + val_count]:
            validation.append(row)
        for row in class_rows[train_end + val_count :]:
            test.append(row)

    return {
        "train": train,
        "validation": validation,
        "test": test,
    }


FIXED_STRATIFIED_SPLIT = build_stratified_split(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
