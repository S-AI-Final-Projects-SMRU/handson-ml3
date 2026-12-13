# R33-T003: Majority-Class Baseline (4x4 Image Smoke Fixture)

> **Scope notice:** Inspired by `### Exporting SavedModels` in
> [19_training_and_deploying_at_scale.ipynb](../../19_training_and_deploying_at_scale.ipynb).
> This lab implements only the bounded majority-class baseline and synthetic
> 4x4 image smoke fixture—not a full reproduction of the notebook or TensorFlow Serving.

> **Synthetic data notice:** The 6 images in `fixture.py` are a **CPU smoke
> fixture** for **pipeline verification only**. They are **not** real dataset
> images and are **not** evidence of real-world or clinical performance.

---

## Data Contract

Every record is a `dict` with 4 required fields:

| Field | Type & Rules |
| :--- | :--- |
| `record_id` | Non-empty unique `str` (`img-01`..`img-06`) |
| `group_id` | Non-empty `str` (`grp-01`..`grp-06`), disjoint across splits |
| `pixels` | `4x4` nested list of `int` values in `0..255` (`bool` rejected) |
| `label` | `int` in `{0, 1}` (`bool` rejected) |

---

## Literal 6-Image Smoke Fixture & Fixed Split

* `img-01`, `img-02`, `img-03`: all-zero `4x4` images (`label = 0`)
* `img-04`, `img-05`, `img-06`: white-diagonal (`255`) `4x4` images (`label = 1`)
* Fixed split (`FIXED_SPLIT_IDS`):
  * **`train`:** `img-01` (`0`), `img-02` (`0`), `img-04` (`1`)
  * **`validation`:** `img-05` (`1`)
  * **`test`:** `img-03` (`0`), `img-06` (`1`)

---

## Result & Limits

* **Baseline choice:** Majority-class classifier (the simplest honest baseline for image classification).
* **Train-only fitting:** `fit_majority_baseline` inspects only `train` (`{0: 2, 1: 1}`) and learns `majority_label = 0`.
* **Held-out metrics (pipeline verification only):**
  * `test`: predicts `[0, 0]` against `[0, 1]` → accuracy `0.5` (`1/2`)
  * `validation`: predicts `[0]` against `[1]` → accuracy `0.0` (`0/1`)
* **Limits:** This is a 6-image CPU smoke check that verifies data schema, split isolation, and train-only baseline wiring. No real-dataset accuracy claim is made.
* **Real-data extension rule:** Any optional extension using real image data must separately record its source, licence, access requirements, and split design.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t003 -p "test_*.py" -v
```

The check exits non-zero when any assertion fails.
