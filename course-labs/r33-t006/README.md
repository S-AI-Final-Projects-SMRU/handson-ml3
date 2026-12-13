# R33-T006: CPU Image Pipeline Smoke Test (Tying Weights)

> **Scope notice:** Inspired by `## Tying weights` in
> [17_autoencoders_gans_and_diffusion_models.ipynb](../../17_autoencoders_gans_and_diffusion_models.ipynb).
> This lab implements only the bounded CPU smoke test and 6-image synthetic
> fixture—not a full reproduction of the chapter notebook.

> **Synthetic data notice:** The 6 images in `fixture.py` are a **CPU smoke
> fixture** for **pipeline verification only**. They are **not** observations
> from any named real dataset and are **not** evidence of real-world or
> clinical performance.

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

## Literal 6-Image Smoke Fixture & Fixed Split (`seed = 33`)

* `img-01`, `img-02`, `img-03`: all-zero `4x4` images (`label = 0`)
* `img-04`, `img-05`, `img-06`: white-diagonal (`255`) `4x4` images (`label = 1`)
* `split_records` separates `train` (4 images), `validation` (1 image), and `test` (1 image) by `group_id` with zero overlap.

---

## Smoke Bounds, Result & Limits

* **Strict bounds:** At most `32` samples, `seed = 33`, at most `1` epoch, and at most `20` update steps (`4` steps on the 4 training images). Runs offline on CPU with zero GPU, credential, or download requirements.
* **Model label:** Explicitly labelled as a **tiny CPU tied-weight smoke model (naive/bounded, interface check only)**—asserts finite loss/outputs, exact shapes (`(2,)` predictions, `(2, 4, 4)` reconstructions), and recorded `step_count`, **not** useful accuracy.
* **Real-data extension rule:** Any optional extension using real data must separately record its source, licence, access requirements, and split design.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t006 -p "test_*.py" -v
```

(`test_pipeline.py` runs automatically and exits non-zero when any assertion fails.)
