# R33-T005: Train-Only Missing-Value & Scale Pipeline

> **Scope notice:** Inspired by `## Stochastic Gradient Descent` in
> [04_training_linear_models.ipynb](../../04_training_linear_models.ipynb).
> This lab implements only the bounded train-only imputation and scaling
> component on the 6-row synthetic fixture—not a full reproduction of the
> chapter notebook.

> **Synthetic data notice:** The 6 rows in `fixture.py` are a
> **deterministic formula fixture** for **pipeline verification only**. They
> are **not** observations from any named real dataset and are **not** evidence
> of real-world or clinical performance.

---

## Data Contract

Every row is a `dict` with 4 required fields:

| Field | Type & Rules |
| :--- | :--- |
| `record_id` | Non-empty unique `str` (`r1`..`r6`) |
| `x1` | Finite `int`/`float`, or `None`/`NaN` (imputed from training mean) |
| `x2` | Finite `int`/`float`, or `None`/`NaN` (imputed from training mean) |
| `target` | Finite scalar `int` or `float` (`target = 2 * x1 + 1`) |

* **Explicit split:** `train`: `r1..r4`, `validation`: `r5`, `test`: `r6`.
* **Feature order & dtype:** `transform()` always outputs `float` values in exact order `["x1", "x2"]` with shape `(num_rows, 2)`.

---

## Preprocessing Rules, Result & Limits

* **Train-only fitting (`TrainOnlyScaler.fit`):** Computes missing-value fill (`mean`) and scaling (`mean`, `std`) **only** from `train`. Constant features (`std == 0`, such as `x2 = 1`) use safe scale `1.0`.
* **Transform safety (`TrainOnlyScaler.transform`):** Applies frozen training parameters only; fitting on held-out rows is impossible through `transform()`, and calling `transform()` before `fit()` raises `ValueError`.
* **Contamination protection:** Mixing held-out `record_id`s (`r5`, `r6`) into training rows raises `ValueError`.
* **Limits:** Offline, CPU-only verification on 6 synthetic rows (`train` `x1` mean = `1.5`, std = `sqrt(1.25)`). No real-dataset performance claim is made.
* **Real-data extension rule:** Any optional extension using real data must separately record its source, licence, access requirements, and split design.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t005 -p "test_*.py" -v
```

(`test_pipeline.py` runs automatically and exits non-zero if any assertion fails.)
