# R33-T002: Deterministic Split Manifest (Regression Fixture)

> **Scope notice:** Inspired by the `## The Normal Equation` section of
> [04_training_linear_models.ipynb](../../04_training_linear_models.ipynb). This
> lab implements only the bounded deterministic split manifest and synthetic
> formula fixture—not a full reproduction of the chapter notebook.

> **Synthetic data notice:** The 6-row dataset in `fixture.py` is a
> **deterministic formula fixture** for **pipeline verification only**. These
> rows are **not** observations from a real dataset and are **not** evidence of
> real-world or clinical performance.

---

## Data Contract

Each input record is a `dict` with 4 required fields:

| Field | Type & Rules |
| :--- | :--- |
| `record_id` | Non-empty unique `str` (`r1`..`r6` in the fixture) |
| `x1` | Finite scalar `int` or `float` (`bool`, `NaN`, `Inf` rejected) |
| `x2` | Finite scalar `int` or `float` (`bool`, `NaN`, `Inf` rejected) |
| `target` | Finite scalar `int` or `float` (`bool`, `NaN`, `Inf` rejected) |

Optional isolation fields (enforced whenever present):
* `group_id` / `user_id`: no group or user may appear in more than one split.
* `timestamp`: time-series splits must be strictly chronological (`max(train) < min(validation)` and `max(validation) < min(test)`).

---

## Literal 6-Row Deterministic Formula Fixture (`target = 2 * x1 + 1`)

| `record_id` | `x1` | `x2` | `target` | Split |
| :--- | ---: | ---: | ---: | :--- |
| `r1` | `0` | `1` | `1` | `train` |
| `r2` | `1` | `1` | `3` | `train` |
| `r3` | `2` | `1` | `5` | `train` |
| `r4` | `3` | `1` | `7` | `train` |
| `r5` | `4` | `1` | `9` | `validation` |
| `r6` | `5` | `1` | `11` | `test` |

---

## Result & Limits

* **Files:** `fixture.py` (6-row synthetic fixture), `pipeline.py` (deterministic 4/1/1 split manifest builder & validator), `test_pipeline.py` (unit tests), `run_checks.py` (verification runner).
* `build_split_manifest` in `pipeline.py` deterministically derives disjoint 4/1/1 splits from position or timestamp order (`train`: `["r1", "r2", "r3", "r4"]`, `validation`: `["r5"]`, `test`: `["r6"]`), writes exact `record_id` lists to JSON via `write_split_manifest`, and rejects overlapping record IDs, overlapping groups/users, and non-chronological timestamps.
* **Limits:** Designed as a small, CPU-only, offline verification manifest for 6 synthetic formula rows. It does not fit or benchmark a real regression model.
* **Real-data extension rule:** Any optional extension using real data must separately record its data source, licence, access requirements, and split design.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t002 -p "test_*.py" -v
```

(`test_pipeline.py` is discovered automatically and exits non-zero if any assertion fails.)

