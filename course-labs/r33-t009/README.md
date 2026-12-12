# R33-T009: Interface Robustness Check (Gradient Boosting)

> **Scope notice:** Inspired by `## Gradient Boosting` in
> [07_ensemble_learning_and_random_forests.ipynb](../../07_ensemble_learning_and_random_forests.ipynb).
> This lab implements only the bounded interface-robustness check and 8-row
> synthetic fixture—not a full reproduction of the notebook.

> **Synthetic data notice:** The 8 rows in `fixture.py` are **synthetic
> pipeline verification data only**. They are **not** observations from any
> named real dataset and are **not** evidence of real-world or clinical
> performance.

---

## Data Contract

Every fixture row is a `dict` with 5 required fields:

| Field | Type & Rules |
| :--- | :--- |
| `record_id` | Non-empty unique `str` (`rec-01`..`rec-08`) |
| `group_id` | Non-empty `str` (`grp-01`..`grp-08`), disjoint across splits |
| `x1` | Finite scalar `int` or `float` (`0..7` in fixture) |
| `x2` | Finite scalar `int` or `float` (`1` in fixture) |
| `label` | `int` in `{0, 1}` (`[0,0,0,0,1,1,1,1]` in fixture) |

* **Fixed stratified split (`seed = 33`, per-class assignment):** `train`: 4 rows (`rec-04`, `rec-01`, `rec-08`, `rec-05`), `validation`: 2 rows (`rec-03`, `rec-06`), `test`: 2 rows (`rec-02`, `rec-07`).

---

## Stated Robustness Property, Result & Limits

* **Valid transformation:** Shuffling row order with stable `record_id`s (`permute_records_safely`) on non-temporal tabular records preserves the exact same `predictions_by_id` and accuracy after ID alignment (`evaluate_order_invariance`).
* **Time-order rule:** If `timestamp` is present, `permute_records_safely` raises `ValueError` so time order is never randomized.
* **Rejected unsupported inputs:** Missing fields, unseen category/token strings, and mismatched feature matrix shapes all raise `ValueError`.
* **Limits:** This verifies bounded interface invariance on 8 synthetic rows using Python's standard library only; it does **not** claim broad adversarial robustness or real-world performance.
* **Real-data extension rule:** Any optional extension using real data must separately record its source, licence, access requirements, and split design.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t009 -p "test_*.py" -v
```

(`test_pipeline.py` runs automatically and exits non-zero when any assertion fails.)
