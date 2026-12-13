# R33-T007: Serializable Regression Configuration (Looking for Correlations)

> **Scope notice:** Inspired by `## Looking for Correlations` in
> [02_end_to_end_machine_learning_project.ipynb](../../02_end_to_end_machine_learning_project.ipynb).
> This lab implements only the bounded serializable JSON config, strict setting
> validation, and 6-row synthetic fixture—not a full reproduction of the notebook.

> **Synthetic data notice:** The 6 rows in `fixture.py` are a
> **deterministic formula fixture** for **pipeline verification only**. They
> are **not** observations from any named real dataset and are **not** evidence
> of real-world or clinical performance.

---

## Data & Configuration Contract

Every fixture row has `(record_id, x1, x2, target)` (`r1..r6`, `x1=[0..5]`, `x2=1`, `target=2*x1+1`).

The serializable JSON configuration stores:
* `seed`: non-negative `int` (`33`)
* `schema_version`: `"1.0"`
* `feature_ordering`: `["x1", "x2"]` (no duplicates; unknown features rejected)
* `split_ids`: disjoint non-empty `train` (`r1..r4`), `validation` (`r5`), `test` (`r6`)
* `algorithm`: `{"name": "ols_1d" | "ridge_1d", "fit_intercept": bool, "l2_penalty": float >= 0}`
  * Contradictory settings (e.g., `ols_1d` with `l2_penalty != 0.0`) and unknown keys are rejected.
* `environment`: recorded Python version, implementation, OS platform, and machine architecture.

---

## Result & Limits

* Saving the config to JSON and reloading it via `load_config` reconstructs the exact same splits and predictions (`validation: [9.0]`, `test: [11.0]`).
* **Limits:** Offline, CPU-only verification of configuration serialization, validation, and reconstruction on 6 synthetic formula rows. No real-dataset performance claim is made.
* **Real-data extension rule:** Any optional extension using real data must separately record its source, licence, access requirements, and split design.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t007 -p "test_*.py" -v
```

(`test_pipeline.py` runs automatically and exits non-zero when any assertion fails.)
