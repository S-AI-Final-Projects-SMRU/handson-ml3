# R33-T010: Safe Save/Reload & Inference Schema Validation (Data Cleaning)

> **Scope notice:** Inspired by `## Data Cleaning` in
> [02_end_to_end_machine_learning_project.ipynb](../../02_end_to_end_machine_learning_project.ipynb).
> This lab implements only the bounded JSON artifact save/reload and
> schema-validated inference pipeline on the 6-row synthetic fixture—not a full
> reproduction of the notebook.

> **Synthetic data notice:** The 6 rows in `fixture.py` are a
> **deterministic formula fixture** for **pipeline verification only**. They
> are **not** observations from any named real dataset and are **not** evidence
> of real-world or clinical performance.

---

## Data & Artifact Contract

Every fixture row has `(record_id, x1, x2, target)` (`r1..r6`, `x1=[0..5]`, `x2=1`, `target=2*x1+1`) with fixed `4/1/1` split (`train`: `r1..r4`, `validation`: `r5`, `test`: `r6`).

* **Serialization format:** JSON only (`.pkl` / `.pickle` files are explicitly rejected—never load an untrusted pickle).
* **Saved artifact fields:** `schema_version` (`"1.0"`), `seed` (`33`), `feature_names` (`["x1", "x2"]`), `fill_values` (training means), `weights` (`slope_x1`, `intercept`), `requires_training_data_at_inference` (`False`), `requires_credentials` (`False`).
* **Inference contract:** `predict_with_artifact` requires only `(record_id, x1, x2)` (`x1`/`x2` may be `None`/`NaN`, cleaned with saved `fill_values`), no `target`, no training data, and no credentials.

---

## Result & Limits

* Predictions before saving and after reloading from JSON match exactly (`max_abs_diff = 0.0 <= 1e-9`; `r5 -> 9.0`, `r6 -> 11.0`, missing `x1 -> 4.0`).
* Schema/version mismatches, `.pkl` paths, and invalid inference inputs fail clearly with `ValueError`.
* **Limits:** Offline, CPU-only verification on 6 synthetic rows using Python's standard library only. No real-dataset performance claim is made.
* **Real-data extension rule:** Any optional extension using real data must separately record its source, licence, access requirements, and split design.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t010 -p "test_*.py" -v
```

(`test_pipeline.py` runs automatically and exits non-zero when any assertion fails.)
