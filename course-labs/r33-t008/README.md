# R33-T008: Regression Error-Analysis Report (Learning Curves)

> **Scope notice:** Inspired by `# Learning Curves` in
> [04_training_linear_models.ipynb](../../04_training_linear_models.ipynb).
> This lab implements only the bounded error-analysis report and 6-row
> synthetic fixture—not a full reproduction of the notebook.

> **Synthetic data notice:** The 6 rows in `fixture.py` are a
> **deterministic formula fixture** for **pipeline verification only**. They
> are **not** observations from any named real dataset and are **not** evidence
> of real-world or clinical performance.

---

## Data & Report Contract

Every fixture row has `(record_id, x1, x2, target)` (`r1..r6`, `x1=[0..5]`, `x2=1`, `target=2*x1+1`) with fixed `4/1/1` split (`train`: `r1..r4`, `validation`: `r5`, `test`: `r6`).

`build_error_analysis_report` compares `expected` vs. `predicted`:
* **Correct predictions** (`|predicted - expected| <= tolerance`) are counted in `correct_count` and omitted from `error_rows`.
* **Wrong predictions** are added to `error_rows` with:
  * `record_id`
  * `expected`
  * `predicted`
  * `residual`
  * `reason`: `"over_prediction"`, `"under_prediction"`, or `"non_finite_prediction"`
* **Aggregate consistency:** `error_count == len(error_rows) == sum(reason_counts.values())` and `total_records == correct_count + error_count`.

---

## Concrete Result & Limits

* In the smoke test (`run_error_analysis_smoke`), `r5` predicts exact `9.0` (excluded from `error_rows`) and `r6` is deliberately injected with `20.0` (expected `11.0`) → `r6` appears in `error_rows` with `reason = "over_prediction"`, `correct_count = 1`, `error_count = 1`.
* **Limits:** Offline, CPU-only verification of error-analysis reporting on 6 synthetic formula rows using Python standard library only. No real-dataset performance claim is made.
* **Real-data extension rule:** Any optional extension using real data must separately record its source, licence, access requirements, and split design.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t008 -p "test_*.py" -v
```

(`test_pipeline.py` runs automatically and exits non-zero when any assertion fails.)
