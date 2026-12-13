# R33-T004: Classification Evaluation & Cross-Check

> **Scope notice:** Inspired by `# Regularization Hyperparameters` in
> [06_decision_trees.ipynb](../../06_decision_trees.ipynb). This lab implements
> only the bounded classification evaluation, zero-denominator handling,
> independent cross-check, and 8-row synthetic fixture—not a full reproduction
> of the notebook.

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
| `group_id` | Non-empty `str` (`grp-01`..`grp-04`), disjoint across splits |
| `x1` | Finite scalar `int` or `float` (`0..7` in fixture) |
| `x2` | Finite scalar `int` or `float` (`1` in fixture) |
| `label` | `int` in `{0, 1}` (`[0,0,0,0,1,1,1,1]` in fixture) |

---

## Evaluation Contract (Averaging & Zero-Denominator Rules)

* **Averaging (`average` parameter):**
  * `"binary"` (default): computes precision, recall, and F1 for positive class `1`.
  * `"macro"`: computes the unweighted mean of class `0` and class `1` precision, recall, and F1.
* **Zero-denominator behavior (`safe_divide`):**
  * Whenever `TP + FP == 0`, `TP + FN == 0`, or `Precision + Recall == 0`, the metric returns `0.0` instead of crashing with `ZeroDivisionError`, and sets the corresponding flag in `zero_denominator` to `True`.
* **Concrete cross-checked result:**
  * `truth = [1, 1, 0, 0]`, `prediction = [1, 0, 1, 0]` → `precision = 0.5`, `recall = 0.5`, `f1 = 0.5`, `accuracy = 0.5` (for both `"binary"` and `"macro"`, verified by `independent_cross_check`).

---

## Fixed Stratified Split (`seed = 33`)

* `train`: 4 rows (`grp-02`, `grp-03` → `rec-02`, `rec-03`, `rec-06`, `rec-07`, 2 zeros + 2 ones)
* `validation`: 2 rows (`grp-01` → `rec-01`, `rec-05`, 1 zero + 1 one)
* `test`: 2 rows (`grp-04` → `rec-04`, `rec-08`, 1 zero + 1 one)

---

## Limits & Real-Data Extensions

* **Limits:** Verifies offline binary/macro classification metric formulas, zero-denominator safety, and synthetic split separation on CPU-only data. No real-dataset accuracy claim is made.
* **Real-data extension rule:** Any optional extension using real data must separately document its source, licence, access requirements, and split design.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t004 -p "test_*.py" -v
```

(`test_pipeline.py` runs automatically and exits non-zero when any assertion fails.)
