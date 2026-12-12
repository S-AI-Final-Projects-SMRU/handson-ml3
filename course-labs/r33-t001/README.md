# R33-T001: Bounded Classification Schema Validator

> **Scope notice:** Inspired by the `# MNIST` classification section of
> [03_classification.ipynb](../../03_classification.ipynb). This lab implements only
> the bounded schema validator and synthetic fixture described here—not a full
> reproduction of the notebook or real MNIST training.

> **Synthetic data notice:** The 8-row fixture in `fixture.py` is **synthetic
> pipeline verification data only**. These rows are **not** observations from
> the real MNIST dataset and are **not** evidence of real-world or clinical
> performance.

---

## Data Contract

Every input record must be a `dict` containing the 5 required fields:

| Field | Required Type & Constraints | Failure Handling |
| :--- | :--- | :--- |
| `record_id` | Non-empty `str`, no leading/trailing whitespace or control chars, unique across batch | Reports missing ID, malformed text, or duplicate `record_id` |
| `group_id` | Non-empty `str`, no leading/trailing whitespace or control chars | Reports missing ID or malformed text |
| `x1` | Finite scalar `int` or `float` (`bool`, `NaN`, `Inf`, `str`, sequences rejected) | Reports missing field or malformed numeric |
| `x2` | Finite scalar `int` or `float` (`bool`, `NaN`, `Inf`, `str`, sequences rejected) | Reports missing field or malformed numeric |
| `label` | `int` in `{0, 1}` (`bool`, `float`, `str`, out-of-range ints rejected) | Reports missing field, malformed numeric, or invalid label |

Optional tensor checks:
* A record may include an optional `tensor` field (1D sequence/tensor of 2 finite numbers).
* `validate_records(records, feature_tensor=...)` validates a paired 2D tensor of shape `[N, 2]` containing finite real numbers.

### Failure Reporting Contract
* **Never silently drop records:** `validate_records` inspects every row in the batch and returns a dictionary with `is_valid`, `total_records`, `valid_records`, and `errors`.
* Every item in `errors` is a dictionary with `row_index`, `record_id` (or `None` when the ID itself is missing/invalid), `field`, and a specific `reason`.

---

## Literal 8-Row Synthetic Fixture & Fixed Stratified Split

| `record_id` | `group_id` | `x1` | `x2` | `label` | Assigned Split (`seed=33`) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `rec-01` | `grp-01` | `0` | `1` | `0` | `validation` |
| `rec-02` | `grp-02` | `1` | `1` | `0` | `train` |
| `rec-03` | `grp-03` | `2` | `1` | `0` | `train` |
| `rec-04` | `grp-04` | `3` | `1` | `0` | `test` |
| `rec-05` | `grp-01` | `4` | `1` | `1` | `validation` |
| `rec-06` | `grp-02` | `5` | `1` | `1` | `train` |
| `rec-07` | `grp-03` | `6` | `1` | `1` | `train` |
| `rec-08` | `grp-04` | `7` | `1` | `1` | `test` |

* **Fixed seed:** `FIXED_SEED = 33` (`random.Random(33)` over sorted `group_id` values).
* **Stratification & separation:** `train` has 4 rows (`label` 0:2, 1:2), `validation` has 2 rows (`label` 0:1, 1:1), and `test` has 2 rows (`label` 0:1, 1:1), with zero `record_id` or `group_id` overlap across splits.

---

## Limits & Real-Data Extensions

* **Limits:** This validator checks tabular schema types, finiteness, ID uniqueness, and 2-column tensor shape/values on a tiny synthetic CPU-only fixture. It does not train or evaluate an MNIST image classifier and makes no accuracy or generalization claims.
* **Real-data extension rule:** Any optional extension to real MNIST or another external dataset must separately document the dataset source, licence, access requirements, and split design before use.

---

## Running the Tests (Offline, CPU-Only)

```bash
python3 -m unittest discover -s course-labs/r33-t001 -p "test_*.py"
```

The test suite runs offline using Python's standard library only and exits non-zero if any assertion fails.
