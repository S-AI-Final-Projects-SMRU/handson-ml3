"""Simple script that runs R33-T005 checks and saves proof in work/R33-T005/."""

import copy
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parents[1]
WORK_DIR = REPO_ROOT / "work" / "R33-T005"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fixture import DATASET_METADATA, FIXED_SEED, SYNTHETIC_FIXTURE, split_records
from pipeline import TrainOnlyScaler


def run_git_command(args):
    """Run a git command and return its text output, or None if it fails."""
    proc = subprocess.run(
        ["git"] + args,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return proc.stdout.strip()
    return None


def check_deliberate_failure():
    """Verify that changing an expected result causes a non-zero exit code."""
    code = (
        "import sys; sys.path.insert(0, 'course-labs/r33-t005'); "
        "from fixture import split_records; "
        "from pipeline import TrainOnlyScaler; "
        "s = split_records(); "
        "sc = TrainOnlyScaler().fit(s['train']); "
        "out = sc.transform(s['test']); "
        "assert out['shape'] == (99, 99), 'expected (99, 99), got ' + str(out['shape'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert test transformed shape == (99, 99) instead of (1, 2)",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    splits = split_records(SYNTHETIC_FIXTURE)
    held_out = splits["validation"] + splits["test"]

    scaler = TrainOnlyScaler().fit(splits["train"], held_out_records=held_out)
    params_before = scaler.get_params()
    train_out = scaler.transform(splits["train"])
    val_out = scaler.transform(splits["validation"])
    test_out = scaler.transform(splits["test"])
    params_after = scaler.get_params()

    contaminated_train = copy.deepcopy(splits["train"])
    contaminated_train.append(copy.deepcopy(splits["test"][0]))
    contamination_rejected = False
    contamination_error = ""
    try:
        TrainOnlyScaler().fit(contaminated_train, held_out_records=held_out)
    except ValueError as exc:
        contamination_rejected = True
        contamination_error = str(exc)

    inputs = {
        "dataset_metadata": DATASET_METADATA,
        "fixed_seed": FIXED_SEED,
        "synthetic_fixture": SYNTHETIC_FIXTURE,
        "split_record_ids": {
            "train": [r["record_id"] for r in splits["train"]],
            "validation": [r["record_id"] for r in splits["validation"]],
            "test": [r["record_id"] for r in splits["test"]],
        },
        "contaminated_train_ids": [r["record_id"] for r in contaminated_train],
    }

    cases = [
        {
            "case": "train_only_fit_and_transform_shapes_dtype_order",
            "expected": {
                "train_shape": [4, 2],
                "validation_shape": [1, 2],
                "test_shape": [1, 2],
                "dtype": "float",
                "feature_names": ["x1", "x2"],
                "params_unchanged_after_transform": True,
            },
            "actual": {
                "fitted_params": params_before,
                "train_out": {
                    "shape": list(train_out["shape"]),
                    "dtype": train_out["dtype"],
                    "feature_names": train_out["feature_names"],
                    "values": train_out["values"],
                },
                "validation_out": {
                    "shape": list(val_out["shape"]),
                    "dtype": val_out["dtype"],
                    "feature_names": val_out["feature_names"],
                    "values": val_out["values"],
                },
                "test_out": {
                    "shape": list(test_out["shape"]),
                    "dtype": test_out["dtype"],
                    "feature_names": test_out["feature_names"],
                    "values": test_out["values"],
                },
                "params_unchanged_after_transform": params_before == params_after,
            },
            "passed": (
                train_out["shape"] == (4, 2)
                and val_out["shape"] == (1, 2)
                and test_out["shape"] == (1, 2)
                and train_out["dtype"] == "float"
                and train_out["feature_names"] == ["x1", "x2"]
                and params_before == params_after
            ),
        },
        {
            "case": "deliberate_contamination_rejected",
            "expected": {"rejected": True},
            "actual": {"rejected": contamination_rejected, "error": contamination_error},
            "passed": contamination_rejected,
        },
    ]

    deliberate_fail = check_deliberate_failure()

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r33-t005",
        "-p",
        "test_*.py",
        "-v",
    ]
    unittest_proc = subprocess.run(
        unittest_cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )

    combined_output = unittest_proc.stdout + unittest_proc.stderr
    test_count = 0
    for line in combined_output.splitlines():
        if line.startswith("Ran ") and " test" in line:
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                test_count = int(parts[1])

    unittest_passed = (unittest_proc.returncode == 0) and (test_count > 0)

    all_cases_passed = True
    for c in cases:
        if not c["passed"]:
            all_cases_passed = False

    overall_passed = unittest_passed and all_cases_passed and deliberate_fail["passed"]

    tool_versions = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "offline_cpu_only": True,
        "third_party_dependencies": [],
        "git": {
            "branch": run_git_command(["rev-parse", "--abbrev-ref", "HEAD"]),
            "head_commit": run_git_command(["rev-parse", "--short", "HEAD"]),
        },
    }

    expected_vs_actual = {
        "task_id": "R33-T005",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t005 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "preprocessing_cases": cases,
        "overall_passed": overall_passed,
    }

    (WORK_DIR / "inputs.json").write_text(
        json.dumps(inputs, indent=2) + "\n", encoding="utf-8"
    )
    (WORK_DIR / "expected_vs_actual.json").write_text(
        json.dumps(expected_vs_actual, indent=2) + "\n", encoding="utf-8"
    )
    (WORK_DIR / "tool_versions.json").write_text(
        json.dumps(tool_versions, indent=2) + "\n", encoding="utf-8"
    )
    (WORK_DIR / "unittest_output.txt").write_text(
        '$ python3 -m unittest discover -s course-labs/r33-t005 -p "test_*.py" -v\n'
        "exit_code="
        + str(unittest_proc.returncode)
        + "\n\n"
        + combined_output,
        encoding="utf-8",
    )

    passed_count = 0
    for c in cases:
        if c["passed"]:
            passed_count += 1

    print(
        "R33-T005 checks: unittest="
        + str(test_count)
        + " tests (rc="
        + str(unittest_proc.returncode)
        + "), cases="
        + str(passed_count)
        + "/"
        + str(len(cases))
        + ", deliberate_fail_rc="
        + str(deliberate_fail["actual_returncode"])
        + ", overall_passed="
        + str(overall_passed)
    )

    if overall_passed:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
