"""Simple script that runs R33-T003 checks and saves proof in work/R33-T003/."""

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
WORK_DIR = REPO_ROOT / "work" / "R33-T003"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from baseline import (
    check_split_separation,
    evaluate_baseline,
    find_record_errors,
    fit_majority_baseline,
)
from fixture import (
    DATASET_METADATA,
    FIXED_SPLIT_IDS,
    SYNTHETIC_FIXTURE,
    get_fixed_splits,
)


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
    """Verify that a deliberately wrong expected result exits non-zero."""
    code = (
        "import sys; sys.path.insert(0, 'course-labs/r33-t003'); "
        "from fixture import get_fixed_splits; "
        "from baseline import fit_majority_baseline; "
        "s = get_fixed_splits(); "
        "m = fit_majority_baseline(s['train']); "
        "assert m['majority_label'] == 99, 'expected 99, got ' + str(m['majority_label'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert majority_label == 99 instead of 0",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    splits = get_fixed_splits(SYNTHETIC_FIXTURE)
    check_split_separation(splits["train"], splits["validation"], splits["test"])

    model = fit_majority_baseline(splits["train"])
    val_eval = evaluate_baseline(model, splits["validation"])
    test_eval = evaluate_baseline(model, splits["test"])

    bad_shape_rows = copy.deepcopy(splits["train"])
    bad_shape_rows[0]["pixels"] = [[0, 0], [0, 0]]
    bad_shape_errors = find_record_errors(bad_shape_rows)

    bad_dup_rows = copy.deepcopy(splits["train"])
    bad_dup_rows[1]["record_id"] = bad_dup_rows[0]["record_id"]
    bad_dup_errors = find_record_errors(bad_dup_rows)

    inputs = {
        "dataset_metadata": DATASET_METADATA,
        "synthetic_fixture": SYNTHETIC_FIXTURE,
        "fixed_split_ids": FIXED_SPLIT_IDS,
        "failure_cases": {
            "bad_pixel_shape": bad_shape_rows,
            "duplicate_record_id": bad_dup_rows,
        },
    }

    cases = [
        {
            "case": "majority_baseline_fit_and_held_out_eval",
            "expected": {
                "majority_label": 0,
                "train_class_counts": {"0": 2, "1": 1},
                "test_predictions": [0, 0],
                "test_accuracy": 0.5,
                "validation_accuracy": 0.0,
            },
            "actual": {
                "model": model,
                "test_eval": test_eval,
                "validation_eval": val_eval,
            },
            "passed": (
                model["majority_label"] == 0
                and test_eval["predictions"] == [0, 0]
                and test_eval["accuracy"] == 0.5
                and val_eval["accuracy"] == 0.0
            ),
        },
        {
            "case": "reject_bad_pixel_shape",
            "expected": {"rejected": True},
            "actual": {"rejected": len(bad_shape_errors) > 0, "errors": bad_shape_errors},
            "passed": len(bad_shape_errors) > 0,
        },
        {
            "case": "reject_duplicate_record_id",
            "expected": {"rejected": True},
            "actual": {"rejected": len(bad_dup_errors) > 0, "errors": bad_dup_errors},
            "passed": len(bad_dup_errors) > 0,
        },
    ]

    deliberate_fail = check_deliberate_failure()

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r33-t003",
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
        "task_id": "R33-T003",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t003 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "baseline_cases": cases,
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
        '$ python3 -m unittest discover -s course-labs/r33-t003 -p "test_*.py" -v\n'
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
        "R33-T003 checks: unittest="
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
