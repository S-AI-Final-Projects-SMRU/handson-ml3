"""Simple script that runs R33-T004 checks and saves proof in work/R33-T004/."""

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parents[1]
WORK_DIR = REPO_ROOT / "work" / "R33-T004"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fixture import (
    DATASET_METADATA,
    FIXED_SEED,
    FIXED_STRATIFIED_SPLIT,
    SYNTHETIC_FIXTURE,
)
from pipeline import cross_check_evaluation, evaluate_classification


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
    """Verify that a deliberately wrong expected metric exits non-zero."""
    code = (
        "import sys; sys.path.insert(0, 'course-labs/r33-t004'); "
        "from pipeline import evaluate_classification; "
        "res = evaluate_classification([1, 1, 0, 0], [1, 0, 1, 0]); "
        "assert res['precision'] == 0.99, 'expected 0.99, got ' + str(res['precision'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert precision == 0.99 instead of 0.5",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    concrete_truth = [1, 1, 0, 0]
    concrete_pred = [1, 0, 1, 0]
    zero_den_truth = [1, 1, 0, 0]
    zero_den_pred = [0, 0, 0, 0]

    split_ids = {}
    for split_name in ("train", "validation", "test"):
        ids = []
        for row in FIXED_STRATIFIED_SPLIT[split_name]:
            ids.append(row["record_id"])
        split_ids[split_name] = ids

    inputs = {
        "dataset_metadata": DATASET_METADATA,
        "fixed_seed": FIXED_SEED,
        "synthetic_fixture": SYNTHETIC_FIXTURE,
        "fixed_stratified_split_record_ids": split_ids,
        "evaluation_cases": {
            "concrete_metric_example": {"truth": concrete_truth, "prediction": concrete_pred},
            "zero_denominator_example": {"truth": zero_den_truth, "prediction": zero_den_pred},
        },
    }

    concrete_check = cross_check_evaluation(concrete_truth, concrete_pred, average="binary")
    macro_check = cross_check_evaluation(concrete_truth, concrete_pred, average="macro")
    zero_den_res = evaluate_classification(zero_den_truth, zero_den_pred, average="binary")

    cases = [
        {
            "case": "concrete_binary_precision_recall_0_5",
            "expected": {"precision": 0.5, "recall": 0.5, "cross_check_passed": True},
            "actual": concrete_check,
            "passed": (
                concrete_check["cross_check_passed"]
                and concrete_check["primary"]["precision"] == 0.5
                and concrete_check["primary"]["recall"] == 0.5
            ),
        },
        {
            "case": "concrete_macro_precision_recall_0_5",
            "expected": {"precision": 0.5, "recall": 0.5, "cross_check_passed": True},
            "actual": macro_check,
            "passed": (
                macro_check["cross_check_passed"]
                and macro_check["primary"]["precision"] == 0.5
                and macro_check["primary"]["recall"] == 0.5
            ),
        },
        {
            "case": "zero_denominator_precision_safe_0_0",
            "expected": {"precision": 0.0, "zero_denominator_precision": True},
            "actual": zero_den_res,
            "passed": (
                zero_den_res["precision"] == 0.0
                and zero_den_res["zero_denominator"]["precision"] is True
            ),
        },
    ]

    deliberate_fail = check_deliberate_failure()

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r33-t004",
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
        "task_id": "R33-T004",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t004 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "evaluation_cases": cases,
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
        '$ python3 -m unittest discover -s course-labs/r33-t004 -p "test_*.py" -v\n'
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
        "R33-T004 checks: unittest="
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
