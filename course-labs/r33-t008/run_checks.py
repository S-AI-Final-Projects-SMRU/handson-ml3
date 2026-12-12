"""Simple script that runs R33-T008 checks and saves proof in work/R33-T008/."""

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parents[1]
WORK_DIR = REPO_ROOT / "work" / "R33-T008"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fixture import DATASET_METADATA, FIXED_SEED, SYNTHETIC_FIXTURE, split_records
from pipeline import build_error_analysis_report, run_error_analysis_smoke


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
        "import sys; sys.path.insert(0, 'course-labs/r33-t008'); "
        "from pipeline import run_error_analysis_smoke; "
        "res = run_error_analysis_smoke(); "
        "assert res['report']['error_count'] == 99, 'expected 99, got ' + str(res['report']['error_count'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert error_count == 99 instead of 1",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    splits = split_records(SYNTHETIC_FIXTURE)
    smoke_outcome = run_error_analysis_smoke(
        SYNTHETIC_FIXTURE,
        wrong_record_id="r6",
        wrong_prediction=20.0,
    )
    report = smoke_outcome["report"]

    # Also test multi-reason aggregate consistency on train rows
    multi_report = build_error_analysis_report(
        splits["train"],
        [1.0, 0.0, 9.0, 12.0],
    )

    inputs = {
        "dataset_metadata": DATASET_METADATA,
        "fixed_seed": FIXED_SEED,
        "synthetic_fixture": SYNTHETIC_FIXTURE,
        "split_record_ids": {
            "train": [r["record_id"] for r in splits["train"]],
            "validation": [r["record_id"] for r in splits["validation"]],
            "test": [r["record_id"] for r in splits["test"]],
        },
        "injected_wrong_prediction": {"record_id": "r6", "predicted": 20.0},
        "multi_error_predictions_for_train": [1.0, 0.0, 9.0, 12.0],
    }

    cases = [
        {
            "case": "injected_wrong_prediction_only_in_report",
            "expected": {
                "error_count": 1,
                "correct_count": 1,
                "error_record_ids": ["r6"],
                "reason_counts": {"over_prediction": 1},
            },
            "actual": report,
            "passed": (
                report["error_count"] == 1
                and report["correct_count"] == 1
                and [r["record_id"] for r in report["error_rows"]] == ["r6"]
                and report["reason_counts"] == {"over_prediction": 1}
            ),
        },
        {
            "case": "aggregate_counts_match_detailed_rows",
            "expected": {
                "error_count": 3,
                "correct_count": 1,
                "reason_counts": {"under_prediction": 1, "over_prediction": 2},
            },
            "actual": multi_report,
            "passed": (
                multi_report["error_count"] == len(multi_report["error_rows"]) == 3
                and sum(multi_report["reason_counts"].values()) == multi_report["error_count"]
                and multi_report["reason_counts"] == {"under_prediction": 1, "over_prediction": 2}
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
        "course-labs/r33-t008",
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
        "task_id": "R33-T008",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t008 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "error_analysis_cases": cases,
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
        '$ python3 -m unittest discover -s course-labs/r33-t008 -p "test_*.py" -v\n'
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
        "R33-T008 checks: unittest="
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
