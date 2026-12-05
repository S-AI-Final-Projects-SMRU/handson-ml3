"""Simple script that runs all checks and saves proof files in work/R33-T001/."""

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
WORK_DIR = REPO_ROOT / "work" / "R33-T001"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fixture import (
    DATASET_METADATA,
    FIXED_SEED,
    FIXED_STRATIFIED_SPLIT,
    SYNTHETIC_FIXTURE,
)
from validator import validate_records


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


def build_inputs():
    """Create the valid input and all 6 broken test inputs."""
    base_rows = copy.deepcopy(SYNTHETIC_FIXTURE)

    missing_id_rows = copy.deepcopy(base_rows)
    del missing_id_rows[1]["record_id"]
    missing_id_rows[2]["group_id"] = None

    duplicate_id_rows = copy.deepcopy(base_rows)
    duplicate_id_rows[5]["record_id"] = "rec-01"

    malformed_text_rows = copy.deepcopy(base_rows)
    malformed_text_rows[0]["record_id"] = "   "
    malformed_text_rows[3]["group_id"] = 404
    malformed_text_rows[4]["group_id"] = "grp-01\n"
    malformed_text_rows[5]["group_id"] = " grp-02"

    malformed_numeric_rows = copy.deepcopy(base_rows)
    malformed_numeric_rows[0]["x1"] = "not-a-number"
    malformed_numeric_rows[1]["x2"] = float("nan")
    malformed_numeric_rows[2]["x1"] = float("inf")
    malformed_numeric_rows[3]["x2"] = True
    malformed_numeric_rows[4]["label"] = 0.5
    malformed_numeric_rows[5]["label"] = 2

    malformed_tensor_rows = copy.deepcopy(base_rows)
    malformed_tensor_rows[0]["x1"] = [0, 1]
    malformed_tensor_rows[1]["tensor"] = [1]
    malformed_tensor_rows[2]["tensor"] = [2, "bad"]

    bad_batch_tensor = []
    for row in base_rows:
        bad_batch_tensor.append([row["x1"], row["x2"]])
    bad_batch_tensor[3] = [3]
    bad_batch_tensor[6] = [6, float("nan")]

    split_ids = {}
    for split_name in ("train", "validation", "test"):
        ids = []
        for row in FIXED_STRATIFIED_SPLIT[split_name]:
            ids.append(row["record_id"])
        split_ids[split_name] = ids

    return {
        "dataset_metadata": DATASET_METADATA,
        "fixed_seed": FIXED_SEED,
        "valid_synthetic_fixture": base_rows,
        "fixed_stratified_split_record_ids": split_ids,
        "failure_cases": {
            "missing_ids": missing_id_rows,
            "duplicate_record_id": duplicate_id_rows,
            "malformed_text": malformed_text_rows,
            "malformed_numeric": malformed_numeric_rows,
            "malformed_inline_tensor": malformed_tensor_rows,
            "malformed_batch_tensor": bad_batch_tensor,
        },
    }


def check_one_case(name, records, expected_valid, expected_error_count, feature_tensor=None):
    """Run validate_records on one case and compare expected vs actual."""
    actual = validate_records(records, feature_tensor=feature_tensor)
    passed = (
        actual["is_valid"] == expected_valid
        and actual["total_records"] == len(records)
        and len(actual["errors"]) == expected_error_count
    )
    return {
        "case": name,
        "expected": {
            "is_valid": expected_valid,
            "total_records": len(records),
            "error_count": expected_error_count,
        },
        "actual": actual,
        "passed": passed,
    }


def check_deliberate_failure():
    """Verify that a wrong expected value makes Python exit non-zero."""
    code = (
        "import sys; sys.path.insert(0, 'course-labs/r33-t001'); "
        "from fixture import SYNTHETIC_FIXTURE; "
        "from validator import validate_records; "
        "res = validate_records(SYNTHETIC_FIXTURE); "
        "assert res['total_records'] == 999, 'expected 999, got ' + str(res['total_records'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert total_records == 999 instead of 8",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    inputs = build_inputs()
    cases = [
        check_one_case("valid_synthetic_fixture", inputs["valid_synthetic_fixture"], True, 0),
        check_one_case("missing_ids", inputs["failure_cases"]["missing_ids"], False, 2),
        check_one_case("duplicate_record_id", inputs["failure_cases"]["duplicate_record_id"], False, 1),
        check_one_case("malformed_text", inputs["failure_cases"]["malformed_text"], False, 4),
        check_one_case("malformed_numeric", inputs["failure_cases"]["malformed_numeric"], False, 6),
        check_one_case(
            "malformed_inline_tensor", inputs["failure_cases"]["malformed_inline_tensor"], False, 3
        ),
        check_one_case(
            "malformed_batch_tensor",
            inputs["valid_synthetic_fixture"],
            False,
            2,
            feature_tensor=inputs["failure_cases"]["malformed_batch_tensor"],
        ),
    ]

    deliberate_fail = check_deliberate_failure()

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r33-t001",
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
        "task_id": "R33-T001",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t001 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "validation_cases": cases,
        "overall_passed": overall_passed,
    }

    (WORK_DIR / "inputs.json").write_text(
        json.dumps(inputs, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    (WORK_DIR / "expected_vs_actual.json").write_text(
        json.dumps(expected_vs_actual, indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    (WORK_DIR / "tool_versions.json").write_text(
        json.dumps(tool_versions, indent=2) + "\n",
        encoding="utf-8",
    )
    (WORK_DIR / "unittest_output.txt").write_text(
        '$ python3 -m unittest discover -s course-labs/r33-t001 -p "test_*.py" -v\n'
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
        "R33-T001 checks: unittest="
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
