"""Simple script that runs R33-T002 checks and saves proof in work/R33-T002/."""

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
WORK_DIR = REPO_ROOT / "work" / "R33-T002"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fixture import (
    DATASET_METADATA,
    EXPECTED_SPLIT_IDS,
    FIXED_SEED,
    SYNTHETIC_FIXTURE,
)
from manifest import (
    build_split_manifest,
    validate_split_manifest,
    write_split_manifest,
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


def build_inputs():
    """Create valid and invalid test inputs for expected-vs-actual checks."""
    base_rows = copy.deepcopy(SYNTHETIC_FIXTURE)

    grouped_rows = copy.deepcopy(base_rows)
    grouped_rows[0]["group_id"] = "gA"
    grouped_rows[1]["group_id"] = "gA"
    grouped_rows[2]["group_id"] = "gB"
    grouped_rows[3]["group_id"] = "gB"
    grouped_rows[4]["group_id"] = "gC"
    grouped_rows[5]["group_id"] = "gD"

    time_rows = copy.deepcopy(base_rows)
    for idx in range(len(time_rows)):
        time_rows[idx]["timestamp"] = 100 + idx

    return {
        "dataset_metadata": DATASET_METADATA,
        "fixed_seed": FIXED_SEED,
        "valid_synthetic_fixture": base_rows,
        "expected_split_ids": EXPECTED_SPLIT_IDS,
        "failure_cases": {
            "overlapping_record_ids": {
                "records": base_rows,
                "splits": {
                    "train": ["r1", "r2", "r3", "r4"],
                    "validation": ["r2", "r5"],
                    "test": ["r6"],
                },
            },
            "overlapping_group_ids": {
                "records": grouped_rows,
                "splits": {
                    "train": ["r1", "r3", "r4"],
                    "validation": ["r2", "r5"],
                    "test": ["r6"],
                },
            },
            "non_chronological_timestamps": {
                "records": time_rows,
                "splits": {
                    "train": ["r1", "r2", "r3", "r4"],
                    "validation": ["r6"],
                    "test": ["r5"],
                },
            },
        },
    }


def check_deliberate_failure():
    """Verify that changing an expected split causes a non-zero exit code."""
    code = (
        "import sys; sys.path.insert(0, 'course-labs/r33-t002'); "
        "from fixture import SYNTHETIC_FIXTURE; "
        "from manifest import build_split_manifest; "
        "m = build_split_manifest(SYNTHETIC_FIXTURE); "
        "assert m['splits']['test'] == ['r999'], 'expected r999, got ' + str(m['splits']['test'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert test split == ['r999'] instead of ['r6']",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    inputs = build_inputs()

    # 1. Valid manifest generation and saving split_manifest.json
    manifest_run_1 = build_split_manifest(inputs["valid_synthetic_fixture"], seed=FIXED_SEED)
    manifest_run_2 = build_split_manifest(inputs["valid_synthetic_fixture"], seed=FIXED_SEED)
    write_split_manifest(manifest_run_1, WORK_DIR / "split_manifest.json")

    cases = [
        {
            "case": "deterministic_split_manifest",
            "expected": {
                "splits": EXPECTED_SPLIT_IDS,
                "repeatable": True,
            },
            "actual": {
                "splits": manifest_run_1["splits"],
                "repeatable": manifest_run_1 == manifest_run_2,
            },
            "passed": (
                manifest_run_1["splits"] == EXPECTED_SPLIT_IDS
                and manifest_run_1 == manifest_run_2
            ),
        }
    ]

    for case_name in (
        "overlapping_record_ids",
        "overlapping_group_ids",
        "non_chronological_timestamps",
    ):
        case_data = inputs["failure_cases"][case_name]
        errors = validate_split_manifest(case_data["records"], case_data["splits"])
        cases.append(
            {
                "case": case_name,
                "expected": {"rejected": True},
                "actual": {"rejected": len(errors) > 0, "errors": errors},
                "passed": len(errors) > 0,
            }
        )

    deliberate_fail = check_deliberate_failure()

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r33-t002",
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
        "task_id": "R33-T002",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t002 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "manifest_cases": cases,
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
        '$ python3 -m unittest discover -s course-labs/r33-t002 -p "test_*.py" -v\n'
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
        "R33-T002 checks: unittest="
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
