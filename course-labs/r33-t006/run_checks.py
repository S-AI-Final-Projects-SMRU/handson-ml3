"""Simple script that runs R33-T006 checks and saves proof in work/R33-T006/."""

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
WORK_DIR = REPO_ROOT / "work" / "R33-T006"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fixture import DATASET_METADATA, FIXED_SEED, SYNTHETIC_FIXTURE, split_records
from pipeline import check_split_separation, run_smoke_pipeline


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
        "import sys; sys.path.insert(0, 'course-labs/r33-t006'); "
        "from fixture import split_records; "
        "from pipeline import run_smoke_pipeline; "
        "s = split_records(); "
        "res = run_smoke_pipeline(s['train'], s['validation'] + s['test']); "
        "assert res['step_count'] == 999, 'expected 999, got ' + str(res['step_count'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert step_count == 999 instead of 4",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    splits = split_records(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
    check_split_separation(splits["train"], splits["validation"], splits["test"])
    held_out = splits["validation"] + splits["test"]

    smoke_res = run_smoke_pipeline(
        splits["train"],
        held_out,
        epochs=1,
        max_steps=20,
        seed=FIXED_SEED,
    )

    excess_epochs_rejected = False
    excess_epochs_error = ""
    try:
        run_smoke_pipeline(splits["train"], held_out, epochs=2, max_steps=20, seed=FIXED_SEED)
    except ValueError as exc:
        excess_epochs_rejected = True
        excess_epochs_error = str(exc)

    bad_pixels_rows = copy.deepcopy(splits["train"])
    bad_pixels_rows[0]["pixels"][0][0] = 300
    bad_pixels_rejected = False
    bad_pixels_error = ""
    try:
        run_smoke_pipeline(bad_pixels_rows, held_out)
    except ValueError as exc:
        bad_pixels_rejected = True
        bad_pixels_error = str(exc)

    inputs = {
        "dataset_metadata": DATASET_METADATA,
        "fixed_seed": FIXED_SEED,
        "synthetic_fixture": SYNTHETIC_FIXTURE,
        "split_record_ids": {
            "train": [r["record_id"] for r in splits["train"]],
            "validation": [r["record_id"] for r in splits["validation"]],
            "test": [r["record_id"] for r in splits["test"]],
        },
        "smoke_bounds": {"max_samples": 32, "max_epochs": 1, "max_steps": 20},
    }

    cases = [
        {
            "case": "bounded_cpu_smoke_run",
            "expected": {
                "epochs_run": 1,
                "step_count": 4,
                "prediction_shape": [2],
                "reconstruction_shape": [2, 4, 4],
                "all_outputs_finite": True,
                "asserts_useful_accuracy": False,
            },
            "actual": {
                "model_kind": smoke_res["model_kind"],
                "epochs_run": smoke_res["epochs_run"],
                "step_count": smoke_res["step_count"],
                "final_train_loss": smoke_res["final_train_loss"],
                "held_out_loss": smoke_res["held_out_loss"],
                "predictions": smoke_res["predictions"],
                "prediction_shape": list(smoke_res["prediction_shape"]),
                "reconstruction_shape": list(smoke_res["reconstruction_shape"]),
                "all_outputs_finite": smoke_res["all_outputs_finite"],
                "asserts_useful_accuracy": smoke_res["asserts_useful_accuracy"],
            },
            "passed": (
                smoke_res["epochs_run"] == 1
                and smoke_res["step_count"] == 4
                and smoke_res["prediction_shape"] == (2,)
                and smoke_res["reconstruction_shape"] == (2, 4, 4)
                and smoke_res["all_outputs_finite"] is True
                and smoke_res["asserts_useful_accuracy"] is False
            ),
        },
        {
            "case": "reject_epochs_above_1",
            "expected": {"rejected": True},
            "actual": {"rejected": excess_epochs_rejected, "error": excess_epochs_error},
            "passed": excess_epochs_rejected,
        },
        {
            "case": "reject_out_of_range_pixel",
            "expected": {"rejected": True},
            "actual": {"rejected": bad_pixels_rejected, "error": bad_pixels_error},
            "passed": bad_pixels_rejected,
        },
    ]

    deliberate_fail = check_deliberate_failure()

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r33-t006",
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
        "task_id": "R33-T006",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t006 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "smoke_cases": cases,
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
        '$ python3 -m unittest discover -s course-labs/r33-t006 -p "test_*.py" -v\n'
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
        "R33-T006 checks: unittest="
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
