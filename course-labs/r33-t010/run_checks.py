"""Simple script that runs R33-T010 checks and saves proof in work/R33-T010/."""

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
WORK_DIR = REPO_ROOT / "work" / "R33-T010"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fixture import DATASET_METADATA, FIXED_SEED, SYNTHETIC_FIXTURE, split_records
from pipeline import (
    DEFAULT_TOLERANCE,
    compare_predictions_within_tolerance,
    fit_cleaning_regression,
    load_artifact_json,
    predict_with_artifact,
    save_artifact_json,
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
    """Verify that changing an expected result causes a non-zero exit code."""
    code = (
        "import sys; sys.path.insert(0, 'course-labs/r33-t010'); "
        "from fixture import split_records; "
        "from pipeline import fit_cleaning_regression, predict_with_artifact; "
        "s = split_records(); "
        "a = fit_cleaning_regression(s['train']); "
        "p = predict_with_artifact(a, [{'record_id': 'r6', 'x1': 5, 'x2': 1}]); "
        "assert p[0]['prediction'] == 999.0, 'expected 999.0, got ' + str(p[0]['prediction'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert prediction for r6 == 999.0 instead of 11.0",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    splits = split_records(SYNTHETIC_FIXTURE)
    artifact = fit_cleaning_regression(splits["train"], seed=FIXED_SEED)

    inference_rows = [
        {"record_id": "r5", "x1": 4, "x2": 1},
        {"record_id": "r6", "x1": 5, "x2": 1},
        {"record_id": "r-missing", "x1": None, "x2": 1},
    ]
    before_preds = predict_with_artifact(artifact, inference_rows)

    artifact_path = WORK_DIR / "model_artifact.json"
    save_artifact_json(artifact, artifact_path)
    reloaded = load_artifact_json(artifact_path)
    after_preds = predict_with_artifact(reloaded, inference_rows)
    cmp_res = compare_predictions_within_tolerance(
        before_preds, after_preds, tolerance=DEFAULT_TOLERANCE
    )

    # Negative check 1: untrusted pickle refused
    pickle_rejected = False
    pickle_err = ""
    try:
        load_artifact_json("work/R33-T010/untrusted.pkl")
    except ValueError as exc:
        pickle_rejected = True
        pickle_err = str(exc)

    # Negative check 2: schema_version mismatch
    bad_ver_path = WORK_DIR / "_tmp_bad_version.json"
    bad_ver = copy.deepcopy(artifact)
    bad_ver["schema_version"] = "99.0"
    bad_ver_path.write_text(json.dumps(bad_ver), encoding="utf-8")
    version_rejected = False
    version_err = ""
    try:
        load_artifact_json(bad_ver_path)
    except ValueError as exc:
        version_rejected = True
        version_err = str(exc)
    finally:
        if bad_ver_path.exists():
            bad_ver_path.unlink()

    inputs = {
        "dataset_metadata": DATASET_METADATA,
        "fixed_seed": FIXED_SEED,
        "synthetic_fixture": SYNTHETIC_FIXTURE,
        "split_record_ids": {
            "train": [r["record_id"] for r in splits["train"]],
            "validation": [r["record_id"] for r in splits["validation"]],
            "test": [r["record_id"] for r in splits["test"]],
        },
        "inference_rows_without_target_or_training_data": inference_rows,
        "saved_artifact_path": "work/R33-T010/model_artifact.json",
    }

    cases = [
        {
            "case": "before_after_predictions_agree_within_tolerance",
            "expected": {
                "within_tolerance": True,
                "max_abs_diff": 0.0,
                "predictions": [9.0, 11.0, 4.0],
            },
            "actual": {
                "before_preds": before_preds,
                "after_preds": after_preds,
                "comparison": cmp_res,
            },
            "passed": (
                cmp_res["within_tolerance"] is True
                and cmp_res["max_abs_diff"] == 0.0
                and [p["prediction"] for p in after_preds] == [9.0, 11.0, 4.0]
            ),
        },
        {
            "case": "reject_untrusted_pickle",
            "expected": {"rejected": True},
            "actual": {"rejected": pickle_rejected, "error": pickle_err},
            "passed": pickle_rejected,
        },
        {
            "case": "reject_schema_version_mismatch",
            "expected": {"rejected": True},
            "actual": {"rejected": version_rejected, "error": version_err},
            "passed": version_rejected,
        },
    ]

    deliberate_fail = check_deliberate_failure()

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r33-t010",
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
        "task_id": "R33-T010",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t010 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "serialization_cases": cases,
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
        '$ python3 -m unittest discover -s course-labs/r33-t010 -p "test_*.py" -v\n'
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
        "R33-T010 checks: unittest="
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
