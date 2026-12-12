"""Simple script that runs R33-T009 checks and saves proof in work/R33-T009/."""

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
WORK_DIR = REPO_ROOT / "work" / "R33-T009"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fixture import (
    DATASET_METADATA,
    FIXED_SEED,
    FIXED_STRATIFIED_SPLIT,
    SYNTHETIC_FIXTURE,
)
from pipeline import (
    evaluate_order_invariance,
    fit_threshold_classifier,
    permute_records_safely,
    predict_aligned_by_id,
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
        "import sys; sys.path.insert(0, 'course-labs/r33-t009'); "
        "from fixture import FIXED_STRATIFIED_SPLIT; "
        "from pipeline import evaluate_order_invariance; "
        "s = FIXED_STRATIFIED_SPLIT; "
        "res = evaluate_order_invariance(s['train'], s['validation'] + s['test']); "
        "assert res['original_accuracy'] == 0.123, 'expected 0.123, got ' + str(res['original_accuracy'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert original_accuracy == 0.123 instead of 1.0",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    splits = FIXED_STRATIFIED_SPLIT
    held_out = splits["validation"] + splits["test"]
    invariance_res = evaluate_order_invariance(splits["train"], held_out, seed=FIXED_SEED)

    model = fit_threshold_classifier(splits["train"])

    # Negative check 1: missing field
    missing_rows = copy.deepcopy(splits["test"])
    del missing_rows[0]["x2"]
    missing_rejected = False
    missing_err = ""
    try:
        predict_aligned_by_id(model, missing_rows)
    except ValueError as exc:
        missing_rejected = True
        missing_err = str(exc)

    # Negative check 2: unseen category/token
    token_rows = copy.deepcopy(splits["test"])
    token_rows[0]["x1"] = "unseen_token"
    token_rejected = False
    token_err = ""
    try:
        predict_aligned_by_id(model, token_rows)
    except ValueError as exc:
        token_rejected = True
        token_err = str(exc)

    # Negative check 3: shape mismatch
    shape_rejected = False
    shape_err = ""
    try:
        predict_aligned_by_id(model, splits["test"], raw_feature_matrix=[[3, 1, 99], [7, 1, 99]])
    except ValueError as exc:
        shape_rejected = True
        shape_err = str(exc)

    # Negative check 4: time order randomization blocked
    timed_rows = copy.deepcopy(SYNTHETIC_FIXTURE)
    for idx in range(len(timed_rows)):
        timed_rows[idx]["timestamp"] = 100 + idx
    time_rejected = False
    time_err = ""
    try:
        permute_records_safely(timed_rows, seed=FIXED_SEED)
    except ValueError as exc:
        time_rejected = True
        time_err = str(exc)

    inputs = {
        "dataset_metadata": DATASET_METADATA,
        "fixed_seed": FIXED_SEED,
        "synthetic_fixture": SYNTHETIC_FIXTURE,
        "fixed_stratified_split_record_ids": {
            "train": [r["record_id"] for r in splits["train"]],
            "validation": [r["record_id"] for r in splits["validation"]],
            "test": [r["record_id"] for r in splits["test"]],
        },
    }

    cases = [
        {
            "case": "record_order_permutation_preserves_id_aligned_result",
            "expected": {
                "preserved_after_id_alignment": True,
                "claims_broad_adversarial_robustness": False,
            },
            "actual": invariance_res,
            "passed": (
                invariance_res["preserved_after_id_alignment"] is True
                and invariance_res["claims_broad_adversarial_robustness"] is False
            ),
        },
        {
            "case": "reject_missing_field",
            "expected": {"rejected": True},
            "actual": {"rejected": missing_rejected, "error": missing_err},
            "passed": missing_rejected,
        },
        {
            "case": "reject_unseen_category_or_token",
            "expected": {"rejected": True},
            "actual": {"rejected": token_rejected, "error": token_err},
            "passed": token_rejected,
        },
        {
            "case": "reject_shape_mismatch",
            "expected": {"rejected": True},
            "actual": {"rejected": shape_rejected, "error": shape_err},
            "passed": shape_rejected,
        },
        {
            "case": "reject_time_order_randomization",
            "expected": {"rejected": True},
            "actual": {"rejected": time_rejected, "error": time_err},
            "passed": time_rejected,
        },
    ]

    deliberate_fail = check_deliberate_failure()

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r33-t009",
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
        "task_id": "R33-T009",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t009 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "robustness_cases": cases,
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
        '$ python3 -m unittest discover -s course-labs/r33-t009 -p "test_*.py" -v\n'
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
        "R33-T009 checks: unittest="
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
