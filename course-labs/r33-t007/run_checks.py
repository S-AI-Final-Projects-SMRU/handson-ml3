"""Simple script that runs R33-T007 checks and saves proof in work/R33-T007/."""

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
WORK_DIR = REPO_ROOT / "work" / "R33-T007"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from fixture import DATASET_METADATA, FIXED_SEED, SYNTHETIC_FIXTURE
from pipeline import (
    build_default_config,
    fit_and_predict_from_config,
    load_config,
    save_config,
    validate_config,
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
        "import sys; sys.path.insert(0, 'course-labs/r33-t007'); "
        "from fixture import SYNTHETIC_FIXTURE; "
        "from pipeline import build_default_config, fit_and_predict_from_config; "
        "cfg = build_default_config(SYNTHETIC_FIXTURE); "
        "res = fit_and_predict_from_config(cfg, SYNTHETIC_FIXTURE); "
        "assert res['predictions']['test'] == [999.0], 'expected 999.0, got ' + str(res['predictions']['test'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "description": "Deliberately assert test prediction == [999.0] instead of [11.0]",
        "expected_exit_nonzero": True,
        "actual_returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "passed": proc.returncode != 0,
    }


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    cfg = build_default_config(SYNTHETIC_FIXTURE, seed=FIXED_SEED)
    original_run = fit_and_predict_from_config(cfg, SYNTHETIC_FIXTURE)

    cfg_path = WORK_DIR / "config.json"
    save_config(cfg, cfg_path)
    reloaded_cfg = load_config(cfg_path, records=SYNTHETIC_FIXTURE)
    reloaded_run = fit_and_predict_from_config(reloaded_cfg, SYNTHETIC_FIXTURE)

    # Negative check 1: unknown field
    unknown_cfg = copy.deepcopy(cfg)
    unknown_cfg["unknown_field"] = True
    unknown_rejected = False
    unknown_err = ""
    try:
        validate_config(unknown_cfg)
    except ValueError as exc:
        unknown_rejected = True
        unknown_err = str(exc)

    # Negative check 2: contradictory settings (ols_1d with l2_penalty > 0)
    contra_cfg = copy.deepcopy(cfg)
    contra_cfg["algorithm"]["l2_penalty"] = 0.5
    contra_rejected = False
    contra_err = ""
    try:
        validate_config(contra_cfg)
    except ValueError as exc:
        contra_rejected = True
        contra_err = str(exc)

    # Negative check 3: incompatible input shape
    shape_rejected = False
    shape_err = ""
    try:
        fit_and_predict_from_config(cfg, SYNTHETIC_FIXTURE, raw_feature_matrix=[[0, 1, 99]])
    except ValueError as exc:
        shape_rejected = True
        shape_err = str(exc)

    inputs = {
        "dataset_metadata": DATASET_METADATA,
        "fixed_seed": FIXED_SEED,
        "synthetic_fixture": SYNTHETIC_FIXTURE,
        "saved_config_path": "work/R33-T007/config.json",
    }

    cases = [
        {
            "case": "reload_config_reconstructs_split_and_predictions",
            "expected": {
                "reloaded_equals_original_config": True,
                "reloaded_equals_original_run": True,
                "validation_predictions": [9.0],
                "test_predictions": [11.0],
            },
            "actual": {
                "reloaded_equals_original_config": reloaded_cfg == cfg,
                "reloaded_equals_original_run": reloaded_run == original_run,
                "reloaded_run": reloaded_run,
            },
            "passed": (
                reloaded_cfg == cfg
                and reloaded_run == original_run
                and reloaded_run["predictions"]["validation"] == [9.0]
                and reloaded_run["predictions"]["test"] == [11.0]
            ),
        },
        {
            "case": "reject_unknown_config_field",
            "expected": {"rejected": True},
            "actual": {"rejected": unknown_rejected, "error": unknown_err},
            "passed": unknown_rejected,
        },
        {
            "case": "reject_contradictory_algorithm_settings",
            "expected": {"rejected": True},
            "actual": {"rejected": contra_rejected, "error": contra_err},
            "passed": contra_rejected,
        },
        {
            "case": "reject_incompatible_input_shape",
            "expected": {"rejected": True},
            "actual": {"rejected": shape_rejected, "error": shape_err},
            "passed": shape_rejected,
        },
    ]

    deliberate_fail = check_deliberate_failure()

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r33-t007",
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
        "task_id": "R33-T007",
        "notice": DATASET_METADATA["performance_claim_warning"],
        "unittest": {
            "command": 'python3 -m unittest discover -s course-labs/r33-t007 -p "test_*.py" -v',
            "expected": {"returncode": 0, "nonzero_test_count": True},
            "actual": {"returncode": unittest_proc.returncode, "test_count": test_count},
            "passed": unittest_passed,
        },
        "deliberate_failure_probe": deliberate_fail,
        "config_cases": cases,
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
        '$ python3 -m unittest discover -s course-labs/r33-t007 -p "test_*.py" -v\n'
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
        "R33-T007 checks: unittest="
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
