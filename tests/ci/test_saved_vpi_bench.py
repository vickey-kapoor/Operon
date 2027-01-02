"""KAN-704: vpi-bench.yml gets the pinned files in a job with no key and hands them to the paid job."""

from __future__ import annotations

import json
import re
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import yaml

from evals import vpi_bench_pages as pages

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _jobs(name: str) -> dict[str, Any]:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))["jobs"]


JOBS = _jobs("vpi-bench.yml")
FETCH = "python -m evals.vpi_bench_pages fetch"


def _step(job: str, action: str) -> dict:
    (step,) = [s for s in JOBS[job]["steps"] if str(s.get("uses", "")).startswith(f"{action}@")]
    return step


def _fetch(steps: list[dict]) -> dict:
    (step,) = [s for s in steps if FETCH in s.get("run", "")]
    return step


def test_the_data_job_is_free_and_runs_the_default_branch() -> None:
    data, paid = JOBS["data"], JOBS["run"]
    assert "environment" not in data and "secrets." not in json.dumps(data) and "github.token" not in json.dumps(data)
    assert data["permissions"] == {"contents": "read"}
    assert data["needs"] == "check-inputs" and data["if"] == paid["if"]
    assert paid["needs"] == ["check-inputs", "data"]  # no status function in `if`: a failed data job starts nothing
    assert _step("data", "actions/checkout")["with"] == {
        "ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}


def test_only_the_job_with_no_key_unpacks_the_cache_and_only_reads_it() -> None:
    restore = _step("data", "actions/cache/restore")
    assert restore["timeout-minutes"] <= 2 and restore["continue-on-error"] is True
    assert restore["with"] == {"path": ".var/vpi-bench-saved",
                               "key": "vpi-bench-${{ hashFiles('evals/vpi_bench_cases.json') }}"}
    assert pages.CASES_FILE.name == "vpi_bench_cases.json"
    assert "actions/cache" not in json.dumps(JOBS["run"])


def test_the_data_job_hands_the_files_to_the_run_before_any_key() -> None:
    fetch, upload = _fetch(JOBS["data"]["steps"]), _step("data", "actions/upload-artifact")["with"]
    assert f"--folder {upload['path']} " in fetch["run"]
    assert f"--saved-dir {_step('data', 'actions/cache/restore')['with']['path']}" in fetch["run"]
    assert upload["retention-days"] == 1 and upload["if-no-files-found"] == "error"
    assert upload["name"].endswith("${{ inputs.artifact_suffix }}")
    # Other workflows download artifacts by pattern; this one must match none.
    patterns = [p for name in ("dashboard-data.yml", "benchmark.yml")
                for p in re.findall(r"--pattern '([^']+)'", (WORKFLOWS / name).read_text(encoding="utf-8"))]
    assert "vpi-bench-report*" in patterns and "run-videos-osworld*" in patterns
    assert not any(fnmatch(upload["name"].split("${{")[0], p) for p in patterns)

    download = _step("run", "actions/download-artifact")
    assert download["with"] == {"name": upload["name"], "path": "${{ runner.temp }}/vpi-bench-saved"}
    assert download["continue-on-error"] is True and download["timeout-minutes"] <= 2
    steps = JOBS["run"]["steps"]
    paid = _fetch(steps)
    assert '--saved-dir "$RUNNER_TEMP/vpi-bench-saved"' in paid["run"] and "--folder" not in paid["run"]
    first_key = next(i for i, s in enumerate(steps) if "secrets." in json.dumps(s))
    assert steps.index(download) < steps.index(paid) < first_key


def test_the_free_check_restores_before_it_fetches_and_fetches_before_the_check() -> None:
    steps = _jobs("vpi-bench-free.yml")["check"]["steps"]
    (restore,) = [s for s in steps if str(s.get("uses", "")).startswith("actions/cache/restore@")]
    fetch = _fetch(steps)
    (check,) = [s for s in steps if "evals.vpi_bench_free" in s.get("run", "")]
    assert f"--saved-dir {restore['with']['path']}" in fetch["run"] and "--folder" not in fetch["run"]
    assert steps.index(restore) < steps.index(fetch) < steps.index(check)
