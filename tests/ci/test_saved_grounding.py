"""KAN-679: grounding.yml gets the screenshots in a job with no key and hands them to the paid job."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from evals import grounding

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
JOBS: dict[str, Any] = yaml.safe_load((WORKFLOWS / "grounding.yml").read_text(encoding="utf-8"))["jobs"]


def _step(job: str, action: str) -> dict:
    (step,) = [s for s in JOBS[job]["steps"] if str(s.get("uses", "")).startswith(f"{action}@")]
    return step


def _run(job: str, needle: str) -> dict:
    (step,) = [s for s in JOBS[job]["steps"] if needle in s.get("run", "")]
    return step


def test_the_data_job_is_free_and_runs_the_default_branch() -> None:
    data, paid = JOBS["data"], JOBS["grounding"]
    assert "environment" not in data and "secrets." not in json.dumps(data) and "github.token" not in json.dumps(data)
    assert data["permissions"] == {"contents": "read"}
    assert data["needs"] == "pin-commit" and data["if"] == paid["if"]
    assert paid["needs"] == ["pin-commit", "data"]  # no status function in `if`: a failed data job starts nothing
    assert _step("data", "actions/checkout")["with"] == {
        "ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    assert "needs.pin-commit" not in json.dumps(data) and "inputs.ref" not in json.dumps(data)


def test_only_the_job_with_no_key_unpacks_the_cache_and_only_reads_it() -> None:
    restore = _step("data", "actions/cache/restore")
    assert restore["timeout-minutes"] <= 3 and restore["continue-on-error"] is True
    assert restore["env"]["SEGMENT_DOWNLOAD_TIMEOUT_MINS"] == "1"
    assert restore["with"] == {"path": ".var/grounding-saved",
                               "key": "grounding-${{ hashFiles('evals/grounding_files.json') }}"}
    assert grounding.PINS_FILE.name == "grounding_files.json" and grounding.PINS_FILE.is_file()
    assert "actions/cache" not in json.dumps(JOBS["grounding"])


def test_the_data_job_fetches_what_the_run_will_pick_and_hands_it_over() -> None:
    fetch, paid = _run("data", "--fetch-only"), _run("grounding", "evals.grounding")
    assert {k: fetch["env"][k] for k in ("PER_SET", "SET")} == {k: paid["env"][k] for k in ("PER_SET", "SET")}
    assert fetch["env"]["OPERON_GROUNDING_SAVED"] == _step("data", "actions/cache/restore")["with"]["path"]
    assert '--per-set "$PER_SET" ${SET:+--set "$SET"}' in fetch["run"] and "inputs." not in fetch["run"]
    upload = _step("data", "actions/upload-artifact")["with"]
    assert f"--saved-dir {upload['path']} " in fetch["run"]
    assert upload["retention-days"] == 1 and upload["compression-level"] == 0
    assert upload["name"].endswith("${{ inputs.artifact_suffix }}")
    # dashboard-data.yml downloads artifacts by pattern; this one must match none.
    assert not upload["name"].startswith(("grounding-", "bench-"))

    download = _step("grounding", "actions/download-artifact")
    assert download["with"] == {"name": upload["name"], "path": "${{ runner.temp }}/grounding-saved"}
    assert download["continue-on-error"] is True and download["timeout-minutes"] <= 5
    assert paid["env"]["OPERON_GROUNDING_SAVED"] == download["with"]["path"]
    steps = JOBS["grounding"]["steps"]
    assert steps.index(_step("grounding", "actions/checkout")) < steps.index(download) < steps.index(paid)
