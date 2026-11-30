"""KAN-282: every workflow job that can spend model credits waits for Approve on the `paid-runs` environment.

Offline: the workflow files are parsed as YAML; nothing calls GitHub.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
KEYS = ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
_NAMES = "|".join(KEYS)
# A read of a model key: secrets.NAME, secrets['NAME'], secrets["NAME"], or the whole secrets context.
KEY_REF = re.compile(
    r"secrets\.(?:" + _NAMES + r")\b"
    r"|secrets\[\s*\\?['\"](?:" + _NAMES + r")\\?['\"]\s*\]"
    r"|toJSON\(\s*secrets\s*\)",
    re.IGNORECASE,
)
EXEMPT_JOBS = {
    # Reads GEMINI_API_KEY on purpose, with no environment, and fails if it is non-empty: it proves the repo secret
    # is deleted (test_gate_dryrun.py checks it does nothing else with the key).
    ("gate-dryrun.yml", "real-no-env"),
}


def _workflows() -> dict[str, dict]:
    paths = sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
    return {p.name: yaml.safe_load(p.read_text(encoding="utf-8")) for p in paths}


def _environment_name(job: dict) -> str | None:
    env = job.get("environment")
    return env.get("name") if isinstance(env, dict) else env


def _uses_a_model_key(job: dict) -> bool:
    # The whole job mapping, so env, step env, `with`, `run`, `if` and anything else is covered.
    return bool(KEY_REF.search(json.dumps(job, default=str))) or job.get("secrets") == "inherit"


def _jobs_without_the_environment(name: str, wf: dict) -> list[str]:
    # A key read at workflow level (env: ...) reaches every job, so then every job needs the environment.
    top_level = {k: v for k, v in wf.items() if k != "jobs"}
    workflow_wide = _uses_a_model_key(top_level)
    return [
        f"{name}:{job_id}"
        for job_id, job in wf["jobs"].items()
        if (name, job_id) not in EXEMPT_JOBS
        and not _is_caller(job)
        and (workflow_wide or _uses_a_model_key(job))
        and _environment_name(job) != "paid-runs"
    ]


def test_every_job_that_reads_a_model_key_uses_the_paid_runs_environment() -> None:
    missing = [m for name, wf in _workflows().items() for m in _jobs_without_the_environment(name, wf)]
    assert not missing, f"jobs that read a model key without environment: paid-runs: {missing}"


def test_a_workflow_level_key_read_needs_the_environment_on_every_job() -> None:
    wf = {
        "env": {"K": "${{ secrets.GEMINI_API_KEY }}"},
        "jobs": {"a": {"environment": "paid-runs"}, "b": {"steps": []}, "c": {"environment": {"name": "other"}}},
    }
    assert _jobs_without_the_environment("x.yml", wf) == ["x.yml:b", "x.yml:c"]
    assert _jobs_without_the_environment("x.yml", {"jobs": {"b": {"steps": []}}}) == []


def test_the_key_pattern_catches_every_spelling() -> None:
    for text in (
        "${{ secrets.GEMINI_API_KEY }}",
        "${{ secrets['OPENAI_API_KEY'] }}",
        '${{ secrets["ANTHROPIC_API_KEY"] }}',
        "${{ toJSON(secrets) }}",
    ):
        assert _uses_a_model_key({"env": {"X": text}}), text
    assert _uses_a_model_key({"uses": "./x.yml", "secrets": "inherit"})
    assert not _uses_a_model_key({"env": {"X": "${{ secrets.RUNNER_ADMIN_TOKEN }}"}})


def _is_caller(job: dict) -> bool:
    return "uses" in job


# KAN-289: the runner admin token is a secret of the paid-runs environment, so only a job that waits for Approve reads it.
TOKEN_REF = re.compile(
    r"secrets\.RUNNER_ADMIN_TOKEN\b"
    r"|secrets\[\s*\\?['\"]RUNNER_ADMIN_TOKEN\\?['\"]\s*\]"
    r"|toJSON\(\s*secrets\s*\)",
    re.IGNORECASE,
)


def _reads_the_admin_token(node: dict) -> bool:
    return bool(TOKEN_REF.search(json.dumps(node, default=str))) or node.get("secrets") == "inherit"


def _token_readers_without_the_environment(name: str, wf: dict) -> list[str]:
    # A read at workflow level (env: ...) reaches every job. A caller job only passes the secret by name; the called
    # workflow's own jobs are checked when that file is.
    workflow_wide = _reads_the_admin_token({k: v for k, v in wf.items() if k != "jobs"})
    return [
        f"{name}:{job_id}"
        for job_id, job in wf["jobs"].items()
        if not _is_caller(job)
        and (workflow_wide or _reads_the_admin_token(job))
        and _environment_name(job) != "paid-runs"
    ]


def test_every_job_that_reads_the_runner_admin_token_uses_the_paid_runs_environment() -> None:
    missing = [m for name, wf in _workflows().items() for m in _token_readers_without_the_environment(name, wf)]
    assert not missing, f"jobs that read RUNNER_ADMIN_TOKEN without environment: paid-runs: {missing}"


def test_the_token_pattern_catches_every_spelling() -> None:
    for text in (
        "${{ secrets.RUNNER_ADMIN_TOKEN }}",
        "${{ secrets['RUNNER_ADMIN_TOKEN'] }}",
        '${{ secrets["RUNNER_ADMIN_TOKEN"] }}',
        "${{ toJSON(secrets) }}",
    ):
        assert _reads_the_admin_token({"env": {"X": text}}), text
    assert _reads_the_admin_token({"uses": "./x.yml", "secrets": "inherit"})
    assert not _reads_the_admin_token({"env": {"X": "${{ secrets.GEMINI_API_KEY }}"}})
    wf = {
        "env": {"T": "${{ secrets.RUNNER_ADMIN_TOKEN }}"},
        "jobs": {"a": {"environment": "paid-runs"}, "b": {"steps": []}, "c": {"environment": {"name": "other"}}},
    }
    assert _token_readers_without_the_environment("x.yml", wf) == ["x.yml:b", "x.yml:c"]
    read = {"env": {"T": "${{ secrets.RUNNER_ADMIN_TOKEN }}"}}
    one = {
        "jobs": {
            "a": {"environment": "paid-runs", **read},
            "b": dict(read),
            "c": {"steps": []},
            "d": {"uses": "./x.yml", "secrets": {"RUNNER_ADMIN_TOKEN": "${{ secrets.RUNNER_ADMIN_TOKEN }}"}},
        }
    }
    assert _token_readers_without_the_environment("x.yml", one) == ["x.yml:b"]


@pytest.mark.parametrize("callee", ["grounding.yml", "osworld-bench.yml"])
def test_every_caller_of_a_paid_workflow_passes_the_gemini_key(callee: str) -> None:
    # A dropped key reaches the called job as an empty string, so the run would fail late (or after the VM started).
    callers = [
        f"{name}:{job_id}"
        for name, wf in _workflows().items()
        for job_id, job in wf["jobs"].items()
        if str(job.get("uses", "")).endswith(f"/{callee}") and "GEMINI_API_KEY" not in (job.get("secrets") or {})
    ]
    assert not callers, f"callers of {callee} that do not pass GEMINI_API_KEY: {callers}"


def test_start_vm_checks_the_model_keys_before_anything_that_costs_money() -> None:
    steps = _workflows()["osworld-bench.yml"]["jobs"]["start-vm"]["steps"]
    check = next(i for i, s in enumerate(steps) if "secrets.GEMINI_API_KEY" in json.dumps(s))
    step = steps[check]
    assert check == 0  # the first step
    assert "exit 1" in step["run"] and '-z "$GEMINI_API_KEY"' in step["run"]
    # The provider's key is checked too, with the same gating as the bench job, so no other key reaches the step.
    assert step["env"]["ANTHROPIC_API_KEY"] == "${{ startsWith(inputs.model, 'claude') && secrets.ANTHROPIC_API_KEY || '' }}"
    assert step["env"]["OPENAI_API_KEY"] == "${{ startsWith(inputs.model, 'openai') && secrets.OPENAI_API_KEY || '' }}"
    assert '-z "$ANTHROPIC_API_KEY"' in step["run"] and '-z "$OPENAI_API_KEY"' in step["run"]
    auth = next(i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("google-github-actions/auth@"))
    start = next(i for i, s in enumerate(steps) if s.get("name") == "Start the VM")
    assert check < auth < start


def test_start_vm_checks_the_runner_token_before_the_vm_starts_without_putting_its_value_in_the_step() -> None:
    # KAN-289: a missing token must fail before the sign-in and the VM start (the VM bills), not at the runner step.
    steps = _workflows()["osworld-bench.yml"]["jobs"]["start-vm"]["steps"]
    check = steps[0]
    assert check["name"] == "Check the keys (and the runner token outside a dry run)"
    # Only whether it is set reaches the step, never the value; a dry run (gate-dryrun.yml passes no token) skips it.
    assert check["env"]["RUNNER_ADMIN_TOKEN_SET"] == "${{ secrets.RUNNER_ADMIN_TOKEN != '' }}"
    assert check["env"]["DRY_RUN"] == "${{ inputs.dry_run }}"
    assert '"$DRY_RUN" != "true"' in check["run"] and '"$RUNNER_ADMIN_TOKEN_SET" != "true"' in check["run"]
    assert "Missing from the paid-runs environment:" in check["run"] and "RUNNER_ADMIN_TOKEN" in check["run"]
    assert "${{ secrets.RUNNER_ADMIN_TOKEN }}" not in json.dumps(check)
    auth = next(i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("google-github-actions/auth@"))
    start = next(i for i, s in enumerate(steps) if s.get("name") == "Start the VM")
    assert 0 < auth < start
    # The runner step still checks the token itself.
    runner = next(s for s in steps if s.get("name") == "Start a one-job runner on the VM")
    assert '-z "$GH_ADMIN_TOKEN"' in runner["run"]


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash (KAN-195)")
@pytest.mark.parametrize(
    ("token_set", "dry_run", "exit_code"),
    [("true", "false", 0), ("false", "false", 1), ("true", "true", 0), ("false", "true", 0)],
)
def test_the_first_step_of_start_vm_runs_as_bash_and_checks_the_token_only_outside_a_dry_run(
    token_set: str, dry_run: str, exit_code: int
) -> None:
    # The step's own `run` text, executed the way Actions does (bash -e): the token check and its error text really work.
    steps = _workflows()["osworld-bench.yml"]["jobs"]["start-vm"]["steps"]
    env = {
        "PATH": os.environ["PATH"],
        "GEMINI_API_KEY": "k",
        "ANTHROPIC_API_KEY": "",
        "OPENAI_API_KEY": "",
        "MODEL": "",
        "RUNNER_ADMIN_TOKEN_SET": token_set,
        "DRY_RUN": dry_run,
    }
    result = subprocess.run(["bash", "-e", "-c", steps[0]["run"]], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == exit_code, result.stdout + result.stderr
    if exit_code:
        assert "::error::Missing from the paid-runs environment: RUNNER_ADMIN_TOKEN." in result.stdout
    else:
        assert "Missing" not in result.stdout


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash (KAN-195)")
def test_the_first_step_of_start_vm_names_a_missing_model_key_together_with_the_token() -> None:
    steps = _workflows()["osworld-bench.yml"]["jobs"]["start-vm"]["steps"]
    env = {
        "PATH": os.environ["PATH"],
        "GEMINI_API_KEY": "",
        "ANTHROPIC_API_KEY": "",
        "OPENAI_API_KEY": "",
        "MODEL": "",
        "RUNNER_ADMIN_TOKEN_SET": "false",
        "DRY_RUN": "false",
    }
    both = subprocess.run(["bash", "-e", "-c", steps[0]["run"]], env=env, capture_output=True, text=True, check=False)
    assert both.returncode == 1
    assert "Missing from the paid-runs environment: GEMINI_API_KEY RUNNER_ADMIN_TOKEN." in both.stdout


def test_no_caller_inherits_secrets() -> None:
    bad = [
        f"{name}:{job_id}"
        for name, wf in _workflows().items()
        for job_id, job in wf["jobs"].items()
        if _is_caller(job) and job.get("secrets") == "inherit"
    ]
    assert not bad, f"callers that use secrets: inherit (pass keys by name): {bad}"


def test_a_caller_passes_model_keys_by_name_to_a_callee_that_declares_them_and_gates_them() -> None:
    # A reusable workflow gets an empty value for a secret its caller does not pass, even when the called job
    # has the environment that holds it. So the caller names the key, the callee declares it, and every job
    # of the callee that reads a model key runs in paid-runs.
    workflows = _workflows()
    problems = []
    for name, wf in workflows.items():
        for job_id, job in wf["jobs"].items():
            passed = set(job.get("secrets") or {}) & set(KEYS) if _is_caller(job) and isinstance(job.get("secrets"), dict) else set()
            if not passed:
                continue
            uses = str(job["uses"])
            assert uses.startswith("./.github/workflows/"), f"{name}:{job_id} calls {uses}, not a local workflow"
            callee_name = uses.rsplit("/", 1)[-1]
            callee = workflows[callee_name]
            declared = set(callee[True]["workflow_call"].get("secrets") or {})
            if not passed <= declared:
                problems.append(f"{name}:{job_id} passes {sorted(passed - declared)} that {callee_name} does not declare")
            problems += _jobs_without_the_environment(callee_name, callee)
    assert not problems, problems


@pytest.mark.parametrize(
    ("file", "job"),
    [
        ("osworld-bench.yml", "start-vm"),
        ("osworld-bench.yml", "bench"),
        ("grounding.yml", "grounding"),
        ("grounding.yml", "dry-run"),
    ],
)
def test_the_paid_jobs_wait_for_approval(file: str, job: str) -> None:
    assert _environment_name(_workflows()[file]["jobs"][job]) == "paid-runs"
