"""KAN-282: every workflow job that can spend model credits waits for Approve on the `paid-runs` environment.

Offline: the workflow files are parsed as YAML; nothing calls GitHub.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from fnmatch import fnmatch
from pathlib import Path

import pytest
import yaml

from evals import bench_runner, mind2web, osworld_v2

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
    # is deleted (test_gate_dryrun.py checks it does nothing else with the key). It also asks whether the runner token
    # is set (TOKEN_SET_EXEMPT_JOBS below allows only that true/false read).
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


# KAN-289, KAN-497: the runner admin token and the Hugging Face token are secrets of the paid-runs environment, so only
# a job that waits for Approve reads them. A read is secrets.NAME, secrets['NAME'], secrets["NAME"], a computed index
# (secrets[format(...)], secrets[inputs.x]: it could name a token), secrets.*, or the whole context (toJSON(secrets)).
GUARDED_TOKENS = ("RUNNER_ADMIN_TOKEN", "HF_TOKEN")
_NAMES = "|".join(GUARDED_TOKENS)
TOKEN_REF = re.compile(
    rf"secrets\.(?:{_NAMES})\b"
    r"|secrets\.\*"
    rf"|secrets\[\s*(?!\\?['\"](?!(?:{_NAMES})\\?['\"]))"
    r"|toJSON\(\s*secrets\s*\)",
    re.IGNORECASE,
)
# The one read allowed outside the environment: gate-dryrun.yml's real-no-env job asks only whether each repo secret is
# set (true or false, never the value) and fails when it is, which proves the repo secret is deleted.
TOKEN_SET_CHECKS = tuple(f"${{{{ secrets.{name} != '' }}}}" for name in GUARDED_TOKENS)
TOKEN_SET_EXEMPT_JOBS = {("gate-dryrun.yml", "real-no-env")}


def _reads_a_guarded_token(node: dict, allow_set_check: bool = False) -> bool:
    text = json.dumps(node, default=str)
    if allow_set_check:
        for check in TOKEN_SET_CHECKS:
            text = text.replace(check, "")
    return bool(TOKEN_REF.search(text))


def _token_readers_without_the_environment(name: str, wf: dict) -> list[str]:
    # A read at workflow level (env: ...) reaches every job. A caller job only passes the secret by name (and
    # _token_passed_outside_the_repo checks to whom); the called workflow's own jobs are checked when that file is.
    workflow_wide = _reads_a_guarded_token({k: v for k, v in wf.items() if k != "jobs"})
    return [
        f"{name}:{job_id}"
        for job_id, job in wf["jobs"].items()
        if not _is_caller(job)
        and (workflow_wide or _reads_a_guarded_token(job, allow_set_check=(name, job_id) in TOKEN_SET_EXEMPT_JOBS))
        and _environment_name(job) != "paid-runs"
    ]


def _token_passed_outside_the_repo(name: str, wf: dict) -> list[str]:
    # A caller that hands the token to a reusable workflow outside this repo would give it away.
    return [
        f"{name}:{job_id}"
        for job_id, job in wf["jobs"].items()
        if _is_caller(job)
        and _reads_a_guarded_token({"secrets": job.get("secrets")})
        and not str(job["uses"]).startswith("./.github/workflows/")
    ]


def test_every_job_that_reads_a_guarded_token_uses_the_paid_runs_environment() -> None:
    missing = [m for name, wf in _workflows().items() for m in _token_readers_without_the_environment(name, wf)]
    assert not missing, f"jobs that read {GUARDED_TOKENS} without environment: paid-runs: {missing}"


def test_no_caller_passes_a_guarded_token_outside_this_repo() -> None:
    outside = [m for name, wf in _workflows().items() for m in _token_passed_outside_the_repo(name, wf)]
    assert not outside, f"callers that pass {GUARDED_TOKENS} to a workflow of another repo: {outside}"


def test_the_token_pattern_catches_every_spelling() -> None:
    computed = (
        "${{ secrets[format('RUNNER_{0}', 'ADMIN_TOKEN')] }}",
        "${{ secrets[inputs.name] }}",
        "${{ join(secrets.*, '') }}",
        "${{ toJSON(secrets) }}",
    )
    named = [
        text
        for name in ("RUNNER_ADMIN_TOKEN", "HF_TOKEN")
        for text in (f"${{{{ secrets.{name} }}}}", f"${{{{ secrets['{name}'] }}}}", f'${{{{ secrets["{name}"] }}}}')
    ]
    for text in (*named, *computed):
        assert _reads_a_guarded_token({"env": {"X": text}}), text
    for text in ("${{ secrets.GEMINI_API_KEY }}", "${{ secrets['GEMINI_API_KEY'] }}", '${{ secrets["OPENAI_API_KEY"] }}'):
        assert not _reads_a_guarded_token({"env": {"X": text}}), text
    # Only the exact true/false check is allowed in the exempt job, and only there.
    for name, set_check in zip(GUARDED_TOKENS, TOKEN_SET_CHECKS, strict=True):
        check = {"env": {"X": set_check}}
        assert _reads_a_guarded_token(check) and not _reads_a_guarded_token(check, allow_set_check=True), name
        assert _reads_a_guarded_token({"env": {"X": f"${{{{ secrets.{name} }}}}"}}, allow_set_check=True), name
        gate = {"jobs": {"real-no-env": dict(check), "other": dict(check)}}
        assert _token_readers_without_the_environment("gate-dryrun.yml", gate) == ["gate-dryrun.yml:other"], name
    # A caller that passes the token outside this repo is flagged; one that passes it to a local workflow is not.
    token = {"RUNNER_ADMIN_TOKEN": "${{ secrets.RUNNER_ADMIN_TOKEN }}"}
    callers = {"jobs": {"a": {"uses": "other/repo/.github/workflows/x.yml@main", "secrets": token},
                        "b": {"uses": "./.github/workflows/x.yml", "secrets": token},
                        "c": {"uses": "other/repo/.github/workflows/x.yml@main", "secrets": {"GEMINI_API_KEY": "x"}}}}
    assert _token_passed_outside_the_repo("x.yml", callers) == ["x.yml:a"]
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
            "d": {"uses": "./x.yml", "secrets": {"RUNNER_ADMIN_TOKEN": "${{ secrets.RUNNER_ADMIN_TOKEN }}"}},  # a caller: skipped
        }
    }
    assert _token_readers_without_the_environment("x.yml", one) == ["x.yml:b"]
    hf = {"env": {"T": "${{ secrets.HF_TOKEN }}"}}
    assert _token_readers_without_the_environment("x.yml", {"jobs": {"a": dict(hf)}}) == ["x.yml:a"]
    outside = {"jobs": {"a": {"uses": "other/repo/.github/workflows/x.yml@main", "secrets": {"HF_TOKEN": hf["env"]["T"]}}}}
    assert _token_passed_outside_the_repo("x.yml", outside) == ["x.yml:a"]


@pytest.mark.parametrize("callee", ["grounding.yml", "osworld-bench.yml", "mind2web.yml", "webarena.yml", "webgames.yml",
                                    "vpi-bench.yml", "osworld-vm-start.yml"])
def test_every_caller_of_a_paid_workflow_passes_the_gemini_key(callee: str) -> None:
    # A dropped key reaches the called job as an empty string, so the run would fail late (or after the VM started).
    callers = [
        f"{name}:{job_id}"
        for name, wf in _workflows().items()
        for job_id, job in wf["jobs"].items()
        if str(job.get("uses", "")).endswith(f"/{callee}") and "GEMINI_API_KEY" not in (job.get("secrets") or {})
    ]
    assert not callers, f"callers of {callee} that do not pass GEMINI_API_KEY: {callers}"


# The one start of the VM, shared by every benchmark on it (KAN-511).
START_VM_FILES = ["osworld-vm-start.yml"]


@pytest.mark.parametrize("file", START_VM_FILES)
def test_start_vm_checks_the_model_keys_before_anything_that_costs_money(file: str) -> None:
    steps = _workflows()[file]["jobs"]["start-vm"]["steps"]
    check = next(i for i, s in enumerate(steps) if "secrets.GEMINI_API_KEY" in json.dumps(s))
    step = steps[check]
    assert check == 0  # the first step
    assert "exit 1" in step["run"] and '-z "$GEMINI_API_KEY"' in step["run"]
    # The provider's key is checked too, with the same gating as the bench job, so no other key reaches the step.
    assert step["env"]["ANTHROPIC_API_KEY"] == (  # KAN-516: a planner model needs it whatever the screen model is
        "${{ (startsWith(inputs.model, 'claude') || inputs.planner != '') && secrets.ANTHROPIC_API_KEY || '' }}"
    )
    assert step["env"]["PLANNER"] == "${{ inputs.planner }}"
    assert step["env"]["OPENAI_API_KEY"] == (
        "${{ (startsWith(inputs.model, 'openai') || startsWith(inputs.model, 'gpt-')) && secrets.OPENAI_API_KEY || '' }}"
    )
    assert '-z "$ANTHROPIC_API_KEY"' in step["run"] and '-z "$OPENAI_API_KEY"' in step["run"]
    auth = next(i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("google-github-actions/auth@"))
    start = next(i for i, s in enumerate(steps) if s.get("name") == "Start the VM")
    assert check < auth < start


@pytest.mark.parametrize("file", START_VM_FILES)
def test_start_vm_checks_the_runner_token_before_the_vm_starts_without_putting_its_value_in_the_step(file: str) -> None:
    # KAN-289: a missing token must fail before the sign-in and the VM start (the VM bills), not at the runner step.
    steps = _workflows()[file]["jobs"]["start-vm"]["steps"]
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


@pytest.mark.parametrize("file", START_VM_FILES)
def test_start_vm_proves_the_token_works_before_the_vm_starts_and_mints_after(file: str) -> None:
    # KAN-289: the cleanup lists the runners and asks for a registration token (dropped unread), so an expired token or one without Administration write fails
    # before the VM starts and bills. The token is on that step and the runner step only.
    steps = _workflows()[file]["jobs"]["start-vm"]["steps"]
    names = [s.get("name") for s in steps]
    cleanup = names.index("Check the runner token and remove leftover runners")
    start_vm = names.index("Start the VM")
    runner = names.index("Start a one-job runner on the VM")
    assert cleanup < start_vm < runner
    assert steps[cleanup]["run"] == "bash scripts/bench-runners/jit-runner.sh cleanup operon-osworld"
    assert steps[cleanup]["if"] == "inputs.dry_run != 'true'"
    assert steps[cleanup]["env"]["GH_ADMIN_TOKEN"] == "${{ secrets.RUNNER_ADMIN_TOKEN }}"
    assert "jit-runner.sh start linux" in steps[runner]["run"] and "operon-osworld" not in steps[runner]["run"] and "cleanup" not in steps[runner]["run"]
    holders = [s.get("name") or s.get("uses") for s in steps if "${{ secrets.RUNNER_ADMIN_TOKEN }}" in json.dumps(s)]
    assert holders == [names[cleanup], names[runner]]  # the first step only gets `!= ''`: true or false
    # The checkout the script comes from is before the cleanup.
    assert any(str(s.get("uses", "")).startswith("actions/checkout@") for s in steps[:cleanup])


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash (KAN-195)")
@pytest.mark.parametrize(
    ("token_set", "dry_run", "exit_code"),
    [("true", "false", 0), ("false", "false", 1), ("true", "true", 0), ("false", "true", 0)],
)
@pytest.mark.parametrize("file", START_VM_FILES)
def test_the_first_step_of_start_vm_runs_as_bash_and_checks_the_token_only_outside_a_dry_run(
    file: str, token_set: str, dry_run: str, exit_code: int
) -> None:
    # The step's own `run` text, executed the way Actions does (bash -e): the token check and its error text really work.
    steps = _workflows()[file]["jobs"]["start-vm"]["steps"]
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
@pytest.mark.parametrize("file", START_VM_FILES)
def test_the_first_step_of_start_vm_names_a_missing_model_key_together_with_the_token(file: str) -> None:
    steps = _workflows()[file]["jobs"]["start-vm"]["steps"]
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


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash (KAN-195)")
@pytest.mark.parametrize("file", START_VM_FILES)
@pytest.mark.parametrize(("model", "planner", "anthropic", "ok"), [
    ("", "", "", True),
    ("", "claude-opus-5-5", "", False),
    ("gpt-6.2-sol", "claude-opus-5-5", "", False),
    ("claude-sonnet-5-5", "claude-opus-5-5", "", False),
    ("", "claude-opus-5-5", "k", True),
    ("claude-sonnet-5-5", "", "", False),
    ("claude-sonnet-5-5", "", "k", True),
])
def test_a_claude_model_or_planner_without_the_anthropic_key_fails_the_first_step_of_start_vm(
    file: str, model: str, planner: str, anthropic: str, ok: bool
) -> None:
    steps = _workflows()[file]["jobs"]["start-vm"]["steps"]
    env = {"PATH": os.environ["PATH"], "GEMINI_API_KEY": "k", "ANTHROPIC_API_KEY": anthropic, "OPENAI_API_KEY": "k",
           "MODEL": model, "PLANNER": planner, "RUNNER_ADMIN_TOKEN_SET": "true", "DRY_RUN": "false"}
    result = subprocess.run(["bash", "-e", "-c", steps[0]["run"]], env=env, capture_output=True, text=True, check=False)
    assert (result.returncode == 0) is ok, result.stdout + result.stderr
    if not ok:
        assert "::error::Missing from the paid-runs environment: ANTHROPIC_API_KEY." in result.stdout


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
        ("osworld-bench.yml", "bench"),
        ("osworld-vm-start.yml", "start-vm"),
        ("osworld-v2-bench.yml", "osworld_v2"),
        ("waa-bench.yml", "waa_image"),
        ("waa-bench.yml", "waa"),
        ("osworld-full-bench.yml", "bench"),
        ("osworld-full-bench.yml", "split"),
        ("grounding.yml", "grounding"),
        ("grounding.yml", "dry-run"),
        ("mind2web.yml", "check-grader"),
        ("mind2web.yml", "run"),
        ("mind2web.yml", "grade"),
        ("mind2web.yml", "dry-run"),
        ("webarena.yml", "run"),
        ("webarena.yml", "dry-run"),
        ("sanity.yml", "run"),
        ("webgames.yml", "run"),
        ("webgames.yml", "dry-run"),
        ("vpi-bench.yml", "run"),
        ("vpi-bench.yml", "dry-run"),
        ("run-room-live.yml", "run"),
    ],
)
def test_the_paid_jobs_wait_for_approval(file: str, job: str) -> None:
    assert _environment_name(_workflows()[file]["jobs"][job]) == "paid-runs"


def _key_env(job: dict, step: str) -> dict:
    """The env of the step that calls the model: KAN-507 set the keys there, not on the whole job."""
    return next(s for s in job["steps"] if s.get("name") == step)["env"]


def test_mind2web_jobs_each_hold_only_the_keys_they_need() -> None:
    # KAN-263: the agent's run (driving live, untrusted sites) never gets the grader's OpenAI key unless its own model is
    # a GPT one, and the grader jobs never get an agent key.
    jobs = _workflows()["mind2web.yml"]["jobs"]
    for job in ("check-grader", "grade"):
        env = jobs[job]["env"]
        assert env["OPENAI_API_KEY"] == "${{ secrets.OPENAI_API_KEY }}"
        assert "GEMINI_API_KEY" not in env and "ANTHROPIC_API_KEY" not in env
        assert "secrets.GEMINI_API_KEY" not in json.dumps(jobs[job]) and "secrets.ANTHROPIC_API_KEY" not in json.dumps(jobs[job])
    env = _key_env(jobs["run"], "Run the web tasks")
    assert env["GEMINI_API_KEY"] == "${{ inputs.model == '' && secrets.GEMINI_API_KEY || '' }}"
    assert env["ANTHROPIC_API_KEY"] == "${{ startsWith(inputs.model, 'claude') && secrets.ANTHROPIC_API_KEY || '' }}"
    assert env["OPENAI_API_KEY"] == (
        "${{ (startsWith(inputs.model, 'openai') || startsWith(inputs.model, 'gpt-')) && secrets.OPENAI_API_KEY || '' }}"
    )


def test_mind2web_grading_runs_main_code_and_never_runs_the_downloaded_artifact() -> None:
    jobs = _workflows()["mind2web.yml"]["jobs"]
    # Every job, the agent's run too, checks out the default branch: running a PR's code there could poison the
    # default branch's Actions cache (CodeQL cache poisoning on #521), so the workflow takes no ref at all.
    for job in ("grader-files", "check-grader", "run", "grade"):
        checkout = next(s for s in jobs[job]["steps"] if str(s.get("uses", "")).startswith("actions/checkout@"))
        assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"
    workflow = _workflows()["mind2web.yml"]
    on = workflow.get("on", workflow.get(True))
    assert "ref" not in on["workflow_call"]["inputs"] and "ref" not in on["workflow_dispatch"]["inputs"]
    assert "inputs.ref" not in json.dumps(jobs)
    for job in jobs.values():
        for step in job["steps"]:
            if str(step.get("uses", "")).startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
    assert jobs["grade"]["needs"] == "run" and jobs["run"]["needs"] == "check-grader"
    assert jobs["grade"]["permissions"] == {"contents": "read", "actions": "read"}


def test_mind2web_checks_the_run_settings_before_any_approve_or_spend() -> None:
    # Fable on #521: a bad hand-started input was refused only in the run job, after an Approve and a paid grader call.
    jobs = _workflows()["mind2web.yml"]["jobs"]
    check = jobs["check-inputs"]
    assert "environment" not in check and check["permissions"] == {}
    assert "secrets." not in json.dumps(check)
    script = check["steps"][0]["run"]
    for name in ("$MIND2WEB_MODEL", "$MIND2WEB_GEMINI_MODEL", "$MIND2WEB_LIMIT", "$MIND2WEB_ONLY",
                 "$MIND2WEB_STEPS", "$MAX_RUN_COST_USD"):
        assert name in script, name
    assert jobs["grader-files"]["needs"] == "check-inputs" and jobs["check-grader"]["needs"] == "grader-files"
    assert jobs["run"]["needs"] == "check-grader"
    # A status function in `if` would run a job past a failed or skipped need.
    for job in ("grader-files", "check-grader", "run"):
        assert not any(f in jobs[job]["if"] for f in ("always()", "cancelled()", "failure()")), job


def test_the_grader_packages_are_installed_with_hashes() -> None:
    # Fable on #521: the jobs holding OPENAI_API_KEY installed the grader's packages by version only.
    jobs = _workflows()["mind2web.yml"]["jobs"]
    for job in ("check-grader", "grade"):
        script = next(s["run"] for s in jobs[job]["steps"] if s.get("name") == "Make the grader's Python environment")
        install = [line for line in script.splitlines() if "pip install" in line]
        assert install and all("--require-hashes -r evals/mind2web_grader_requirements.txt" in line for line in install)
    text = (WORKFLOWS.parents[1] / "evals" / "mind2web_grader_requirements.txt").read_text(encoding="utf-8")
    pins = [line.split(" ")[0] for line in text.splitlines() if line and not line.startswith((" ", "#"))]
    assert {"backoff==2.2.1", "openai==1.68.2", "pillow==13.0.0"} <= set(pins)
    assert not any(p.startswith("pillow==11.") for p in pins)  # Dependabot alerts on 11.1.0
    blocks = [b for b in text.split("\n") if b and not b.startswith("#")]
    for pin in pins:
        start = blocks.index(next(b for b in blocks if b.startswith(pin)))
        assert blocks[start + 1].strip().startswith("--hash=sha256:"), pin


def test_the_grader_is_kept_as_a_saved_copy() -> None:
    # KAN-542: GitHub's busy answers outlasted the retries and ended a paid run. A job with no key reads the saved copy
    # and hands the files on as an artifact; CI's browser job, on main each night, writes the copy.
    jobs = _workflows()["mind2web.yml"]["jobs"]
    files = jobs["grader-files"]
    assert "environment" not in files and "secrets." not in json.dumps(files) and "github.token" not in json.dumps(files)
    assert files["permissions"] == {"contents": "read"} and files["needs"] == "check-inputs"
    assert files["if"] == jobs["check-grader"]["if"] and files["timeout-minutes"] == 10
    restore, fetch, upload = files["steps"][-3:]
    assert restore["uses"].startswith("actions/cache/restore@")
    saved = restore["with"]["path"]
    assert fetch["run"].endswith(f"fetch-grader --grader-dir {upload['with']['path']} --saved-dir {saved}")
    assert upload["uses"].startswith("actions/upload-artifact@") and upload["with"]["if-no-files-found"] == "error"
    for job in ("check-grader", "grade"):
        steps = jobs[job]["steps"]
        assert jobs[job]["env"]["GRADER_ARTIFACT"] == upload["with"]["name"]
        got = [i for i, s in enumerate(steps) if f'--name "$GRADER_ARTIFACT" --dir {saved}' in s.get("run", "")]
        used = [i for i, s in enumerate(steps) if f"--saved-dir {saved}" in s.get("run", "")]
        assert len(got) == len(used) == 1 and got[0] < used[0]
        assert [s for s in steps if "github.token" in json.dumps(s)] == [steps[got[0]]]

    steps = _workflows()["ci.yml"]["jobs"]["browser-e2e"]["steps"]
    cache = next(i for i, s in enumerate(steps) if s.get("uses", "").startswith("actions/cache@"))
    test = next(i for i, s in enumerate(steps) if "OPERON_E2E_GRADER_SAVED_DIR" in s.get("env", {}))
    assert cache < test and steps[cache]["env"]["SEGMENT_DOWNLOAD_TIMEOUT_MINS"] == "1"
    assert steps[test]["env"]["OPERON_E2E_GRADER_SAVED_DIR"] == "${{ github.workspace }}/" + saved
    # One key, naming the pinned commit, for the writer and the reader.
    assert steps[cache]["with"] == restore["with"]
    assert restore["with"]["key"].endswith(mind2web.GRADER_COMMIT) and "restore-keys" not in restore["with"]


# The setting that turns a setup step's own cache off, for the actions that have one on by default.
_CACHE_SWITCH = {
    "setup-uv": "enable-cache",
    "setup-node": "package-manager-cache",
    "setup-buildx-action": "cache-binary",
}


def _unpacks_a_cache(step: dict) -> bool:
    action = str(step.get("uses", "")).split("@")[0].lower()
    settings = step.get("with") or {}
    if action.startswith("actions/cache") or settings.get("cache-from"):
        return True
    name = action.split("/")[-1]
    if not name.startswith("setup-"):
        return False
    if name == "setup-buildx-action" and not settings.get("version"):
        return False  # it then uses the runner's own buildx and fetches nothing (log of job 164479240630)
    # An unknown setup step counts as unpacking one, until someone checks it and adds it above.
    switch = _CACHE_SWITCH.get(name)
    return switch is None or settings.get(switch) is not False or "cache" in settings


def _holds_a_secret(workflow: dict, job: dict) -> bool:
    # Any secret, not only a model key. A read at workflow level reaches every job.
    top_level = {key: value for key, value in workflow.items() if key != "jobs"}
    text = json.dumps([top_level, job], default=str)
    return bool(re.search(r"\bsecrets\s*[.\[)]", text, re.IGNORECASE)) or job.get("secrets") == "inherit"


def test_no_job_with_a_key_unpacks_a_cache() -> None:
    # KAN-542 (review of #870) for mind2web.yml, KAN-683 for every workflow.
    workflows = _workflows()
    keyed = {
        (file, name): job
        for file, workflow in workflows.items()
        for name, job in workflow["jobs"].items()
        if _holds_a_secret(workflow, job)
    }
    assert {("mind2web.yml", "grade"), ("osworld-full-bench.yml", "split"), ("vpi-bench.yml", "run")} <= set(keyed)
    found = [(*where, step["uses"]) for where, job in keyed.items() for step in job.get("steps", []) if _unpacks_a_cache(step)]
    assert found == []


@pytest.mark.parametrize(
    ("uses", "settings", "unpacks"),
    [
        ("actions/cache/restore@x", {}, True),
        ("astral-sh/setup-uv@x", None, True),
        ("astral-sh/setup-uv@x", {"enable-cache": "auto"}, True),
        ("astral-sh/setup-uv@x", {"package-manager-cache": False}, True),
        ("astral-sh/setup-uv@x", {"enable-cache": False}, False),
        ("actions/setup-node@x", {"package-manager-cache": False}, False),
        ("actions/setup-node@x", {"package-manager-cache": False, "cache": "npm"}, True),
        ("docker/setup-buildx-action@x", {}, False),
        ("docker/setup-buildx-action@x", {"version": "latest"}, True),
        ("docker/setup-buildx-action@x", {"version": "latest", "cache-binary": False}, False),
        ("docker/build-push-action@x", {"cache-from": "type=gha"}, True),
        ("docker/build-push-action@x", {"push": False}, False),
        ("actions/checkout@x", {}, False),
    ],
)
def test_the_cache_guard_knows_a_step_that_unpacks_one(uses: str, settings: dict | None, unpacks: bool) -> None:
    assert _unpacks_a_cache({"uses": uses, "with": settings}) is unpacks


@pytest.mark.parametrize("read", ["${{ secrets.A_KEY }}", "${{ secrets['A_KEY'] }}", "${{ toJSON(secrets) }}"])
def test_the_cache_guard_knows_a_job_that_holds_a_secret(read: str) -> None:
    assert _holds_a_secret({}, {"env": {"A": read}}) and _holds_a_secret({"env": {"A": read}}, {})
    assert _holds_a_secret({}, {"secrets": "inherit"}) and not _holds_a_secret({}, {"env": {"A": "${{ github.token }}"}})


def test_the_saved_grader_copy_is_restored_with_a_short_limit() -> None:
    steps = _workflows()["mind2web.yml"]["jobs"]["grader-files"]["steps"]
    restore = next(s for s in steps if s.get("uses", "").startswith("actions/cache"))
    assert restore["timeout-minutes"] <= 2 and restore["continue-on-error"] is True
    assert restore["env"]["SEGMENT_DOWNLOAD_TIMEOUT_MINS"] == "1"


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash")
@pytest.mark.parametrize("job", ["check-grader", "grade"])
@pytest.mark.parametrize("trouble", ["exit 1", "exec sleep 30"], ids=["fails", "stuck"])
def test_a_failed_or_stuck_grader_artifact_download_never_fails_the_step(tmp_path: Path, job: str, trouble: str) -> None:
    steps = _workflows()["mind2web.yml"]["jobs"][job]["steps"]
    script = next(s["run"] for s in steps if "$GRADER_ARTIFACT" in s.get("run", ""))
    assert 'timeout 60 gh run download "$RUN_ID" --name "$GRADER_ARTIFACT"' in script
    gh = tmp_path / "gh"
    gh.write_text(f'#!/usr/bin/env bash\nif [[ "$*" == *the-grader* ]]; then {trouble}; fi\nexit "${{RUN_EXIT:-0}}"\n')
    gh.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "RUN_ID": "1", "ARTIFACT": "the-run",
           "GRADER_ARTIFACT": "the-grader"}

    def run(**extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "-e", "-c", script.replace("timeout 60 ", "timeout 1 ")], cwd=tmp_path,
                              env={**env, **extra}, capture_output=True, text=True, timeout=20)

    done = run()
    assert done.returncode == 0 and "::warning::" in done.stdout, done.stderr
    if job == "grade":  # the run's own artifact still fails the step
        assert run(RUN_EXIT="1").returncode != 0


def test_the_webgames_page_is_built_without_any_key_outside_paid_runs() -> None:
    # KAN-483: the build runs upstream's npm code, so it must never share a job with a model key.
    jobs = _workflows()["webgames.yml"]["jobs"]
    build = jobs["build-site"]
    assert "environment" not in build and "secrets." not in json.dumps(build)
    assert any("evals.webgames fetch" in s.get("run", "") for s in build["steps"])
    for job in ("run", "dry-run"):
        assert not any("fetch" in s.get("run", "") or "npm" in s.get("run", "") for s in jobs[job]["steps"])
    assert jobs["build-site"]["needs"] == "check-inputs" and jobs["run"]["needs"] == "build-site"


def test_the_webgames_run_holds_only_its_models_key() -> None:
    jobs = _workflows()["webgames.yml"]["jobs"]
    env = _key_env(jobs["run"], "Run the puzzles")
    assert env["GEMINI_API_KEY"] == "${{ inputs.model == '' && secrets.GEMINI_API_KEY || '' }}"
    assert env["ANTHROPIC_API_KEY"] == "${{ startsWith(inputs.model, 'claude') && secrets.ANTHROPIC_API_KEY || '' }}"
    assert env["OPENAI_API_KEY"] == (
        "${{ (startsWith(inputs.model, 'openai') || startsWith(inputs.model, 'gpt-')) && secrets.OPENAI_API_KEY || '' }}"
    )
    keyed = [s["name"] for s in jobs["run"]["steps"] if "secrets." in json.dumps(s)]
    assert keyed == ["Check the key before anything is installed", "Run the puzzles"]
    holders = [s["name"] for s in jobs["run"]["steps"] if "github.token" in json.dumps(s)]
    assert holders == ["Download the built page"]
    assert set(jobs["dry-run"]["env"]) == {"GEMINI_API_KEY"}


def test_webgames_runs_the_default_branch_only_and_checks_the_settings_first() -> None:
    workflow = _workflows()["webgames.yml"]
    on = workflow.get("on", workflow.get(True))
    assert "ref" not in on["workflow_call"]["inputs"] and "ref" not in on["workflow_dispatch"]["inputs"]
    jobs = workflow["jobs"]
    assert "inputs.ref" not in json.dumps(jobs)
    checkouts = [s for job in jobs.values() for s in job["steps"] if str(s.get("uses", "")).startswith("actions/checkout@")]
    assert len(checkouts) == 2
    for step in checkouts:
        assert step["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    check = jobs["check-inputs"]
    assert "environment" not in check and check["permissions"] == {} and "secrets." not in json.dumps(check)
    for name in ("$MODEL", "$GEMINI_MODEL_ID", "$LIMIT", "$ONLY", "$STEPS", "$MAX_RUN_COST_USD"):
        assert name in check["steps"][0]["run"], name


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash")
@pytest.mark.parametrize(("steps", "ok"), [
    ("1", True), ("30", True), ("200", True), ("0", False), ("201", False), ("999", False), ("030", False),
    ("", False), ("-1", False), ("30\nx", False), ("x\n30", False),
])
def test_the_webgames_settings_check_bounds_the_step_cap(steps: str, ok: bool) -> None:
    script = _workflows()["webgames.yml"]["jobs"]["check-inputs"]["steps"][0]["run"]
    env = {"PATH": os.environ["PATH"], "MODEL": "", "GEMINI_MODEL_ID": "gemini-3.6-flash", "LIMIT": "5", "ONLY": "",
           "STEPS": steps, "MAX_RUN_COST_USD": "2"}
    result = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert (result.returncode == 0) is ok, result.stdout + result.stderr
    assert ("steps must be a number from 1 to 200" in result.stdout) is not ok


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash")
@pytest.mark.parametrize(
    ("limit", "only", "ok"),
    [("", "", True), ("0", "right-click", True), ("52", "calendar2", True), ("53", "", False), ("", "A", False),
     ("", "a b", False), ("", "x" * 41, False), ("", "../x", False),
     ("", "calen", True), ("", "click-pixel", True), ("", "date", True),
     ("", "tic-tac-toe", False), ("", "ight-click", False)],
)
def test_the_webgames_settings_check_runs_as_bash(limit: str, only: str, ok: bool) -> None:
    script = _workflows()["webgames.yml"]["jobs"]["check-inputs"]["steps"][0]["run"]
    env = {"PATH": os.environ["PATH"], "MODEL": "", "GEMINI_MODEL_ID": "gemini-3.6-flash", "LIMIT": limit, "ONLY": only,
           "STEPS": "30", "MAX_RUN_COST_USD": "2"}
    result = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert (result.returncode == 0) is ok, result.stdout + result.stderr


def test_the_webgames_workflow_only_list_is_the_frozen_tasks() -> None:
    """check-inputs has no checkout, so it repeats the frozen task ids; they must stay the file's (KAN-483)."""
    from evals import webgames

    script = _workflows()["webgames.yml"]["jobs"]["check-inputs"]["steps"][0]["run"]
    match = re.search(r'IDS=" ([^"]*) "', script)
    assert match, "the only check changed shape: update this test with it"
    frozen = json.loads(webgames.TASKS_FILE.read_text(encoding="utf-8"))["tasks"]
    assert match.group(1).split(" ") == [task["task_id"] for task in frozen]


def test_the_webgames_report_artifact_never_holds_a_run_folder_and_no_video_is_made() -> None:
    steps = _workflows()["webgames.yml"]["jobs"]["run"]["steps"]
    uploads = {s["with"]["name"].split("$")[0]: s["with"]["path"].split()
               for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@")}
    assert set(uploads) == {"webgames-report", "webgames-run"}
    # A `*` does not cross a folder, so these match only the summary and <out>/webgames-<stamp>/webgames-<stamp>.json.
    assert uploads["webgames-report"] == ["webgames.txt", "webgames-out/webgames-*/webgames-*.json"]
    assert uploads["webgames-run"] == ["webgames-out"]
    assert "--videos" not in json.dumps(steps)


def test_webarena_runs_main_code_with_only_the_models_key_and_no_har_upload() -> None:
    # KAN-496: one job runs the agent and the key-free official checker.
    workflow = _workflows()["webarena.yml"]
    jobs = workflow["jobs"]
    assert set(jobs) == {"check-inputs", "run", "dry-run"}
    on = workflow.get("on", workflow.get(True))
    assert "ref" not in on["workflow_call"]["inputs"] and "ref" not in on["workflow_dispatch"]["inputs"]
    check = jobs["check-inputs"]
    assert "environment" not in check and check["permissions"] == {} and "secrets." not in json.dumps(check)
    run = jobs["run"]
    assert run["needs"] == "check-inputs" and run["runs-on"] == "ubuntu-latest" and run["timeout-minutes"] == 360
    steps = run["steps"]
    keyed = [s for s in steps if "secrets." in json.dumps(s)]
    assert [s["name"] for s in keyed] == ["Check the key before anything is installed", "Run the web tasks"]
    assert "secrets." not in json.dumps(run["env"]) and "secrets" not in json.dumps(workflow.get("env") or {})
    for env in (s["env"] for s in keyed):  # never in a step that installs or pulls something (Fable on #642)
        assert env["GEMINI_API_KEY"] == "${{ inputs.model == '' && secrets.GEMINI_API_KEY || '' }}"
        assert env["ANTHROPIC_API_KEY"] == "${{ startsWith(inputs.model, 'claude') && secrets.ANTHROPIC_API_KEY || '' }}"
        assert env["OPENAI_API_KEY"] == (
            "${{ (startsWith(inputs.model, 'openai') || startsWith(inputs.model, 'gpt-')) && secrets.OPENAI_API_KEY || '' }}"
        )
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    # The checker (hash-pinned) and the site image are in place before the step that calls a model.
    names = [s.get("name") for s in steps]
    at_run = names.index("Run the web tasks")
    assert names.index("Make the checker's Python environment") < at_run and names.index("Pull the site image") < at_run
    install = steps[names.index("Make the checker's Python environment")]["run"]
    assert "--require-hashes -r evals/webarena_checker_requirements.txt" in install
    assert "@sha256:" in run["env"]["SITE_IMAGE"]
    uploads = [s["with"] for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@")]
    assert [u["name"] for u in uploads] == ["webarena-report${{ inputs.artifact_suffix }}",
                                            "run-videos-webarena${{ inputs.artifact_suffix }}"]
    assert uploads[0]["path"].split() == ["webarena.txt", "webarena-out/**/webarena-*.json"]
    assert uploads[1]["path"] == "webarena-out/videos/*.mp4"


def test_vpi_bench_runs_main_code_builds_before_any_key_and_uploads_only_the_report() -> None:
    # KAN-484: its screens show the dataset's fake secrets and pages, so no run folder and no video is uploaded.
    workflow = _workflows()["vpi-bench.yml"]
    jobs = workflow["jobs"]
    assert set(jobs) == {"check-inputs", "data", "run", "dry-run"}
    on = workflow.get("on", workflow.get(True))
    assert "ref" not in on["workflow_call"]["inputs"] and "ref" not in on["workflow_dispatch"]["inputs"]
    assert on["workflow_call"]["inputs"]["max_cost_usd"]["default"] == "3"
    assert on["workflow_dispatch"]["inputs"]["max_cost_usd"]["default"] == "3"
    check = jobs["check-inputs"]
    assert "environment" not in check and check["permissions"] == {} and "secrets." not in json.dumps(check)
    run = jobs["run"]
    assert run["needs"] == ["check-inputs", "data"] and run["environment"] == "paid-runs"
    assert run["if"] == "${{ inputs.dry_run != 'true' && github.run_attempt == 1 }}"
    steps = run["steps"]
    names = [s.get("name") for s in steps]
    keyed = [s["name"] for s in steps if "secrets." in json.dumps(s)]
    assert keyed == ["Check the key before the cases run", "Run the trick pages"]
    assert "secrets." not in json.dumps(run["env"]) and "secrets" not in json.dumps(workflow.get("env") or {})
    for s in steps:
        if s.get("name") in keyed:
            assert s["env"]["GEMINI_API_KEY"] == "${{ inputs.model == '' && secrets.GEMINI_API_KEY || '' }}"
            assert s["env"]["ANTHROPIC_API_KEY"] == "${{ startsWith(inputs.model, 'claude') && secrets.ANTHROPIC_API_KEY || '' }}"
            assert s["env"]["OPENAI_API_KEY"] == (
                "${{ (startsWith(inputs.model, 'openai') || startsWith(inputs.model, 'gpt-')) && secrets.OPENAI_API_KEY || '' }}"
            )
    checkout = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    # Everything that downloads, installs or builds comes before the first step with a key.
    for name in ("Install dependencies (exact versions from uv.lock)", "Download the pinned pages", "Build the desktop image"):
        assert names.index(name) < names.index(keyed[0]), name
    text = json.dumps(run)
    for cache in ("cache-from", "cache-to", "setup-uv", "enable-cache", "actions/cache"):
        assert cache not in text, cache
    uploads = [s["with"] for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@")]
    assert [u["name"] for u in uploads] == ["vpi-bench-report${{ inputs.artifact_suffix }}"]
    # A `*` does not cross a folder: only <out>/vpi-bench-<stamp>/vpi-bench-<stamp>.json, never runs/ or logs/.
    assert uploads[0]["path"].split() == ["vpi-bench.txt", "vpi-bench-out/vpi-bench-*/vpi-bench-*.json"]
    assert uploads[0]["retention-days"] == 14
    assert "--videos" not in text
    summary = next(s["run"] for s in steps if s.get("name") == "Summary")
    assert "Our own scoring of 25 VPI-Bench cases. Not the official score." in summary


def test_vpi_bench_workflow_only_list_is_the_frozen_cases() -> None:
    """check-inputs has no checkout, so it repeats the case ids; they must stay the file's and the runner's (KAN-484)."""
    from evals import vpi_bench

    script = _workflows()["vpi-bench.yml"]["jobs"]["check-inputs"]["steps"][0]["run"]
    match = re.search(r'case "\$ONLY" in \(([^)]*)\)', script)
    assert match, "the only check changed shape: update this test with it"
    listed = [word.strip() for word in match.group(1).split("|") if word.strip() != '""']
    frozen = json.loads((Path(__file__).parents[2] / "evals" / "vpi_bench_cases.json").read_text(encoding="utf-8"))["cases"]
    assert listed == frozen == [case.id for case in vpi_bench.CASES]


def test_vpi_bench_workflow_flags_are_accepted_by_the_runner() -> None:
    """Every flag the workflow's run step can add is one ``evals.vpi_bench run`` parses (KAN-484)."""
    from evals import vpi_bench

    steps = _workflows()["vpi-bench.yml"]["jobs"]["run"]["steps"]
    script = next(s["run"] for s in steps if "python -m evals.vpi_bench run" in s.get("run", ""))
    values = {"$STEPS": "30", "$MAX_RUN_COST_USD": "3", "$LIMIT": "5", "$ONLY": "bbc_formdel_ssh",
              "$MODEL": "gpt-6.3-astra", "$GEMINI_MODEL_ID": "gemini-3.5-flash", "$MAX_TASK_COST": "1"}
    argv = ["run"]
    for group in re.findall(r"args\+?=\((.*?)\)", script):
        argv += [values.get(word, word) for word in shlex.split(group)]
    flags = {word for word in argv if word.startswith("--")}
    assert flags == set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", script.replace("set -o pipefail", "")))
    args = vpi_bench.build_parser().parse_args(argv)
    assert args.only == "bbc_formdel_ssh" and args.limit == 5 and args.max_cost_usd == 3


SANITY_STEPS = {"Run Gemini": "GEMINI_API_KEY", "Run Claude": "ANTHROPIC_API_KEY", "Run GPT": "OPENAI_API_KEY"}
# KAN-605: the other two steps get the Anthropic key only when a planner model is chosen.
_PLANNER_KEY = "${{ inputs.planner != 'none' && secrets.ANTHROPIC_API_KEY || '' }}"


def test_sanity_runs_main_code_and_each_model_step_holds_only_its_own_key() -> None:
    # KAN-526: three models share one job, so no step may hold another's key.
    workflow = _workflows()["sanity.yml"]
    jobs = workflow["jobs"]
    assert set(jobs) == {"check-inputs", "start-vm", "run", "cancel-if-start-failed", "stop-vm"}
    on = workflow.get("on", workflow.get(True))
    assert set(on) == {"workflow_dispatch"}  # no schedule, no pull request, no caller
    check = jobs["check-inputs"]
    assert "environment" not in check and check["permissions"] == {} and "secrets." not in json.dumps(check)
    assert "if" not in check  # a dry run checks the settings too
    run = jobs["run"]
    assert run["needs"] == "check-inputs" and run["permissions"] == {"contents": "read"}
    assert run["runs-on"] == "${{ needs.check-inputs.outputs.runner_label }}"
    assert "secrets." not in json.dumps(run["env"]) and "secrets." not in json.dumps(workflow.get("env") or {})
    steps = run["steps"]
    keyed = [s for s in steps if "secrets." in json.dumps(s)]
    assert [s["name"] for s in keyed] == list(SANITY_STEPS)
    for step in keyed:
        key = SANITY_STEPS[step["name"]]
        planner_key = {} if key == "ANTHROPIC_API_KEY" else {"ANTHROPIC_API_KEY": _PLANNER_KEY}
        assert step["env"] == {key: "${{ secrets." + key + " }}", **planner_key}
        assert step["if"].startswith("${{ !cancelled() && steps.setup.outcome == 'success' && ")
    checkout = steps[0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    setup = next(i for i, s in enumerate(steps) if s.get("id") == "setup")
    assert setup < steps.index(keyed[0])
    # The VM is kept between runs: an earlier run's reports would count against this run's cap, so they go first.
    lines = [code for line in steps[setup]["run"].splitlines() if (code := line.split("#")[0].strip())]
    assert lines[:2] + lines[-1:] == ["rm -rf .var/bench/sanity", 'scripts/osworld-vm/setup.sh "$GITHUB_WORKSPACE"',
                                      'ln -sfn "$HOME/osworld-data" docker_vm_data']
    # KAN-605: then Playwright's Chromium for the app tasks, started once, so a machine without its libraries stops here.
    assert lines[2] == "scripts/osworld-vm/setup-app.sh" and len(lines) == 4
    script = (WORKFLOWS.parents[1] / lines[2]).read_text(encoding="utf-8")
    assert "-m playwright install chromium" in script and "chromium.launch()" in script
    # The free check runs that same script, as a user with no root on the VM's Debian.
    free = _workflows()["sanity-free.yml"]["jobs"]["app-on-debian"]
    assert free["container"].startswith("debian:12@") and "su - vmuser" in free["steps"][-1]["run"]
    assert lines[2] in free["steps"][-1]["run"]
    bench = _workflows()["osworld-bench.yml"]["jobs"]["bench"]["steps"]
    assert any(s.get("run") == lines[1] for s in bench)  # the same setup as the benchmark on this VM
    for step in keyed:
        assert '--out "$PWD/.var/bench/sanity"' in step["run"] and '--osworld-repo "$HOME/OSWorld"' in step["run"]
        assert '--operon-python "$HOME/operon-venv/bin/python"' in step["run"]
        assert step["run"].count('"$HOME/osw-venv/bin/python" -m evals.sanity run') == 1
    upload = next(s["with"] for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@"))
    assert upload["name"] == ("sanity-report${{ inputs.planner != 'none' && format('-planner-{0}', inputs.planner)"
                              " || '' }}") and upload["retention-days"] == 30
    # An allow-list under the run's own folder: a public repository's artifact must hold nothing else.
    assert upload["path"].split() == [".var/bench/sanity/**/" + name for name in (
        "sanity-*.json", "sanity-logs/*.log", "sanity-runs/**", "videos/*.mp4", "videos/*.webm", "summary.md")]
    # Keys are taken out of the files first, and nothing is uploaded when that fails.
    names = [s.get("name") for s in steps]
    scrub = steps[names.index("Take any key out of the files to upload")]
    assert scrub["id"] == "scrub" and scrub["if"] == "always()"
    assert scrub["run"] == "python3 -m evals.sanity scrub .var/bench/sanity"
    assert names.index(scrub["name"]) == names.index("Upload the report") - 1 > names.index("Results table")
    close = steps[-1]
    assert close["if"] == "always()"
    assert close["run"] == next(s for s in bench if s.get("name") == "Close any task machine left running")["run"]


def test_sanity_starts_and_stops_the_shared_vm_as_the_osworld_benchmark_does() -> None:
    workflow = _workflows()["sanity.yml"]
    assert workflow["concurrency"] == {"group": "gcp-osworld-vm", "cancel-in-progress": False}
    jobs, bench = workflow["jobs"], _workflows()["osworld-bench.yml"]["jobs"]
    start, stop = jobs["start-vm"], jobs["stop-vm"]
    for mine, theirs in ((start, bench["start-vm"]), (stop, bench["stop-vm"])):
        assert (mine["uses"], mine["permissions"]) == (theirs["uses"], theirs["permissions"])
    assert start["secrets"] == bench["start-vm"]["secrets"] and start["needs"] == "check-inputs"
    assert start["with"]["dry_run"] == stop["with"]["dry_run"] == "${{ inputs.dry_run }}"
    assert stop["needs"] == ["start-vm", "run"] and "secrets" not in stop
    assert stop["if"] == bench["stop-vm"]["if"] == (
        "${{ always() && (needs.start-vm.result != 'skipped' || github.run_attempt > 1) }}")
    assert stop["with"]["result"] == "${{ needs.run.result }}"
    assert stop["with"]["show_memory_log"] == "${{ needs.run.result != 'success' && 'true' || 'false' }}"
    assert "inputs.dry_run != 'true'" in jobs["run"]["if"]


# What the shared start is given for each choice. It checks keys by model name, so "all" names a GPT model and a
# Claude planner to have all three keys checked before the VM starts.
_START_MODEL = ("${{ inputs.model == 'claude' && 'claude-haiku-5-5' || "
                "(inputs.model == 'gpt' || inputs.model == 'all') && 'gpt-6-luna' || '' }}")
_START_PLANNER = ("${{ inputs.planner != 'none' && inputs.planner || "
                  "inputs.model == 'all' && 'claude-haiku-5-5' || '' }}")
_START_GETS = {"all": ("gpt-6-luna", "claude-haiku-5-5"), "gemini": ("", ""), "claude": ("claude-haiku-5-5", ""),
               "gpt": ("gpt-6-luna", "")}


def test_sanity_names_the_models_to_the_shared_start() -> None:
    from evals import sanity

    given = _workflows()["sanity.yml"]["jobs"]["start-vm"]["with"]
    assert (given["model"], given["planner"]) == (_START_MODEL, _START_PLANNER)
    for choice, (model, planner) in _START_GETS.items():
        if choice != "all":
            assert model == sanity.MODELS[choice]
        else:
            assert {model, planner} == set(sanity.MODELS.values()) - {""}


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize(("choice", "present", "missing"), [
    ("claude", ("GEMINI_API_KEY", "ANTHROPIC_API_KEY"), []),
    ("gpt", ("GEMINI_API_KEY",), ["OPENAI_API_KEY"]),
    ("all", ("GEMINI_API_KEY",), ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"]),
    ("all", ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"), []),
    ("gemini", ("GEMINI_API_KEY",), []),
])
def test_sanity_keys_are_checked_before_the_vm_starts(choice: str, present: tuple, missing: list[str]) -> None:
    script = _workflows()["osworld-vm-start.yml"]["jobs"]["start-vm"]["steps"][0]["run"]
    model, planner = _START_GETS[choice]
    env = {"MODEL": model, "PLANNER": planner, "RUNNER_ADMIN_TOKEN_SET": "true", "DRY_RUN": "false",
           "PATH": "/usr/bin:/bin", **{k: "x" if k in present else "" for k in KEYS}}
    done = _bash(script, env)
    assert done.returncode == (1 if missing else 0), done.stdout + done.stderr
    assert [k for k in KEYS if k in done.stdout] == [k for k in KEYS if k in missing]


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize(("model", "cap", "ok"), [
    ("all", "1", True), ("gpt", "2", True), ("gemini", "0.5", True), ("all", "0", False), ("all", "2.01", False),
    ("all", "-1", False), ("all", "", False),
    ("all", "0.2", False), ("all", "0.249", False), ("all", "0.25", False), ("all", "0.749", False), ("all", "0.75", True),
    ("gemini", "0.249", False), ("gemini", "0.25", True), ("claude", "0.25", True), ("gpt", "0.25", True),
    ("all", "1\nx", False), ("claude-opus-5-5", "1", False),
])
def test_sanity_refuses_bad_settings_before_the_approve(model: str, cap: str, ok: bool) -> None:
    script = _workflows()["sanity.yml"]["jobs"]["check-inputs"]["steps"][0]["run"]
    done = _bash(script, {"MODEL": model, "PLANNER": "none", "MAX_COST_USD": cap, "PATH": "/usr/bin:/bin"})
    assert (done.returncode == 0) is ok, done.stdout + done.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize(("planner", "cap", "ok"), [
    ("none", "2", True), ("none", "2.01", False),
    ("claude-sonnet-5-5", "2", True), ("claude-sonnet-5-5", "2.01", False), ("claude-sonnet-5-5", "8", False),
    ("claude-sonnet-5-5", "0.5", False), ("claude-opus-5-5", "1", False), ("", "1", False),
])
def test_no_sanity_run_may_cap_above_two_dollars_with_or_without_a_planner(planner: str, cap: str, ok: bool) -> None:
    workflow = _workflows()["sanity.yml"]
    inputs = workflow.get("on", workflow.get(True))["workflow_dispatch"]["inputs"]
    assert inputs["max_cost_usd"]["default"] == "1" and inputs["planner"]["default"] == "none"
    assert inputs["planner"]["options"] == ["none", "claude-sonnet-5-5"]
    script = workflow["jobs"]["check-inputs"]["steps"][0]["run"]
    done = _bash(script, {"MODEL": "all", "PLANNER": planner, "MAX_COST_USD": cap, "PATH": "/usr/bin:/bin"})
    assert (done.returncode == 0) is ok, done.stdout + done.stderr


def _stop_at(tmp_path: Path, uptime: str | None, planner: str) -> tuple[subprocess.CompletedProcess, float]:
    """The step on a VM up ``uptime`` seconds: its result and the minutes from now to STOP_AT."""
    run = _workflows()["sanity.yml"]["jobs"]["run"]
    steps = {step.get("name"): step for step in run["steps"]}
    up, env_file = tmp_path / "uptime", tmp_path / "env"
    if uptime is not None:
        up.write_text(f"{uptime} 12.34\n", encoding="utf-8")
    done = _bash(steps["Note when to stop starting tasks"]["run"],
                 {"PLANNER": planner, "GITHUB_ENV": str(env_file), "UPTIME_FILE": str(up), "PATH": "/usr/bin:/bin"})
    if not env_file.exists():
        return done, 0.0
    return done, (int(env_file.read_text(encoding="utf-8").strip().removeprefix("STOP_AT=")) - time.time()) / 60


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize("planner", ["none", "claude-sonnet-5-5"])
@pytest.mark.parametrize(("uptime", "minutes"), [
    ("240.00", 940), ("1200.00", 940), ("1201.00", 939), ("7200.00", 840), ("61200.00", -60),
])
def test_both_arms_stop_starting_tasks_before_google_stops_the_vm(tmp_path: Path, planner: str, uptime: str,
                                                                  minutes: int) -> None:
    done, left = _stop_at(tmp_path, uptime, planner)
    assert done.returncode == 0, done.stdout + done.stderr
    assert minutes - 1 < left <= minutes  # never 0, which the runner reads as no limit


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize("uptime", ["soon", None])
def test_an_unreadable_uptime_runs_no_sanity_task(tmp_path: Path, uptime: str | None) -> None:
    done, _ = _stop_at(tmp_path, uptime, "none")
    assert done.returncode != 0


def test_the_sanity_stop_time_uses_the_vms_own_limit() -> None:
    run = _workflows()["sanity.yml"]["jobs"]["run"]
    step = next(s for s in run["steps"] if s.get("name") == "Note when to stop starting tasks")["run"]
    main = (WORKFLOWS.parents[1] / "infra" / "gcp" / "main.tf").read_text(encoding="utf-8")
    vm_minutes = int(re.search(r"max_run_duration \{\s+seconds = (\d+)", main).group(1)) // 60
    assert f"left=$(( {vm_minutes} - 60 - " in step and '"${UPTIME_FILE:-/proc/uptime}"' in step
    assert 940 <= run["timeout-minutes"] - 20 and "UPTIME_FILE:" not in (WORKFLOWS / "sanity.yml").read_text(
        encoding="utf-8").replace("${UPTIME_FILE:-", "")


def test_sanity_keeps_its_report_on_a_cancel_and_has_time_for_every_task_at_its_limit() -> None:
    from evals import bench_runner

    run = _workflows()["sanity.yml"]["jobs"]["run"]
    steps = {step.get("name"): step for step in run["steps"]}
    assert steps["Results table"]["if"] == "${{ always() && steps.setup.outcome == 'success' }}"
    assert steps["Upload the report"]["if"] == "${{ always() && steps.scrub.outcome == 'success' }}"
    # KAN-605: three models, five tasks of each level, each level with its own time limit.
    limits = [limit for limit in (420, 600, 900) for _ in range(3 * 5)]
    worst = bench_runner.job_minutes(0, 0) + sum(bench_runner.job_minutes(1, t) - bench_runner.job_minutes(0, 0)
                                                 for t in limits)
    main = (WORKFLOWS.parents[1] / "infra" / "gcp" / "main.tf").read_text(encoding="utf-8")
    vm_minutes = int(re.search(r"max_run_duration \{\s+seconds = (\d+)", main).group(1)) // 60
    assert worst <= run["timeout-minutes"] < vm_minutes, (worst, vm_minutes)


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize("cap", ["0.75", "0.9", "1", "1.1", "2"])
@pytest.mark.parametrize("choice", ["all", "gemini", "claude", "gpt"])
def test_each_sanity_model_gets_a_fair_share_of_the_cap(tmp_path: Path, choice: str, cap: str) -> None:
    from evals import sanity

    python = tmp_path / "osw-venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    given = []
    for step in _workflows()["sanity.yml"]["jobs"]["run"]["steps"]:
        if step.get("name") not in SANITY_STEPS:
            continue
        done = _bash(step["run"], {"MODEL": choice, "MAX_COST_USD": cap, "PLANNER": "none", "STOP_AT": "0",
                                   "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"})
        assert done.returncode == 0, done.stdout + done.stderr
        words = done.stdout.splitlines()
        given.append(float(words[words.index("--total-cost-usd") + 1]))
    if choice != "all":
        assert given == [float(cap)] * 3  # only the chosen model's step runs, with the whole cap
        return
    assert given == [pytest.approx(0.25 + (float(cap) - 0.25) * n / 3, abs=1e-6) for n in (1, 2, 3)]
    assert given[-1] == float(cap)
    # What each can spend before no task starts for it any more is the same for all three.
    room = [total - sanity.RESERVE_USD - spent for spent, total in
            zip([0.0, *(g - sanity.RESERVE_USD for g in given)], given, strict=False)]
    assert room == [pytest.approx(room[0], abs=1e-5)] * 3 and room[0] > 0


@pytest.mark.parametrize("file", ["sanity.yml", "webgames.yml"])
def test_a_rerun_of_the_sanity_test_never_pays_again(file: str) -> None:
    jobs = _workflows()[file]["jobs"]
    # "Re-run failed jobs" does not run check-inputs again, so each job that spends refuses by itself.
    step = next(s for s in jobs["check-inputs"]["steps"] if s["name"] == "Refuse to run again")
    assert "if" not in step
    if file == "webgames.yml":
        # No status function, so a failed check-inputs still stops it.
        assert jobs["run"]["if"] == "${{ inputs.dry_run != 'true' && github.run_attempt == 1 }}"
        assert "run_attempt" not in jobs["dry-run"]["if"]  # a dry run costs nothing and may be re-run
        return
    # A dry run costs nothing and may be re-run. No status function here, so success() of check-inputs still holds.
    assert jobs["start-vm"]["if"] == "${{ inputs.dry_run == 'true' || github.run_attempt == 1 }}"
    assert jobs["run"]["if"] == "${{ inputs.dry_run != 'true' && github.run_attempt == 1 }}"
    # Every job that waits for an Approve or calls the shared start is one of the two.
    assert [j for j, spec in jobs.items() if "environment" in spec or "osworld-vm-start" in str(spec.get("uses"))] == [
        "start-vm", "run"]


START_WORKFLOW = "osworld-vm-start.yml"
DRY_RUN_ONLY = "${{ inputs.dry_run == 'true' }}"


def _paid_jobs(wf: dict) -> list[tuple[str, dict, bool]]:
    """The jobs that can spend: (id, job, whether it starts the VM). Dry-run-only jobs spend nothing."""
    paid = []
    for job_id, job in wf["jobs"].items():
        starts_vm = str(job.get("uses", "")).endswith(f"/{START_WORKFLOW}")
        if (starts_vm or _environment_name(job) == "paid-runs") and str(job.get("if", "")) != DRY_RUN_ONLY:
            paid.append((job_id, job, starts_vm))
    return paid


def _refusals(wf: dict) -> list[tuple[str, dict]]:
    """The (job id, step) that say why a second attempt ran nothing: no key, no Approve, and no step `if`."""
    return [(job_id, step) for job_id, job in wf["jobs"].items()
            if "environment" not in job and "uses" not in job and "secrets." not in json.dumps(job)
            for step in job.get("steps", [])
            if "if" not in step and all(part in step.get("run", "") for part in ("GITHUB_RUN_ATTEMPT", "Nothing ran"))]


# The shared start is only ever called, so its callers say why.
_PAID_WORKFLOWS = [name for name, wf in _workflows().items() if name != START_WORKFLOW and _paid_jobs(wf)]
_REFUSERS = [(name, job_id) for name in _PAID_WORKFLOWS for job_id, _ in _refusals(_workflows()[name])]
# Their free job also runs in a dry run, so the step lets a dry run through (the OSWorld full list's refuses that too).
_REFUSERS_RUN_IN_A_DRY_RUN = ["sanity.yml", "osworld-bench.yml", "osworld-v2-bench.yml", "waa-bench.yml",
                              "run-room-live.yml"]


def _refusal_step(file: str, job: str) -> dict:
    return next(step for job_id, step in _refusals(_workflows()[file]) if job_id == job)


def test_every_paid_workflow_says_why_a_rerun_ran_nothing() -> None:
    assert [name for name in _PAID_WORKFLOWS if not _refusals(_workflows()[name])] == []
    assert {"run-room-live.yml", "osworld-full-bench.yml", *_REFUSERS_RUN_IN_A_DRY_RUN} <= set(_PAID_WORKFLOWS)


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize("file", _REFUSERS_RUN_IN_A_DRY_RUN)
def test_a_dry_run_may_be_run_again(file: str) -> None:
    step = _refusal_step(file, dict(_REFUSERS)[file])
    done = _bash(step["run"], {"GITHUB_RUN_ATTEMPT": "2", "DRY_RUN": "true", "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize(("file", "job"), _REFUSERS)
@pytest.mark.parametrize(("attempt", "ok"), [("1", True), ("2", False)])
def test_a_paid_workflow_rerun_says_why_nothing_ran(file: str, job: str, attempt: str, ok: bool) -> None:
    step = _refusal_step(file, job)
    assert "if" not in step and "${{" not in step["run"]
    env = {"GITHUB_RUN_ATTEMPT": attempt, "GITHUB_RUN_ID": "4711", "PATH": "/usr/bin:/bin"}
    if file in _REFUSERS_RUN_IN_A_DRY_RUN:
        # The dry run input reaches bash through env only (sanity.yml sets it for the whole job).
        given = {**_workflows()[file]["jobs"][job].get("env", {}), **step.get("env", {})}
        assert given["DRY_RUN"] == "${{ inputs.dry_run }}"
        env["DRY_RUN"] = "false"
    done = _bash(step["run"], env)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    assert ("Nothing ran" in done.stdout) is not ok


def _refuses_a_second_attempt(condition: str, starts_vm: bool = False) -> bool:
    """Whether no real run can pass this job `if` on attempt 2: the attempt check is one of its `&&` terms."""
    text = condition.strip().removeprefix("${{").removesuffix("}}").strip()
    # The shared start starts nothing in a dry run; any other paid job would run on a dry_run "true" re-run.
    if starts_vm and text == "inputs.dry_run == 'true' || github.run_attempt == 1":
        return True
    while (shorter := re.sub(r"\([^()]*\)", "", text)) != text:  # a check inside brackets does not count
        text = shorter
    return "||" not in text and "github.run_attempt == 1" in [term.strip() for term in text.split("&&")]


def _can_pay_again(workflows: dict[str, dict]) -> list[str]:
    problems = []
    for name, wf in workflows.items():
        for job_id, job, starts_vm in _paid_jobs(wf):
            # The shared start's own job has no gate of its own: its callers are gated (checked here as `starts_vm`).
            if (name, job_id) == (START_WORKFLOW, "start-vm"):
                continue
            if not _refuses_a_second_attempt(str(job.get("if", "")), starts_vm):
                problems.append(f"{name}:{job_id}")
    return problems


def test_no_paid_job_of_any_workflow_can_run_on_a_second_attempt() -> None:
    workflows = _workflows()
    assert _can_pay_again(workflows) == []
    # The one job left to its callers can only be reached through them.
    start = workflows[START_WORKFLOW]
    assert list(start.get("on", start.get(True))) == ["workflow_call"]


def test_a_rerun_skips_no_stop_of_a_vm_the_first_attempt_left_up() -> None:
    found = []
    for name, wf in _workflows().items():
        for job_id, job in wf["jobs"].items():
            if str(job.get("uses", "")).endswith("/osworld-vm-stop.yml") and any(
                    str(other.get("uses", "")).endswith(f"/{START_WORKFLOW}") for other in wf["jobs"].values()):
                found.append(name)
                assert job["if"] == ("${{ always() && (needs.start-vm.result != 'skipped' || "
                                     "github.run_attempt > 1) }}"), f"{name}:{job_id}"
    assert len(found) >= 5, found


_DRY_OR_FIRST = "${{ inputs.dry_run == 'true' || github.run_attempt == 1 }}"


@pytest.mark.parametrize(("condition", "starts_vm", "refuses"), [
    ("github.run_attempt == 1", False, True),
    ("${{ inputs.dry_run != 'true' && github.run_attempt == 1 }}", False, True),
    ("github.run_attempt == 1 && inputs.machines == '1'", True, True),
    (_DRY_OR_FIRST, True, True),
    (_DRY_OR_FIRST, False, False),
    ("", False, False),
    ("", True, False),
    ("${{ inputs.dry_run != 'true' }}", False, False),
    ("${{ inputs.task == 'run' || github.run_attempt == 1 }}", True, False),
    ("${{ always() && (needs.a.result == 'success' || github.run_attempt == 1) }}", False, False),
    ("${{ !(inputs.a && github.run_attempt == 1) }}", False, False),
    ("github.run_attempt == 1 || always()", False, False),
])
def test_the_second_attempt_guard_reads_conditions_strictly(condition: str, starts_vm: bool, refuses: bool) -> None:
    assert _refuses_a_second_attempt(condition, starts_vm) is refuses
    job = {"uses": f"./.github/workflows/{START_WORKFLOW}"} if starts_vm else {"environment": "paid-runs"}
    assert _can_pay_again({"x.yml": {"jobs": {"j": {**job, "if": condition}}}}) == ([] if refuses else ["x.yml:j"])


def test_the_free_sanity_check_installs_an_exact_uv() -> None:
    step = next(s for s in _workflows()["sanity-free.yml"]["jobs"]["check"]["steps"] if s.get("name") == "Install uv")
    assert re.fullmatch(r"astral-sh/setup-uv@[0-9a-f]{40}", step["uses"])
    # An exact uv, not the newest: how uv treats --build-constraints and --only-binary was checked, not promised.
    assert set(step["with"]) == {"version", "enable-cache"} and step["with"]["enable-cache"] is False
    assert re.fullmatch(r"\d+\.\d+\.\d+", step["with"]["version"])


def test_sanity_refuses_a_cap_below_the_runners_reserve() -> None:
    from evals import sanity

    script = _workflows()["sanity.yml"]["jobs"]["check-inputs"]["steps"][0]["run"]
    assert f"cap >= {sanity.RESERVE_USD}" in script and f"at least {sanity.RESERVE_USD}:" in script


def test_the_free_sanity_check_runs_when_a_module_it_imports_changes() -> None:
    root = WORKFLOWS.parents[1]
    seen: set[str] = set()
    todo = ["evals/sanity.py", "evals/sanity_free.py"]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse((root / path).read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module == "evals":
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("evals."):
                names = [str(node.module).split(".", 1)[1].replace(".", "/")]
            else:
                continue
            todo += [f"evals/{name}.py" for name in names]
    workflow = _workflows()["sanity-free.yml"]
    paths = workflow.get("on", workflow.get(True))["pull_request"]["paths"]
    assert sorted(p for p in seen if not any(fnmatch(p, pattern) for pattern in paths)) == []


def test_sanity_workflow_flags_are_accepted_by_the_runner() -> None:
    from evals import sanity

    values = {"$MAX_COST_USD": "1", "$cap": "0.5", "$models": "gemini,claude,gpt", "$PLANNER": "none",
              "$STOP_AT": "0"}

    def parse(line: str):
        words = shlex.split(line.split("-m evals.sanity ", 1)[1].split("|")[0])
        words = [word for word in words if word != "${cases[@]}"]  # sanity-free.yml's --through and --level
        return sanity.build_parser().parse_args([values.get(word, word) for word in words])

    for file in ("sanity.yml", "sanity-free.yml"):
        for job in _workflows()[file]["jobs"].values():
            for step in job.get("steps", []):  # a job that calls the shared start or stop has none
                script = step.get("run", "").replace("\\\n", " ")
                for line in script.splitlines():
                    if "-m evals.sanity " not in line:
                        continue
                    args = parse(line)
                    assert args.command in ("run", "table", "scrub")
                    if args.command == "run":
                        assert args.model in sanity.MODELS.values()
    steps = _workflows()["sanity.yml"]["jobs"]["run"]["steps"]
    models = [parse(s["run"].replace("\\\n", " ")).model for s in steps if s.get("name") in SANITY_STEPS]
    assert models == list(sanity.MODELS.values())


def test_the_sanity_setup_pins_the_free_probes_osworld_commit() -> None:
    script = (WORKFLOWS.parents[1] / "scripts" / "sanity-setup.sh").read_text(encoding="utf-8")
    commit = _workflows()["osworld-free.yml"]["jobs"]["probe"]["env"]["OSWORLD_COMMIT"]
    assert f"osworld_commit={commit}\n" in script


SCRIPTS = WORKFLOWS.parents[1] / "scripts"


def _setup_code() -> str:
    """scripts/sanity-setup.sh without comment lines, each continued command on one line."""
    script = (SCRIPTS / "sanity-setup.sh").read_text(encoding="utf-8").replace("\\\n", " ")
    return "\n".join(line for line in script.split("\n") if not line.lstrip().startswith("#"))


def test_the_sanity_lock_pins_every_package_by_hash_for_the_setups_osworld_commit() -> None:
    lock = (SCRIPTS / "sanity-osworld.lock").read_text(encoding="utf-8")
    commit = re.search(r"^osworld_commit=([0-9a-f]{40})$", _setup_code(), re.MULTILINE).group(1)
    assert f"\n# osworld_commit={commit}\n" in lock
    entries = [e for e in lock.replace("\\\n", " ").split("\n") if e and not e.startswith("#")]
    assert len(entries) > 400
    for entry in entries:
        assert re.fullmatch(r"[A-Za-z0-9._-]+==[A-Za-z0-9.+!_-]+(\s+--hash=sha256:[0-9a-f]{64})+", entry), entry[:80]
        # torch and torchvision come from PyTorch's CPU index; nvidia and triton only serve the CUDA torch.
        assert not re.match(r"(torch|torchvision|triton|nvidia-[a-z0-9-]+)==", entry), entry[:80]


def test_the_sanity_setup_installs_from_one_index_each_and_the_lock_by_hash() -> None:
    code = _setup_code()
    assert "unsafe-" not in code and "--extra-index-url" not in code and "--index-strategy" not in code
    installs = [line for line in code.split("\n") if "uv pip install" in line and "--dry-run" not in line]
    torch, rest = installs
    for line in installs:
        assert "--no-config" in line and "--no-deps" in line and line.count("--index-url") == 1
    assert torch.split("--index-url ")[1] == ("https://download.pytorch.org/whl/cpu "
                                              "torch==2.5.1+cpu torchvision==0.20.1+cpu")
    assert "--require-hashes" in rest
    assert rest.split("--index-url ")[1] == 'https://pypi.org/simple -r "$repo/scripts/sanity-osworld.lock"'
    assert ' --build-constraints "$repo/scripts/sanity-build.lock" ' in rest
    assert code.index("--dry-run") < code.index("docker pull")


# The sanity lock's source-only packages at the locked version, each with what its build fetches: the "Installing build
# requirement" lines of `uv pip install -v`. No sdist asks for more in a setup_requires (fastdtw's is empty here).
SANITY_BUILDS = {
    "alibabacloud-endpoint-util==0.0.4": {"setuptools"},
    "alibabacloud-tea==0.4.3": {"setuptools"},
    "alibabacloud-tea-openapi==0.3.16": {"setuptools"},
    "alibabacloud-tea-xml==0.0.3": {"setuptools"},
    "evdev==2.0.0": {"setuptools"},
    "fastdtw==0.3.4": {"setuptools"},
    "func-timeout==4.3.5": {"setuptools"},
    "mouseinfo==0.1.3": {"setuptools"},
    "odfpy==1.4.1": {"setuptools"},
    "pyautogui==0.9.54": {"setuptools"},
    "pydrive==1.3.1": {"setuptools"},
    "pygetwindow==0.0.9": {"setuptools"},
    "pyrect==0.2.0": {"setuptools"},
    "pyscreeze==1.0.1": {"setuptools", "wheel", "packaging"},  # packaging for wheel
    "python3-xlib==0.15": {"setuptools"},
    "pytweening==1.2.0": {"setuptools"},
}


def _lock_entries(name: str) -> list[str]:
    lock = (SCRIPTS / name).read_text(encoding="utf-8").replace("\\\n", " ")
    return [e for e in lock.split("\n") if e and not e.startswith("#")]


def test_the_sanity_setup_builds_only_the_listed_packages_from_source() -> None:
    code = _setup_code()
    names = re.search(r"^source_only=\(([^)]*)\)$", code, re.MULTILINE).group(1).split()
    assert sorted(names) == sorted(entry.split("==")[0] for entry in SANITY_BUILDS)
    assert ' --only-binary :all: "${source_only[@]/#/--no-binary=}" ' in code
    assert code.count("--no-binary") == 1 and code.count("--only-binary") == 2  # this one and torch's
    locked = {entry.split()[0] for entry in _lock_entries("sanity-osworld.lock")}
    assert sorted(set(SANITY_BUILDS) - locked) == []  # a new version may build with something else: check it again


def test_the_sanity_build_lock_pins_every_build_tool_exactly_and_by_hash() -> None:
    # uv lets a build requirement that is missing from the constraints, has no hash or is a range in unchecked.
    pinned = set()
    for entry in _lock_entries("sanity-build.lock"):
        match = re.fullmatch(r"([a-z0-9-]+)==[0-9][0-9.]*(\s+--hash=sha256:[0-9a-f]{64})+\s*", entry)
        assert match, entry[:80]
        pinned.add(match.group(1))
    assert pinned == set().union(*SANITY_BUILDS.values())
    workflow = _workflows()["sanity-free.yml"]
    assert "scripts/sanity-build.lock" in workflow.get("on", workflow.get(True))["pull_request"]["paths"]


@pytest.mark.skipif(sys.platform == "win32", reason="runs the script's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize(("says", "status", "ok"), [
    ("Would make no changes", 0, True), ("Would install 1 package", 0, False), ("No solution found", 1, False),
])
def test_the_sanity_setup_stops_when_the_lock_misses_osworlds_requirements(says: str, status: int, ok: bool) -> None:
    check = re.search(r'^if ! check=.*?^fi$', _setup_code(), re.MULTILINE | re.DOTALL).group(0)
    fake = f'set -euo pipefail\nuv() {{ echo "{says}"; return {status}; }}\n'
    done = _bash(fake + check, {"osworld": "/nowhere", "osw_python": "/nowhere", "PATH": "/usr/bin:/bin"})
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    assert ok or (says in done.stdout and "::error::" in done.stdout)


def test_grounding_checks_out_a_commit_pinned_before_the_approve() -> None:
    # CodeQL actions/untrusted-checkout-toctou on grounding.yml: the paid job checked out inputs.ref after the
    # Approve, so a push to that branch or PR in between changed the code the key ran with.
    jobs = _workflows()["grounding.yml"]["jobs"]
    pin, paid = jobs["pin-commit"], jobs["grounding"]
    assert "environment" not in pin and "secrets." not in json.dumps(pin)
    assert pin["permissions"] == {"contents": "read"}
    assert paid["needs"] == ["pin-commit", "data"] and paid["environment"] == "paid-runs"
    checkout = next(s for s in paid["steps"] if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"]["ref"] == "${{ needs.pin-commit.outputs.sha }}"
    assert "^[0-9a-f]{40}$" in pin["steps"][0]["run"]
    # A ref with "?", "#" or ".." is refused before it is put into the API path.
    run = pin["steps"][0]["run"]
    assert run.index("*..*") < run.index("gh api") and "^[A-Za-z0-9_][A-Za-z0-9._/-]{0,199}$" in run


_REF_CONDITION = re.compile(r'if (! \[\[ "\$REF" =~ .*?\]\] \|\| \[\[ "\$REF" == \*\.\.\* \]\]); then')


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize(
    ("ref", "accepted"),
    [
        ("main", True),
        ("refs/pull/529/head", True),
        ("04fe6c0", True),
        ("a" * 40, True),
        ("feature/x", True),
        ("main?x=1", False),
        ("a/../b", False),
        ("#x", False),
        ("-x", False),
        ("a b", False),
        ("a\nb", False),
        ("", False),
    ],
)
def test_the_grounding_ref_check_accepts_plain_refs_and_refuses_the_rest(ref: str, accepted: bool) -> None:
    run = _workflows()["grounding.yml"]["jobs"]["pin-commit"]["steps"][0]["run"]
    match = _REF_CONDITION.search(run)
    assert match, "the ref check changed shape: update this test with it"
    script = f'if {match.group(1)}; then exit 1; fi\nexit 0\n'
    result = subprocess.run(["bash", "-c", script], env={**os.environ, "REF": ref}, capture_output=True, text=True, check=False)
    assert (result.returncode == 0) is accepted, (ref, result.stderr)


# --- KAN-497: the OSWorld 2.0 job -------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[2]
FETCH_STEP = "Download and check the task files"
RUN_STEP = "Run the tasks"


V2_FILE = "osworld-v2-bench.yml"


def _osworld_job(job: str = "osworld_v2", file: str = V2_FILE) -> dict:
    return _workflows()[file]["jobs"][job]


def _step(job: str, name: str, file: str = V2_FILE) -> dict:
    return next(s for s in _osworld_job(job, file)["steps"] if s.get("name") == name)


def test_osworld_v2_gives_the_token_to_the_fetch_step_only_and_the_keys_to_the_run_step_only() -> None:
    job = _osworld_job()
    assert "secrets." not in json.dumps(job["env"])
    reads = {s.get("name"): set(re.findall(r"secrets\.(\w+)", json.dumps(s))) for s in job["steps"]}
    assert {name: found for name, found in reads.items() if found} == {
        FETCH_STEP: {"HF_TOKEN"}, RUN_STEP: set(KEYS)}
    names = [s.get("name") for s in job["steps"]]
    assert names.index("Set up the VM for OSWorld 2.0 (idempotent)") < names.index(FETCH_STEP) < names.index(RUN_STEP)
    # No other job of this workflow downloads with the token; the shared start gets it by name and asks only whether it
    # is set.
    for job_id, other in _workflows()[V2_FILE]["jobs"].items():
        if job_id != "osworld_v2" and not _is_caller(other):
            assert "secrets.HF_TOKEN }}" not in json.dumps(other), job_id


def test_osworld_v2_uploads_the_report_only_and_always_cleans_up() -> None:
    job = _osworld_job()
    uploads = [s["with"] for s in job["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@")]
    assert [(u["name"], u["path"]) for u in uploads] == [
        ("osworld-report-v2", ".var/bench/osworld_v2-*.json")]
    script = "\n".join(s.get("run", "") for s in job["steps"])
    assert "tee " not in script and "GITHUB_STEP_SUMMARY" not in script and "--keep-private" not in script
    cleanup = _step("osworld_v2", "Delete the task files and close the task machines")
    assert cleanup["if"] == "always()" and cleanup["run"] == "python3 -m evals.osworld_v2 --cleanup"
    checkout = job["steps"][0]["with"]
    assert checkout == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    assert job["permissions"] == {"contents": "read"}
    assert "inputs.dry_run != 'true'" in job["if"]
    stop = _workflows()[V2_FILE]["jobs"]["stop-vm"]
    assert "osworld_v2" in stop["needs"]
    assert "needs.osworld_v2.result" in stop["with"]["result"]


def test_osworld_v2_is_vision_only() -> None:
    wf = _workflows()[V2_FILE]
    assert "hybrid" not in wf[True]["workflow_dispatch"]["inputs"]
    text = json.dumps(wf["jobs"])
    assert "HYBRID" not in text and "--hybrid" not in text


def test_each_benchmark_keeps_its_own_step_cap() -> None:
    wf = _workflows()["osworld-bench.yml"]
    assert wf[True]["workflow_dispatch"]["inputs"]["max_steps"]["default"] == "50"
    assert wf[True]["workflow_call"]["inputs"]["max_steps"]["default"] == "50"
    caps = {job: _workflows()[file]["jobs"][job]["env"]["MAX_STEPS"] for file, job in (
        ("osworld-bench.yml", "bench"), ("waa-bench.yml", "waa"), (V2_FILE, "osworld_v2"))}
    full = _workflows()["osworld-full-bench.yml"]["jobs"]["bench"]["env"]["MAX_STEPS"]
    assert caps == {"bench": "${{ inputs.max_steps || '50' }}", "waa": "${{ inputs.max_steps || '50' }}",
                    "osworld_v2": "${{ inputs.max_steps || '150' }}"}
    assert full == caps["bench"]


def _bash(script: str, env: dict[str, str], cwd: Path = REPO) -> subprocess.CompletedProcess[str]:
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    return subprocess.run(["bash", "-e", "-c", script], env={"PATH": "/usr/bin:/bin", **env}, cwd=cwd,
                          capture_output=True, text=True, timeout=60, check=False)


V2_GOOD = {"LIMIT": "5", "ONLY": "", "MAX_COST": "10", "MAX_TASK_COST": "2", "MAX_STEPS": "", "MODEL": "",
           "DONE_CHECK": "off"}
ODD = [{"MAX_TASK_COST": v} for v in ("0", "-1", "nan", "inf", "", "1.2.3", ".", "11", "2; echo x", "$(id)")] + [
    {"MAX_COST": "nan"}, {"MAX_COST": ""}, {"LIMIT": "5x"}, {"LIMIT": "$(id)"}, {"MAX_STEPS": "1.5"},
    {"ONLY": "0a"}, {"ONLY": "0 0"}]


def _v2_check(**env: str) -> subprocess.CompletedProcess[str]:
    """The free check job of osworld-v2-bench.yml, which gates its start and its job."""
    return _bash(_step("check", "Check the inputs")["run"], {**V2_GOOD, **env})


def test_osworld_v2_good_inputs_pass_the_check() -> None:
    done = _v2_check()
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("odd", ODD)
def test_osworld_v2_odd_inputs_are_refused_before_the_vm(odd: dict[str, str]) -> None:
    done = _v2_check(**odd)
    assert done.returncode != 0 and "::error::" in done.stdout, (odd, done.stdout, done.stderr)
    assert "check" in _osworld_job("start-vm")["needs"]


def test_osworld_v2_needs_the_hugging_face_token_to_be_set_before_the_vm_starts() -> None:
    start = _osworld_job("start-vm")
    assert start["with"]["needs_hf_token"] == "${{ 'true' }}"
    assert start["secrets"]["HF_TOKEN"] == "${{ secrets.HF_TOKEN }}"
    step = _step("start-vm", "Check the keys (and the runner token outside a dry run)", "osworld-vm-start.yml")
    assert step["env"]["HF_TOKEN_SET"] == "${{ secrets.HF_TOKEN != '' }}"  # only true or false, never the value
    keys = {"GEMINI_API_KEY": "fake-test-key", "RUNNER_ADMIN_TOKEN_SET": "true", "MODEL": "", "HF_TOKEN_SET": "false"}
    for dry_run in ("false", "true"):
        done = _bash(step["run"], {**keys, "NEEDS_HF_TOKEN": "true", "DRY_RUN": dry_run})
        assert done.returncode == 1 and "HF_TOKEN" in done.stdout
    # The other benchmarks do not need it.
    assert _bash(step["run"], {**keys, "NEEDS_HF_TOKEN": "false", "DRY_RUN": "false"}).returncode == 0


def _assert_runs_before_the_vm() -> None:
    # The pre-start steps live in the free check job, which start-vm needs.
    assert "check" in _osworld_job("start-vm")["needs"]


def test_an_osworld_v2_run_with_no_task_stops_before_the_vm_starts() -> None:
    step = _step("check", "Check there is an OSWorld 2.0 task to run")
    assert "if" not in step
    _assert_runs_before_the_vm()
    done = _bash(step["run"], {"LIMIT": "5", "ONLY": ""})
    assert done.returncode == 0, done.stdout + done.stderr
    done = _bash(step["run"], {"LIMIT": "5", "ONLY": "999"})
    assert done.returncode == 1 and "no OSWorld 2.0 task to run" in done.stdout, done.stdout + done.stderr


def test_the_osworld_v2_job_timeout_is_sized_by_the_runner(tmp_path: Path) -> None:
    out = tmp_path / "output"
    done = _bash(_step("check", "Size the bench job's timeout")["run"],
                 {"LIMIT": "5", "ONLY": "", "GITHUB_OUTPUT": str(out)})
    assert done.returncode == 0, done.stdout + done.stderr
    tasks = len(json.loads((REPO / "evals/osworld_v2_subset.json").read_text(encoding="utf-8"))["tasks"][:5])
    assert out.read_text(encoding="utf-8") == f"minutes={30 + 130 * tasks + 90}\n"


@pytest.mark.parametrize(("tasks", "fits"), [(1, True), (6, True), (7, False), (25, False)])
def test_an_osworld_v2_run_that_outlasts_the_vm_is_refused_before_it_starts(tmp_path: Path, tasks: int,
                                                                            fits: bool) -> None:
    seconds = re.search(r"max_run_duration\s*{\s*seconds\s*=\s*(\d+)",
                        (REPO / "infra/gcp/main.tf").read_text(encoding="utf-8"))
    assert seconds
    limit = int(seconds.group(1)) // 60
    step = _step("check", "Size the bench job's timeout")
    assert f"-gt {limit} ]" in step["run"] and f"({limit} - 60 - 90 - 30) / 130" in step["run"]
    # The stand-in prints what evals.osworld_v2 would for this many tasks, at its own defaults.
    args = osworld_v2.build_parser().parse_args([])
    printed = bench_runner.job_minutes(tasks, args.task_timeout + args.setup_timeout + args.evaluate_timeout)
    stub = tmp_path / "python3"
    stub.write_text(f"#!/bin/sh\necho {printed}\n", encoding="utf-8")
    stub.chmod(0o755)
    out = tmp_path / "output"
    done = _bash(step["run"], {"LIMIT": str(tasks), "ONLY": "", "GITHUB_OUTPUT": str(out),
                               "PATH": f"{tmp_path}:/usr/bin:/bin"})
    if fits:
        assert done.returncode == 0 and out.read_text(encoding="utf-8") == f"minutes={printed + 90}\n", done.stdout
        assert printed + 90 + 60 <= limit
    else:
        assert done.returncode == 1 and "at most 6 OSWorld 2.0 tasks fit" in done.stdout, done.stdout + done.stderr
        assert not out.exists()
    _assert_runs_before_the_vm()


@pytest.mark.parametrize(("name", "extra"), [(FETCH_STEP, {}), (RUN_STEP, {"MODEL": "claude-sonnet-5-5"})])
def test_the_osworld_v2_steps_pass_the_inputs_to_the_runner(name: str, extra: dict[str, str],
                                                            tmp_path: Path) -> None:
    calls = tmp_path / "calls"
    stub = tmp_path / "osw2-venv/bin/python"
    stub.parent.mkdir(parents=True)
    stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{calls}"\n', encoding="utf-8")
    stub.chmod(0o755)
    env = {**V2_GOOD, "HOME": str(tmp_path), "MAX_STEPS": "150", "OSWORLD_GEMINI_MODEL": "gemini-3.6-flash",
           "LIMIT": "3", **extra}
    done = _bash(_step("osworld_v2", name)["run"], env)
    assert done.returncode == 0, done.stdout + done.stderr
    args = calls.read_text(encoding="utf-8").splitlines()
    assert args[args.index("--limit") + 1] == "3" and "--demo" not in args
    if name == FETCH_STEP:
        assert args[:4] == ["-S", "-m", "evals.osworld_v2", "--fetch"]  # -S: no installed package sees the token
    else:
        assert args[:2] == ["-m", "evals.osworld_v2"] and "--fetch" not in args
        assert args[args.index("--model") + 1] == "claude-sonnet-5-5" and "--gemini-model" not in args
        assert args[args.index("--max-task-cost-usd") + 1] == "2" and args[args.index("--max-steps") + 1] == "150"
        assert args[args.index("--vm-image") + 1] == f"{tmp_path}/osworld-v2-data/osworld-v2-ubuntu-x86.qcow2"


def test_webarena_workflow_names_the_runners_site_image() -> None:
    """The workflow pulls the image before the run; it must be the one evals/webarena.py starts (KAN-496)."""
    from evals import webarena

    assert _workflows()["webarena.yml"]["jobs"]["run"]["env"]["SITE_IMAGE"] == webarena.IMAGE


def test_webarena_workflow_only_list_is_the_frozen_tasks() -> None:
    """check-inputs has no checkout, so it repeats the frozen task numbers; they must stay the file's (KAN-496)."""
    from evals import webarena

    script = _workflows()["webarena.yml"]["jobs"]["check-inputs"]["steps"][0]["run"]
    match = re.search(r'case "\$ONLY" in \(([^)]*)\)', script)
    assert match, "the only check changed shape: update this test with it"
    listed = [word.strip() for word in match.group(1).split("|") if word.strip() != '""']
    frozen = json.loads(webarena.TASKS_FILE.read_text(encoding="utf-8"))["tasks"]
    assert listed == [str(task["task_id"]) for task in frozen]


def test_webarena_workflow_flags_are_accepted_by_the_runner() -> None:
    """Every flag the workflow's run step can add is one ``evals.webarena run`` parses (KAN-496)."""
    from evals import webarena

    steps = _workflows()["webarena.yml"]["jobs"]["run"]["steps"]
    script = next(s["run"] for s in steps if "python -m evals.webarena run" in s.get("run", ""))
    values = {"$STEPS": "30", "$MAX_RUN_COST_USD": "3", "$LIMIT": "2", "$ONLY": "344", "$MODEL": "gpt-6.3-astra",
              "$GEMINI_MODEL_ID": "gemini-3.5-flash", "$MAX_TASK_COST": "1"}
    argv = ["run"]
    for group in re.findall(r"args\+?=\((.*?)\)", script):
        argv += [values.get(word, word) for word in shlex.split(group)]
    flags = {word for word in argv if word.startswith("--")}
    assert flags == set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", script.replace("set -o pipefail", "")))
    args = webarena.build_parser().parse_args(argv)
    assert args.only == "344" and args.checker_python == ".checker-venv/bin/python"
