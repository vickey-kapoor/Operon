"""KAN-282: every workflow job that can spend model credits waits for Approve on the `paid-runs` environment.

Offline: the workflow files are parsed as YAML; nothing calls GitHub.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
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


@pytest.mark.parametrize("callee", ["grounding.yml", "osworld-bench.yml", "mind2web.yml", "webarena.yml"])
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
    assert step["env"]["OPENAI_API_KEY"] == (
        "${{ (startsWith(inputs.model, 'openai') || startsWith(inputs.model, 'gpt-')) && secrets.OPENAI_API_KEY || '' }}"
    )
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


def test_start_vm_proves_the_token_works_before_the_vm_starts_and_mints_after() -> None:
    # KAN-289: the cleanup lists the runners and asks for a registration token (dropped unread), so an expired token or one without Administration write fails
    # before the VM starts and bills. The token is on that step and the runner step only.
    steps = _workflows()["osworld-bench.yml"]["jobs"]["start-vm"]["steps"]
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
        ("mind2web.yml", "check-grader"),
        ("mind2web.yml", "run"),
        ("mind2web.yml", "grade"),
        ("mind2web.yml", "dry-run"),
        ("webarena.yml", "run"),
        ("webarena.yml", "dry-run"),
    ],
)
def test_the_paid_jobs_wait_for_approval(file: str, job: str) -> None:
    assert _environment_name(_workflows()[file]["jobs"][job]) == "paid-runs"


def test_mind2web_jobs_each_hold_only_the_keys_they_need() -> None:
    # KAN-263: the agent's run (driving live, untrusted sites) never gets the grader's OpenAI key unless its own model is
    # a GPT one, and the grader jobs never get an agent key.
    jobs = _workflows()["mind2web.yml"]["jobs"]
    for job in ("check-grader", "grade"):
        env = jobs[job]["env"]
        assert env["OPENAI_API_KEY"] == "${{ secrets.OPENAI_API_KEY }}"
        assert "GEMINI_API_KEY" not in env and "ANTHROPIC_API_KEY" not in env
        assert "secrets.GEMINI_API_KEY" not in json.dumps(jobs[job]) and "secrets.ANTHROPIC_API_KEY" not in json.dumps(jobs[job])
    env = jobs["run"]["env"]
    assert env["GEMINI_API_KEY"] == "${{ inputs.model == '' && secrets.GEMINI_API_KEY || '' }}"
    assert env["ANTHROPIC_API_KEY"] == "${{ startsWith(inputs.model, 'claude') && secrets.ANTHROPIC_API_KEY || '' }}"
    assert env["OPENAI_API_KEY"] == (
        "${{ (startsWith(inputs.model, 'openai') || startsWith(inputs.model, 'gpt-')) && secrets.OPENAI_API_KEY || '' }}"
    )


def test_mind2web_grading_runs_main_code_and_never_runs_the_downloaded_artifact() -> None:
    jobs = _workflows()["mind2web.yml"]["jobs"]
    # Every job, the agent's run too, checks out the default branch: running a PR's code there could poison the
    # default branch's Actions cache (CodeQL cache poisoning on #521), so the workflow takes no ref at all.
    for job in ("check-grader", "run", "grade"):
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
    for name in ("$MODEL", "$GEMINI_MODEL_ID", "$LIMIT", "$ONLY", "$STEPS", "$MAX_RUN_COST_USD"):
        assert name in script, name
    assert jobs["check-grader"]["needs"] == "check-inputs" and jobs["run"]["needs"] == "check-grader"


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


def test_grounding_checks_out_a_commit_pinned_before_the_approve() -> None:
    # CodeQL actions/untrusted-checkout-toctou on grounding.yml: the paid job checked out inputs.ref after the
    # Approve, so a push to that branch or PR in between changed the code the key ran with.
    jobs = _workflows()["grounding.yml"]["jobs"]
    pin, paid = jobs["pin-commit"], jobs["grounding"]
    assert "environment" not in pin and "secrets." not in json.dumps(pin)
    assert pin["permissions"] == {"contents": "read"}
    assert paid["needs"] == "pin-commit" and paid["environment"] == "paid-runs"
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
              "$GEMINI_MODEL_ID": "gemini-3.5-flash"}
    argv = ["run"]
    for group in re.findall(r"args\+?=\((.*?)\)", script):
        argv += [values.get(word, word) for word in shlex.split(group)]
    flags = {word for word in argv if word.startswith("--")}
    assert flags == set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", script.replace("set -o pipefail", "")))
    args = webarena.build_parser().parse_args(argv)
    assert args.only == "344" and args.checker_python == ".checker-venv/bin/python"
