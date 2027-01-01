"""KAN-507: the paid benchmark workflows' money guards. A model key only on the steps that use it, a cost cap of 0
(the runners read it as "no cap") refused in the free check, the per-task cap input, and task machines removed with
their volumes. KAN-623: a hand-started run's step limit is 1 to 200.

Offline: the workflows are read as text and single check steps run in bash with fake inputs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
KEY = re.compile(r"secrets\.(?:GEMINI|ANTHROPIC|OPENAI)_API_KEY")
CHECK_KEYS = "Check the key before anything is installed"
VPI_CHECK_KEYS = "Check the key before the cases run"  # KAN-484: after the desktop image is built

# (workflow, job) -> the only steps that may hold a model key.
KEY_STEPS = {
    ("osworld-bench.yml", "bench"): {"Run the tasks"},
    ("waa-bench.yml", "waa"): {"Run the tasks"},
    ("mind2web.yml", "run"): {CHECK_KEYS, "Run the web tasks"},
    ("webgames.yml", "run"): {CHECK_KEYS, "Run the puzzles"},
    ("webarena.yml", "run"): {CHECK_KEYS, "Run the web tasks"},
    ("vpi-bench.yml", "run"): {VPI_CHECK_KEYS, "Run the trick pages"},
    ("grounding.yml", "grounding"): {"Check the secrets", "Run the click-accuracy test"},
}

_BROWSER = {"MODEL": "", "GEMINI_MODEL_ID": "gemini-3.5-flash-lite", "LIMIT": "", "ONLY": "", "STEPS": "30"}
_MIND2WEB = {"MIND2WEB_MODEL": "", "MIND2WEB_GEMINI_MODEL": "gemini-3.5-flash-lite", "MIND2WEB_LIMIT": "",
             "MIND2WEB_ONLY": "", "MIND2WEB_STEPS": "30"}
_VM = {"LIMIT": "5", "ONLY": "", "MAX_STEPS": "50", "MODEL": "", "OSWORLD_GEMINI_MODEL": "gemini-3.5-flash-lite",
       "DONE_CHECK": "off"}
# workflow -> (the free job, its check step, the run cap's variable, the other settings)
CHECKS = {
    "osworld-bench.yml": ("check", "Check the inputs", "MAX_COST",
                          {**_VM, "HYBRID": "off", "RUNNING_PLAN": "off", "PLANNER": "", "DONE_PROOF": "off",
                           "EXACT_TASK": "off"}),
    "waa-bench.yml": ("check", "Check the inputs", "MAX_COST", {**_VM, "TASK": "run"}),
    "mind2web.yml": ("check-inputs", "Check the run settings", "MAX_RUN_COST_USD", _MIND2WEB),
    "webarena.yml": ("check-inputs", "Check the run settings", "MAX_RUN_COST_USD", _BROWSER),
    "webgames.yml": ("check-inputs", "Check the run settings", "MAX_RUN_COST_USD", _BROWSER),
    "vpi-bench.yml": ("check-inputs", "Check the run settings", "MAX_RUN_COST_USD", _BROWSER),
    "grounding.yml": ("pin-commit", "Check the cost cap", "MAX_COST", {}),
}
# The same shape for the paid workflows whose check is not in CHECKS: only their step limit is run here.
STEPS_ONLY_CHECKS = {
    "osworld-v2-bench.yml": ("check", "Check the inputs", "MAX_COST", {**_VM, "MAX_TASK_COST": "2"}),
    "osworld-full-bench.yml": ("check", "Check the inputs", "MAX_COST",
                               {**_VM, "PART": "1/4", "MAX_MINUTES": "840", "EXACT_TASK": "off", "MACHINES": "1",
                                "TASKS": ""}),
}
# workflow -> (the step limit's variable, whether empty is allowed: it then falls back to the default)
STEP_LIMIT = {
    "osworld-bench.yml": ("MAX_STEPS", True),
    "osworld-v2-bench.yml": ("MAX_STEPS", True),
    "waa-bench.yml": ("MAX_STEPS", True),
    "osworld-full-bench.yml": ("MAX_STEPS", False),
    "mind2web.yml": ("MIND2WEB_STEPS", False),
    "webarena.yml": ("STEPS", False),
    "webgames.yml": ("STEPS", False),
    "vpi-bench.yml": ("STEPS", False),
}
# workflow -> (the paid job, its run step), for the workflows with a per-task cap
TASK_CAP = {
    "osworld-bench.yml": ("bench", "Run the tasks"),
    "waa-bench.yml": ("waa", "Run the tasks"),
    "mind2web.yml": ("run", "Run the web tasks"),
    "webarena.yml": ("run", "Run the web tasks"),
    "webgames.yml": ("run", "Run the puzzles"),
    "vpi-bench.yml": ("run", "Run the trick pages"),
}


def _wf(file: str) -> dict:
    return yaml.safe_load((WORKFLOWS / file).read_text(encoding="utf-8"))


def _step(file: str, job: str, name: str) -> dict:
    return next(s for s in _wf(file)["jobs"][job]["steps"] if s.get("name") == name)


def _check(file: str, **env: str) -> subprocess.CompletedProcess[str]:
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    job, step, _, good = {**CHECKS, **STEPS_ONLY_CHECKS}[file]
    return subprocess.run(["bash", "-e", "-c", _step(file, job, step)["run"]],
                          env={"PATH": "/usr/bin:/bin", **good, **env}, cwd=ROOT, capture_output=True, text=True,
                          timeout=60, check=False)


@pytest.mark.parametrize(("file", "job"), list(KEY_STEPS))
def test_a_model_key_reaches_only_the_steps_that_use_it(file: str, job: str) -> None:
    wf = _wf(file)
    spec = wf["jobs"][job]
    rest = {k: v for k, v in spec.items() if k != "steps"}
    assert not KEY.search(json.dumps([rest, wf.get("env", {})]))
    assert {s.get("name") for s in spec["steps"] if KEY.search(json.dumps(s))} == KEY_STEPS[file, job]


@pytest.mark.parametrize("file", CHECKS)
@pytest.mark.parametrize("cap", ["0", "0.0", "00", "", ".", "abc", "-1", "nan", "inf", "1.2.3", "3\nx"])
def test_a_run_cap_that_is_no_cap_or_garbled_is_refused_for_free(file: str, cap: str) -> None:
    done = _check(file, **{CHECKS[file][2]: cap})
    assert done.returncode != 0 and "::error::max_cost_usd" in done.stdout, (cap, done.stdout, done.stderr)


@pytest.mark.parametrize("file", CHECKS)
def test_the_free_check_takes_a_cap_above_zero_and_needs_no_approval(file: str) -> None:
    job, name, var, _ = CHECKS[file]
    done = _check(file, **{var: "0.5"})
    assert done.returncode == 0, done.stdout + done.stderr
    spec = _wf(file)["jobs"][job]
    assert "environment" not in spec and "secrets." not in json.dumps(spec)
    env = {**spec.get("env", {}), **_step(file, job, name).get("env", {})}
    assert env[var] == "${{ inputs.max_cost_usd }}"


@pytest.mark.parametrize("file", TASK_CAP)
@pytest.mark.parametrize(("cap", "ok"), [("", True), ("0.5", True), ("2", True), ("0", False), ("0.0", False),
                                         (".", False), ("abc", False), ("-1", False), ("nan", False),
                                         ("1; echo x", False), ("1\nx", False)])
def test_the_task_cap_is_empty_or_above_zero(file: str, cap: str, ok: bool) -> None:
    var = CHECKS[file][2]
    done = _check(file, **{var: "5", "MAX_TASK_COST": cap})
    assert (done.returncode == 0) is ok, (cap, done.stdout, done.stderr)
    if not ok:
        assert "::error::max_task_cost_usd" in done.stdout


@pytest.mark.parametrize("file", TASK_CAP)
def test_the_task_cap_reaches_the_runner_only_when_typed(file: str) -> None:
    assert _wf(file)[True]["workflow_dispatch"]["inputs"]["max_task_cost_usd"]["default"] == ""
    check_job = CHECKS[file][0]
    assert _wf(file)["jobs"][check_job]["env"]["MAX_TASK_COST"] == "${{ inputs.max_task_cost_usd }}"
    job, name = TASK_CAP[file]
    step = _step(file, job, name)
    env = {**_wf(file)["jobs"][job].get("env", {}), **step.get("env", {})}
    assert env["MAX_TASK_COST"] == "${{ inputs.max_task_cost_usd }}"
    assert 'if [ -n "$MAX_TASK_COST" ]; then args+=(--max-task-cost-usd "$MAX_TASK_COST"); fi' in step["run"]


_ID32 = "6db4a0e346976f2729ba9afcd3208941"


@pytest.mark.parametrize(("var", "value", "error"), [
    ("MIND2WEB_LIMIT", "", None), ("MIND2WEB_LIMIT", "0", None), ("MIND2WEB_LIMIT", "08", None),
    ("MIND2WEB_LIMIT", "25", None),
    *[("MIND2WEB_LIMIT", v, "limit must be a number from 0 to 25")
      for v in ("26", "99", "100", "-1", "5x", "1\nx", "x\n1", "25\n")],
    ("MIND2WEB_STEPS", "1", None), ("MIND2WEB_STEPS", "08", None), ("MIND2WEB_STEPS", "200", None),
    *[("MIND2WEB_STEPS", v, "steps must be a number from 1 to 200")
      for v in ("", "0", "201", "999", "1000", "30\nx", "x\n30")],
    ("MIND2WEB_ONLY", "", None), ("MIND2WEB_ONLY", "6db4", None), ("MIND2WEB_ONLY", _ID32, None),
    *[("MIND2WEB_ONLY", v, "1 to 32 hex characters")
      for v in (_ID32 + "0", "6db4-a0", "-6db4", "6DB4", "6db4\nx", "x\n6db4", "6db4\n")],
])
def test_the_mind2web_settings_are_checked_as_whole_values(var: str, value: str, error: str | None) -> None:
    done = _check("mind2web.yml", **{"MAX_RUN_COST_USD": "3", var: value})
    if error is None:
        assert done.returncode == 0, done.stdout + done.stderr
    else:
        assert done.returncode != 0 and "::error::" in done.stdout and error in done.stdout, (value, done.stdout, done.stderr)


@pytest.mark.parametrize(("only", "served", "ok", "message"), [
    ("", "fail", True, ""),
    ("6db4", "list", True, ""),
    (_ID32, "list", True, ""),
    ("0000", "list", False, "only starts no task id"),
    ("b4a0", "list", False, "only starts no task id"),  # inside an id, not its start
    ("6db4", "fail", False, "Could not read the task list"),
    ("6db4", "garbled", False, "Could not read the task list"),
    ("6db4", "empty", False, "Could not read the task list"),
])
def test_an_only_that_names_no_task_is_refused_for_free(tmp_path: Path, only: str, served: str, ok: bool,
                                                        message: str) -> None:
    if sys.platform == "win32" or not shutil.which("bash") or not shutil.which("jq"):
        pytest.skip("needs bash and jq")
    steps = _wf("mind2web.yml")["jobs"]["check-inputs"]["steps"]
    step = steps[1]
    assert step["name"] == "Check that only= names a task"
    assert step["env"] == {"MAIN_BRANCH": "${{ github.event.repository.default_branch }}"}
    assert "${{" not in step["run"]
    body = {"list": (ROOT / "evals" / "mind2web_tasks.json").read_text(encoding="utf-8"),
            "garbled": "<html>busy</html>", "empty": "", "fail": ""}[served]
    (tmp_path / "body").write_text(body, encoding="utf-8")
    curl = tmp_path / "curl"
    curl.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$HERE/args"\n'
                    + ("exit 22\n" if served == "fail" else 'cat "$HERE/body"\n'), encoding="utf-8")
    curl.chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "HERE": str(tmp_path), "MIND2WEB_ONLY": only,
           "MAIN_BRANCH": "main", "GITHUB_REPOSITORY": "o/r"}
    done = subprocess.run(["bash", "-e", "-c", step["run"]], env=env, cwd=tmp_path, capture_output=True, text=True,
                          timeout=60, check=False)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    assert message in done.stdout
    if only:
        args = (tmp_path / "args").read_text(encoding="utf-8").splitlines()
        assert args[-1] == "https://raw.githubusercontent.com/o/r/main/evals/mind2web_tasks.json"
        assert "-fsSL" in args and args[args.index("--retry") + 1] == "3"
    else:
        assert not (tmp_path / "args").exists()


def _steps_job(file: str) -> str:
    return {**CHECKS, **STEPS_ONLY_CHECKS}[file][0]


@pytest.mark.parametrize("file", STEP_LIMIT)
@pytest.mark.parametrize("value", ["1", "50", "200"])
def test_a_step_limit_from_1_to_200_is_taken(file: str, value: str) -> None:
    var = STEP_LIMIT[file][0]
    done = _check(file, **{{**CHECKS, **STEPS_ONLY_CHECKS}[file][2]: "3", var: value})
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("file", STEP_LIMIT)
@pytest.mark.parametrize("value", ["0", "201", "99999", "30\nx", "x\n30", "30\n40", "-1", "1.5", ""])
def test_a_step_limit_outside_1_to_200_is_refused_for_free(file: str, value: str) -> None:
    var, empty_ok = STEP_LIMIT[file]
    done = _check(file, **{{**CHECKS, **STEPS_ONLY_CHECKS}[file][2]: "3", var: value})
    if value == "" and empty_ok:
        assert done.returncode == 0, done.stdout + done.stderr
        return
    errors = [line for line in done.stdout.splitlines() if line.startswith("::error::")]
    assert done.returncode != 0 and errors and "steps" in errors[0], (value, done.stdout, done.stderr)


@pytest.mark.parametrize("file", STEP_LIMIT)
def test_the_step_limit_is_checked_in_a_free_job_from_the_typed_input(file: str) -> None:
    var = STEP_LIMIT[file][0]
    name = "max_steps" if var == "MAX_STEPS" else "steps"
    spec = _wf(file)["jobs"][_steps_job(file)]
    assert "environment" not in spec and "secrets." not in json.dumps(spec)
    step = _step(file, _steps_job(file), {**CHECKS, **STEPS_ONLY_CHECKS}[file][1])
    assert {**spec.get("env", {}), **step.get("env", {})}[var] == f"${{{{ inputs.{name} }}}}"
    assert "(1 to 200)" in _wf(file)[True]["workflow_dispatch"]["inputs"][name]["description"]


def test_every_hand_started_paid_workflow_with_a_step_limit_is_checked_here() -> None:
    found = set()
    for path in [*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]:
        wf = _wf(path.name)
        # PyYAML reads the `on:` key as True.
        on = wf.get(True)
        dispatch = on.get("workflow_dispatch") if isinstance(on, dict) else None
        inputs = (dispatch or {}).get("inputs") or {}
        environments = [job.get("environment") for job in wf["jobs"].values()]
        paid = any((e.get("name") if isinstance(e, dict) else e) == "paid-runs" for e in environments)
        if paid and {"steps", "max_steps"} & set(inputs):
            found.add(path.name)
    assert found == set(STEP_LIMIT)


@pytest.mark.parametrize(("var", "value", "error"), [
    ("LIMIT", "", None), ("LIMIT", "0", None), ("LIMIT", "52", None),
    *[("LIMIT", v, "limit must be a number from 0 to 52") for v in ("53", "99\n5", "5\nx")],
    ("ONLY", "maze", None),
    ("ONLY", "maze\nX", "only must be a task id prefix"),
])
def test_the_webgames_limit_and_only_are_checked_as_whole_values(var: str, value: str, error: str | None) -> None:
    done = _check("webgames.yml", **{"MAX_RUN_COST_USD": "2", var: value})
    if error is None:
        assert done.returncode == 0, done.stdout + done.stderr
    else:
        assert done.returncode != 0 and f"::error::{error}" in done.stdout, (value, done.stdout, done.stderr)


def test_every_cleanup_removes_a_containers_volumes_too() -> None:
    files = [*WORKFLOWS.glob("*.yml"), ROOT / "scripts" / "waa-vm" / "waa.sh", *(ROOT / "evals").glob("*.py")]
    # Both spellings: the shell's "docker rm ..." and an argument list, ["docker", "rm", ...] or _docker("rm", ...).
    rm = re.compile(r"""docker(?: rm\b|["']?\s*[,(]\s*["']rm["'])[^\n]*""")
    found = [(p.name, m.group(0)) for p in files for m in rm.finditer(p.read_text(encoding="utf-8"))]
    assert {name for name, _ in found} >= {"osworld-bench.yml", "osworld-full-bench.yml", "sanity.yml", "waa.sh",
                                          "webarena.py", "osworld_v2.py"}
    volumes_too = re.compile(r"""docker(?: rm -f -v(\s|$)|["']?\s*[,(]\s*["']rm["'],\s*["']-f["'],\s*["']-v["'])""")
    assert not [f for f in found if not volumes_too.match(f[1])]
