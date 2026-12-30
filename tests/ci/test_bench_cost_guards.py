"""KAN-507: the paid benchmark workflows' money guards. A model key only on the steps that use it, a cost cap of 0
(the runners read it as "no cap") refused in the free check, the per-task cap input, and task machines removed with
their volumes.

Offline: the workflows are read as text and single check steps run in bash with fake inputs.
"""

from __future__ import annotations

import json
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

# (workflow, job) -> the only steps that may hold a model key.
KEY_STEPS = {
    ("osworld-bench.yml", "bench"): {"Run the tasks"},
    ("waa-bench.yml", "waa"): {"Run the tasks"},
    ("mind2web.yml", "run"): {CHECK_KEYS, "Run the web tasks"},
    ("webgames.yml", "run"): {CHECK_KEYS, "Run the puzzles"},
    ("webarena.yml", "run"): {CHECK_KEYS, "Run the web tasks"},
    ("grounding.yml", "grounding"): {"Check the secrets", "Run the click-accuracy test"},
}

_BROWSER = {"MODEL": "", "GEMINI_MODEL_ID": "gemini-3.5-flash-lite", "LIMIT": "", "ONLY": "", "STEPS": "30"}
_VM = {"LIMIT": "5", "ONLY": "", "MAX_STEPS": "50", "MODEL": "", "OSWORLD_GEMINI_MODEL": "gemini-3.5-flash-lite",
       "DONE_CHECK": "off"}
# workflow -> (the free job, its check step, the run cap's variable, the other settings)
CHECKS = {
    "osworld-bench.yml": ("check", "Check the inputs", "MAX_COST",
                          {**_VM, "HYBRID": "off", "RUNNING_PLAN": "off", "PLANNER": ""}),
    "waa-bench.yml": ("check", "Check the inputs", "MAX_COST", {**_VM, "TASK": "run"}),
    "mind2web.yml": ("check-inputs", "Check the run settings", "MAX_RUN_COST_USD", _BROWSER),
    "webarena.yml": ("check-inputs", "Check the run settings", "MAX_RUN_COST_USD", _BROWSER),
    "webgames.yml": ("check-inputs", "Check the run settings", "MAX_RUN_COST_USD", _BROWSER),
    "grounding.yml": ("pin-commit", "Check the cost cap", "MAX_COST", {}),
}
# workflow -> (the paid job, its run step), for the workflows with a per-task cap
TASK_CAP = {
    "osworld-bench.yml": ("bench", "Run the tasks"),
    "waa-bench.yml": ("waa", "Run the tasks"),
    "mind2web.yml": ("run", "Run the web tasks"),
    "webarena.yml": ("run", "Run the web tasks"),
    "webgames.yml": ("run", "Run the puzzles"),
}


def _wf(file: str) -> dict:
    return yaml.safe_load((WORKFLOWS / file).read_text(encoding="utf-8"))


def _step(file: str, job: str, name: str) -> dict:
    return next(s for s in _wf(file)["jobs"][job]["steps"] if s.get("name") == name)


def _check(file: str, **env: str) -> subprocess.CompletedProcess[str]:
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    job, step, _, good = CHECKS[file]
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


def test_every_cleanup_removes_a_containers_volumes_too() -> None:
    files = [*WORKFLOWS.glob("*.yml"), ROOT / "scripts" / "waa-vm" / "waa.sh", *(ROOT / "evals").glob("*.py")]
    # Both spellings: the shell's "docker rm ..." and an argument list, ["docker", "rm", ...] or _docker("rm", ...).
    rm = re.compile(r"""docker(?: rm\b|["']?\s*[,(]\s*["']rm["'])[^\n]*""")
    found = [(p.name, m.group(0)) for p in files for m in rm.finditer(p.read_text(encoding="utf-8"))]
    assert {name for name, _ in found} >= {"osworld-bench.yml", "osworld-full-bench.yml", "sanity.yml", "waa.sh",
                                          "webarena.py", "osworld_v2.py"}
    volumes_too = re.compile(r"""docker(?: rm -f -v(\s|$)|["']?\s*[,(]\s*["']rm["'],\s*["']-f["'],\s*["']-v["'])""")
    assert not [f for f in found if not volumes_too.match(f[1])]
