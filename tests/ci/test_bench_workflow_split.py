"""KAN-511: each benchmark on the VM has its own workflow, with the VM's start and stop shared.

Offline: the workflow files and infra/gcp are read as text, and single steps run in bash. Nothing calls GitHub,
Google Cloud or a model.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import string
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from evals import dashboard, osworld_full

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
BENCHES = {"osworld-v2-bench.yml": ["osworld_v2"], "waa-bench.yml": ["waa_image", "waa"],
           "osworld-full-bench.yml": ["bench"]}
START, STOP = "osworld-vm-start.yml", "osworld-vm-stop.yml"
OSWORLD = "osworld-bench.yml"
# Every benchmark workflow and its jobs on the VM. OSWorld's can also be called (batch cells, the gate's dry run).
ALL = {OSWORLD: ["bench"], **BENCHES}
# The sanity test uses the VM too (KAN-605); its own shape is tested in test_paid_runs_environment.py.
SANITY = "sanity.yml"
# These workflows offer "gemini" where osworld-bench.yml offers "", and map it back to "" at every use.
MODEL = "inputs.model != 'gemini' && inputs.model || ''"
INPUTS = {
    "osworld-v2-bench.yml": {"limit", "only", "max_cost_usd", "max_task_cost_usd", "max_steps", "model",
                             "gemini_model", "done_check", "dry_run"},
    "waa-bench.yml": {"task", "limit", "only", "max_cost_usd", "max_task_cost_usd", "max_steps", "model", "gemini_model", "done_check",
                      "dry_run"},
    "osworld-full-bench.yml": {"part", "resume_run_ids", "limit", "max_cost_usd", "max_minutes", "max_steps", "model",
                               "gemini_model", "done_check", "exact_task", "dry_run", "machines", "tasks"},
}
FULL = "osworld-full-bench.yml"
NAMES = {"osworld-v2-bench.yml": "Run OSWorld 2.0 test tasks (own VM)",
         "waa-bench.yml": "Run Windows Agent Arena test tasks (own VM)",
         "osworld-full-bench.yml": "Run OSWorld full list, one part (own VM)"}


def _wf(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _step(steps: list[dict], name: str) -> dict:
    return next(s for s in steps if s.get("name") == name)


def _bash(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    return subprocess.run(["bash", "-e", "-c", script], env={"PATH": "/usr/bin:/bin", **env}, cwd=ROOT,
                          capture_output=True, text=True, timeout=60, check=False)


@pytest.mark.parametrize("file", BENCHES)
def test_each_benchmark_has_its_own_hand_started_workflow_with_only_its_inputs(file: str) -> None:
    wf = _wf(file)
    assert wf["name"] == NAMES[file]
    assert set(wf[True]) == {"workflow_dispatch"}  # no schedule, no caller
    assert set(wf[True]["workflow_dispatch"]["inputs"]) == INPUTS[file]
    assert wf["permissions"] == {"contents": "read"}
    first = {"earlier", "osworld-source", "split", "join"} if file == FULL else set()
    assert set(wf["jobs"]) == {"check", "start-vm", "cancel-if-start-failed", "stop-vm", *first, *BENCHES[file]}


def test_the_defaults_and_caps_of_the_split_benchmarks() -> None:
    v2 = _wf("osworld-v2-bench.yml")[True]["workflow_dispatch"]["inputs"]
    assert {k: v2[k]["default"] for k in ("limit", "only", "max_cost_usd", "max_task_cost_usd", "max_steps",
                                          "done_check", "dry_run", "model")} == {
        "limit": "5", "only": "", "max_cost_usd": "2", "max_task_cost_usd": "2", "max_steps": "150",
        "done_check": "off", "dry_run": "false", "model": "gemini"}
    waa = _wf("waa-bench.yml")[True]["workflow_dispatch"]["inputs"]
    assert waa["task"] == {**waa["task"], "type": "choice", "default": "run", "options": ["run", "build-image"]}
    assert {k: waa[k]["default"] for k in ("limit", "only", "max_cost_usd", "max_steps", "done_check", "dry_run")} == {
        "limit": "5", "only": "", "max_cost_usd": "2", "max_steps": "50", "done_check": "off", "dry_run": "false"}


def test_osworld_bench_holds_only_osworld() -> None:
    wf = _wf(OSWORLD)
    assert wf["name"] == "Run OSWorld test tasks (own VM)"
    assert set(wf["jobs"]) == {"check", "start-vm", "bench", "cancel-if-start-failed", "stop-vm", "publish-videos"}
    both = {"limit", "only", "max_cost_usd", "max_steps", "model", "gemini_model", "done_check", "hybrid", "running_plan", "planner",
            "done_proof", "exact_task", "dry_run"}
    dispatch = wf[True]["workflow_dispatch"]["inputs"]
    called = wf[True]["workflow_call"]
    # KAN-507: the per-task cap is for a run started by hand; no batch cell has it.
    assert set(dispatch) == both | {"max_task_cost_usd"}
    assert set(called["inputs"]) == both | {"artifact_suffix", "publish_videos"}
    assert set(called["secrets"]) == {"GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "RUNNER_ADMIN_TOKEN"}
    assert {k: dispatch[k]["default"] for k in ("limit", "only", "max_cost_usd", "max_steps", "done_check", "hybrid",
                                                "dry_run", "model")} == {
        "limit": "5", "only": "", "max_cost_usd": "2", "max_steps": "50", "done_check": "off", "hybrid": "off",
        "dry_run": "false", "model": ""}
    assert {k: called["inputs"][k]["default"] for k in ("limit", "max_cost_usd", "max_steps")} == {
        "limit": "25", "max_cost_usd": "3", "max_steps": "50"}
    text = (WORKFLOWS / OSWORLD).read_text(encoding="utf-8")
    for gone in ("HF_TOKEN", "inputs.benchmark", "waa.sh", "evals.waa", "osworld_v2", "gcloud"):
        assert gone not in text, gone


# KAN-545: the one other sign-in, as an identity of its own that only reads the billing export (infra/gcp/costs.tf).
COSTS = "cloud-costs.yml"


def test_only_the_shared_start_and_stop_and_the_cost_record_sign_in_to_google() -> None:
    signing_in = {p.name for p in WORKFLOWS.glob("*.y*ml") if "google-github-actions/auth@" in p.read_text(encoding="utf-8")}
    assert signing_in == {START, STOP, COSTS}


@pytest.mark.parametrize("file", BENCHES)
def test_the_model_choices_and_checks_are_osworld_benchs(file: str) -> None:
    old, new = _wf("osworld-bench.yml"), _wf(file)
    before, after = (wf[True]["workflow_dispatch"]["inputs"] for wf in (old, new))
    options = ["gemini" if o == "" else o for o in before["model"]["options"]]
    assert after["model"] == {**before["model"], "default": "gemini", "options": options,
                              "description": before["model"]["description"].replace(
                                  "(empty = Gemini)", "(gemini = Gemini, see gemini_model)")}
    assert after["gemini_model"] == {**before["gemini_model"],
                                     "description": before["gemini_model"]["description"].replace(
                                         "when model is empty", "when model is gemini")}

    def lines(wf: dict, mark: str) -> set[str]:
        return {line.strip().replace("leave model empty", "leave model at gemini").replace(
            "model must be empty,", "model must be gemini,") for job in wf["jobs"].values() for step in job.get("steps", [])
                for line in step.get("run", "").splitlines() if mark in line}

    # The allow-lists, and the comparison that refuses a Gemini model next to another model.
    for mark in ('case "$MODEL" in (""', 'case "$OSWORLD_GEMINI_MODEL" in', '"$OSWORLD_GEMINI_MODEL" != gemini-'):
        assert lines(old, mark) and lines(new, mark) == lines(old, mark), mark


def test_only_one_benchmark_uses_the_vm_at_a_time() -> None:
    for file in [*ALL, SANITY]:
        assert _wf(file)["concurrency"] == {"group": "gcp-osworld-vm", "cancel-in-progress": False}, file
    # A group on a called workflow would wait on its own caller.
    for file in (START, STOP):
        wf = _wf(file)
        assert set(wf[True]) == {"workflow_call"}, file
        assert "concurrency" not in wf and all("concurrency" not in j for j in wf["jobs"].values()), file


@pytest.mark.parametrize("file", [*ALL, SANITY, START, STOP])
def test_every_job_with_a_secret_or_on_the_vm_waits_in_paid_runs(file: str) -> None:
    for job_id, job in _wf(file)["jobs"].items():
        if "uses" in job:
            continue
        on_vm = ".outputs.runner_label" in str(job["runs-on"])
        if on_vm or "secrets." in json.dumps(job):
            assert job.get("environment") == "paid-runs", job_id


@pytest.mark.parametrize("file", ALL)
def test_the_settings_are_checked_free_before_any_approve(file: str) -> None:
    jobs = _wf(file)["jobs"]
    check = jobs["check"]
    assert "environment" not in check and "secrets." not in json.dumps(check)
    assert check["permissions"] == {"contents": "read"}
    assert check["timeout-minutes"] == 10
    assert check["runs-on"] == "ubuntu-latest" and "if" not in check
    # The full list's check waits for the job that gets the reports of earlier runs.
    assert check.get("needs") == ("earlier" if file == FULL else None)
    checkout = check["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    assert jobs["start-vm"]["needs"] == "check"
    # A re-run is refused there (the full list also for a dry run); no status function, so a failed check stops it.
    # KAN-579: it also starts no VM when the full list runs on several free machines.
    assert jobs["start-vm"].get("if") == ("github.run_attempt == 1 && inputs.machines == '1'" if file == FULL else
                                          "${{ inputs.dry_run == 'true' || github.run_attempt == 1 }}")
    # A dry run runs the free checks too, and inputs reach bash only through env.
    assert all("dry_run" not in str(s.get("if", "")) for s in check["steps"])
    assert all("${{" not in s.get("run", "") for s in check["steps"])
    resume = {"resume": "${{ needs.earlier.outputs.resume }}",
              "matrix": "${{ steps.parts.outputs.matrix }}"} if file == FULL else {}
    assert check["outputs"] == {"runner_label": "${{ steps.label.outputs.label }}",
                                "minutes": "${{ steps.minutes.outputs.minutes }}", **resume}


@pytest.mark.parametrize("file", ALL)
def test_the_start_is_shared_and_gets_each_secret_by_name(file: str) -> None:
    start = _wf(file)["jobs"]["start-vm"]
    assert start["uses"] == f"./.github/workflows/{START}"
    assert start["permissions"] == {"contents": "read", "id-token": "write"}
    keys = ["GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "RUNNER_ADMIN_TOKEN"]
    if file == "osworld-v2-bench.yml":
        keys.append("HF_TOKEN")
    assert start["secrets"] == {k: f"${{{{ secrets.{k} }}}}" for k in keys}
    called = _wf(START)[True]["workflow_call"]
    assert set(start["with"]) <= set(called["inputs"])
    assert set(called["secrets"]) == {"GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "RUNNER_ADMIN_TOKEN",
                                      "HF_TOKEN"}
    assert start["with"]["dry_run"] == "${{ inputs.dry_run }}"
    if file == OSWORLD:
        assert "needs_hf_token" not in start["with"]
        assert start["with"]["model"] == "${{ inputs.model }}"
    elif file == "osworld-v2-bench.yml":
        assert start["with"]["needs_hf_token"] == "${{ 'true' }}"
        assert start["with"]["model"] == f"${{{{ {MODEL} }}}}"
    elif file == FULL:
        assert "needs_hf_token" not in start["with"]
        assert start["with"]["model"] == f"${{{{ {MODEL} }}}}"
    else:
        assert "needs_hf_token" not in start["with"]
        # build-image calls no model, so the model input is ignored there.
        assert start["with"]["model"] == f"${{{{ inputs.task == 'run' && {MODEL} }}}}"
    assert start["with"]["runner_label"] == "${{ needs.check.outputs.runner_label }}"
    assert called["inputs"]["runner_label"] == {"type": "string", "required": True}
    assert "outputs" not in called


@pytest.mark.parametrize(("file", "job"), [(f, j) for f, jobs in ALL.items() for j in jobs])
def test_each_vm_job_waits_for_the_check_only_and_runs_main(file: str, job: str) -> None:
    spec = _wf(file)["jobs"][job]
    # KAN-471: not start-vm, so the job asks for paid-runs while start-vm does, and one click approves both.
    assert spec["needs"] == "check"
    assert spec["runs-on"] == "${{ needs.check.outputs.runner_label }}"
    assert spec["environment"] == "paid-runs" and spec["permissions"] == {"contents": "read"}
    assert "inputs.dry_run != 'true'" in spec["if"]
    assert "&& github.run_attempt == 1" in spec["if"]
    # No status function, so success() of the check job holds.
    assert not any(f in spec["if"] for f in ("always()", "cancelled()", "failure()"))
    assert spec["timeout-minutes"].startswith("${{ fromJSON(needs.check.outputs.minutes || '")
    assert spec["steps"][0]["with"] == {"ref": "${{ github.event.repository.default_branch }}",
                                        "persist-credentials": False}
    assert not any(s.get("name") == "Check the inputs" for s in spec["steps"])  # the free check job gates it
    # Only OSWorld has the hybrid, running plan and planner switches and the batch cells' artifact names.
    assert ("RUNNING_PLAN" in json.dumps(spec)) is ("PLANNER" in json.dumps(spec)) is (file == OSWORLD)
    assert ("DONE_PROOF" in json.dumps(spec)) is (file == OSWORLD)
    assert ("EXACT_TASK" in json.dumps(spec)) is (file in (OSWORLD, FULL))
    assert ("HYBRID" in json.dumps(spec)) is ("artifact_suffix" in json.dumps(spec)) is (file == OSWORLD)


@pytest.mark.parametrize("file", ALL)
def test_the_stop_is_shared_and_waits_for_every_job_on_the_vm(file: str) -> None:
    stop = _wf(file)["jobs"]["stop-vm"]
    assert stop["uses"] == f"./.github/workflows/{STOP}"
    assert stop["needs"] == ["start-vm", *ALL[file]]
    # always(): a failed or cancelled job on the VM still reaches the stop.
    # Also in a dry run: it proves that Google trusts the stop file, and an untrusted stop leaves the VM billing.
    # A re-run skips start-vm, and must still stop a VM the first attempt left up.
    assert stop["if"] == "${{ always() && (needs.start-vm.result != 'skipped' || github.run_attempt > 1) }}"
    assert stop["with"]["dry_run"] == "${{ inputs.dry_run }}"
    assert set(stop["with"]) <= set(_wf(STOP)[True]["workflow_call"]["inputs"])
    assert stop["permissions"] == {"contents": "read", "id-token": "write"}
    assert "secrets" not in stop
    results = [f"needs.{j}.result" for j in ALL[file]]
    assert stop["with"]["result"] == " ".join(f"${{{{ {r} }}}}" for r in results)
    failed = " && ".join(f"{r} != 'success'" for r in results)
    assert stop["with"]["show_memory_log"] == f"${{{{ {failed} && 'true' || 'false' }}}}"


def test_the_shared_stop_always_runs_signs_in_first_and_holds_no_secret() -> None:
    wf = _wf(STOP)
    job = wf["jobs"]["stop-vm"]
    assert job["if"] == "${{ always() }}"
    assert "environment" not in job and "secrets." not in json.dumps(wf, default=str)
    assert "secrets" not in wf[True]["workflow_call"]
    assert job["steps"][0]["uses"].startswith("google-github-actions/auth@")
    assert not any(str(s.get("uses", "")).startswith("actions/checkout@") for s in job["steps"])
    assert wf[True]["workflow_call"]["inputs"]["show_memory_log"]["default"] == "true"
    memlog = next(s for s in job["steps"] if "get-serial-port-output" in s.get("run", ""))
    assert memlog["if"] == "inputs.dry_run != 'true' && inputs.show_memory_log == 'true'"
    assert memlog["continue-on-error"] is True


def test_a_dry_run_of_the_shared_stop_signs_in_and_reads_the_vm_but_changes_nothing() -> None:
    wf = _wf(STOP)
    assert wf[True]["workflow_call"]["inputs"]["dry_run"] == {"type": "string", "default": "false"}
    steps = wf["jobs"]["stop-vm"]["steps"]
    assert "if" not in steps[0]  # the sign-in
    proof = steps[1]
    assert proof == _step(_wf(START)["jobs"]["start-vm"]["steps"], "Dry run: prove Google trusts this file")
    assert proof["if"] == "inputs.dry_run == 'true'"
    # Anything but exactly "true" stops the machine.
    for step in steps[2:]:
        assert step["if"].startswith("inputs.dry_run != 'true'"), step["name"]
    assert [s["name"] for s in steps[2:]] == [
        "Show the VM's memory log", "Stop the VM", "Clear the runner script from the VM"]


def test_the_machine_start_uses_mains_code() -> None:
    # The start job holds the runner token and runs a script from the checkout, so it must never be another branch's.
    steps = _wf(START)["jobs"]["start-vm"]["steps"]
    checkouts = [s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@")]
    assert len(checkouts) == 1
    assert checkouts[0]["with"]["ref"] == "${{ github.event.repository.default_branch }}"
    assert checkouts[0]["with"]["persist-credentials"] is False


def test_a_dry_run_signs_in_and_reads_the_vm_but_changes_nothing() -> None:
    steps = _wf(START)["jobs"]["start-vm"]["steps"]
    names = [s.get("name") or str(s.get("uses")) for s in steps]
    auth = next(i for i, s in enumerate(steps) if str(s.get("uses", "")).startswith("google-github-actions/auth@"))
    assert "if" not in steps[auth]  # a dry run proves that Google trusts this file
    proof = steps[auth + 1]
    assert proof["if"] == "inputs.dry_run == 'true'"
    assert proof["run"] == ('gcloud compute instances describe "$VM_NAME" --zone "$GCP_ZONE" --project "$GCP_PROJECT" '
                            "--format='value(status)'")
    # Only the plain guard keeps a step out of a dry run; the one other form is the last step's, pinned whole.
    stop = _step(steps, "Stop the VM when the start did not finish")
    assert stop["if"] == ("(failure() || cancelled()) && inputs.dry_run != 'true' && "
                          "steps.google.outcome == 'success'")
    reached_by_a_dry_run = [s for s in steps if s.get("if") != "inputs.dry_run != 'true'" and s is not stop]
    summary = _step(steps, "Dry run: keys and sign-in checked, nothing started")
    assert [s.get("name") or "auth" for s in reached_by_a_dry_run] == [
        "Check the keys (and the runner token outside a dry run)", "auth", proof["name"], summary["name"]], names
    text = json.dumps(reached_by_a_dry_run)
    for word in ("instances start", "instances stop", "remove-metadata", "add-metadata", "jit-runner.sh"):
        assert word not in text, word
    assert summary["if"] == "inputs.dry_run == 'true'"
    for said in ("Google", "not started", "runner token is not checked"):
        assert said in summary["run"], said


@pytest.mark.parametrize(("needs", "token_set", "dry_run", "ok"), [
    ("true", "true", "false", True), ("true", "false", "false", False), ("true", "false", "true", False),
    ("false", "false", "false", True),
])
def test_the_shared_start_asks_for_the_hugging_face_token_only_when_told(needs: str, token_set: str, dry_run: str,
                                                                         ok: bool) -> None:
    check = _wf(START)["jobs"]["start-vm"]["steps"][0]
    assert check["env"]["HF_TOKEN_SET"] == "${{ secrets.HF_TOKEN != '' }}"
    assert check["env"]["NEEDS_HF_TOKEN"] == "${{ inputs.needs_hf_token }}"
    assert "${{ secrets.HF_TOKEN }}" not in json.dumps(_wf(START))
    done = _bash(check["run"], GEMINI_API_KEY="fake-test-key", RUNNER_ADMIN_TOKEN_SET="true", MODEL="",
                 HF_TOKEN_SET=token_set, NEEDS_HF_TOKEN=needs, DRY_RUN=dry_run)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    if not ok:
        assert "HF_TOKEN" in done.stdout


WAA_GOOD = {"TASK": "run", "LIMIT": "5", "ONLY": "", "MAX_COST": "2", "MAX_STEPS": "50", "MODEL": "",
            "OSWORLD_GEMINI_MODEL": "gemini-3.5-flash-lite", "DONE_CHECK": "off"}


def _waa_check(**env: str) -> subprocess.CompletedProcess[str]:
    return _bash(_step(_wf("waa-bench.yml")["jobs"]["check"]["steps"], "Check the inputs")["run"], **{**WAA_GOOD, **env})


@pytest.mark.parametrize("odd", [
    {"TASK": "waa"}, {"TASK": ""}, {"LIMIT": "5x"}, {"LIMIT": "$(id)"}, {"MAX_STEPS": "1.5"}, {"MAX_COST": ""},
    {"MAX_COST": "1.2.3"}, {"MAX_COST": "."}, {"MAX_COST": "nan"}, {"MAX_COST": "-1"}, {"MAX_COST": "2; echo x"},
    {"ONLY": "a;rm"}, {"ONLY": "a b"}, {"DONE_CHECK": "maybe"}, {"MODEL": "claude-sonnet-5"},
    {"OSWORLD_GEMINI_MODEL": "gemini-9"},
    {"MODEL": "claude-sonnet-5-5", "OSWORLD_GEMINI_MODEL": "gemini-4-carbon"},
])
def test_waa_odd_inputs_are_refused_by_the_free_check(odd: dict[str, str]) -> None:
    done = _waa_check(**odd)
    assert done.returncode != 0 and "::error::" in done.stdout, (odd, done.stdout, done.stderr)


@pytest.mark.parametrize("good", [{}, {"ONLY": "91A30BE9-0E11-WOS"}, {"MODEL": "claude-sonnet-5-5"},
                                  {"MAX_COST": "0.5", "DONE_CHECK": "on"},
                                  {"TASK": "build-image", "LIMIT": "x", "MAX_COST": "", "ONLY": "a;b"}])
def test_waa_good_inputs_pass_and_build_image_ignores_the_task_inputs(good: dict[str, str]) -> None:
    done = _waa_check(**good)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("file", ALL)
def test_the_free_check_reads_the_inputs_it_is_given(file: str) -> None:
    env = _wf(file)["jobs"]["check"]["env"]
    expected = {"LIMIT": "limit", "ONLY": "only", "MAX_COST": "max_cost_usd", "MAX_STEPS": "max_steps",
                "MODEL": "model", "OSWORLD_GEMINI_MODEL": "gemini_model", "DONE_CHECK": "done_check"}
    expected.update({OSWORLD: {"HYBRID": "hybrid", "RUNNING_PLAN": "running_plan", "PLANNER": "planner",
                                "DONE_PROOF": "done_proof", "EXACT_TASK": "exact_task"}, "osworld-v2-bench.yml": {"MAX_TASK_COST": "max_task_cost_usd"},
                     "waa-bench.yml": {"TASK": "task"},
                     FULL: {"PART": "part", "MAX_MINUTES": "max_minutes", "MACHINES": "machines", "EXACT_TASK": "exact_task",
                            "TASKS": "tasks"}}[file])
    if file == FULL:
        del expected["ONLY"]
    if file in (OSWORLD, "waa-bench.yml"):
        expected["MAX_TASK_COST"] = "max_task_cost_usd"
    wanted = {var: f"${{{{ inputs.{name} }}}}" for var, name in expected.items()}
    if file != OSWORLD:
        wanted["MODEL"] = f"${{{{ {MODEL} }}}}"
    assert env == wanted


@pytest.mark.parametrize("file", BENCHES)
def test_every_use_of_the_model_input_maps_gemini_back_to_empty(file: str) -> None:
    text = json.dumps(_wf(file)["jobs"])
    assert text.count("inputs.model") > 0
    # Each mapping names inputs.model twice, so any raw use makes the counts differ.
    assert text.count("inputs.model") == 2 * text.count(MODEL)


@pytest.mark.parametrize("file", BENCHES)
def test_the_benchmark_workflows_need_no_actionlint_ignore(file: str) -> None:
    ignored = yaml.safe_load((ROOT / ".github" / "actionlint.yaml").read_text(encoding="utf-8"))["paths"]
    assert f".github/workflows/{file}" not in ignored
    assert "" not in _wf(file)[True]["workflow_dispatch"]["inputs"]["model"]["options"]


@pytest.mark.skipif(os.name == "nt", reason="needs a Linux bash")
def test_a_failed_sizing_stops_the_check(tmp_path: Path) -> None:
    """A failed `$(...)` inside `$(( ))` is lost, so the size is read on its own line first."""
    fake = tmp_path / "python3"
    fake.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    fake.chmod(0o755)
    for file, env in (("waa-bench.yml", WAA_GOOD), ("osworld-v2-bench.yml", {"LIMIT": "5", "ONLY": ""}),
                      (OSWORLD, {"LIMIT": "5", "ONLY": ""})):
        script = _step(_wf(file)["jobs"]["check"]["steps"], "Size the bench job's timeout")["run"]
        done = subprocess.run(["bash", "-e", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=30,
                              env={**env, "PATH": f"{tmp_path}:/usr/bin:/bin", "GITHUB_OUTPUT": str(tmp_path / "out")},
                              check=False)
        assert done.returncode != 0, file
    assert not (tmp_path / "out").exists()


def test_google_trusts_exactly_the_workflow_files_that_sign_in() -> None:
    signing_in = {
        p.name for p in [*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]
        if any("google-github-actions/auth@" in str(step.get("uses", ""))
               for job in _wf(p.name)["jobs"].values() for step in job.get("steps", []))
    }
    variables = (ROOT / "infra" / "gcp" / "variables.tf").read_text(encoding="utf-8")
    block = re.search(r'variable "github_workflow_refs" \{(.*?)^\}', variables, re.M | re.S)
    assert block and "type        = set(string)" in block.group(1)
    trusted = re.findall(r'"vickey-kapoor/Operon/\.github/workflows/([\w.-]+)@refs/heads/main"', block.group(1))
    assert sorted(trusted) == sorted(signing_in - {COSTS}) == [START, STOP]
    assert block.group(1).count("vickey-kapoor/") == len(trusted)  # nothing trusted on another ref
    # KAN-545: the cost record is not trusted by the VM's identity, and acts only as the billing reader, never the VM's.
    accounts = {name: [step["with"]["service_account"] for job in _wf(name)["jobs"].values() for step in job.get("steps", [])
                       if "google-github-actions/auth@" in str(step.get("uses", ""))] for name in signing_in}
    assert accounts.pop(COSTS) == ["${{ vars.GCP_COST_SERVICE_ACCOUNT }}"]
    assert all(found == ["${{ vars.GCP_SERVICE_ACCOUNT }}"] for found in accounts.values())
    costs = (ROOT / "infra" / "gcp" / "costs.tf").read_text(encoding="utf-8")
    assert re.findall(r"vickey-kapoor/Operon/\.github/workflows/([\w.-]+)@([\w/]+)", costs) == [(COSTS, "refs/heads/main")]


# The full list's workflow (KAN-524): its free check, the reports it passes on, and the VM's setup script.
FULL_GOOD = {"PART": "1/24", "LIMIT": "0", "MAX_COST": "2", "MAX_MINUTES": "840", "MAX_STEPS": "50",
             "MODEL": "", "OSWORLD_GEMINI_MODEL": "gemini-3.5-flash-lite", "DONE_CHECK": "off", "MACHINES": "1",
             "EXACT_TASK": "off", "TASKS": ""}
FULL_LIST = json.loads((ROOT / "evals" / "osworld_full.json").read_text(encoding="utf-8"))


def _full_step(job: str, name: str) -> str:
    return _step(_wf(FULL)["jobs"][job]["steps"], name)["run"]


def _script(folder: Path, name: str, body: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
    (folder / name).chmod(0o755)


def test_the_full_lists_defaults_and_timeout() -> None:
    wf = _wf(FULL)
    inputs = wf[True]["workflow_dispatch"]["inputs"]
    assert {k: v["default"] for k, v in inputs.items()} == {
        "part": "1/4", "resume_run_ids": "", "limit": "5", "max_cost_usd": "2", "max_minutes": "840",
        "max_steps": "50", "model": "gemini", "gemini_model": "gemini-3.5-flash-lite", "done_check": "off",
        "exact_task": "off", "dry_run": "false", "machines": "1", "tasks": ""}
    assert inputs["machines"]["options"] == ["1", "2", "4", "8"]
    cap = inputs["max_cost_usd"]["description"]
    assert "up to N tasks" in cap
    assert "between tasks" in cap and "lower number than your real ceiling" in cap and "under-counted" not in cap
    bench = wf["jobs"]["bench"]
    assert bench["timeout-minutes"] == "${{ fromJSON(needs.check.outputs.minutes || '960') }}"
    run = _step(bench["steps"], "Run the tasks")
    assert "--videos" not in run["run"] and "set -o pipefail" in run["run"]
    assert set(run["env"]) == {"GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"}
    v2 = _step(_wf("osworld-v2-bench.yml")["jobs"]["osworld_v2"]["steps"], "Run the tasks")
    assert run["env"] == v2["env"]
    assert "secrets." not in json.dumps([s for s in bench["steps"] if s is not run])
    upload = _step(bench["steps"], "Upload the report")
    assert upload["if"] == "always()" and upload["with"]["retention-days"] == 90


@pytest.mark.parametrize("odd", [
    {"PART": ""}, {"PART": "1"}, {"PART": "0/4"}, {"PART": "5/4"}, {"PART": "1/25"}, {"PART": "1/4/2"},
    {"PART": "/4"}, {"PART": "1/"}, {"PART": "a/4"}, {"PART": "$(id)/4"}, {"LIMIT": ""}, {"LIMIT": "5x"}, {"MAX_STEPS": ""}, {"MAX_STEPS": "1.5"},
    {"MAX_COST": "0"}, {"MAX_COST": "-1"}, {"MAX_COST": "nan"}, {"MAX_COST": "1.2.3"}, {"MAX_MINUTES": "44"},
    {"MAX_MINUTES": "871"}, {"MAX_MINUTES": "60.5"}, {"MAX_MINUTES": ""}, {"DONE_CHECK": "maybe"}, {"EXACT_TASK": "maybe"},
    {"MODEL": "claude-sonnet-5"}, {"MODEL": "claude-opus-5-6"}, {"OSWORLD_GEMINI_MODEL": "gemini-9"},
    {"MODEL": "claude-sonnet-5-5", "OSWORLD_GEMINI_MODEL": "gemini-4-carbon"},
])
def test_full_odd_inputs_are_refused_by_the_free_check(odd: dict[str, str]) -> None:
    done = _bash(_full_step("check", "Check the inputs"), **{**FULL_GOOD, **odd})
    assert done.returncode != 0 and "::error::" in done.stdout, (odd, done.stdout, done.stderr)


@pytest.mark.parametrize("good", [
    {}, {"PART": "24/24"}, {"PART": "1/1", "MAX_MINUTES": "45"}, {"MAX_MINUTES": "870"},
    {"MAX_COST": "0.5", "MODEL": "claude-sonnet-5-5", "DONE_CHECK": "on"}, {"MODEL": "claude-sonnet-5-6"},
])
def test_full_good_inputs_pass(good: dict[str, str]) -> None:
    done = _bash(_full_step("check", "Check the inputs"), **{**FULL_GOOD, **good})
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("minutes, size", [("45", "135"), ("870", "960"), ("0840", "930")])
def test_the_full_job_is_given_90_minutes_over_max_minutes(tmp_path: Path, minutes: str, size: str) -> None:
    done = _bash(_full_step("check", "Size the bench job's timeout"), MAX_MINUTES=minutes,
                 GITHUB_OUTPUT=str(tmp_path / "out"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "out").read_text(encoding="utf-8") == f"minutes={size}\n"
    stop = re.search(r"max_run_duration\s*\{[^}]*seconds\s*=\s*(\d+)",
                     (ROOT / "infra" / "gcp" / "main.tf").read_text(encoding="utf-8"))
    assert stop and 870 + 90 + 60 <= int(stop.group(1)) // 60


def _earlier(tmp_path: Path, rows: list[int], **changes: object) -> Path:
    """An earlier run's artifact as downloaded: a report with a score for FULL_LIST's tasks ``rows``."""
    tasks = FULL_LIST["tasks"]
    canonical = json.dumps(tasks, sort_keys=True).encode("utf-8")
    report = {"benchmark": "osworld-verified-full", "model": "", "model_id": "gemini-3.5-flash-lite", "done_check": False,
              "max_steps": 50, "task_timeout": 1500.0, "task_list_sha256": hashlib.sha256(canonical).hexdigest(),
              "osworld_commit": FULL_LIST["osworld_commit"], "password_line": True, "git_sha": "a" * 40, "summary": {},
              "results": [{"id": tasks[i]["id"], "status": "passed", "passed": True, "failure_cause": None,
                           "note": "n" * 300} for i in rows], **changes}
    bench = tmp_path / "artifact" / ".var" / "bench"
    (bench / "osworld-runs").mkdir(parents=True)
    (bench / "osworld-runs" / "osworld-not-a-report.json").write_text("{}", encoding="utf-8")
    (bench / "osworld-20261225T000000.json").write_text(json.dumps(report), encoding="utf-8")
    return tmp_path / "artifact"


def _fetch(tmp_path: Path, artifact: Path | None, **run: object) -> tuple[subprocess.CompletedProcess[str], str]:
    """The download step of ``earlier`` with a fake ``gh``: ``run`` overrides what the API says of run 7."""
    said = {"path": f".github/workflows/{FULL}", "head_branch": "main", "head_repository": {"full_name": "o/r"}, **run}
    (tmp_path / "run.json").write_text(json.dumps(said), encoding="utf-8")
    download = f'cp -r "{artifact}/." "${{@: -1}}"' if artifact else "exit 1"
    _script(tmp_path / "bin", "gh", f'if [ "$1" = api ]; then case "${{@: -1}}" in '
                                    f'repos/o/r/actions/runs/7) cat "{tmp_path}/run.json";; '
                                    f'"repos/o/r/actions/runs/7/jobs?"*) cat "{tmp_path}/jobs.json";; '
                                    f'"repos/o/r/actions/runs/7/artifacts?"*) cat "{tmp_path}/artifacts.json";; '
                                    f'*) exit 1;; esac; else mkdir -p "${{@: -1}}"; {download}; fi')
    for listing, empty in (("jobs.json", {"jobs": []}), ("artifacts.json", {"artifacts": []})):
        if not (tmp_path / listing).exists():
            (tmp_path / listing).write_text(json.dumps(empty), encoding="utf-8")
    output = tmp_path / "output"
    done = _bash(_full_step("earlier", "Get the reports of the earlier runs"), RESUME=" 7 ", DEFAULT_BRANCH="main",
                 GITHUB_REPOSITORY="o/r", GITHUB_OUTPUT=str(output), RUNNER_TEMP=str(tmp_path / "temp"),
                 PATH=f"{tmp_path / 'bin'}:/usr/bin:/bin")
    data = output.read_text(encoding="utf-8").removeprefix("data=").strip() if output.exists() else ""
    return done, data


@pytest.mark.parametrize("wrong", [
    {"path": ".github/workflows/osworld-bench.yml"}, {"head_branch": "a-branch"},
    {"head_repository": {"full_name": "fork/r"}},
])
def test_a_resume_id_that_is_not_an_earlier_run_of_mains_workflow_is_refused(tmp_path: Path,
                                                                             wrong: dict) -> None:
    done, data = _fetch(tmp_path, _earlier(tmp_path, [0]), **wrong)
    assert done.returncode != 0 and "::error::Run 7 is not a run" in done.stdout and not data


def test_a_missing_or_empty_artifact_of_an_earlier_run_is_an_error(tmp_path: Path) -> None:
    done, data = _fetch(tmp_path, None)
    assert done.returncode != 0 and "::error::Run 7 has no osworld-report-full artifact" in done.stdout and not data
    (tmp_path / "empty").mkdir()
    done, data = _fetch(tmp_path, tmp_path / "empty")
    assert done.returncode != 0 and "holds no report" in done.stdout and not data


def _unpack(data: str, temp: Path) -> subprocess.CompletedProcess[str]:
    return _bash(_full_step("check", "Unpack the earlier reports"), RESUME_REPORTS=data, RUNNER_TEMP=str(temp))


def _left(tmp_path: Path, data: str) -> subprocess.CompletedProcess[str]:
    """The check job on its own machine: unpack what ``earlier`` passed on, then list what is left."""
    unpacked = _unpack(data, tmp_path / "check")
    assert unpacked.returncode == 0, unpacked.stdout + unpacked.stderr
    return _bash(_full_step("check", "Check there is a task of this part left to run"), **FULL_GOOD,
                 RUNNER_TEMP=str(tmp_path / "check"))


@pytest.mark.parametrize("attempt, refused", [("1", False), ("2", True), ("11", True)])
def test_running_all_jobs_again_is_refused_before_anything_else(attempt: str, refused: bool) -> None:
    jobs = _wf(FULL)["jobs"]
    first = jobs["earlier"]["steps"][0]
    done = _bash(first["run"], GITHUB_RUN_ATTEMPT=attempt, GITHUB_RUN_ID="4711")
    assert (done.returncode != 0) is refused, done.stdout + done.stderr
    if refused:
        assert "::error::" in done.stdout and "start a new run" in done.stdout
        assert "4711" in done.stdout and "resume_run_ids" in done.stdout
    # A failed ``earlier`` stops every later job: none of these conditions can hold without its success.
    assert jobs["check"]["needs"] == "earlier" and "if" not in jobs["check"]


def test_no_rerun_can_start_the_vm_or_pay_again() -> None:
    jobs = _wf(FULL)["jobs"]
    # "Re-run job" and "Re-run failed jobs" do not run ``earlier`` again, so each job that spends refuses by itself.
    # No status function here, so success() of check still holds.
    assert jobs["start-vm"]["needs"] == "check"
    assert jobs["start-vm"]["if"] == "github.run_attempt == 1 && inputs.machines == '1'"
    assert jobs["split"]["needs"] == ["check", "osworld-source"] and jobs["split"]["if"] == (
        "inputs.machines != '1' && inputs.dry_run != 'true' && github.run_attempt == 1")
    # KAN-471: bench no longer needs start-vm, so it skips a split run by itself.
    assert jobs["bench"]["needs"] == "check" and jobs["bench"]["if"] == (
        "${{ inputs.machines == '1' && inputs.dry_run != 'true' && github.run_attempt == 1 }}")
    # Every job that waits for an Approve or calls the shared start is one of these three.
    assert [j for j, spec in jobs.items() if "environment" in spec or START in str(spec.get("uses"))] == [
        "start-vm", "bench", "split"]
    assert jobs["stop-vm"]["if"] == (
        "${{ always() && (needs.start-vm.result != 'skipped' || github.run_attempt > 1) }}")


def _run_at(tmp_path: Path, uptime: str | None, max_minutes: str = "840") -> tuple[subprocess.CompletedProcess[str], str]:
    """The run step on a VM that has been up ``uptime`` seconds: its result and the --max-minutes Operon was given."""
    home, work, up, args = tmp_path / "home", tmp_path / "work", tmp_path / "uptime", tmp_path / "args"
    _script(home / "osw-venv" / "bin", "python", f'printf "%s\\n" "$@" > "{args}"')
    work.mkdir(exist_ok=True)
    if uptime is not None:
        up.write_text(f"{uptime} 12.34\n", encoding="utf-8")
    env = {**FULL_GOOD, "MAX_MINUTES": max_minutes, "RESUME": "", "HOME": str(home), "RUNNER_TEMP": str(tmp_path),
           "UPTIME_FILE": str(up), "PATH": "/usr/bin:/bin"}
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    done = subprocess.run(["bash", "-e", "-c", _full_step("bench", "Run the tasks")], env=env, cwd=work,
                          capture_output=True, text=True, timeout=60, check=False)
    if not args.exists():
        return done, ""
    said = args.read_text(encoding="utf-8").splitlines()
    return done, said[said.index("--max-minutes") + 1]


@pytest.mark.parametrize("uptime, asked, given", [
    ("600.50", "840", "840"), ("5400.00", "840", "840"),  # 90 minutes up: all 840 still fit
    ("5401.00", "840", "839"), ("36000.00", "840", "330"), ("36000.00", "0200", "200"), ("53100.99", "870", "45"),
])
def test_a_late_start_of_the_vm_job_lowers_the_time_limit(tmp_path: Path, uptime: str, asked: str, given: str) -> None:
    done, said = _run_at(tmp_path, uptime, asked)
    assert done.returncode == 0 and said == given, done.stdout + done.stderr
    assert ("::notice::" in done.stdout) is (int(given) < int(asked))


@pytest.mark.parametrize("uptime", ["53161.00", "61200.00", "90000.00", "soon", None])
def test_too_little_time_left_runs_no_task(tmp_path: Path, uptime: str | None) -> None:
    done, said = _run_at(tmp_path, uptime)
    assert done.returncode != 0 and not said and not (tmp_path / "work" / "docker_vm_data").is_symlink()
    if uptime not in (None, "soon"):
        assert "::error::" in done.stdout and "Start a new run" in done.stdout


def test_the_minutes_the_run_step_allows_are_the_vms_own_limit() -> None:
    seconds = re.search(r"max_run_duration\s*\{[^}]*seconds\s*=\s*(\d+)",
                        (ROOT / "infra" / "gcp" / "main.tf").read_text(encoding="utf-8"))
    assert seconds
    run = _full_step("bench", "Run the tasks")
    assert f"left=$(( {int(seconds.group(1)) // 60} - 90 - " in run
    # Without an override it reads the machine's own uptime, and no step sets one.
    assert '"${UPTIME_FILE:-/proc/uptime}"' in run
    assert not re.search(r"^\s*UPTIME_FILE:", (WORKFLOWS / FULL).read_text(encoding="utf-8"), re.M)


@pytest.mark.parametrize("model, ran, gemini, refused", [
    ("", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite", False), ("", "gemini-3.5-flash-lite", "gemini-3.8-flash", True),
    ("", "gemini-3.6-flash", "gemini-3.5-flash", False), ("", "gemini-3.6-flash", "gemini-3.5-flash-lite", True),  # a pass begun on the old default
    ("claude-sonnet-5-5", "", "gemini-3.5-flash-lite", False),  # not a Gemini run: its report has no model id
])
def test_resuming_with_another_gemini_model_stops_the_check(tmp_path: Path, model: str, ran: str, gemini: str,
                                                            refused: bool) -> None:
    earlier = _earlier(tmp_path, [0], **({"model": model, "model_id": None} if model else {"model_id": ran}))
    done, data = _fetch(tmp_path, earlier)
    assert done.returncode == 0, done.stdout + done.stderr
    assert _unpack(data, tmp_path / "check").returncode == 0
    left = _bash(_full_step("check", "Check there is a task of this part left to run"),
                 **{**FULL_GOOD, "MODEL": model, "OSWORLD_GEMINI_MODEL": gemini}, RUNNER_TEMP=str(tmp_path / "check"))
    assert (left.returncode != 0) is refused, left.stdout + left.stderr
    if refused:
        assert f"model_id is '{ran}', not '{gemini}'" in left.stderr


def test_the_job_that_downloads_earlier_reports_runs_no_repo_code() -> None:
    wf = _wf(FULL)
    jobs = wf["jobs"]
    earlier = jobs["earlier"]
    # Always runs: a skipped ancestor would make start-vm skip through its implicit success().
    assert "if" not in earlier and "needs" not in earlier
    assert earlier["runs-on"] == "ubuntu-latest" and earlier["timeout-minutes"] == 10
    assert earlier["permissions"] == {"actions": "read"}
    assert "environment" not in earlier and "secrets." not in json.dumps(earlier) and "env" not in earlier
    rerun, step = earlier["steps"]
    assert "uses" not in rerun and "uses" not in step and "uses" not in earlier  # no checkout, no action
    assert "if" not in rerun
    assert step["if"] == "inputs.resume_run_ids != ''"
    assert "${{" not in step["run"] and not re.search(r"\b(python3?|node|pip|npm|make)\b|\.sh\b|scripts/|evals[./]",
                                                     step["run"])
    assert earlier["outputs"] == {"resume": "${{ steps.resume.outputs.data }}"}
    # No other job downloads an earlier run's artifact, so none both downloads one and runs the repository's code.
    for job_id, job in jobs.items():
        if job_id != "earlier":
            text = json.dumps(job.get("steps", []))
            assert "gh run download" not in text, job_id
            # split takes this run's own copy of OSWorld's code (KAN-679): by name, with no run id or token.
            assert ("download-artifact" in text) is (job_id in ("join", "split")), job_id
    # KAN-579: join reads this run's own parts only (no run id, no token, so it cannot reach another run), holds no
    # secret, and keeps them outside the checkout.
    join = jobs["join"]
    (download,) = [s for s in join["steps"] if "download-artifact" in str(s.get("uses", ""))]
    assert download["with"] == {"pattern": "osworld-report-full-part-*", "path": "${{ runner.temp }}/parts"}
    assert "environment" not in join and "secrets." not in json.dumps(join)
    assert join["permissions"] == {"contents": "read"}
    unpack = _step(jobs["check"]["steps"], "Unpack the earlier reports")
    assert unpack["if"] == "inputs.resume_run_ids != ''"
    assert unpack["env"] == {"RESUME_REPORTS": "${{ needs.earlier.outputs.resume }}"}


@pytest.mark.parametrize("odd", ["12a", "1;id", "  ", "1\n2", "$(id)", "*"])
def test_odd_resume_ids_are_refused_before_they_are_used(tmp_path: Path, odd: str) -> None:
    _script(tmp_path / "bin", "gh", f'touch "{tmp_path}/called"; exit 1')
    done = _bash(_full_step("earlier", "Get the reports of the earlier runs"), RESUME=odd, DEFAULT_BRANCH="main",
                 GITHUB_REPOSITORY="o/r", GITHUB_OUTPUT=str(tmp_path / "output"), RUNNER_TEMP=str(tmp_path / "temp"),
                 PATH=f"{tmp_path / 'bin'}:/usr/bin:/bin")
    assert done.returncode != 0 and "::error::resume_run_ids" in done.stdout, done.stdout + done.stderr
    assert not (tmp_path / "called").exists() and not (tmp_path / "output").exists()


def test_the_passed_on_files_are_not_named_by_the_artifact(tmp_path: Path) -> None:
    artifact = _earlier(tmp_path, [0])
    bench = artifact / ".var" / "bench"
    (bench / "osworld-$(id) x.json").write_text((bench / "osworld-20261225T000000.json").read_text(encoding="utf-8"),
                                                encoding="utf-8")
    done, data = _fetch(tmp_path, artifact)
    assert done.returncode == 0, done.stdout + done.stderr
    assert _unpack(data, tmp_path / "vm").returncode == 0
    assert sorted(p.name for p in (tmp_path / "vm" / "resume").iterdir()) == ["7-1.json", "7-2.json"]


def test_no_workflow_step_zips_to_a_pipe_with_tar_itself() -> None:
    # The tar on macOS pads what it zips itself to a pipe, so a step's size limit would mean something else there.
    # CI runs no tests on macOS, so this reads the workflow files instead of running the steps.
    def zips(line: str) -> bool:
        for command in re.findall(r"\btar\s([^|;&)\n]*)", line):
            words = command.split()
            flags = "".join(w.lstrip("-") for n, w in enumerate(words)
                            if re.fullmatch(r"-[A-Za-z]+", w) or (n == 0 and re.fullmatch(r"[a-zA-Z]+", w)))
            packs, zipped = "c" in flags or "--create" in words, "z" in flags or {"--gzip", "--gunzip"} & set(words)
            if packs and zipped and ("-" in words or not ("f" in flags or "--file" in command)):
                return True
        return False

    for bad in ('tar -C "$out" -czf - . | base64 -w0', "tar czf - . | cat", "tar --gzip -cf - .", "tar -c -z -f - .", "tar -cz ."):
        assert zips(bad), bad
    for good in ('tar -C "$out" -cf - . | gzip', "base64 -d | tar -xzf - -C x", "tar -czf report.tgz ."):
        assert not zips(good), good
    found = [path.name for path in sorted((ROOT / ".github" / "workflows").glob("*.yml"))
             if any(zips(line) for line in path.read_text(encoding="utf-8").splitlines())]
    assert found == []


def test_earlier_reports_pass_from_the_check_to_the_run_step(tmp_path: Path) -> None:
    # Part 1 of 24 is every 24th task of the list, from the first.
    done, data = _fetch(tmp_path, _earlier(tmp_path, [0, 24]))
    assert done.returncode == 0 and data and len(data) < 2000, done.stdout + done.stderr
    assert _left(tmp_path, data).returncode == 0

    vm = tmp_path / "vm"
    put = _bash(_full_step("bench", "Put the earlier reports back"), RESUME_REPORTS=data, RUNNER_TEMP=str(vm))
    assert put.returncode == 0, put.stdout + put.stderr
    (report,) = (vm / "resume").glob("*.json")
    assert report.name == "7-1.json"

    # The run step's command, up to Operon: the real module lists what the passed-on report leaves.
    home = tmp_path / "home"
    _script(home / "osw-venv" / "bin", "python", f'printf "%s\\n" "$@" > "{tmp_path}/args"')
    work = tmp_path / "work"
    work.mkdir()
    step = _full_step("bench", "Run the tasks")
    (tmp_path / "uptime").write_text("60.00 1.00\n", encoding="utf-8")
    env = {**FULL_GOOD, "RESUME": "7", "HOME": str(home), "RUNNER_TEMP": str(vm), "PATH": "/usr/bin:/bin",
           "UPTIME_FILE": str(tmp_path / "uptime")}
    ran = subprocess.run(["bash", "-e", "-c", step], env=env, cwd=work, capture_output=True, text=True, timeout=60,
                         check=False)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    args = (tmp_path / "args").read_text(encoding="utf-8").splitlines()
    assert args[:3] == ["-m", "evals.osworld_full", "run"] and args[args.index("--resume") + 1] == str(report)
    assert args[args.index("--osworld-repo") + 1] == f"{home}/OSWorld-full" and "--videos" not in args
    listed = subprocess.run([sys.executable, "-m", "evals.osworld_full", "run", "--list", "--part", "1/24",
                             "--resume", str(report)], cwd=ROOT, capture_output=True, text=True, timeout=60, check=True)
    assert [line.split()[1] for line in listed.stdout.splitlines()] == [
        FULL_LIST["tasks"][i]["id"] for i in range(48, 360, 24)]

    # The reports gone, the run step runs nothing rather than paying for their tasks again.
    report.unlink()
    (tmp_path / "args").unlink()
    ran = subprocess.run(["bash", "-e", "-c", step], env=env, cwd=work, capture_output=True, text=True, timeout=60,
                         check=False)
    assert ran.returncode != 0 and not (tmp_path / "args").exists()


def test_a_part_with_nothing_left_stops_the_check(tmp_path: Path) -> None:
    done, data = _fetch(tmp_path, _earlier(tmp_path, list(range(0, 360, 24))))
    assert done.returncode == 0, done.stdout + done.stderr
    left = _left(tmp_path, data)
    assert left.returncode != 0 and "::error::Every task of part 1/24" in left.stdout


@pytest.mark.parametrize("change", [{"max_steps": 100}, {"benchmark": "osworld-verified-subset"},
                                    {"osworld_commit": "d" * 40}])
def test_a_report_of_another_kind_of_run_stops_the_check(tmp_path: Path, change: dict) -> None:
    done, data = _fetch(tmp_path, _earlier(tmp_path, [0], **change))
    assert done.returncode == 0, done.stdout + done.stderr
    left = _left(tmp_path, data)
    assert left.returncode != 0 and next(iter(change)) in left.stderr, left.stdout + left.stderr


def test_the_passed_on_rows_are_judged_as_the_full_report_is(tmp_path: Path) -> None:
    # A dead browser and an unusable reply are both saved as perception_failed; only the error tells them apart.
    rows = [{"id": FULL_LIST["tasks"][i]["id"], "status": "failed", "passed": False, "score": score,
             "failure_cause": "perception_failed", "judged_cause": judged, "error": error}
            for i, score, judged, error in (
                (0, 0.0, "run_crashed", "TargetClosedError: page closed"),
                (24, 0.0, "perception_failed", "ValueError: no action"),
                (48, 0.5, "run_crashed", "TargetClosedError: page closed"))]
    done, data = _fetch(tmp_path, _earlier(tmp_path, [], results=rows))
    assert done.returncode == 0, done.stdout + done.stderr
    left = _left(tmp_path, data)
    assert left.returncode == 0, left.stdout + left.stderr
    (report,) = (tmp_path / "check" / "resume").glob("*.json")
    passed_on = json.loads(report.read_text(encoding="utf-8"))["results"]
    assert not any("error" in row for row in passed_on)
    assert [osworld_full.is_score(r) for r in passed_on] == [osworld_full.is_score(r) for r in rows] == [False, True, True]


def test_four_reports_of_90_tasks_with_long_errors_fit_the_job_output(tmp_path: Path) -> None:
    rng = random.Random(524)
    artifact = _earlier(tmp_path, [])
    bench = artifact / ".var" / "bench"
    report = json.loads((bench / "osworld-20261225T000000.json").read_text(encoding="utf-8"))
    for part in range(4):
        rows = [{"id": task["id"], "status": "failed", "passed": False, "score": 0.0, "failure_cause": "api_error",
                 "judged_cause": "api_error", "error": "".join(rng.choices(string.printable[:94], k=300)),
                 "note": "n" * 300, "run_id": f"{rng.getrandbits(32):08x}"} for task in FULL_LIST["tasks"][part::4]]
        assert len(rows) == 90
        (bench / f"osworld-2026122{part}T000000.json").write_text(json.dumps({**report, "results": rows}),
                                                                  encoding="utf-8")
    (bench / "osworld-20261225T000000.json").unlink()
    done, data = _fetch(tmp_path, artifact)
    assert done.returncode == 0 and 0 < len(data) < 100_000, done.stdout + done.stderr


def test_only_the_report_artifact_reaches_the_dashboard() -> None:
    names = [s["with"]["name"] for job in _wf(FULL)["jobs"].values() for s in job.get("steps", [])
             if str(s.get("uses", "")).startswith("actions/upload-artifact@")]
    assert names.pop(1) == "osworld-source"  # OSWorld's code for the parts (KAN-679), no report
    assert names == ["osworld-report-full", "osworld-report-full-part-${{ matrix.k }}", "osworld-full-joined"]
    assert dashboard.ARTIFACT_GIVES[names[0]] == "osworldfull" and names[1].startswith(names[0])
    # The joined file must not be downloaded for the dashboard: the parts carry the cost.
    assert not names[2].startswith("osworld-report")
    listened = _wf("dashboard-data.yml")[True]["workflow_run"]["workflows"]
    assert NAMES[FULL] in listened


@pytest.mark.skipif(os.name == "nt", reason="needs a Linux bash and git")
def test_the_full_lists_setup_pins_its_own_checkout_and_repairs_it(tmp_path: Path) -> None:
    home, upstream, repo, scripts = (tmp_path / n for n in ("home", "upstream", "repo", "vm/osworld-vm"))
    home.mkdir()
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1", "FETCH_WAITS": "0 0"}

    def run(*cmd: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60, check=check)

    run("git", "init", "-q", str(upstream))
    commits = []
    for text in ("pinned", "newer"):
        (upstream / "requirements.txt").write_text(text, encoding="utf-8")
        run("git", "-C", str(upstream), "add", "-A")
        run("git", "-C", str(upstream), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", text)
        commits.append(run("git", "-C", str(upstream), "rev-parse", "HEAD").stdout.strip())
    run("git", "config", "--global", f"url.{upstream}.insteadOf", "https://github.com/xlang-ai/OSWorld")
    (repo / "evals").mkdir(parents=True)
    listed = repo / "evals" / "osworld_full.json"
    listed.write_text(json.dumps({"osworld_commit": commits[0]}), encoding="utf-8")
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "osworld-vm" / "setup-full.sh", scripts)
    shutil.copy(ROOT / "scripts" / "fetch-commit.sh", scripts.parent)
    _script(scripts, "setup.sh", f'echo "setup $1" >> "{tmp_path}/calls"')
    _script(home / "osw-venv" / "bin", "uv", f'echo "uv $*" >> "{tmp_path}/calls"')
    loads = home / "osw-venv" / "bin" / "python"
    _script(loads.parent, loads.name, f'echo "load $PYTHONPATH $(( $(ls -A | wc -l) )) $*" >> "{tmp_path}/calls"')
    (home / "OSWorld").mkdir()
    full = home / "OSWorld-full"
    setup = ("bash", str(scripts / "setup-full.sh"), str(repo))

    run(*setup)
    assert (full / "requirements.txt").read_text(encoding="utf-8") == "pinned"
    calls = (tmp_path / "calls").read_text(encoding="utf-8").splitlines()
    assert calls[0] == f"setup {repo}" and calls[1].endswith(f"-r {full}/requirements.txt")
    # Loaded after the install, from this checkout, in an empty folder and writing no bytecode.
    assert calls[2].startswith(f"load {full} 0 -B -c import desktop_env.desktop_env, ")
    _script(loads.parent, loads.name, "exit 1")
    broken = run(*setup, check=False)
    assert broken.returncode != 0 and "::error::" in broken.stderr
    _script(loads.parent, loads.name, "exit 0")
    # Already at the pinned commit: nothing is fetched (GitHub being down would not stop it), and edits are undone.
    run("git", "config", "--global", "--unset", f"url.{upstream}.insteadOf")
    run("git", "config", "--global", f"url.{tmp_path / 'gone'}.insteadOf", "https://github.com/xlang-ai/OSWorld")
    (full / "requirements.txt").write_text("changed", encoding="utf-8")
    run(*setup)
    assert (full / "requirements.txt").read_text(encoding="utf-8") == "pinned"
    run("git", "config", "--global", "--unset", f"url.{tmp_path / 'gone'}.insteadOf")
    run("git", "config", "--global", f"url.{upstream}.insteadOf", "https://github.com/xlang-ai/OSWorld")
    run("git", "-C", str(full), "fetch", "-q", str(upstream), commits[1])
    run("git", "-C", str(full), "checkout", "-q", commits[1])
    (full / "requirements.txt").write_text("changed", encoding="utf-8")
    (full / "extra.py").write_text("x", encoding="utf-8")
    run(*setup)
    assert run("git", "-C", str(full), "rev-parse", "HEAD").stdout.strip() == commits[0]
    assert (full / "requirements.txt").read_text(encoding="utf-8") == "pinned" and not (full / "extra.py").exists()
    assert not any((home / "OSWorld").iterdir())

    listed.write_text(json.dumps({"osworld_commit": "d" * 40}), encoding="utf-8")
    failed = run(*setup, check=False)
    assert failed.returncode != 0 and failed.stderr


# KAN-579: the full list split across several free hosted machines.
def _part_jobs(tmp_path: Path, *ran: str) -> None:
    """What GitHub says of run 7's jobs: one split part per entry, with its "Run the tasks" step's conclusion, or
    "lost" (no steps, a runner was given) or "rejected" (never got a runner)."""
    jobs = [{"name": "Get the reports of earlier runs (free)", "run_attempt": 1, "steps": []}]
    for k, how in enumerate(ran, 1):
        lost = how in ("lost", "rejected")
        jobs.append({"name": f"Run a split part of the OSWorld full list ({k}, {k}/4, 1, 0.50)", "run_attempt": 1,
                     "runner_name": "GitHub Actions 2" if how != "rejected" else "",
                     "steps": [] if lost else [{"name": "Run the tasks", "conclusion": how}]})
    (tmp_path / "jobs.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")


def _part_artifacts(tmp_path: Path, count: int, expired: bool = False) -> None:
    (tmp_path / "artifacts.json").write_text(json.dumps({"artifacts": [
        {"name": f"osworld-report-full-part-{k}", "expired": expired} for k in range(1, count + 1)]}), encoding="utf-8")


@pytest.mark.parametrize("ran, kept, expired, ok", [
    (("success", "failure"), 2, False, True),
    (("success", "skipped"), 1, False, True),  # a part whose setup failed ran no task and owes no report
    (("success", "rejected"), 1, False, True),
    (("success", "failure"), 1, False, False),
    (("success", "cancelled"), 1, False, False),
    (("success", "lost"), 1, False, False),
    (("success",), 1, True, False),
])
def test_a_split_part_that_ran_tasks_without_a_report_stops_the_run(tmp_path: Path, ran: tuple, kept: int,
                                                                    expired: bool, ok: bool) -> None:
    _part_jobs(tmp_path, *ran)
    _part_artifacts(tmp_path, kept, expired)
    done, data = _fetch(tmp_path, _earlier(tmp_path, [0]))
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    assert bool(data) is ok
    if not ok:
        assert "::error::Run 7" in done.stdout and "paid for again" in done.stdout


def test_earlier_takes_the_reports_of_every_part(tmp_path: Path) -> None:
    for name, row in (("osworld-report-full-part-1", 0), ("osworld-report-full-part-2", 1)):
        _earlier(tmp_path / name, [row])
        shutil.copytree(tmp_path / name / "artifact", tmp_path / "all" / name)
    _part_jobs(tmp_path, "success", "success")
    _part_artifacts(tmp_path, 2)
    done, data = _fetch(tmp_path, tmp_path / "all")
    assert done.returncode == 0, done.stdout + done.stderr
    assert _unpack(data, tmp_path / "vm").returncode == 0
    ids = {r["id"] for p in (tmp_path / "vm" / "resume").iterdir()
           for r in json.loads(p.read_text(encoding="utf-8"))["results"]}
    assert ids == {FULL_LIST["tasks"][0]["id"], FULL_LIST["tasks"][1]["id"]}
    assert "--pattern 'osworld-report-full*'" in _full_step("earlier", "Get the reports of the earlier runs")


@pytest.mark.parametrize("odd", [{"MACHINES": "3"}, {"MACHINES": ""}, {"MACHINES": "16"},
                                 {"MACHINES": "4", "PART": "2/4"}])
def test_odd_machine_settings_are_refused_by_the_free_check(odd: dict[str, str]) -> None:
    done = _bash(_full_step("check", "Check the inputs"), **{**FULL_GOOD, "PART": "1/4", **odd})
    assert done.returncode != 0 and "::error::" in done.stdout, (odd, done.stdout, done.stderr)


def _plan(tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess[str], str]:
    out = tmp_path / "plan-output"
    done = _bash(_full_step("check", "Plan the parts"), **{**FULL_GOOD, "PART": "1/4", "MACHINES": "4", **env},
                 RUNNER_TEMP=str(tmp_path / "check"), GITHUB_OUTPUT=str(out))
    return done, out.read_text(encoding="utf-8").removeprefix("matrix=").strip() if out.exists() else ""


def test_the_free_check_plans_the_parts(tmp_path: Path) -> None:
    check = _wf(FULL)["jobs"]["check"]["steps"]
    assert _step(check, "Plan the parts")["if"] == "inputs.machines != '1'"
    assert _step(check, "Check there is a task of this part left to run")["if"] == "inputs.machines == '1'"
    done, matrix = _plan(tmp_path, LIMIT="6")
    assert done.returncode == 0, done.stdout + done.stderr
    parts = json.loads(matrix)["include"]
    assert [(p["k"], p["part"], p["limit"]) for p in parts] == [(1, "1/4", 2), (2, "2/4", 2), (3, "3/4", 1), (4, "4/4", 1)]
    assert sum(float(p["max_cost_usd"]) for p in parts) <= 2
    failed, matrix = _plan(tmp_path / "bad", LIMIT="6", MAX_COST="0.01")
    assert failed.returncode != 0 and not matrix


def test_the_split_job_runs_on_free_machines_and_only_its_run_step_holds_keys() -> None:
    jobs = _wf(FULL)["jobs"]
    split, bench = jobs["split"], jobs["bench"]
    assert split["runs-on"] == "ubuntu-latest" and split["environment"] == "paid-runs"
    assert split["permissions"] == {"contents": "read"} and split["timeout-minutes"] == 360
    assert split["strategy"] == {"fail-fast": False, "matrix": "${{ fromJSON(needs.check.outputs.matrix) }}"}
    assert split["name"] == "Run a split part of the OSWorld full list"
    # A chosen list runs with machines 1 only (KAN-698), so only TASKS may be missing here.
    assert {**split["env"], "TASKS": "${{ inputs.tasks }}"} == {
        **bench["env"], "PART": "${{ matrix.part }}", "LIMIT": "${{ matrix.limit }}",
        "MAX_COST": "${{ matrix.max_cost_usd }}"}
    assert split["steps"][0] == bench["steps"][0]
    run = _step(split["steps"], "Run the tasks")
    assert run["env"] == _step(bench["steps"], "Run the tasks")["env"] and run["id"] == "tasks"
    assert "secrets." not in json.dumps([s for s in split["steps"] if s is not run])
    assert all("${{" not in s.get("run", "") for job in (split, jobs["join"]) for s in job["steps"])
    names = [s.get("name") for s in split["steps"]]
    assert names.index("Set up the runner") < names.index("Set up OSWorld and Operon") < names.index("Run the tasks")
    assert _step(split["steps"], "Set up the runner")["run"] == "scripts/osworld-vm/setup-runner.sh"
    assert _step(split["steps"], "Set up OSWorld and Operon")["run"] == (
        'scripts/osworld-vm/setup-full.sh "$GITHUB_WORKSPACE"')
    upload = _step(split["steps"], "Upload the report")
    # No artifact from a part that ran nothing: `earlier` counts them.
    assert upload["if"] == "always() && steps.tasks.conclusion != 'skipped'"
    assert upload["with"]["retention-days"] == 90


@pytest.mark.parametrize("asked, given", [("840", "290"), ("290", "290"), ("100", "100")])
def test_a_split_parts_time_limit_fits_a_hosted_job(tmp_path: Path, asked: str, given: str) -> None:
    home, work, args = tmp_path / "home", tmp_path / "work", tmp_path / "args"
    _script(home / "osw-venv" / "bin", "python", f'printf "%s\\n" "$@" > "{args}"')
    work.mkdir()
    env = {**FULL_GOOD, "PART": "2/4", "LIMIT": "2", "MAX_COST": "0.50", "MAX_MINUTES": asked, "RESUME": "",
           "HOME": str(home), "RUNNER_TEMP": str(tmp_path), "PATH": "/usr/bin:/bin"}
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    done = subprocess.run(["bash", "-e", "-c", _full_step("split", "Run the tasks")], env=env, cwd=work,
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    said = args.read_text(encoding="utf-8").splitlines()
    for flag, value in (("--max-minutes", given), ("--part", "2/4"), ("--limit", "2"), ("--max-cost-usd", "0.50"),
                        ("--osworld-repo", f"{home}/OSWorld-full")):
        assert said[said.index(flag) + 1] == value, flag


def test_join_runs_after_a_failed_part_and_says_partial(tmp_path: Path) -> None:
    join = _wf(FULL)["jobs"]["join"]
    assert join["needs"] == ["check", "split"] and join["if"] == "always() && needs.split.result != 'skipped'"
    step = _step(join["steps"], "Join the parts")
    assert step["env"] == {"MATRIX": "${{ needs.check.outputs.matrix }}"}
    parts = tmp_path / "parts" / "osworld-report-full-part-1"
    parts.mkdir(parents=True)
    report = _earlier(tmp_path / "one", [0])
    shutil.copytree(report / ".var", parts / ".var")
    matrix = json.dumps({"include": [{"part": None}, {"part": "2/2"}]})
    work = tmp_path / "work"
    work.mkdir()
    if sys.platform == "win32" or not shutil.which("bash") or not shutil.which("jq"):
        pytest.skip("needs a Linux bash and jq")
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "RUNNER_TEMP": str(tmp_path), "MATRIX": matrix,
           "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}"}
    done = subprocess.run(["bash", "-e", "-c", step["run"]], env=env, cwd=work, capture_output=True, text=True,
                          timeout=60, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "PARTIAL: 1 of 360" in done.stdout and "::warning::PARTIAL: part 2/2 has no report" in done.stdout
    assert (work / "osworld-full-joined.json").is_file()
    shutil.rmtree(tmp_path / "parts")
    done = subprocess.run(["bash", "-e", "-c", step["run"]], env=env, cwd=work, capture_output=True, text=True,
                          timeout=60, check=False)
    assert done.returncode != 0 and "::error::" in done.stdout


USERS = [*ALL, SANITY]  # every workflow that starts the VM
CHECK_JOB = {**{f: "check" for f in ALL}, SANITY: "check-inputs"}
VM_JOBS = {**ALL, SANITY: ["run"]}


@pytest.mark.parametrize("file", USERS)
def test_one_click_approves_the_start_and_every_paid_job_on_the_vm(file: str) -> None:
    jobs, check = _wf(file)["jobs"], CHECK_JOB[file]
    # KAN-471: neither waits for the other, so both ask for paid-runs as soon as the free check passes.
    assert jobs["start-vm"]["needs"] == check
    assert _wf(START)["jobs"]["start-vm"]["environment"] == "paid-runs"
    for job_id in VM_JOBS[file]:
        assert jobs[job_id]["needs"] == check, job_id
        assert jobs[job_id]["environment"] == "paid-runs", job_id
        assert jobs[job_id]["runs-on"] == f"${{{{ needs.{check}.outputs.runner_label }}}}", job_id
    assert jobs["start-vm"]["with"]["runner_label"] == f"${{{{ needs.{check}.outputs.runner_label }}}}"
    assert jobs[check]["outputs"]["runner_label"] == "${{ steps.label.outputs.label }}"


@pytest.mark.parametrize("file", USERS)
def test_the_check_job_picks_a_label_the_shared_start_accepts(file: str, tmp_path: Path) -> None:
    step = next(s for s in _wf(file)["jobs"][CHECK_JOB[file]]["steps"] if s.get("id") == "label")
    assert "if" not in step
    labels = []
    for n in range(2):
        out = tmp_path / f"out{n}"
        done = _bash(step["run"], GITHUB_RUN_ID="4711", GITHUB_RUN_ATTEMPT="1", GITHUB_OUTPUT=str(out))
        assert done.returncode == 0, done.stderr
        labels.append(out.read_text(encoding="utf-8").strip().removeprefix("label="))
    assert labels[0] != labels[1]
    for label in labels:
        assert re.fullmatch(r"operon-osworld-4711-1-[0-9a-f]{12}", label)
        assert _bash(_label_check()["run"], RUNNER_LABEL=label).returncode == 0


def _label_check() -> dict:
    return _step(_wf(START)["jobs"]["start-vm"]["steps"], "Check the runner label")


@pytest.mark.parametrize("label", ["", "ubuntu-latest", "operon-osworld", "operon-osworld-1-1-abc",
                                   "operon-osworld-1-1-0123456789ab; true", "x-operon-osworld-1-1-0123456789ab"])
def test_a_wrong_runner_label_stops_before_the_vm_starts(label: str) -> None:
    done = _bash(_label_check()["run"], RUNNER_LABEL=label)
    assert done.returncode != 0 and "::error::" in done.stdout
    steps = _wf(START)["jobs"]["start-vm"]["steps"]
    assert steps.index(_label_check()) < next(i for i, s in enumerate(steps) if s.get("name") == "Start the VM")
    assert _label_check()["if"] == "inputs.dry_run != 'true'"
    assert _label_check()["env"] == {"RUNNER_LABEL": "${{ inputs.runner_label }}"}


def test_a_failed_or_cancelled_start_stops_the_vm() -> None:
    steps = _wf(START)["jobs"]["start-vm"]["steps"]
    last = steps[-1]
    # KAN-471: only after the Google sign-in (before it nothing was started), and never in a dry run.
    assert last["if"] == ("(failure() || cancelled()) && inputs.dry_run != 'true' && "
                          "steps.google.outcome == 'success'")
    assert last["run"] == 'gcloud compute instances stop "$VM_NAME" --zone "$GCP_ZONE" --project "$GCP_PROJECT"'
    signin = next(s for s in steps if s.get("id") == "google")
    assert signin["uses"].startswith("google-github-actions/auth@")


@pytest.mark.parametrize("file", USERS)
def test_a_failed_start_cancels_only_a_directly_started_run(file: str) -> None:
    job = _wf(file)["jobs"]["cancel-if-start-failed"]
    assert job["needs"] == [CHECK_JOB[file], "start-vm"]
    assert " ".join(job["if"].split()) == (
        "${{ !cancelled() && needs.start-vm.result != 'success' && needs.start-vm.result != 'skipped' && "
        f"inputs.dry_run != 'true' && contains(github.workflow_ref, '/{file}@') }}}}")
    assert job["runs-on"] == "ubuntu-latest" and job["permissions"] == {"actions": "write"}
    assert "environment" not in job and "secrets" not in json.dumps(job)
    step, = job["steps"]
    assert "uses" not in step and step["env"] == {"GH_TOKEN": "${{ github.token }}"}
    assert 'gh api -X POST "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/cancel"' in step["run"]
    assert "GITHUB_STEP_SUMMARY" in step["run"]


@pytest.mark.parametrize("file", [*USERS, START, STOP])
def test_no_other_job_may_write_actions(file: str) -> None:
    wf = _wf(file)
    assert "write" not in wf["permissions"].values()
    writers = [j for j, spec in wf["jobs"].items() if spec.get("permissions", {}).get("actions") == "write"]
    assert writers == (["cancel-if-start-failed"] if file in USERS else [])


@pytest.mark.parametrize(("caller", "job"), [("benchmark.yml", "batch-osworld"), ("gate-dryrun.yml", "real-osworld")])
def test_the_callers_of_osworld_bench_grant_what_its_cancel_job_asks_for(caller: str, job: str) -> None:
    # A called workflow that asks for more than its caller grants ends in startup_failure.
    assert _wf(caller)["jobs"][job]["permissions"] == {"contents": "write", "actions": "write", "id-token": "write"}


# KAN-698: a chosen list of tasks instead of a part.
CHOSEN_24 = ("6f81754e 358aa0a7 bb83cab4 68a25bd4 af23762e 8e116af7 347ef137 dd60633f 3b27600c 185f29bd 7ff48d5b "
             "d1acdb87 7aeae0e2 9656a811 b8adbc24 c82632a4 f5c13cdd 415ef462 82e3c869 4c26e3f3 12382c62 6a33f9b9 "
             "9d425400 3299584d")
CHOSEN_GOOD = {**FULL_GOOD, "PART": "1/4", "TASKS": CHOSEN_24}
LEFT_STEP = "Check there is a task of this part left to run"


def test_a_good_chosen_list_passes_the_free_check() -> None:
    done = _bash(_full_step("check", "Check the inputs"), **CHOSEN_GOOD)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("odd, said", [
    ({"TASKS": "6f81754e\n358aa0a7"}, "tasks must be task ids"), ({"TASKS": "6F81754E"}, "tasks must be task ids"),
    ({"TASKS": "6f81754e,358aa0a7"}, "tasks must be task ids"), ({"TASKS": "$(id)"}, "tasks must be task ids"),
    ({"TASKS": "::warning::x"}, "tasks must be task ids"), ({"PART": "2/4"}, "leave part at 1/4"),
    ({"PART": "1/1"}, "leave part at 1/4"), ({"MACHINES": "2"}, "machines"), ({"LIMIT": "5"}, "must be set to 0"),
    ({"LIMIT": "00"}, "must be set to 0"),
])
def test_a_bad_chosen_list_setting_is_refused_by_the_free_check(odd: dict[str, str], said: str) -> None:
    env = {**CHOSEN_GOOD, **odd}
    done = _bash(_full_step("check", "Check the inputs"), **env)
    assert done.returncode != 0 and "::error::" in done.stdout and said in done.stdout, (done.stdout, done.stderr)
    assert env["TASKS"] not in done.stdout


def _left_of_the_chosen(tmp_path: Path, tasks: str) -> subprocess.CompletedProcess[str]:
    return _bash(_full_step("check", LEFT_STEP), **{**CHOSEN_GOOD, "TASKS": tasks}, RUNNER_TEMP=str(tmp_path / "check"),
                 PATH=f"{Path(sys.executable).parent}:/usr/bin:/bin")


def test_the_free_check_prints_the_chosen_tasks_and_fails_on_a_bad_id(tmp_path: Path) -> None:
    done = _left_of_the_chosen(tmp_path, CHOSEN_24)
    assert done.returncode == 0, done.stdout + done.stderr
    lines = done.stdout.splitlines()
    assert lines[-1] == "24 of 24 chosen tasks to run" and len(lines) == 25
    assert {line.split()[1][:8] for line in lines[:-1]} == set(CHOSEN_24.split())
    bad = _left_of_the_chosen(tmp_path, f"{CHOSEN_24} 00000000")
    assert bad.returncode != 0 and "00000000 is not in the list" in bad.stderr


def test_a_chosen_lists_earlier_report_keeps_the_list_through_earlier(tmp_path: Path) -> None:
    ids = [t["id"] for t in osworld_full.choose_tasks(FULL_LIST["tasks"], CHOSEN_24)]
    rows = [i for i, t in enumerate(FULL_LIST["tasks"]) if t["id"] in ids[:4]]
    done, data = _fetch(tmp_path, _earlier(tmp_path, rows, chosen_tasks=ids))
    assert done.returncode == 0, done.stdout + done.stderr
    assert _unpack(data, tmp_path / "check").returncode == 0
    (saved,) = (tmp_path / "check" / "resume").iterdir()
    assert json.loads(saved.read_text(encoding="utf-8"))["chosen_tasks"] == ids
    left = _left_of_the_chosen(tmp_path, CHOSEN_24)
    assert left.returncode == 0, left.stdout + left.stderr
    assert left.stdout.splitlines()[-1] == "20 of 24 chosen tasks to run"


@pytest.mark.parametrize("tasks", [CHOSEN_24, ""])
def test_the_bench_step_passes_the_chosen_list_instead_of_the_part(tmp_path: Path, tasks: str) -> None:
    home, work, args, up = tmp_path / "home", tmp_path / "work", tmp_path / "args", tmp_path / "uptime"
    _script(home / "osw-venv" / "bin", "python", f'printf "%s\\n" "$@" > "{args}"')
    work.mkdir()
    up.write_text("600.0 1.0\n", encoding="utf-8")
    env = {**CHOSEN_GOOD, "TASKS": tasks, "RESUME": "", "HOME": str(home), "RUNNER_TEMP": str(tmp_path),
           "UPTIME_FILE": str(up), "PATH": "/usr/bin:/bin"}
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    done = subprocess.run(["bash", "-e", "-c", _full_step("bench", "Run the tasks")], env=env, cwd=work,
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    said = args.read_text(encoding="utf-8").splitlines()
    assert "--limit" not in said
    if tasks:
        assert f"--tasks={tasks}" in said and "--part" not in said
    else:
        assert said[said.index("--part") + 1] == "1/4" and not any(a.startswith("--tasks") for a in said)


@pytest.mark.parametrize("tasks, title", [(CHOSEN_24, "chosen tasks"), ("", "part 1/4")])
def test_the_summary_names_what_ran(tmp_path: Path, tasks: str, title: str) -> None:
    summary = tmp_path / "summary"
    done = _bash(_full_step("bench", "Summary"), PART="1/4", TASKS=tasks, GITHUB_STEP_SUMMARY=str(summary))
    assert done.returncode == 0, done.stdout + done.stderr
    assert summary.read_text(encoding="utf-8").startswith(f"### OSWorld full list, {title}\n")
