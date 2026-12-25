"""KAN-511: each benchmark on the VM has its own workflow, with the VM's start and stop shared.

Offline: the workflow files and infra/gcp are read as text, and single steps run in bash. Nothing calls GitHub,
Google Cloud or a model.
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
BENCHES = {"osworld-v2-bench.yml": ["osworld_v2"], "waa-bench.yml": ["waa_image", "waa"]}
START, STOP = "osworld-vm-start.yml", "osworld-vm-stop.yml"
OSWORLD = "osworld-bench.yml"
# Every benchmark workflow and its jobs on the VM. OSWorld's can also be called (batch cells, the gate's dry run).
ALL = {OSWORLD: ["bench"], **BENCHES}
# These workflows offer "gemini" where osworld-bench.yml offers "", and map it back to "" at every use.
MODEL = "inputs.model != 'gemini' && inputs.model || ''"
INPUTS = {
    "osworld-v2-bench.yml": {"limit", "only", "max_cost_usd", "max_task_cost_usd", "max_steps", "model",
                             "gemini_model", "done_check", "dry_run"},
    "waa-bench.yml": {"task", "limit", "only", "max_cost_usd", "max_steps", "model", "gemini_model", "done_check",
                      "dry_run"},
}
NAMES = {"osworld-v2-bench.yml": "Run OSWorld 2.0 test tasks (own VM)",
         "waa-bench.yml": "Run Windows Agent Arena test tasks (own VM)"}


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
    assert set(wf["jobs"]) == {"check", "start-vm", "stop-vm", *BENCHES[file]}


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
    assert set(wf["jobs"]) == {"check", "start-vm", "bench", "stop-vm", "publish-videos"}
    both = {"limit", "only", "max_cost_usd", "max_steps", "model", "gemini_model", "done_check", "hybrid", "running_plan", "planner",
            "dry_run"}
    dispatch = wf[True]["workflow_dispatch"]["inputs"]
    called = wf[True]["workflow_call"]
    assert set(dispatch) == both
    assert set(called["inputs"]) == both | {"artifact_suffix", "publish_videos"}
    assert set(called["secrets"]) == {"GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "RUNNER_ADMIN_TOKEN"}
    assert {k: dispatch[k]["default"] for k in ("limit", "only", "max_cost_usd", "max_steps", "done_check", "hybrid",
                                                "dry_run", "model")} == {
        "limit": "5", "only": "", "max_cost_usd": "2", "max_steps": "50", "done_check": "off", "hybrid": "off",
        "dry_run": "false", "model": ""}
    assert {k: called["inputs"][k]["default"] for k in ("limit", "max_cost_usd", "max_steps")} == {
        "limit": "25", "max_cost_usd": "3", "max_steps": "50"}
    text = (WORKFLOWS / OSWORLD).read_text(encoding="utf-8")
    for gone in ("HF_TOKEN", "inputs.benchmark", "max_task_cost_usd", "waa.sh", "evals.waa", "osworld_v2", "gcloud"):
        assert gone not in text, gone


def test_only_the_shared_start_and_stop_sign_in_to_google() -> None:
    signing_in = {p.name for p in WORKFLOWS.glob("*.y*ml") if "google-github-actions/auth@" in p.read_text(encoding="utf-8")}
    assert signing_in == {START, STOP}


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
    for file in ALL:
        assert _wf(file)["concurrency"] == {"group": "gcp-osworld-vm", "cancel-in-progress": False}, file
    # A group on a called workflow would wait on its own caller.
    for file in (START, STOP):
        wf = _wf(file)
        assert set(wf[True]) == {"workflow_call"}, file
        assert "concurrency" not in wf and all("concurrency" not in j for j in wf["jobs"].values()), file


@pytest.mark.parametrize("file", [*ALL, START, STOP])
def test_every_job_with_a_secret_or_on_the_vm_waits_in_paid_runs(file: str) -> None:
    for job_id, job in _wf(file)["jobs"].items():
        if "uses" in job:
            continue
        on_vm = "needs.start-vm.outputs.runner_label" in str(job["runs-on"])
        if on_vm or "secrets." in json.dumps(job):
            assert job.get("environment") == "paid-runs", job_id


@pytest.mark.parametrize("file", ALL)
def test_the_settings_are_checked_free_before_any_approve(file: str) -> None:
    jobs = _wf(file)["jobs"]
    check = jobs["check"]
    assert "environment" not in check and "secrets." not in json.dumps(check)
    assert check["permissions"] == {"contents": "read"} and check["timeout-minutes"] == 10
    assert check["runs-on"] == "ubuntu-latest" and "needs" not in check and "if" not in check
    checkout = check["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    assert jobs["start-vm"]["needs"] == "check" and "if" not in jobs["start-vm"]
    # A dry run runs the free checks too, and inputs reach bash only through env.
    assert all("dry_run" not in str(s.get("if", "")) for s in check["steps"])
    assert all("${{" not in s.get("run", "") for s in check["steps"])
    assert check["outputs"] == {"minutes": "${{ steps.minutes.outputs.minutes }}"}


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
    else:
        assert "needs_hf_token" not in start["with"]
        # build-image calls no model, so the model input is ignored there.
        assert start["with"]["model"] == f"${{{{ inputs.task == 'run' && {MODEL} }}}}"
    assert _wf(START)[True]["workflow_call"]["outputs"]["runner_label"]["value"] == "${{ jobs.start-vm.outputs.runner_label }}"


@pytest.mark.parametrize(("file", "job"), [(f, j) for f, jobs in ALL.items() for j in jobs])
def test_each_vm_job_waits_for_the_check_and_the_start_and_runs_main(file: str, job: str) -> None:
    spec = _wf(file)["jobs"][job]
    assert spec["needs"] == ["check", "start-vm"]
    assert spec["runs-on"] == "${{ needs.start-vm.outputs.runner_label }}"
    assert spec["environment"] == "paid-runs" and spec["permissions"] == {"contents": "read"}
    assert "!cancelled() && needs.start-vm.result == 'success' && inputs.dry_run != 'true'" in spec["if"]
    assert spec["timeout-minutes"].startswith("${{ fromJSON(needs.check.outputs.minutes || '")
    assert spec["steps"][0]["with"] == {"ref": "${{ github.event.repository.default_branch }}",
                                        "persist-credentials": False}
    assert not any(s.get("name") == "Check the inputs" for s in spec["steps"])  # the free check job gates it
    # Only OSWorld has the hybrid, running plan and planner switches and the batch cells' artifact names.
    assert ("RUNNING_PLAN" in json.dumps(spec)) is ("PLANNER" in json.dumps(spec)) is (file == OSWORLD)
    assert ("HYBRID" in json.dumps(spec)) is ("artifact_suffix" in json.dumps(spec)) is (file == OSWORLD)


@pytest.mark.parametrize("file", ALL)
def test_the_stop_is_shared_and_waits_for_every_job_on_the_vm(file: str) -> None:
    stop = _wf(file)["jobs"]["stop-vm"]
    assert stop["uses"] == f"./.github/workflows/{STOP}"
    assert stop["needs"] == ["start-vm", *ALL[file]]
    # always(): a failed or cancelled job on the VM still reaches the stop.
    # Also in a dry run: it proves that Google trusts the stop file, and an untrusted stop leaves the VM billing.
    assert stop["if"] == "${{ always() && needs.start-vm.result != 'skipped' }}"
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
    reached_by_a_dry_run = [s for s in steps if s.get("if") != "inputs.dry_run != 'true'"]
    assert [s.get("name") or "auth" for s in reached_by_a_dry_run] == [
        "Check the keys (and the runner token outside a dry run)", "auth", proof["name"], steps[-1]["name"]], names
    text = json.dumps(reached_by_a_dry_run)
    for word in ("instances start", "instances stop", "remove-metadata", "add-metadata", "jit-runner.sh"):
        assert word not in text, word
    summary = steps[-1]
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
            "OSWORLD_GEMINI_MODEL": "gemini-3.6-flash", "DONE_CHECK": "off"}


def _waa_check(**env: str) -> subprocess.CompletedProcess[str]:
    return _bash(_step(_wf("waa-bench.yml")["jobs"]["check"]["steps"], "Check the inputs")["run"], **{**WAA_GOOD, **env})


@pytest.mark.parametrize("odd", [
    {"TASK": "waa"}, {"TASK": ""}, {"LIMIT": "5x"}, {"LIMIT": "$(id)"}, {"MAX_STEPS": "1.5"}, {"MAX_COST": ""},
    {"MAX_COST": "1.2.3"}, {"MAX_COST": "."}, {"MAX_COST": "nan"}, {"MAX_COST": "-1"}, {"MAX_COST": "2; echo x"},
    {"ONLY": "a;rm"}, {"ONLY": "a b"}, {"DONE_CHECK": "maybe"}, {"MODEL": "claude-haiku-5-5"},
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
    expected.update({OSWORLD: {"HYBRID": "hybrid", "RUNNING_PLAN": "running_plan", "PLANNER": "planner"}, "osworld-v2-bench.yml": {"MAX_TASK_COST": "max_task_cost_usd"},
                     "waa-bench.yml": {"TASK": "task"}}[file])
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
    assert sorted(trusted) == sorted(signing_in) == [START, STOP]
    assert block.group(1).count("vickey-kapoor/") == len(trusted)  # nothing trusted on another ref
