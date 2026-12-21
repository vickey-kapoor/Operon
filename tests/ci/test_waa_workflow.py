"""Windows Agent Arena on the OSWorld VM (KAN-184): the waa and waa-image jobs of osworld-bench.yml and scripts/waa-vm/waa.sh.

Offline: the workflow and the script are read as text, and single workflow steps run in bash with fake inputs.
Nothing calls Google Cloud, Docker or a model.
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

from evals import waa
from evals.osworld import job_minutes

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "osworld-bench.yml"
SCRIPT = ROOT / "scripts" / "waa-vm" / "waa.sh"


def _wf() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _script() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def _const(name: str) -> str:
    match = re.search(rf"^{name}=(\S+)$", _script(), re.M)
    assert match, name
    return match.group(1)


def _step(job: str, name: str, **env: str) -> subprocess.CompletedProcess[str]:
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    script = next(s["run"] for s in _wf()["jobs"][job]["steps"] if s.get("name") == name)
    return subprocess.run(["bash", "-e", "-c", script], env={"PATH": "/usr/bin:/bin", **env}, cwd=ROOT,
                          capture_output=True, text=True, timeout=60, check=False)


def test_benchmark_is_a_dispatch_choice_and_batch_calls_stay_on_osworld() -> None:
    on = _wf()[True]
    choice = on["workflow_dispatch"]["inputs"]["benchmark"]
    assert choice["type"] == "choice" and choice["default"] == "osworld"
    assert choice["options"] == ["osworld", "waa", "waa-image"]
    assert on["workflow_call"]["inputs"]["benchmark"] == {"type": "string", "default": "osworld"}
    jobs = _wf()["jobs"]
    assert "inputs.benchmark == 'osworld'" in jobs["bench"]["if"]
    assert "inputs.benchmark == 'waa'" in jobs["waa"]["if"]
    assert "inputs.benchmark == 'waa-image'" in jobs["waa_image"]["if"]


@pytest.mark.parametrize("job", ["waa", "waa_image"])
def test_every_waa_job_runs_on_this_runs_runner_waits_for_approve_and_runs_main(job: str) -> None:
    spec = _wf()["jobs"][job]
    assert spec["needs"] == "start-vm"
    assert spec["runs-on"] == "${{ needs.start-vm.outputs.runner_label }}"
    assert spec["environment"] == "paid-runs"
    assert spec["permissions"] == {"contents": "read"}
    assert "inputs.dry_run != 'true'" in spec["if"]
    checkout = spec["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    cleanup = next(s for s in spec["steps"] if s.get("run") == "bash scripts/waa-vm/waa.sh cleanup")
    assert cleanup["if"] == "always()"


def test_the_image_build_gets_no_model_key() -> None:
    assert "secrets." not in json.dumps(_wf()["jobs"]["waa_image"])


def test_stop_vm_waits_for_every_job_on_the_vm() -> None:
    stop = _wf()["jobs"]["stop-vm"]
    assert stop["needs"] == ["start-vm", "bench", "waa_image", "waa"]
    assert stop["if"].startswith("${{ always()")


@pytest.mark.parametrize(("benchmark", "hybrid", "ok"), [
    ("", "off", True), ("osworld", "on", True), ("waa", "off", True), ("waa-image", "off", True),
    ("waa", "on", False), ("windows", "off", False),
])
def test_start_vm_refuses_a_bad_benchmark_before_the_vm_starts(benchmark: str, hybrid: str, ok: bool) -> None:
    done = _step("start-vm", "Check the keys (and the runner token outside a dry run)", BENCHMARK=benchmark,
                 HYBRID=hybrid, MODEL="", DRY_RUN="true", GEMINI_API_KEY="fake-test-key", RUNNER_ADMIN_TOKEN_SET="true")
    assert (done.returncode == 0) is ok, done.stdout + done.stderr


def test_the_waa_job_timeout_is_sized_from_the_waa_runner(tmp_path: Path) -> None:
    out = tmp_path / "out"
    done = _step("start-vm", "Size the bench job's timeout", BENCHMARK="waa", LIMIT="5", ONLY="", GITHUB_OUTPUT=str(out))
    assert done.returncode == 0, done.stdout + done.stderr
    assert out.read_text() == f"minutes={job_minutes(5) + 30}\n"
    out.unlink()
    done = _step("start-vm", "Size the bench job's timeout", BENCHMARK="waa-image", LIMIT="5", ONLY="", GITHUB_OUTPUT=str(out))
    assert done.returncode == 0 and out.read_text() == "minutes=200\n"


@pytest.mark.parametrize(("only", "ok"), [("91A30BE9-0E11", True), ("030eeff7", True), ("a;rm", False), ("a b", False)])
def test_the_waa_job_accepts_waa_task_ids_and_nothing_else(only: str, ok: bool) -> None:
    done = _step("waa", "Check the inputs", LIMIT="5", ONLY=only, MAX_COST="2", MAX_STEPS="50", DONE_CHECK="off",
                 HYBRID="off", MODEL="", OSWORLD_GEMINI_MODEL="gemini-3.5-flash")
    assert (done.returncode == 0) is ok, done.stdout + done.stderr


def test_the_waa_job_refuses_hybrid() -> None:
    done = _step("waa", "Check the inputs", LIMIT="5", ONLY="", MAX_COST="2", MAX_STEPS="50", DONE_CHECK="off",
                 HYBRID="on", MODEL="", OSWORLD_GEMINI_MODEL="gemini-3.5-flash")
    assert done.returncode != 0 and "vision only" in done.stdout


def test_the_script_pins_waas_commit_image_and_iso() -> None:
    subset = json.loads(waa.SUBSET_FILE.read_text(encoding="utf-8"))
    assert _const("WAA_COMMIT") == subset["commit"]  # the commit the 25 tasks were chosen from
    assert re.fullmatch(r"windowsarena/winarena@sha256:[0-9a-f]{64}", _const("WAA_IMAGE"))
    assert re.fullmatch(r"[0-9a-f]{64}", _const("ISO_SHA256"))
    assert re.fullmatch(r"[0-9]{10}", _const("ISO_SIZE"))
    assert _const("ISO_URL").startswith("https://software-static.download.prss.microsoft.com/")
    assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", _const("UV_VERSION"))


def test_the_windows_vm_fits_the_four_core_runner_vm() -> None:
    assert int(_const("CPU_CORES")) <= 4  # operon-osworld is an n2-standard-4
    assert _const("RAM_SIZE") == "8G"     # of its 16 GB


def test_no_port_is_published_and_keys_pass_by_name_only() -> None:
    text = _script()
    commands = text.replace("\\\n", " ").splitlines()  # join continued lines
    runs = [line for line in commands if "docker run" in line or "docker create" in line]
    assert len(runs) >= 3  # the build, the run and the as_root helper
    assert not [line for line in runs if re.search(r"\s(-p|--publish|-P|--publish-all)[\s=]", line)]
    for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        assert f"-e {key} " in text and f"{key}=" not in text and f"${key}" not in text


def test_a_finished_image_build_accepts_entry_sh_wait_n_status() -> None:
    """Codex on #541: pinned entry.sh ends in wait -n with no children, so a finished build exits 127."""
    text = _script()
    assert '[ "$status" -ne 0 ] && [ "$status" -ne 127 ]' in text
    assert '[ "$status" -eq 0 ]' not in text
    assert "windows.boot" in text


def test_the_script_passes_shellcheck() -> None:
    shellcheck = shutil.which("shellcheck")
    if not shellcheck:
        pytest.skip("shellcheck is not installed")
    done = subprocess.run([shellcheck, str(SCRIPT)], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stdout
