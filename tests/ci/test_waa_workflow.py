"""Windows Agent Arena on the OSWorld VM (KAN-184): the waa and waa_image jobs of waa-bench.yml and scripts/waa-vm/waa.sh.

Offline: the workflow and the script are read as text, and single workflow steps run in bash with fake inputs.
Nothing calls Google Cloud, Docker or a model.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from evals import waa
from evals.bench_runner import job_minutes
from tests.free_port import free_port

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "waa-bench.yml"
SCRIPT = ROOT / "scripts" / "waa-vm" / "waa.sh"


def _wf(file: str = "waa-bench.yml") -> dict:
    return yaml.safe_load((WORKFLOW.parent / file).read_text(encoding="utf-8"))


def _script() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def _const(name: str) -> str:
    match = re.search(rf"^{name}=(\S+)$", _script(), re.M)
    assert match, name
    return match.group(1)


def _step(job: str, name: str, file: str = "waa-bench.yml", **env: str) -> subprocess.CompletedProcess[str]:
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs bash")
    script = next(s["run"] for s in _wf(file)["jobs"][job]["steps"] if s.get("name") == name)
    return subprocess.run(["bash", "-e", "-c", script], env={"PATH": "/usr/bin:/bin", **env}, cwd=ROOT,
                          capture_output=True, text=True, timeout=60, check=False)


def test_the_task_choice_picks_the_waa_job() -> None:
    choice = _wf()[True]["workflow_dispatch"]["inputs"]["task"]
    assert choice["type"] == "choice" and choice["default"] == "run"
    assert choice["options"] == ["run", "build-image"]
    jobs = _wf()["jobs"]
    assert "inputs.task == 'run'" in jobs["waa"]["if"]
    assert "inputs.task == 'build-image'" in jobs["waa_image"]["if"]


@pytest.mark.parametrize("job", ["waa", "waa_image"])
def test_every_waa_job_runs_on_this_runs_runner_waits_for_approve_and_runs_main(job: str) -> None:
    spec = _wf()["jobs"][job]
    assert spec["needs"] == "check"
    assert spec["runs-on"] == "${{ needs.check.outputs.runner_label }}"
    assert spec["environment"] == "paid-runs"
    assert spec["permissions"] == {"contents": "read"}
    assert "inputs.dry_run != 'true'" in spec["if"]
    checkout = spec["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    cleanup = next(s for s in spec["steps"] if s.get("run") == "bash scripts/waa-vm/waa.sh cleanup")
    assert cleanup["if"] == "always()"


def test_the_waa_job_takes_the_same_models_and_gates_the_keys_like_bench() -> None:
    """WAA keeps its own copy of the model allow-list and key gating; it must not drift from OSWorld's (KAN-377)."""
    osworld, own = _wf("osworld-bench.yml")["jobs"], _wf()["jobs"]
    check = {name: next(s["run"] for s in jobs["check"]["steps"] if s.get("name") == "Check the inputs")
             for name, jobs in (("osworld", osworld), ("waa", own))}
    allowed = re.search(r'case "\$MODEL" in \(([^)]*)\)', check["osworld"])
    assert allowed and f'case "$MODEL" in ({allowed.group(1)})' in check["waa"]
    mapped = "inputs.model != 'gemini' && inputs.model || ''"  # waa-bench.yml says "gemini" for Gemini
    claude = "startsWith(inputs.model, 'claude')"
    # KAN-507: the keys are set on the step that calls the model, not on the whole job.
    keys = {name: next(s["env"] for s in jobs[job]["steps"] if s.get("name") == "Run the tasks")
            for name, jobs, job in (("osworld", osworld, "bench"), ("waa", own, "waa"))}
    planner = f"({claude} || inputs.planner != '')"
    for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        assert keys["waa"][key].replace(f"({mapped})", "inputs.model").replace(mapped, "inputs.model") \
            == keys["osworld"][key].replace(planner, claude)  # WAA has no planner (KAN-516)


def test_the_image_build_gets_no_model_key() -> None:
    assert "secrets." not in json.dumps(_wf()["jobs"]["waa_image"])


def test_the_waa_report_is_uploaded() -> None:
    upload = next(s for s in _wf()["jobs"]["waa"]["steps"] if s.get("name") == "Upload the report")
    assert upload["if"] == "always()"
    assert upload["with"]["name"] == "waa-report" and upload["with"]["retention-days"] == 14
    assert upload["with"]["path"].split() == ["waa.log", ".var/bench/waa-*.json", ".var/bench/waa-runs/",
                                              ".var/bench/waa-logs/"]


def test_stop_vm_waits_for_every_job_on_the_vm() -> None:
    stop = _wf()["jobs"]["stop-vm"]
    assert stop["needs"] == ["start-vm", "waa_image", "waa"]
    assert stop["if"].startswith("${{ always()")


def test_waa_has_no_hybrid_switch() -> None:
    assert "hybrid" not in _wf()[True]["workflow_dispatch"]["inputs"]
    text = json.dumps(_wf()["jobs"])
    assert "HYBRID" not in text and "--hybrid" not in text


def test_the_waa_job_timeout_is_sized_from_the_waa_runner(tmp_path: Path) -> None:
    for task, expected in (("run", job_minutes(5) + 30), ("build-image", 200)):
        out = tmp_path / task
        done = _step("check", "Size the bench job's timeout", TASK=task, LIMIT="5", ONLY="", GITHUB_OUTPUT=str(out))
        assert done.returncode == 0 and out.read_text() == f"minutes={expected}\n", done.stdout + done.stderr


def _check(file: str, only: str) -> subprocess.CompletedProcess[str]:
    """The free check job's "Check the inputs" step, which gates the VM start."""
    env = {"LIMIT": "5", "ONLY": only, "MAX_COST": "2", "MAX_STEPS": "50", "DONE_CHECK": "off", "MODEL": "",
           "OSWORLD_GEMINI_MODEL": "gemini-3.6-flash"}
    env.update({"TASK": "run"} if file == "waa-bench.yml" else {"HYBRID": "off", "RUNNING_PLAN": "off", "PLANNER": "", "DONE_PROOF": "off",
                                                         "EXACT_TASK": "off"})
    return _step("check", "Check the inputs", file, **env)


@pytest.mark.parametrize(("only", "ok"), [("91A30BE9-0E11", True), ("030eeff7", True), ("a;rm", False), ("a b", False)])
def test_the_waa_job_accepts_waa_task_ids_and_nothing_else(only: str, ok: bool) -> None:
    done = _check("waa-bench.yml", only)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr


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
        if os.environ.get("CI") == "true" and sys.platform == "linux":
            pytest.fail("shellcheck is missing on CI's Linux runner, so waa.sh would go unlinted")  # Fable on #541
        pytest.skip("shellcheck is not installed")
    done = subprocess.run([shellcheck, str(SCRIPT)], capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stdout


# --- waa.sh build-image and cleanup, run for real with fake docker, git, stat and sha256sum (no Docker, no VM) ---

FAKE_DOCKER = r'''#!/usr/bin/env python3
"""Fake docker for waa.sh: `run` of the build container plays WAA's entry.sh; any other `run` is waa.sh's as_root
helper and runs its command on the host with the container paths mapped to the mounted host folders."""
import json, os, re, subprocess, sys, time
args = sys.argv[1:]
log = os.environ["FAKE_DOCKER_LOG"]
with open(log, "a", encoding="utf-8") as f:
    f.write(" ".join(args) + "\n")
if args[:1] == ["exec"] and os.environ.get("FAKE_EXEC_FAIL"):
    sys.exit(1)
if args[:2] == ["exec", "-d"] and os.environ.get("FAKE_DIAG_FILE"):
    open(os.environ["FAKE_DIAG_FILE"], "w").close()  # Windows posted its logon task state to the receiver
if args[:1] == ["exec"] and "curl" in args and os.environ.get("FAKE_PROBE_CODE"):
    code, status = os.environ["FAKE_PROBE_CODE"], int(os.environ.get("FAKE_PROBE_EXIT", "0"))
    if os.environ.get("FAKE_PROBE_ONCE"):  # this answer to the first probe only, then refused
        if os.path.exists(log + ".probed"):
            code, status = "000", 7
        open(log + ".probed", "a").close()
    print(code, end="")  # WAA's server answering the probe with this http code
    sys.exit(status)
if args[:1] == ["logs"]:
    print(os.environ.get("FAKE_LOGS", ""))
if args[:2] == ["rm", "-f"] and "operon-waa-build" in args:
    if os.environ.get("FAKE_RM_FAILS"):
        sys.exit(1)  # rm itself fails; `container inspect` below says whether the container is still there
    open(log + ".removed", "w").close()
if args[:2] == ["container", "inspect"]:
    # The container is still there for the first FAKE_INSPECT_EXISTS looks (default none), then it is gone.
    with open(log + ".inspects", "a") as f:
        f.write("x")
    if os.path.getsize(log + ".inspects") <= int(os.environ.get("FAKE_INSPECT_EXISTS", "0")):
        sys.exit(0)
    open(log + ".removed", "w").close()
    sys.exit(1)
if args[:1] == ["ps"] and os.environ.get("FAKE_CONTAINER_UP"):
    print("abc123")  # the start container is up
    sys.exit(0)
if args[:1] != ["run"]:
    sys.exit(0)  # image inspect, pull, rm -f, exec
mounts, name, entry, i = [], "", "", 1
while i < len(args):
    a = args[i]
    if a in ("-v", "--mount", "--name", "--entrypoint", "-e", "--platform", "--device", "--cap-add", "--stop-timeout"):
        value = args[i + 1]
        if a == "-v":
            host, ctr = value.split(":")[:2]
            mounts.append((ctr, host))
        elif a == "--mount":
            parts = dict(p.split("=", 1) for p in value.split(",") if "=" in p)
            mounts.append((parts["target"], parts["source"]))
        elif a == "--name":
            name = value
        elif a == "--entrypoint":
            entry = value
        i += 2
    elif a.startswith("-"):
        i += 1
    else:
        break
rest = args[i + 1:]
if name == "operon-waa":
    sys.exit(0)  # `docker run -d`: started, and nothing more to play
if name == "operon-waa-build":
    storage = dict(mounts)["/storage"]
    # Ends when waa.sh's shots.log holds what the test expects ([[text, count], ...]), not after a fixed time: a loaded
    # machine then still sees every line. After 40 s (under _waa_sh's own 60 s limit) it ends anyway, so a missing line
    # fails the test on its assert, not as a TimeoutExpired.
    until = json.loads(os.environ.get("FAKE_BUILD_UNTIL", "[]"))
    shots_log = os.path.join(dict(mounts)["/shots"], "shots.log")
    deadline = time.time() + 40
    if os.environ.get("FAKE_BUILD_UNTIL_REMOVED"):
        # Ends only when something removes the running container (waa.sh's own rm -f before the run does not count).
        if os.path.exists(log + ".removed"):
            os.remove(log + ".removed")
        while time.time() < deadline and not os.path.exists(log + ".removed"):
            time.sleep(0.05)
        if os.path.exists(log + ".removed"):
            with open(log, "a", encoding="utf-8") as f:
                f.write("removed while running\n")
    while until and time.time() < deadline:
        try:
            text = open(shots_log, encoding="utf-8").read()
        except OSError:
            text = ""
        if all(text.count(word) >= count for word, count in until):
            break
        time.sleep(0.05)
    if os.environ.get("FAKE_BUILD_BOOT") == "1":
        open(os.path.join(storage, "windows.boot"), "w").close()
    print("Windows VM is shutting down...")
    sys.exit(int(os.environ.get("FAKE_BUILD_STATUS", "127")))
if os.environ.get("FAKE_OEM_DIR"):
    mounts.append(("/oem", os.environ["FAKE_OEM_DIR"]))  # the image's own /oem folder
def host(s):
    table = dict(mounts)  # one pass, so a host path that holds a container folder name is never rewritten again
    pattern = "(?<![\\w.-])(?:" + "|".join(re.escape(c) for c in sorted(table, key=lambda c: -len(c))) + ")(?![\\w.-])"
    return re.sub(pattern, lambda m: table[m.group(0)], s)
# Without -i, docker gives the command no stdin, as the real one does.
stdin = None if "-i" in args[:args.index(entry)] else subprocess.DEVNULL
sys.exit(subprocess.run([entry, *[host(a) for a in rest]], stdin=stdin).returncode)
'''


def _fake_bin(tmp: Path) -> Path:
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    tools = {
        "docker": FAKE_DOCKER,
        "git": f"#!/bin/sh\necho {_const('WAA_COMMIT')}\n",
        "stat": f"#!/bin/sh\necho {_const('ISO_SIZE')}\n",
        "sha256sum": f"#!/bin/sh\necho '{_const('ISO_SHA256')}  '\"$1\"\n",
        # Fake curl: logs its arguments; a URL holding any word of FAKE_CURL_DEAD fails, every other call succeeds.
        "curl": "#!/bin/sh\necho \"$*\" >> \"$FAKE_CURL_LOG\"\nfor a in \"$@\"; do url=\"$a\"; done\n"
                "for w in $FAKE_CURL_DEAD; do case \"$url\" in (*\"$w\"*) exit 22;; esac; done\nexit 0\n",
        "df": "#!/bin/sh\nprintf 'Avail\\n500\\n'\n",
    }
    for name, body in tools.items():
        path = bin_dir / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)
    return bin_dir


# A cut-down copy of the image's /oem/tools_config.json shape: tools with mirrors lists.
TOOLS_CONFIG = {
    "LibreOffice": {"mirrors": ["https://mirror.example/a.msi", "https://other.example/b.msi"], "name": "LibreOffice"},
    "VLC": {"mirrors": ["https://vlc.example/vlc.exe"]},
}
# A cut-down copy of the image's /oem/server/requirements.txt (WAA's pinned commit). Upstream's file has no newline
# at the end, so neither does this one.
REQUIREMENTS = "PyAutoGUI==0.9.54\nPillow==10.3.0\n# a comment\nrequests\nsend2trash"
ARCHIVE_URL = "https://downloadarchive.documentfoundation.org/libreoffice/old/24.8.2.1/win/x86_64/LibreOffice_24.8.2.1_Win_x86-64.msi"


def _waa_sh(tmp: Path, command: str, **env: str) -> subprocess.CompletedProcess[str]:
    if sys.platform != "linux" or not shutil.which("bash"):
        pytest.skip("waa.sh runs only on our Ubuntu VM; needs Linux bash 4+ and GNU tools")
    home = tmp / "home"
    (home / "WindowsAgentArena" / ".git").mkdir(parents=True, exist_ok=True)
    kvm = tmp / "kvm"
    kvm.touch()
    oem = tmp / "oem"
    oem.mkdir(exist_ok=True)
    if not (oem / "tools_config.json").exists():
        (oem / "tools_config.json").write_text(json.dumps(TOOLS_CONFIG), encoding="utf-8")
    (oem / "server").mkdir(exist_ok=True)
    if not (oem / "server" / "requirements.txt").exists():
        (oem / "server" / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    path = f"{_fake_bin(tmp) if not (tmp / 'bin').exists() else tmp / 'bin'}:/usr/bin:/bin"
    return subprocess.run(["bash", str(SCRIPT), command], cwd=tmp, capture_output=True, text=True, timeout=60,
                          check=False, env={"PATH": path, "HOME": str(home), "GITHUB_WORKSPACE": str(tmp / "ws"),
                                            "WAA_KVM_DEVICE": str(kvm), "FAKE_OEM_DIR": str(oem), "FAKE_CURL_LOG": str(tmp / "curl.log"), "FAKE_DOCKER_LOG": str(tmp / "docker.log"),
                                            **env})


def _with_iso(tmp: Path) -> Path:
    data = tmp / "home" / "waa-data"
    (data / "iso").mkdir(parents=True)
    (data / "iso" / "setup.iso").write_bytes(b"iso")
    return data


def test_a_good_build_is_installed_even_though_wait_n_makes_entry_sh_exit_127(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    assert done.returncode == 0, done.stdout + done.stderr
    marker = (data / "golden" / ".operon-golden").read_text(encoding="utf-8")
    assert f"waa_commit={_const('WAA_COMMIT')}" in marker and f"iso_sha256={_const('ISO_SHA256')}" in marker
    assert (data / "golden" / "windows.boot").exists()
    assert not (data / "golden.new").exists() and not (data / "iso" / "setup.iso").exists()
    build = next(line for line in (tmp_path / "docker.log").read_text().splitlines() if "operon-waa-build" in line
                 and line.startswith("run"))
    assert "--sig-proxy=false" in build and "CPU_CORES=4" in build and "target=/custom.iso" in build
    assert _build_removed_after_run(tmp_path)
    log = (tmp_path / "docker.log").read_text(encoding="utf-8").splitlines()
    assert any(line.startswith(f"run --rm -v {data}:/data --entrypoint rm ") and line.endswith(" -rf /data/golden.new")
               for line in log)


def _build_removed_after_run(tmp: Path) -> bool:
    """The build container is removed after its run, so a time-limit stop cannot leave Windows running."""
    lines = (tmp / "docker.log").read_text(encoding="utf-8").splitlines()
    run = next(i for i, line in enumerate(lines) if line.startswith("run") and "operon-waa-build" in line)
    return any(line.startswith("rm -f") and "operon-waa-build" in line for line in lines[run + 1:])


@pytest.mark.parametrize("status", ["0", "127"])
def test_a_build_that_left_no_windows_boot_fails_and_keeps_the_old_image(tmp_path: Path, status: str) -> None:
    data = _with_iso(tmp_path)
    (data / "golden").mkdir()
    (data / "golden" / ".operon-golden").write_text("old", encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS=status, FAKE_BUILD_BOOT="0")
    assert done.returncode != 0 and "left no windows.boot" in done.stdout + done.stderr
    assert (data / "golden" / ".operon-golden").read_text(encoding="utf-8") == "old"


def test_a_build_stopped_by_its_time_limit_never_counts(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="124", FAKE_BUILD_BOOT="1")
    assert done.returncode != 0 and "170-minute limit" in done.stdout + done.stderr
    assert not (data / "golden").exists()
    assert _build_removed_after_run(tmp_path)


def test_a_wrong_iso_is_deleted_and_nothing_is_built(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    bin_dir = _fake_bin(tmp_path)
    (bin_dir / "sha256sum").write_text("#!/bin/sh\necho '0000  '\"$1\"\n", encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_BOOT="1")
    assert done.returncode != 0 and "not the pinned one" in done.stdout + done.stderr
    assert not (data / "iso" / "setup.iso").exists()
    assert "operon-waa-build" not in (tmp_path / "docker.log").read_text()


def test_cleanup_deletes_a_failed_build_the_iso_and_the_run_copy_but_keeps_the_golden_image(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    for folder in ("golden", "golden.new", "run"):
        (data / folder).mkdir()
        (data / folder / "data.img").write_bytes(b"x")
    (tmp_path / "ws").mkdir()
    done = _waa_sh(tmp_path, "cleanup")
    assert done.returncode == 0, done.stdout + done.stderr
    assert [p.name for p in data.iterdir()] == ["golden"]
    log = (tmp_path / "docker.log").read_text(encoding="utf-8").splitlines()
    assert "rm -f -v operon-waa operon-waa-build" in log
    assert any(line.startswith(f"run --rm -v {tmp_path / 'ws'}:/operon --entrypoint chown ") for line in log)


@pytest.mark.parametrize(("days", "ok"), [(10, True), (86, False)])
def test_start_refuses_a_golden_image_near_the_end_of_its_90_day_evaluation(tmp_path: Path, days: int,
                                                                              ok: bool) -> None:
    import datetime
    data = tmp_path / "home" / "waa-data"
    (data / "golden").mkdir(parents=True)
    built = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (data / "golden" / ".operon-golden").write_text(f"waa_commit=x\nbuilt={built}\n", encoding="utf-8")
    done = _waa_sh(tmp_path, "start")
    refused = "build the WAA image again (waa-bench.yml task=build-image)" in done.stdout + done.stderr
    assert refused is not ok, done.stdout + done.stderr
    booted = any(line.startswith("run -d") for line in (tmp_path / "docker.log").read_text(encoding="utf-8").splitlines()) \
        if (tmp_path / "docker.log").exists() else False
    assert booted is ok


def test_start_refuses_a_golden_image_with_no_build_date(tmp_path: Path) -> None:
    data = tmp_path / "home" / "waa-data"
    (data / "golden").mkdir(parents=True)
    (data / "golden" / ".operon-golden").write_text("waa_commit=x\n", encoding="utf-8")
    done = _waa_sh(tmp_path, "start")
    assert done.returncode != 0 and "no readable build date" in done.stdout + done.stderr


@pytest.mark.parametrize(("benchmark", "only", "ok"), [
    ("osworld", "030eeff7", True), ("osworld", "91A30BE9-0E11", True), ("osworld", "abc-WOS", False),
    ("waa", "91A30BE9-0E11-4374-8D43-41D4D097080A-WOS", True), ("waa", "a;b", False),
])
def test_check_keeps_osworld_ids_hex_and_lets_waa_ids_through(benchmark: str, only: str, ok: bool) -> None:
    done = _check(f"{benchmark}-bench.yml", only)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr


def test_no_shellcheck_warning_is_switched_off() -> None:
    """Fable on #541: a new lint suppression is refused; fix the shell instead."""
    for path in (SCRIPT, WORKFLOW, WORKFLOW.parent / "osworld-bench.yml"):
        assert "shellcheck disable" not in path.read_text(encoding="utf-8"), path


def test_no_caller_starts_waa_through_workflow_call() -> None:
    """WAA is started by hand only: no workflow calls waa-bench.yml, and it cannot be called."""
    assert set(_wf()[True]) == {"workflow_dispatch"}
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        jobs = yaml.safe_load(path.read_text(encoding="utf-8")).get("jobs", {})
        for job in jobs.values():
            assert not str(job.get("uses", "")).endswith("waa-bench.yml"), path


def _build_run(tmp: Path) -> str:
    return next(line for line in (tmp / "docker.log").read_text(encoding="utf-8").splitlines()
                if line.startswith("run") and "--name operon-waa-build" in line)


def test_the_build_mounts_the_screenshot_folder_and_the_tools_config_override(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    assert done.returncode == 0, done.stdout + done.stderr
    build = _build_run(tmp_path)
    assert f"-v {data}/build-shots:/shots" in build
    assert f"--mount type=bind,source={data}/oem-tools_config.json,target=/oem/tools_config.json,readonly" in build
    assert _const("LIBREOFFICE_URL") == ARCHIVE_URL
    assert "build screenshots:" in done.stdout


def test_the_tools_config_gets_the_archive_libreoffice_link_and_nothing_else_changes(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    assert done.returncode == 0, done.stdout + done.stderr
    made = json.loads((data / "oem-tools_config.json").read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(TOOLS_CONFIG))
    expected["LibreOffice"]["mirrors"] = [ARCHIVE_URL]
    assert made == expected
    # The image's own file is only read, never changed.
    assert json.loads((tmp_path / "oem" / "tools_config.json").read_text(encoding="utf-8")) == TOOLS_CONFIG


def test_the_build_mounts_a_requirements_file_that_pins_pywin32_311(tmp_path: Path) -> None:
    # pywin32 312 dropped mfc140u.dll, so WAA's server crashed on `import win32ui` (run 51339960890).
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    assert done.returncode == 0, done.stdout + done.stderr
    build = _build_run(tmp_path)
    assert (f"--mount type=bind,source={data}/oem-requirements.txt,target=/oem/server/requirements.txt,readonly"
            in build)
    made = (data / "oem-requirements.txt").read_text(encoding="utf-8").splitlines()
    assert made == [*REQUIREMENTS.splitlines(), "pywin32==311"]
    # The image's own file is only read, never changed.
    assert (tmp_path / "oem" / "server" / "requirements.txt").read_text(encoding="utf-8") == REQUIREMENTS


def test_a_pywin32_line_upstream_is_replaced_and_look_alike_names_are_kept(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    (tmp_path / "oem" / "server").mkdir(parents=True)
    (tmp_path / "oem" / "server" / "requirements.txt").write_text(
        "flask\npywin32>=306\n  PyWin32 ; sys_platform == 'win32'\npywin32 @ https://example.test/p.whl\n"
        "pywin32 \\\n    --hash=sha256:00\nnumpy \\\n    --hash=sha256:11\npywin32-ctypes\n", encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    assert done.returncode == 0, done.stdout + done.stderr
    made = (data / "oem-requirements.txt").read_text(encoding="utf-8").splitlines()
    assert made == ["flask", "numpy \\", "    --hash=sha256:11", "pywin32-ctypes", "pywin32==311"]


def test_a_continued_line_that_looks_like_pywin32_is_kept_and_a_dangling_backslash_never_joins_the_pin(
    tmp_path: Path,
) -> None:
    data = _with_iso(tmp_path)
    (tmp_path / "oem" / "server").mkdir(parents=True)
    (tmp_path / "oem" / "server" / "requirements.txt").write_text(
        "numpy \\\n    pywin32>=1 \\\n    --hash=sha256:11\nflask\\", encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    assert done.returncode == 0, done.stdout + done.stderr
    made = (data / "oem-requirements.txt").read_text(encoding="utf-8").splitlines()
    assert made == ["numpy \\", "    pywin32>=1 \\", "    --hash=sha256:11", "flask", "pywin32==311"]


def test_an_unreadable_requirements_file_stops_before_the_build(tmp_path: Path) -> None:
    _with_iso(tmp_path)
    # A folder in its place: _waa_sh leaves it alone, and the build cannot read it as a file.
    (tmp_path / "oem" / "server" / "requirements.txt").mkdir(parents=True)
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    assert done.returncode != 0
    assert "pywin32 pin: nothing was built" in done.stdout + done.stderr
    assert "operon-waa-build" not in (tmp_path / "docker.log").read_text(encoding="utf-8")


def test_a_tools_config_without_libreoffice_stops_before_the_build(tmp_path: Path) -> None:
    _with_iso(tmp_path)
    (tmp_path / "oem").mkdir()
    (tmp_path / "oem" / "tools_config.json").write_text(json.dumps({"VLC": {"mirrors": []}}), encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    assert done.returncode != 0
    assert "no LibreOffice entry" in done.stdout + done.stderr and "nothing was built" in done.stdout + done.stderr
    assert "operon-waa-build" not in (tmp_path / "docker.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("exec_fails", [False, True])
def test_screenshots_are_taken_during_the_build_and_never_change_its_outcome(tmp_path: Path, exec_fails: bool) -> None:
    data = _with_iso(tmp_path)
    env = {"FAKE_BUILD_STATUS": "127", "FAKE_BUILD_BOOT": "1", "FAKE_BUILD_UNTIL": '[["screenshot in operon-waa-build", 1]]', "SHOT_EVERY": "0.2"}
    if exec_fails:
        env["FAKE_EXEC_FAIL"] = "1"
    done = _waa_sh(tmp_path, "build-image", **env)
    assert done.returncode == 0, done.stdout + done.stderr  # a failing shot does not fail the build
    assert (data / "golden" / "windows.boot").exists()

    def shots() -> list[str]:
        return [line for line in (tmp_path / "docker.log").read_text(encoding="utf-8").splitlines()
                if line.startswith("exec operon-waa-build python3 ")]

    first = shots()
    # The call's python script spans lines in the log; its words show it is the QMP screendump to /shots.
    text = (tmp_path / "docker.log").read_text(encoding="utf-8")
    assert first and "7200" in text and '"screendump"' in text and '"format": "png"' in text
    assert re.search(r" /shots/\d{6}$", text, re.M)  # the script adds .png (and .ppm on a retry)
    time.sleep(1.2)  # six times SHOT_EVERY. The loop is gone: no further shots after the build returned
    assert shots() == first


def test_a_failed_build_uploads_its_screenshots_before_cleanup() -> None:
    steps = _wf()["jobs"]["waa_image"]["steps"]
    names = [s.get("name") for s in steps]
    keep = steps[names.index("Keep the build screenshots")]
    assert names.index("Keep the build screenshots") < names.index("Stop WAA's containers and tidy up")
    assert keep["if"] == "failure() || cancelled()"
    assert keep["uses"] == "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
    assert keep["with"]["name"] == "waa-build-screens" and keep["with"]["path"] == "${{ env.WAA_SHOTS || 'waa-build-shots-missing' }}"
    assert keep["with"]["if-no-files-found"] == "warn" and keep["with"]["retention-days"] == 14
    named = next(s for s in steps if s.get("name") == "Name the screenshot folder")
    assert "$HOME/waa-data/build-shots" in named["run"] and "GITHUB_ENV" in named["run"]
    assert names.index("Name the screenshot folder") < names.index("Keep the build screenshots")


def test_cleanup_deletes_the_tools_config_but_keeps_the_screenshots(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    (data / "oem-tools_config.json").write_text("{}", encoding="utf-8")
    (data / "oem-requirements.txt").write_text("flask\n", encoding="utf-8")
    (data / "build-shots").mkdir()
    (data / "build-shots" / "1200.png").write_bytes(b"png")
    (tmp_path / "ws").mkdir()
    done = _waa_sh(tmp_path, "cleanup")
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (data / "oem-tools_config.json").exists()
    assert not (data / "oem-requirements.txt").exists()
    assert (data / "build-shots" / "1200.png").exists()
    rm = next(line for line in (tmp_path / "docker.log").read_text(encoding="utf-8").splitlines() if "-rf /data/run" in line)
    assert "/data/oem-tools_config.json" in rm and "/data/oem-requirements.txt" in rm and "build-shots" not in rm


QMP_PORT = 7200  # the port waa.sh's snippet connects to inside the container


def _qmp_code(tmp: Path, port: int) -> str:
    """The real python snippet of waa.sh, with its log in a temp folder and its QMP port swapped for a test port."""
    snippet = re.search(r"read -r -d '' QMP_SHOT <<'PY' \|\| true\n(.*?)\nPY\n", _script(), re.S)
    assert snippet
    (tmp / "shots").mkdir(exist_ok=True)
    code = snippet.group(1).replace("/shots/qmp.log", (tmp / "shots" / "qmp.log").as_posix())
    assert f'("127.0.0.1", {QMP_PORT})' in code
    return code.replace(f'("127.0.0.1", {QMP_PORT})', f'("127.0.0.1", {port})')


def test_a_failed_shot_leaves_a_trace_and_retries_without_a_format() -> None:
    """Item 4: every QMP reply goes to /shots/qmp.log, and an error on the png screendump is tried again as .ppm."""
    snippet = re.search(r"read -r -d '' QMP_SHOT <<'PY' \|\| true\n(.*?)\nPY\n", _script(), re.S)
    assert snippet
    code = snippet.group(1)
    assert "/shots/qmp.log" in code and 'base + ".ppm"' in code and '"error"' in code
    compile(code, "qmp_shot", "exec")


def test_the_qmp_snippet_logs_replies_and_retries_as_ppm_against_a_fake_qemu(tmp_path: Path) -> None:
    import socket
    import threading
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    code = _qmp_code(tmp_path, server.getsockname()[1])
    seen: list[dict] = []

    def serve() -> None:
        conn, _ = server.accept()
        f = conn.makefile("rw")
        f.write('{"QMP": {"version": {}}}\n')
        f.flush()
        while len(seen) < 3:
            cmd = json.loads(f.readline())
            seen.append(cmd)
            error = cmd["execute"] == "screendump" and cmd["arguments"].get("format") == "png"
            f.write('{"error": {"desc": "png not supported"}}\n' if error else '{"return": {}}\n')
            f.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    done = subprocess.run([sys.executable, "-c", code, "/shots/1234"], capture_output=True, text=True, timeout=30, check=False)
    thread.join(10)
    assert done.returncode == 0, done.stderr
    assert [c["execute"] for c in seen] == ["qmp_capabilities", "screendump", "screendump"]
    assert seen[1]["arguments"] == {"filename": "/shots/1234.png", "format": "png"}
    assert seen[2]["arguments"] == {"filename": "/shots/1234.ppm"}
    log = (tmp_path / "shots" / "qmp.log").read_text(encoding="utf-8")
    assert "QMP" in log and "png not supported" in log


def test_a_snippet_that_cannot_reach_qmp_logs_the_error_and_exits_zero(tmp_path: Path) -> None:
    import socket
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()  # nothing listens on it now
    done = subprocess.run([sys.executable, "-c", _qmp_code(tmp_path, port), "/shots/1234"], capture_output=True,
                          text=True, timeout=30, check=False)
    assert done.returncode == 0, done.stderr
    log = (tmp_path / "shots" / "qmp.log").read_text(encoding="utf-8")
    assert log.startswith("error: ") and "ConnectionRefusedError" in log


def test_a_docker_exec_that_fails_leaves_a_line_in_shots_log_and_the_build_goes_on(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1", FAKE_BUILD_UNTIL='[["screenshot in operon-waa-build", 2]]',
                   SHOT_EVERY="0.2", FAKE_EXEC_FAIL="1")
    assert done.returncode == 0, done.stdout + done.stderr
    lines = [line for line in (data / "build-shots" / "shots.log").read_text(encoding="utf-8").splitlines()
             if "screenshot in" in line]
    assert lines and all("screenshot in operon-waa-build: exit 1" in line for line in lines)


def test_a_start_shot_that_fails_leaves_a_line_in_the_start_shots_log(tmp_path: Path) -> None:
    data = _start_setup(tmp_path)
    done = _waa_sh(tmp_path, "start", FAKE_CONTAINER_UP="1", FAKE_EXEC_FAIL="1", START_WAIT="1", START_POLL="0.2", DIAG_SETTLE="0", DIAG_REPLY_WAIT="0")
    assert done.returncode != 0 and "did not answer within 1 minutes" in done.stdout + done.stderr
    assert "screenshot in operon-waa: exit 1" in (data / "run-shots" / "shots.log").read_text(encoding="utf-8")


def test_without_the_image_the_runner_user_still_empties_the_screenshot_folder(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    (data / "build-shots").mkdir()
    (data / "build-shots" / "0000.png").write_bytes(b"old")
    bin_dir = _fake_bin(tmp_path)
    docker = bin_dir / "docker"
    docker.write_text(docker.read_text(encoding="utf-8").replace(
        'if args[:1] != ["run"]:', 'if args[:2] == ["image", "inspect"]:\n    sys.exit(1)\nif args[:1] != ["run"]:', 1), encoding="utf-8")
    (bin_dir / "sha256sum").write_text("#!/bin/sh\necho '0000  '\"$1\"\n", encoding="utf-8")
    _waa_sh(tmp_path, "build-image")
    assert list((data / "build-shots").iterdir()) == []


def test_a_build_failing_early_leaves_the_screenshot_folder_empty(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    (data / "build-shots").mkdir()
    (data / "build-shots" / "0000.png").write_bytes(b"old")  # an earlier run's shot (cleanup keeps them)
    bin_dir = _fake_bin(tmp_path)
    (bin_dir / "sha256sum").write_text("#!/bin/sh\necho '0000  '\"$1\"\n", encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image")
    assert done.returncode != 0 and "not the pinned one" in done.stdout + done.stderr
    assert (data / "build-shots").is_dir() and list((data / "build-shots").iterdir()) == []


def _tools(tmp: Path, tools: dict) -> None:
    (tmp / "oem").mkdir(exist_ok=True)
    (tmp / "oem" / "tools_config.json").write_text(json.dumps(tools), encoding="utf-8")


def test_a_tool_whose_mirrors_are_all_dead_stops_before_the_iso_and_the_build(tmp_path: Path) -> None:
    (tmp_path / "home" / "waa-data").mkdir(parents=True)  # no ISO on the VM: the ISO curl would run
    _tools(tmp_path, {**TOOLS_CONFIG, "Google Chrome": {"mirrors": ["https://dead1.example/c", "https://dead2.example/c"]}})
    done = _waa_sh(tmp_path, "build-image", FAKE_CURL_DEAD="dead1 dead2")
    out = done.stdout + done.stderr
    assert done.returncode != 0 and "no working download link for: [Google Chrome]" in out
    assert "download link dead: Google Chrome: https://dead1.example/c" in out
    assert "download link ok: VLC: https://vlc.example/vlc.exe" in out
    curl = (tmp_path / "curl.log").read_text(encoding="utf-8")
    assert _const("ISO_URL") not in curl
    assert "-fsSLI" in curl  # a dead mirror is tried again with a HEAD request before it counts as dead
    assert "operon-waa-build" not in (tmp_path / "docker.log").read_text(encoding="utf-8")


def test_a_tool_with_one_dead_and_one_live_mirror_passes(tmp_path: Path) -> None:
    _with_iso(tmp_path)
    _tools(tmp_path, {**TOOLS_CONFIG, "Google Chrome": {"mirrors": ["https://dead1.example/c", "https://live.example/c"]}})
    done = _waa_sh(tmp_path, "build-image", FAKE_CURL_DEAD="dead1", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    out = done.stdout + done.stderr
    assert done.returncode == 0, out
    assert "download link dead: Google Chrome: https://dead1.example/c" in out
    assert "download link ok: Google Chrome: https://live.example/c" in out
    assert "download link ok: LibreOffice: " + ARCHIVE_URL in out  # the patched list is what is checked


def _start_setup(tmp: Path) -> Path:
    import datetime
    data = tmp / "home" / "waa-data"
    (data / "golden").mkdir(parents=True)
    built = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (data / "golden" / ".operon-golden").write_text(f"waa_commit=x\nbuilt={built}\n", encoding="utf-8")
    (data / "run-shots").mkdir()
    (data / "run-shots" / "0000.png").write_bytes(b"old")
    return data


def test_a_checkout_left_without_files_is_filled_before_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run 53007019224: a --no-checkout clone whose HEAD already was the pinned commit was taken as ready, so
    WAA's desktop_env was missing. Real git here, on a made-up WAA repo."""
    git = shutil.which("git")
    if sys.platform != "linux" or git is None:
        pytest.skip("waa.sh runs only on our Ubuntu VM; needs git")

    def run_git(*args: str) -> str:
        return subprocess.run([git, *args], check=True, capture_output=True, text=True).stdout.strip()

    upstream = tmp_path / "upstream"
    module = Path("src/win-arena-container/client/desktop_env/__init__.py")
    (upstream / module).parent.mkdir(parents=True)
    (upstream / module).write_text("x = 1\n", encoding="utf-8")
    run_git("init", "-q", str(upstream))
    run_git("-C", str(upstream), "add", ".")
    run_git("-C", str(upstream), "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "x")
    commit = run_git("-C", str(upstream), "rev-parse", "HEAD")
    repo = tmp_path / "home" / "WindowsAgentArena"
    run_git("clone", "-q", "--no-checkout", str(upstream), str(repo))
    assert not (repo / module).exists() and run_git("-C", str(repo), "rev-parse", "HEAD") == commit
    script = tmp_path / "waa.sh"
    script.write_text(SCRIPT.read_text(encoding="utf-8").replace(_const("WAA_COMMIT"), commit), encoding="utf-8")
    _start_setup(tmp_path)
    fake_git = _fake_bin(tmp_path) / "git"
    fake_git.unlink()
    fake_git.symlink_to(git)
    monkeypatch.setattr(sys.modules[__name__], "SCRIPT", script)
    done = _waa_sh(tmp_path, "start", FAKE_PROBE_CODE="200", FAKE_PROBE_EXIT="0", START_WAIT="5", START_POLL="1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (repo / module).read_text(encoding="utf-8") == "x = 1\n"


@pytest.mark.parametrize(("free_gb", "ok"), [(30, True), (20, False)])
def test_start_fits_next_to_the_golden_image_but_refuses_a_disk_too_full_for_its_copy(tmp_path: Path, free_gb: int,
                                                                                     ok: bool) -> None:
    """The image takes 17 GB and left the VM about 30 GB free (run 52899424021): a 35 GB limit refused every run."""
    _start_setup(tmp_path)
    df = _fake_bin(tmp_path) / "df"
    df.write_text(f"#!/bin/sh\nprintf 'Avail\\n{free_gb}\\n'\n", encoding="utf-8")
    done = _waa_sh(tmp_path, "start", FAKE_PROBE_CODE="200", FAKE_PROBE_EXIT="0", START_WAIT="5", START_POLL="1")
    out = done.stdout + done.stderr
    assert (done.returncode == 0) is ok, out
    assert (f"only {free_gb} GB free on the VM" in out) is not ok
    booted = any(line.startswith("run -d") for line in (tmp_path / "docker.log").read_text(encoding="utf-8").splitlines())
    assert booted is ok


def test_a_start_whose_server_never_answers_keeps_a_screenshot_before_it_gives_up(tmp_path: Path) -> None:
    data = _start_setup(tmp_path)
    done = _waa_sh(tmp_path, "start", FAKE_CONTAINER_UP="1", START_WAIT="1", START_POLL="0.2", DIAG_SETTLE="0", DIAG_REPLY_WAIT="0")
    assert done.returncode != 0 and "did not answer within 1 minutes" in done.stdout + done.stderr
    log = (tmp_path / "docker.log").read_text(encoding="utf-8")
    boot = next(line for line in log.splitlines() if line.startswith("run -d"))
    assert f"-v {data}/run-shots:/shots" in boot
    shot = log.index("exec operon-waa python3 -c")
    assert '"screendump"' in log[shot:] and "/shots/" in log[shot:]
    assert "--entrypoint chmod" in log[shot:] and "-R a+rX /data/run-shots" in log[shot:]
    assert not (data / "run-shots" / "0000.png").exists()  # the earlier run's shot was emptied at the top


def test_a_start_whose_container_stopped_takes_no_screenshot(tmp_path: Path) -> None:
    _start_setup(tmp_path)
    done = _waa_sh(tmp_path, "start", START_WAIT="30", START_POLL="1")  # docker ps shows nothing: not running
    assert done.returncode != 0 and "container stopped" in done.stdout + done.stderr
    assert "exec operon-waa python3" not in (tmp_path / "docker.log").read_text(encoding="utf-8")


def test_a_failed_start_uploads_its_screenshots_before_cleanup() -> None:
    steps = _wf()["jobs"]["waa"]["steps"]
    names = [s.get("name") for s in steps]
    keep = steps[names.index("Keep the start screenshots")]
    assert names.index("Name the screenshot folder") < names.index("Boot WAA's Windows VM from a copy of the golden image")
    assert names.index("Boot WAA's Windows VM from a copy of the golden image") < names.index("Keep the start screenshots")
    assert names.index("Keep the start screenshots") < names.index("Stop WAA's containers and tidy up")
    assert keep["if"] == "failure() || cancelled()"
    assert keep["uses"].startswith("actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9")
    assert keep["with"]["name"] == "waa-start-screens" and keep["with"]["retention-days"] == 14
    assert keep["with"]["path"].startswith("${{ env.WAA_START_SHOTS ||") and keep["with"]["if-no-files-found"] == "warn"
    assert "$HOME/waa-data/run-shots" in next(s for s in steps if s.get("name") == "Name the screenshot folder")["run"]


def test_the_build_upload_also_runs_when_the_job_is_cancelled_and_survives_a_missing_folder_name() -> None:
    keep = next(s for s in _wf()["jobs"]["waa_image"]["steps"] if s.get("name") == "Keep the build screenshots")
    assert keep["if"] == "failure() || cancelled()"
    assert keep["with"]["path"].startswith("${{ env.WAA_SHOTS ||")


def test_the_mirror_check_runs_before_the_iso_download_and_cleanup_keeps_run_shots() -> None:
    text = _script()
    build = text[text.index("build_image() {"):text.index("\nstart() {")]
    assert build.index("check_mirrors\n") < build.index("Downloading the Windows 11 evaluation ISO")
    assert build.index("fresh_shots build-shots") < build.index("  prepare\n")
    assert "within $(( (START_WAIT + 59) / 60 )) minutes" in text  # the message follows the wait, not a fixed 20
    cleanup = text[text.index("cleanup() {"):text.index("case \"${1:-}\"")]
    assert "run-shots" not in cleanup and "build-shots" not in cleanup


# --- KAN-184: a stuck build pulls the Windows setup log out of the guest (probe lines, then windows_diag) ---


def _snippet(name: str) -> str:
    match = re.search(rf"read -r -d '' {name} <<'(\w+)' \|\| true\n(.*?)\n\1\n", _script(), re.S)
    assert match, name
    return match.group(2)


def _diag_command() -> str:
    return _snippet("DIAG_COMMAND")


def _qmp_type_code(tmp: Path, port: int) -> str:
    (tmp / "shots").mkdir(exist_ok=True)
    code = _snippet("QMP_TYPE").replace("/shots/qmp.log", (tmp / "shots" / "qmp.log").as_posix())
    assert f'("127.0.0.1", {QMP_PORT})' in code
    # time.sleep is replaced by a recorder, so a run takes no time and the pacing can be checked
    stub = ("import atexit, json as _j, time as _t\n_sl = []\n_t.sleep = _sl.append\n"
            f"atexit.register(lambda: open({(tmp / 'sleeps.json').as_posix()!r}, 'w').write(_j.dumps(_sl)))\n")
    return stub + code.replace(f'("127.0.0.1", {QMP_PORT})', f'("127.0.0.1", {port})')


def _sleeps(tmp: Path) -> list[float]:
    return json.loads((tmp / "sleeps.json").read_text(encoding="utf-8"))


def _run_type(tmp: Path, command: str, key_delay: str = "0") -> list[list[str]]:
    """Run the real QMP_TYPE snippet against a fake QEMU; returns each send-key call's qcodes, in order."""
    import socket
    import threading
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    # The snippet is a fresh Python process; on a busy Windows runner it took over 0.5 s to connect, so the
    # fake QEMU saw no keys (CI run 50932534606). Wait as long as the subprocess itself may run; accept()
    # returns as soon as it connects.
    server.settimeout(30)
    seen: list[dict] = []

    def serve() -> None:
        try:
            conn, _ = server.accept()
        except OSError:
            return
        f = conn.makefile("rw")
        f.write('{"QMP": {"version": {}}}\n')
        f.flush()
        while True:
            line = f.readline()
            if not line:
                return
            seen.append(json.loads(line))
            f.write('{"return": {}}\n')
            f.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    done = subprocess.run([sys.executable, "-c", _qmp_type_code(tmp, server.getsockname()[1]), command, key_delay, "7"],
                          capture_output=True, text=True, timeout=30, check=False)
    assert done.returncode == 0, done.stderr
    # A snippet that typed nothing never connects, so accept() would block for its whole timeout: wake it with a
    # connection that sends nothing. It queues behind the snippet's own, so it adds nothing to `seen`.
    with socket.create_connection(server.getsockname(), 10) as wake:
        wake.shutdown(socket.SHUT_WR)
        thread.join(5)
    server.close()
    sent = [c for c in seen if c["execute"] == "send-key"]
    assert all(c["arguments"]["hold-time"] == 30 for c in sent)
    return [[k["data"] for k in c["arguments"]["keys"]] for c in sent]


def test_the_diag_command_fits_the_run_box_and_every_character_has_a_key() -> None:
    command = _diag_command()
    assert 0 < len(command) < 259
    code = _snippet("QMP_TYPE")
    namespace: dict = {}
    # keys_for and its tables, without the part that reads argv and connects
    exec(code[code.index("PLAIN = "):code.index("plan = ")], namespace)
    assert [ch for ch in command if namespace["keys_for"](ch) is None] == []
    assert command.startswith("powershell -c ") and "-Body (gc C:\\oem\\ps_script_log.txt -Raw)" in command and "-InFile" not in command
    assert "Get-ScheduledTaskInfo" in command and "netstat -ano" in command
    assert "8099" in command and "20.20.20.1" in command


def test_qmp_type_opens_run_with_win_r_types_each_character_and_presses_enter(tmp_path: Path) -> None:
    command = _diag_command()
    sent = _run_type(tmp_path, command)
    assert sent[0] == ["esc"] and sent[1] == ["meta_l", "r"] and sent[-1] == ["ret"]
    typed = sent[2:-1]
    assert len(typed) == len(command)
    for ch, keys in zip(command, typed, strict=True):
        if ch == " ":
            assert keys == ["spc"]
        elif ch.isupper():
            assert keys == ["shift", ch.lower()]
        elif ch.isalnum():
            assert keys == [ch]
    expected = {'"': ["shift", "apostrophe"], "$": ["shift", "4"], "|": ["shift", "backslash"],
                ":": ["shift", "semicolon"], "(": ["shift", "9"], ")": ["shift", "0"],
                "'": ["apostrophe"], "\\": ["backslash"], "/": ["slash"], "-": ["minus"], "=": ["equal"],
                ";": ["semicolon"], ".": ["dot"], "_": ["shift", "minus"]}
    for ch, keys in expected.items():
        for typed_ch, typed_keys in zip(command, typed, strict=True):
            if typed_ch == ch:
                assert typed_keys == keys
    # characters the table has that the command does not use
    assert _run_type(tmp_path, "a{*}b")[2:-1] == [["a"], ["shift", "bracket_left"], ["shift", "8"], ["shift", "bracket_right"], ["b"]]


def test_qmp_type_sends_no_key_at_all_when_one_character_has_no_key(tmp_path: Path) -> None:
    assert _run_type(tmp_path, "abc\u00e9def") == []
    assert _run_type(tmp_path, "abc`def") == []
    log = (tmp_path / "shots" / "qmp.log").read_text(encoding="utf-8")
    assert "no key for" in log and "nothing was typed" in log


def _start_receiver(tmp: Path, folder: Path, lifetime: str = "30"):
    if sys.platform == "darwin":
        pytest.skip("the diag receiver runs only in the Linux build container; it did not start in time on macOS")
    import socket
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-c", _snippet("DIAG_RECEIVER"), str(port), str(folder), lifetime],
                            stdout=(tmp / f"receiver-{port}.log").open("w"), stderr=subprocess.STDOUT)
    # HTTPServer listens before the receiver prints its line, so a connection alone can win that race (CI run 51146896571):
    # wait for both.
    log = tmp / f"receiver-{port}.log"
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), 1).close()
            if "diag receiver listening" in log.read_text(encoding="utf-8"):
                return proc, port
        except OSError:
            pass
        time.sleep(0.05)
    proc.kill()
    raise AssertionError("the receiver never started")


def _post(port: int, path: str, body: bytes = b"", length: str | None = None) -> int:
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.putrequest("POST", path)
        if length is not None:
            conn.putheader("Content-Length", length)
        conn.endheaders()
        if body:
            conn.send(body)
        return conn.getresponse().status
    finally:
        conn.close()


def test_the_diag_receiver_writes_three_known_paths_and_nothing_else(tmp_path: Path) -> None:
    import http.client
    folder = tmp_path / "shots"
    folder.mkdir()
    proc, port = _start_receiver(tmp_path, folder)
    try:
        assert f"diag receiver listening on 0.0.0.0:{port}" in (tmp_path / f"receiver-{port}.log").read_text(encoding="utf-8")
        assert _post(port, "/log", b"setup log", "9") == 200
        assert (folder / "diag-log.txt").read_bytes() == b"setup log"
        assert _post(port, "/net", b"ports", "5") == 200 and _post(port, "/task", b"task", "4") == 200
        assert (folder / "diag-net.txt").read_bytes() == b"ports" and (folder / "diag-task.txt").read_bytes() == b"task"
        assert _post(port, "/etc/passwd", b"", "1") == 404  # no body: it is never read (KAN-617)
        assert _post(port, "/log/../x", b"", "1") == 404
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/log")
        assert conn.getresponse().status == 404
        conn.close()
        assert sorted(p.name for p in folder.iterdir()) == ["diag-log.txt", "diag-net.txt", "diag-task.txt"]
    finally:
        proc.kill()
        proc.wait()


def test_the_diag_receiver_refuses_an_oversized_or_unsized_body_and_writes_nothing(tmp_path: Path) -> None:
    folder = tmp_path / "shots"
    folder.mkdir()
    proc, port = _start_receiver(tmp_path, folder)
    try:
        assert _post(port, "/log", b"", str(5 * 1024 * 1024 + 1)) == 413
        assert _post(port, "/log", b"", None) == 411
        assert list(folder.iterdir()) == []
        assert _post(port, "/log", b"", str(5 * 1024 * 1024 + 1)) == 413  # still serving after a refusal
    finally:
        proc.kill()
        proc.wait()


def test_the_diag_receiver_stops_by_itself(tmp_path: Path) -> None:
    folder = tmp_path / "shots"
    folder.mkdir()
    proc, _ = _start_receiver(tmp_path, folder, lifetime="0.5")
    try:
        assert proc.wait(timeout=10) == 0
    finally:
        proc.kill()


def _diag_env(until: list, **extra: str) -> dict[str, str]:
    # DIAG_AFTER=0: the diagnostics run after the first shot. GIVE_UP_AFTER_DIAG=0 (where a test sets it): the next shot
    # gives up. waa.sh compares both with whole $SECONDS, so only SHOT_EVERY can be a fraction; its 30 shots still take
    # at least 6 s, far longer than the 1 s the longest wait here needs.
    return {"FAKE_BUILD_STATUS": "127", "FAKE_BUILD_BOOT": "1", "FAKE_BUILD_UNTIL": json.dumps(until), "SHOT_EVERY": "0.2",
            "DIAG_AFTER": "0", "DIAG_SETTLE": "0", "DIAG_REPLY_WAIT": "0", "FAKE_PROBE_CODE": "000", "FAKE_PROBE_EXIT": "7",
            **extra}


def _diag_runs(tmp: Path) -> list[str]:
    return [line for line in (tmp / "docker.log").read_text(encoding="utf-8").splitlines()
            if line.startswith("exec -d operon-waa-build sh -c ")]


REFUSED = "this image is not installed, see the diag files above"


def _old_golden(data: Path) -> None:
    (data / "golden").mkdir()
    (data / "golden" / ".operon-golden").write_text("old", encoding="utf-8")


def _assert_refused(done: subprocess.CompletedProcess[str], data: Path) -> None:
    out = done.stdout + done.stderr
    assert done.returncode != 0 and REFUSED in out and "the old golden image, if any, is untouched" in out, out
    assert (data / "golden" / ".operon-golden").read_text(encoding="utf-8") == "old"
    assert (data / "golden.new" / "windows.boot").exists()  # built, but never swapped in


def test_every_shot_logs_a_probe_line_and_the_wiring_is_logged_once(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["probe 20.20.20.21:5000", 2]], DIAG_AFTER="9999",
                                                    SHOT_EVERY="1"))  # 1 s: the loop is killed between pairs
    assert done.returncode == 0, done.stdout + done.stderr
    log = (data / "build-shots" / "shots.log").read_text(encoding="utf-8")
    probes = re.findall(r"^\S+ probe 20\.20\.20\.21:5000 from operon-waa-build: curl exit 7, http 000$", log, re.M)
    shots = re.findall(r"screenshot in operon-waa-build: exit 0", log)
    assert len(probes) >= 2 and len(probes) == len(shots)
    docker = (tmp_path / "docker.log").read_text(encoding="utf-8")
    assert "exec operon-waa-build curl -s -m 10 -o /dev/null -w %{http_code} http://20.20.20.21:5000/probe" in docker
    assert docker.count("exec operon-waa-build ip -br addr") == 1 and docker.count("exec operon-waa-build ip route") == 1
    assert _diag_runs(tmp_path) == []  # DIAG_AFTER not reached


def test_windows_diag_runs_once_after_diag_after_when_the_server_does_not_answer(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    _old_golden(data)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["probe 20.20.20.21:5000", 2], ["diag files in operon-waa-build", 1]],
                                                    FAKE_DIAG_FILE=str(data / "build-shots" / "diag-task.txt")))
    _assert_refused(done, data)  # the build ran to its end, and its image is not installed
    assert len(_diag_runs(tmp_path)) == 1  # at least two shots ran, the diagnostics only once
    docker = (tmp_path / "docker.log").read_text(encoding="utf-8")
    # the typing snippet got the command, then the pacing arguments (DIAG_KEY_DELAY and DIAG_RUN_WAIT defaults)
    assert f"{_diag_command()} 0.05 8\n" in docker
    assert len(re.findall(r"^exec operon-waa-build python3 -c .*", docker, re.M)) >= 3  # shots, plus the typing call
    log = (data / "build-shots" / "shots.log").read_text(encoding="utf-8")
    assert "windows diagnostics" in log and "diag files in operon-waa-build" in log
    assert len(re.findall(r"probe 20\.20\.20\.21:5000", log)) >= 2


def test_windows_diag_never_runs_when_the_server_answers(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["probe 20.20.20.21:5000", 2]], FAKE_PROBE_CODE="200", FAKE_PROBE_EXIT="0"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert _diag_runs(tmp_path) == []
    log = (data / "build-shots" / "shots.log").read_text(encoding="utf-8")
    assert "curl exit 0, http 200" in log and "windows diagnostics" not in log


def test_failing_docker_exec_calls_never_stop_the_shot_loop_or_the_build(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    _old_golden(data)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["screenshot in operon-waa-build", 4], ["diag files in operon-waa-build", 2]], FAKE_EXEC_FAIL="1"))
    _assert_refused(done, data)  # refused for the diagnostics, not stopped by the failing calls
    log = (data / "build-shots" / "shots.log").read_text(encoding="utf-8")
    assert len(re.findall(r"screenshot in operon-waa-build: exit 1", log)) >= 4  # the loop went on after the diagnostics
    assert "curl exit 1, http none" in log
    assert len(_diag_runs(tmp_path)) == 2  # the task file never arrives: the first try and the one retry, loop still going


def test_a_failed_start_probes_the_server_next_to_its_last_screenshot(tmp_path: Path) -> None:
    data = _start_setup(tmp_path)
    done = _waa_sh(tmp_path, "start", FAKE_CONTAINER_UP="1", START_WAIT="1", START_POLL="0.2", DIAG_SETTLE="0", DIAG_REPLY_WAIT="0")
    assert done.returncode != 0
    assert "probe 20.20.20.21:5000 from operon-waa: curl exit 0, http none" in (data / "run-shots" / "shots.log").read_text(encoding="utf-8")


def test_a_start_that_never_answers_runs_windows_diag_once_before_its_last_screenshot(tmp_path: Path) -> None:
    data = _start_setup(tmp_path)
    done = _waa_sh(tmp_path, "start", FAKE_CONTAINER_UP="1", START_WAIT="1", START_POLL="0.2", DIAG_SETTLE="0",
                   DIAG_REPLY_WAIT="0")
    assert done.returncode != 0 and "did not answer within 1 minutes" in done.stdout + done.stderr  # same message
    docker = (tmp_path / "docker.log").read_text(encoding="utf-8")
    receivers = [m.start() for m in re.finditer(r"^exec -d operon-waa sh -c ", docker, re.M)]
    assert len(receivers) == 1
    typed = docker.index(_diag_command())
    assert receivers[0] < typed < docker.rindex('"screendump"')  # the receiver, the typing, then the last screenshot
    log = (data / "run-shots" / "shots.log").read_text(encoding="utf-8")
    assert log.count("windows diagnostics") == 1
    assert log.index("windows diagnostics") < log.rindex("screenshot in operon-waa")


def test_a_start_whose_server_answers_never_runs_windows_diag(tmp_path: Path) -> None:
    _start_setup(tmp_path)
    done = _waa_sh(tmp_path, "start", FAKE_PROBE_CODE="200", FAKE_PROBE_EXIT="0", START_WAIT="5", START_POLL="1")
    assert done.returncode == 0, done.stdout + done.stderr
    docker = (tmp_path / "docker.log").read_text(encoding="utf-8")
    assert "exec -d" not in docker and _diag_command() not in docker


def test_a_start_whose_container_stopped_runs_no_windows_diag(tmp_path: Path) -> None:
    _start_setup(tmp_path)
    done = _waa_sh(tmp_path, "start", START_WAIT="5", START_POLL="1")
    assert done.returncode != 0 and "stopped before its server answered" in done.stdout + done.stderr
    assert "exec -d" not in (tmp_path / "docker.log").read_text(encoding="utf-8")


def test_the_receiver_runs_with_its_output_kept_in_the_shots_folder(tmp_path: Path) -> None:
    _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["diag files in operon-waa-build", 1]]))
    assert REFUSED in done.stdout + done.stderr, done.stdout + done.stderr
    docker = (tmp_path / "docker.log").read_text(encoding="utf-8")
    assert "sh -c exec python3 -c \"$1\" >>/shots/diag-receiver.log 2>&1 sh import http.server" in docker


def test_qmp_type_leaves_qemu_time_to_play_each_key_so_its_queue_never_fills(tmp_path: Path) -> None:
    """QEMU holds each press and release 30 ms and drops events past 1024 queued: pause at least 2 x 30 ms per key."""
    sent = _run_type(tmp_path, "aB:", key_delay="0.05")
    sleeps = _sleeps(tmp_path)
    assert sleeps[0] == 1.0 and sleeps[1] == 7.0  # after Esc, then the wait for the Run box
    per_key = sleeps[2:]
    assert len(per_key) == 3  # one pause after each typed key (not after Esc, Win+R or Enter)
    for keys, pause in zip(sent[2:-1], per_key, strict=True):
        assert pause >= len(keys) * 2 * 0.03 + 0.05 - 1e-9
    assert per_key[1] > per_key[0]  # a shifted key is two keys and waits longer


def test_the_receiver_logs_one_line_per_request(tmp_path: Path) -> None:
    folder = tmp_path / "shots"
    folder.mkdir()
    proc, port = _start_receiver(tmp_path, folder)
    try:
        assert _post(port, "/net", b"ports", "5") == 200
        assert _post(port, "/nope", b"x", "1") == 404
    finally:
        proc.kill()
        proc.wait()
    lines = (tmp_path / f"receiver-{port}.log").read_text(encoding="utf-8").splitlines()
    assert "POST '/net' content-length=5 -> 200" in lines
    assert "POST '/nope' content-length=1 -> 404" in lines


def test_the_command_is_typed_once_more_when_the_task_file_never_arrived(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["probe 20.20.20.21:5000", 4], ["diag files in operon-waa-build", 2]]))
    assert REFUSED in done.stdout + done.stderr, done.stdout + done.stderr
    assert len(_diag_runs(tmp_path)) == 2  # the first try and exactly one retry, though more shots followed
    log = (data / "build-shots" / "shots.log").read_text(encoding="utf-8")
    assert log.count("windows diagnostics") == 2


def test_the_command_is_not_typed_again_when_the_task_file_arrived(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["probe 20.20.20.21:5000", 3], ["diag files in operon-waa-build", 1]],
                                                          FAKE_DIAG_FILE=str(tmp_path / "home" / "waa-data" / "build-shots" / "diag-task.txt")))
    assert REFUSED in done.stdout + done.stderr, done.stdout + done.stderr
    assert len(_diag_runs(tmp_path)) == 1
    assert (data / "build-shots" / "shots.log").read_text(encoding="utf-8").count("windows diagnostics") == 1


# --- KAN-184: collect WAA's server log too, and give up a silent build soon after the diagnostics ---


def _commands() -> list[str]:
    return [_snippet(name) for name in ("DIAG_COMMAND", "DIAG_COMMAND2", "DIAG_COMMAND3")]


def test_every_typed_command_fits_the_run_box_and_every_character_has_a_key() -> None:
    code = _snippet("QMP_TYPE")
    namespace: dict = {}
    exec(code[code.index("PLAIN = "):code.index("plan = ")], namespace)
    for command in _commands():
        assert 0 < len(command) <= 259, len(command)
        assert command.startswith("powershell ") and ' -c "' in command and "\n" not in command and "-InFile" not in command
        assert [ch for ch in command if namespace["keys_for"](ch) is None] == []
        assert command.count('"') == 2  # an inner double quote would be lost on the way into PowerShell
    second, third = _commands()[1:]
    assert r"'['+(gc C:\oem\server.log -Raw -ea 0)+']'" in second and "($u+'srv')" in second
    assert r"'['+(gc C:\oem\WindowsArena_OnLogon_Log.txt -Raw -ea 0)+']'" in second and "($u+'tasklog')" in second
    assert "Get-Command python" in third and "Get-Process python" in third and "($u+'py')" in third
    assert third.endswith('Start-ScheduledTask WindowsArena_OnLogon"') and "-NoProfile" not in third
    # A client's default execution policy refuses to load $PROFILE; WAA's logon task runs with Bypass.
    assert third.startswith('powershell -ep Bypass -c "')


def test_the_diag_receiver_also_writes_the_server_log_task_log_and_python_paths(tmp_path: Path) -> None:
    folder = tmp_path / "shots"
    folder.mkdir()
    proc, port = _start_receiver(tmp_path, folder)
    try:
        for path in ("/srv", "/tasklog", "/py"):
            assert _post(port, path, b"[]", "2") == 200
            assert (folder / f"diag-{path[1:]}.txt").read_bytes() == b"[]"
        assert _post(port, "/other", b"x", "1") == 404
        assert len(list(folder.iterdir())) == 3
    finally:
        proc.kill()
        proc.wait()


def test_windows_diag_types_all_three_commands_in_order(tmp_path: Path) -> None:
    _start_setup(tmp_path)
    done = _waa_sh(tmp_path, "start", FAKE_CONTAINER_UP="1", START_WAIT="1", START_POLL="0.2", DIAG_SETTLE="0",
                   DIAG_REPLY_WAIT="0")
    assert done.returncode != 0
    docker = (tmp_path / "docker.log").read_text(encoding="utf-8")
    places = [docker.index(f"{command} 0.05 8\n") for command in _commands()]
    assert places == sorted(places) and places[-1] < docker.rindex('"screendump"')


def test_a_silent_server_after_the_diagnostics_ends_the_build_early(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    (data / "golden").mkdir()
    (data / "golden" / ".operon-golden").write_text("old", encoding="utf-8")
    # 137 is what `docker run` returns when its container is removed, the same status as the 170-minute limit's kill.
    done = _waa_sh(tmp_path, "build-image", **_diag_env([], GIVE_UP_AFTER_DIAG="1", FAKE_BUILD_UNTIL_REMOVED="1",
                                                    FAKE_BUILD_STATUS="137", FAKE_BUILD_BOOT="0"))
    out = done.stdout + done.stderr
    assert done.returncode != 0 and "gave up: WAA's server stayed silent 1 minutes after the diagnostics" in out, out
    assert "170-minute" not in out
    assert "removed while running" in (tmp_path / "docker.log").read_text(encoding="utf-8")
    assert (data / "build-shots" / "gave-up").read_text(encoding="utf-8").startswith("gave up: ")
    log = (data / "build-shots" / "shots.log").read_text(encoding="utf-8")
    assert log.index("windows diagnostics") < log.index("gave up: ")
    assert (data / "golden" / ".operon-golden").read_text(encoding="utf-8") == "old"


def test_a_give_up_whose_container_cannot_be_removed_keeps_the_time_limit_message(tmp_path: Path) -> None:
    # The container stays up, so the build really ends at its time limit (124 here): the gave-up marker is taken back.
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["could not remove operon-waa-build", 1]], GIVE_UP_AFTER_DIAG="0",
                                                    REMOVE_RECHECK="0", FAKE_RM_FAILS="1", FAKE_INSPECT_EXISTS="99",
                                                    FAKE_BUILD_STATUS="124", FAKE_BUILD_BOOT="0"))
    out = done.stdout + done.stderr
    assert done.returncode != 0 and "170-minute" in out and "::error::gave up" not in out, out
    assert not (data / "build-shots" / "gave-up").exists()
    assert "could not remove operon-waa-build" in (data / "build-shots" / "shots.log").read_text(encoding="utf-8")


def test_a_container_that_cannot_be_removed_still_gets_screenshots_until_its_time_limit(tmp_path: Path) -> None:
    """After a failed give-up the build runs on to its 170-minute limit: the loop keeps taking screenshots, and does not
    try to give up again."""
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["could not remove operon-waa-build", 1],
                                                     ["screenshot in operon-waa-build", 6]], GIVE_UP_AFTER_DIAG="0",
                                                    REMOVE_RECHECK="0", FAKE_RM_FAILS="1", FAKE_INSPECT_EXISTS="99",
                                                    FAKE_BUILD_STATUS="124", FAKE_BUILD_BOOT="0"))
    assert done.returncode != 0 and "170-minute" in done.stdout + done.stderr
    log = (data / "build-shots" / "shots.log").read_text(encoding="utf-8")
    after = log.split("could not remove operon-waa-build", 1)[1]
    assert "screenshot in operon-waa-build" in after, log
    assert log.count("gave up: WAA's server stayed silent") == 1, log


def test_only_the_tail_of_a_long_diag_file_goes_into_the_job_log(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    _old_golden(data)
    bin_dir = _fake_bin(tmp_path)
    docker = bin_dir / "docker"
    docker.write_text(docker.read_text(encoding="utf-8").replace(
        'if os.environ.get("FAKE_BUILD_BOOT") == "1":',
        'open(os.path.join(dict(mounts)["/shots"], "diag-log.txt"), "w").write("".join("line %d\\n" % i for i in range(1, 21)))\n'
        '    if os.environ.get("FAKE_BUILD_BOOT") == "1":', 1), encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1", DIAG_PRINT_LINES="5")
    lines = done.stdout.splitlines()
    assert "----- diag-log.txt (last 5 of 20 lines; the whole file is in the artifact)" in lines, done.stdout
    assert "| line 20" in lines and "| line 16" in lines and "| line 15" not in lines
    _assert_refused(done, data)


@pytest.mark.parametrize("looks_before_gone", [0, 1])
def test_a_give_up_whose_rm_fails_but_whose_container_goes_is_still_a_give_up(tmp_path: Path,
                                                                               looks_before_gone: int) -> None:
    """rm can fail with "removal already in progress": the container being gone decides, at once or at the second look."""
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([], GIVE_UP_AFTER_DIAG="0", REMOVE_RECHECK="0",
                                                    FAKE_BUILD_UNTIL_REMOVED="1", FAKE_RM_FAILS="1",
                                                    FAKE_INSPECT_EXISTS=str(looks_before_gone),
                                                    FAKE_BUILD_STATUS="137", FAKE_BUILD_BOOT="0"))
    out = done.stdout + done.stderr
    assert done.returncode != 0 and "gave up: WAA's server stayed silent" in out and "170-minute" not in out, out
    assert (data / "build-shots" / "gave-up").exists()
    assert "could not remove" not in (data / "build-shots" / "shots.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("status", ["0", "127"])
def test_a_build_that_finished_as_it_was_given_up_on_is_not_called_given_up(tmp_path: Path, status: str) -> None:
    data = _with_iso(tmp_path)
    _old_golden(data)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([], GIVE_UP_AFTER_DIAG="0", FAKE_BUILD_UNTIL_REMOVED="1",
                                                    FAKE_BUILD_STATUS=status))
    assert (data / "build-shots" / "gave-up").exists()  # the give-up did race the finished build
    assert "::error::gave up" not in done.stdout + done.stderr
    _assert_refused(done, data)  # still not installed: the diagnostics ran


@pytest.mark.parametrize("status", ["127", "137"])
def test_the_diagnostics_evidence_is_printed_to_the_job_log_before_the_build_stops(tmp_path: Path, status: str) -> None:
    data = _with_iso(tmp_path)
    _old_golden(data)
    task = data / "build-shots" / "diag-task.txt"
    bin_dir = _fake_bin(tmp_path)
    docker = bin_dir / "docker"
    # Windows posts a log whose lines look like GitHub workflow commands, and no newline at the end.
    docker.write_text(docker.read_text(encoding="utf-8").replace(
        'open(os.environ["FAKE_DIAG_FILE"], "w").close()',
        'open(os.environ["FAKE_DIAG_FILE"], "w").write("LastTaskResult : 1\\n::error::from windows\\nok\\r::add-mask::x\\n##[error]x")\n'
        '    open(os.environ["FAKE_DIAG_FILE"].replace("task", "py-2"), "w").write("python.exe")', 1), encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["diag files in operon-waa-build", 1]], FAKE_DIAG_FILE=str(task),
                                                        FAKE_BUILD_STATUS=status))
    assert done.returncode != 0, done.stdout
    lines = done.stdout.splitlines()
    for line in ("----- shots.log", "----- diag-task.txt", "| LastTaskResult : 1", "| ::error::from windows",
                 "| ## [error]x", "| ok ::add-mask::x", "----- diag-py-2.txt", "| python.exe"):
        assert line in lines, line
    assert any(line.startswith("| ") and "windows diagnostics: starting the receiver" in line for line in lines)
    assert not [line for line in lines if line.lstrip().startswith("::") or "##[" in line]
    # The runner also ends a line at a lone carriage return (.NET ReadLine), so no \r may reach the job log.
    assert "\r" not in done.stdout


def test_diag_files_alone_still_refuse_the_image(tmp_path: Path) -> None:
    """shots.log is the usual sign the diagnostics ran; a diag file is one too."""
    data = _with_iso(tmp_path)
    _old_golden(data)
    bin_dir = _fake_bin(tmp_path)
    docker = bin_dir / "docker"
    docker.write_text(docker.read_text(encoding="utf-8").replace(
        'if os.environ.get("FAKE_BUILD_BOOT") == "1":',
        'open(os.path.join(dict(mounts)["/shots"], "diag-log.txt"), "w").write("setup log")\n'
        '    if os.environ.get("FAKE_BUILD_BOOT") == "1":', 1), encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    _assert_refused(done, data)
    assert "| setup log" in done.stdout.splitlines()


def test_a_server_that_answered_once_is_remembered(tmp_path: Path) -> None:
    """entry.sh shuts Windows down after the answer, so every later probe fails on a good build too."""
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["probe 20.20.20.21:5000", 4]], GIVE_UP_AFTER_DIAG="0",
                                                    FAKE_PROBE_CODE="200", FAKE_PROBE_EXIT="0", FAKE_PROBE_ONCE="1"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert (data / "golden" / "windows.boot").exists()
    assert not (data / "build-shots" / "gave-up").exists() and _diag_runs(tmp_path) == []
    log = (data / "build-shots" / "shots.log").read_text(encoding="utf-8")
    assert log.count("http 200") == 1 and "curl exit 7, http 000" in log


def test_the_diag_receiver_keeps_the_first_post_when_a_retry_posts_again(tmp_path: Path) -> None:
    folder = tmp_path / "shots"
    folder.mkdir()
    proc, port = _start_receiver(tmp_path, folder)
    try:
        assert _post(port, "/log", b"first", "5") == 200
        assert _post(port, "/log", b"second", "6") == 200
        assert _post(port, "/log", b"third", "5") == 409
        assert (folder / "diag-log.txt").read_bytes() == b"first"
        assert (folder / "diag-log-2.txt").read_bytes() == b"second"
        assert sorted(p.name for p in folder.iterdir()) == ["diag-log-2.txt", "diag-log.txt"]
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.parametrize("env", [
    {"FAKE_PROBE_CODE": "200", "FAKE_PROBE_EXIT": "0"},
    # Answered between two shots: Windows is already shutting down, only entry_setup.sh's line tells.
    {"FAKE_LOGS": "VM is up and running, and the Windows Arena Server is ready to use!"},
])
def test_a_server_that_answered_is_never_given_up_on(tmp_path: Path, env: dict[str, str]) -> None:
    data = _with_iso(tmp_path)
    done = _waa_sh(tmp_path, "build-image", **_diag_env([["probe 20.20.20.21:5000", 4]], GIVE_UP_AFTER_DIAG="0", **env))
    assert done.returncode == 0, done.stdout + done.stderr
    assert (data / "golden" / "windows.boot").exists()
    assert not (data / "build-shots" / "gave-up").exists() and _diag_runs(tmp_path) == []


def test_an_earlier_runs_gave_up_marker_is_cleared(tmp_path: Path) -> None:
    data = _with_iso(tmp_path)
    (data / "build-shots").mkdir()
    (data / "build-shots" / "gave-up").write_text("gave up: earlier", encoding="utf-8")
    done = _waa_sh(tmp_path, "build-image", FAKE_BUILD_STATUS="127", FAKE_BUILD_BOOT="1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (data / "build-shots" / "gave-up").exists()


def test_the_defaults_give_up_inside_the_shot_loop_and_well_before_the_limit() -> None:
    text = _script()
    after, give_up = (int(re.search(rf'^{name}="\$\{{{name}:-(\d+)\}}"$', text, re.M).group(1))
                      for name in ("DIAG_AFTER", "GIVE_UP_AFTER_DIAG"))
    assert (after, give_up) == (3600, 1500)
    assert after + give_up < 30 * 600 and after + give_up < 170 * 60
    assert "timeout -k 2m 170m " in text
