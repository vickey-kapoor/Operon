"""One-job runners for the benchmark VMs (KAN-195; OSWorld on Google Cloud, KAN-224).

Offline: the workflow files are parsed, and jit-runner.sh runs against stub `curl`, `az` and `gcloud` on PATH.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
JIT = ROOT / "scripts" / "bench-runners" / "jit-runner.sh"

CONFIG = "ZmFrZS1qaXQtY29uZmln+/0="  # base64, as GitHub returns it
TOKEN = "ghp_faketoken123"
LABEL = "operon-osworld-123-1"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_no_job_uses_a_static_self_hosted_label() -> None:
    """A bench job asks for its run's own label, never the lasting `operon-*` labels or `self-hosted`."""
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for job_id, job in (_load(path.name).get("jobs") or {}).items():
            runs_on = json.dumps(job.get("runs-on", ""))
            where = f"{path.name}:{job_id}"
            assert "self-hosted" not in runs_on, where
            if "operon" in runs_on:
                assert "runner_label" in runs_on, where


def test_fork_pr_guard_workflow_is_gone() -> None:
    assert "fork-pr-guard.yml" not in {path.name for path in WORKFLOWS.iterdir()}


needs_bash = pytest.mark.skipif(
    # These scripts only run on GitHub's Linux runners. (macOS's bash 3.2 also exits 0 on some refusals, and
    # Windows "bash" can be WSL's launcher with no distro installed.)
    sys.platform != "linux" or shutil.which("bash") is None or shutil.which("jq") is None,
    reason="needs a Linux bash and jq"
)


@pytest.fixture
def stubs(tmp_path: Path) -> dict:
    """PATH with a fake curl (GitHub API), az and gcloud; every call is logged."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.log"
    script_copy = tmp_path / "vm-script"
    runners = {
        "runners": [
            {"id": 1, "name": "old-lasting", "labels": [{"name": "self-hosted"}, {"name": "operon-osworld"}]},
            {"id": 2, "name": "other", "labels": [{"name": "operon-osworld-9-1"}]},
            {"id": 3, "name": LABEL, "status": "online", "labels": [{"name": LABEL}]},
            # Leftovers of the same VM (KAN-289): only an offline, not busy runner named "<static>-..." is deleted.
            {"id": 4, "name": "operon-osworld-100-1-aaa", "status": "offline", "busy": False, "labels": [{"name": "operon-osworld-100-1-aaa"}]},
            {"id": 5, "name": "operon-osworld-101-1-bbb", "status": "offline", "labels": [{"name": "operon-osworld-101-1-bbb"}]},
            {"id": 6, "name": "operon-osworld-102-1-ccc", "status": "online", "busy": False, "labels": [{"name": "operon-osworld-102-1-ccc"}]},
            {"id": 7, "name": "operon-osworld-103-1-ddd", "status": "offline", "busy": True, "labels": [{"name": "operon-osworld-103-1-ddd"}]},
            {"id": 8, "name": "operon-desktop-100-1-eee", "status": "offline", "busy": False, "labels": [{"name": "operon-desktop-100-1-eee"}]},
            {"id": 9, "name": "operon-osworldx-1", "status": "offline", "busy": False, "labels": [{"name": "operon-osworldx-1"}]},
        ]
    }
    (tmp_path / "runners.json").write_text(json.dumps(runners))
    curl = f"""#!/bin/bash
echo "curl $*" >> "{calls}"
method=GET; url=""; body=""
while [ $# -gt 0 ]; do
  case "$1" in
    -X) method="$2"; shift;;
    -d) body="$2"; shift;;
    -H) case "$2" in @*) cat "${{2#@}}" >> "{calls}.auth";; esac; shift;;
    https://*) url="$1";;
  esac
  shift
done
echo "$method $url $body" >> "{calls}.api"
case "$method $url" in
  "DELETE "*)
    if [ -n "${{FAKE_DELETE_FAIL-}}" ]; then echo "curl: (22) 422" >&2; exit 22; fi;;
  "POST "*registration-token)
    if [ -n "${{FAKE_REG_FAIL-}}" ]; then echo "curl: (22) 403" >&2; exit 22; fi
    echo '{{"token": "REGISTRATION-SECRET", "expires_at": "2099-01-01T00:00:00Z"}}';;
  "POST "*generate-jitconfig) touch "{tmp_path}/minted"; echo '{{"runner": {{"id": 3}}, "encoded_jit_config": "'"${{FAKE_CONFIG}}"'"}}';;
  "GET "*actions/runners*)
    page=1; case "$url" in *"&page="*) page="${{url##*&page=}}"; page="${{page%%&*}}";; esac
    if [ -n "${{FAKE_EMPTY_BODY-}}" ]; then echo '{{}}'; exit 0; fi
    if [ -n "${{FAKE_ALWAYS_FULL-}}" ]; then jq -nc '{{runners: [range(100) | {{id: ., name: ("x" + tostring), status: "online", labels: []}}]}}'; exit 0; fi
    if [ -e "{tmp_path}/minted" ] && [ -n "${{FAKE_FAIL_AFTER_MINT-}}" ]; then echo "curl: (22) 502" >&2; exit 22; fi
    # FAKE_LIST_FAIL: "all" fails every list call, a number fails only that page (like a 403 or 502 under curl -f).
    if [ "${{FAKE_LIST_FAIL-}}" = all ] || [ "${{FAKE_LIST_FAIL-}}" = "$page" ]; then echo "curl: (22) The requested URL returned error: 502" >&2; exit 22; fi
    jq -c --argjson p "$page" '{{runners: .runners[($p-1)*100 : $p*100]}}' "{tmp_path}/runners.json";;
esac
"""
    az = f"""#!/bin/bash
echo "az $*" >> "{calls}"
while [ $# -gt 0 ]; do
  if [ "$1" = "--scripts" ]; then cp "${{2#@}}" "{script_copy}"; fi
  shift
done
echo "${{FAKE_AZ_OUTPUT-operon-jit-runner-started {LABEL}}}"
"""
    # FAKE_GCLOUD_FAIL names a gcloud verb (add-metadata, remove-metadata) that fails.
    gcloud = f"""#!/bin/bash
echo "gcloud $*" >> "{calls}"
verb="$3"
while [ $# -gt 0 ]; do
  if [ "$1" = "--metadata-from-file" ]; then cp "${{2#operon-jit-script=}}" "{script_copy}"; fi
  shift
done
if [ "$verb" = "${{FAKE_GCLOUD_FAIL-}}" ]; then echo "gcloud failed" >&2; exit 1; fi
"""
    for name, body in (("curl", curl), ("az", az), ("gcloud", gcloud)):
        path = bin_dir / name
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return {"bin": bin_dir, "calls": calls, "script": script_copy}


def _run(stubs: dict, *args: str, **env: str) -> subprocess.CompletedProcess:
    full_env = {
        "PATH": f"{stubs['bin']}:{os.environ['PATH']}",
        "GH_ADMIN_TOKEN": TOKEN,
        "GH_REPO": "owner/repo",
        "RESOURCE_GROUP": "rg",
        "VM_NAME": "vm",
        "FAKE_CONFIG": CONFIG,
        **env,
    }
    return subprocess.run(["bash", str(JIT), *args], env=full_env, capture_output=True, text=True, check=False)


def _api_calls(stubs: dict) -> list[str]:
    path = Path(f"{stubs['calls']}.api")
    return path.read_text().splitlines() if path.exists() else []


def _deleted_ids(stubs: dict) -> list[str]:
    return [call.split()[1].rsplit("/", 1)[1] for call in _api_calls(stubs) if call.startswith("DELETE")]


@needs_bash
def test_start_linux_mints_and_delivers_the_config_without_any_cleanup(stubs: dict) -> None:
    result = _run(stubs, "start", "linux", LABEL)
    assert result.returncode == 0, result.stderr
    assert TOKEN not in result.stdout + result.stderr
    assert f"::add-mask::{CONFIG}" in result.stdout
    assert "online" in result.stdout  # waited for the runner to come online

    mint = next(call for call in _api_calls(stubs) if "generate-jitconfig" in call)
    body = json.loads(mint.split(" ", 2)[2])
    assert body == {"name": LABEL, "runner_group_id": 1, "labels": [LABEL], "work_folder": "_work"}
    # `start` deletes nothing and lists nothing but the wait's polls: the cleanup is its own subcommand (KAN-289).
    assert _deleted_ids(stubs) == []
    api = _api_calls(stubs)
    assert not any(call.startswith("GET") for call in api[: api.index(mint)])  # no listing before the mint
    assert not any("registration-token" in call for call in api)

    script = stubs["script"].read_text()
    assert script.startswith(f"JIT_CONFIG='{CONFIG}'\nRUNNER_LABEL='{LABEL}'\n")
    assert "systemd-run" in script  # the vm-linux.sh template follows the two lines
    calls = Path(stubs["calls"]).read_text()
    assert "RunShellScript" in calls
    assert CONFIG not in calls  # the config travels in a file, not in a command line
    # The token reaches curl through a header file, never in its arguments.
    assert TOKEN not in calls
    assert TOKEN in Path(f"{stubs['calls']}.auth").read_text()


@needs_bash
def test_start_windows_uses_the_powershell_template(stubs: dict) -> None:
    label = LABEL  # the stub GitHub knows this runner (online)
    result = _run(stubs, "start", "windows", label)
    assert result.returncode == 0, result.stderr
    script = stubs["script"].read_text()
    assert script.startswith(f"$JitConfig = '{CONFIG}'\n$RunnerLabel = '{label}'\n")
    assert ".jitconfig" in script
    assert "RunPowerShellScript" in Path(stubs["calls"]).read_text()


@needs_bash
@pytest.mark.parametrize("bad", ["abc def", "abc'def", "", "abc;rm -rf /", "null"])
def test_start_rejects_a_config_that_is_not_plain_base64(stubs: dict, bad: str) -> None:
    result = _run(stubs, "start", "linux", LABEL, FAKE_CONFIG=bad)
    assert result.returncode != 0
    assert "::add-mask::" not in result.stdout  # only a valid config is masked
    assert not stubs["script"].exists()  # nothing reached the VM
    assert _deleted_ids(stubs) == []
    assert TOKEN not in result.stdout + result.stderr


def _get_calls(stubs: dict) -> list[str]:
    return [call for call in _api_calls(stubs) if call.startswith("GET")]


def _probed(stubs: dict) -> bool:
    return any("registration-token" in call for call in _api_calls(stubs))


def _more_runners(stubs: dict, count: int = 100) -> None:
    """Put `count` online filler runners in front of the list, so the real ones move to page 2."""
    path = stubs["calls"].parent / "runners.json"
    runners = json.loads(path.read_text())
    filler = [{"id": 100 + i, "name": f"filler-{i}", "status": "online", "labels": [{"name": f"filler-{i}"}]} for i in range(count)]
    runners["runners"] = filler + runners["runners"]
    path.write_text(json.dumps(runners))


@needs_bash
def test_cleanup_deletes_the_old_lasting_runner_and_the_offline_leftovers_of_this_vm_with_one_listing(stubs: dict) -> None:
    # KAN-289: the next run removes a runner whose job never started. Deleted: the lasting runner (1) and the offline,
    # not busy "operon-osworld-*" leftovers (4, 5). Not the online one (6), the busy one (7), another prefix (8, and 9:
    # "operon-osworldx-" is not "operon-osworld-"), nor the online runner of the run itself (3).
    result = _run(stubs, "cleanup", "operon-osworld")
    assert result.returncode == 0, result.stderr
    assert _deleted_ids(stubs) == ["1", "4", "5"]
    assert len(_get_calls(stubs)) == 1  # the runners are listed once
    assert TOKEN not in result.stdout + result.stderr


@needs_bash
def test_cleanup_proves_the_token_can_register_runners_and_never_prints_what_it_gets(stubs: dict) -> None:
    # A read-only token can list but not delete or register; without the probe it would fail at the mint, after the VM
    # started. cleanup asks for a registration token (and drops it) first, so it fails before the VM starts.
    result = _run(stubs, "cleanup", "operon-osworld")
    assert result.returncode == 0, result.stderr
    api = _api_calls(stubs)
    kinds = ["list" if c.startswith("GET") else "probe" if "registration-token" in c else "delete" for c in api]
    assert kinds == ["list", "probe", "delete", "delete", "delete"], api  # listing, then the probe, then the deletes
    assert "REGISTRATION-SECRET" not in result.stdout + result.stderr


@needs_bash
def test_cleanup_fails_when_the_token_cannot_register_runners(stubs: dict) -> None:
    result = _run(stubs, "cleanup", "operon-osworld", FAKE_REG_FAIL="1")
    assert result.returncode != 0
    assert "the runner token cannot register runners (needs Administration: read and write)" in result.stderr
    assert "REGISTRATION-SECRET" not in result.stdout + result.stderr
    api = _api_calls(stubs)
    assert [c.startswith("GET") for c in api] == [True, False] and "registration-token" in api[1], api
    assert _deleted_ids(stubs) == []  # a read-only token: no DELETE call at all, so no 403 warnings
    assert "could not delete" not in result.stderr


@needs_bash
def test_cleanup_deletes_the_old_lasting_runner_even_when_it_is_online_and_busy(stubs: dict) -> None:
    path = stubs["calls"].parent / "runners.json"
    runners = json.loads(path.read_text())
    runners["runners"][0].update(status="online", busy=True)
    path.write_text(json.dumps(runners))
    result = _run(stubs, "cleanup", "operon-osworld")
    assert result.returncode == 0, result.stderr
    assert "1" in _deleted_ids(stubs)  # GitHub refuses a busy one (the delete only warns); the script still tries


@needs_bash
def test_cleanup_fails_with_one_clear_line_when_a_runner_cannot_be_read(stubs: dict) -> None:
    path = stubs["calls"].parent / "runners.json"
    runners = json.loads(path.read_text())
    runners["runners"][1]["labels"] = None
    path.write_text(json.dumps(runners))
    result = _run(stubs, "cleanup", "operon-osworld")
    assert result.returncode != 0
    assert "::error::could not read the runner list" in result.stderr
    assert "jq:" not in result.stderr  # no raw jq error
    assert _deleted_ids(stubs) == []
    assert not _probed(stubs)


VM_LOCK = {"group": "gcp-osworld-vm", "cancel-in-progress": False}
SHARED_START = "osworld-vm-start.yml"


def _vm_starters(folder: Path) -> dict[str, dict]:
    """Every workflow that calls the shared start or starts the VM itself. The shared start is left out: a group on a
    called workflow would wait on its own caller."""
    found = {}
    for path in sorted([*folder.glob("*.yml"), *folder.glob("*.yaml")]):
        wf = yaml.safe_load(path.read_text(encoding="utf-8"))
        jobs = wf["jobs"].values()
        calls = any(str(job.get("uses", "")).split("@")[0].endswith(f"/{SHARED_START}") for job in jobs)
        starts = any("gcloud compute instances start " in str(step.get("run", ""))
                     for job in jobs for step in job.get("steps", []))
        if path.name != SHARED_START and (calls or starts):
            found[path.name] = wf
    return found


def _unlocked(folder: Path) -> list[str]:
    return [name for name, wf in _vm_starters(folder).items() if wf.get("concurrency") != VM_LOCK]


def test_one_osworld_run_is_on_the_vm_at_a_time() -> None:
    # The cleanup deletes offline leftovers by name; that is safe only while no second run is starting its own runner.
    starters = set(_vm_starters(WORKFLOWS))
    assert {"osworld-bench.yml", "osworld-v2-bench.yml", "waa-bench.yml", "osworld-full-bench.yml",
            "sanity.yml"} <= starters  # the scan finds them
    assert _unlocked(WORKFLOWS) == []
    assert _load("benchmark.yml")["jobs"]["batch-osworld"]["strategy"]["max-parallel"] == 1


@pytest.mark.parametrize("job", [
    {"uses": "./.github/workflows/osworld-vm-start.yml"},
    {"runs-on": "ubuntu-latest", "steps": [{"run": 'gcloud compute instances start "$VM_NAME" --zone z'}]},
])
def test_a_new_vm_starter_with_no_lock_is_caught(tmp_path: Path, job: dict) -> None:
    made_up = tmp_path / "made-up.yml"
    made_up.write_text(yaml.safe_dump({"jobs": {"start-vm": job}}), encoding="utf-8")
    assert _unlocked(tmp_path) == ["made-up.yml"]
    made_up.write_text(yaml.safe_dump({"concurrency": VM_LOCK, "jobs": {"start-vm": job}}), encoding="utf-8")
    assert _unlocked(tmp_path) == []


@needs_bash
def test_cleanup_for_another_static_label_leaves_this_vms_leftovers_alone(stubs: dict) -> None:
    result = _run(stubs, "cleanup", "operon-desktop")
    assert result.returncode == 0, result.stderr
    assert _deleted_ids(stubs) == ["8"]


@needs_bash
def test_cleanup_warns_and_goes_on_when_a_delete_fails(stubs: dict) -> None:
    result = _run(stubs, "cleanup", "operon-osworld", FAKE_DELETE_FAIL="1")
    assert result.returncode == 0, result.stderr
    assert "could not delete runner 4" in result.stderr
    assert _deleted_ids(stubs) == ["1", "4", "5"]  # every delete was tried


@needs_bash
def test_cleanup_and_start_read_every_page_of_runners(stubs: dict) -> None:
    # KAN-289: GitHub lists 100 runners a page; the leftovers and this run's own runner are on page 2.
    _more_runners(stubs)
    cleaned = _run(stubs, "cleanup", "operon-osworld")
    assert cleaned.returncode == 0, cleaned.stderr
    assert _deleted_ids(stubs) == ["1", "4", "5"]
    assert any("page=2" in call for call in _get_calls(stubs))
    started = _run(stubs, "start", "linux", LABEL, RUNNER_ONLINE_TIMEOUT="2", RUNNER_POLL_INTERVAL="1")
    assert started.returncode == 0, started.stderr  # wait_online found the runner on page 2 too


@needs_bash
@pytest.mark.parametrize("fail", ["all", "2"])
def test_cleanup_fails_when_the_runner_list_fails(stubs: dict, fail: str) -> None:
    # A first paging version of this script ran list_runners inside $(...), where set -e is off, so a failed page looked
    # like an empty list and the cleanup was skipped. (The pre-KAN-289 script had no paging: it minted first and failed loudly at its own cleanup.)
    # Now a failed page fails the cleanup, so the workflow stops before the VM starts, and nothing is deleted.
    _more_runners(stubs)
    result = _run(stubs, "cleanup", "operon-osworld", FAKE_LIST_FAIL=fail)
    assert result.returncode != 0
    assert "could not list the runners" in result.stderr
    assert _deleted_ids(stubs) == []  # nothing deleted from half a list
    assert not _probed(stubs)  # a failed listing stops before the probe
    # One call on the first failing page, not a run to page 100: "all" fails page 1, "2" fails the second page.
    assert len(_get_calls(stubs)) == (1 if fail == "all" else 2)


@needs_bash
def test_cleanup_fails_when_the_answer_has_no_runner_list(stubs: dict) -> None:
    # A 200 answer such as {} (no "runners") is not an empty list: it fails, it does not skip the cleanup.
    result = _run(stubs, "cleanup", "operon-osworld", FAKE_EMPTY_BODY="1")
    assert result.returncode != 0
    assert "::error::GitHub returned no runner list (page 1)" in result.stderr
    assert _deleted_ids(stubs) == []
    assert not _probed(stubs)
    assert len(_get_calls(stubs)) == 1


@needs_bash
def test_cleanup_with_no_runners_still_proves_the_token_and_deletes_nothing(stubs: dict) -> None:
    # An empty list is a valid answer: nothing to delete, but the token's permission is still proven.
    (stubs["calls"].parent / "runners.json").write_text(json.dumps({"runners": []}))
    result = _run(stubs, "cleanup", "operon-osworld")
    assert result.returncode == 0, result.stderr
    assert len(_get_calls(stubs)) == 1
    assert sum("registration-token" in call for call in _api_calls(stubs)) == 1
    assert _deleted_ids(stubs) == []


@needs_bash
def test_cleanup_fails_instead_of_working_from_a_partial_list_at_the_page_cap(stubs: dict) -> None:
    # Every page is full: after 100 pages the list may not be complete, so cleanup stops before it deletes anything.
    result = _run(stubs, "cleanup", "operon-osworld", FAKE_ALWAYS_FULL="1")
    assert result.returncode != 0
    assert "::error::10000 or more runners" in result.stderr
    assert len(_get_calls(stubs)) == 100
    assert _deleted_ids(stubs) == []


@needs_bash
def test_cleanup_needs_one_valid_label(stubs: dict) -> None:
    no_label = _run(stubs, "cleanup")
    assert no_label.returncode == 2
    assert "usage:" in no_label.stderr and "cleanup <static-label>" in no_label.stderr
    bad = _run(stubs, "cleanup", "Bad Label")
    assert bad.returncode != 0
    assert "runner label must be lowercase letters, digits and dashes" in bad.stderr
    assert _api_calls(stubs) == []


@needs_bash
def test_wait_online_costs_one_request_per_poll_when_the_list_fails(stubs: dict) -> None:
    # Every list call fails after the mint: one request per poll, not 100, and the wait ends at the timeout.
    result = _run(stubs, "start", "linux", LABEL, FAKE_FAIL_AFTER_MINT="1",
                  RUNNER_ONLINE_TIMEOUT="3", RUNNER_POLL_INTERVAL="1")
    assert result.returncode != 0
    assert "did not come online" in result.stderr
    assert "listings failed" in result.stderr
    # The reason and the warning are shown once, not at every poll.
    assert result.stderr.count("could not list the runners (page 1)") == 1
    assert result.stderr.count("could not list the runners; will try again") == 1
    api = _api_calls(stubs)
    mint = next(i for i, call in enumerate(api) if "generate-jitconfig" in call)
    polls = [call for call in api[mint + 1:] if call.startswith("GET")]
    # Measured: 4 polls (t = 0, 1, 2, 3 s) on every run. The bound is 3 times that and far below the 100 of a page loop.
    assert 3 <= len(polls) <= 12


@needs_bash
def test_wait_online_counts_a_runner_found_before_a_failed_page(stubs: dict) -> None:
    # The new runner is online on page 1 and page 2 fails: it is found, the wait does not fail.
    path = stubs["calls"].parent / "runners.json"
    runners = json.loads(path.read_text())
    runners["runners"].extend({"id": 500 + i, "name": f"pad-{i}", "status": "online", "labels": []} for i in range(100))
    path.write_text(json.dumps(runners))  # more than 100 runners: the new one (id 3) is on page 1, page 2 exists
    result = _run(stubs, "start", "linux", LABEL, FAKE_LIST_FAIL="2", RUNNER_ONLINE_TIMEOUT="2", RUNNER_POLL_INTERVAL="1")
    assert result.returncode == 0, result.stderr
    assert f"runner {LABEL} is online" in result.stdout


@needs_bash
def test_start_rejects_a_bad_label_and_a_vm_that_did_not_start_the_runner(stubs: dict) -> None:
    assert _run(stubs, "start", "linux", "Bad Label").returncode != 0
    failed = _run(stubs, "start", "linux", LABEL, FAKE_AZ_OUTPUT="boom")
    assert failed.returncode != 0
    assert "did not start the runner" in failed.stderr


@needs_bash
def test_start_fails_when_the_runner_never_comes_online(stubs: dict) -> None:
    runners = json.loads((stubs["calls"].parent / "runners.json").read_text())
    runners["runners"][2]["status"] = "offline"
    (stubs["calls"].parent / "runners.json").write_text(json.dumps(runners))
    result = _run(stubs, "start", "linux", LABEL, RUNNER_ONLINE_TIMEOUT="2", RUNNER_POLL_INTERVAL="1")
    assert result.returncode != 0
    assert "did not come online" in result.stderr


GCP = {"VM_CLOUD": "gcp", "GCP_ZONE": "us-central1-a", "GCP_PROJECT": "proj", "RESOURCE_GROUP": ""}


def _gcloud_calls(stubs: dict) -> list[str]:
    path = Path(stubs["calls"])
    return [line for line in path.read_text().splitlines() if line.startswith("gcloud ")] if path.exists() else []


@needs_bash
def test_start_on_google_cloud_delivers_the_script_through_metadata_and_removes_it(stubs: dict) -> None:
    result = _run(stubs, "start", "linux", LABEL, **GCP)
    assert result.returncode == 0, result.stderr
    assert "online" in result.stdout
    script = stubs["script"].read_text()
    assert script.startswith(f"JIT_CONFIG='{CONFIG}'\nRUNNER_LABEL='{LABEL}'\n")
    assert "systemd-run" in script  # the same vm-linux.sh the Azure path sends
    calls = _gcloud_calls(stubs)
    assert len(calls) == 2
    add, remove = calls
    assert add.startswith("gcloud compute instances add-metadata vm --zone us-central1-a --project proj --metadata-from-file operon-jit-script=")
    assert remove == "gcloud compute instances remove-metadata vm --zone us-central1-a --project proj --keys operon-jit-script"
    log = Path(stubs["calls"]).read_text()
    assert CONFIG not in log and TOKEN not in log  # the config travels in a file, never in a command line
    assert "az " not in log
    assert "--log-http" not in log and "--verbosity" not in log


@needs_bash
def test_start_on_google_cloud_removes_the_script_when_the_runner_never_comes_online(stubs: dict) -> None:
    runners = json.loads((stubs["calls"].parent / "runners.json").read_text())
    runners["runners"][2]["status"] = "offline"
    (stubs["calls"].parent / "runners.json").write_text(json.dumps(runners))
    result = _run(stubs, "start", "linux", LABEL, RUNNER_ONLINE_TIMEOUT="1", RUNNER_POLL_INTERVAL="1", **GCP)
    assert result.returncode != 0
    assert "did not come online" in result.stderr
    assert "remove-metadata" in _gcloud_calls(stubs)[-1]


@needs_bash
@pytest.mark.parametrize("verb", ["add-metadata", "remove-metadata"])
def test_start_on_google_cloud_fails_when_a_metadata_call_fails(stubs: dict, verb: str) -> None:
    result = _run(stubs, "start", "linux", LABEL, FAKE_GCLOUD_FAIL=verb, **GCP)
    assert result.returncode != 0
    # The key is taken off even when putting it on failed.
    assert "remove-metadata" in _gcloud_calls(stubs)[-1]
    if verb == "remove-metadata":
        assert "could not remove the runner script" in result.stderr


@needs_bash
def test_start_on_google_cloud_takes_linux_only_and_needs_zone_and_project(stubs: dict) -> None:
    assert _run(stubs, "start", "windows", LABEL, **GCP).returncode != 0
    assert _run(stubs, "start", "linux", LABEL, **{**GCP, "GCP_ZONE": ""}).returncode != 0
    assert _run(stubs, "start", "linux", LABEL, VM_CLOUD="aws").returncode != 0
    assert _gcloud_calls(stubs) == []
    assert not stubs["script"].exists()


@needs_bash
def test_start_on_azure_still_needs_the_resource_group(stubs: dict) -> None:
    result = _run(stubs, "start", "windows", LABEL, RESOURCE_GROUP="")
    assert result.returncode != 0
    assert "RESOURCE_GROUP" in result.stderr


@needs_bash
def test_remove_deletes_the_runner_with_that_name_only(stubs: dict) -> None:
    result = _run(stubs, "remove", LABEL)
    assert result.returncode == 0, result.stderr
    assert _deleted_ids(stubs) == ["3"]
    assert TOKEN not in result.stdout + result.stderr


def test_vm_templates_hand_over_the_config_only_through_a_locked_file() -> None:
    linux = (ROOT / "scripts" / "bench-runners" / "vm-linux.sh").read_text()
    windows = (ROOT / "scripts" / "bench-runners" / "vm-windows.ps1").read_text()
    assert "chmod 600" in linux
    # The runner reads the config from its unit's environment, not from its command line (KAN-224).
    assert "export ACTIONS_RUNNER_INPUT_JITCONFIG; exec ./run.sh'" in linux
    assert "--jitconfig \"" not in linux
    assert "icacls" in windows and "/inheritance:r" in windows
    # On Windows the logon task starts the runner: it reads and deletes that file, and nothing registers a lasting runner.
    setup = (ROOT / "scripts" / "azure-desktop-runner" / "setup-runner.ps1").read_text()
    assert "--jitconfig" in setup
    assert "config.cmd\", \"--unattended" not in setup


def test_workflows_run_the_script_through_bash() -> None:
    """The file is not guaranteed to be executable in every checkout: every call goes through bash."""
    calls = 0
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.lstrip().startswith("#") and "bench-runners/jit-runner.sh" in line:
                calls += 1
                assert "bash scripts/bench-runners/jit-runner.sh" in line, f"{path.name}: {line.strip()}"
    # osworld-vm-start.yml (KAN-511): its cleanup and start. stop-vm no longer removes a leftover runner (it must not read the paid-runs
    # RUNNER_ADMIN_TOKEN, KAN-289); the next run's cleanup does. live-desktop-bench.yml had two more, removed in KAN-287.
    assert calls == 2
    assert os.access(JIT, os.X_OK)


def test_runner_labels_get_a_random_suffix_per_run() -> None:
    text = (WORKFLOWS / "osworld-vm-start.yml").read_text(encoding="utf-8")
    assert "RUNNER_LABEL: ${{ inputs.runner_label }}" in text
    for caller in OSWORLD_CALLERS:  # KAN-471: each caller's check job picks the label
        assert "openssl rand -hex 6" in (WORKFLOWS / caller).read_text(encoding="utf-8"), caller


def test_the_old_live_bench_workflows_are_gone_and_unnamed() -> None:
    # KAN-287: nothing called them since KAN-184; no workflow or doc under .github names them.
    old = ("live-bench.yml", "live-desktop-bench.yml")
    for name in old:
        assert not (WORKFLOWS / name).exists(), name
    github = WORKFLOWS.parent
    for path in github.rglob("*"):
        if path.is_file() and path.suffix in {".yml", ".yaml", ".md"}:
            text = path.read_text(encoding="utf-8")
            for name in old:
                assert name not in text, f"{path} names {name}"


OSWORLD_CALLERS = ["osworld-bench.yml", "osworld-v2-bench.yml", "waa-bench.yml", "osworld-full-bench.yml", "sanity.yml"]


@pytest.mark.parametrize("name", OSWORLD_CALLERS)
def test_osworld_minted_label_starts_with_the_cleanup_argument(name: str) -> None:
    # The cleanup deletes leftovers whose name starts with `<cleanup argument>-`, and the minted runner's name is its
    # label, so the label the workflow mints must start with the cleanup argument, or a leftover would never be found.
    start = [s for job in _load("osworld-vm-start.yml")["jobs"].values() for s in job.get("steps", [])]
    steps = [s for job in _load(name)["jobs"].values() for s in job.get("steps", [])]
    cleanup = [s["run"] for s in start if "jit-runner.sh cleanup" in s.get("run", "")]
    labels = [s["run"] for s in steps if s.get("id") == "label"]
    assert len(cleanup) == 1 and len(labels) == 1
    static = cleanup[0].split()[-1]
    assert f"label={static}-" in labels[0]
