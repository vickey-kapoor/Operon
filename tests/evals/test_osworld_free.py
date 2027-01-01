"""The $0 OSWorld probe (KAN-249): no Docker, no KVM, no OSWorld needed."""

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

from evals import osworld_free, osworld_v2
from tests.ci.test_sweep_condition import evaluate


def _clock():
    ticks = iter(range(0, 100000, 5))
    return lambda: float(next(ticks))


class _Docker:
    """Records every docker call; `docker logs` answers with canned text."""

    def __init__(self, run_code: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.run_code = run_code

    def __call__(self, args, **kw):
        self.calls.append(list(args))
        verb = args[1]
        code = self.run_code if verb == "run" else 0
        text = {"logs": "qemu: booting\n", "stats": "{\"CPU\":\"380%\"}"}.get(verb, "")
        return subprocess.CompletedProcess(args, code, stdout=text, stderr="")


def _answers(*replies):
    it = iter(replies)
    return lambda url: next(it, replies[-1])


def _probe(tmp_path: Path, fetch, docker=None, **kw):
    docker = docker or _Docker()
    result = osworld_free.probe(
        tmp_path, tmp_path / "probe.json", ensure_image=lambda repo: "/vm/Ubuntu.qcow2", run=docker, fetch=fetch,
        kvm=lambda: {"exists": True, "read_write": True}, disk=lambda: 42.0, load=lambda: "1.00 0.50 0.20 1/100 9",
        clock=_clock(), sleep=lambda s: None, **kw)
    return result, docker


def test_boot_times_are_recorded_and_the_container_is_left_for_the_workflow(tmp_path: Path) -> None:
    result, docker = _probe(tmp_path, _answers((0, 0), (200, 9_000), (200, 9_000), (200, 450_000)))
    saved = json.loads((tmp_path / "probe.json").read_text(encoding="utf-8"))
    assert saved == result
    assert result["ok"] is True and result["desktop_ready"] is True
    assert result["first_response_seconds"] == 10.0 and result["desktop_seconds"] == 20.0
    assert result["kvm"]["read_write"] is True and result["loadavg"].startswith("1.00")
    assert not any(c[1] in ("logs", "rm") for c in docker.calls)
    run_call = next(c for c in docker.calls if c[1] == "run")
    assert run_call[-1] == "happysixd/osworld-docker@" + osworld_free.IMAGE_DIGEST and "osworld-free-probe" in run_call
    assert f"{os.path.abspath('/vm/Ubuntu.qcow2')}:/System.qcow2:ro" in run_call and "5000:5000" in run_call
    assert "DISK_SIZE=32G" in run_call and "RAM_SIZE=4G" in run_call and "CPU_CORES=4" in run_call
    assert "NET_ADMIN" in run_call


def test_a_timeout_writes_the_logs_samples_and_exits_non_zero(tmp_path: Path, capsys) -> None:
    docker = _Docker()

    def fake_probe(repo: Path, out: Path, boot_timeout_s: float):
        return osworld_free.probe(repo, out, ensure_image=lambda r: "/vm/x.qcow2", run=docker,
                                  fetch=lambda url: (0, 0), kvm=lambda: {}, disk=lambda: 1.0, load=lambda: "0 0 0",
                                  clock=_clock(), sleep=lambda s: None, boot_timeout_s=boot_timeout_s)

    out = tmp_path / "probe.json"
    code = osworld_free.main(["--probe", "--osworld-repo", str(tmp_path), "--boot-timeout", "200", "--out", str(out)],
                             probe_fn=fake_probe)
    assert code == 1
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["ok"] is False and "within 200 s" in saved["error"]
    assert saved["boot_timeout_s"] == 200.0
    assert saved["docker_logs_tail"] == "qemu: booting"
    assert (tmp_path / "probe-docker-tail.log").read_text(encoding="utf-8").strip() == "qemu: booting"
    assert len(saved["samples"]) >= 2 and "380%" in saved["samples"][0]["docker_stats"]
    assert ["docker", "logs", "--tail", "200", "osworld-free-probe"] in docker.calls
    assert "probe failed" in capsys.readouterr().err


def test_a_small_screenshot_is_not_a_drawn_desktop_but_its_time_is_kept(tmp_path: Path) -> None:
    result, _ = _probe(tmp_path, lambda url: (200, 9_000), boot_timeout_s=30.0)
    assert result["ok"] is False and result["first_response_seconds"] == 5.0 and result["desktop_seconds"] is None


def test_a_failing_docker_run_reports_a_clear_error(tmp_path: Path) -> None:
    result, _ = _probe(tmp_path, lambda url: (200, 999_999), docker=_Docker(run_code=125))
    assert result["ok"] is False and "docker run failed (125)" in result["error"]


def test_a_failing_image_download_reports_a_clear_error(tmp_path: Path) -> None:
    def boom(repo: Path) -> str:
        raise RuntimeError("disk full")

    result = osworld_free.probe(tmp_path, tmp_path / "p.json", ensure_image=boom, run=_Docker(),
                                fetch=lambda u: (0, 0), kvm=lambda: {}, disk=lambda: 1.0, load=lambda: "",
                                clock=_clock(), sleep=lambda s: None)
    assert result["ok"] is False and "boot failed: RuntimeError: disk full" in result["error"]


def test_main_needs_probe_and_a_checkout(tmp_path: Path) -> None:
    assert osworld_free.main([]) == 2
    assert osworld_free.main(["--probe", "--osworld-repo", str(tmp_path / "missing")]) == 2


def test_module_never_imports_operon() -> None:
    code = ('import sys, evals.osworld_free; '
            'print(any(m == "operon" or m.startswith("operon.") for m in sys.modules))')
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"


# --- replay mode (KAN-249) ---------------------------------------------------------------------------------


class _Env:
    """A fake OSWorld env: each evaluate() answers the next score."""

    vm_ip, server_port = "10.0.0.2", 5000

    def __init__(self, *scores: float) -> None:
        self.scores = list(scores)
        self.resets: list[dict] = []
        self.closed = False

    def reset(self, task_config) -> None:
        self.resets.append(task_config)

    def evaluate(self) -> float:
        return self.scores.pop(0)

    def close(self) -> None:
        self.closed = True


def _recording(folder: Path, name: str, score: float) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(json.dumps({"osworld": {"domain": "chrome", "id": "abcd1234-0000", "score": score}}),
                    encoding="utf-8")
    return path


def _play_run(*replies: dict):
    calls: list[list[str]] = []
    it = iter(replies)

    def run(args, **kw):
        calls.append(list(args))
        return subprocess.CompletedProcess(args, 0, stdout="noise\n" + json.dumps(next(it)) + "\n", stderr="")

    run.calls = calls
    return run


def _play_ok(matched: int = 3, ok: bool = True) -> dict:
    return {"ok": ok, "matched_steps": matched, "total_steps": 3, "message": "m", "status": "s",
            "model_view_changes": ["prompt"]}


def _replay(tmp_path: Path, env: _Env, run, **kw):
    return osworld_free.replay_all(tmp_path, tmp_path / "out" / "r.json", "/venv/python", recordings=tmp_path / "rec",
                                   env_factory=lambda repo: env, run=run, settle_s=0.0, wait=lambda url: True,
                                   clock=_clock(), sleep=lambda s: None, **kw)


def test_verdicts() -> None:
    assert osworld_free.verdict(1.0, 1.0, True) == "same"
    assert osworld_free.verdict(0.0, 1.0, True) == "better"
    assert osworld_free.verdict(1.0, 0.0, False) == "worse"
    assert osworld_free.verdict(1.0, 1.0, False) == "diverged"


def test_a_matching_replay_is_same_and_is_pointed_at_the_desktop(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {"id": task["id"]})
    _recording(tmp_path / "rec", "osw_abcd1234", 1.0)
    env, run = _Env(1.0), _play_run(_play_ok())
    report = _replay(tmp_path, env, run)
    (row,) = report["rows"]
    assert row["verdict"] == "same" and row["score"] == 1.0 and row["matched_steps"] == 3
    assert row["model_view_changes"] == ["prompt"] and row["attempts"] == 1 and row["task"] == "osw_abcd1234"
    cmd = run.calls[0]
    assert cmd[:4] == ["/venv/python", "-m", "evals.replay", "play"] and "http://10.0.0.2:5000" in cmd
    assert env.resets == [{"id": "abcd1234-0000"}] and env.closed
    assert json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))["summary"] == {"same": 1}


def test_a_score_mismatch_reruns_once_and_keeps_the_second_attempt(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    _recording(tmp_path / "rec", "osw_abcd1234", 1.0)
    env, run = _Env(0.0, 0.0, 1.0), _play_run(_play_ok(1, False), _play_ok(1, False), _play_ok())
    report = _replay(tmp_path, env, run)
    (row,) = report["rows"]
    assert len(run.calls) == 2 and len(env.resets) == 2  # one rerun, never more
    assert row["verdict"] == "worse" and row["attempts"] == 2 and row["first_score"] == 0.0
    assert env.scores == [1.0]  # the third score was never asked for


def test_a_better_score_is_reported_after_its_one_rerun(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    _recording(tmp_path / "rec", "osw_abcd1234", 0.0)
    report = _replay(tmp_path, _Env(1.0, 1.0), _play_run(_play_ok(), _play_ok()))
    assert report["rows"][0]["verdict"] == "better" and report["rows"][0]["attempts"] == 2


def test_a_broken_replay_is_a_row_not_a_crash(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    _recording(tmp_path / "rec", "osw_abcd1234", 1.0)

    def run(args, **kw):
        raise subprocess.TimeoutExpired(args, 1)

    report = _replay(tmp_path, _Env(1.0, 1.0), run)
    assert report["rows"][0]["verdict"] == "diverged" and "replay failed" in report["rows"][0]["message"]


def test_no_recordings_writes_a_report_and_exits_zero(tmp_path: Path, capsys) -> None:
    out = tmp_path / "r.json"
    code = osworld_free.main(["--osworld-repo", str(tmp_path), "--out", str(out)],
                             replay_fn=lambda repo, target, python, **kw: osworld_free.replay_all(
                                 repo, target, python, recordings=tmp_path / "none",
                                 env_factory=lambda r: pytest.fail("no desktop should boot")))
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and saved["note"] == "no OSWorld recordings yet" and saved["rows"] == []
    assert "no OSWorld recordings yet" in capsys.readouterr().out


def test_the_time_budget_stops_before_the_next_task(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    _recording(tmp_path / "rec", "osw_aaaaaaaa", 1.0)
    _recording(tmp_path / "rec", "osw_bbbbbbbb", 1.0)
    report = _replay(tmp_path, _Env(1.0, 1.0), _play_run(_play_ok(), _play_ok()), budget_s=12.0)
    assert len(report["rows"]) == 1 and report["budget_stop"]["tasks_run"] == 1


def _expected_recording(folder: Path, name: str, score: float, expected) -> Path:
    path = _recording(folder, name, score)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["expected_score"] = expected
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_expected_score_is_the_baseline_not_the_paid_run_score(tmp_path: Path, monkeypatch) -> None:
    """KAN-245/KAN-252: a recording of a failed paid run (0.0) kept with expected_score 1.0."""
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    _expected_recording(tmp_path / "rec", "osw_abcd1234", 0.0, 1.0)
    (same,) = _replay(tmp_path, _Env(1.0), _play_run(_play_ok()))["rows"]
    assert same["verdict"] == "same" and same["recorded_score"] == 1.0 and same["attempts"] == 1
    (worse,) = _replay(tmp_path, _Env(0.0, 0.0), _play_run(_play_ok(1, False), _play_ok(1, False)))["rows"]
    assert worse["verdict"] == "worse" and worse["recorded_score"] == 1.0 and worse["attempts"] == 2


def test_an_unreadable_recording_is_an_error_row_not_an_abort(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    (tmp_path / "rec").mkdir()
    (tmp_path / "rec" / "osw_aaaaaaaa.json").write_text("{not json", encoding="utf-8")
    _recording(tmp_path / "rec", "osw_bbbbbbbb", 1.0)
    report = _replay(tmp_path, _Env(1.0), _play_run(_play_ok()))
    bad, good = report["rows"]
    assert "error" in bad and bad["verdict"] == "diverged" and good["verdict"] == "same"
    (tmp_path / "rec" / "osw_aaaaaaaa.json").write_text('{"osworld": {"score": "x"}}', encoding="utf-8")
    assert "error" in _replay(tmp_path, _Env(1.0), _play_run(_play_ok()))["rows"][0]


def test_the_report_is_written_after_each_task(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    _recording(tmp_path / "rec", "osw_aaaaaaaa", 1.0)
    _recording(tmp_path / "rec", "osw_bbbbbbbb", 1.0)
    out = tmp_path / "out" / "r.json"
    seen: list[int] = []
    replies = iter([_play_ok(), _play_ok()])

    def run(args, **kw):
        seen.append(len(json.loads(out.read_text(encoding="utf-8"))["rows"]) if out.exists() else -1)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(next(replies)) + "\n", stderr="")

    _replay(tmp_path, _Env(1.0, 1.0), run)
    assert seen == [-1, 1]  # the second task started with the first task's row already on disk


WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "osworld-free.yml"


def test_the_budget_leaves_room_for_one_worst_case_task() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    budget = int(re.search(r"--budget-minutes (\d+)", text).group(1))
    timeout = yaml.safe_load(text)["jobs"]["probe"]["timeout-minutes"]
    worst_minutes = osworld_free.WORST_CASE_TASK_S / 60
    assert osworld_free.WORST_CASE_TASK_S == 2 * (300 + 150 + osworld_free.PLAY_TIMEOUT_S + 20 + 60)
    assert osworld_free.SETUP_MINUTES + budget + worst_minutes <= timeout


def test_the_probe_loads_the_nat_modules_before_it_boots_the_desktop() -> None:
    """KAN-245 (drift check for the CLAUDE.md NAT lesson): ip_tables and iptable_nat first, then the probe step."""
    text = WORKFLOW.read_text(encoding="utf-8")
    load, boot = text.index("sudo modprobe ip_tables"), text.index("--probe")
    assert load < text.index("sudo modprobe iptable_nat") < boot
    assert text.index("name: Load the NAT modules") < boot


def test_a_manual_probe_is_not_cancelled_by_a_pull_request_run() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "group: osworld-free-${{ github.event_name }}-${{ github.ref }}" in text
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in text


def test_the_workflow_replays_weekly_and_has_no_nightly_schedule() -> None:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert set(doc[True]) == {"schedule", "workflow_dispatch", "pull_request"}
    assert doc[True]["schedule"] == [{"cron": "41 8 * * 0"}]
    assert "OPERON_OSWORLD_FREE_REPLAY" not in WORKFLOW.read_text(encoding="utf-8")


@pytest.mark.parametrize(("event", "probe_only", "replay"), [
    ("schedule", "", "true"),
    ("workflow_dispatch", "false", "true"),
    ("workflow_dispatch", "true", "false"),
    ("pull_request", "", "false"),
])
def test_kan_667_which_events_replay(tmp_path: Path, event: str, probe_only: str, replay: str) -> None:
    if sys.platform == "win32" or not shutil.which("bash"):
        pytest.skip("needs a Linux bash")
    (step,) = [s for s in _jobs()["probe"]["steps"] if s.get("id") == "mode"]
    out = tmp_path / "output"
    env = {"PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(out), "EVENT_NAME": event, "PROBE_ONLY": probe_only}
    subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], env=env, check=True, timeout=30)
    assert out.read_text(encoding="utf-8").strip() == f"replay={replay}"


@pytest.mark.parametrize(("rows", "lines"), [
    ([{"task": "a", "error": "x", "verdict": "diverged"}, {"task": "b", "verdict": "same"}],
     ["::error::Could not replay: a"]),
    ([{"task": "a", "error": "x", "verdict": "diverged"}, {"task": "b", "verdict": "worse"}],
     ["::error::Could not replay: a", "::error::Worse score than recorded: b"]),
])
def test_kan_667_a_task_that_errored_fails_the_replay(tmp_path: Path, capsys, rows, lines) -> None:
    got = osworld_free.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "r.json")],
                            replay_fn=lambda *a, **k: {"rows": rows, "summary": {}})
    assert got == 1
    assert [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("::error::")] == lines


def test_kan_667_a_budget_stop_warns_and_keeps_the_exit_code(tmp_path: Path, capsys) -> None:
    report = {"rows": [{"task": "a", "verdict": "same"}], "summary": {}, "tasks": 3, "budget_stop": {}}
    assert osworld_free.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "r.json")],
                             replay_fn=lambda *a, **k: report) == 0
    assert "::warning::Time budget used: 1 of 3 tasks replayed" in capsys.readouterr().out.splitlines()


_CANNOT = {"ok": False, "matched_steps": 0, "total_steps": 0, "message": "cannot replay osw_a.json: bad"}


def _main_over(tmp_path: Path, env: _Env, run) -> int:
    return osworld_free.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "r.json")],
                             replay_fn=lambda *a, **k: _replay(tmp_path, env, run))


@pytest.mark.parametrize("broken", ["hangs", "cannot replay"])
def test_kan_667_a_task_that_was_not_replayed_fails_even_when_saved_at_zero(tmp_path: Path, monkeypatch, capsys,
                                                                            broken: str) -> None:
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    _recording(tmp_path / "rec", "osw_a", 0.0)
    _recording(tmp_path / "rec", "osw_b", 0.0)

    def run(args, **kw):
        if not args[4].endswith("osw_a.json"):
            reply = _play_ok()
        elif broken == "hangs":
            raise subprocess.TimeoutExpired(args, 1)
        else:
            reply = _CANNOT
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(reply) + "\n", stderr="")

    assert _main_over(tmp_path, _Env(0.0, 0.0, 0.0), run) == 1
    assert "::error::Could not replay: osw_a" in capsys.readouterr().out.splitlines()


def test_kan_667_a_real_diverged_row_saved_at_zero_stays_green(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    _recording(tmp_path / "rec", "osw_a", 0.0)
    assert _main_over(tmp_path, _Env(0.0), _play_run(_play_ok(1, False))) == 0
    assert '{"diverged": 1}' in capsys.readouterr().out


@pytest.mark.parametrize(("verdicts", "code"), [
    (["same", "worse", "worse"], 1),
    (["same", "better", "diverged"], 0),
])
def test_kan_667_a_worse_score_fails_the_replay(tmp_path: Path, capsys, verdicts, code) -> None:
    rows = [{"task": f"osw_{i}", "verdict": v} for i, v in enumerate(verdicts)]
    got = osworld_free.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "r.json")],
                            replay_fn=lambda *a, **k: {"rows": rows, "summary": {}})
    errors = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("::error::")]
    assert got == code
    assert errors == (["::error::Worse score than recorded: osw_1, osw_2"] if code else [])


# --- the OSWorld 2.1 probe (KAN-497) -----------------------------------------------------------------------


def test_qcow2_boots_the_given_file_without_a_checkout_or_a_download(tmp_path: Path, monkeypatch) -> None:
    image = tmp_path / "desk.qcow2"
    image.write_bytes(b"qcow")
    docker = _Docker()
    monkeypatch.delenv("OSWORLD_REPO", raising=False)

    def fake_probe(repo: Path, out: Path, boot_timeout_s: float, **kw):
        kw.setdefault("ensure_image", lambda r: pytest.fail("the download helper must not run"))
        return osworld_free.probe(repo, out, run=docker, fetch=lambda url: (200, 999_999), kvm=lambda: {},
                                  disk=lambda: 1.0, load=lambda: "", clock=_clock(), sleep=lambda s: None,
                                  boot_timeout_s=boot_timeout_s, **kw)

    code = osworld_free.main(["--probe", "--qcow2", str(image), "--out", str(tmp_path / "p.json")],
                             probe_fn=fake_probe)
    assert code == 0
    run_call = next(c for c in docker.calls if c[1] == "run")
    assert f"{os.path.abspath(image)}:/System.qcow2:ro" in run_call


def test_a_missing_qcow2_is_refused_before_anything_boots(tmp_path: Path, capsys) -> None:
    missing = tmp_path / "none.qcow2"
    code = osworld_free.main(["--probe", "--qcow2", str(missing)],
                             probe_fn=lambda *a, **kw: pytest.fail("must not probe"))
    assert code == 2 and f"no image file at {missing}" in capsys.readouterr().err


def test_qcow2_is_only_for_the_probe(tmp_path: Path, capsys) -> None:
    image = tmp_path / "desk.qcow2"
    image.write_bytes(b"qcow")
    code = osworld_free.main(["--qcow2", str(image), "--osworld-repo", str(tmp_path)],
                             replay_fn=lambda *a, **kw: pytest.fail("must not replay"))
    assert code == 2 and "only goes with --probe" in capsys.readouterr().err


def _v2_job() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["probe-v2"]


def test_the_v2_probe_has_no_secrets_and_no_environment() -> None:
    job = _v2_job()
    assert "environment" not in job and "secrets" not in job
    assert job["permissions"] == {"contents": "read"}
    assert "secrets." not in yaml.safe_dump(job)


def test_the_v2_image_is_pinned_and_checked_before_it_boots() -> None:
    # The pins live in evals/osworld_v2.py and setup-v2.sh (which the paid VM runs too) checks them.
    assert "/resolve/6e16459a2feb5a8f1ed65babcfe7a2a6205d049d/" in osworld_v2.IMAGE_URL
    assert osworld_v2.IMAGE_SHA256 == "14b08aa7ba6c023ecb91d46de8df5de32af4d1d6bd75ea925519caf9677fc8b3"
    assert osworld_v2.IMAGE_BYTES == 14_891_811_084
    setup = (WORKFLOW.parents[2] / "scripts/osworld-vm/setup-v2.sh").read_text(encoding="utf-8")
    assert setup.index("sha256sum --check") < setup.index("zipfile.ZipFile(")
    script = "\n".join(step.get("run", "") for step in _v2_job()["steps"])
    boot = script.index("--probe")
    assert script.index("sudo modprobe ip_tables") < script.index("sudo modprobe iptable_nat") < boot
    assert script.index("scripts/osworld-vm/setup-v2.sh") < boot < script.index("--demo")


def test_a_change_to_what_the_v2_probe_runs_starts_it() -> None:
    triggers = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))[True]["pull_request"]["paths"]
    for path in ("evals/bench_runner.py", "evals/osworld_v2_tasks.py", "evals/osworld_v2.py"):
        assert path in triggers


# --- the load check on a plain Debian (KAN-512) -------------------------------------------------------------


def test_the_debian_job_loads_osworld_2_with_only_the_vms_packages() -> None:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job = doc["jobs"]["setup-v2-debian"]
    assert "environment" not in job and "secrets" not in job and "secrets." not in yaml.safe_dump(job)
    assert job["permissions"] == {"contents": "read"}
    # Started like the v2 probe, except that each reads its own answer from the `changes` job.
    assert job["if"] == doc["jobs"]["probe-v2"]["if"].replace("outputs.probe_v2", "outputs.setup_v2_debian")
    assert re.fullmatch(r"debian:12@sha256:[0-9a-f]{64}", job["container"])
    script = "\n".join(step.get("run", "") for step in job["steps"])
    assert script.index("infra/gcp/startup.sh") < script.index("libGL") < script.index("OSW2_PYTHON_ONLY=1")
    assert "infra/gcp/startup.sh" in doc[True]["pull_request"]["paths"]
    # KAN-525: this job takes ffmpeg from the backup address, so each run proves it works; the VM's route is the usual one.
    assert "OSW2_FFMPEG_BACKUP=1" in script and "OSW2_FFMPEG_BACKUP" not in yaml.safe_dump(doc["jobs"]["probe-v2"])
    startup = (WORKFLOW.parents[2] / "infra/gcp/startup.sh").read_text(encoding="utf-8")
    assert re.search(r"^PACKAGES=\(.+\)$", startup, re.MULTILINE)  # the line the job reads


def test_kan_515_the_debian_job_also_loads_the_first_osworld_with_only_the_vms_packages() -> None:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job, v2 = doc["jobs"]["setup-debian"], doc["jobs"]["setup-v2-debian"]
    assert "environment" not in job and "secrets." not in yaml.safe_dump(job)
    assert job["permissions"] == {"contents": "read"}
    assert job["container"] == v2["container"]
    assert job["steps"][:2] == v2["steps"][:2]  # the checkout and the VM's package list
    assert job["env"] == {"UV_EXTRA_INDEX_URL": "https://download.pytorch.org/whl/cpu",
                          "UV_INDEX_STRATEGY": "unsafe-best-match"}
    assert job["steps"][-1]["run"] == 'OSW_PYTHON_ONLY=1 scripts/osworld-vm/setup-full.sh "$GITHUB_WORKSPACE"'
    for path in ("scripts/osworld-vm/setup.sh", "scripts/osworld-vm/setup-full.sh", "evals/osworld_full.json"):
        assert path in doc[True]["pull_request"]["paths"]


@pytest.mark.parametrize(("rows", "code"), [
    ([{"task": "a", "error": "a"}, {"task": "b", "error": "b"}], 1),
    ([], 0),
])
def test_kan_515_a_replay_in_which_every_task_errored_fails(tmp_path: Path, capsys, rows, code) -> None:
    got = osworld_free.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "r.json")],
                            replay_fn=lambda *a, **k: {"rows": rows, "summary": {}})
    assert got == code
    assert ("::error::" in capsys.readouterr().out) is (code == 1)


def test_kan_579_a_free_job_sets_up_a_hosted_runner_as_the_split_full_list_does() -> None:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job = doc["jobs"]["setup-runner"]
    assert job["runs-on"] == "ubuntu-latest" and "environment" not in job and "secrets." not in yaml.safe_dump(job)
    assert job["permissions"] == {"contents": "read"}
    full = yaml.safe_load((WORKFLOW.parent / "osworld-full-bench.yml").read_text(encoding="utf-8"))["jobs"]["split"]
    setup = ("Install uv", "Set up the runner", "Set up OSWorld and Operon")
    paid = [s for s in full["steps"] if s.get("name") in setup]
    assert paid == [s for s in job["steps"] if s.get("name") in setup] and len(paid) == 3
    assert "scripts/osworld-vm/setup-runner.sh" in doc[True]["pull_request"]["paths"]


# --- which jobs a pull request runs (KAN-528) ----------------------------------------------------------------

# path -> (probe, probe-v2, setup-v2-debian, setup-debian, setup-runner)
TABLE = {
    ".github/workflows/osworld-free.yml": (True, True, True, True, True),
    "evals/osworld_free.py": (True, True, True, True, True),
    "evals/bench_runner.py": (True, True, True, True, True),
    "evals/osworld_v2.py": (False, True, True, False, False),
    "evals/osworld_v2_tasks.py": (False, True, True, False, False),
    "evals/osworld_v2_demo_task.py": (False, True, False, False, False),
    "evals/osworld_v2_demo_recording.json": (False, True, False, False, False),
    "scripts/osworld-vm/setup-v2.sh": (False, True, True, False, False),
    "scripts/osworld-vm/setup.sh": (False, False, False, True, True),
    "scripts/osworld-vm/setup-full.sh": (False, False, False, True, True),
    "evals/osworld_full.json": (False, False, False, True, True),
    "scripts/osworld-vm/setup-runner.sh": (False, False, False, False, True),
    "infra/gcp/startup.sh": (False, False, True, True, False),
    "scripts/fetch-commit.sh": (True, False, False, True, True),
}
ALL = (True, True, True, True, True)
OUTPUTS = {"probe": "probe", "probe-v2": "probe_v2", "setup-v2-debian": "setup_v2_debian",
           "setup-debian": "setup_debian", "setup-runner": "setup_runner"}

FAKE_GH = """
import json, os, subprocess, sys
args = sys.argv[1:]
assert args[:3] == ["api", "--paginate", "repos/o/r/pulls/7/files"], args
expression = args[args.index("--jq") + 1]
for page in json.loads(os.environ["FAKE_PAGES"]):
    subprocess.run(["jq", "-r", expression], input=json.dumps(page), text=True, check=True)
    sys.stdout.flush()
sys.exit(int(os.environ["FAKE_EXIT"]))
"""


def _jobs() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _choose(tmp_path: Path, *pages: list, exit_code: int = 0, changed: str = "3") -> tuple[bool, ...]:
    """Run the real step's script with a fake `gh`. A page is a list of file names or of API file objects."""
    if sys.platform == "win32" or not shutil.which("bash") or not shutil.which("jq"):
        pytest.skip("needs a Linux bash and jq")
    step = _jobs()["changes"]["steps"][0]
    (tmp_path / "gh").write_text(f"#!{sys.executable}\n{FAKE_GH}", encoding="utf-8")
    (tmp_path / "gh").chmod(0o755)
    out = tmp_path / "output"
    out.write_text("", encoding="utf-8")
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "GITHUB_OUTPUT": str(out), "REPO": "o/r", "PR": "7",
        "CHANGED_FILES": changed, "FAKE_EXIT": str(exit_code),
        "FAKE_PAGES": json.dumps([[{"filename": f} if isinstance(f, str) else f for f in page] for page in pages]),
    }
    assert set(step["env"]) <= set(env) | {"GH_TOKEN"}
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], env=env, capture_output=True, text=True,
                          timeout=30, check=False)
    assert done.returncode == 0, done.stderr
    written = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
    assert set(written) == set(OUTPUTS.values()) and set(written.values()) <= {"true", "false"}
    return tuple(written[name] == "true" for name in OUTPUTS.values())


@pytest.mark.parametrize("path", list(TABLE))
def test_a_changed_file_runs_only_the_jobs_it_can_affect(tmp_path: Path, path: str) -> None:
    assert _choose(tmp_path, [path, "docs/osworld-free.md"]) == TABLE[path]


def test_every_path_that_starts_the_workflow_is_in_the_map(tmp_path: Path) -> None:
    paths = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))[True]["pull_request"]["paths"]
    assert sorted(paths) == sorted(TABLE)
    # Beside a mapped file, so a path the script does not know cannot pass through the "run everything" rule.
    for other in ("evals/osworld_v2_demo_task.py", "infra/gcp/startup.sh"):
        for path in paths:
            expected = tuple(a or b for a, b in zip(TABLE[path], TABLE[other]))
            assert _choose(tmp_path, [path, other]) == expected, (path, other)


def test_every_page_and_the_old_name_of_a_rename_count(tmp_path: Path) -> None:
    assert _choose(tmp_path, ["infra/gcp/startup.sh"], ["evals/osworld_v2_demo_task.py"]) == (False, True, True, True, False)
    renamed = {"filename": "evals/moved.py", "previous_filename": "evals/osworld_free.py"}
    assert _choose(tmp_path, ["infra/gcp/startup.sh", renamed]) == ALL


@pytest.mark.parametrize(
    ("pages", "exit_code", "changed"),
    [
        ([], 1, "1"),  # the list cannot be read
        ([["infra/gcp/startup.sh"]], 1, "200"),  # a later page failed
        ([[]], 0, "0"),  # empty
        ([["a/path/nobody/mapped.py"]], 0, "1"),
        ([["infra/gcp/startup.sh"]], 0, "3000"),  # the API cuts the list at 3000 files
        ([["infra/gcp/startup.sh"]], 0, ""),
    ],
)
def test_every_job_runs_when_the_change_cannot_be_told(tmp_path: Path, pages: list, exit_code: int,
                                                        changed: str) -> None:
    assert _choose(tmp_path, *pages, exit_code=exit_code, changed=changed) == ALL


def _runs(job: str, event: str, *, answer: str | None = None, probe_only: bool | None = None,
          changes: str = "success", cancelled: bool = False) -> bool:
    condition = _jobs()[job].get("if", "true").strip().removeprefix("${{").removesuffix("}}")
    # Without a status function GitHub adds success(): a failed or skipped `changes` job would skip this one.
    if "cancelled()" not in condition and (cancelled or changes != "success"):
        return False
    context = {
        "github": {"event_name": event}, "inputs": {"probe_only": probe_only}, "job": {"cancelled": cancelled},
        "needs": {"changes": {"outputs": {OUTPUTS[job]: answer}}},
    }
    return bool(evaluate(condition.replace("cancelled()", "job.cancelled"), context))


@pytest.mark.parametrize("job", list(OUTPUTS))
def test_a_job_is_skipped_on_a_pull_request_only_when_changes_says_so(job: str) -> None:
    assert _jobs()[job]["needs"] == "changes"
    assert _runs(job, "pull_request", answer="true")
    assert not _runs(job, "pull_request", answer="false")
    for result in ("failure", "skipped"):
        assert _runs(job, "pull_request", answer="", changes=result)
    assert not _runs(job, "pull_request", answer="true", cancelled=True)


@pytest.mark.parametrize("job", list(OUTPUTS))
def test_a_manual_run_starts_the_same_jobs_as_before(job: str) -> None:
    assert _jobs()["changes"]["if"] == "github.event_name == 'pull_request'"
    assert _runs(job, "workflow_dispatch", probe_only=True, changes="skipped")
    assert _runs(job, "workflow_dispatch", probe_only=False, changes="skipped") == (job == "probe")
    assert not _runs(job, "workflow_dispatch", probe_only=True, changes="skipped", cancelled=True)


@pytest.mark.parametrize("job", list(OUTPUTS))
def test_kan_667_the_weekly_schedule_starts_only_the_replay_job(job: str) -> None:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert doc[True]["schedule"]
    assert _runs(job, "schedule", changes="skipped") == (job == "probe")


def test_the_changes_job_can_only_read_and_takes_pr_values_through_env() -> None:
    job = _jobs()["changes"]
    assert job["permissions"] == {"pull-requests": "read"} and job["timeout-minutes"] <= 5
    assert "environment" not in job and "secrets." not in yaml.safe_dump(job)
    assert "${{" not in job["steps"][0]["run"]
