"""KAN-497: the OSWorld 2.0 runner. A made-up V2 checkout, made-up tasks, a fake Hugging Face and a stand-in
``operon``, through the real parent, child process, ``run_suite`` and ``run_one``. No Docker, network or key."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import weakref
import zipfile
from collections.abc import Callable, Iterator
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from evals import osworld_free, replay
from evals import osworld_v2 as runner
from evals import osworld_v2_tasks as tool
from evals.failure_cause import bench_cause, no_score
from operon.models.common import RunFailureCause, RunStatus, StopReason

posix = pytest.mark.skipif(sys.platform != "linux", reason="the runner needs Linux (/proc, process groups)")

MARKER = "ZZMARKER"
TOKEN = "hf_made_up_value_for_tests"
MODEL_VALUE = "made-up-model-value"

TASK_BASE = """
class BaseTask(dict):
    def __init__(self):
        super().__init__(id=self.id, instruction=self.instruction, volume_size=None)
"""

# The fake desktop: serves a "drawn" screenshot, records its environment and does what ``probe/behaviour``
# says for the task. It lives in the checkout, so it runs in the runner's child like the real one.
DESKTOP_ENV = """
import json, os, signal, sys, threading, time, weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROBE = Path(__file__).resolve().parents[1] / "probe"


def lose_a_stop():
    # A SIGTERM that lands in a weakref callback, where Python drops the exception its handler raises.
    class Thing:
        pass
    thing = Thing()
    ref = weakref.ref(thing, lambda _: os.kill(os.getpid(), signal.SIGTERM))
    del thing


def lose_a_stop_while_operon_runs():
    # The runner is __main__ here, and reads the spend at every poll.
    main, pids = sys.modules["__main__"], PROBE.parents[1] / "fake_operon" / "pids"
    task_spend, lost = main.task_spend, []
    def spend(runs_root):
        if pids.exists() and not lost:
            lost.append(True)
            lose_a_stop()
        return task_spend(runs_root)
    main.task_spend = spend


def lose_a_stop_as_operon_starts():
    # After the last check before operon, and before run_in_group's own handler: only the check at every poll sees it.
    main = sys.modules["__main__"]
    run_in_group = main.run_in_group
    def run(*args, **kwargs):
        lose_a_stop()
        return run_in_group(*args, **kwargs)
    main.run_in_group = run


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"x" * 200000)

    def log_message(self, *args):
        pass


class Controller:
    def __init__(self):
        self.made = set()

    def execute(self, command, *args, **kwargs):
        self.made.add("/home/user/Desktop/operon-demo-setup.txt")

    def launch(self, command):
        (PROBE / "launched").write_text(json.dumps(command))

    def get_file(self, path):
        done = path.endswith("operon-demo-done.txt") and (PROBE / "done").exists()
        return b"" if done or path in self.made else None


class DesktopEnv:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.vm_ip, self.server_port = "127.0.0.1", self.server.server_address[1]
        self.controller = self.setup_controller = Controller()

    def behaviour(self):
        path = PROBE / "behaviour"
        return json.loads(path.read_text()).get(self.task["id"], {}) if path.exists() else {}

    def reset(self, task_config=None):
        self.task = task_config
        (PROBE / ("task_env_" + task_config["id"])).write_text(json.dumps(dict(os.environ)))
        (PROBE / "stdin_is_null").write_text(str(os.path.samestat(os.fstat(0), os.stat(os.devnull))))
        print(task_config["instruction"])
        if self.behaviour().get("setup") == "lose a stop":
            lose_a_stop()
        if self.behaviour().get("operon") == "lose a stop":
            lose_a_stop_while_operon_runs()
        if self.behaviour().get("operon start") == "lose a stop":
            lose_a_stop_as_operon_starts()
        if self.behaviour().get("setup") == "error":
            raise RuntimeError(task_config["instruction"])
        if self.behaviour().get("setup") == "odd":
            raise type("Error" + task_config["instruction"].split("-")[0], (Exception,), {})("x")
        if self.behaviour().get("setup") == "named":
            raise type("EnvironmentSetupError", (Exception,), {})(task_config["instruction"])
        if self.behaviour().get("setup") == "crash":
            print(task_config["instruction"], flush=True)
            os._exit(7)
        if self.behaviour().get("setup") == "hang":
            try:
                time.sleep(60)
            except Exception:
                pass
        if hasattr(task_config, "setup"):
            task_config.setup(self.setup_controller)
        return {}

    def evaluate(self):
        pids = PROBE.parents[1] / "fake_operon" / "pids"
        if pids.exists():  # which of operon's processes still run while the end state is scored
            running = []
            for pid in pids.read_text().split():
                try:
                    state = Path("/proc/" + pid + "/stat").read_text().rsplit(")", 1)[1].split()[0]
                except OSError:
                    continue
                if state != "Z":
                    running.append(pid)
            (PROBE / "running_at_evaluate").write_text(json.dumps(running))
        behaviour = self.behaviour()
        if behaviour.get("evaluate") == "lose a stop":
            lose_a_stop()
        if behaviour.get("evaluate") == "error":
            raise ValueError(self.task["instruction"])
        if "score" in behaviour:
            return eval(behaviour["score"])
        return self.task.evaluate(self) if hasattr(self.task, "evaluate") else 1.0

    def close(self):
        self.server.shutdown()
"""

TASK_LOADER = """
import importlib.util


def load_task_from_file(path):
    spec = importlib.util.spec_from_file_location("made_up_task", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TASK_CLASS()
"""

FAKE_OPERON = f"""
import json, os, subprocess, sys, time, uuid
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
(HERE / "operon_env").write_text(json.dumps(dict(os.environ)))
mode = json.loads((HERE / "mode").read_text())
if mode.get("crash"):  # dies at start: no run folder, no state
    print("{MARKER}", file=sys.stderr)
    sys.exit(1)
run_id = str(uuid.uuid4())
run = Path(os.environ["OPERON_RUNS_ROOT"]) / run_id
(run / "step_1").mkdir(parents=True)
(run / "step_1" / "decide_usage.json").write_text(json.dumps({{"estimated_cost_usd": mode["cost"], **mode.get("usage", {{}})}}))
state = {{"status": mode.get("status", "succeeded"), "failure_detail": "{MARKER}", **mode.get("state", {{}})}}
(run / "state.json").write_text(json.dumps(state))
print("Run", run_id, "started", flush=True)
print(sys.argv[-1], flush=True)
if mode.get("hang") and os.environ["OPERON_RUNS_ROOT"].endswith(mode.get("hang_task", "")):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (HERE / "pids").write_text(f"{{os.getpid()}} {{sleeper.pid}}")
    time.sleep(60)
"""


def made_up_task(number: str) -> str:
    return (
        "from desktop_env.task_base import BaseTask\n"
        "from desktop_env.file_source import asset\n"
        "class Made(BaseTask):\n"
        f"    id = '{number}'\n"
        f"    instruction = '{MARKER}-instruction'\n"
        "    def setup(self, setup_controller, use_proxy=False):\n"
        f"        print(asset('task_{number}/{MARKER}-file.txt'))\n"
        "TASK_CLASS = Made\n"
    )


class Response(io.BytesIO):
    status = 200

    def __init__(self, body: bytes) -> None:
        super().__init__(body)
        self.headers = Message()


class Hub:
    """A fake Hugging Face: task files, one asset per task and the asset tree."""

    def __init__(self, tasks: dict[str, str]) -> None:
        self.tasks, self.calls = tasks, []
        self.asset = f"{MARKER} asset".encode()

    def open(self, request: Any, timeout: float = 0) -> Response:
        url = request.full_url
        self.calls.append(url)
        assert request.get_header("Authorization") == f"Bearer {TOKEN}"
        number = url.split("task_")[1][:3]
        if "/api/datasets/" in url:
            entry = {"type": "file", "path": f"task_{number}/{MARKER}-file.txt", "size": len(self.asset),
                     "lfs": {"oid": hashlib.sha256(self.asset).hexdigest(), "size": len(self.asset)}}
            return Response(json.dumps([entry]).encode())
        if url.endswith(".py"):
            return Response(self.tasks[number].encode())
        return Response(self.asset)


class World:
    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch, numbers: list[str]) -> None:
        self.tmp, self.monkeypatch = tmp, monkeypatch
        self.repo, self.fake = tmp / "checkout", tmp / "fake_operon"
        tasks = {n: made_up_task(n) for n in numbers}
        files = {
            "desktop_env/__init__.py": "",
            "desktop_env/task_base.py": TASK_BASE,
            "desktop_env/desktop_env.py": DESKTOP_ENV,
            "desktop_env/file_source.py": "def asset(path):\n    return path\n",
            "task_loader.py": TASK_LOADER,
        }
        hashes = json.dumps({"files": {f"task_{n}.py": {"sha256": hashlib.sha256(t.encode()).hexdigest(),
                                                       "size": len(t.encode())} for n, t in tasks.items()}})
        files[f"benchmark_releases/{tool.RELEASE}.task_hashes.json"] = hashes
        for name, text in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        (self.repo / "probe").mkdir()
        (self.fake / "operon").mkdir(parents=True)
        (self.fake / "operon" / "__init__.py").write_text("", encoding="utf-8")
        (self.fake / "operon" / "cli.py").write_text(FAKE_OPERON, encoding="utf-8")
        self.mode(cost=0.5)
        monkeypatch.setattr(tool, "HASHES_SHA256", hashlib.sha256((self.repo / "benchmark_releases" /
                            f"{tool.RELEASE}.task_hashes.json").read_bytes()).hexdigest())
        monkeypatch.setenv("PYTHONPATH", str(self.fake))
        monkeypatch.setenv("GEMINI_API_KEY", MODEL_VALUE)
        monkeypatch.setenv("HF_TOKEN", TOKEN)
        monkeypatch.setenv("OPENAI_API_KEY", MODEL_VALUE)
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
        self.subset = tmp / "subset.json"
        self.subset.write_text(json.dumps({"release": tool.RELEASE, "tasks": [
            {"number": n, "sha256": hashlib.sha256(t.encode()).hexdigest()} for n, t in tasks.items()]}), "utf-8")
        self.hub = Hub(tasks)
        (tmp / "vm.qcow2").write_bytes(b"image")
        self.private = tmp / "work" / runner.PRIVATE_NAME

    def mode(self, **mode: Any) -> None:
        (self.fake / "mode").write_text(json.dumps(mode), encoding="utf-8")

    def behave(self, **behaviour: dict[str, str]) -> None:
        by_number = {name.removeprefix("t"): value for name, value in behaviour.items()}
        (self.repo / "probe" / "behaviour").write_text(json.dumps(by_number), encoding="utf-8")

    def argv(self, *extra: str) -> list[str]:
        return ["--osworld-repo", str(self.repo), "--vm-image", str(self.tmp / "vm.qcow2"), "--subset",
                str(self.subset), "--out", str(self.tmp / "out"), "--work-dir", str(self.tmp / "work"),
                "--settle-s", "0", "--cost-poll-s", "0.1", *extra]

    def fetch(self, *extra: str) -> int:
        return runner.main(self.argv("--fetch", *extra), opener=self.hub, sleep=lambda _: None)

    def run_fetched(self, *extra: str) -> int:
        """The run step: no HF_TOKEN in its environment."""
        with self.monkeypatch.context() as patch:
            patch.delenv("HF_TOKEN", raising=False)
            return runner.main(self.argv(*extra), opener=self.hub, sleep=lambda _: None)

    def run(self, *extra: str) -> int:
        """The two steps of the workflow."""
        return self.fetch(*extra) or self.run_fetched(*extra)

    def report(self) -> tuple[dict[str, Any], str]:
        (path,) = (self.tmp / "out").glob("osworld_v2-*.json")
        text = path.read_text(encoding="utf-8")
        return json.loads(text), text

    def said(self, capfd: pytest.CaptureFixture[str]) -> str:
        """Everything public: stdout, stderr and the report; nothing private may be in it."""
        captured = capfd.readouterr()
        public = captured.out + captured.err + (self.report()[1] if (self.tmp / "out").exists() else "")
        for secret in (MARKER, TOKEN, MODEL_VALUE):
            assert secret not in public
        assert not self.private.exists()
        return captured.out


@pytest.fixture()
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch, ["001", "002"])


def alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def all_gone(world: World) -> None:
    at_evaluate = world.repo / "probe" / "running_at_evaluate"
    if at_evaluate.exists():
        assert json.loads(at_evaluate.read_text()) == []  # stopped before the scoring, not at the end of the run
    pids = [int(p) for p in (world.fake / "pids").read_text().split()]
    deadline = time.monotonic() + 10
    while any(alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not any(alive(p) for p in pids)


@posix
def test_a_run_reports_scores_and_keeps_everything_private(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    world.private.mkdir(parents=True)  # left over from a run that was killed
    (world.private / "old-task.py").write_text(MARKER, encoding="utf-8")
    world.behave(t002={"score": "{'score': 0.5, 'why': '" + MARKER + "'}"})
    assert world.run() == 0
    out = world.said(capfd)
    report, _ = world.report()
    assert "task 001: passed, score 1.00, $0.500, 1 steps" in out
    assert "task 002: failed, score 0.50" in out
    assert [(r["id"], r["score"], r["passed"], r["steps"]) for r in report["results"]] == [
        ("001", 1.0, True, 1), ("002", 0.5, False, 1)]
    assert report["benchmark"] == "osworld-v2.1-subset" and report["complete"] is True
    assert report["summary"]["mean_score"] == 0.75 and report["summary"]["cost_usd"] == 1.0

    task_env = json.loads((world.repo / "probe" / "task_env_001").read_text())  # what task code can see
    assert (world.repo / "probe" / "stdin_is_null").read_text() == "True"  # not the pipe the keys came on
    assert not [k for k in task_env if k.endswith(("_API_KEY", "_TOKEN", "_SECRET"))]
    assert TOKEN not in json.dumps(task_env) and MODEL_VALUE not in json.dumps(task_env)
    assert Path(task_env["OSWORLD_FILE_BASE_URL"]) == world.private / "assets"
    operon_env = json.loads((world.fake / "operon_env").read_text())
    assert operon_env["GEMINI_API_KEY"] == MODEL_VALUE and "HF_TOKEN" not in operon_env
    assert TOKEN not in json.dumps(operon_env)


@pytest.mark.parametrize("raw", [
    {"status": "error", "score": 0.0, "note": "setup error: x", "error": "ImportError: x"},
    {"status": "passed", "score": 7},
    {"status": "error", "score": 0.0, "error": "run ended early", "error_type": None},
    {"status": "error", "score": 0.0, "error": "setup error", "error_type": "other"},
    {"status": "passed", "score": 1.0},
])
def test_a_public_row_stays_the_same_when_rebuilt(raw: dict[str, Any]) -> None:
    once = runner.public_row({"id": "001", **raw}, ["001"])
    assert once is not None and runner.public_row(once, ["001"]) == once


@pytest.mark.parametrize(("error", "kind", "expected"), [
    ("the secret instruction", "ImportError", ("error", "other")),
    ("setup error", "the secret instruction", ("setup error", "other")),
    ("setup error", ["the secret instruction"], ("setup error", "other")),
    (["the secret instruction"], "the secret instruction", ("error", "other")),
    ("the secret instruction: x", None, ("error", "other")),
])
def test_text_outside_the_lists_never_passes_a_public_row(error: Any, kind: Any, expected: tuple[str, str]) -> None:
    row = runner.public_row({"id": "001", "status": "error", "score": 0.0, "error": error, "error_type": kind}, ["001"])
    assert row is not None and (row["error"], row["error_type"]) == expected
    assert "secret" not in json.dumps(row)


@posix
@pytest.mark.parametrize(("behaviour", "word", "kind"), [
    ({"setup": "error"}, "setup error", "RuntimeError"),
    ({"evaluate": "error"}, "evaluate error", "ValueError"),
    ({"setup": "odd"}, "setup error", "other"),  # a type named after task content
    ({"setup": "named"}, "setup error", "EnvironmentSetupError"),  # OSWorld's own fixed name
])
def test_a_failing_task_is_a_fixed_word(world: World, capfd: pytest.CaptureFixture[str], behaviour: dict[str, str],
                                        word: str, kind: str) -> None:
    world.behave(t001=behaviour)
    assert world.run() == 0  # the other task has a score
    out = world.said(capfd)
    assert f"task 001: error ({word}, {kind}), score 0.00" in out and "no score" not in out
    first, second = world.report()[0]["results"]
    assert (first["status"], first["error"], first["error_type"], first["score"], first["passed"]) == (
        "error", word, kind, 0.0, False)
    assert second["passed"] is True and second["error_type"] is None


@posix
def test_a_child_that_dies_leaves_only_a_fixed_message(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    world.behave(t002={"setup": "crash"})
    assert world.run() == 1
    out = world.said(capfd)
    assert "The run ended early: exit code 7, stage running." in out
    report = world.report()[0]
    assert report["complete"] is False
    assert [(r["id"], r["status"], r["error"]) for r in report["results"]] == [
        ("001", "passed", None), ("002", "error", "run ended early")]


@posix
@pytest.mark.parametrize("broken", ["served task", "pinned hash", "released hash", "hash list"])
def test_a_hash_mismatch_stops_before_anything_runs(world: World, capfd: pytest.CaptureFixture[str], broken: str,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    if broken == "served task":
        world.hub.tasks["002"] += f"# {MARKER}\n"
    elif broken == "pinned hash":
        data = json.loads(world.subset.read_text())
        data["tasks"][1]["sha256"] = "0" * 64
        world.subset.write_text(json.dumps(data), encoding="utf-8")
    elif broken == "released hash":  # the file matches our pin, the release's own list says something else
        path = world.repo / "benchmark_releases" / f"{tool.RELEASE}.task_hashes.json"
        data = json.loads(path.read_text())
        data["files"]["task_002.py"]["sha256"] = "0" * 64
        path.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr(tool, "HASHES_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    else:
        monkeypatch.setattr(tool, "HASHES_SHA256", "0" * 64)
    assert world.run() == 1
    assert "stopped: " in world.said(capfd)
    assert not (world.repo / "probe" / "task_env_001").exists()
    assert not (world.tmp / "out").exists()


@posix
def test_an_unexpected_error_in_the_parent_prints_no_message(world: World, capfd: pytest.CaptureFixture[str],
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any) -> None:
        raise KeyError(MARKER)

    monkeypatch.setattr(runner, "fetch_tasks", fail)
    assert world.run() == 1
    assert "stopped: KeyError (stage download)" in world.said(capfd)


@posix
def test_an_odd_score_is_an_error_never_a_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               capfd: pytest.CaptureFixture[str]) -> None:
    odd = ["float('nan')", "-0.5", "1.5", "float('inf')", "'1'", "True", "{'score': None}", "{'other': 1}"]
    numbers = [f"{i:03d}" for i in range(1, len(odd) + 1)]
    world = World(tmp_path, monkeypatch, numbers)
    world.behave(**{f"t{n}": {"score": score} for n, score in zip(numbers, odd, strict=True)})
    assert world.run("--max-cost-usd", "50") == 1
    assert "::error::Every task broke down before it could be scored" in world.said(capfd)
    assert world.report()[0]["complete"] is True
    rows = world.report()[0]["results"]
    assert [(r["status"], r["error"], r["score"], r["passed"]) for r in rows] == [
        ("error", "bad score", 0.0, False)] * len(odd)


@posix
def test_the_task_cap_stops_operon_and_still_scores(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    world.mode(cost=2.5, hang=True)
    started = time.monotonic()
    assert world.run("--limit", "1") == 0
    assert time.monotonic() - started < 40  # not operon's own 60 s
    world.said(capfd)
    (row,) = world.report()[0]["results"]
    assert (row["status"], row["score"], row["cost_usd"]) == ("cost_capped", 1.0, 2.5)
    all_gone(world)


@posix
def test_a_task_does_not_start_when_the_run_cap_cannot_cover_it(world: World,
                                                                capfd: pytest.CaptureFixture[str]) -> None:
    world.mode(cost=1.5)
    assert world.run("--max-cost-usd", "3") == 0
    assert "no more tasks were started" in world.said(capfd)
    report = world.report()[0]
    assert [r["id"] for r in report["results"]] == ["001"]
    assert report["budget_stop"] == {"limit_usd": 3, "spent_usd": 1.5, "tasks_run": 1, "tasks_planned": 2}
    assert not (world.repo / "probe" / "task_env_002").exists()


LOST = {"lost_calls": 1, "lost_call_max_usd": 2.0}


@posix
def test_a_lost_call_counts_against_the_task_cap(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    world.mode(cost=0.5, hang=True, usage=LOST)  # KAN-543: 0.5 known, under the $2 cap; 2.5 counted
    assert world.run("--limit", "1", "--task-timeout", "30") == 0
    world.said(capfd)
    (row,) = world.report()[0]["results"]
    assert (row["status"], row["cost_usd"], row["lost_calls"], row["lost_call_max_usd"]) == ("cost_capped", 0.5, 1, 2.0)
    assert world.report()[0]["summary"]["lost_calls"] == 1
    all_gone(world)


@posix
def test_a_lost_call_counts_against_the_run_cap(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    world.mode(cost=0.5, usage={**LOST, "lost_call_max_usd": 1.0})
    assert world.run("--max-cost-usd", "3") == 0
    world.said(capfd)
    assert [r["id"] for r in world.report()[0]["results"]] == ["001"]


@posix
def test_a_task_timeout_leaves_no_process(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    world.mode(cost=0.1, hang=True)
    world.behave(t001={"score": "0"})  # a passing end state would be reported as passed
    assert world.run("--limit", "1", "--task-timeout", "3") == 0
    world.said(capfd)
    assert world.report()[0]["results"][0]["status"] == "timed_out"
    all_gone(world)


@posix
def test_a_slow_setup_is_cut_off_even_inside_except_exception(world: World,
                                                              capfd: pytest.CaptureFixture[str]) -> None:
    world.behave(t001={"setup": "hang"})
    assert world.run("--limit", "1", "--setup-timeout", "1") == 1  # its one task ended in an error
    world.said(capfd)
    assert world.report()[0]["results"][0]["error"] == "setup timed out"


@posix
def test_ctrl_c_removes_the_private_folder_and_every_process(world: World,
                                                             capfd: pytest.CaptureFixture[str]) -> None:
    world.mode(cost=0.2, hang=True)
    finished = threading.Event()

    def interrupt() -> None:
        while not (world.fake / "pids").exists():
            if finished.wait(0.05):
                return
        if not finished.is_set():
            os.kill(os.getpid(), signal.SIGINT)

    before = signal.getsignal(signal.SIGINT)
    sender = threading.Thread(target=interrupt)
    sender.start()
    try:
        assert world.run() == 130
    finally:
        finished.set()
        sender.join()
    assert signal.getsignal(signal.SIGINT) is before
    out = world.said(capfd)
    report = world.report()[0]
    (row,) = report["results"]
    assert row["cost_usd"] == 0.2  # money already spent is still counted
    assert row["cut_off"] is True and report["summary"]["mean_score"] is None  # KAN-521
    assert "mean score none" in out
    all_gone(world)


@pytest.fixture()
def lose_a_stop(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], None]]:
    """Sends SIGINT inside a weakref callback, where Python drops the exception the handler raises."""
    dropped: list[Any] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda info: dropped.append(info.exc_type))

    class Thing:
        pass

    def lose() -> None:
        if dropped:
            return
        thing = Thing()
        _ref = weakref.ref(thing, lambda _: os.kill(os.getpid(), signal.SIGINT))
        del thing
        assert dropped == [KeyboardInterrupt]

    yield lose
    assert dropped == [KeyboardInterrupt]  # else the test did not test a lost stop


@posix
def test_kan_649_a_stop_lost_in_a_weakref_callback_still_ends_the_run(
        world: World, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
        lose_a_stop: Callable[[], None]) -> None:
    world.mode(cost=0.2, hang=True)
    read_raw, kill_session = runner.read_raw, runner.kill_session

    def read_then_lose(private: Path) -> dict[str, Any]:
        if (world.fake / "pids").exists():
            lose_a_stop()
        return read_raw(private)

    def second_signal_then_kill(proc: subprocess.Popen) -> None:
        os.kill(os.getpid(), signal.SIGINT)  # must not break the clean-up
        kill_session(proc)

    monkeypatch.setattr(runner, "read_raw", read_then_lose)
    monkeypatch.setattr(runner, "kill_session", second_signal_then_kill)
    before = signal.getsignal(signal.SIGINT)
    assert world.run("--task-timeout", "3") == 130
    assert signal.getsignal(signal.SIGINT) is before
    assert "The run was stopped by a signal." in world.said(capfd)
    assert [r["id"] for r in world.report()[0]["results"]] == ["001"]
    all_gone(world)


@posix
@pytest.mark.parametrize("where", ["setup", "operon start", "operon", "evaluate"])
def test_kan_649_a_stop_the_worker_lost_still_ends_it(world: World, capfd: pytest.CaptureFixture[str],
                                                      where: str) -> None:
    world.mode(cost=0.2, hang=where != "evaluate")  # hang: a started operon writes "pids"
    world.behave(t001={where: "lose a stop"})
    assert world.run("--task-timeout", "3") == 1
    assert "The run ended early: exit code " in world.said(capfd)
    assert not (world.repo / "probe" / "task_env_002").exists()  # no other task was started
    if where == "setup":
        assert not (world.fake / "pids").exists()  # no paid operon was started
    elif where == "operon start":
        assert not (world.repo / "probe" / "running_at_evaluate").exists()  # stopped at a poll, not at the time limit
        if (world.fake / "pids").exists():  # the first poll can come before operon wrote them
            all_gone(world)
    elif where == "operon":
        all_gone(world)
        assert not (world.repo / "probe" / "running_at_evaluate").exists()
        assert world.report()[0]["results"][0]["cost_usd"] == 0.2  # money already spent is still counted
    else:
        assert world.report()[0]["results"][0]["status"] == "passed"  # a finished score is kept


@posix
@pytest.mark.parametrize("call", ["task_001.py", "task_002/"])
def test_kan_649_a_stop_lost_during_the_fetch_still_ends_it(world: World, capfd: pytest.CaptureFixture[str],
                                                            monkeypatch: pytest.MonkeyPatch, call: str,
                                                            lose_a_stop: Callable[[], None]) -> None:
    served = world.hub.open

    def open_then_lose(request: Any, timeout: float = 0) -> Response:
        if call in request.full_url:  # a task file, or the last download
            lose_a_stop()
        return served(request, timeout)

    monkeypatch.setattr(world.hub, "open", open_then_lose)
    assert world.fetch() == 130
    assert "The fetch was stopped by a signal." in world.said(capfd)


@posix
@pytest.mark.parametrize("where", ["between chunks", "before a retry"])
def test_kan_649_a_stop_lost_during_a_download_ends_it_at_once(world: World, capfd: pytest.CaptureFixture[str],
                                                               monkeypatch: pytest.MonkeyPatch, where: str,
                                                               lose_a_stop: Callable[[], None]) -> None:
    served, calls = world.hub.open, []

    class Slow(Response):
        def read(self, size: int | None = -1) -> bytes:
            calls.append("read")
            lose_a_stop()
            return super().read(1)

    def open_slowly(request: Any, timeout: float = 0) -> Response:
        if not request.full_url.endswith("file.txt"):
            return served(request, timeout)
        if where == "between chunks":
            return Slow(world.hub.asset)
        calls.append("open")
        lose_a_stop()
        raise urllib.error.HTTPError(request.full_url, 503, "busy", Message(), None)

    monkeypatch.setattr(world.hub, "open", open_slowly)
    assert world.fetch() == 130
    assert len(calls) == 1
    assert "The fetch was stopped by a signal." in world.said(capfd)


PARENT = """
import sys
from evals import osworld_v2, osworld_v2_tasks
osworld_v2_tasks.HASHES_SHA256 = sys.argv[1]
sys.exit(osworld_v2.main(sys.argv[2:]))
"""


@posix
def test_a_killed_parent_leaves_a_report_and_cleanup_stops_what_survived(world: World,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    world.mode(cost=0.3, hang=True, hang_task="002")
    assert world.fetch() == 0
    env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
    env["PYTHONPATH"] = os.pathsep.join([str(world.fake), str(runner.REPO_ROOT)])
    parent = subprocess.Popen([sys.executable, "-c", PARENT, tool.HASHES_SHA256, *world.argv()], env=env,
                              cwd=runner.REPO_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    session = 0
    try:
        deadline = time.monotonic() + 30
        rows: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            if list((world.tmp / "out").glob("osworld_v2-*.json")):
                rows = world.report()[0]["results"]
                if len(rows) == 2 and rows[1]["cost_usd"] and (world.fake / "pids").exists():
                    break
            time.sleep(0.05)
        parent.kill()  # a cancelled job: no signal the parent can act on
        parent.wait()
        report = world.report()[0]
        assert report["complete"] is False and report["summary"]["cost_usd"] == 0.6
        assert [(r["id"], r["status"], r["score"], r["cost_usd"]) for r in report["results"]] == [
            ("001", "passed", 1.0, 0.3), ("002", "error", 0.0, 0.3)]
        assert [p.name for p in (world.tmp / "out").iterdir() if p.name.endswith(".tmp")] == []
        session = json.loads((world.private / runner.WORKER_FILE).read_text())["session"]
        pids = [int(p) for p in (world.fake / "pids").read_text().split()]
        assert alive(session) and all(alive(p) for p in pids)  # the child and operon outlived their parent

        monkeypatch.setenv("PATH", str(world.tmp))  # no docker here
        assert runner.main(["--cleanup", "--work-dir", str(world.tmp / "work")]) == 0
        deadline = time.monotonic() + 10
        while any(alive(p) for p in (session, *pids)) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not any(alive(p) for p in (session, *pids))
        assert not world.private.exists()
    finally:
        parent.kill()
        for pid in [session] if session else []:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)


@posix
@pytest.mark.parametrize("stale", ["start", "boot"])
def test_cleanup_never_kills_a_process_that_reused_the_id(tmp_path: Path, stale: str) -> None:
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        private = tmp_path / runner.PRIVATE_NAME
        private.mkdir()
        runner.record_worker(private, other.pid)
        record = json.loads((private / runner.WORKER_FILE).read_text())
        record[stale] = "1"
        (private / runner.WORKER_FILE).write_text(json.dumps(record), encoding="utf-8")
        runner.kill_recorded_worker(private)
        time.sleep(0.2)
        assert other.poll() is None
        runner.record_worker(private, other.pid)
        runner.kill_recorded_worker(private)
        assert other.wait(10) == -signal.SIGKILL
    finally:
        other.kill()
        other.wait()


OLD_ANONYMOUS, NEW_ANONYMOUS, NEW_IN_USE = "a" * 64, "b" * 64, "c" * 64


def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, volume_ls_fails: bool = False) -> Path:
    """A docker that has one container of the image with two volumes; returns the file its calls go to. The first
    ``volume ls`` shows one old anonymous volume; later ones show what a desktop left and made."""
    calls = tmp_path / "docker_calls"
    docker = tmp_path / "bin" / "docker"
    docker.parent.mkdir()
    later = [OLD_ANONYMOUS, NEW_ANONYMOUS, "named-new", "d" * 63]  # NEW_IN_USE is not dangling
    docker.write_text(
        f"#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\nwith open({str(calls)!r}, 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1] == 'ps':\n    print('abc123')\n"
        "if sys.argv[1] == 'inspect':\n    print('vol-one\\nvol-two')\n"
        "if sys.argv[1:3] == ['volume', 'ls']:\n"
        f"    if {volume_ls_fails}:\n        sys.exit(1)\n"
        f"    if 'dangling=true' in sys.argv:\n        print('\\n'.join({later!r}))\n"
        f"    else:\n        print('\\n'.join({[OLD_ANONYMOUS]!r}))\n"
        "if sys.argv[1:3] == ['image', 'inspect']:\n    print('1')\n", encoding="utf-8")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{docker.parent}{os.pathsep}{os.environ['PATH']}")
    return calls


def docker_calls(calls: Path) -> list[list[str]]:
    return [json.loads(line) for line in calls.read_text().splitlines()]


class Desktop:
    def __init__(self, calls: Path) -> None:
        self.calls, self.closed = calls, []

    def reset(self, task_config: Any = None) -> dict[str, str]:
        return {}

    def close(self) -> None:
        self.closed.append([c[0] for c in docker_calls(self.calls)])


ASKED = ["ps", "-aq", "--filter", f"ancestor={osworld_free.IMAGE}"]
DANGLING = ["volume", "ls", "-q", "--filter", "dangling=true"]


@posix
def test_closing_a_desktop_removes_the_volumes_its_container_had_and_left(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_docker(tmp_path, monkeypatch)
    desktop = Desktop(calls)
    env = runner.TaskEnv(lambda _: desktop, 60, 60)
    env.reset({})
    env.close()
    env.close()  # the second one does nothing
    said = docker_calls(calls)
    assert said[:2] == [["volume", "ls", "-q"], ASKED]  # the baseline, before the desktop is made
    assert said[2][0] == "inspect" and said[2][-1] == "abc123"
    # Only new, unused, anonymous ones besides the container's own: not the old, the named, the odd or the used one.
    assert said[3:] == [DANGLING, ["volume", "rm", NEW_ANONYMOUS, "vol-one", "vol-two"]]
    assert desktop.closed == [["volume", "ps", "inspect"]]  # the container was asked about before it went


@posix
def test_without_a_volume_baseline_only_the_containers_volumes_go(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_docker(tmp_path, monkeypatch, volume_ls_fails=True)
    env = runner.TaskEnv(lambda _: Desktop(calls), 60, 60)
    env.reset({})
    env.close()
    said = docker_calls(calls)
    assert DANGLING not in said and said[-1] == ["volume", "rm", "vol-one", "vol-two"]


@posix
@pytest.mark.parametrize(("boot", "error"), [("raises", KeyError), ("hangs", runner.SetupTimeout)])
def test_a_desktop_that_fails_to_boot_leaves_no_container_or_volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    boot: str, error: type[Exception]) -> None:
    calls = fake_docker(tmp_path, monkeypatch)

    def factory(_: Any) -> Any:
        if boot == "raises":
            raise KeyError("boot")
        time.sleep(5)
        raise AssertionError("the setup limit did not cover the boot")

    env = runner.TaskEnv(factory, 0.5, 60)
    with pytest.raises(error):
        env.reset({})
    said = docker_calls(calls)  # cleaned up at once, before anyone closes the env
    env.close()
    assert docker_calls(calls) == said  # nothing is left to do
    assert said[3:] == [ASKED, ["rm", "-f", "-v", "abc123"], DANGLING,
                        ["volume", "rm", NEW_ANONYMOUS, "vol-one", "vol-two"]]


SHARED_FOLDER = "secret_payroll_2025"


class BadListHub(Hub):
    """The shared folder's list fails: an error status, a next page elsewhere, or a body that is not what it says."""

    def __init__(self, tasks: dict[str, str], failure: str) -> None:
        super().__init__(tasks)
        self.failure = failure

    def open(self, request: Any, timeout: float = 0) -> Response:
        url = request.full_url
        if "/api/datasets/" not in url or SHARED_FOLDER not in url:
            return super().open(request, timeout)
        if self.failure == "status":
            raise urllib.error.HTTPError(url, 503, SHARED_FOLDER, Message(), None)
        if self.failure == "next page":
            response = Response(b"[]")
            response.headers["Link"] = f'<https://elsewhere.invalid/{SHARED_FOLDER}>; rel="next"'
            return response
        bodies = {"not json": SHARED_FOLDER, "not a list of entries": json.dumps([SHARED_FOLDER]),
                  "bad size": json.dumps([{"type": "file", "path": SHARED_FOLDER, "size": SHARED_FOLDER}])}
        return Response(bodies[self.failure].encode())


@posix
@pytest.mark.parametrize(("failure", "said"), [
    ("status", "stopped: an asset list of task 001 could not be read (status 503)"),
    ("next page", "stopped: an asset list of task 001 could not be read to the end"),
    ("not json", "stopped: JSONDecodeError (stage download)"),
    ("not a list of entries", "stopped: AttributeError (stage download)"),
    ("bad size", "stopped: ValueError (stage download)"),
])
def test_a_failing_asset_list_names_the_task_never_the_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              capfd: pytest.CaptureFixture[str], failure: str,
                                                              said: str) -> None:
    world = World(tmp_path, monkeypatch, ["001"])
    source = made_up_task("001").replace(f"task_001/{MARKER}-file.txt", f"{SHARED_FOLDER}/x.csv")
    world.hub = BadListHub({"001": source}, failure)
    sha, size = hashlib.sha256(source.encode()).hexdigest(), len(source.encode())
    hashes = world.repo / "benchmark_releases" / f"{tool.RELEASE}.task_hashes.json"
    hashes.write_text(json.dumps({"files": {"task_001.py": {"sha256": sha, "size": size}}}), encoding="utf-8")
    monkeypatch.setattr(tool, "HASHES_SHA256", hashlib.sha256(hashes.read_bytes()).hexdigest())
    world.subset.write_text(json.dumps({"release": tool.RELEASE, "tasks": [{"number": "001", "sha256": sha}]}), "utf-8")
    assert world.fetch() == 1
    captured = capfd.readouterr()
    assert said in captured.out
    assert SHARED_FOLDER not in captured.out + captured.err


def refuse_every_task(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool, "classify", lambda *_: ({"ports"}, set()))


@posix
def test_fetch_refuses_a_task_the_check_does_not_find_runnable(world: World, capfd: pytest.CaptureFixture[str],
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_every_task(monkeypatch)
    assert world.fetch() == 1
    assert "stopped: task 001 is not one the task check finds runnable" in world.said(capfd)


@posix
def test_the_run_refuses_a_fetched_task_the_check_does_not_find_runnable(world: World,
                                                                         capfd: pytest.CaptureFixture[str],
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    assert world.fetch() == 0
    refuse_every_task(monkeypatch)
    assert world.run_fetched() == 1
    assert "stopped: task 001 is not one the task check finds runnable" in capfd.readouterr().out
    assert not (world.repo / "probe" / "task_env_001").exists()


ASSET = b"made-up asset"
BLOB = hashlib.sha1(f"blob {len(ASSET)}\0".encode() + ASSET, usedforsecurity=False).hexdigest()
SHA = hashlib.sha256(ASSET).hexdigest()


@pytest.mark.parametrize(("entry", "good"), [
    ({"size": len(ASSET), "lfs": {"oid": SHA, "size": len(ASSET)}}, True),
    ({"size": len(ASSET), "lfs": {"oid": "0" * 64, "size": len(ASSET)}}, False),
    ({"size": len(ASSET), "oid": BLOB}, True),
    ({"size": len(ASSET), "oid": "0" * 40}, False),
    ({"size": len(ASSET) + 1}, False),  # no hash in the entry, so only the size can refuse it
], ids=["good lfs", "wrong sha256", "good blob", "wrong blob hash", "wrong size"])
def test_a_download_is_checked_against_the_tree(tmp_path: Path, entry: dict[str, Any], good: bool) -> None:
    class Served:
        def open(self, request: Any, timeout: float = 0) -> Response:
            return Response(ASSET)

    url = "https://hub.invalid/asset"
    assert runner._download(Served(), TOKEN, url, tmp_path / "asset", entry, lambda _: None) is good


def test_leftovers_of_a_killed_run_are_deleted_at_start(tmp_path: Path) -> None:
    old = tmp_path / runner.PRIVATE_NAME / "tasks" / "task_001.py"
    old.parent.mkdir(parents=True)
    old.write_text(MARKER, encoding="utf-8")
    private = runner.make_private(tmp_path)
    assert private == old.parents[1] and not old.exists()
    if sys.platform != "win32":
        assert private.stat().st_mode & 0o777 == 0o700


def test_the_committed_task_list_is_what_the_written_rule_picks() -> None:
    # The 17 tasks the free task-list run found runnable (Actions run 51591832900, 2026-12-24).
    can_run = "001 002 004 010 012 029 040 042 049 054 059 063 066 076 088 094 105".split()
    assert [task["number"] for task in runner.load_subset()] == tool.pick(can_run)


def test_an_empty_task_list_stops_before_any_download(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    class NoNetwork:
        def open(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("nothing may be downloaded")

    empty, work = tmp_path / "subset.json", tmp_path / "work"
    empty.write_text(json.dumps({"release": tool.RELEASE, "tasks": []}), encoding="utf-8")
    assert runner.main(["--subset", str(empty), "--work-dir", str(work)], opener=NoNetwork()) == 1
    assert "Nothing was downloaded" in capsys.readouterr().out
    assert not work.exists()


@pytest.mark.parametrize("name", ["GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"])
def test_the_demo_refuses_a_key_or_token(name: str, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    for other in (*runner.MODEL_KEYS, "HF_TOKEN"):
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(name, TOKEN)
    with pytest.raises(SystemExit):
        runner.main(["--demo"])
    said = capsys.readouterr().err
    assert name in said and TOKEN not in said


@pytest.mark.parametrize("extra", [["--subset", "x.json"], ["--only", "0"], ["--model", "claude-sonnet-5-5"]])
def test_the_demo_takes_no_real_task_or_model(extra: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*runner.MODEL_KEYS, "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit):
        runner.main(["--demo", *extra])


@posix
def test_the_demo_goes_through_the_same_path(world: World, capfd: pytest.CaptureFixture[str],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    fake_docker(world.tmp, monkeypatch)
    for name in (*runner.MODEL_KEYS, "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    stub = world.tmp / "replay_python"
    stub.write_text(
        f"#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\n"
        f"assert sys.argv[1:4] == ['-m', 'evals.replay', 'play'] and Path(sys.argv[4]).is_file()\n"
        f"Path({str(world.repo / 'probe' / 'done')!r}).write_text('')\n"
        "print(json.dumps({'ok': True, 'matched_steps': 4}))\n", encoding="utf-8")
    stub.chmod(0o755)
    argv = ["--demo", "--osworld-repo", str(world.repo), "--vm-image", str(world.tmp / "vm.qcow2"), "--out",
            str(world.tmp / "out"), "--work-dir", str(world.tmp / "work"), "--settle-s", "0",
            "--operon-python", str(stub)]
    assert runner.main(argv) == 0
    captured = capfd.readouterr()
    assert "task 000: passed, score 1.00, $0.000, 4 steps" in captured.out
    assert "The desktop image declares 1 volumes." in captured.out
    assert "demo log|" not in captured.out
    assert json.loads((world.repo / "probe" / "launched").read_text()) == ["gnome-terminal", "--maximize"]
    report = world.report()[0]
    assert report["benchmark"] == "osworld-v2.1-demo" and report["label"] == "Demo · OSWorld 2.0"
    assert not world.private.exists() and not world.hub.calls
    assert report["max_steps"] == 150 and report["max_task_cost_usd"] == 2.0
    assert report["fresh_look"] == "watch"
    assert report["summary"]["mean_steps"] == 4.0


def test_the_demo_recording_still_replays_through_the_real_loop() -> None:
    result = asyncio.run(replay.replay(json.loads(runner.DEMO_RECORDING.read_text(encoding="utf-8"))))
    assert result.ok, result.message


def test_kan_515_the_public_row_keeps_a_wait_for_a_person() -> None:
    cause = bench_cause(passed=False, bench_error=False, run_status="cancelled", stop_reason="waiting_for_user")
    row = {"id": "001", "status": "failed", "score": 0.0, "run_status": "cancelled", "stop_reason": "waiting_for_user",
           "failure_cause": cause}
    public = runner.public_row(row, ["001"])
    assert public is not None and public["failure_cause"] == "needs_user" and not no_score([public])


def test_kan_537_the_public_row_keeps_clean_fresh_look_counts() -> None:
    counts = {"mode": "watch", "checked": 2, "would_skip": 1, "no_answer": 0, "typical_ms": 210.15, "slowest_ms": 640}
    public = runner.public_row({"id": "001", "status": "passed", "score": 1.0, "fresh_look": counts}, ["001"])
    assert public is not None
    assert public["fresh_look"] == {**counts, "typical_ms": round(210.15, 1), "slowest_ms": 640.0}
    assert runner.public_row(public, ["001"]) == public  # the dashboard's second pass

    dirty = {"mode": "watch", "checked": MARKER, "would_skip": True, "no_answer": -3, "typical_ms": float("nan"),
             "slowest_ms": 1e300, "extra": MARKER, MARKER: MARKER}
    public = runner.public_row({"id": "001", "fresh_look": dirty}, ["001"])
    assert public is not None and MARKER not in json.dumps(public)
    assert public["fresh_look"] == {"mode": "watch", "checked": 0, "would_skip": 0, "no_answer": 0,
                                    "typical_ms": None, "slowest_ms": None}
    for other in (MARKER, {"mode": MARKER}, None, [counts]):
        public = runner.public_row({"id": "001", "fresh_look": other}, ["001"])
        assert public is not None and "fresh_look" not in public and MARKER not in json.dumps(public)


def test_the_public_row_drops_everything_that_is_not_on_the_list() -> None:
    row = {"id": "001", "score": 0.5, "status": MARKER, "cost_usd": MARKER, "seconds": float("nan"), "steps": -3,
           "run_id": MARKER, "run_status": MARKER, "stop_reason": MARKER, "failure_cause": MARKER,
           "error": MARKER, "note": MARKER, "log": MARKER, "done_checks": MARKER, "loop_flag": MARKER,
           "domain": MARKER, MARKER: MARKER}
    public = runner.public_row(row, ["001"])
    assert public is not None and MARKER not in json.dumps(public)
    assert (public["status"], public["cost_usd"], public["seconds"], public["steps"]) == ("error", 0, 0, 0)
    assert runner.public_row({**row, "id": MARKER}, ["001"]) is None
    raw = {"model_id": MARKER, "label": MARKER, "git_sha": MARKER,
           "budget_stop": {"limit_usd": MARKER, "spent_usd": 1, "tasks_run": 1, MARKER: 1}}
    args = runner.build_parser().parse_args([])
    report = runner.public_report(raw, [], args, planned=1, suite_size=1, complete=False, started_at="now")
    assert MARKER not in json.dumps(report)


@pytest.mark.parametrize(("argv", "expected"), [
    ([], "gemini-3.5-flash-lite"), (["--gemini-model", "gemini-3.8-flash"], "gemini-3.8-flash"),
    (["--model", "claude-sonnet-5-5"], None), (["--demo"], None)])
def test_a_report_with_no_child_model_id_names_the_model_the_run_sets(argv: list[str], expected: str | None) -> None:
    """KAN-510: a child that stopped before saving leaves no model id; a demo claims no model."""
    args = runner.build_parser().parse_args(argv)
    report = runner.public_report({}, [], args, planned=1, suite_size=1, complete=False, started_at="now")
    assert report["model_id"] == expected
    assert report["password_line"] is ("--demo" not in argv)  # KAN-540


def test_the_fixed_words_match_operons_own() -> None:
    assert set(runner.CAUSES) == {c.value for c in RunFailureCause}
    assert set(runner.RUN_STATUSES) == {s.value for s in RunStatus}
    assert {s.value for s in StopReason} >= set(runner.STOP_REASONS)


def test_list_and_job_minutes_need_no_checkout_and_print_numbers_only(tmp_path: Path,
                                                                     capsys: pytest.CaptureFixture[str]) -> None:
    subset = tmp_path / "subset.json"
    tasks = [{"number": n, "sha256": "a" * 64} for n in ("004", "017")]
    subset.write_text(json.dumps({"release": tool.RELEASE, "tasks": tasks}), encoding="utf-8")
    assert runner.main(["--subset", str(subset), "--list"]) == 0
    assert capsys.readouterr().out == "004\n017\n"
    assert runner.main(["--subset", str(subset), "--job-minutes"]) == 0
    assert capsys.readouterr().out == "290\n"


@pytest.mark.parametrize("extra", [
    ["--max-cost-usd", "nan"], ["--max-task-cost-usd", "0"], ["--max-task-cost-usd", "11"],
    ["--task-timeout", "inf"],
])
def test_a_cap_that_would_not_cap_is_refused(extra: list[str]) -> None:
    with pytest.raises(SystemExit):
        runner.main(extra)


def test_keep_private_is_refused_in_github_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    with pytest.raises(SystemExit):
        runner.main(["--keep-private"])


@posix
def test_a_demo_that_does_not_pass_exits_non_zero_and_prints_its_defused_log(
        world: World, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*runner.MODEL_KEYS, "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    stub = world.tmp / "replay_python"  # never makes the file the task asks for
    stub.write_text(
        f"#!{sys.executable}\nimport json\nprint(json.dumps({{'ok': True, 'matched_steps': 1}}))\n", encoding="utf-8")
    stub.chmod(0o755)
    world.behave(t000={"score": "0.5"})
    (world.repo / "desktop_env" / "task_base.py").write_text(
        TASK_BASE + "\nprint('::error::boo\\r##[group]x')\n", encoding="utf-8")
    assert runner.main(["--demo", "--osworld-repo", str(world.repo), "--vm-image", str(world.tmp / "vm.qcow2"),
                        "--out", str(world.tmp / "out"), "--work-dir", str(world.tmp / "work"), "--settle-s", "0",
                        "--operon-python", str(stub)]) == 1
    out = capfd.readouterr().out
    assert "The demo did not pass." in out and "demo log| --- child.log ---" in out
    logged = [line for line in out.splitlines() if "boo" in line]
    assert logged and all(line.startswith("demo log| ") for line in logged)
    assert "##[" not in out and "\r" not in out
    assert not world.private.exists()


@posix
def test_a_real_run_never_prints_the_private_log(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    world.behave(t001={"score": "0"}, t002={"setup": "error"})
    assert world.run() == 0
    assert "demo log|" not in world.said(capfd)


def test_fetch_downloads_checks_and_prints_counts_only(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    assert world.fetch() == 0
    captured = capfd.readouterr()
    assert captured.out == "2 tasks downloaded and checked.\n" and captured.err == ""
    assert world.hub.calls and (world.private / "tasks" / "task_002.py").is_file()
    manifest = json.loads((world.private / runner.MANIFEST).read_text(encoding="utf-8"))
    assert manifest["numbers"] == ["001", "002"] and len(manifest["assets"]) == 2
    assert not (world.repo / "probe" / "task_env_001").exists()  # no task code ran
    if sys.platform != "win32":
        assert world.private.stat().st_mode & 0o777 == 0o700


def test_fetch_needs_the_token(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(SystemExit):
        world.fetch()
    assert not world.hub.calls and not world.private.exists()


@posix
@pytest.mark.parametrize("value", [TOKEN, ""])
def test_the_run_refuses_to_start_with_hf_token_in_its_environment(
        world: World, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    assert world.fetch() == 0
    monkeypatch.setenv("HF_TOKEN", value)
    with pytest.raises(SystemExit):
        runner.main(world.argv(), opener=world.hub)
    assert "HF_TOKEN is set" in capfd.readouterr().err
    assert not (world.repo / "probe" / "task_env_001").exists()


@posix
def test_the_run_needs_no_hugging_face(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    assert world.fetch() == 0
    calls = len(world.hub.calls)
    assert world.run_fetched() == 0
    assert len(world.hub.calls) == calls
    assert "2/2 passed" in world.said(capfd)


@posix
def test_a_run_without_a_fetch_stops(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    assert world.run_fetched() == 1
    assert "run --fetch first" in capfd.readouterr().out
    assert not (world.tmp / "out").exists()


@posix
@pytest.mark.parametrize("broken", ["task", "asset", "extra asset", "linked asset", "no manifest", "open folder",
                                    "linked folder", "not fetched"])
def test_the_run_checks_the_fetched_files_again(world: World, capfd: pytest.CaptureFixture[str], broken: str) -> None:
    assert world.fetch("--limit", "1") == 0
    private = world.private
    asset = private / "assets" / "task_001" / f"{MARKER}-file.txt"
    if broken == "task":
        with (private / "tasks" / "task_001.py").open("a", encoding="utf-8") as handle:
            handle.write("# changed\n")
    elif broken == "asset":
        asset.write_text("changed", encoding="utf-8")
    elif broken == "extra asset":
        (asset.parent / "added.txt").write_text("added", encoding="utf-8")
    elif broken == "linked asset":
        asset.unlink()
        asset.symlink_to(world.subset)
    elif broken == "no manifest":
        (private / runner.MANIFEST).unlink()
    elif broken == "open folder":
        private.chmod(0o755)
    elif broken == "linked folder":
        moved = world.tmp / "moved"
        private.rename(moved)
        private.symlink_to(moved, target_is_directory=True)
    extra = () if broken == "not fetched" else ("--limit", "1")
    assert world.run_fetched(*extra) == 1
    assert "stopped: " in capfd.readouterr().out
    assert not (world.repo / "probe" / "task_env_001").exists()
    assert not private.exists() and not (world.tmp / "out").exists()


@posix
def test_cleanup_removes_the_private_folder_and_only_containers_of_the_image(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls = tmp_path / "calls"
    docker = tmp_path / "bin" / "docker"
    docker.parent.mkdir()
    docker.write_text(
        f"#!{sys.executable}\nimport json, sys\nwith open({str(calls)!r}, 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1] == 'ps':\n    print('abc123\\ndef456')\n", encoding="utf-8")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(docker.parent))
    (tmp_path / runner.PRIVATE_NAME / "tasks").mkdir(parents=True)
    assert runner.main(["--cleanup", "--work-dir", str(tmp_path)]) == 0
    assert not (tmp_path / runner.PRIVATE_NAME).exists()
    assert [json.loads(line) for line in calls.read_text().splitlines()] == [
        ["ps", "-aq", "--filter", f"ancestor={osworld_free.IMAGE}"], ["rm", "-f", "-v", "abc123", "def456"]]
    assert "Removed 2 containers" in capsys.readouterr().out


def test_cleanup_without_docker_or_folder_is_fine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    assert runner.main(["--cleanup", "--work-dir", str(tmp_path)]) == 0


def test_the_pins_are_plain_lines_setup_can_read(capsys: pytest.CaptureFixture[str]) -> None:
    assert runner.main(["--pins"]) == 0
    pins = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert pins["CODE_COMMIT"] == tool.CODE_COMMIT and len(pins["CODE_COMMIT"]) == 40
    assert pins["IMAGE_URL"] == runner.IMAGE_URL and len(pins["IMAGE_SHA256"]) == 64
    assert int(pins["IMAGE_BYTES"]) == runner.IMAGE_BYTES and int(pins["MIN_FREE_GB"]) >= 60


# --- scripts/osworld-vm/setup-v2.sh, run for real with fake docker, git, uv and curl ------------------

SETUP_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/osworld-vm/setup-v2.sh"
SHA = "a" * 40
# The one ffmpeg archive OSWorld-V2's osworld-ffmpeg package downloads on linux-x86_64 (KAN-525).
FFMPEG_SHA256 = "abda8d77ce8309141f83ab8edf0596834087c52467f6badf376a6a2a4c87cf67"
FFMPEG_URL = "https://johnvansickle.com/ffmpeg/releases/ffmpeg-7.0.2-amd64-static.tar.xz"
FFMPEG_BACKUP = ("https://huggingface.co/espnet/ci_tools/resolve/28caafa16f031ab94bcef5fa2f842cf04d888891/"
                 "ffmpeg-release-amd64-static.tar.xz")


class Setup:
    def __init__(self, tmp: Path) -> None:
        if sys.platform != "linux" or not shutil.which("bash"):
            pytest.skip("needs Linux: bash, GNU stat and df")
        self.tmp, self.home, self.data = tmp, tmp / "home", tmp / "data"
        self.home.mkdir()
        self.log = tmp / "calls"
        self.zip = tmp / "served.zip"
        with zipfile.ZipFile(self.zip, "w") as archive:
            archive.writestr("image.qcow2", "the image")
            archive.writestr("other.txt", "not wanted")
        (tmp / "kvm").write_text("", encoding="utf-8")
        # The checkout's builds.json as committed. The fake git puts it there; the fake uv notes what each sync saw.
        self.builds = tmp / "builds.json"
        self.set_builds(FFMPEG_SHA256)
        self.pins = {"CODE_COMMIT": SHA, "IMAGE_URL": "https://huggingface.co/datasets/xlangai/x/image.zip",
                     "IMAGE_BYTES": str(self.zip.stat().st_size),
                     "IMAGE_SHA256": hashlib.sha256(self.zip.read_bytes()).hexdigest(), "IMAGE_FILE": "image.qcow2",
                     "MIN_FREE_GB": "0", "MIN_RUN_FREE_GB": "0"}
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        log = f'echo "$(basename "$0") $*" >> "{self.log}"\n'
        # What the fake uv puts in both venvs; a file "import_fails" breaks the import of the code it names.
        python = tmp / "python"
        python.write_text("#!/bin/sh\n" + log + f'[ -e "{tmp}/import_fails" ] || exit 0\n'
                          f'case "$*" in *"$(cat "{tmp}/import_fails")"*) exit 1 ;; esac\n', encoding="utf-8")
        python.chmod(0o755)
        tools = {
            "docker": "exit 0\n",
            "sleep": log,
            # A file "sync_failures" holds how many more syncs fail (KAN-512: the ffmpeg download's HTTP 415).
            "uv": log + f'''if [ "$1" = sync ]; then
  cat "$HOME/OSWorld-V2/packages/osworld-ffmpeg/builds.json" >> "{tmp}/synced"; echo >> "{tmp}/synced"
fi
if [ "$1" = sync ] && [ -e "{tmp}/sync_failures" ]; then
  left=$(cat "{tmp}/sync_failures")
  if [ "$left" -gt 0 ]; then echo $((left - 1)) > "{tmp}/sync_failures"; echo "HTTP Error 415" >&2; exit 1; fi
fi
if [ "$1" = sync ]; then
  mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"; cp "{python}" "$UV_PROJECT_ENVIRONMENT/bin/python"
fi
if [ "$1" = venv ]; then
  for dir in "$@"; do :; done; mkdir -p "$dir/bin"; cp "{python}" "$dir/bin/python"
fi
case "$*" in *" -r -") sed "s/^/uv stdin /" >> "{self.log}" ;; esac
''',
            "curl": log + f'while [ "$1" != "-o" ]; do shift; done; cp "{self.zip}" "$2"\n',
            "git": log + f'''if [ "$1" = init ]; then mkdir -p "$3/.git"; exit 0; fi
dir=$2; shift 2
builds="$dir/packages/osworld-ffmpeg/builds.json"
case "$*" in
  "rev-parse"*) cat "$dir/.git/sha" 2>/dev/null || exit 1 ;;
  "checkout -q -- packages/osworld-ffmpeg/builds.json") cp "{self.builds}" "$builds" ;;
  "checkout"*)
    echo {SHA} > "$dir/.git/sha"; mkdir -p "$dir/packages/osworld-ffmpeg"; cp "{self.builds}" "$builds"
    locked=$(cat "{tmp}/locked_opencv" 2>/dev/null || echo 4.8.1.78)
    printf '[[package]]\\nname = "opencv-python"\\nversion = "%s"\\n' "$locked" > "$dir/uv.lock" ;;
esac
''',
        }
        for name, body in tools.items():
            (bin_dir / name).write_text("#!/bin/sh\n" + body, encoding="utf-8")
            (bin_dir / name).chmod(0o755)
        self.path = f"{bin_dir}:/usr/bin:/bin"

    def run(self, **extra: str) -> subprocess.CompletedProcess[str]:
        repo = self.tmp / "repo"
        (repo / "evals").mkdir(parents=True, exist_ok=True)
        (repo / "evals/__init__.py").write_text("", encoding="utf-8")
        lines = "".join(f"print({f'{k}={v}'!r})\n" for k, v in self.pins.items())
        (repo / "evals/osworld_v2.py").write_text(lines, encoding="utf-8")
        env = {"PATH": self.path, "HOME": str(self.home), "OSW2_DATA_DIR": str(self.data),
               "OSW2_KVM": str(self.tmp / "kvm"), "PYTHONDONTWRITEBYTECODE": "1", **extra}
        return subprocess.run(["bash", str(SETUP_SCRIPT), str(repo)], env=env, capture_output=True, text=True,
                              timeout=60, check=False)

    def set_builds(self, sha256: str, artifacts: int = 1) -> None:
        artifact = {"url": FFMPEG_URL, "sha256": sha256, "kind": "tar.xz"}
        other = {"linux-aarch64": {"artifacts": [{"url": "https://example.invalid/arm", "sha256": "b" * 64}]}}
        self.builds.write_text(json.dumps({"linux-x86_64": {"artifacts": [artifact] * artifacts}, **other}),
                               encoding="utf-8")

    def synced(self) -> list[dict]:
        """The linux-x86_64 ffmpeg artifact each sync saw."""
        text, seen = (self.tmp / "synced").read_text(encoding="utf-8").strip(), []
        while text:
            builds, end = json.JSONDecoder().raw_decode(text)
            seen.append(builds["linux-x86_64"]["artifacts"][0])
            text = text[end:].strip()
        return seen

    def builds_in_checkout(self) -> str:
        return (self.home / "OSWorld-V2/packages/osworld-ffmpeg/builds.json").read_text(encoding="utf-8")

    def calls(self, tool_name: str) -> list[str]:
        lines = self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []
        return [line for line in lines if line.startswith(tool_name + " ")]


def test_setup_installs_the_pinned_things_and_is_safe_to_repeat(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    done = setup.run()
    assert done.returncode == 0, done.stdout + done.stderr
    assert (setup.data / "image.qcow2").read_text(encoding="utf-8") == "the image"
    assert sorted(p.name for p in setup.data.iterdir()) == ["image.qcow2", "image.qcow2.ok"]  # no zip, no other member
    (sync,) = [c for c in setup.calls("uv") if " sync " in c]
    assert "--locked" in sync and "--no-dev" in sync and "--extra" not in sync and "--all-extras" not in sync
    assert f"--project {setup.home}/OSWorld-V2" in sync and "--python 3.12" in sync
    assert any(c.endswith(f"xlang-ai/OSWorld-V2 {SHA}") for c in setup.calls("git"))
    opencv_then_load(setup)

    setup.log.unlink()
    assert setup.run().returncode == 0
    opencv_then_load(setup)
    setup.log.unlink()
    assert setup.run().returncode == 0
    assert not setup.calls("curl")  # the image is kept
    git = " / ".join(setup.calls("git"))
    assert " fetch " not in git and f"reset -q --hard {SHA}" in git and "clean -q -ffdx" in git


def opencv_then_load(setup: Setup) -> None:
    """KAN-512: neither OpenCV package from the lock, then exactly the hash-pinned headless one, then the load."""
    lines = setup.log.read_text(encoding="utf-8").splitlines()
    (sync,) = [i for i, c in enumerate(lines) if " sync " in c]
    for name in ("opencv-python", "opencv-python-headless"):
        assert f"--no-install-package {name}" in lines[sync]
    (gone,) = [i for i, c in enumerate(lines) if " pip uninstall " in c]
    assert lines[gone].endswith("opencv-python opencv-python-headless")
    (added,) = [i for i, c in enumerate(lines) if "--require-hashes" in c]
    assert "--no-deps" in lines[added]
    (pinned,) = [c for c in lines if c.startswith("uv stdin ")]
    assert pinned.startswith("uv stdin opencv-python-headless==4.8.1.78 --hash=sha256:")
    load, operon = [i for i, c in enumerate(lines) if c.startswith("python ")]
    assert "import desktop_env.desktop_env" in lines[load] and "task_loader" in lines[load]
    assert lines[operon].startswith("python -c import operon.cli, operon.api.frontdoor, ")
    assert "operon.environments.osworld" in lines[operon]
    assert sync < gone < added < load < operon
    assert all(i > load for i, c in enumerate(lines) if c.startswith("curl "))


@pytest.mark.parametrize(("broken", "message"), [
    ("import desktop_env", "desktop code does not load"),
    ("import operon.cli", "Operon does not load"),
])
def test_setup_stops_before_the_image_when_the_code_does_not_load(tmp_path: Path, broken: str, message: str) -> None:
    setup = Setup(tmp_path)
    (tmp_path / "import_fails").write_text(broken, encoding="utf-8")
    done = setup.run()
    assert done.returncode != 0 and message in done.stderr, done.stdout + done.stderr
    assert not setup.calls("curl")


def test_setup_tries_a_failed_sync_again_and_goes_on(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    (tmp_path / "sync_failures").write_text("2", encoding="utf-8")
    done = setup.run()
    assert done.returncode == 0, done.stdout + done.stderr
    assert len([c for c in setup.calls("uv") if " sync " in c]) == 3
    assert setup.calls("sleep") == ["sleep 20", "sleep 40"]
    assert done.stdout.count("trying again in") == 2
    assert (setup.data / "image.qcow2").exists()


def test_setup_gives_up_after_four_failed_syncs(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    (tmp_path / "sync_failures").write_text("99", encoding="utf-8")
    done = setup.run()
    assert done.returncode != 0 and "did not install in 4 tries" in done.stderr, done.stdout + done.stderr
    assert len([c for c in setup.calls("uv") if " sync " in c]) == 4
    assert setup.calls("sleep") == ["sleep 20", "sleep 40", "sleep 60"]
    assert not [c for c in setup.calls("uv") if " pip " in c or " venv " in c]
    assert not setup.calls("python") and not setup.calls("curl")


def restores(setup: Setup) -> list[str]:
    return [c for c in setup.calls("git") if c.endswith("checkout -q -- packages/osworld-ffmpeg/builds.json")]


def test_setup_adds_the_ffmpeg_backup_after_a_failed_sync_and_restores_the_file(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    (tmp_path / "sync_failures").write_text("2", encoding="utf-8")
    done = setup.run()
    assert done.returncode == 0, done.stdout + done.stderr
    first, second, third = setup.synced()
    assert first["url"] == FFMPEG_URL and "fallback_urls" not in first
    # The backup goes first: setup.py asks a fallback only after an error, not after a web page answered 200.
    assert second == third == {**first, "url": FFMPEG_BACKUP, "fallback_urls": [FFMPEG_URL]}
    assert (tmp_path / "synced").read_text(encoding="utf-8").endswith("}\n\n")  # the written file ends its line
    assert len(restores(setup)) == 1
    assert setup.builds_in_checkout() == setup.builds.read_text(encoding="utf-8")


def test_setup_leaves_builds_json_alone_when_the_first_sync_works(tmp_path: Path) -> None:
    # uv rebuilds the package when the file's time changes, which would download ffmpeg again on every run.
    setup = Setup(tmp_path)
    assert setup.run().returncode == 0
    path = setup.home / "OSWorld-V2/packages/osworld-ffmpeg/builds.json"
    os.utime(path, (1, 1))
    done = setup.run()
    assert done.returncode == 0, done.stdout + done.stderr
    assert path.stat().st_mtime == 1 and not restores(setup)
    assert all(a["url"] == FFMPEG_URL and "fallback_urls" not in a for a in setup.synced())


OTHER_ARCHIVES = pytest.mark.parametrize(("sha256", "artifacts"), [("c" * 64, 1), (FFMPEG_SHA256, 2)])


@OTHER_ARCHIVES
def test_setup_warns_and_retries_as_usual_when_the_ffmpeg_backup_does_not_fit(
        tmp_path: Path, sha256: str, artifacts: int) -> None:
    setup = Setup(tmp_path)
    setup.set_builds(sha256, artifacts)
    (tmp_path / "sync_failures").write_text("2", encoding="utf-8")
    done = setup.run()
    assert done.returncode == 0, done.stdout + done.stderr
    warnings = [line for line in done.stdout.splitlines() if line.startswith("::warning::")]
    assert len(warnings) == 1 and "backup address" in warnings[0]
    first, second, third = setup.synced()
    assert first == second == third and first["url"] == FFMPEG_URL and not restores(setup)
    assert setup.builds_in_checkout() == setup.builds.read_text(encoding="utf-8")


@OTHER_ARCHIVES
def test_setup_switch_stops_when_the_ffmpeg_backup_does_not_fit(tmp_path: Path, sha256: str, artifacts: int) -> None:
    setup = Setup(tmp_path)
    setup.set_builds(sha256, artifacts)
    done = setup.run(OSW2_PYTHON_ONLY="1", OSW2_FFMPEG_BACKUP="1")
    assert done.returncode != 0 and "backup address" in done.stderr, done.stdout + done.stderr
    assert not (tmp_path / "synced").exists()


def test_setup_switch_uses_the_ffmpeg_backup_from_the_first_sync(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    done = setup.run(OSW2_PYTHON_ONLY="1", OSW2_FFMPEG_BACKUP="1")
    assert done.returncode == 0, done.stdout + done.stderr
    (artifact,) = setup.synced()
    assert artifact["url"] == FFMPEG_BACKUP and artifact["sha256"] == FFMPEG_SHA256
    assert not artifact.get("fallback_urls")
    assert len(restores(setup)) == 1
    assert setup.builds_in_checkout() == setup.builds.read_text(encoding="utf-8")


def test_setup_python_only_needs_no_kvm_and_downloads_nothing(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    done = setup.run(OSW2_PYTHON_ONLY="1", OSW2_KVM=str(tmp_path / "no-kvm"))
    assert done.returncode == 0 and "Operon are installed and load:" in done.stdout, done.stdout + done.stderr
    assert not setup.calls("curl") and not setup.data.exists()
    assert any("operon-venv" in c for c in setup.calls("uv"))
    assert any(c.startswith("python -c import operon.cli") for c in setup.calls("python"))


def test_the_setup_scripts_operon_load_line_imports_in_this_checkout(tmp_path: Path) -> None:
    """The fake python above runs nothing, so run the script's real line: with no key, from an empty folder."""
    (line,) = re.findall(r'-c "(import operon\.cli[^"]*)"', SETUP_SCRIPT.read_text(encoding="utf-8"))
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env["PYTHONPATH"] = str(SETUP_SCRIPT.parents[2] / "src")
    done = subprocess.run([sys.executable, "-B", "-c", line], env=env, cwd=tmp_path, capture_output=True, text=True,
                          timeout=120, check=False)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(("pin", "value", "message"), [
    ("IMAGE_SHA256", "0" * 64, "does not match its checksum"),
    ("IMAGE_BYTES", "7", "did not reach 7 bytes"),
    ("MIN_FREE_GB", "999999999", "GB is free"),
    ("CODE_COMMIT", "main", "not a full commit"),
    ("IMAGE_FILE", "../x.qcow2", "not a plain file name"),
    ("IMAGE_URL", "https://example.com/x.zip", "not the OSWorld dataset"),
])
def test_setup_stops_with_a_plain_message(tmp_path: Path, pin: str, value: str, message: str) -> None:
    setup = Setup(tmp_path)
    setup.pins[pin] = value
    done = setup.run()
    assert done.returncode != 0 and message in done.stderr, done.stdout + done.stderr
    assert not (setup.data / "image.qcow2").exists() and not (setup.data / "image.qcow2.ok").exists()
    if pin == "MIN_FREE_GB":
        assert not setup.calls("curl")  # before the download


def test_setup_checks_the_free_space_when_the_image_is_already_there(tmp_path: Path) -> None:
    setup = Setup(tmp_path)
    assert setup.run().returncode == 0
    setup.pins["MIN_RUN_FREE_GB"] = "999999999"
    setup.log.unlink()
    done = setup.run()
    assert done.returncode != 0 and "GB is free for the task files" in done.stderr, done.stdout + done.stderr
    assert "already here" in done.stdout and not setup.calls("curl")


@pytest.mark.parametrize(("free_gb", "ok"), [(25, True), (15, False)])
def test_setup_asks_only_for_the_disk_space_a_run_needs(tmp_path: Path, free_gb: int, ok: bool) -> None:
    """KAN-668: with the Windows image on the VM about 30 GB is free, and a 30 GB limit left almost nothing to spare."""
    setup = Setup(tmp_path)
    setup.pins["MIN_RUN_FREE_GB"] = str(runner.MIN_RUN_FREE_GB)
    df = tmp_path / "bin" / "df"
    df.write_text(f"#!/bin/sh\nprintf 'Avail\\n{free_gb}000000000\\n'\n", encoding="utf-8")
    df.chmod(0o755)
    done = setup.run()
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    assert ("GB is free for the task files" in done.stderr) is not ok


def test_the_run_needs_room_for_the_assets_and_a_task_machine() -> None:
    assert runner.MIN_RUN_FREE_GB * 1_000_000_000 >= runner.ASSET_LIMIT_BYTES + 10_000_000_000
    assert runner.ASSET_LIMIT_BYTES > 4_920_057_674  # all files at ASSETS_COMMIT (read 2026-12-31)
    assert f"MIN_RUN_FREE_GB={runner.MIN_RUN_FREE_GB}" in runner.pins()


@posix
def test_a_run_with_no_results_fails_and_says_so(world: World, capfd: pytest.CaptureFixture[str],
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "run_child", lambda *_: 0)  # a child that ends well and wrote nothing
    assert world.run() == 1
    out = world.said(capfd)
    assert "::error::The run gave no results, so it has no score." in out and "Every task broke down" not in out
    assert world.report()[0]["results"] == []


@posix
def test_kan_510_the_old_model_name_runs_as_3_6_flash(world: World, capfd: pytest.CaptureFixture[str]) -> None:
    assert world.run("--gemini-model", "gemini-3.5-flash", "--only", "001") == 0
    operon_env = json.loads((world.fake / "operon_env").read_text())
    assert operon_env["OPERON_DESKTOP_MODEL"] == operon_env["GEMINI_MODEL"] == "gemini-3.6-flash"
    assert world.report()[0]["label"].startswith("Gemini 3.6 Flash · ")


@posix
@pytest.mark.parametrize(("cause", "code"), [("api_error", 1), ("wrong_result", 0)])
def test_kan_515_a_run_in_which_every_task_broke_down_fails(world: World, capfd: pytest.CaptureFixture[str],
                                                          monkeypatch: pytest.MonkeyPatch, cause: str,
                                                          code: int) -> None:
    def child(job: dict[str, Any], private: Path, numbers: list[str], *_: Any) -> int:
        rows = [{"id": n, "status": "failed", "score": 0.0, "failure_cause": cause} for n in numbers]
        (private / "raw").mkdir(exist_ok=True)
        (private / "raw" / f"{runner.SPEC.prog}-1.json").write_text(
            json.dumps({"results": rows, "complete": True}), encoding="utf-8")
        return 0

    monkeypatch.setattr(runner, "run_child", child)
    assert world.run() == code
    assert ("::error::Every task broke down" in world.said(capfd)) is (code == 1)
    assert len(world.report()[0]["results"]) == 2


@posix
def test_kan_515_an_operon_that_crashed_at_start_gives_no_score_in_fixed_words(
        world: World, capfd: pytest.CaptureFixture[str]) -> None:
    world.mode(cost=0.0, crash=True)
    assert world.run() == 1
    assert "::error::Every task broke down" in world.said(capfd)
    rows = world.report()[0]["results"]
    assert [(r["status"], r["error"], r["error_type"]) for r in rows] == [("error", "operon error", "RuntimeError")] * 2


@posix
def test_kan_515_a_task_stopped_at_its_cost_cap_is_not_broken(world: World,
                                                              capfd: pytest.CaptureFixture[str]) -> None:
    world.mode(cost=2.5, hang=True, status="running")
    assert world.run("--limit", "1") == 0
    world.said(capfd)
    assert world.report()[0]["results"][0]["status"] == "cost_capped"
    all_gone(world)


@posix
@pytest.mark.parametrize(("state", "cause", "code"), [
    ({"failure_cause": "perception_failed", "failure_detail": f"TargetClosedError: {MARKER}"}, "run_crashed", 1),
    ({"failure_cause": "api_error", "failure_detail": f"candidate parts were missing {MARKER}"},
     "perception_failed", 0),
])
def test_kan_515_the_public_row_is_judged_as_the_full_row_is(world: World, capfd: pytest.CaptureFixture[str],
                                                             state: dict, cause: str, code: int) -> None:
    world.mode(cost=0.1, status="failed", state=state)
    world.behave(t001={"score": "0"}, t002={"score": "0"})
    assert world.run() == code
    assert ("::error::Every task broke down" in world.said(capfd)) is (code == 1)
    rows = world.report()[0]["results"]
    assert [r["failure_cause"] for r in rows] == [cause] * 2 and MARKER not in json.dumps(rows)
    assert [runner.public_row(r, ["001", "002"]) for r in rows] == rows


# --- scripts/osworld-vm/setup.sh and the OpenCV pin in setup-v2.sh (KAN-515) ---------------------------------------


FIRST_SETUP_SCRIPT = SETUP_SCRIPT.with_name("setup.sh")


class FirstSetup(Setup):
    """setup.sh with the same fake tools, plus a fake python3 that makes OSWorld's venv."""

    def __init__(self, tmp: Path) -> None:
        super().__init__(tmp)
        bin_dir, log = tmp / "bin", f'echo "$(basename "$0") $*" >> "{self.log}"\n'
        (bin_dir / "python3").write_text("#!/bin/sh\n" + log + f'''if [ "$2" = venv ]; then
  mkdir -p "$3/bin"; cp "{tmp}/python" "$3/bin/python"; cp "{tmp}/python" "$3/bin/pip"; cp "{bin_dir}/uv" "$3/bin/uv"
fi
''', encoding="utf-8")
        (bin_dir / "python3").chmod(0o755)
        (bin_dir / "git").write_text("#!/bin/sh\n" + log + '''if [ "$1" = clone ]; then
  for dir in "$@"; do :; done; mkdir -p "$dir/.git"; : > "$dir/requirements.txt"
fi
echo abc1234
''', encoding="utf-8")
        (bin_dir / "docker").unlink()

    def run(self, **extra: str) -> subprocess.CompletedProcess[str]:
        (self.tmp / "scratch").mkdir(exist_ok=True)
        env = {"PATH": self.path, "HOME": str(self.home), "TMPDIR": str(self.tmp / "scratch"), **extra}
        return subprocess.run([str(shutil.which("bash")), str(FIRST_SETUP_SCRIPT), str(self.tmp / "repo")], env=env,
                              capture_output=True, text=True, timeout=60, check=False)


def test_kan_515_first_setup_loads_the_desktop_code_and_operon_once(tmp_path: Path) -> None:
    setup = FirstSetup(tmp_path)
    done = setup.run(OSW_PYTHON_ONLY="1")  # no docker and no /dev/kvm here
    assert done.returncode == 0, done.stdout + done.stderr
    load, operon = setup.calls("python")
    assert load.startswith("python -B -c import desktop_env.desktop_env, desktop_env.providers.docker.manager, "
                           "desktop_env.providers.docker.provider")
    assert operon.startswith("python -B -c import operon.cli, operon.api.frontdoor, ")
    assert not (setup.home / "osworld-data").exists()
    assert sorted(p.name for p in (setup.home / "OSWorld").iterdir()) == [".git", "requirements.txt"]


@pytest.mark.parametrize(("broken", "message"), [
    ("import desktop_env", "desktop code does not load"),
    ("import operon.cli", "Operon does not load"),
])
def test_kan_515_first_setup_stops_when_the_code_does_not_load(tmp_path: Path, broken: str, message: str) -> None:
    setup = FirstSetup(tmp_path)
    (tmp_path / "import_fails").write_text(broken, encoding="utf-8")
    done = setup.run(OSW_PYTHON_ONLY="1")
    assert done.returncode != 0 and "::error::" in done.stderr and message in done.stderr, done.stdout + done.stderr
    assert not list((tmp_path / "scratch").iterdir())  # the folder the load ran in is removed


def test_kan_515_first_setup_still_needs_docker_on_the_vm(tmp_path: Path) -> None:
    setup = FirstSetup(tmp_path)
    setup.path = str(tmp_path / "bin")  # no docker anywhere on it
    done = setup.run()
    assert done.returncode != 0 and "Docker is missing" in done.stderr, done.stdout + done.stderr


def test_kan_515_both_setup_scripts_load_the_same_operon_modules() -> None:
    lines = [re.findall(r'-c "(import operon\.cli[^"]*)"', p.read_text(encoding="utf-8"))
             for p in (SETUP_SCRIPT, FIRST_SETUP_SCRIPT)]
    assert len(lines[0]) == 1 and lines[0] == lines[1]


@pytest.mark.parametrize("locked", ["4.9.0.80", ""])
def test_kan_515_setup_stops_when_the_locks_opencv_is_another_version(tmp_path: Path, locked: str) -> None:
    setup = Setup(tmp_path)
    (tmp_path / "locked_opencv").write_text(locked, encoding="utf-8")
    done = setup.run()
    assert done.returncode != 0 and "update OPENCV_VERSION and OPENCV_SHA256" in done.stderr, done.stdout + done.stderr
    assert not [c for c in setup.calls("uv") if " sync " in c or " pip " in c]


@posix
def test_kan_535_a_demo_that_times_out_counts_no_lost_call(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """The demo replays a recording: no model call is made, so none can be lost."""
    fake_docker(world.tmp, monkeypatch)
    for name in (*runner.MODEL_KEYS, "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    stub = world.tmp / "replay_python"
    stub.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n", encoding="utf-8")
    stub.chmod(0o755)
    assert runner.main(["--demo", "--osworld-repo", str(world.repo), "--vm-image", str(world.tmp / "vm.qcow2"),
                        "--out", str(world.tmp / "out"), "--work-dir", str(world.tmp / "work"), "--settle-s", "0",
                        "--task-timeout", "3", "--operon-python", str(stub)]) == 1
    report = world.report()[0]
    [row] = report["results"]
    assert row["status"] == "timed_out" or row["failure_cause"] == "timeout" or "time limit" in str(row.get("error"))
    assert "lost_calls" not in row and "lost_calls" not in report["summary"]


@posix
def test_kan_685_a_last_report_that_cannot_be_saved_prints_its_rows_and_clears_the_private_folder(
        world: World, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    assert world.fetch() == 0
    real = Path.write_text

    def full_disk(self, text, *args, **kwargs):
        if self.name.startswith(".osworld_v2-") and '"finished_at": "' in text:
            real(self, text[: len(text) // 2], *args, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", full_disk)
    assert world.run_fetched() == 1
    out = world.said(capfd)
    lines = out.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("::error::the report could not be saved"))
    kept = json.loads(lines[at + 1])
    assert [r["cost_usd"] for r in kept["results"]] == [0.5, 0.5] and kept["summary"]["cost_usd"] == 1.0
    assert "stopped: OSError (stage report)" in out
    assert not list((world.tmp / "out").glob(".*.tmp"))
