"""evals/sanity_app.py and the app arm of evals/sanity.py (KAN-605): a browser task runs through the app, and what
the app does wrong is the app's fault. Offline: a stand-in page and driver, no server, browser or desktop."""

from __future__ import annotations

import errno
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from playwright.sync_api import Error as PlaywrightError

from evals import sanity as s
from evals import sanity_app as a
from evals import sanity_free as f
from evals import sanity_tasks as t

RUN_ID = "abcdef12-0000-0000-0000-000000000001"


class FakeElement:
    def __init__(self, page: FakePage, css: str) -> None:
        self.page, self.css = page, css

    @property
    def first(self) -> FakeElement:
        return self

    def count(self) -> int:
        return 1

    def all(self) -> list[FakeElement]:
        return []

    def is_visible(self) -> bool:
        if self.css == "#live-img":
            return self.page.draws
        if self.css == "#stop-run":
            return self.page.status == "running"
        return True

    def inner_text(self) -> str:
        if self.css == "#status-pill":
            return self.page.pill or a.ENDINGS.get(self.page.status, "Working")
        return "Show 2 steps" if self.css == "#steps-fold" and self.page.counts else ""

    def evaluate(self, _script: str) -> int:
        return self.page.shown_bytes

    def click(self, timeout: float | None = None) -> None:
        if self.css == "#send":
            self.page.save("waiting_for_user" if self.page.waits else "running")
        if self.css == a.SELECTORS["confirm"][0]:
            self.page.confirms += 1
            self.page.waits -= 1
            self.page.save("waiting_for_user" if self.page.waits else "running")
        if self.css == "#stop-run":
            self.page.asked = True
        if self.css == "#stop-yes":
            if self.page.ends_first:  # the run ends between the two presses, and the buttons go with it
                assert timeout == a.STOP_ASK_MS, "the second press does not wait the page's whole timeout"
                self.page.save("succeeded")
                raise PlaywrightError("no such button")
            assert self.page.asked, "the page asks before it stops: Stop was not pressed"
            self.page.save("cancelled")

    def fill(self, value: str) -> None:
        self.page.typed[self.css] = value

    def check(self) -> None:
        pass

    def select_option(self, value: str) -> None:
        self.page.typed[self.css] = value

    def wait_for(self) -> None:
        pass


class FakePage:
    """The app's page as the driver sees it. ``frame`` 0: the live picture never appears."""

    def __init__(self, job: dict, *, frame: int = 100, shown: int | None = None, counts: bool = True,
                 pill: str = "", ends_after: int = 3, waits: int = 0,
                 ends_first: bool = False) -> None:
        self.job, self.frame, self.counts, self.pill, self.ends_after = job, frame, counts, pill, ends_after
        self.draws = True
        self.ends_first = ends_first
        self.confirms = 0
        self.shown_bytes = frame if shown is None else shown
        self.typed: dict[str, str] = {}
        self.handlers: dict = {}
        self.status, self.ticks, self.asked = "", 0, False
        self.waits = waits
        self.url = f"http://127.0.0.1:1/app/runs/{RUN_ID}"

    def save(self, status: str) -> None:
        self.status = status
        folder = Path(self.job["runs_root"]) / RUN_ID
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "state.json").write_text(json.dumps(
            {"status": status, "step_count": 2, "max_steps": int(self.typed["#set-max"]),
             "permission_mode": self.typed["#mode-select"]}), encoding="utf-8")

    def on(self, event: str, handler) -> None:
        self.handlers[event] = handler

    def goto(self, url: str) -> None:
        pass

    def locator(self, css: str) -> FakeElement:
        return FakeElement(self, css)

    def wait_for_url(self, *args, **kwargs) -> None:
        pass

    def wait_for_timeout(self, ms: int) -> None:
        if not self.ticks and self.frame:
            socket_ = type("Socket", (), {"url": "ws://x/ws/stream", "on": lambda _, e, h: h(b"x" * self.frame)})()
            self.handlers["websocket"](socket_)
        self.ticks += 1
        if self.ticks == self.ends_after and self.status == "running":
            self.save("succeeded")
        time.sleep(0.01)


def watched(tmp_path: Path, timeout_s: float = 30, **page) -> tuple[dict, FakePage]:
    job = {"runs_root": str(tmp_path), "max_steps": 15, "timeout_s": timeout_s, "instruction": "do it"}
    seen: dict = {"timed_out": False, "frames": 0, "steps_while_working": False, "picture_while_working": False,
                  "steps_at_end": False, "start_problem": None, "ending_problem": None, "saved_steps": 0}
    fake = FakePage(job, **page)
    a.follow(fake, "http://127.0.0.1:1", "not-shown", job, seen)
    return seen, fake


@pytest.fixture(autouse=True)
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(a, "ENDING_WAIT_S", 0.2)


def test_a_working_app_passes_every_check_and_is_driven_as_a_person_would(tmp_path: Path) -> None:
    seen, page = watched(tmp_path)
    assert {name: c["ok"] for name, c in a.judge(seen).items()} == dict.fromkeys(a.CHECKS, True)
    assert page.typed["#set-max"] == "15" and page.typed["#mode-select"] == "auto"
    assert page.typed["#task-input"] == "do it" and page.typed["#connect-key"] == "not-shown"


@pytest.mark.parametrize(("page", "check", "why"), [
    ({"frame": 0}, "live_picture", "no live picture frame"),
    ({"shown": 7}, "live_picture", "none was shown"),  # only a step's saved screenshot is on screen
    ({"counts": False}, "progress", "no step while the run was working"),
    ({"pill": "Working"}, "ending", 'saved as succeeded but the page said "Working"'),
])
def test_what_the_app_does_wrong_is_recorded_with_its_reason(tmp_path: Path, page: dict, check: str, why: str) -> None:
    seen, _ = watched(tmp_path, **page)
    checks = a.judge(seen)
    assert [name for name, c in checks.items() if c["ok"] is False] == [check]
    assert why in checks[check]["why"]
    assert s.classify({"status": "failed", "run_status": "succeeded", "run_id": "x", "app_checks": checks}) == "app"


def test_at_the_time_limit_the_driver_presses_stop_in_the_page(tmp_path: Path) -> None:
    seen, page = watched(tmp_path, timeout_s=0.05, ends_after=10_000)
    assert seen["timed_out"] and page.status == "cancelled"
    assert a.judge(seen)["ending"]["ok"]


def test_a_run_that_ends_between_stop_and_stop_task_is_not_a_missing_button(tmp_path: Path) -> None:
    seen, _ = watched(tmp_path, timeout_s=0.05, ends_after=10_000, ends_first=True)
    assert seen["timed_out"] and a.judge(seen)["ending"]["ok"], a.judge(seen)["ending"]


@pytest.mark.parametrize(("setting", "kind", "waits", "confirms"), [
    ("on", "needs_you", 1, 1),
    ("on", "needs_you", 3, 3),
    ("on", "needs_you", 99, a.MAX_AUTO_CONFIRMS),
    ("off", "needs_you", 1, 0),
    ("on", "approval", 1, 0),  # a gate is never answered for the person
    ("on", "question", 1, 0),  # nor is a question
])
def test_the_models_own_confirmation_is_answered_as_operon_run_does(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str, kind: str, waits: int, confirms: int) -> None:
    monkeypatch.setenv("OPERON_AUTO_CONFIRM", setting)
    asked: list[int] = []

    def waiting_of(base: str, key: str, run_id: str) -> dict:
        asked.append(1)
        return {"kind": kind, "reason": "Places the order.", "question": str(len(asked))}

    monkeypatch.setattr(a, "waiting_of", waiting_of)
    seen, page = watched(tmp_path, waits=waits)
    assert page.confirms == confirms and not seen["timed_out"]
    assert page.status == ("succeeded" if confirms == waits else "waiting_for_user")
    assert a.judge(seen)["ending"]["ok"]


def test_the_app_confirms_at_most_as_often_as_operon_run() -> None:
    from operon.cli import _MAX_AUTO_CONFIRMS

    assert a.MAX_AUTO_CONFIRMS == _MAX_AUTO_CONFIRMS


def test_the_free_check_asks_for_a_confirmation_through_the_real_app() -> None:
    case = next(c for c in f.CASES if c.task_id == "button" and c.right)
    asks = [p for p in case.script if "safety_decision" in p.get("functionCall", {}).get("args", {})]
    assert [p["functionCall"]["args"]["safety_decision"]["decision"] for p in asks] == ["require_confirmation"]


def test_a_task_that_never_starts_is_the_apps(tmp_path: Path) -> None:
    checks = a.judge({"start_problem": "Could not start the task."})
    assert checks["starts"] == {"ok": False, "why": "Could not start the task."}
    assert {checks[name]["ok"] for name in a.CHECKS[1:]} == {None}
    assert a.failed_checks({"app_checks": checks}) == ["starts: Could not start the task."]


def test_a_passed_task_in_a_broken_app_does_not_read_as_passed(tmp_path: Path, capsys) -> None:
    folder = tmp_path / "gemini"
    folder.mkdir()
    checks = a.judge({"saved_steps": 4, "steps_while_working": True, "frames": 0, "ending_problem": None})
    row = {"id": "button", "passed": True, "status": "passed", "run_status": "succeeded", "run_id": RUN_ID,
           "cost_usd": 0.01, "seconds": 9, "through": "app", "app_checks": checks}
    (folder / "sanity-1.json").write_text(json.dumps({"model": "", "results": [row]}), encoding="utf-8")
    assert s.main(["table", str(tmp_path), "--models", "gemini", "--level", "easy", "--through", "app"]) == 1
    out = capsys.readouterr().out
    assert "| button | web | easy | APP FAIL (task passed) $0.010 9s |" in out
    assert "- gemini button: the app's fault: live_picture: no live picture frame" in out
    assert "gemini passed 0 of 2 easy tasks." in out and "looks like the model" not in out


def fake_driver(done: int = 0, **result):
    jobs: list[tuple[dict, dict]] = []

    def drive(python: str, job: dict, *, env: dict, timeout_s: float):
        jobs.append((job, env))
        if result:
            run_dir = Path(env["OPERON_RUNS_ROOT"]) / RUN_ID / "step_1"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "computer_use_usage.json").write_text('{"estimated_cost_usd": 0.02}', encoding="utf-8")
            status = "cancelled" if result.get("timed_out") else "succeeded"
            (run_dir.parent / "state.json").write_text(json.dumps({"status": status}), encoding="utf-8")
        return subprocess.CompletedProcess(["driver"], done, f"Run {RUN_ID} started\n", ""), dict(result)

    return drive, jobs


def run_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drive, *extra: str) -> dict:
    monkeypatch.setattr(a, "drive_task", drive)

    def no_vm(repo: Path):
        raise AssertionError("a browser task started the desktop VM")

    def only_the_model_id(cmd, **kwargs):
        assert "-c" in cmd
        return subprocess.CompletedProcess(cmd, 0, "gemini-3.5-flash-lite\n", "")

    s.main(["run", "--only", "button", "--out", str(tmp_path / "out"), "--total-cost-usd", "1", *extra],
           env_factory=no_vm, run=only_the_model_id)
    return json.loads(next((tmp_path / "out" / "gemini").glob("sanity-*.json")).read_text(encoding="utf-8"))


def test_a_browser_task_runs_through_the_app_with_no_vm_and_the_benchmark_settings(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive, jobs = fake_driver(run_id=RUN_ID, timed_out=False, app_checks={"starts": {"ok": True, "why": ""}})
    report = run_app(tmp_path, monkeypatch, drive)  # no --osworld-repo is needed
    row = report["results"][0]
    assert (row["through"], row["run_id"], row["cost_usd"], row["passed"]) == ("app", RUN_ID, 0.02, False)
    assert row["app_checks"] == {"starts": {"ok": True, "why": ""}} and row["timing"] and "lost_calls" not in row
    job, env = jobs[0]
    assert job["instruction"].startswith("Open http://127.0.0.1:") and "/button in the browser." in job["instruction"]
    assert job["max_steps"] == 15 and job["timeout_s"] == 420.0
    assert job["video"] == str((tmp_path / "out" / "gemini" / "videos" / "button-app.webm").resolve())
    assert env["OPERON_ENVIRONMENT"] == "live" and env["BROWSER_HEADLESS"] == "true"
    assert env["OPERON_TOOLS"] == "off" and env["OPERON_AUTO_CONFIRM"] == "on"
    assert env["OPERON_BROWSER_MODEL"] == s.operon_env("http://x", None, "")["OPERON_DESKTOP_MODEL"]


def test_a_time_limit_in_the_app_counts_as_cut_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    drive, _ = fake_driver(run_id=RUN_ID, timed_out=True, app_checks={})
    row = run_app(tmp_path, monkeypatch, drive)["results"][0]
    assert row["status"] == "timed_out" and s.cut_off(row)


def test_a_driver_that_dies_is_the_setups_fault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for done, why in ((0, "app driver broke off"), (1, "exited 1 before the run ended")):
        drive, _ = fake_driver(done=done)
        row = run_app(tmp_path / str(done), monkeypatch, drive)["results"][0]
        assert row["status"] == "error" and why in row["error"] and s.classify(row) == "setup"


def test_the_setup_guard_holds_for_app_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(s, "check", lambda *args, **kwargs: True)
    env = s.AppEnv("button", work=tmp_path, video=tmp_path / "v", python="py", runs_root=str(tmp_path), max_steps=1)
    try:
        with pytest.raises(RuntimeError, match="already passes"):
            env.reset({"id": "button"})
    finally:
        env.close()


def test_the_browser_tasks_have_no_vm_variant() -> None:
    assert tuple(t.APP_PAGES) == ("button", "scroll", "form", "contact", "shop")
    assert not set(t.APP_PAGES) & set(t.WEB_PAGES)
    for task_id in t.APP_PAGES:
        with pytest.raises(ValueError, match="through the app"):
            t.osworld_config(task_id, "violin")
    assert [x["id"] for x in s.chosen("easy", "app")] == ["button", "scroll"]
    assert len(s.chosen(through="desktop")) == 10


def test_a_driver_that_overruns_is_killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(a, "EXTRA_S", 0)
    job = {"work": str(tmp_path / "work")}
    started = time.monotonic()
    done, result = a.drive_task("unused", job, env=dict(PATH=""), timeout_s=1,
                                command=[sys.executable, "-c", "import time; time.sleep(60)"])
    assert result == {} and done.returncode != 0 and time.monotonic() - started < 30
    assert "key" not in (tmp_path / "work" / "job.json").read_text(encoding="utf-8").lower()


@pytest.mark.skipif(sys.platform == "win32", reason="process groups")
def test_a_driver_whose_parent_was_killed_ends_too() -> None:
    child = "import time; from evals import sanity_app as a; a.die_with_parent(0.1); print('up', flush=True); time.sleep(60)"
    parent = ("import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', sys.argv[1]], "
              "stdout=subprocess.PIPE, start_new_session=True); p.stdout.readline()")
    started = time.monotonic()
    # The child holds the pipe, so this returns only once it is gone too.
    subprocess.run([sys.executable, "-c", parent, child], capture_output=True, timeout=40, check=True,
                   cwd=Path(__file__).resolve().parents[2])
    assert time.monotonic() - started < 30


def test_the_server_reads_no_checkout_env_file_and_no_key_stays_in_its_log(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr(a, "port_in_use", lambda port: False)
    monkeypatch.setattr(a, "SERVER_START_S", 20)
    job = {"work": str(tmp_path), "runs_root": str(tmp_path), "video": str(tmp_path / "v.webm")}
    says_key = [sys.executable, "-c", "import os; print(os.environ['GEMINI_API_KEY'], os.environ['API_KEYS'])"]
    with pytest.raises(RuntimeError, match="exited 0 before it answered"):
        a.drive(job, server_command=says_key)
    assert (tmp_path / ".env").read_text(encoding="utf-8") == ""
    assert (tmp_path / "serve.log").read_text(encoding="utf-8").strip() == "[key] [key]"
    assert "fake-test-key" not in capsys.readouterr().out


def test_the_server_takes_the_benchmarks_fresh_look_mode(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_FRESH_LOOK", "on")
    monkeypatch.setattr(a, "port_in_use", lambda port: False)
    monkeypatch.setattr(a, "SERVER_START_S", 20)
    job = {"work": str(tmp_path), "runs_root": str(tmp_path), "video": str(tmp_path / "v.webm")}
    says_mode = [sys.executable, "-c", "import os; print(os.environ['OPERON_FRESH_LOOK'])"]
    with pytest.raises(RuntimeError, match="exited 0 before it answered"):
        a.drive(job, server_command=says_mode)
    assert (tmp_path / "serve.log").read_text(encoding="utf-8").strip() == "watch"


def test_the_apps_port_is_held_while_a_vm_boots(monkeypatch: pytest.MonkeyPatch) -> None:
    port = a.free_port()
    monkeypatch.setattr(a, "CDP_PORT", port)
    held: list[bool] = []

    class Desktop:
        def reset(self, task_config: dict) -> str:
            held.append(a.port_in_use(port))
            return "screen"

    def boot() -> Desktop:
        held.append(a.port_in_use(port))
        return Desktop()

    desktop = s.LazyDesktop(boot)
    desktop.close()  # nothing was booted
    assert held == [] and desktop.reset({}) == "screen" and held == [True, True]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))  # released after


def test_the_free_check_wants_the_app_checks_and_fills_in_the_page(tmp_path: Path) -> None:
    case = next(c for c in f.CASES if c.task_id == "button" and c.right)
    good = {"status": "passed", "through": "app", "app_checks": {"starts": {"ok": True, "why": ""}}}
    f.check_case(case, good)
    for bad in ({**good, "app_checks": {}}, {**good, "app_checks": {"starts": {"ok": False, "why": "x"}}}):
        with pytest.raises(f.NotAsExpected):
            f.check_case(case, bad)
    part = next(p for p in case.script if p.get("functionCall", {}).get("name") == "navigate")
    filled = f.fill_page(part, '{"text": "Open http://127.0.0.1:4567/button in the browser."}')
    assert filled["functionCall"]["args"]["url"] == "http://127.0.0.1:4567/button"


KEY = "fake-test-key"


def failing_writes(monkeypatch: pytest.MonkeyPatch, *ways: str, name: str = "") -> None:
    """A full disk for cleaning a file: the swap ("replace"), the copy beside it ("part") or the write over it
    ("in_place") leaves half behind and raises. ``name`` limits it to one file."""
    full = OSError(errno.ENOSPC, "No space left on device")
    real_replace, real_write, real_open = os.replace, Path.write_bytes, Path.open

    def replace(source, target):
        if name in str(target):
            raise full
        real_replace(source, target)

    def write_bytes(self, data):
        if name in self.name:
            real_write(self, data[: len(data) // 2])
            raise full
        return real_write(self, data)

    class Half:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def write(self, data):
            self.handle.write(data[: len(data) // 2])
            raise full

    def opened(self, mode="r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        return Half(handle) if mode == "r+b" and name in self.name else handle

    if "replace" in ways:
        monkeypatch.setattr(os, "replace", replace)
    if "part" in ways:
        monkeypatch.setattr(Path, "write_bytes", write_bytes)
    if "in_place" in ways:
        monkeypatch.setattr(Path, "open", opened)


LOG = f"start {KEY} and {KEY} end, and a long tail of other words"
CLEAN = "start [key] and [key] end, and a long tail of other words"


def keys_in(folder: Path) -> list[str]:
    return [p.name for p in folder.rglob("*") if p.is_file() and KEY.encode() in p.read_bytes()]


@pytest.mark.parametrize("ways", [("replace",), ("part",), ("replace", "in_place"), ("part", "in_place")])
def test_kan_685_no_key_is_left_on_disk_however_the_cleaning_of_a_file_fails(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ways: tuple[str, ...]) -> None:
    report = tmp_path / "sanity-1.json"
    report.write_text(LOG, encoding="utf-8")
    failing_writes(monkeypatch, *ways)
    if "in_place" in ways:
        with pytest.raises(OSError):
            a.write_clean(report, CLEAN.encode())
        assert list(tmp_path.iterdir()) == []
    else:
        a.write_clean(report, CLEAN.encode())
        assert list(tmp_path.iterdir()) == [report] and report.read_bytes() == CLEAN.encode()


def no_unlink(monkeypatch: pytest.MonkeyPatch) -> None:
    def unlink(self, missing_ok=False):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(Path, "unlink", unlink)


@pytest.mark.parametrize("ways", [(), ("part",), ("unlink",), ("unlink", "in_place")])
def test_kan_685_a_log_is_cleaned_or_gone_or_said_to_be_left(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, ways: tuple[str, ...]) -> None:
    log = tmp_path / "serve.log"
    log.write_text(LOG, encoding="utf-8")
    failing_writes(monkeypatch, *ways)
    if "unlink" in ways:
        no_unlink(monkeypatch)
    assert a.clean_log(log, [KEY]) == CLEAN
    monkeypatch.undo()
    out = capsys.readouterr().out
    if "in_place" in ways:  # nothing could be done with the file
        assert "::error::an uncleaned log is left" in out
        return
    assert keys_in(tmp_path) == [] and "::error::" not in out
    if "part" in ways:
        assert list(tmp_path.iterdir()) == [] and "could not be saved" in out
    else:
        assert log.read_bytes() == CLEAN.encode()


@pytest.mark.skipif(sys.platform == "win32", reason="an open file cannot be removed on Windows")
@pytest.mark.parametrize("ways", [(), ("part",)])
def test_kan_685_a_server_still_writing_adds_nothing_to_the_folder(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ways: tuple[str, ...]) -> None:
    log = tmp_path / "serve.log"
    log.write_text(LOG, encoding="utf-8")
    with log.open("ab", buffering=0) as server:
        failing_writes(monkeypatch, *ways)
        a.clean_log(log, [KEY])
        monkeypatch.undo()
        server.write(f"late {KEY}".encode())
    assert keys_in(tmp_path) == []


def test_kan_685_no_server_log_says_nothing_about_deleting(tmp_path: Path, capsys) -> None:
    assert a.clean_log(tmp_path / "serve.log", [KEY]) == ""
    assert capsys.readouterr().out == "" and list(tmp_path.iterdir()) == []


def test_kan_685_a_log_that_cannot_be_read_is_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    log = tmp_path / "serve.log"
    log.write_text(KEY, encoding="utf-8")

    def unreadable(self, *args, **kwargs):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(Path, "read_text", unreadable)
    assert a.clean_log(log, [KEY]) == "" and not log.exists()
    assert "::warning::" in capsys.readouterr().out


def test_kan_685_a_server_that_will_not_stop_still_has_its_log_cleaned(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setattr(a, "port_in_use", lambda port: False)
    monkeypatch.setattr(a, "SERVER_START_S", 20)
    real_stop = a.stop_server

    def stuck(server):
        real_stop(server)
        raise subprocess.TimeoutExpired("operon serve", 10)

    monkeypatch.setattr(a, "stop_server", stuck)
    job = {"work": str(tmp_path), "runs_root": str(tmp_path), "video": str(tmp_path / "v.webm")}
    with pytest.raises(subprocess.TimeoutExpired):
        a.drive(job, server_command=[sys.executable, "-c", "import os; print(os.environ['GEMINI_API_KEY'])"])
    assert (tmp_path / "serve.log").read_text(encoding="utf-8").strip() == "[key]"
    out = capsys.readouterr().out
    assert "=== operon serve ===" in out and KEY not in out


# The real ``main`` with a stand-in task, on a disk that fills when the result file is written.
UNSAVED_RESULT = """
import errno, pathlib, sys
from evals import sanity_app as a
real = pathlib.Path.write_text
def write(self, text, *args, **kwargs):
    if self.name == "result.json":
        real(self, text[: len(text) // 2], *args, **kwargs)
        raise OSError(errno.ENOSPC, "No space left on device")
    return real(self, text, *args, **kwargs)
pathlib.Path.write_text = write
a.drive = lambda job: {"run_id": "r1", "timed_out": False, "app_checks": {"starts": {"ok": True, "why": ""}}}
sys.exit(a.main([sys.argv[1]]))
"""


def test_kan_685_a_result_that_cannot_be_saved_reaches_the_caller_in_the_output(tmp_path: Path) -> None:
    job = {"work": str(tmp_path)}
    done, result = a.drive_task("unused", job, env=dict(os.environ), timeout_s=60,
                                command=[sys.executable, "-c", UNSAVED_RESULT, str(tmp_path / "job.json")])
    assert done.returncode == 0, done.stderr
    assert result["run_id"] == "r1" and result["app_checks"]["starts"]["ok"] is True
    assert json.dumps(result["app_checks"]) in done.stdout.splitlines()


@pytest.mark.parametrize("out", ["", "words", "sanity_app result: m [1]", "sanity_app result: m {",
                                 "sanity_app result: m {}\nmore", 'sanity_app result: {"run_id": "r1"}',
                                 'sanity_app result: other {"run_id": "r1"}'])
def test_kan_685_only_a_whole_last_result_line_with_the_mark_is_read(out: str) -> None:
    assert a.printed_result(out, "m") == {}


def test_kan_685_a_line_of_the_servers_log_is_not_the_drivers_result(tmp_path: Path) -> None:
    log_line = 'print("=== operon serve ===\\nsanity_app result: {\\"run_id\\": \\"fake\\"}"); raise SystemExit(1)'
    done, result = a.drive_task("unused", {"work": str(tmp_path)}, env=dict(os.environ), timeout_s=60,
                                command=[sys.executable, "-c", log_line])
    assert done.stdout.splitlines()[-1] == 'sanity_app result: {"run_id": "fake"}'
    assert result == {}


def test_kan_685_a_result_line_with_the_jobs_mark_is_read(tmp_path: Path) -> None:
    says = ("import json, sys; mark = json.load(open(sys.argv[1]))['result_mark']; "
            "print('sanity_app result: ' + mark + ' ' + json.dumps({'run_id': 'r1'}))")
    marks = []
    for _ in range(2):
        _, result = a.drive_task("unused", {"work": str(tmp_path)}, env=dict(os.environ), timeout_s=60,
                                 command=[sys.executable, "-c", says, str(tmp_path / "job.json")])
        assert result == {"run_id": "r1"}
        marks.append(json.loads((tmp_path / "job.json").read_text(encoding="utf-8"))["result_mark"])
    assert marks[0] != marks[1] and len(marks[0]) == 32
