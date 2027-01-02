"""KAN-504: the benchmark runners mask a whole error text before they cut it, so a stored secret across the cut leaves
no half behind. All offline: every run, site and desktop is made up."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from evals import bench_runner as br
from evals import (
    grounding,
    live_bench,
    mind2web,
    osworld,
    osworld_free,
    practice_desktop,
    replay,
    run_room_live,
    run_room_person,
    sanity,
    sanity_app,
    webarena,
    webgames,
)
from operon.core import secret_text, vault
from operon.core.settings import SECRET_VARIABLES

REPO = Path(__file__).resolve().parents[2]
VALUE = "zq7Xk9" + "pW3mTr8vLb2Nd5Hs1Jf6Gc4Ya0Ue"  # built from pieces so no scan reads it as a key
INSIDE = 12  # how much of the value falls on the kept side of a cut


@pytest.fixture(autouse=True)
def stored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("OPERON_SECRETS", raising=False)
    masker = secret_text.Masker()
    monkeypatch.setattr(secret_text, "default_masker", lambda: masker)
    vault.set_secret("bench", VALUE)


def _head(limit: int, prefix: str = "") -> str:
    """A message whose value straddles the ``limit`` cut of ``prefix + message``."""
    return "." * (limit - len(prefix) - INSIDE) + VALUE


def _tail(limit: int = 200) -> str:
    """A text whose value straddles the cut that keeps the last ``limit`` characters."""
    return VALUE + "." * (limit - INSIDE)


def _clean(text: str) -> None:
    assert not [VALUE[i : i + 6] for i in range(len(VALUE) - 5) if VALUE[i : i + 6] in text], text


def _raises(error: Exception) -> Callable[..., Any]:
    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise error

    return fail


def _done(stderr: str = "", code: int = 1, stdout: str = "") -> Callable[..., Any]:
    return lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, code, stdout, stderr)


M2W_TASK = {"task_id": "abc00000", "confirmed_task": "t", "website": "https://s.test/", "level": "easy"}


def test_mind2web_masks_a_task_error_before_the_cut(tmp_path: Path) -> None:
    run = _raises(RuntimeError(_head(300, "RuntimeError: ")))
    row = mind2web.run_one(M2W_TASK, max_steps=3, timeout_s=5, out=tmp_path, run=run)
    assert row["error"].startswith("RuntimeError: ..")
    _clean(row["error"])


def test_mind2web_masks_a_trajectory_error_before_the_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    error = OSError(_head(300, "trajectory: OSError: "))
    monkeypatch.setattr(mind2web, "write_trajectory", _raises(error))
    row = mind2web.run_one(M2W_TASK, max_steps=3, timeout_s=5, out=tmp_path, run=_done(code=0))
    assert row["error"].startswith("trajectory: OSError: ..") and len(row["error"]) <= 300
    _clean(row["error"])


def test_the_free_replay_masks_its_errors_before_the_cut(tmp_path: Path) -> None:
    run = _raises(RuntimeError(_head(300, "replay failed: RuntimeError: ")))
    message = osworld_free.play(tmp_path / "r.json", "http://x", "python", run)["message"]
    assert message.startswith("replay failed: RuntimeError: ..")
    _clean(message)
    message = osworld_free.play(tmp_path / "r.json", "http://x", "python", _done(_tail()))["message"]
    assert message.startswith("replay gave no result (exit 1): ")
    _clean(message)


def test_a_replay_attempt_masks_its_error_before_the_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recording = tmp_path / "osw_1.json"
    recording.write_text(json.dumps({"osworld": {"domain": "d", "id": "i"}}), encoding="utf-8")
    monkeypatch.setattr(osworld_free, "task_config", lambda repo, task: {})
    env = types.SimpleNamespace(reset=_raises(RuntimeError(_head(300, "RuntimeError: "))))
    row = osworld_free.replay_task(env, recording, "python", run=_done(), settle_s=0, repo=tmp_path)
    assert row["error"].startswith("RuntimeError: ..")
    _clean(row["error"])


def test_a_benchmark_task_masks_its_error_before_the_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(br, "wait_for_desktop", lambda url, *, min_bytes: True)
    env = types.SimpleNamespace(vm_ip="10.1.1.1", server_port=5000, evaluate=lambda: 1.0,
                                reset=_raises(RuntimeError(_head(300, "RuntimeError: "))))
    row = osworld.run_one(env, {"domain": "os", "id": "abc", "instruction": "x"}, {}, max_steps=5, timeout_s=9,
                          run=_done(code=0))
    assert row["error"].startswith("RuntimeError: ..")
    _clean(row["error"])


def test_a_setup_error_is_masked_before_the_cut(tmp_path: Path) -> None:
    spec = types.SimpleNamespace(prog="osworld", benchmark=osworld.SPEC.benchmark, title="t", hybrid=False,
                                 planning=False, exact_task=False, client_password="")
    args = types.SimpleNamespace(out=str(tmp_path), done_check="off", model="openai-computer-use", gemini_model="",
                                 max_cost_usd=0.0)
    br.run_suite(spec, args, [{"domain": "d", "id": "1"}], suite_size=1, model_id=None, env_factory=object,
                 run_task=_raises(RuntimeError(_head(300, "RuntimeError: "))))
    (path,) = tmp_path.glob("osworld-*.json")
    [row] = json.loads(path.read_text(encoding="utf-8"))["results"]
    assert row["error"].startswith("RuntimeError: ..")
    _clean(path.read_text(encoding="utf-8"))


async def test_grounding_masks_a_sample_error_before_the_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grounding, "_image_size", lambda image: (10, 10))
    sample = grounding.Sample(id="s1", set="screenspot_pro", image="s1.png", instruction="x", bbox=(0, 0, 1, 1),
                              data_type="text", source="x")
    result = await grounding.run_sample(sample, b"png", _raises(RuntimeError(_head(300, "RuntimeError: "))), tmp_path)
    assert result.detail.startswith("RuntimeError: ..")
    _clean(result.detail)


async def _live(task: Any, handler: Callable[[httpx.Request], httpx.Response], **kwargs: Any) -> live_bench.TaskResult:
    async def judge(task: Any, screenshot: str) -> live_bench.Verdict:
        return live_bench.Verdict(False, "no")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        return await live_bench.run_task(client, task, judge, timeout_s=5, approve_pauses=0, **kwargs)


async def test_the_live_bench_masks_an_api_error_before_the_cut() -> None:
    error = httpx.ConnectError(_head(300, "ConnectError: "))
    result = await _live(live_bench.TASKS[0], _raises(error))
    assert result.error.startswith("ConnectError: ..")
    _clean(result.error)


async def test_the_live_bench_masks_a_reset_error_before_the_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    task = next(t for t in live_bench.DESKTOP_TASKS if t.name in live_bench.desktop_state.CHECKS)
    monkeypatch.setattr(live_bench.desktop_state, "prepare",
                        _raises(live_bench.desktop_state.ProbeError(_head(300))))
    result = await _live(task, lambda request: httpx.Response(500), mode="desktop")
    assert result.error.startswith("..")
    _clean(result.error)


@pytest.mark.parametrize("reply", ["{}", "not json"])
def test_the_judge_reply_is_masked_before_the_cut(reply: str) -> None:
    text = reply.ljust(120 - INSIDE) + VALUE if reply == "not json" else '{"a": "' + _head(120, '{"a": "') + '"}'
    reason = live_bench.parse_verdict(text).reason
    assert "judge reply" in reason
    _clean(reason)


def _webarena_row(tmp_path: Path, run: Callable[..., Any]) -> dict[str, Any]:
    class Site(webarena.Site):
        def start(self) -> str | None:
            return None

        def remove(self) -> None:
            pass

    task = json.loads(webarena.TASKS_FILE.read_text(encoding="utf-8"))["tasks"][0]
    row = webarena.run_one(task, max_steps=2, timeout_s=8, out=tmp_path / "out", checker_python="unused", site=Site(),
                           run=run)
    return row


def _webarena_error(tmp_path: Path, message: str) -> str:
    return _webarena_row(tmp_path, _raises(RuntimeError(message)))["error"]


def _webgames_row(tmp_path: Path, run: Callable[..., Any]) -> dict[str, Any]:
    task = {"task_id": "p1", "id": "p1", "path": "p1", "title": "P", "description": "d", "tags": [],
            "difficulty": "easy", "variant": "base", "password": "w", "skill": "s"}
    return webgames.run_one(task, files={}, password="w", passwords=[], max_steps=2, timeout_s=8, out=tmp_path,
                            run=run)


def _webgames_error(tmp_path: Path, message: str) -> str:
    return _webgames_row(tmp_path, _raises(RuntimeError(message)))["error"]


@pytest.mark.parametrize("run_one", [_webarena_error, _webgames_error])
def test_a_web_benchmark_masks_a_task_error_before_the_cut(run_one: Callable[..., str], tmp_path: Path) -> None:
    error = run_one(tmp_path, _head(300, "RuntimeError: "))
    assert error.startswith("RuntimeError: ..")
    _clean(error)


@pytest.mark.parametrize("run_one", [_webarena_error, _webgames_error])
def test_a_web_benchmark_keeps_the_error_type_when_the_text_is_withheld(
        run_one: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vault, "get_secret", _raises(vault.SecretError("could not read secret")))
    assert run_one(tmp_path, VALUE) == "RuntimeError: " + secret_text.WITHHELD


def test_a_run_room_page_problem_is_masked_before_the_cut(tmp_path: Path) -> None:
    person = run_room_person.Person(None, "", "easy-1", None, tmp_path, None)
    person.problem(_head(200) + "\nsecond line " + run_room_person.PHRASE)
    [line] = person.problems
    assert line.startswith("..") and "second line" not in line
    _clean(line)


def test_a_run_room_refused_start_is_masked_before_the_cut(tmp_path: Path) -> None:
    refused = _head(200, "Operon did not start the task: ")
    person = types.SimpleNamespace(pressed_start=True, start_refused=refused, stopped=False, problems=[], missed="",
                                   moment={})
    row = run_room_live.judge("easy-1", "gemini", tmp_path, types.SimpleNamespace(), person, "")
    for text in (row["page_reason"], row["model_reason"]):
        assert text.startswith("Operon did not start the task: ..")
        _clean(text)


def _mind2web_exit(tmp_path: Path, stderr: str) -> str:
    return mind2web.run_one(M2W_TASK, max_steps=3, timeout_s=5, out=tmp_path, run=_done(stderr, code=2))["error"]


def _webarena_exit(tmp_path: Path, stderr: str) -> str:
    return _webarena_row(tmp_path, _done(stderr, code=2))["error"]


def _webgames_exit(tmp_path: Path, stderr: str) -> str:
    return _webgames_row(tmp_path, _done(stderr, code=2))["error"]


@pytest.mark.parametrize("run_one", [_mind2web_exit, _webarena_exit, _webgames_exit])
def test_a_web_benchmark_masks_the_exit_output_before_the_cut(run_one: Callable[..., str], tmp_path: Path) -> None:
    error = run_one(tmp_path, _tail(300))
    assert "....." in error
    _clean(error)


def test_webarena_hides_the_demo_login_before_the_cut(tmp_path: Path) -> None:
    demo = webarena.DEMO_PASSWORD
    error = _webarena_exit(tmp_path, demo + "." * (300 - 5))  # five of its characters fall on the kept side
    assert "....." in error and demo[-5:] not in error


def test_the_exit_output_hides_one_extra_header_value(monkeypatch: pytest.MonkeyPatch) -> None:
    value = "header-" + "Only0value"
    monkeypatch.setenv("OPERON_BROWSER_EXTRA_HEADERS", json.dumps({"X-Token": value}))
    assert mind2web.stderr_tail(f"sent {value} to the site") == "sent [secret] to the site"


def test_an_unreadable_stored_secret_withholds_the_exit_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vault, "get_secret", _raises(vault.SecretError("could not read secret")))
    tail = mind2web.stderr_tail(f"boom {VALUE}")
    assert tail.startswith("output withheld")
    _clean(tail)


def test_a_failing_hide_withholds_the_exit_output() -> None:
    assert mind2web.stderr_tail("boom", hide=_raises(KeyError("x"))) == "output withheld (KeyError)"


def test_the_grader_error_is_masked_before_the_cut(tmp_path: Path) -> None:
    with pytest.raises(mind2web.GraderError) as caught:
        mind2web.run_grader(tmp_path / "g", tmp_path / "t", tmp_path / "out", model="gpt-test", python=None,
                            api_key="made-up-grader-key", run=_done(_tail(600)))
    assert "the grader exited 1: " in str(caught.value) and "....." in str(caught.value)
    _clean(str(caught.value))


def test_a_run_room_browser_error_is_masked_before_its_lines_are_dropped(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright import sync_api

    lines = [VALUE[:12], VALUE[12:24], VALUE[24:]]
    value = "\n".join(["multi", *lines])  # only its first three lines are kept
    vault.set_secret("lines", value)

    class Fake:
        def __getattr__(self, name: str) -> Any:
            return lambda *args, **kwargs: Fake()

        def __enter__(self) -> Fake:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class Person(Fake):
        def __init__(self, *args: Any) -> None:
            self.problems: list[str] = []

        def problem(self, words: str) -> None:
            self.problems.append(words)

        def start(self, *args: Any, **kwargs: Any) -> bool:
            raise AssertionError(value + "\nlast line")

    class Browser(Fake):
        chromium = Fake()

    class Recorder(Fake):
        def context_options(self) -> dict[str, Any]:
            return {}

    monkeypatch.setattr(sync_api, "sync_playwright", Browser)
    monkeypatch.setattr(run_room_person, "Person", Person)
    monkeypatch.setattr(run_room_live.page_report, "Recorder", lambda *args, **kwargs: Recorder())
    monkeypatch.setattr(run_room_live.subprocess, "Popen", lambda *args, **kwargs: Fake())
    monkeypatch.setattr(sanity_app, "port_in_use", lambda port: False)
    monkeypatch.setattr(sanity_app, "wait_for_server", lambda base, server: None)
    monkeypatch.setattr(sanity_app, "stop_server", lambda server: None)
    person = run_room_live.drive("easy-1", "gemini", tmp_path, urls={"start": "http://s"}, site=None, app=None,
                                 base_urls=None)["person"]
    [line] = person.problems
    assert line == "the page did not do what a person needs: [secret] last line"


def _results(tmp_path: Path, folder: str) -> list[dict[str, Any]]:
    (tmp_path / folder / "r1").mkdir(parents=True)
    return [{"id": "abcdefgh", "task_id": "t1", "run_id": "r1", "score": 0.0}]


@pytest.mark.parametrize("save", [osworld.save_recordings, osworld.save_task_videos])
def test_an_osworld_warning_masks_a_process_error_before_the_cut(
        save: Callable[..., int], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    save(_results(tmp_path, "osworld-runs"), tmp_path, "python", run=_done(_tail()))
    out = capsys.readouterr().out
    assert "::warning::no " in out and "....." in out
    _clean(out)


def test_the_recording_warning_masks_an_exception_before_the_cut(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    osworld.save_recordings(_results(tmp_path, "osworld-runs"), tmp_path, "python",
                            run=_raises(RuntimeError(_head(200))))
    out = capsys.readouterr().out
    assert "no recording for abcdefgh: .." in out
    _clean(out)


def test_a_mind2web_video_warning_masks_a_process_error_before_the_cut(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mind2web.save_task_videos(_results(tmp_path, "runs"), tmp_path, "python", run=_done(_tail()))
    out = capsys.readouterr().out
    assert "....." in out
    _clean(out)


def test_a_step_video_warning_masks_a_process_error_before_the_cut(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "step_1").mkdir()
    (tmp_path / "step_1" / "before.png").write_bytes(b"x")
    assert sanity.step_video(tmp_path, tmp_path / "v.webm", "t1", "fail", "python", _done(_tail())) is False
    out = capsys.readouterr().out
    assert "no step video for t1: " in out and "....." in out
    _clean(out)


@pytest.mark.parametrize("probe", [sanity.probe_vm, practice_desktop.probe_vm])
def test_a_vm_reply_is_masked_before_the_cut(probe: Callable[..., Any]) -> None:
    reply = {"status": "error", "output": _head(200, "{'status': 'error', 'output': '")}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
    with pytest.raises(RuntimeError) as caught:
        probe("http://vm", transport=transport)
    assert "'output': '.." in str(caught.value)
    _clean(str(caught.value))


def test_the_app_driver_masks_a_page_error_before_the_cut(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from playwright.sync_api import Error as PlaywrightError

    video = types.SimpleNamespace(save_as=_raises(PlaywrightError(_head(200))))
    sanity_app.save_video(video, tmp_path / "v.webm")
    out = capsys.readouterr().out
    assert "no video of the app page: .." in out
    _clean(out)


def test_an_unreadable_stored_secret_withholds_the_text_and_keeps_the_type(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vault, "get_secret", _raises(vault.SecretError("could not read secret")))
    assert br.error_text(ValueError(VALUE)) == "ValueError: " + secret_text.WITHHELD
    assert br.cut_text(VALUE, 200) == secret_text.WITHHELD


def test_an_exception_that_cannot_be_read_is_withheld() -> None:
    class Unreadable(Exception):
        def __str__(self) -> str:
            raise RuntimeError(VALUE)

    assert br.error_text(Unreadable()) == "Unreadable: " + secret_text.WITHHELD


def test_the_copies_for_a_runner_without_operon_match_operon() -> None:
    assert set(br._MASKED_SETTINGS) == SECRET_VARIABLES
    assert br._WITHHELD == secret_text.WITHHELD


WITHOUT_OPERON = """
import json, os, sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("operon", "pydantic"):
            raise ModuleNotFoundError(name)

sys.meta_path.insert(0, Block())
sys.path.insert(0, os.getcwd())
from evals import bench_runner as b

def straddle(value):
    return "." * (300 - len("ValueError: ") - 12) + value

key, part, shape = sys.argv[1], sys.argv[2], "sk-" + "a1B2c3D4" * 5
out = {name: b.error_text(ValueError(straddle(value))) for name, value in
       (("key", key), ("part", part), ("shape", shape))}
out["tail"] = b.cut_text(key + "." * 188, 200, tail=True)
header, padded = json.loads(os.environ["OPERON_BROWSER_EXTRA_HEADERS"])["X-Token"], sys.argv[3]
out["header"] = b.cut_text(f"sent {header} to the site", 300)
out["stripped"] = b.cut_text(f"sent {padded.strip()} to the site", 300)
out["short"] = b.cut_text("step 1 of 10", 300)
for name, raw in (("invalid", "{not json"), ("list", '["listed-value"]'), ("number", '{"X-N": 1234567}')):
    os.environ["OPERON_BROWSER_EXTRA_HEADERS"] = raw
    out[name] = b.cut_text(f"sent {raw} to the site", 300)
b._secret_text = lambda: None
out["missing"] = b.error_text(ValueError(straddle(key)))

class Broken:
    def build_needles(self, values):
        raise RuntimeError("broken")

b._secret_text = lambda: Broken()
out["broken"] = b.error_text(ValueError(straddle(key)))
out["loaded"] = sorted(m for m in sys.modules if m.split(".")[0] in ("operon", "pydantic"))
print(json.dumps(out))
"""


def test_a_runner_without_operon_masks_before_the_cut_or_withholds() -> None:
    part = "second-" + "Part0value"
    header, padded = "Hq7," + 'mV2"xR8\u00e9Tn4Lw6', "  " + "Pd3Gk9Sb5" + "  "
    headers = json.dumps({"X-Token": header, "X-Padded": padded, "X-Short": "1"})
    env = {**os.environ, "GEMINI_API_KEY": f" {VALUE} ", "API_KEYS": f"first,{part}",
           "OPERON_BROWSER_EXTRA_HEADERS": headers}
    done = subprocess.run([sys.executable, "-c", WITHOUT_OPERON, VALUE, part, padded], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out["loaded"] == []
    for name in ("key", "tail", "shape"):
        _clean(out[name])
    assert "sk-a1B2" not in out["shape"] and "second-" not in out["part"]
    assert out["key"].startswith("ValueError: ..") and "[secret]" in out["tail"] + out["key"]
    assert out["header"] == out["stripped"] == "sent [secret] to the site"
    assert out["short"] == "step 1 of 10"
    assert out["invalid"] == out["list"] == "sent [secret] to the site"  # the raw value, as before
    assert out["number"] == "sent [secret] to the site"
    assert out["missing"] == out["broken"] == "ValueError: " + secret_text.WITHHELD


# KAN-689: the text an exception carries is masked before any benchmark prints it.

SAID = f"request with {VALUE} failed"
SHOWN = "request with [secret] failed"


@pytest.mark.parametrize(
    ("save", "folder", "short"),
    [(osworld.save_task_videos, "osworld-runs", "abcdefgh"), (mind2web.save_task_videos, "runs", "t1")],
)
def test_a_video_warning_masks_an_exception(
        save: Callable[..., int], folder: str, short: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    save(_results(tmp_path, folder), tmp_path, "python", run=_raises(RuntimeError(SAID)))
    out = capsys.readouterr().out
    assert f"::warning::no video for {short}: {SHOWN}\n" in out
    _clean(out)


def test_a_grader_fetch_retry_masks_the_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(mind2web.time, "sleep", lambda seconds: None)
    replies: list[Any] = [ConnectionError(SAID), b"file"]

    def fetch(url: str) -> bytes:
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert mind2web.fetch_retrying(fetch, "https://g.test/f", mind2web.time.monotonic() + 999, "a file") == b"file"
    err = capsys.readouterr().err
    assert f"a file failed ({SHOWN}); retrying in " in err
    _clean(err)


def test_the_source_fetch_retry_masks_the_error(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(webgames.time, "sleep", lambda seconds: None)

    def call(cmd: list[str], *_args: Any) -> None:
        if cmd[1] == "fetch" and not list(tmp_path.glob("try2")):
            raise webgames.WebGamesError(f"connection reset: {VALUE}")

    monkeypatch.setattr(webgames, "_call", call)
    webgames._fetch_source(tmp_path, subprocess.run)
    err = capsys.readouterr().err
    assert "connection reset: [secret]; trying again in " in err
    _clean(err)


def test_a_sanity_step_video_warning_masks_an_exception(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "step_1").mkdir()
    (tmp_path / "step_1" / "before.png").write_bytes(b"x")
    run = _raises(RuntimeError(SAID))
    assert sanity.step_video(tmp_path, tmp_path / "v.webm", "t1", "fail", "python", run) is False
    out = capsys.readouterr().out
    assert f"::warning::no step video for t1: RuntimeError: {SHOWN}\n" in out
    _clean(out)


def test_a_sanity_recording_warning_masks_an_exception(capsys: pytest.CaptureFixture[str]) -> None:
    transport = httpx.MockTransport(_raises(httpx.ConnectError(SAID)))
    assert sanity.start_recording("http://vm", transport=transport) is False
    out = capsys.readouterr().out
    assert f"::warning::no screen recording: ConnectError: {SHOWN}\n" in out
    _clean(out)


async def test_the_live_bench_prints_no_api_error_value(capsys: pytest.CaptureFixture[str]) -> None:
    await _live(live_bench.TASKS[0], _raises(httpx.ConnectError(SAID)))
    err = capsys.readouterr().err
    assert f"API error: {SHOWN}\n" in err
    _clean(err)


def test_a_live_bench_video_problem_masks_an_exception(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(live_bench, "save_task_videos", _raises(OSError(SAID)))
    assert live_bench.write_videos([], None, tmp_path) == 0
    err = capsys.readouterr().err
    assert err == f"videos skipped: {SHOWN}\n"


def test_the_whole_message_is_masked_and_an_unreadable_one_withheld() -> None:
    class Unreadable(Exception):
        def __str__(self) -> str:
            raise RuntimeError(VALUE)

    long = "x" * 5000 + " " + VALUE
    assert br.message_text(ValueError(long)) == "x" * 5000 + " [secret]"
    assert br.message_text(Unreadable()) == secret_text.WITHHELD


def test_the_replay_command_masks_an_exception(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(replay, "record_run", _raises(replay.RecordingError(SAID)))
    assert replay.main(["record", str(tmp_path), "--task", "t"]) != 0
    err = capsys.readouterr().err
    assert f"cannot record: {SHOWN}\n" in err
    _clean(err)


def test_a_replay_error_is_withheld_when_the_store_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(secret_text, "saved_text", _raises(ValueError(VALUE)))
    assert replay.message_text(ValueError(SAID)) == secret_text.WITHHELD
