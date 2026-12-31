"""KAN-257: run-tagged log lines, the per-run operon.log, and the loop trace through the logger."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from operon.agent import loop as loop_module
from operon.core import run_logging
from operon.models.common import StepRequest
from operon.store.cleanup import cleanup_old_runs
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

log = logging.getLogger("operon.test_run_logging")


@pytest.fixture(autouse=True)
def _info_level():
    logger = logging.getLogger("operon")
    before = logger.level
    logger.setLevel(logging.INFO)
    yield
    logger.setLevel(before)


def _text(run_dir: Path) -> str:
    return (run_dir / run_logging.LOG_FILE_NAME).read_text(encoding="utf-8")


def test_lines_carry_the_run_id_and_step(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    run_dir = tmp_path / "abcdef12-run"
    run_dir.mkdir()
    caplog.set_level(logging.INFO)

    with run_logging.run_log_scope("abcdef12-run", run_dir):
        log.info("before the step")
        run_logging.set_log_step(3)
        log.info("inside the step")
    log.info("outside any run")

    inside = [r for r in caplog.records if r.getMessage() == "inside the step"][0]
    assert (inside.run_id, inside.step, inside.run_tag) == ("abcdef12-run", 3, "[run=abcdef12 step=3] ")
    outside = [r for r in caplog.records if r.getMessage() == "outside any run"][0]
    assert (outside.run_id, outside.step, outside.run_tag) == ("-", "-", "")
    text = _text(run_dir)
    assert "[run=abcdef12-run step=-] before the step" in text
    assert "[run=abcdef12-run step=3] inside the step" in text
    assert "outside any run" not in text


async def test_concurrent_runs_do_not_mix(tmp_path: Path) -> None:
    dirs = {name: tmp_path / name for name in ("run-a", "run-b")}
    for folder in dirs.values():
        folder.mkdir()

    async def work(name: str, step: int) -> None:
        with run_logging.run_log_scope(name, dirs[name]):
            run_logging.set_log_step(step)
            for i in range(5):
                log.info("%s line %d", name, i)
                await asyncio.sleep(0)

    await asyncio.gather(work("run-a", 1), work("run-b", 2))

    for name, step in (("run-a", 1), ("run-b", 2)):
        lines = _text(dirs[name]).splitlines()
        assert len(lines) == 5
        assert all(f"[run={name} step={step}]" in line and f"{name} line" in line for line in lines)
    assert "run-b" not in _text(dirs["run-a"])


def test_a_removed_run_folder_is_not_recreated(tmp_path: Path) -> None:
    run_dir = tmp_path / "gone"
    with run_logging.run_log_scope("gone", run_dir):
        log.info("nobody is home")
    assert not run_dir.exists()


async def test_a_step_logs_into_its_runs_operon_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_TRACE", "1")
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    state = loop.run_store.create_run("task")

    await loop.step_run(StepRequest(run_id=state.run_id))

    text = _text(tmp_path / state.run_id)
    assert f"[run={state.run_id} step=1]" in text
    assert "[TRACE] STEP" in text and "[TRACE]   1 CAPTURE" in text


async def test_trace_goes_through_the_logger_not_print(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("builtins.print", lambda *a, **k: pytest.fail("the loop printed"))
    monkeypatch.setenv("OPERON_TRACE", "1")
    seen: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(record.getMessage())

    handler = Capture()
    trace = run_logging.trace_logger()
    trace.addHandler(handler)
    monkeypatch.setattr(run_logging._TraceConsoleHandler, "emit", lambda self, record: None)
    try:
        loop_module._trace("STAGE", "detail")
    finally:
        trace.removeHandler(handler)

    assert seen == ["[TRACE] STAGE  detail"]


def test_trace_stays_silent_with_the_flag_off(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("OPERON_TRACE", "0")
    loop_module._trace("STAGE", "detail")
    assert capsys.readouterr().out == ""


def test_trace_still_prints_to_the_console(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("OPERON_TRACE", "1")
    loop_module._trace("STAGE", "detail")
    assert "\033[36m[TRACE] STAGE  detail\033[0m" in capsys.readouterr().out


def test_the_retention_sweep_removes_the_log_with_its_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "old-run"
    run_dir.mkdir()
    (run_dir / "state.json").write_text("{}")
    with run_logging.run_log_scope("old-run", run_dir):
        log.info("a line")
    assert (run_dir / run_logging.LOG_FILE_NAME).is_file()
    old = time.time() - 30 * 24 * 3600
    for path in (run_dir / "state.json", run_dir):
        os.utime(path, (old, old))

    dirs, freed = cleanup_old_runs(tmp_path, keep_days=14, delete=True)

    assert dirs == [run_dir] and not run_dir.exists()
    assert freed > len("{}")  # the log was counted with the rest of the folder


async def test_a_starts_navigate_line_lands_in_the_runs_operon_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from operon.models.common import RunTaskRequest

    monkeypatch.setenv("OPERON_TRACE", "1")
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])

    response = await loop.start_run(RunTaskRequest(intent="task", start_url="https://example.com/"))

    text = _text(tmp_path / response.run_id)
    assert f"[run={response.run_id} step=-]" in text
    assert "START_RUN -> NAVIGATE" in text


async def test_a_resume_logs_with_the_run_tag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from operon.models.common import RunStatus

    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    state = loop.run_store.create_run("task")
    await loop.run_store.set_status(state.run_id, RunStatus.WAITING_FOR_USER)
    seen: list[str | None] = []

    def check(record) -> None:
        log.info("resume check ran")
        seen.append(run_logging.current_run_id())

    monkeypatch.setattr(loop, "check_resume_environment", check)
    try:
        await loop.resume_run(state.run_id)
    except Exception:  # only the line made on the way in matters here
        pass

    assert seen == [state.run_id]
    assert f"[run={state.run_id} step=-] resume check ran" in _text(tmp_path / state.run_id)


async def test_the_lines_that_explain_a_crash_land_in_the_runs_operon_log(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from operon.agent.loop import RunStartFailed
    from operon.api.dependencies import step_or_fail
    from operon.api.runtime import tasks
    from operon.api.runtime.events import fail_started_run
    from operon.store.run_store import FileBackedRunStore

    store = FileBackedRunStore(tmp_path)
    loop = SimpleNamespace(run_store=store, _run_log_path=lambda run_id: str(store.run_log_path(run_id)))

    stepped = store.create_run("task")
    await step_or_fail(loop, stepped.run_id, AsyncMock(side_effect=RuntimeError("model exploded")), route="desktop")
    assert "unhandled exception in desktop step_run" in _text(tmp_path / stepped.run_id)

    started = store.create_run("task")
    try:
        raise RunStartFailed(started.run_id) from RuntimeError("navigate exploded")
    except RunStartFailed as exc:
        await fail_started_run(loop, exc)
    assert "unhandled exception starting run" in _text(tmp_path / started.run_id)

    crashed = store.create_run("task")

    async def boom() -> None:
        raise RuntimeError("auto run exploded")

    task = asyncio.ensure_future(boom())
    await asyncio.wait([task])
    tasks._auto_run_done_callback(crashed.run_id, loop)(task)
    assert f"[run={crashed.run_id}" in _text(tmp_path / crashed.run_id)
    assert "run %s crashed" % crashed.run_id in _text(tmp_path / crashed.run_id)


async def test_a_validation_error_mid_step_saves_no_part_of_a_long_secret(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Pydantic shortens ``input_value`` in the middle, so half a secret stayed where the masker missed it (KAN-504)."""
    from unittest.mock import AsyncMock

    from pydantic import ValidationError

    from operon.api.dependencies import step_or_fail
    from operon.core import vault
    from operon.models.policy import AgentAction
    from operon.store.run_store import FileBackedRunStore

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    long_value = "plum-orchard-violet-harbor-quartz-meadow-walnut-abcdef"
    vault.set_secret("long", long_value)
    with pytest.raises(ValidationError) as caught:
        AgentAction(action_type="click", text=long_value)
    store = FileBackedRunStore(tmp_path / "runs")
    loop = SimpleNamespace(run_store=store, _run_log_path=lambda run_id: str(store.run_log_path(run_id)))
    run = store.create_run("task")

    response = await step_or_fail(loop, run.run_id, AsyncMock(side_effect=caught.value), route="browser")

    folder = tmp_path / "runs" / run.run_id
    saved = {name: (folder / name).read_text(encoding="utf-8") for name in ("state.json", "run.jsonl", "operon.log")}
    saved["response"] = response.model_dump_json()
    saved["console"] = caplog.text  # the logged traceback
    windows = {long_value[i : i + 6] for i in range(len(long_value) - 5)}
    for name, text in saved.items():
        assert not [part for part in windows if part in text], name
    for name in ("state.json", "operon.log", "console"):  # the error still says what was wrong
        assert "validation error for AgentAction" in saved[name], name
        assert "click requires" in saved[name], name


def test_a_guest_cut_that_cannot_be_read_does_not_echo_it() -> None:
    from operon.environments.guest_cuts import resolve_cuts

    sent = "plum-orchard-violet-harbor"
    with pytest.raises(ValueError) as caught:
        resolve_cuts("", [{"kind": "text", "text": sent, "limit": sent, "total": 1}], "t", str)

    assert "limit" in str(caught.value) and "plum" not in str(caught.value)


def test_console_tag_is_installed_once_when_the_root_has_no_handler(capsys) -> None:
    """Plain ``python -m uvicorn operon.api.server:app`` leaves the root logger bare (KAN-257)."""
    import logging

    from operon.core import run_logging

    root = logging.getLogger()
    saved, root.handlers = root.handlers, []
    try:
        run_logging.ensure_console_tag()
        run_logging.ensure_console_tag()
        from operon.api.server import create_app

        create_app()
        create_app()
        assert len(root.handlers) == 1
        with run_logging.run_log_scope("abcdef123456"):
            logging.getLogger("operon.test_console_tag").warning("tagged line")
        assert "[run=abcdef12] tagged line" in capsys.readouterr().err
    finally:
        root.handlers = saved


def test_console_tag_leaves_existing_root_handlers_alone() -> None:
    import logging

    from operon.core import run_logging

    root = logging.getLogger()
    before = list(root.handlers)
    assert before, "pytest's log capture should have installed a root handler"
    run_logging.ensure_console_tag()
    assert root.handlers == before


def _trace_line(capsys, scope_id: str | None, message: str, *, ascii_only: bool = False) -> str:
    handler = run_logging._TraceConsoleHandler()
    if ascii_only:
        message += " →"
    record = logging.getLogger("operon.trace").makeRecord("operon.trace", logging.INFO, __file__, 1, message, (), None)
    run_logging.ensure_installed()
    if scope_id is None:
        record = logging.getLogger("operon.trace").makeRecord("operon.trace", logging.INFO, __file__, 1, message, (), None)
        handler.emit(record)
    else:
        with run_logging.run_log_scope(scope_id):
            record = logging.getLogger("operon.trace").makeRecord("operon.trace", logging.INFO, __file__, 1, message, (), None)
            handler.emit(record)
    return capsys.readouterr().out


def test_a_trace_line_inside_a_run_scope_carries_the_tag(capsys) -> None:
    assert "[run=abcdef12] hello" in _trace_line(capsys, "abcdef123456", "hello")


def test_a_trace_line_outside_a_run_scope_has_no_brackets(capsys) -> None:
    assert _trace_line(capsys, None, "hello") == "\033[36mhello\033[0m\n"


def test_the_ascii_fallback_trace_line_carries_the_tag(capsys, monkeypatch) -> None:
    import builtins

    real_print = builtins.print

    def narrow(text, *args, **kwargs):
        text.encode("ascii")  # a narrow console raises UnicodeEncodeError on the arrow
        real_print(text, *args, **kwargs)

    monkeypatch.setattr(builtins, "print", narrow)
    out = _trace_line(capsys, "abcdef123456", "go", ascii_only=True)
    assert "[run=abcdef12] go ?" in out and "\033" not in out


@pytest.mark.parametrize("run_id", ["../x", "/abs", "a/b", "a\\b", "..", "C:x", "", ".", "x\x00y"])
def test_a_run_dir_only_takes_a_plain_run_id(tmp_path: Path, run_id: str) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    (tmp_path / "x").mkdir()  # a real folder outside the root that "../x" would reach
    (root / "a").mkdir()

    assert run_logging.run_dir_in(root, run_id) is None
    with run_logging.run_scope_for_store(SimpleNamespace(root_dir=root), run_id):
        logging.getLogger("operon.test_path").warning("must not land outside")

    assert not (tmp_path / "x" / run_logging.LOG_FILE_NAME).exists()
    assert not (root / "a" / run_logging.LOG_FILE_NAME).exists()


def test_a_plain_run_id_still_finds_its_folder(tmp_path: Path) -> None:
    (tmp_path / "run-1_a").mkdir()
    assert run_logging.run_dir_in(tmp_path, "run-1_a") == (tmp_path / "run-1_a").resolve()
    assert run_logging.run_dir_in(tmp_path, "missing") is None
