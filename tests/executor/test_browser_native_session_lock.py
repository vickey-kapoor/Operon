"""Opening a run's browser waits for the previous run's browser to finish closing."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

from operon.executor.browser_native import NativeBrowserExecutor


async def test_a_new_session_waits_for_the_previous_one_to_close(tmp_path) -> None:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    events: list[str] = []

    async def slow_close(session, *, observable=False):
        events.append("close:start")
        await asyncio.sleep(0.05)
        events.append("close:end")

    async def fake_open(run_id, *, foreground=True):
        events.append(f"open:{run_id}")
        session = SimpleNamespace(page=object())
        executor._sessions[run_id] = session
        return session

    executor._close_session = slow_close
    executor._ensure_session_batch = fake_open
    executor._sessions["A"] = SimpleNamespace(page=object())

    closing = asyncio.create_task(executor.aclose_run("A"))
    await asyncio.sleep(0)
    await executor._ensure_session("B")
    await closing

    assert events == ["close:start", "close:end", "open:B"]


async def test_peek_frame_without_a_session_returns_none_and_launches_nothing(tmp_path) -> None:
    """KAN-207: the fresh look only reads a session that already exists."""
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    opened: list[str] = []

    async def fake_open(*args, **kwargs):
        opened.append("open")

    executor._ensure_session = fake_open
    executor._ensure_session_batch = fake_open
    executor._current_run_id = "r1"

    assert await executor.peek_frame() is None
    assert opened == []
    assert list(tmp_path.iterdir()) == []


async def test_peek_frame_screenshot_has_a_short_timeout(tmp_path) -> None:
    """KAN-266: a hung page must not hold the click for Playwright's default 30 s."""
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    seen: dict = {}

    class FakePage:
        async def screenshot(self, **kwargs):
            seen.update(kwargs)
            return b"png"

    executor._current_run_id = "r1"
    executor._sessions["r1"] = SimpleNamespace(page=FakePage())

    frame = await executor.peek_frame()

    assert frame is not None
    assert seen["timeout"] == 2500


async def test_peek_frame_screenshot_is_bounded_too(tmp_path, monkeypatch) -> None:
    """KAN-266: a hung screenshot must not hold the click either."""
    monkeypatch.setattr("operon.executor.browser_native.PEEK_REQUEST_TIMEOUT_S", 0.05)
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)

    class HungPage:
        def is_closed(self):
            return False

        async def screenshot(self, **kwargs):
            await asyncio.sleep(3600)

    executor._current_run_id = "r1"
    executor._sessions["r1"] = SimpleNamespace(page=HungPage())

    # Margin: 30 s is hundreds of times the 0.05 s bound, and far inside the 3600 s hang.
    task = asyncio.ensure_future(executor.peek_frame())
    done, _ = await asyncio.wait({task}, timeout=30)
    if not done:
        task.cancel()
    assert done, "peek_frame did not stop on its own bound"
    assert isinstance(task.exception(), asyncio.TimeoutError)


async def test_peek_frame_shoots_the_runs_own_tab_and_never_moves_it(tmp_path, caplog) -> None:
    """KAN-266 with KAN-314: the peek shoots the tab the run is on, never a background tab, and
    never brings a tab to front or moves the run; a closed run page skips the look."""
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    shot: list[str] = []

    class Page:
        def __init__(self, name, closed=False):
            self.name, self.closed = name, closed

        def is_closed(self):
            return self.closed

        def on(self, *args, **kwargs):  # so the old code fails on the assertions, not on a missing listener
            pass

        async def bring_to_front(self):
            raise AssertionError("the peek must not bring a tab to front")

        async def screenshot(self, **kwargs):
            shot.append(self.name)
            return b"png"

    followed, background = Page("followed"), Page("background")
    executor._background_pages.add(background)
    session = SimpleNamespace(page=followed, context=SimpleNamespace(pages=[followed, background]))
    executor._current_run_id = "r1"
    executor._sessions["r1"] = session

    assert await executor.peek_frame() is not None
    assert shot == ["followed"]

    followed.closed = True  # the run's tab closed: no peek, and the run stays where it was
    with caplog.at_level(logging.INFO, logger="operon.executor.browser_native"):
        assert await executor.peek_frame() is None
    assert session.page is followed
    assert shot == ["followed"]
    assert any("the run's tab is missing or closed" in r.getMessage() for r in caplog.records)


async def test_a_peek_past_the_bound_leaves_no_file_even_if_playwright_writes_late(tmp_path, monkeypatch) -> None:
    """KAN-266: peek_frame asks for bytes, not a path, so a cancelled shot has no thread writing a file."""
    import threading

    monkeypatch.setattr("operon.executor.browser_native.PEEK_REQUEST_TIMEOUT_S", 0.05)
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    writers: list[threading.Timer] = []

    class SlowPage:
        def is_closed(self):
            return False

        async def screenshot(self, path=None, **kwargs):
            if path is not None:  # the old call: a thread writes the file after the cancel
                t = threading.Timer(0.3, lambda: open(path, "wb").write(b"late"))
                t.start()
                writers.append(t)
            await asyncio.sleep(3600)

    executor._current_run_id = "r1"
    executor._sessions["r1"] = SimpleNamespace(page=SlowPage())

    try:
        await executor.peek_frame()
    except asyncio.TimeoutError:
        pass
    else:
        raise AssertionError("expected a timeout")
    for t in writers:
        t.join()
    assert list(tmp_path.iterdir()) == []


async def test_a_normal_peek_writes_the_bytes_to_its_file(tmp_path) -> None:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)

    class Page:
        async def screenshot(self, **kwargs):
            assert "path" not in kwargs
            return b"PNGDATA"

    executor._current_run_id = "r1"
    executor._sessions["r1"] = SimpleNamespace(page=Page())

    frame = await executor.peek_frame()

    assert frame is not None
    assert Path(frame.artifact_path).read_bytes() == b"PNGDATA"
