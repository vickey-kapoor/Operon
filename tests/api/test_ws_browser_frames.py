"""/ws/stream browser frames: a parallel run streams its own executor, not the shared one."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.api import ws_stream
from operon.browser.manager import NO_LIVE_PAGE_MESSAGE, BrowserManager
from operon.core.runtime import current_runtime


class _Exec:
    def __init__(self, frame: bytes | None) -> None:
        self.frame = frame
        self.calls = 0

    async def live_frame_png(self, run_id: str) -> bytes | None:
        self.calls += 1
        return self.frame


def _manager(*, streaming: bool) -> BrowserManager:
    """A manager on an open page, with its screencast running or stopped."""
    manager = BrowserManager()
    manager._browser = SimpleNamespace(is_connected=lambda: True)
    manager._page = SimpleNamespace(is_closed=lambda: False)
    manager._screencast_running = streaming
    return manager


async def _frames(monkeypatch: pytest.MonkeyPatch, *, shared, loop, desktop=None, manager=None) -> list[bytes]:
    stream = current_runtime().stream
    monkeypatch.setattr(stream, "browser_executor", shared)
    monkeypatch.setattr(stream, "desktop_executor", desktop)
    monkeypatch.setattr(stream, "active_loop", loop)
    monkeypatch.setattr(stream, "active_run_id", "run-1")
    monkeypatch.setattr(stream, "browser_manager", manager)
    q: asyncio.Queue = asyncio.Queue(maxsize=10)
    task = asyncio.create_task(ws_stream._frame_pusher(q))
    await asyncio.sleep(0.35)
    task.cancel()
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return out


async def test_parallel_run_streams_its_own_executor(monkeypatch) -> None:
    own, shared = _Exec(b"own"), _Exec(b"shared")
    frames = await _frames(monkeypatch, shared=shared, loop=SimpleNamespace(executor=own))
    assert frames and set(frames) == {b"own"}
    assert shared.calls == 0


async def test_no_active_loop_uses_shared_executor(monkeypatch) -> None:
    frames = await _frames(monkeypatch, shared=_Exec(b"shared"), loop=None)
    assert frames and set(frames) == {b"shared"}


async def test_desktop_active_loop_is_not_polled_as_browser(monkeypatch) -> None:
    desktop = _Exec(None)
    shared = _Exec(b"shared")
    frames = await _frames(monkeypatch, shared=shared, loop=SimpleNamespace(executor=desktop), desktop=desktop)
    assert set(frames) == {b"shared"}
    # the desktop executor is polled once per tick, by the desktop branch only
    assert desktop.calls == shared.calls


async def test_stopped_screencast_does_not_block_frames(monkeypatch) -> None:
    # An observable run ended: its manager stays registered, with the stream stopped (KAN-606).
    frames = await _frames(monkeypatch, shared=_Exec(b"shared"), loop=None, manager=_manager(streaming=False))
    assert frames and set(frames) == {b"shared"}


async def test_running_screencast_is_the_only_picture(monkeypatch) -> None:
    shared = _Exec(b"shared")
    frames = await _frames(monkeypatch, shared=shared, loop=None, manager=_manager(streaming=True))
    assert frames == [] and shared.calls == 0


async def test_stopped_screencast_takes_no_input(monkeypatch) -> None:
    """The viewer sees the run page's own screenshots then, not the manager's page (KAN-606)."""
    manager = _manager(streaming=False)
    manager.inject_input = AsyncMock()
    stream = current_runtime().stream
    events: list[dict] = []
    refollowed: list[str] = []
    monkeypatch.setattr(stream, "browser_manager", manager)
    monkeypatch.setattr(stream, "browser_executor", SimpleNamespace(refollow_live_view=refollowed.append))
    monkeypatch.setattr(stream, "active_loop", None)
    monkeypatch.setattr(stream, "active_run_id", "run-1")
    monkeypatch.setattr(ws_stream, "_active_run_in_takeover", AsyncMock(return_value=True))
    monkeypatch.setattr(ws_stream, "publish_event", events.append)
    await ws_stream._handle_control({"type": "inject_input", "input_type": "click"})
    manager.inject_input.assert_not_awaited()
    assert events[-1]["error"] == NO_LIVE_PAGE_MESSAGE
    assert refollowed == ["run-1"]
