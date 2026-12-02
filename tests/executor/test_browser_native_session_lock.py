"""Opening a run's browser waits for the previous run's browser to finish closing."""

from __future__ import annotations

import asyncio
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
    from operon.agent.perception.fresh_look import PEEK_TIMEOUT_S

    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    seen: dict = {}

    class FakePage:
        async def screenshot(self, **kwargs):
            seen.update(kwargs)

    async def fake_page(*, foreground=True):
        return FakePage()

    executor._current_run_id = "r1"
    executor._sessions["r1"] = SimpleNamespace(page=FakePage())
    executor._current_page = fake_page

    frame = await executor.peek_frame()

    assert frame is not None
    assert seen["timeout"] == PEEK_TIMEOUT_S * 1000
