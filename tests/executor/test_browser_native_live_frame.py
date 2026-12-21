"""The live view's frame never holds up a step (KAN-391).

Chromium can hang a page screenshot that overlaps a navigation, and the step's own screenshot then
waits behind it until the viewer goes away. Found in CI as a click step that took exactly as long as
the Run room test watched the page (20 s, `step_latency_ms` 20069, model time under 1 ms). Fakes only."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from operon.executor import browser_native
from operon.models.policy import ActionType, AgentAction

RUN = "live-frame"


@pytest.fixture()
def executor(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")
    ex = browser_native.NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, post_action_delay=0)
    ex._capture_after = AsyncMock(return_value=None)
    ex.settle_now = AsyncMock()
    ex.set_current_run_id(RUN)
    return ex


def _page(screenshot) -> MagicMock:
    page = MagicMock(name="page")
    page.url = "http://example.test/"
    page.is_closed = lambda: False
    page.on = lambda event, fn: None
    page.wait_for_load_state = AsyncMock()
    page.screenshot = screenshot
    page.mouse = SimpleNamespace(click=AsyncMock(), move=AsyncMock())
    return page


def _open(executor, page) -> None:
    executor._sessions[RUN] = browser_native._BrowserSession(
        playwright=None, browser=None, context=SimpleNamespace(pages=[page]), page=page
    )


def _hanging_screenshot():
    """A screenshot that never returns on its own (a capture caught in a navigation); cancel frees it."""
    started = asyncio.Event()
    cancelled: list[bool] = []

    async def screenshot(**_kwargs):
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    return screenshot, started, cancelled


CLICK = AgentAction(action_type=ActionType.CLICK, x=10, y=10)


async def test_a_frame_in_flight_is_dropped_when_an_action_starts(executor):
    screenshot, started, cancelled = _hanging_screenshot()
    _open(executor, _page(screenshot))
    frame = asyncio.ensure_future(executor.live_frame_png(RUN))
    await asyncio.wait_for(started.wait(), 1)

    result = await asyncio.wait_for(executor.execute(CLICK), 1)

    assert result.success
    assert await asyncio.wait_for(frame, 1) is None  # the old code left it hanging
    assert cancelled == [True]


async def test_no_frame_is_taken_while_an_action_runs(executor):
    taken = AsyncMock(return_value=b"png")
    page = _page(taken)
    _open(executor, page)
    seen: list[bytes | None] = []

    async def click(*_args, **_kwargs):
        seen.append(await executor.live_frame_png(RUN))

    page.mouse.click = AsyncMock(side_effect=click)
    await executor.execute(CLICK)

    assert seen == [None]
    taken.assert_not_called()
    assert await executor.live_frame_png(RUN) == b"png"  # and frames go on once the action is over


async def test_a_batch_keeps_frames_off_until_its_last_child_is_done(executor):
    page = _page(AsyncMock(return_value=b"png"))
    _open(executor, page)
    during: list[int] = []

    async def click(*_args, **_kwargs):
        during.append(executor._acting)

    page.mouse.click = AsyncMock(side_effect=click)
    batch = AgentAction(action_type=ActionType.BATCH, actions=[CLICK, CLICK])
    await executor.execute(batch)

    assert during == [2, 2]  # the batch and the child, both counted
    assert executor._acting == 0


async def test_a_frame_that_times_out_is_skipped_not_raised(executor):
    calls: list[dict] = []

    async def screenshot(**kwargs):
        calls.append(kwargs)
        raise TimeoutError("Page.screenshot: Timeout 2000ms exceeded")

    _open(executor, _page(screenshot))

    assert await executor.live_frame_png(RUN) is None
    assert calls and calls[0]["timeout"] == browser_native._VIEWER_SHOT_TIMEOUT_MS


async def test_a_viewer_that_leaves_cancels_its_frame(executor):
    screenshot, started, cancelled = _hanging_screenshot()
    _open(executor, _page(screenshot))
    frame = asyncio.ensure_future(executor.live_frame_png(RUN))
    await asyncio.wait_for(started.wait(), 1)

    frame.cancel()
    with pytest.raises(asyncio.CancelledError):
        await frame
    await asyncio.sleep(0)

    assert cancelled == [True]
    assert executor._viewer_shot is None
