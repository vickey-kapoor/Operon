"""A browser close is kept until it finishes, and a failed start closes what it opened (KAN-193).

Mocked Playwright only: no browser, no network.
"""
from __future__ import annotations

import asyncio
import gc
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytestmark = pytest.mark.usefixtures("fake_proxy_sign_in")


@pytest.fixture()
def executor(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")
    from operon.executor.browser_native import NativeBrowserExecutor

    return NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)


def _playwright_patches(executor, pw, *, observable: bool = False):
    """The same stand-ins the session-routing tests use around a fake Playwright."""
    active = [
        patch("playwright.async_api.async_playwright", return_value=pw),
        patch.object(executor, "_attach_page_listeners"),
        patch.object(executor, "_close_other_sessions", new=AsyncMock()),
    ]
    if observable:
        active.append(patch.object(executor, "_attach_live_view", new=AsyncMock()))
    return active


class _Patched:
    def __init__(self, patches) -> None:
        self._patches = patches

    def __enter__(self):
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in reversed(self._patches):
            item.stop()
        return False


@pytest.mark.asyncio
async def test_cleanup_run_inside_a_running_loop_keeps_the_close_task(executor):
    """A close scheduled on the running loop stays referenced until it finishes."""
    release = asyncio.Event()
    closed: list[object] = []
    session = object()

    async def parked_close(found, *, observable: bool = False) -> None:
        await release.wait()
        closed.append(found)

    executor._sessions["run-1"] = session
    executor._close_session = parked_close

    assert executor.cleanup_run("run-1") == 1
    gc.collect()
    assert len(executor._close_tasks) == 1
    task = next(iter(executor._close_tasks))
    assert task in executor._close_tasks
    assert not task.done()
    release.set()
    await task
    assert closed == [session]


def test_cleanup_run_outside_a_running_loop_lets_a_runtime_error_propagate(executor):
    """A close error with no running loop is the caller's, not a reported success."""
    with pytest.raises(RuntimeError):
        asyncio.get_running_loop()

    async def broken_close(_session, *, observable: bool = False) -> None:
        raise RuntimeError("close failed")

    executor._sessions["run-1"] = object()
    executor._close_session = broken_close

    with pytest.raises(RuntimeError, match="close failed"):
        executor.cleanup_run("run-1")


@pytest.mark.asyncio
async def test_batch_start_closes_the_browser_when_new_context_fails(executor, fake_playwright):
    """A context that never opens still closes the browser the launch already started."""
    executor._run_mode["batch"] = "batch"
    browser = fake_playwright.chromium.launch.return_value
    browser.new_context = AsyncMock(side_effect=RuntimeError("context failed"))

    with _Patched(_playwright_patches(executor, fake_playwright)), pytest.raises(RuntimeError, match="context failed"):
        await executor._ensure_session_batch("batch", foreground=False)

    browser.close.assert_awaited()
    fake_playwright.stop.assert_awaited()
    assert "batch" not in executor._sessions


@pytest.mark.asyncio
async def test_batch_start_closes_what_it_opened_when_new_page_fails(executor, fake_playwright):
    """A page that never opens closes the context, the browser, and Playwright."""
    executor._run_mode["batch"] = "batch"
    browser = fake_playwright.chromium.launch.return_value
    context = browser.new_context.return_value
    context.new_page = AsyncMock(side_effect=RuntimeError("page failed"))

    with _Patched(_playwright_patches(executor, fake_playwright)), pytest.raises(RuntimeError, match="page failed"):
        await executor._ensure_session_batch("batch", foreground=False)

    context.close.assert_awaited()
    browser.close.assert_awaited()
    fake_playwright.stop.assert_awaited()
    assert "batch" not in executor._sessions


@pytest.mark.asyncio
async def test_batch_start_closes_what_it_opened_when_bring_to_front_fails(executor, fake_playwright):
    """A failure before the session is stored closes the context, the browser, and Playwright."""
    executor._run_mode["batch"] = "batch"
    browser = fake_playwright.chromium.launch.return_value
    context = browser.new_context.return_value
    page = context.new_page.return_value
    page.bring_to_front = AsyncMock(side_effect=RuntimeError("front failed"))

    with _Patched(_playwright_patches(executor, fake_playwright)), pytest.raises(RuntimeError, match="front failed"):
        await executor._ensure_session_batch("batch", foreground=True)

    context.close.assert_awaited()
    browser.close.assert_awaited()
    fake_playwright.stop.assert_awaited()
    assert "batch" not in executor._sessions


@pytest.mark.asyncio
async def test_observable_start_closes_only_the_new_context_when_new_page_fails(executor, fake_playwright):
    """An observable start closes the new context and leaves the persistent browser running."""
    executor._run_mode["obs"] = "observable"
    browser = fake_playwright.chromium.launch.return_value
    context = browser.new_context.return_value
    context.new_page = AsyncMock(side_effect=RuntimeError("page failed"))

    with _Patched(_playwright_patches(executor, fake_playwright, observable=True)), pytest.raises(RuntimeError, match="page failed"):
        await executor._ensure_session_observable("obs", foreground=False)

    context.close.assert_awaited()
    browser.close.assert_not_awaited()
    fake_playwright.stop.assert_not_awaited()
    assert executor._obs_browser is browser
    assert "obs" not in executor._sessions


@pytest.mark.asyncio
async def test_observable_start_raises_when_the_persistent_browser_is_half_set(executor):
    """A browser without its driver is an error even under ``python -O`` (no bare assert)."""
    executor._obs_browser = AsyncMock()
    executor._obs_browser.is_connected = MagicMock(return_value=True)
    executor._obs_playwright = None
    with pytest.raises(RuntimeError, match="observable browser is not running"):
        await executor._ensure_session_observable("obs", foreground=False)


@pytest.mark.asyncio
async def test_aclose_waits_for_cleanup_runs_closes_even_when_one_fails(executor):
    """A close cleanup_run started holds no lock, so aclose waits for the task itself (KAN-496)."""
    release = asyncio.Event()
    closed: list[str] = []

    async def parked_close(found, *, observable: bool = False) -> None:
        if found == "bad":
            raise RuntimeError("close failed")
        await release.wait()
        closed.append(found)

    executor._sessions.update({"run-1": "bad", "run-2": "good"})
    with patch.object(executor, "_close_session", new=parked_close):
        executor.cleanup_run("run-1")
        executor.cleanup_run("run-2")
        shutdown = asyncio.create_task(executor.aclose())
        for _ in range(5):
            await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        await shutdown
    assert closed == ["good"]


@pytest.mark.asyncio
async def test_a_proxy_that_never_closes_does_not_hold_shutdown(executor, monkeypatch):
    """KAN-690: a client that stopped reading a large answer can hold the guard proxy's close for ever."""
    from operon.executor import browser_native

    release = asyncio.Event()
    monkeypatch.setattr(browser_native, "_SHUTDOWN_STEP_LIMIT_S", 0.1)
    executor._guard_proxy = MagicMock(aclose=release.wait)
    try:
        await asyncio.wait_for(executor.aclose(), timeout=5)
    finally:
        release.set()
        await asyncio.gather(*executor._shutdown_tasks)
