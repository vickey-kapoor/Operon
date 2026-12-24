"""KAN-496: a run's HAR and the extra request headers, both off unless set. Fake Playwright, no browser."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from operon.api.runtime import loops
from operon.core import secret_text
from operon.core.runtime import current_runtime
from operon.core.settings import Settings, startup_problems
from operon.executor import browser_native
from operon.executor.browser_native import NativeBrowserExecutor

LOGIN = "admin:fake-pass-496"


@pytest.fixture()
def executor(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("OPERON_DESKTOP_ARTIFACTS_ROOT", str(tmp_path / "desktop"))
    return NativeBrowserExecutor(artifact_dir=tmp_path / "artifacts", headless=True, record_video=False)


def test_both_are_off_by_default(executor, monkeypatch):
    monkeypatch.delenv("OPERON_BROWSER_HAR_DIR", raising=False)
    monkeypatch.delenv("OPERON_BROWSER_EXTRA_HEADERS", raising=False)
    kwargs, _ = executor._context_kwargs("run-1")
    assert not {"record_har_path", "record_har_content", "extra_http_headers"} & set(kwargs)


def test_the_context_records_the_har_and_sends_the_headers(executor, tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_HAR_DIR", str(tmp_path / "har"))
    monkeypatch.setenv("OPERON_BROWSER_EXTRA_HEADERS", json.dumps({"X-Login": LOGIN}))
    kwargs, _ = executor._context_kwargs("run-1")
    assert Path(kwargs["record_har_path"]) == (tmp_path / "har").resolve() / "run-1.har"
    assert kwargs["record_har_content"] == "embed"  # "omit" leaves out posted text
    assert kwargs["extra_http_headers"] == {"X-Login": LOGIN}
    assert (tmp_path / "har").is_dir()


@pytest.mark.parametrize("shared", ["runs", "artifacts", "desktop"])
def test_a_har_folder_among_the_run_files_is_refused(executor, tmp_path, monkeypatch, shared, caplog):
    monkeypatch.setenv("OPERON_BROWSER_HAR_DIR", str(tmp_path / shared / "har"))
    kwargs, _ = executor._context_kwargs("run-1")
    assert "record_har_path" not in kwargs
    assert "OPERON_BROWSER_HAR_DIR" in caplog.text


@pytest.mark.parametrize("raw", [
    "not json", '["a"]', '{"X-A": 1}', '{"X-A": "a\\nb"}', '{"X-\\rA": "b"}', '{"": "b"}',
])
def test_a_bad_header_setting_stops_startup_without_showing_it(raw):
    settings = Settings.from_env({"OPERON_BROWSER_EXTRA_HEADERS": raw.replace("b", "hidden-value-b")})
    errors, _ = startup_problems(settings)
    assert any("OPERON_BROWSER_EXTRA_HEADERS" in error for error in errors)
    assert not any("hidden-value" in error for error in errors)
    assert settings.browser_extra_headers == {}


def test_header_values_are_hidden_in_saved_settings_and_masked(monkeypatch):
    raw = json.dumps({"X-Login": LOGIN, "X-Short": "1"})
    monkeypatch.setenv("OPERON_BROWSER_EXTRA_HEADERS", raw)
    saved = Settings.from_env({"OPERON_BROWSER_EXTRA_HEADERS": raw}).effective()
    assert saved["OPERON_BROWSER_EXTRA_HEADERS"] == "<set>"
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    masked = secret_text.default_masker().mask(f"sent {LOGIN} in step 1")
    assert LOGIN not in masked
    assert "step 1" in masked  # a short value is not a needle


@pytest.mark.asyncio
async def test_shutdown_waits_for_a_close_already_running(executor):
    """``operon run`` sees the run done before its own close ends; the shutdown must not overtake it."""
    release = asyncio.Event()
    closed: list[str] = []

    async def slow_close(session, *, observable: bool = False) -> None:
        await release.wait()
        closed.append("context")

    executor._sessions["run-1"] = MagicMock()
    with patch.object(executor, "_close_session", new=slow_close), \
         patch.object(executor, "close_persistent_browser", new=AsyncMock()):
        ending = asyncio.create_task(executor.aclose_run("run-1"))
        await asyncio.sleep(0)
        shutdown = asyncio.create_task(executor.aclose())
        for _ in range(5):
            await asyncio.sleep(0)
        assert not shutdown.done()
        release.set()
        await asyncio.gather(ending, shutdown)
    assert closed == ["context"]


@pytest.fixture()
def short_limit(monkeypatch):
    # The closes under test never finish on their own, so any limit ends the wait; 0.2 s leaves room for a slow CI.
    monkeypatch.setattr(browser_native, "_SHUTDOWN_CLOSE_LIMIT_S", 0.2)


async def _release_and_drain(executor, release: asyncio.Event) -> None:
    release.set()
    leftover = executor._shutdown_tasks | executor._close_tasks
    if leftover:
        await asyncio.wait_for(asyncio.gather(*leftover), timeout=5)


@pytest.mark.asyncio
async def test_shutdown_goes_on_when_a_close_task_never_finishes(executor, short_limit, caplog):
    release = asyncio.Event()

    async def stuck_close(session, *, observable: bool = False) -> None:
        await release.wait()

    executor._sessions["run-1"] = MagicMock()
    with patch.object(executor, "_close_session", new=stuck_close), \
         patch.object(executor, "close_persistent_browser", new=AsyncMock()) as persistent:
        executor.cleanup_run("run-1")
        await asyncio.wait_for(executor.aclose(), timeout=5)
        assert "going on without it" in caplog.text
        persistent.assert_awaited_once()
        assert executor._shutdown_tasks  # still referenced, not cancelled
        assert not any(task.cancelled() or task.done() for task in executor._shutdown_tasks)
        await _release_and_drain(executor, release)


@pytest.mark.asyncio
async def test_shutdown_goes_on_when_the_session_lock_is_never_released(executor, short_limit, caplog):
    release = asyncio.Event()
    async with executor._session_lock:
        with patch.object(executor, "close_persistent_browser", new=AsyncMock()) as persistent:
            await asyncio.wait_for(executor.aclose(), timeout=5)
        persistent.assert_awaited_once()
        assert "the run sessions" in caplog.text
    await _release_and_drain(executor, release)


@pytest.mark.asyncio
async def test_shutdown_goes_on_when_the_persistent_browser_never_closes(executor, short_limit, caplog):
    release = asyncio.Event()
    with patch.object(executor, "close_persistent_browser", new=release.wait):
        await asyncio.wait_for(executor.aclose(), timeout=5)
        assert "the persistent browser" in caplog.text
        await _release_and_drain(executor, release)


@pytest.mark.asyncio
async def test_a_cancelled_shutdown_cancels_the_close_it_was_waiting_for(executor):
    release = asyncio.Event()
    with patch.object(executor, "close_persistent_browser", new=release.wait):
        shutdown = asyncio.create_task(executor.aclose())
        for _ in range(10):
            await asyncio.sleep(0)
        (closing,) = executor._shutdown_tasks
        shutdown.cancel()
        with pytest.raises(asyncio.CancelledError):
            await shutdown
        assert closing.cancelled()


@pytest.mark.asyncio
async def test_a_stuck_browser_close_does_not_keep_the_desktop_provider_running(executor, short_limit):
    release = asyncio.Event()
    provider = MagicMock()
    current_runtime().browser_loop = MagicMock(raw_executor=executor)
    current_runtime().desktop_provider = provider

    async def stuck_close(session, *, observable: bool = False) -> None:
        await release.wait()

    executor._sessions["run-1"] = MagicMock()
    with patch.object(executor, "_close_session", new=stuck_close), \
         patch.object(executor, "close_persistent_browser", new=AsyncMock()):
        await asyncio.wait_for(loops.close_built_runtime(), timeout=5)
        provider.stop.assert_called_once_with()
        await _release_and_drain(executor, release)
