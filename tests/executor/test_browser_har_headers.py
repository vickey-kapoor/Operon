"""KAN-496: a run's HAR and the extra request headers, both off unless set. Fake Playwright, no browser."""

from __future__ import annotations

import asyncio
import json
import os
import threading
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
    assert Path(kwargs["record_har_path"]) == (tmp_path / "har").resolve() / "run-1.har.unclean"
    assert kwargs["record_har_content"] == "embed"  # "omit" leaves out posted text
    assert kwargs["extra_http_headers"] == {"X-Login": LOGIN}
    assert (tmp_path / "har").is_dir()


@pytest.mark.skipif(os.name != "posix", reason="Windows has no owner, group and other bits")
def test_an_existing_har_folder_open_to_others_is_refused(executor, tmp_path, monkeypatch, caplog):
    folder = tmp_path / "har"
    folder.mkdir()
    folder.chmod(0o755)
    monkeypatch.setenv("OPERON_BROWSER_HAR_DIR", str(folder))
    kwargs, _ = executor._context_kwargs("run-1")
    assert "record_har_path" not in kwargs and "chmod 700" in caplog.text
    folder.chmod(0o700)
    kwargs, _ = executor._context_kwargs("run-1")
    assert "record_har_path" in kwargs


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
    # raising=False: on code without the limit these tests must fail for what it does, not for the missing name.
    monkeypatch.setattr(browser_native, "_SHUTDOWN_CLOSE_LIMIT_S", 0.2, raising=False)
    monkeypatch.setattr(browser_native, "_SHUTDOWN_STEP_LIMIT_S", 0.2, raising=False)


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


def _session(*, context_close=None, browser_close=None, profile_lock=None):
    return MagicMock(
        owns_context=True, profile_lock=profile_lock, video_dir=None,
        context=MagicMock(close=context_close or AsyncMock()),
        browser=MagicMock(close=browser_close or AsyncMock()),
        playwright=MagicMock(stop=AsyncMock()),
    )


async def _never() -> None:
    await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_a_stuck_session_does_not_keep_a_healthy_one_from_closing(executor, short_limit):
    release = asyncio.Event()
    healthy = _session()
    executor._sessions.update({"run-1": _session(context_close=release.wait), "run-2": healthy})
    with patch.object(executor, "close_persistent_browser", new=AsyncMock()) as persistent:
        await asyncio.wait_for(executor.aclose(), timeout=5)
    healthy.context.close.assert_awaited_once()  # closing the context is what writes the HAR
    healthy.browser.close.assert_awaited_once()
    persistent.assert_awaited_once()
    await _release_and_drain(executor, release)


@pytest.mark.asyncio
async def test_a_session_stored_while_shutdown_waits_for_the_lock_is_closed_too(executor):
    late = _session()
    async with executor._session_lock:  # a run is starting
        shutdown = asyncio.create_task(executor.aclose())
        for _ in range(5):
            await asyncio.sleep(0)
        executor._sessions["run-1"] = late
    await asyncio.wait_for(shutdown, timeout=5)
    late.context.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_two_stuck_executors_cost_one_limit_before_the_provider_stops(tmp_path, short_limit):
    release = asyncio.Event()
    started: list[float] = []

    class _Stuck:
        async def aclose(self) -> None:
            started.append(asyncio.get_running_loop().time())
            await release.wait()

    provider = MagicMock()
    current_runtime().browser_loop = MagicMock(raw_executor=_Stuck())
    current_runtime().desktop_loop = MagicMock(raw_executor=_Stuck())
    current_runtime().desktop_provider = provider
    closing = asyncio.create_task(loops.close_built_runtime())
    for _ in range(5):
        await asyncio.sleep(0)
    assert len(started) == 2  # the second close does not wait for the first
    provider.stop.assert_not_called()
    release.set()
    await asyncio.wait_for(closing, timeout=5)
    provider.stop.assert_called_once_with()


@pytest.mark.asyncio
async def test_one_deadline_covers_the_sessions_and_the_persistent_browser(executor, monkeypatch):
    monkeypatch.setattr(browser_native, "_SHUTDOWN_CLOSE_LIMIT_S", 1.0, raising=False)
    monkeypatch.setattr(browser_native, "_SHUTDOWN_STEP_LIMIT_S", 0.1, raising=False)
    release = asyncio.Event()
    executor._sessions["run-1"] = _session(context_close=release.wait)
    with patch.object(executor, "close_persistent_browser", new=release.wait):
        started = asyncio.get_running_loop().time()
        await asyncio.wait_for(executor.aclose(), timeout=10)
        # 1.0 s for the sessions and 0.1 s for the browser; two full limits would be 2.0 s.
        assert asyncio.get_running_loop().time() - started < 1.8
        await _release_and_drain(executor, release)


def test_a_process_with_a_stuck_browser_still_ends_and_keeps_the_profile_lock(executor, short_limit):
    """asyncio.run cancels the leftover close once; the steps after it must not wait for ever."""
    lock = MagicMock()
    executor._sessions["run-1"] = _session(context_close=_never, browser_close=_never, profile_lock=lock)
    worker = threading.Thread(target=lambda: asyncio.run(executor.aclose()), daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive()
    lock.release.assert_not_called()


@pytest.mark.asyncio
async def test_a_normal_close_frees_the_profile_lock(executor):
    lock = MagicMock()
    executor._sessions["run-1"] = _session(profile_lock=lock)
    await executor.aclose()
    lock.release.assert_called_once_with()


def _recording_session(executor, recorded: Path, content: str | None, error: Exception | None = None):
    """A session whose context writes ``content`` to its HAR when closed, as Playwright does."""

    async def close() -> None:
        if content is not None:
            recorded.write_text(content, encoding="utf-8")
        if error is not None:
            raise error

    session = _session(context_close=close)
    executor._note_har(session.context, {"record_har_path": str(recorded)})
    return session


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [None, RuntimeError("close failed")])
async def test_the_proxy_password_is_taken_out_of_the_har(executor, tmp_path, error):
    kept = [{"name": "Accept", "value": "text/html"}]
    sent = [*kept, {"name": "Proxy-Authorization", "value": "Basic fake"}, {"name": "proxy-authorization", "value": "x"}]
    har = {"log": {"entries": [{"request": {"headers": sent, "url": "http://a/"}, "note": "caf\u00e9 \ud800"}]}}
    executor._sessions["run-1"] = _recording_session(executor, tmp_path / "run-1.har.unclean", json.dumps(har), error)
    await executor.aclose()
    har["log"]["entries"][0]["request"]["headers"] = kept
    assert json.loads((tmp_path / "run-1.har").read_text(encoding="utf-8")) == har
    assert not (tmp_path / "run-1.har.unclean").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ['{"log": {"entries": [{"Proxy-Authorization', '{"Proxy-Authorization": 1}'])
async def test_a_har_that_cannot_be_cleaned_is_deleted_and_said(executor, tmp_path, caplog, content):
    executor._sessions["run-1"] = _recording_session(executor, tmp_path / "run-1.har.unclean", content)
    await executor.aclose()
    assert not list(tmp_path.glob("run-1.har*"))
    assert "the HAR is deleted" in caplog.text


@pytest.mark.asyncio
async def test_a_failed_start_cleans_its_har_too(executor, tmp_path):
    har = {"log": {"entries": [{"request": {"headers": [{"name": "Proxy-Authorization", "value": "x"}]}}]}}
    session = _recording_session(executor, tmp_path / "run-1.har.unclean", json.dumps(har))
    await executor._close_started_parts(context=session.context)
    assert "Proxy-Authorization" not in (tmp_path / "run-1.har").read_text(encoding="utf-8")


def _slow_har_session(executor, recorded: Path, release: asyncio.Event, error: Exception | None = None):
    """A session whose HAR is written by Playwright's driver, which goes on when the close's caller is cancelled."""
    har = {"log": {"entries": [{"request": {"headers": [{"name": "Proxy-Authorization", "value": "x"}]}}]}}
    closing = asyncio.Event()

    async def write() -> None:
        await release.wait()
        recorded.write_text(json.dumps(har), encoding="utf-8")
        if error is not None:
            raise error

    async def close() -> None:
        closing.set()
        await asyncio.shield(asyncio.ensure_future(write()))

    session = _session(context_close=close)
    executor._note_har(session.context, {"record_har_path": str(recorded)})
    return session, closing


@pytest.mark.asyncio
async def test_a_cancelled_close_still_cleans_the_har(executor, tmp_path):
    release = asyncio.Event()
    session, closing = _slow_har_session(executor, tmp_path / "run-1.har.unclean", release)
    executor._sessions["run-1"] = session
    ending = asyncio.create_task(executor.aclose_run("run-1"))
    await asyncio.wait_for(closing.wait(), timeout=5)
    ending.cancel()
    asyncio.get_running_loop().call_later(0.05, release.set)
    with pytest.raises(asyncio.CancelledError):
        await ending
    assert [p.name for p in tmp_path.glob("run-1.har*")] == ["run-1.har"]
    assert "Proxy-Authorization" not in (tmp_path / "run-1.har").read_text(encoding="utf-8")
    session.browser.close.assert_awaited_once()
    session.playwright.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_har_close_that_outlives_the_limit_is_still_cleaned_at_shutdown(
    executor, tmp_path, short_limit, caplog
):
    release = asyncio.Event()
    session, closing = _slow_har_session(
        executor, tmp_path / "run-1.har.unclean", release, RuntimeError("late close error")
    )
    executor._sessions["run-1"] = session
    ending = asyncio.create_task(executor.aclose_run("run-1"))
    await asyncio.wait_for(closing.wait(), timeout=5)
    ending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(ending, timeout=5)
    session.playwright.stop.assert_awaited_once()
    assert not list(tmp_path.glob("run-1.har*"))
    with patch.object(browser_native, "_SHUTDOWN_CLOSE_LIMIT_S", 5.0):
        asyncio.get_running_loop().call_later(0.05, release.set)
        await asyncio.wait_for(executor.aclose(), timeout=10)
    assert [p.name for p in tmp_path.glob("run-1.har*")] == ["run-1.har"]
    assert caplog.text.count("background browser close error: late close error") == 1
