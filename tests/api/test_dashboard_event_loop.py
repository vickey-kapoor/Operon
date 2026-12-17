"""Observer dashboard and desktop cleanup must not block the API event loop (KAN-192)."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from operon.api.routes.desktop import desktop_cleanup
from operon.api.routes.observer import (
    observer_export_run,
    observer_run,
    observer_runs,
    observer_usage,
)
from operon.models.common import CleanupRequest

# 0.2s is many 0.01s loop turns. A call that blocks the loop lets the sibling
# run only after release is already set, so that sibling records zero ticks.
_HOLD_S = 0.2


def _blocking(result: Any) -> tuple[Callable[..., Any], list[int], threading.Event, threading.Event]:
    """Record the worker thread, then wait until a daemon thread ends the hold."""
    calls: list[int] = []
    entered = threading.Event()
    release = threading.Event()

    def call(*_args: object, **_kwargs: object) -> Any:
        calls.append(threading.get_ident())
        entered.set()
        release.wait(5)
        return result

    def let_go() -> None:
        entered.wait(5)
        time.sleep(_HOLD_S)
        release.set()

    threading.Thread(target=let_go, daemon=True).start()
    return call, calls, entered, release


async def _ticks_while_blocked(entered: threading.Event, release: threading.Event) -> int:
    """Count loop turns only after the slow call has entered and before it is released."""
    ticks = 0
    while not entered.is_set():
        await asyncio.sleep(0.01)
    while not release.is_set():
        ticks += 1
        await asyncio.sleep(0.01)
    return ticks


async def _off_the_loop(
    calls: list[int],
    entered: threading.Event,
    release: threading.Event,
    drive: Callable[[], Awaitable[Any]],
) -> Any:
    loop_thread = threading.get_ident()
    counting = asyncio.create_task(_ticks_while_blocked(entered, release))
    try:
        result = await drive()
        ticks = await asyncio.wait_for(counting, 5)
    finally:
        if not counting.done():
            counting.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await counting
    assert ticks >= 1
    assert calls
    assert all(thread_id != loop_thread for thread_id in calls)
    return result


def _skip_browser_reconcile(monkeypatch: pytest.MonkeyPatch) -> None:
    """A desktop-held run with no page URL skips reconcile and the live browser URL."""
    monkeypatch.setattr("operon.api.routes.observer.desktop_loop_holds_run", lambda _run_id: True)
    monkeypatch.setattr("operon.api.routes.observer._executor_of_run", lambda _run_id: object())


async def test_run_list_stays_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    call, calls, entered, release = _blocking([])
    monkeypatch.setattr("operon.api.routes.observer.list_runs", call)
    result = await _off_the_loop(calls, entered, release, lambda: observer_runs(limit=20))
    assert result == {"runs": []}
    assert len(calls) == 2


async def test_one_run_snapshot_stays_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    _skip_browser_reconcile(monkeypatch)
    call, calls, entered, release = _blocking({"run": {"run_id": "run-1"}})
    monkeypatch.setattr("operon.api.routes.observer.load_run_snapshot", call)
    result = await _off_the_loop(calls, entered, release, lambda: observer_run("run-1"))
    assert result["run"]["run_id"] == "run-1"
    assert result["run"]["current_url"] is None


async def test_usage_dashboard_stays_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    call, calls, entered, release = _blocking({"summary": {}, "runs": []})
    monkeypatch.setattr("operon.api.routes.observer.usage_dashboard", call)
    result = await _off_the_loop(calls, entered, release, lambda: observer_usage(limit=10))
    assert result == {"summary": {}, "runs": []}


async def test_zip_export_stays_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"PK\x03\x04"
    call, calls, entered, release = _blocking(payload)
    monkeypatch.setattr("operon.api.routes.observer.build_run_bundle", call)
    result = await _off_the_loop(calls, entered, release, lambda: observer_export_run("run-1", raw=False))
    assert result.body == payload
    assert result.media_type == "application/zip"


async def test_desktop_cleanup_stays_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    call, calls, entered, release = _blocking(2)
    monkeypatch.setattr(
        "operon.api.routes.desktop.get_desktop_agent_loop",
        lambda: SimpleNamespace(executor=SimpleNamespace(cleanup_run=call)),
    )
    result = await _off_the_loop(
        calls, entered, release, lambda: desktop_cleanup(CleanupRequest(run_id="run-1"))
    )
    assert result.closed_count == 2


async def test_missing_run_snapshot_is_http_404(monkeypatch: pytest.MonkeyPatch) -> None:
    _skip_browser_reconcile(monkeypatch)

    def missing(_run_id: str) -> dict[str, Any]:
        raise FileNotFoundError("run-1")

    monkeypatch.setattr("operon.api.routes.observer.load_run_snapshot", missing)
    with pytest.raises(HTTPException) as caught:
        await observer_run("run-1")
    assert caught.value.status_code == 404


async def test_missing_zip_export_is_http_404(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_run_id: str, *, raw: bool = False) -> bytes:
        raise FileNotFoundError("run-1")

    monkeypatch.setattr("operon.api.routes.observer.build_run_bundle", missing)
    with pytest.raises(HTTPException) as caught:
        await observer_export_run("run-1", raw=False)
    assert caught.value.status_code == 404
