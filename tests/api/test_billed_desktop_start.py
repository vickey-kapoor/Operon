"""KAN-80 (Codex on #508): shutdown waits for a pending billed start, and reads never start one."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from operon.api import frontdoor
from operon.api.frontdoor import FrontDoorError
from operon.api.routes import desktop as routes
from operon.api.runtime import loops
from operon.core.runtime import current_runtime
from operon.environments.base import EnvironmentProvider, ProviderCheck
from operon.models.common import RunStatus, RunTaskRequest
from operon.store.run_store import FileBackedRunStore


class BilledProvider(EnvironmentProvider):
    name = "fake-billed"
    summary = "A billed test machine."
    billed = True

    def __init__(self, *, fail: bool = False, slow: bool = False) -> None:
        self.calls: list[str] = []
        self.fail, self.slow = fail, slow
        self.entered, self.release = threading.Event(), threading.Event()

    def platform(self) -> str:
        return "windows"

    def check(self) -> ProviderCheck:
        self.calls.append("check")
        return ProviderCheck(ok=True, problems=())

    def start(self) -> None:
        self.calls.append("start")
        self.entered.set()
        if self.slow:
            assert self.release.wait(10)
        if self.fail:
            raise RuntimeError("az vm start failed")

    def build_executor(self):
        return SimpleNamespace()

    def stop(self) -> None:
        self.calls.append("stop")


@pytest.fixture(autouse=True)
def _clean_runtime(monkeypatch):
    runtime = current_runtime()
    for field in ("desktop_provider", "desktop_loop", "desktop_starting", "desktop_start_task",
                  "browser_loop"):
        monkeypatch.setattr(runtime, field, None)
    monkeypatch.setenv("OPERON_ENVIRONMENT", "fake-billed")


def _use(monkeypatch, provider) -> None:
    monkeypatch.setattr(loops, "get_provider", lambda: provider)


# ── shutdown ────────────────────────────────────────────────────


async def test_shutdown_during_a_slow_start_waits_then_stops_the_machine(monkeypatch):
    provider = BilledProvider(slow=True)
    _use(monkeypatch, provider)
    request = asyncio.ensure_future(loops.ensure_desktop_provider())
    await asyncio.to_thread(provider.entered.wait, 5)
    closing = asyncio.ensure_future(loops.close_built_runtime())
    await asyncio.sleep(0.1)
    assert not closing.done() and "stop" not in provider.calls  # it waits for the start
    provider.release.set()
    await asyncio.wait_for(closing, 5)
    await request
    assert provider.calls == ["check", "start", "stop"]


async def test_shutdown_after_a_failed_start_still_stops_the_machine(monkeypatch):
    provider = BilledProvider(fail=True)
    _use(monkeypatch, provider)
    with pytest.raises(RuntimeError, match="az vm start failed"):
        await loops.ensure_desktop_provider()
    await loops.close_built_runtime()
    assert provider.calls == ["check", "start", "stop"]


async def test_a_start_that_outlasts_the_shutdown_wait_warns_loudly(monkeypatch, capsys, caplog):
    provider = BilledProvider(slow=True)
    _use(monkeypatch, provider)
    monkeypatch.setattr(loops, "START_WAIT_AT_SHUTDOWN_S", 0.05)
    request = asyncio.ensure_future(loops.ensure_desktop_provider())
    await asyncio.to_thread(provider.entered.wait, 5)
    with caplog.at_level("ERROR"):
        await loops.close_built_runtime()
    assert provider.calls[-1] == "stop"  # stopped anyway
    assert "still starting at shutdown" in capsys.readouterr().err
    assert "still starting at shutdown" in caplog.text
    provider.release.set()
    await request


# ── reads never start a billed machine ──────────────────────────


@pytest.fixture
def saved_desktop_run(monkeypatch, tmp_path):
    def make_store(environment=None):
        return FileBackedRunStore(tmp_path / "runs", environment=environment)

    monkeypatch.setattr(loops, "FileBackedRunStore", make_store)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(frontdoor, "stored_environment", lambda run_id: "desktop")
    store = make_store("desktop")
    record = store.create_run("Open Notepad")
    return record.run_id, store


async def test_status_and_report_of_a_saved_desktop_run_never_start_the_provider(monkeypatch, saved_desktop_run):
    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.SUCCEEDED)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    assert (await frontdoor.run_status(run_id))["status"] == "succeeded"
    assert (await frontdoor.build_report(run_id))["run_id"] == run_id
    assert (await routes.desktop_get_run(run_id)).run_id == run_id
    assert provider.calls == [] and current_runtime().desktop_provider is None


async def test_an_unknown_desktop_run_is_a_404_that_never_starts_the_provider(monkeypatch, saved_desktop_run):
    provider = BilledProvider()
    _use(monkeypatch, provider)
    with pytest.raises(FrontDoorError):
        await frontdoor.run_status("nope")
    with pytest.raises(FrontDoorError):
        await frontdoor.build_report("nope")
    with pytest.raises(Exception, match="404|not found"):
        await routes.desktop_get_run("nope")
    assert provider.calls == []


async def test_a_desktop_run_start_still_starts_the_provider(monkeypatch):
    provider = BilledProvider()
    _use(monkeypatch, provider)

    class _Loop:
        async def start_run(self, request):
            return "started"

    monkeypatch.setattr(routes, "get_desktop_agent_loop", lambda: _Loop())
    assert await routes.desktop_run_task(RunTaskRequest(intent="x")) == "started"
    assert provider.calls == ["check", "start"]
