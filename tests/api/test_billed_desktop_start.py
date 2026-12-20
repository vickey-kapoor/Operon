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

    from operon.models.common import RunResponse, RunStatus

    started = RunResponse(run_id="r1", status=RunStatus.PENDING, intent="x", step_count=0)

    class _Loop:
        executor = None

        async def start_run(self, request):
            return started

    monkeypatch.setattr(routes, "get_desktop_agent_loop", lambda: _Loop())
    assert await routes.desktop_run_task(RunTaskRequest(intent="x")) == started
    assert provider.calls == ["check", "start"]


@pytest.mark.parametrize("pending", [
    {"fingerprint": "f1", "gate": "trust", "category": "purchase", "verdict": "confirm", "reason": "Buying something"},
    {"fingerprint": "f2", "gate": "confidence", "reason": "Not sure about this click"},
    {"dialog_kind": "confirm", "dialog_message": "Leave the page?", "reason": "A page asks a question"},
    None,
])
async def test_a_paused_desktop_run_shows_its_saved_question_after_a_restart_without_starting_the_machine(
    monkeypatch, saved_desktop_run, pending, tmp_path
):
    from operon.models.state import PendingApproval
    from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

    run_id, store = saved_desktop_run
    record = await store.get_run(run_id)
    record.status = RunStatus.WAITING_FOR_USER
    record.hitl_message = "Please look"
    record.pending_approval = PendingApproval(**pending) if pending else None
    await store.save_state(record)

    # What a loop that was alive before the restart would say (it restores from the same file).
    loop, _ = build_loop(monkeypatch, tmp_path / "other", [CLICK_SAVE])
    before = frontdoor._waiting(loop, record.model_copy(deep=True))

    # A restart: nothing is held in memory, no desktop loop is built, and the provider is billed.
    monkeypatch.setattr(loops, "FileBackedRunStore", lambda environment=None: FileBackedRunStore(
        tmp_path / "runs", environment=environment))
    provider = BilledProvider()
    _use(monkeypatch, provider)
    status = await frontdoor.run_status(run_id)
    assert status["waiting"] == before
    assert status["waiting"] is not None and status["waiting"]["reason"]
    assert provider.calls == []


# ── a finished run never starts a billed machine (Codex round 3) ──


TERMINAL_STATUSES = [RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED]


@pytest.mark.parametrize("final", TERMINAL_STATUSES)
async def test_stopping_a_finished_desktop_run_never_starts_the_provider(monkeypatch, saved_desktop_run, final):
    from unittest.mock import AsyncMock

    from operon.models.common import StopRunRequest

    run_id, store = saved_desktop_run
    await store.set_status(run_id, final)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    monkeypatch.setattr(frontdoor._tasks, "cancel_auto_run", AsyncMock())
    monkeypatch.setattr(frontdoor._tasks, "cleanup_cancelled_run", AsyncMock())
    assert (await routes.desktop_stop_run(StopRunRequest(run_id=run_id))).status is final
    assert (await routes.desktop_stop_run_by_id(run_id))["status"] == final.value
    assert (await frontdoor.stop(run_id))["status"] == final.value
    assert provider.calls == [] and current_runtime().desktop_provider is None


async def test_stopping_an_unknown_desktop_run_never_starts_the_provider(monkeypatch, saved_desktop_run):
    from fastapi import HTTPException

    from operon.models.common import StopRunRequest

    provider = BilledProvider()
    _use(monkeypatch, provider)
    with pytest.raises(HTTPException):
        await routes.desktop_stop_run(StopRunRequest(run_id="nope"))
    with pytest.raises(FrontDoorError):
        await frontdoor.stop("nope")
    assert provider.calls == []


async def test_stopping_a_running_desktop_run_of_this_process_cancels_it_and_closes_its_apps(monkeypatch, saved_desktop_run):
    from unittest.mock import AsyncMock

    from operon.models.common import StopRunRequest

    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.RUNNING)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    await loops.ensure_desktop_provider()  # this process started the machine for an earlier request
    cleaned = AsyncMock()
    loop = SimpleNamespace(run_store=store, _cleanup_completed_run=cleaned, executor=None)
    monkeypatch.setattr(routes, "get_desktop_agent_loop", lambda: loop)
    assert (await routes.desktop_stop_run(StopRunRequest(run_id=run_id))).status is RunStatus.CANCELLED
    assert provider.calls == ["check", "start"]
    cleaned.assert_awaited_once_with(run_id)

    # the front door does the same for a running run
    await store.set_status(run_id, RunStatus.RUNNING)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: loop)
    monkeypatch.setattr(frontdoor._tasks, "cancel_auto_run", AsyncMock())
    monkeypatch.setattr(frontdoor._tasks, "cleanup_cancelled_run", AsyncMock())
    assert (await frontdoor.stop(run_id))["status"] == "cancelled"
    assert provider.calls == ["check", "start"]  # started once, already up


@pytest.mark.parametrize("call", [
    lambda run_id: frontdoor.approve(run_id),
    lambda run_id: frontdoor.decline(run_id, "no"),
    lambda run_id: frontdoor.pause(run_id),
    lambda run_id: frontdoor.take_over(run_id),
    lambda run_id: frontdoor.hand_back(run_id),
    lambda run_id: frontdoor.user_input(run_id, {"input_type": "click"}),
    lambda run_id: frontdoor.resume_interrupted(run_id),
])
async def test_front_door_controls_refuse_a_finished_run_without_starting_the_provider(
    monkeypatch, saved_desktop_run, call
):
    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.FAILED)
    record = await store.get_run(run_id)
    record.in_takeover = True  # even a stale takeover flag on a finished run does not start a machine
    record.stop_reason = None
    await store.save_state(record)
    monkeypatch.setattr(frontdoor, "get_settings", lambda: SimpleNamespace(checkpoints=True))
    provider = BilledProvider()
    _use(monkeypatch, provider)
    with pytest.raises(FrontDoorError):
        await call(run_id)
    assert provider.calls == []


async def test_resume_interrupted_of_an_interrupted_run_still_starts_the_provider(monkeypatch, saved_desktop_run):
    from operon.models.common import StopReason

    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.FAILED)
    record = await store.get_run(run_id)
    record.stop_reason = StopReason.INTERRUPTED
    await store.save_state(record)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    monkeypatch.setattr(frontdoor, "get_settings", lambda: SimpleNamespace(checkpoints=True))
    seen = []

    async def resume(loop, rid):
        seen.append(rid)

    monkeypatch.setattr(frontdoor._tasks, "resume_interrupted_and_schedule", resume)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: SimpleNamespace(run_store=store, executor=None))
    monkeypatch.setattr(frontdoor._ws_stream, "set_active_run", lambda *a, **k: None)
    await frontdoor.resume_interrupted(run_id)
    assert seen == [run_id] and provider.calls == ["check", "start"]


async def test_desktop_routes_that_need_a_live_run_refuse_a_finished_one_without_starting(
    monkeypatch, saved_desktop_run
):
    from fastapi import HTTPException

    from operon.models.common import ResumeRequest, StepRequest

    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.SUCCEEDED)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    monkeypatch.setattr(routes, "require_checkpoints", lambda: None)
    assert (await routes.desktop_step_run(StepRequest(run_id=run_id))).status is RunStatus.SUCCEEDED
    with pytest.raises(HTTPException) as resume:
        await routes.desktop_resume_run(ResumeRequest(run_id=run_id))
    assert resume.value.status_code == 404
    with pytest.raises(HTTPException) as again:
        await routes.desktop_resume_interrupted(run_id)
    assert again.value.status_code == 404
    assert provider.calls == []


async def test_desktop_cleanup_with_nothing_started_never_starts_the_provider(monkeypatch):
    from operon.models.common import CleanupRequest

    provider = BilledProvider()
    _use(monkeypatch, provider)
    result = await routes.desktop_cleanup(CleanupRequest(run_id="run-1"))
    assert result.closed_count == 0 and provider.calls == []


# ── Codex on #508, round 4 ──────────────────────────────────────


async def test_a_stop_after_a_restart_loads_the_saved_run_into_the_driving_loops_own_store(
    monkeypatch, saved_desktop_run, tmp_path
):
    """The loop built after a restart has its own, empty store: set_status needs the run loaded first."""
    from unittest.mock import AsyncMock

    from operon.models.common import StopRunRequest

    run_id, creator = saved_desktop_run
    await creator.set_status(run_id, RunStatus.RUNNING)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    await loops.ensure_desktop_provider()  # the machine was started in this process: the driving loop path
    fresh = FileBackedRunStore(tmp_path / "runs", environment="desktop")  # not the store that created it
    assert not fresh.holds_run(run_id)
    cleaned = AsyncMock()
    loop = SimpleNamespace(run_store=fresh, _cleanup_completed_run=cleaned, executor=None)
    monkeypatch.setattr(routes, "get_desktop_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: loop)
    monkeypatch.setattr(frontdoor._tasks, "cancel_auto_run", AsyncMock())
    monkeypatch.setattr(frontdoor._tasks, "cleanup_cancelled_run", AsyncMock())

    assert (await routes.desktop_stop_run(StopRunRequest(run_id=run_id))).status is RunStatus.CANCELLED
    saved = await FileBackedRunStore(tmp_path / "runs", environment="desktop").get_run(run_id)
    assert saved is not None and saved.status is RunStatus.CANCELLED
    cleaned.assert_awaited_once_with(run_id)

    # and the same through the front door, with another fresh driving store
    second = FileBackedRunStore(tmp_path / "runs", environment="desktop")
    await creator.set_status(run_id, RunStatus.RUNNING)  # (the creator's cached copy is already cancelled: no-op)
    other = FileBackedRunStore(tmp_path / "runs2", environment="desktop")
    rec = other.create_run("again")
    await other.set_status(rec.run_id, RunStatus.RUNNING)
    driving = FileBackedRunStore(tmp_path / "runs2", environment="desktop")
    monkeypatch.setattr(loops, "FileBackedRunStore", lambda environment=None: FileBackedRunStore(
        tmp_path / "runs2", environment=environment))
    monkeypatch.setattr(frontdoor, "stored_environment", lambda r: "desktop")
    loop2 = SimpleNamespace(run_store=driving, executor=None)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: loop2)
    assert not driving.holds_run(rec.run_id) and second is not None
    assert (await frontdoor.stop(rec.run_id))["status"] == "cancelled"
    assert (await FileBackedRunStore(tmp_path / "runs2", environment="desktop").get_run(rec.run_id)).status is (
        RunStatus.CANCELLED)


async def test_stepping_an_unknown_desktop_run_is_a_404_that_never_starts_the_provider(
    monkeypatch, saved_desktop_run
):
    from fastapi import HTTPException

    from operon.models.common import StepRequest

    provider = BilledProvider()
    _use(monkeypatch, provider)
    with pytest.raises(HTTPException) as caught:
        await routes.desktop_step_run(StepRequest(run_id="nope"))
    assert caught.value.status_code == 404 and provider.calls == []


@pytest.mark.parametrize("call", [
    lambda: frontdoor.approve("nope"),
    lambda: frontdoor.decline("nope"),
    lambda: frontdoor.pause("nope"),
    lambda: frontdoor.take_over("nope"),
    lambda: frontdoor.hand_back("nope"),
    lambda: frontdoor.user_input("nope", {}),
    lambda: frontdoor.stop("nope"),
    lambda: frontdoor.resume_interrupted("nope"),
])
async def test_no_front_door_control_starts_the_provider_for_an_unknown_run(monkeypatch, saved_desktop_run, call):
    provider = BilledProvider()
    _use(monkeypatch, provider)
    monkeypatch.setattr(frontdoor, "get_settings", lambda: SimpleNamespace(checkpoints=True))
    with pytest.raises(FrontDoorError):
        await call()
    assert provider.calls == []


# ── a provider that may still bill is never dropped (Codex round 5) ──


def _azure_env(monkeypatch, tmp_path) -> None:
    known = tmp_path / "known_hosts"
    known.write_text("operon-desktop ssh-ed25519 AAAA\n")
    for name, value in {
        "OPERON_ENVIRONMENT": "azure-vm",
        "OPERON_AZURE_VM_NAME": "operon-desktop",
        "OPERON_AZURE_RESOURCE_GROUP": "operon-bench",
        "OPERON_AZURE_SSH_USER": "operon",
        "OPERON_AZURE_SSH_KNOWN_HOSTS": str(known),
        "OPERON_AZURE_LOCAL_PORT": "0",
    }.items():
        monkeypatch.setenv(name, value)


def _azure(fake):
    from operon.environments.azure_vm import AzureVmProvider

    return AzureVmProvider(
        runner=fake, popen=fake.popen, wait_guest=fake.wait_guest, sleep=fake.sleeps.append,
        which=lambda name: name, port_picker=lambda: 49321,
    )


async def test_a_failed_start_with_a_failed_cleanup_is_never_replaced_while_it_may_bill(
    monkeypatch, tmp_path, capsys
):
    from tests.environments.test_azure_vm import Fake

    _azure_env(monkeypatch, tmp_path)
    first = Fake(ssh_rc=1, deallocate_rc=1)  # guest init fails, then the deallocate is denied
    second = Fake(initial_state="VM running")  # a replacement would see the VM up and never deallocate it
    built = []

    def get_provider():
        built.append(1)
        return _azure(first if len(built) == 1 else second)

    monkeypatch.setattr(loops, "get_provider", get_provider)
    with pytest.raises(Exception, match="DEALLOCATE FAILED"):
        await loops.ensure_desktop_provider()

    def deallocs(fake):
        return [c for c in fake.calls if c[1:3] == ["vm", "deallocate"]]

    assert len(deallocs(first)) == 1

    # The next request: the old one is retried, fails again, and nothing replaces it.
    with pytest.raises(RuntimeError, match="may still be billing"):
        await loops.ensure_desktop_provider()
    assert len(built) == 1 and len(deallocs(first)) == 2 and second.calls == []
    assert "could NOT be stopped" in capsys.readouterr().err

    # Shutdown tries once more and, still failing, says so loudly.
    await loops.close_built_runtime()
    assert len(deallocs(first)) == 3
    assert "may still be billing" in capsys.readouterr().err

    current_runtime().shutting_down = False  # the test models a later start of the same process
    # Once the deallocate works, the next request stops the old VM and only then builds a new provider.
    first.deallocate_rc = 0
    await loops.ensure_desktop_provider()
    assert len(deallocs(first)) == 4 and len(built) == 2
    assert current_runtime().desktop_starting is not None  # the new provider is the one now tracked


# ── a Cloud PC whose power-off failed stays owed (Codex round 6) ──


def _w365_after_a_failed_start(monkeypatch):
    import httpx

    from operon.environments.windows365 import GraphCloudPc, Windows365Provider
    from tests.environments.test_windows365 import (
        GRAPH_TOKEN,
        FakeGraph,
        GuestUnavailableError,
        configure,
    )

    fake = FakeGraph(status=202, off_status=500)

    def never(*args, **kwargs):
        raise GuestUnavailableError("did not start")

    configure(monkeypatch, power=True)
    graph = GraphCloudPc(GRAPH_TOKEN, transport=httpx.MockTransport(fake))
    return Windows365Provider(graph=graph, wait=never, start_timeout_s=1), fake


def _off_count(fake) -> int:
    return [r.url.path.rsplit("/", 1)[-1] for r in fake.requests].count("powerOff")


async def test_a_failed_power_off_keeps_the_provider_and_blocks_a_replacement(monkeypatch):
    first, fake = _w365_after_a_failed_start(monkeypatch)
    built = []

    def get_provider():
        built.append(1)
        return first

    monkeypatch.setattr(loops, "get_provider", get_provider)
    monkeypatch.setenv("OPERON_ENVIRONMENT", "windows365")
    with pytest.raises(RuntimeError, match="did not start"):
        await loops.ensure_desktop_provider()
    assert _off_count(fake) == 1
    with pytest.raises(RuntimeError, match="may still be billing"):
        await loops.ensure_desktop_provider()
    assert len(built) == 1 and _off_count(fake) == 2  # retried, kept, no replacement
    assert current_runtime().desktop_starting is first

    fake.off_status = None  # Graph recovers: the next request stops it for real, then builds a new one
    with pytest.raises(RuntimeError, match="did not start"):
        await loops.ensure_desktop_provider()
    assert _off_count(fake) == 4 and len(built) == 2  # 3rd stopped the old one; 4th cleans the new failed start


async def test_shutdown_retries_the_failed_power_off(monkeypatch):
    first, fake = _w365_after_a_failed_start(monkeypatch)
    monkeypatch.setattr(loops, "get_provider", lambda: first)
    monkeypatch.setenv("OPERON_ENVIRONMENT", "windows365")
    with pytest.raises(RuntimeError):
        await loops.ensure_desktop_provider()
    fake.off_status = None
    await loops.close_built_runtime()
    assert _off_count(fake) == 2 and not first._started and not first._powered_on


# ── nothing starts a billed machine once shutdown began (verifier on #508) ──


class _SlowStopProvider(BilledProvider):
    """A failed start whose cleanup is retried and takes a while (a slow deallocate)."""

    def __init__(self, tag: str, *, slow_stop: float = 0.0, events=None) -> None:
        super().__init__()
        self.tag, self.slow_stop, self.events = tag, slow_stop, events

    def start(self) -> None:
        self.events.append((self.tag, "start"))

    def stop(self) -> None:
        import time

        self.events.append((self.tag, "stop-begin"))
        time.sleep(self.slow_stop)
        self.events.append((self.tag, "stop-end"))


async def test_a_retry_in_flight_at_shutdown_never_starts_a_new_machine_afterwards(monkeypatch):
    events: list = []
    runtime = current_runtime()
    runtime.desktop_starting = _SlowStopProvider("old", slow_stop=0.5, events=events)
    replacement = _SlowStopProvider("new", events=events)
    monkeypatch.setattr(loops, "get_provider", lambda: replacement)
    monkeypatch.setattr(loops, "START_WAIT_AT_SHUTDOWN_S", 0.1)
    request = asyncio.ensure_future(loops.ensure_desktop_provider())
    await asyncio.sleep(0.05)  # the retry's stop of the old provider is now running in its thread
    await loops.close_built_runtime()
    with pytest.raises(RuntimeError, match="shutting down"):
        await request
    assert ("new", "start") not in events and runtime.desktop_provider is None


async def test_a_request_after_shutdown_began_is_refused_without_building_a_provider(monkeypatch):
    monkeypatch.setattr(loops, "get_provider", lambda: pytest.fail("no provider may be built"))
    await loops.close_built_runtime()
    with pytest.raises(RuntimeError, match="shutting down"):
        await loops.ensure_desktop_provider()


# ── controls decide from the saved run first (verifier on #508) ──


@pytest.mark.parametrize(("call", "status", "takeover"), [
    (lambda r: frontdoor.approve(r), RunStatus.RUNNING, False),
    (lambda r: frontdoor.decline(r), RunStatus.RUNNING, False),
    (lambda r: frontdoor.approve(r), RunStatus.WAITING_FOR_USER, True),  # the person holds it: hand back instead
    (lambda r: frontdoor.pause(r), RunStatus.WAITING_FOR_USER, False),
    (lambda r: frontdoor.hand_back(r), RunStatus.RUNNING, False),
    (lambda r: frontdoor.user_input(r, {}), RunStatus.RUNNING, False),
])
async def test_a_control_the_saved_state_refuses_never_starts_the_provider(
    monkeypatch, saved_desktop_run, call, status, takeover
):
    run_id, store = saved_desktop_run
    record = await store.get_run(run_id)
    record.status, record.in_takeover = status, takeover
    await store.save_state(record)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    with pytest.raises(FrontDoorError):
        await call(run_id)
    assert provider.calls == []


async def test_approve_of_a_paused_run_still_starts_the_provider(monkeypatch, saved_desktop_run):
    run_id, store = saved_desktop_run
    record = await store.get_run(run_id)
    record.status = RunStatus.WAITING_FOR_USER
    await store.save_state(record)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    seen = []

    async def resume(loop, rec, *, approve):
        seen.append(approve)

    monkeypatch.setattr(frontdoor, "_resume", resume)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: SimpleNamespace(run_store=store, executor=None))
    monkeypatch.setattr(frontdoor._ws_stream, "publish_event", lambda e: None)
    await frontdoor.approve(run_id)
    assert seen == [True] and provider.calls == ["check", "start"]


# ── stopping a run an earlier process left behind needs no machine ──


async def test_stopping_a_paused_run_after_a_restart_works_from_the_saved_state(monkeypatch, saved_desktop_run):
    from operon.models.common import StopRunRequest
    from operon.models.state import PendingApproval

    run_id, store = saved_desktop_run
    record = await store.get_run(run_id)
    record.status = RunStatus.WAITING_FOR_USER
    record.hitl_message = "Approve the purchase?"
    record.pending_approval = PendingApproval(fingerprint="f", gate="trust", reason="Buying")
    await store.save_state(record)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    monkeypatch.setattr(frontdoor._ws_stream, "publish_event", lambda e: None)

    assert (await routes.desktop_stop_run(StopRunRequest(run_id=run_id))).status is RunStatus.CANCELLED
    saved = await loops.desktop_read_view().run_store.get_run(run_id)
    assert saved.status is RunStatus.CANCELLED and saved.hitl_message is None
    assert saved.pending_approval is None or saved.pending_approval.gate is None
    assert provider.calls == []

    # the front door does the same for another left-behind run
    other = store.create_run("again")
    await store.set_status(other.run_id, RunStatus.RUNNING)
    assert (await frontdoor.stop(other.run_id))["status"] == "cancelled"
    assert provider.calls == []


async def test_the_front_door_stop_of_a_left_behind_run_reports_cancelled_with_the_async_writer(
    monkeypatch, saved_desktop_run
):
    """The real background writer is asynchronous: the answer must not be read back before the write lands."""
    from operon.store.background_writer import bg_writer

    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.WAITING_FOR_USER)
    await bg_writer.flush()
    provider = BilledProvider()
    _use(monkeypatch, provider)
    monkeypatch.setattr(frontdoor._ws_stream, "publish_event", lambda e: None)
    monkeypatch.setattr(bg_writer, "_sync", False)  # tests default to a synchronous writer
    try:
        answer = await frontdoor.stop(run_id)
    finally:
        await bg_writer.flush()
    assert answer["status"] == "cancelled" and provider.calls == []


async def test_a_saved_desktop_runs_screenshot_never_starts_the_provider(monkeypatch, saved_desktop_run):
    """KAN-390 (Codex on #535): viewing a stored thumbnail after a restart must not power on a billed machine."""
    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.SUCCEEDED)
    provider = BilledProvider()
    _use(monkeypatch, provider)
    assert await frontdoor.step_screenshot(run_id, 1) is None  # no steps saved: nothing to show
    with pytest.raises(FrontDoorError):
        await frontdoor.step_screenshot("nope", 1)
    assert provider.calls == [] and current_runtime().desktop_provider is None
