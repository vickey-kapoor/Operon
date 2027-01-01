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
from operon.models.state import AgentState
from operon.store.background_writer import bg_writer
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


def _on_disk(store, run_id) -> AgentState:
    """The run's state.json itself: a store's ``get_run`` may answer from memory (KAN-696)."""
    return AgentState.model_validate_json((store.root_dir / run_id / "state.json").read_text(encoding="utf-8"))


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
        return SimpleNamespace(status=RunStatus.RUNNING)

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

    assert (await routes.desktop_stop_run(StopRunRequest(run_id=run_id))).status is RunStatus.CANCELLED
    saved = await FileBackedRunStore(tmp_path / "runs", environment="desktop").get_run(run_id)
    assert saved is not None and saved.status is RunStatus.CANCELLED
    cleaned.assert_awaited_once_with(run_id)

    # and the same through the front door, with another fresh driving store
    monkeypatch.setattr(frontdoor._tasks, "cancel_auto_run", AsyncMock())
    monkeypatch.setattr(frontdoor._tasks, "cleanup_cancelled_run", AsyncMock())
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


# ── a billed machine whose stop failed stays owed (Codex round 6) ──


def _guest_failed_and_stop_failed(monkeypatch, tmp_path):
    """An Azure VM whose guest start fails and whose cleanup deallocate fails too."""
    from tests.environments.test_azure_vm import Fake

    _azure_env(monkeypatch, tmp_path)
    fake = Fake(ssh_rc=1, deallocate_rc=1)
    return _azure(fake), fake


def _off_count(fake) -> int:
    return len([c for c in fake.calls if c[1:3] == ["vm", "deallocate"]])


async def test_a_replacement_whose_start_fails_after_the_owed_stop_is_cleaned_up_too(monkeypatch, tmp_path):
    from operon.environments.azure_vm import AzureVmError

    first, fake = _guest_failed_and_stop_failed(monkeypatch, tmp_path)
    built = []

    def get_provider():
        built.append(1)
        return first if len(built) == 1 else _azure(fake)

    monkeypatch.setattr(loops, "get_provider", get_provider)
    with pytest.raises(Exception, match="DEALLOCATE FAILED"):
        await loops.ensure_desktop_provider()
    with pytest.raises(RuntimeError, match="may still be billing"):
        await loops.ensure_desktop_provider()
    assert len(built) == 1 and _off_count(fake) == 2  # retried, kept, no replacement
    assert current_runtime().desktop_starting is first

    fake.deallocate_rc = 0  # Azure recovers: the next request stops it for real, then builds a new one
    with pytest.raises(AzureVmError, match="could not start the guest over ssh"):
        await loops.ensure_desktop_provider()
    assert _off_count(fake) == 4 and len(built) == 2  # 3rd stopped the old one; 4th cleans the new failed start


async def test_shutdown_retries_the_failed_stop_and_clears_it(monkeypatch, tmp_path):
    first, fake = _guest_failed_and_stop_failed(monkeypatch, tmp_path)
    monkeypatch.setattr(loops, "get_provider", lambda: first)
    with pytest.raises(Exception, match="DEALLOCATE FAILED"):
        await loops.ensure_desktop_provider()
    fake.deallocate_rc = 0
    await loops.close_built_runtime()
    assert _off_count(fake) == 2
    first.stop()  # nothing is owed any more: no third deallocate
    assert _off_count(fake) == 2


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

    async def resume(loop, rec, *, approve, question=None):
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
    saved = _on_disk(store, run_id)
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


# ── a stop decides from any start in flight, and a control checks the provider before it starts one ──


def _stub_driving_loop(monkeypatch, store):
    """A driving loop that records its cleanup, and the front door's cancel hooks stubbed out."""
    from unittest.mock import AsyncMock

    cleaned = AsyncMock()
    loop = SimpleNamespace(run_store=store, _cleanup_completed_run=cleaned, executor=None)
    monkeypatch.setattr(routes, "get_desktop_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: loop)
    # The cleanup stub runs the real one: the desktop route shares it now (KAN-489).
    cancel_auto, cleanup = AsyncMock(), AsyncMock(wraps=frontdoor._tasks.cleanup_cancelled_run)
    monkeypatch.setattr(frontdoor._tasks, "cancel_auto_run", cancel_auto)
    monkeypatch.setattr(frontdoor._tasks, "cleanup_cancelled_run", cleanup)
    monkeypatch.setattr(frontdoor._ws_stream, "publish_event", lambda e: None)
    return cleaned, cleanup


def _stop_by(kind: str, run_id: str):
    from operon.models.common import StopRunRequest

    if kind == "route":
        return routes.desktop_stop_run(StopRunRequest(run_id=run_id))
    return frontdoor.stop(run_id)


def _status_of(answer) -> str:
    status = answer["status"] if isinstance(answer, dict) else answer.status
    return getattr(status, "value", status)


@pytest.mark.parametrize("kind", ["route", "front_door"])
async def test_a_stop_during_a_slow_billed_start_waits_for_it_then_cancels_through_the_loop(
    monkeypatch, saved_desktop_run, kind
):
    """desktop_provider is set only after start() returns: a stop in that window used to see an idle process,
    cancel the run from its saved state and answer while the billed start was still running."""
    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.RUNNING)
    provider = BilledProvider(slow=True)
    _use(monkeypatch, provider)
    cleaned, cleanup = _stub_driving_loop(monkeypatch, store)

    starting = asyncio.ensure_future(loops.ensure_desktop_provider())
    await asyncio.to_thread(provider.entered.wait, 5)
    stopping = asyncio.ensure_future(_stop_by(kind, run_id))
    await asyncio.sleep(0.3)
    assert not stopping.done()  # it waits for the start instead of answering from the saved run
    assert (await loops.desktop_read_view().run_store.get_run(run_id)).status is RunStatus.RUNNING

    provider.release.set()
    answer = await asyncio.wait_for(stopping, 5)
    await starting
    assert _status_of(answer) == "cancelled"
    assert (await loops.desktop_read_view().run_store.get_run(run_id)).status is RunStatus.CANCELLED
    assert provider.calls == ["check", "start"]  # shutdown, not a stop, owns stopping the machine
    if kind == "route":
        cleaned.assert_awaited_once_with(run_id)  # cancelled through the driving loop
    else:
        cleanup.assert_awaited_once()


async def test_desktop_cleanup_during_a_slow_billed_start_answers_without_waiting_or_building_the_loop(
    monkeypatch, saved_desktop_run
):
    """Before the provider is up this process has launched no apps: cleanup says so at once, and it never
    builds the loop (which would block on the start). Once the provider is up it closes apps as before."""
    from operon.models.common import CleanupRequest

    provider = BilledProvider(slow=True)
    _use(monkeypatch, provider)
    executor = SimpleNamespace(cleanup_run=lambda rid: 2)
    built: list[int] = []

    def build_loop():
        built.append(1)
        return SimpleNamespace(executor=executor)

    monkeypatch.setattr(routes, "get_desktop_agent_loop", build_loop)
    starting = asyncio.ensure_future(loops.ensure_desktop_provider())
    await asyncio.to_thread(provider.entered.wait, 5)
    result = await asyncio.wait_for(routes.desktop_cleanup(CleanupRequest(run_id="run-1")), 2)
    assert result.closed_count == 0 and built == []
    assert not provider.release.is_set() and not starting.done()  # answered while the start was still running

    provider.release.set()
    await starting
    assert (await routes.desktop_cleanup(CleanupRequest(run_id="run-1"))).closed_count == 2  # provider up: closes apps


async def test_a_browser_stop_during_a_slow_billed_desktop_start_cancels_without_waiting(monkeypatch, tmp_path):
    """Stop serves browser runs too (POST /runs/{id}/stop, operon run): it must not wait for a desktop start."""
    from unittest.mock import AsyncMock

    store = FileBackedRunStore(tmp_path / "browser-runs", environment="browser")
    record = store.create_run("Open a page")
    await store.set_status(record.run_id, RunStatus.RUNNING)
    monkeypatch.setattr(frontdoor, "stored_environment", lambda run_id: "browser")  # not the desktop stub
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(loops, "get_agent_loop", lambda: SimpleNamespace(run_store=store, executor=None))
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: pytest.fail("a browser stop builds no desktop loop"))
    monkeypatch.setattr(frontdoor._tasks, "cancel_auto_run", AsyncMock())
    monkeypatch.setattr(frontdoor._tasks, "cleanup_cancelled_run", AsyncMock())
    monkeypatch.setattr(frontdoor._ws_stream, "publish_event", lambda e: None)
    provider = BilledProvider(slow=True)
    _use(monkeypatch, provider)

    starting = asyncio.ensure_future(loops.ensure_desktop_provider())
    await asyncio.to_thread(provider.entered.wait, 5)
    try:
        answer = await asyncio.wait_for(frontdoor.stop(record.run_id), 2)
        assert answer["status"] == "cancelled"
        assert (await store.get_run(record.run_id)).status is RunStatus.CANCELLED
        assert not provider.release.is_set() and not starting.done()  # cancelled before the provider was released
    finally:
        provider.release.set()
        await starting
    assert provider.calls == ["check", "start"]


@pytest.mark.parametrize("final", TERMINAL_STATUSES)
@pytest.mark.parametrize("kind", ["route", "front_door"])
async def test_stopping_a_finished_or_unknown_desktop_run_during_a_slow_start_does_not_wait(
    monkeypatch, saved_desktop_run, final, kind
):
    from fastapi import HTTPException

    run_id, store = saved_desktop_run
    await store.set_status(run_id, final)
    provider = BilledProvider(slow=True)
    _use(monkeypatch, provider)
    _stub_driving_loop(monkeypatch, store)
    starting = asyncio.ensure_future(loops.ensure_desktop_provider())
    await asyncio.to_thread(provider.entered.wait, 5)
    try:
        assert _status_of(await asyncio.wait_for(_stop_by(kind, run_id), 2)) == final.value
        with pytest.raises((FrontDoorError, HTTPException)):  # an unknown run is a 404 at once
            await asyncio.wait_for(_stop_by(kind, "nope"), 2)
        assert not provider.release.is_set() and not starting.done()
    finally:
        provider.release.set()
        await starting
    assert provider.calls == ["check", "start"]


@pytest.mark.parametrize("kind", ["route", "front_door"])
async def test_a_stop_after_a_failed_start_stops_the_saved_run_and_starts_no_replacement(
    monkeypatch, saved_desktop_run, kind
):
    """A failed start leaves desktop_starting set for shutdown. That is not "something started": a stop that went
    through ensure_desktop_provider() would stop it and build a replacement billed machine."""
    from operon.models.common import CleanupRequest

    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.RUNNING)
    provider = BilledProvider(fail=True)
    _use(monkeypatch, provider)
    with pytest.raises(RuntimeError, match="az vm start failed"):
        await loops.ensure_desktop_provider()
    runtime = current_runtime()
    assert runtime.desktop_starting is provider and runtime.desktop_provider is None
    assert runtime.desktop_start_task is not None and runtime.desktop_start_task.done()
    monkeypatch.setattr(loops, "get_provider", lambda: pytest.fail("a stop must never build a replacement"))
    monkeypatch.setattr(frontdoor._ws_stream, "publish_event", lambda e: None)

    assert loops.nothing_started_here()
    assert _status_of(await _stop_by(kind, run_id)) == "cancelled"
    assert (await routes.desktop_cleanup(CleanupRequest(run_id=run_id))).closed_count == 0
    assert provider.calls == ["check", "start"]  # no stop (shutdown owns it), no second check or start
    assert runtime.desktop_starting is provider and runtime.desktop_provider is None


async def test_nothing_started_here_is_false_for_live_and_for_a_start_in_flight(monkeypatch):
    runtime = current_runtime()
    assert loops.nothing_started_here()  # fake-billed, nothing built, no start task
    monkeypatch.setenv("OPERON_ENVIRONMENT", "live")
    assert not loops.nothing_started_here()
    monkeypatch.setenv("OPERON_ENVIRONMENT", "fake-billed")
    pending = asyncio.get_running_loop().create_future()
    monkeypatch.setattr(runtime, "desktop_start_task", pending)
    assert not loops.nothing_started_here()
    pending.set_result(None)
    assert loops.nothing_started_here()


def _record_provider(store, run_id: str, provider: str) -> None:
    import json

    path = store.root_dir / run_id / "settings.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["OPERON_ENVIRONMENT"] = provider
    path.write_text(json.dumps(data), encoding="utf-8")


async def _saved_as(store, run_id, *, status, takeover=False, interrupted=False) -> None:
    from operon.models.common import StopReason

    record = await store.get_run(run_id)
    record.status, record.in_takeover = status, takeover
    record.stop_reason = StopReason.INTERRUPTED if interrupted else None
    await store.save_state(record)


def _step_request(run_id):
    from operon.models.common import StepRequest

    return StepRequest(run_id=run_id)


def _resume_request(run_id):
    from operon.models.common import ResumeRequest

    return ResumeRequest(run_id=run_id)


_WAITING = {"status": RunStatus.WAITING_FOR_USER}
_RUNNING = {"status": RunStatus.RUNNING}
_TAKEN_OVER = {"status": RunStatus.RUNNING, "takeover": True}
_INTERRUPTED = {"status": RunStatus.FAILED, "interrupted": True}


@pytest.mark.parametrize(("call", "saved"), [
    (lambda r: frontdoor.approve(r), _WAITING),
    (lambda r: frontdoor.decline(r, "no"), _WAITING),
    (lambda r: frontdoor.pause(r), _RUNNING),
    (lambda r: frontdoor.take_over(r), _RUNNING),
    (lambda r: frontdoor.hand_back(r), _TAKEN_OVER),
    (lambda r: frontdoor.user_input(r, {"input_type": "click"}), _TAKEN_OVER),
    (lambda r: frontdoor.resume_interrupted(r), _INTERRUPTED),
    (lambda r: routes.desktop_resume_run(_resume_request(r)), _WAITING),
    (lambda r: routes.desktop_resume_interrupted(r), _INTERRUPTED),
    (lambda r: routes.desktop_step_run(_step_request(r)), _RUNNING),
], ids=["approve", "decline", "pause", "take_over", "hand_back", "user_input", "resume_interrupted",
        "desktop_resume", "desktop_resume_interrupted", "desktop_step"])
async def test_a_run_of_another_provider_is_refused_before_this_machine_starts(
    monkeypatch, saved_desktop_run, call, saved
):
    """check_resume_environment ran on the loop, after ensure_desktop_provider(): an azure-vm process that
    approved a windows-sandbox run booted the Azure VM and then refused."""
    from fastapi import HTTPException

    run_id, store = saved_desktop_run
    await _saved_as(store, run_id, **saved)
    _record_provider(store, run_id, "windows-sandbox")
    provider = BilledProvider()
    _use(monkeypatch, provider)
    monkeypatch.setattr(frontdoor, "get_settings", lambda: SimpleNamespace(checkpoints=True))
    monkeypatch.setattr(routes, "require_checkpoints", lambda: None)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: pytest.fail("no loop may be built"))
    monkeypatch.setattr(routes, "get_desktop_agent_loop", lambda: pytest.fail("no loop may be built"))

    with pytest.raises((FrontDoorError, HTTPException), match="windows-sandbox"):
        await call(run_id)
    assert provider.calls == [] and current_runtime().desktop_provider is None
    assert current_runtime().desktop_starting is None


async def test_a_desktop_run_with_no_recorded_provider_is_refused_before_the_machine_starts(
    monkeypatch, saved_desktop_run
):
    run_id, store = saved_desktop_run
    await _saved_as(store, run_id, status=RunStatus.WAITING_FOR_USER)
    (store.root_dir / run_id / "settings.json").unlink()
    provider = BilledProvider()
    _use(monkeypatch, provider)
    with pytest.raises(FrontDoorError, match="no recorded environment provider"):
        await frontdoor.approve(run_id)
    assert provider.calls == []


async def test_the_check_compares_with_the_provider_this_process_built_not_the_setting(
    monkeypatch, saved_desktop_run
):
    run_id, store = saved_desktop_run
    await _saved_as(store, run_id, status=RunStatus.WAITING_FOR_USER)
    _record_provider(store, run_id, "fake-billed")
    monkeypatch.setenv("OPERON_ENVIRONMENT", "windows-sandbox")  # settings changed after the provider was built
    monkeypatch.setattr(current_runtime(), "desktop_provider", BilledProvider())
    loops.check_saved_run_environment(await store.get_run(run_id))  # the built provider is fake-billed: fine
    _record_provider(store, run_id, "windows-sandbox")
    with pytest.raises(ValueError, match="started in windows-sandbox"):
        loops.check_saved_run_environment(await store.get_run(run_id))


async def test_stopping_a_run_of_another_provider_still_cancels_it_without_starting_a_machine(
    monkeypatch, saved_desktop_run
):
    run_id, store = saved_desktop_run
    await _saved_as(store, run_id, status=RunStatus.RUNNING)
    _record_provider(store, run_id, "windows-sandbox")
    provider = BilledProvider()
    _use(monkeypatch, provider)
    monkeypatch.setattr(frontdoor._ws_stream, "publish_event", lambda e: None)
    assert _status_of(await _stop_by("route", run_id)) == "cancelled"
    other = store.create_run("another")
    await store.set_status(other.run_id, RunStatus.RUNNING)
    _record_provider(store, other.run_id, "windows-sandbox")
    assert _status_of(await _stop_by("front_door", other.run_id)) == "cancelled"
    assert provider.calls == []


def _run_end_rows(store, run_id: str) -> int:
    import json

    lines = (store.root_dir / run_id / "run.jsonl").read_text(encoding="utf-8").splitlines()
    return sum(1 for line in lines if line.strip() and json.loads(line).get("record_type") == "run_end")


async def test_a_front_door_stop_rereads_the_run_from_a_fresh_view_after_waiting_for_a_failing_start(
    monkeypatch, saved_desktop_run
):
    """The waiting stop held one view, whose store caches the run, so after the wait it still saw RUNNING for a
    run another path had cancelled on disk, cancelled it again and wrote a second run_end row."""
    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.RUNNING)
    provider = BilledProvider(slow=True, fail=True)
    _use(monkeypatch, provider)
    monkeypatch.setattr(frontdoor._ws_stream, "publish_event", lambda e: None)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: pytest.fail("a stop must not build the loop"))

    async def requester():
        with pytest.raises(RuntimeError, match="az vm start failed"):
            await loops.ensure_desktop_provider()

    starting = asyncio.ensure_future(requester())
    await asyncio.to_thread(provider.entered.wait, 5)
    stopping = asyncio.ensure_future(frontdoor.stop(run_id))
    await asyncio.sleep(0.3)
    assert not stopping.done()  # waiting on the start; it has read the run as RUNNING into its own view

    other = loops.FileBackedRunStore("desktop")  # a fresh store: another path cancels the run on disk meanwhile
    assert (await other.get_run(run_id)).status is RunStatus.RUNNING  # loads it from disk into the fresh store
    await other.set_status(run_id, RunStatus.CANCELLED)
    await bg_writer.flush()  # the cancel is written through the background writer
    assert _run_end_rows(store, run_id) == 1

    provider.release.set()
    answer = await asyncio.wait_for(stopping, 5)
    await starting
    assert answer["status"] == "cancelled"
    assert (await loops.desktop_read_view().run_store.get_run(run_id)).status is RunStatus.CANCELLED
    assert _run_end_rows(store, run_id) == 1  # the stop did not cancel it again
    assert provider.calls == ["check", "start"]


class _TwoStartsProvider(BilledProvider):
    """Every start waits for its own release and then fails; ``entered`` is set once per start."""

    def __init__(self) -> None:
        super().__init__(fail=True)
        self.gates = [threading.Event(), threading.Event()]
        self.entries = [threading.Event(), threading.Event()]
        self.starts = 0

    def start(self) -> None:
        index = self.starts
        self.starts += 1
        self.calls.append("start")
        self.entries[index].set()
        assert self.gates[index].wait(10)
        raise RuntimeError("az vm start failed")


@pytest.mark.parametrize("kind", ["route", "front_door"])
async def test_a_stop_waits_for_a_retry_that_began_after_its_first_wait_and_starts_no_machine(
    monkeypatch, saved_desktop_run, kind
):
    """The first start fails and its requester retries in the same turn, before the waiting stop wakes. The stop
    used to see the second start in flight, join it through ensure_desktop_provider(), and raise its error with
    the run still running. It now waits for the second start too, and cancels from the saved run when that fails."""
    run_id, store = saved_desktop_run
    await store.set_status(run_id, RunStatus.RUNNING)
    provider = _TwoStartsProvider()
    _use(monkeypatch, provider)
    monkeypatch.setattr(frontdoor._ws_stream, "publish_event", lambda e: None)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: pytest.fail("a stop must not build the loop"))
    monkeypatch.setattr(routes, "get_desktop_agent_loop", lambda: pytest.fail("a stop must not build the loop"))
    real_ensure = loops.ensure_desktop_provider
    ensure_calls: list[str] = []

    async def counted_ensure():
        ensure_calls.append("ensure")
        await real_ensure()

    async def requester():
        failures = 0
        for _ in range(2):  # the retry is the existing behavior: the next request replaces a failed start
            try:
                await real_ensure()
            except RuntimeError:
                failures += 1
        return failures

    requesting = asyncio.ensure_future(requester())
    await asyncio.to_thread(provider.entries[0].wait, 5)
    monkeypatch.setattr(loops, "ensure_desktop_provider", counted_ensure)
    stopping = asyncio.ensure_future(_stop_by(kind, run_id))
    await asyncio.sleep(0.2)
    assert not stopping.done()  # waiting on the first start

    provider.gates[0].set()
    await asyncio.to_thread(provider.entries[1].wait, 5)
    await asyncio.sleep(0.2)
    assert not stopping.done()  # the second start is in flight: still waiting, not joined through ensure
    assert ensure_calls == []

    provider.gates[1].set()
    answer = await asyncio.wait_for(stopping, 5)
    assert await requesting == 2
    assert _status_of(answer) == "cancelled"
    assert _on_disk(store, run_id).status is RunStatus.CANCELLED
    assert provider.starts == 2  # the requester's two; the stop started no third machine
    assert provider.calls == ["check", "start", "stop", "check", "start"]  # the one stop is the requester's replacement
    assert ensure_calls == []


@pytest.mark.parametrize("kind", ["route", "front_door"])
async def test_stopping_a_run_of_another_provider_during_a_slow_start_waits_then_cancels_not_refuses(
    monkeypatch, saved_desktop_run, kind
):
    """A stop never checks the environment provider, also on the path that waits for a start and drives the loop:
    a leftover run of another provider is cancelled, not refused with a 409."""
    run_id, store = saved_desktop_run
    await _saved_as(store, run_id, status=RunStatus.RUNNING)
    _record_provider(store, run_id, "windows-sandbox")
    provider = BilledProvider(slow=True)
    _use(monkeypatch, provider)
    cleaned, cleanup = _stub_driving_loop(monkeypatch, store)

    starting = asyncio.ensure_future(loops.ensure_desktop_provider())
    await asyncio.to_thread(provider.entered.wait, 5)
    stopping = asyncio.ensure_future(_stop_by(kind, run_id))
    await asyncio.sleep(0.2)
    assert not stopping.done()  # waits for the start, does not refuse

    provider.release.set()
    answer = await asyncio.wait_for(stopping, 5)
    await starting
    assert _status_of(answer) == "cancelled"
    assert (await store.get_run(run_id)).status is RunStatus.CANCELLED
    assert provider.calls == ["check", "start"]
