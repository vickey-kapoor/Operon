"""KAN-607: a desktop machine that died is replaced before the next task, not kept until a restart."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from operon.api import frontdoor
from operon.api.runtime import loops
from operon.core.runtime import current_runtime
from operon.environments.base import GuestProvider
from operon.models.common import RunTaskRequest


class Machine(GuestProvider):
    """A billed stand-in guest machine at its own endpoint."""

    name = "fake-billed"
    summary = "A billed test machine."
    billed = True

    def __init__(self, number: int, log: list[str], *, fail_start: bool = False, fail_stop: bool = False) -> None:
        self.number, self.log = number, log
        self.fail_start, self.fail_stop = fail_start, fail_stop
        self.dead = False

    def platform(self) -> str:
        return "windows"

    def start(self) -> None:
        self.log.append(f"start {self.number}")
        if self.fail_start:
            raise RuntimeError("az vm start failed")
        self._endpoint, self._token = f"http://127.0.0.1:{9000 + self.number}", f"token-{self.number}"

    def alive(self) -> bool:
        return not self.dead

    def stop(self) -> None:
        self.log.append(f"stop {self.number}")
        if self.fail_stop:
            raise RuntimeError("az vm deallocate failed")


@pytest.fixture(autouse=True)
def _clean_runtime(monkeypatch):
    runtime = current_runtime()
    for field in ("desktop_provider", "desktop_loop", "desktop_starting", "desktop_start_task"):
        monkeypatch.setattr(runtime, field, None)
    monkeypatch.setattr(runtime, "shutting_down", False)
    monkeypatch.setenv("OPERON_ENVIRONMENT", "fake-billed")


def _machines(monkeypatch, *specs: dict) -> tuple[list[Machine], list[str]]:
    log: list[str] = []
    built = [Machine(number, log, **spec) for number, spec in enumerate(specs, start=1)]
    queue = iter(built)
    monkeypatch.setattr(loops, "get_provider", lambda: next(queue))
    return built, log


async def _first_task_built_the_loop():
    """What the first desktop task leaves behind: a started machine and a loop driving it."""
    await loops.ensure_desktop_provider()
    executor = current_runtime().desktop_provider.build_executor()

    async def start_run(request):
        raise _Reached(executor.base_url)

    current_runtime().desktop_loop = SimpleNamespace(executor=executor, start_run=start_run)
    return executor


class _Reached(Exception):
    """The new task got as far as the loop, with the executor at this address."""


async def _new_task():
    await frontdoor._begin_run(
        RunTaskRequest(intent="Open Notepad"), "desktop", auto_run=False, loop_factory=None,
        close_apps_when_done=False, files_checked=True,
    )


async def test_a_new_task_replaces_a_dead_machine_and_repoints_the_executor(monkeypatch):
    (first, second), log = _machines(monkeypatch, {}, {})
    executor = await _first_task_built_the_loop()
    old_client = executor._http()
    executor.close_apps_when_done("old-run")
    executor._secrets_used["old-run"] = {"hunter2"}
    first.dead = True

    with pytest.raises(_Reached, match="127.0.0.1:9002"):
        await _new_task()

    assert log == ["start 1", "stop 1", "start 2"]
    assert current_runtime().desktop_provider is second
    client = executor._http()
    assert client is not old_client
    assert str(client.base_url) == "http://127.0.0.1:9002"
    assert client.headers["Authorization"] == "Bearer token-2"
    assert executor._close_when_done == set()
    assert executor._secrets_used == {"old-run": {"hunter2"}}  # still masked


async def test_a_healthy_machine_is_left_alone(monkeypatch):
    (first,), log = _machines(monkeypatch, {})
    executor = await _first_task_built_the_loop()
    client = executor._http()

    with pytest.raises(_Reached, match="127.0.0.1:9001"):
        await _new_task()

    assert log == ["start 1"]
    assert current_runtime().desktop_provider is first and executor._http() is client


async def test_a_dead_machine_that_cannot_be_stopped_gets_no_second_one(monkeypatch, capsys):
    (first, _), log = _machines(monkeypatch, {"fail_stop": True}, {})
    await _first_task_built_the_loop()
    first.dead = True

    with pytest.raises(RuntimeError, match="stopped answering.*could NOT be stopped.*may still be billing"):
        await _new_task()

    assert log == ["start 1", "stop 1"]
    assert current_runtime().desktop_starting is first  # shutdown tries to stop it again
    assert "may still be billing" in capsys.readouterr().err


async def test_a_failed_replacement_is_retried_by_the_next_task(monkeypatch):
    (first, _, third), log = _machines(monkeypatch, {}, {"fail_start": True}, {})
    executor = await _first_task_built_the_loop()
    first.dead = True

    with pytest.raises(RuntimeError, match="az vm start failed"):
        await _new_task()
    with pytest.raises(_Reached, match="127.0.0.1:9003"):
        await _new_task()

    assert log == ["start 1", "stop 1", "start 2", "stop 2", "start 3"]
    assert current_runtime().desktop_provider is third
    assert executor.base_url == "http://127.0.0.1:9003"


async def test_nothing_is_started_when_nothing_was(monkeypatch):
    _, log = _machines(monkeypatch)
    await loops.replace_dead_desktop()
    assert log == [] and current_runtime().desktop_start_task is None


async def test_the_live_desktop_is_never_probed(monkeypatch):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "live")
    current_runtime().desktop_provider = SimpleNamespace()  # no alive(): a probe would raise
    await loops.replace_dead_desktop()
