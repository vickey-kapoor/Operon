"""KAN-80: the guest agent and RemoteDesktopExecutor, end to end in one process."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from operon.environments.guest import create_guest_app, local_ip, write_ready_file
from operon.environments.remote import (
    GuestUnavailableError,
    RemoteDesktopExecutor,
    wait_for_guest,
)
from operon.models.capture import CaptureFrame
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction

TOKEN = "t0ken"
PNG = b"\x89PNG\r\n\x1a\nfake"


class FakeGuestExecutor:
    """Stands in for the guest machine's DesktopExecutor."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.calls: list[tuple] = []
        self._current_run_id: str | None = None

    async def capture(self) -> CaptureFrame:
        path = self.tmp / "guest_frame.png"
        path.write_bytes(PNG)
        return CaptureFrame(artifact_path=str(path), width=1280, height=800, visual_velocity=0.01)

    async def execute(self, action: AgentAction) -> ExecutedAction:
        self.calls.append(("execute", action.action_type.value))
        after = self.tmp / "guest_after.png"
        after.write_bytes(PNG + b"after")
        return ExecutedAction(
            action=action, success=True, detail="clicked", artifact_path=str(after), recording_path=str(self.tmp / "rec.mp4")
        )

    def set_current_run_id(self, run_id: str) -> None:
        self.calls.append(("set_current_run_id", run_id))
        self._current_run_id = run_id

    async def reset_desktop(self) -> None:
        self.calls.append(("reset_desktop",))

    async def aclose_run(self, run_id: str) -> int:
        self.calls.append(("aclose_run", run_id))
        return 2

    async def live_frame_png(self, run_id: str) -> bytes | None:
        return b"jpeg" if run_id == self._current_run_id else None

    async def user_input(self, run_id: str, **kwargs) -> bool:
        if kwargs["input_type"] == "bogus":
            raise ValueError("unsupported input_type 'bogus'")
        self.calls.append(("user_input", run_id, kwargs["input_type"], kwargs["x_ratio"]))
        return True


@pytest.fixture
def guest(tmp_path):
    return FakeGuestExecutor(tmp_path)


@pytest.fixture
def remote(guest, tmp_path):
    app = create_guest_app(guest, TOKEN)
    transport = httpx.ASGITransport(app=app)
    return RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path / "host", transport=transport)


# ── guest auth ──────────────────────────────────────────────────


def test_guest_refuses_requests_without_the_token(guest):
    client = TestClient(create_guest_app(guest, TOKEN))
    assert client.get("/health").status_code == 401
    assert client.post("/capture", headers={"Authorization": "Bearer nope"}).status_code == 401
    ok = client.get("/health", headers={"Authorization": f"Bearer {TOKEN}"})
    assert ok.status_code == 200 and ok.json()["ok"] is True


def test_guest_needs_a_token(guest):
    with pytest.raises(ValueError):
        create_guest_app(guest, "")


def test_guest_only_calls_listed_methods(guest):
    client = TestClient(create_guest_app(guest, TOKEN))
    response = client.post(
        "/call", json={"method": "__init__", "kwargs": {}}, headers={"Authorization": f"Bearer {TOKEN}"}
    )
    assert response.status_code == 400


def test_guest_reports_a_missing_optional_method(guest):
    client = TestClient(create_guest_app(guest, TOKEN))
    response = client.post(
        "/call", json={"method": "context_reset"}, headers={"Authorization": f"Bearer {TOKEN}"}
    )
    assert response.json() == {"present": False, "result": None}


# ── remote executor through the guest ───────────────────────────


def test_capture_brings_the_screenshot_to_a_host_file(remote, tmp_path):
    frame = asyncio.run(remote.capture())
    local = Path(frame.artifact_path)
    assert local.parent == tmp_path / "host"
    assert local.read_bytes() == PNG
    assert (frame.width, frame.height, frame.visual_velocity) == (1280, 800, 0.01)
    # The guest's own copy is removed once sent.
    assert not (tmp_path / "guest_frame.png").exists()


def test_execute_runs_on_the_guest_and_localizes_files(remote, guest, tmp_path):
    action = AgentAction(action_type=ActionType.CLICK, x=10, y=20)
    result = asyncio.run(remote.execute(action))
    assert result.success and result.detail == "clicked"
    assert guest.calls == [("execute", "click")]
    assert Path(result.artifact_path).parent == tmp_path / "host"
    assert Path(result.artifact_path).read_bytes() == PNG + b"after"
    assert result.recording_path is None  # guest paths never reach the host


def test_execute_reports_an_unreachable_guest_as_a_failed_action(tmp_path):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    remote = RemoteDesktopExecutor(
        "http://guest", TOKEN, artifact_dir=tmp_path, transport=httpx.MockTransport(refuse)
    )
    result = asyncio.run(remote.execute(AgentAction(action_type=ActionType.WAIT, wait_ms=100)))
    assert not result.success
    assert result.failure_category is FailureCategory.EXECUTION_ERROR
    assert "unreachable" in result.detail


def test_capture_from_an_unreachable_guest_raises(tmp_path, monkeypatch):
    import operon.environments.remote as remote_module

    async def no_sleep(seconds):
        pass

    monkeypatch.setattr(remote_module.asyncio, "sleep", no_sleep)

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    remote = RemoteDesktopExecutor(
        "http://guest", TOKEN, artifact_dir=tmp_path, transport=httpx.MockTransport(refuse)
    )
    with pytest.raises(GuestUnavailableError):
        asyncio.run(remote.capture())


def test_run_hooks_reach_the_guest(remote, guest):
    async def scenario():
        remote.set_current_run_id("run-1")
        async with asyncio.timeout(5):  # the guest is told in the background
            while ("set_current_run_id", "run-1") not in guest.calls:
                await asyncio.sleep(0.02)
        await remote.reset_desktop()
        await remote.context_reset()  # absent on the guest: a no-op, not an error
        closed = await remote.aclose_run("run-1")
        frame = await remote.live_frame_png("run-1")
        other = await remote.live_frame_png("run-2")
        ok = await remote.user_input("run-1", input_type="click", x_ratio=0.5)
        return closed, frame, other, ok

    closed, frame, other, ok = asyncio.run(scenario())
    assert ("set_current_run_id", "run-1") in guest.calls
    assert ("reset_desktop",) in guest.calls
    assert closed == 2
    assert frame == b"jpeg" and other is None
    assert ok and ("user_input", "run-1", "click", 0.5) in guest.calls


def test_bad_takeover_input_is_a_value_error(remote):
    async def scenario():
        await remote.user_input("run-1", input_type="bogus")

    with pytest.raises(ValueError, match="bogus"):
        asyncio.run(scenario())


def test_set_current_run_id_outside_a_loop_only_remembers(tmp_path):
    remote = RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path)
    remote.set_current_run_id("run-9")
    assert remote._current_run_id == "run-9"


def test_aclose_tolerates_a_vanished_guest(tmp_path):
    def refuse(request):
        raise httpx.ConnectError("gone", request=request)

    remote = RemoteDesktopExecutor(
        "http://guest", TOKEN, artifact_dir=tmp_path, transport=httpx.MockTransport(refuse)
    )
    asyncio.run(remote.aclose())


# ── readiness ───────────────────────────────────────────────────


def test_wait_for_guest_retries_until_healthy():
    answers = iter([httpx.ConnectError("not yet"), 503, 200])

    def handler(request):
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, json={"ok": answer == 200, "platform": "windows"})

    health = wait_for_guest("http://guest", TOKEN, timeout_s=5, interval_s=0, transport=httpx.MockTransport(handler))
    assert health["platform"] == "windows"


def test_wait_for_guest_gives_up_after_the_timeout():
    def handler(request):
        raise httpx.ConnectError("never", request=request)

    with pytest.raises(GuestUnavailableError, match="did not start"):
        wait_for_guest("http://guest", TOKEN, timeout_s=0, interval_s=0, transport=httpx.MockTransport(handler))


def test_ready_file_is_written_whole(tmp_path):
    path = tmp_path / "ready.json"
    write_ready_file(path, host="172.20.1.5", port=8765)
    assert path.read_text() == '{"host": "172.20.1.5", "port": 8765}'
    assert not (tmp_path / "ready.tmp").exists()


def test_local_ip_is_an_address():
    assert local_ip().count(".") == 3


def test_png_round_trip_is_byte_exact(remote):
    frame = asyncio.run(remote.capture())
    assert base64.b64encode(Path(frame.artifact_path).read_bytes()) == base64.b64encode(PNG)


# ── batches are split on the host (Codex P1 on #272) ────────────


def _batch(*children):
    return AgentAction(action_type=ActionType.BATCH, actions=list(children))


def _click(x):
    return AgentAction(action_type=ActionType.CLICK, x=x, y=1)


def test_a_blocked_batch_child_never_reaches_the_guest(remote, guest):
    seen = []

    async def check(child):
        seen.append(child.x)
        return "run stopped" if child.x == 2 else None

    remote.batch_child_check = check
    result = asyncio.run(remote.execute(_batch(_click(1), _click(2), _click(3))))
    assert not result.success
    assert result.batch_failed_index == 1
    assert "Batch stopped before click: run stopped" in result.detail
    assert guest.calls == [("execute", "click")]  # only the first child ran
    assert seen == [2]  # never checked before the first child


def test_a_whole_batch_runs_child_by_child(remote, guest):
    result = asyncio.run(remote.execute(_batch(_click(1), _click(2))))
    assert result.success and result.detail == "Executed batch: click:ok, click:ok"
    assert guest.calls == [("execute", "click"), ("execute", "click")]
    assert result.artifact_path and Path(result.artifact_path).exists()


def test_a_failed_child_stops_the_batch(remote, guest):
    async def fail_second(action):
        guest.calls.append(("execute", action.action_type.value))
        ok = len([c for c in guest.calls if c[0] == "execute"]) == 1
        return ExecutedAction(
            action=action, success=ok, detail="ok" if ok else "missed",
            failure_category=None if ok else FailureCategory.EXECUTION_ERROR,
        )

    guest.execute = fail_second
    result = asyncio.run(remote.execute(_batch(_click(1), _click(2), _click(3))))
    assert not result.success and result.batch_failed_index == 1
    assert "Batch failed on click: missed" in result.detail
    assert len(guest.calls) == 2


def test_batch_tool_outputs_come_back_together(remote, guest):
    from operon.models.execution import ToolOutput

    async def tool_result(action):
        guest.calls.append(("execute", action.action_type.value))
        return ExecutedAction(
            action=action, success=True, detail="ran", tool_outputs=[ToolOutput(tool="read_file", ok=True, output="x")]
        )

    guest.execute = tool_result
    result = asyncio.run(remote.execute(_batch(_click(1), _click(2))))
    assert [o.output for o in result.tool_outputs] == ["x", "x"]


# ── closing a run's apps reaches the guest (Codex P2 on #272) ───


def test_close_apps_when_done_is_passed_on_when_the_run_ends(remote, guest):
    asked = []
    guest.close_apps_when_done = lambda run_id: asked.append(run_id)
    remote.close_apps_when_done("run-1")
    assert asked == []  # nothing until the run ends
    closed = asyncio.run(remote.aclose_run("run-1"))
    assert asked == ["run-1"] and closed == 2
    asyncio.run(remote.aclose_run("run-1"))
    assert asked == ["run-1"]  # once per request


# ── the guest runs the tools itself ─────────────────────────────


def test_guest_executor_carries_the_tools_the_host_asked_for(monkeypatch):
    from operon.environments import guest as guest_mod
    from operon.executor.tools import ToolExecutor

    monkeypatch.setenv("OPERON_DESKTOP_PLATFORM", "linux")
    monkeypatch.setattr("operon.executor.linux_desktop.LinuxDesktopExecutor", lambda: "x11")
    monkeypatch.setenv("OPERON_TOOLS", "on")
    wrapped = guest_mod.build_guest_executor()
    assert isinstance(wrapped, ToolExecutor) and wrapped.inner == "x11"
    monkeypatch.setenv("OPERON_TOOLS", "off")
    # Still wrapped, so the structure tools answer "not available on this screen" (KAN-270).
    bare = guest_mod.build_guest_executor()
    assert isinstance(bare, ToolExecutor) and bare.inner == "x11"


# ── the fresh look's extra screenshot (KAN-267) ─────────────────


class PeekingGuestExecutor(FakeGuestExecutor):
    """A guest executor that has peek_frame, like DesktopExecutor."""

    async def peek_frame(self) -> CaptureFrame | None:
        path = self.tmp / "guest_peek.png"
        path.write_bytes(PNG + b"peek")
        return CaptureFrame(artifact_path=str(path), width=1280, height=800, monitor_left=5, monitor_top=7)


def test_peek_brings_the_guest_frame_to_a_host_file(tmp_path):
    guest = PeekingGuestExecutor(tmp_path)
    transport = httpx.ASGITransport(app=create_guest_app(guest, TOKEN))
    remote = RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path / "host", transport=transport)
    frame = asyncio.run(remote.peek_frame())
    assert frame is not None
    local = Path(frame.artifact_path)
    assert local.parent == tmp_path / "host"
    assert local.read_bytes() == PNG + b"peek"
    assert (frame.width, frame.height, frame.monitor_left, frame.monitor_top) == (1280, 800, 5, 7)
    assert not (tmp_path / "guest_peek.png").exists()


def test_peek_is_none_when_the_guest_executor_has_no_peek_frame(remote):
    assert asyncio.run(remote.peek_frame()) is None


def test_peek_needs_the_token(tmp_path):
    client = TestClient(create_guest_app(PeekingGuestExecutor(tmp_path), TOKEN))
    assert client.post("/peek").status_code == 401
    assert client.post("/peek", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.post("/peek", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200


def test_peek_is_none_from_an_older_guest_without_the_route(tmp_path):
    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    remote = RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path, transport=transport)
    assert asyncio.run(remote.peek_frame()) is None


def test_peek_server_error_raises(tmp_path):
    transport = httpx.MockTransport(lambda request: httpx.Response(500))
    remote = RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path, transport=transport)
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(remote.peek_frame())


def test_peek_frame_is_a_coroutine_function_on_the_remote_and_osworld_executors():
    import inspect

    from operon.environments.osworld import OSWorldExecutor

    assert inspect.iscoroutinefunction(RemoteDesktopExecutor.peek_frame)
    assert inspect.iscoroutinefunction(OSWorldExecutor.peek_frame)


def test_peek_uses_its_own_short_timeout_not_the_shared_one(tmp_path):
    """A hung guest must not hold a click for the client's 120 s timeout."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions["timeout"]))
        return httpx.Response(204)

    remote = RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path, transport=httpx.MockTransport(handler))
    assert asyncio.run(remote.peek_frame()) is None
    assert seen == [{"connect": 2.5, "read": 2.5, "write": 2.5, "pool": 2.5}]


def test_peek_timeout_raises_guest_unavailable(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    remote = RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path, transport=httpx.MockTransport(handler))
    with pytest.raises(GuestUnavailableError):
        asyncio.run(remote.peek_frame())


def _server_error_remote(tmp_path):
    transport = httpx.MockTransport(lambda request: httpx.Response(500, text="boom"))
    return RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path, transport=transport)


def test_a_guest_500_on_capture_is_an_environment_error(tmp_path, monkeypatch):
    import operon.environments.remote as remote_module
    from operon.agent.failure_cause import cause_of_error
    from operon.environments.base import EnvironmentUnavailableError
    from operon.models.common import RunFailureCause

    async def no_pause(seconds):
        return None

    monkeypatch.setattr(remote_module.asyncio, "sleep", no_pause)  # a 5xx is retried first (KAN-371)
    with pytest.raises(EnvironmentUnavailableError) as info:
        asyncio.run(_server_error_remote(tmp_path).capture())
    assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
    assert cause_of_error(info.value) is RunFailureCause.ENVIRONMENT_ERROR


@pytest.mark.parametrize(
    "call",
    [
        lambda r: r.session_reset(),
        lambda r: r.context_reset(),
        lambda r: r.reset_desktop(),
        lambda r: r.aclose_run("run-1"),
    ],
)
def test_a_guest_500_on_a_reset_or_close_call_is_an_environment_error(tmp_path, call):
    from operon.agent.failure_cause import cause_of_error
    from operon.models.common import RunFailureCause

    with pytest.raises(GuestUnavailableError) as info:
        asyncio.run(call(_server_error_remote(tmp_path)))
    assert cause_of_error(info.value) is RunFailureCause.ENVIRONMENT_ERROR


def test_a_guest_500_on_execute_is_still_a_failed_action(tmp_path):
    result = asyncio.run(_server_error_remote(tmp_path).execute(AgentAction(action_type=ActionType.WAIT, wait_ms=100)))
    assert not result.success
    assert result.failure_category is FailureCategory.EXECUTION_ERROR
    assert "may have partly run" in result.detail


def test_a_guest_500_on_the_live_frame_is_none(tmp_path):
    remote = _server_error_remote(tmp_path)
    remote._current_run_id = "run-1"
    assert asyncio.run(remote.live_frame_png("run-1")) is None


def _status_remote(tmp_path, status):
    transport = httpx.MockTransport(lambda request: httpx.Response(status))
    return RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path, transport=transport)


@pytest.mark.parametrize("status", [401, 403])
def test_a_guest_401_or_403_on_capture_is_an_environment_error(tmp_path, status):
    from operon.agent.failure_cause import cause_of_error
    from operon.models.common import RunFailureCause

    with pytest.raises(GuestUnavailableError) as info:
        asyncio.run(_status_remote(tmp_path, status).capture())
    assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
    assert cause_of_error(info.value) is RunFailureCause.ENVIRONMENT_ERROR


@pytest.mark.parametrize(
    "call",
    [lambda r: r.session_reset(), lambda r: r.context_reset(), lambda r: r.reset_desktop(), lambda r: r.aclose_run("run-1")],
)
def test_a_guest_401_on_a_reset_or_close_call_is_an_environment_error(tmp_path, call):
    with pytest.raises(GuestUnavailableError):
        asyncio.run(call(_status_remote(tmp_path, 401)))


def test_a_guest_400_on_user_input_is_still_a_value_error(tmp_path):
    transport = httpx.MockTransport(lambda request: httpx.Response(400, json={"detail": "bad"}))
    remote = RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path, transport=transport)
    with pytest.raises(ValueError, match="bad"):
        asyncio.run(remote.user_input("run-1", input_type="click"))


def test_a_guest_4xx_on_execute_is_a_failed_action_not_an_environment_error(tmp_path):
    result = asyncio.run(_status_remote(tmp_path, 403).execute(AgentAction(action_type=ActionType.WAIT, wait_ms=100)))
    assert not result.success
    assert result.failure_category is FailureCategory.EXECUTION_ERROR


# --- KAN-371: the step's /capture is tried again on a 5xx or a dropped connection ---------------------------------


def _flaky_guest(tmp_path, answers, monkeypatch):
    """A guest whose requests get each answer in turn: an int is that status, an exception class is raised, "ok" is a
    frame. Pauses are recorded instead of slept; the timeout each request got is recorded too."""
    import operon.environments.remote as remote_module

    calls: list[tuple[str, dict]] = []
    pauses: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, dict(request.extensions["timeout"])))
        answer = answers[min(len(calls) - 1, len(answers) - 1)]
        if answer == "ok":
            frame = {"artifact_path": "x", "width": 4, "height": 3, "visual_velocity": 0.0}
            return httpx.Response(200, json={"frame": frame, "png": base64.b64encode(PNG).decode()})
        if isinstance(answer, int):
            return httpx.Response(answer)
        raise answer("simulated", request=request)

    async def fake_sleep(seconds):
        pauses.append(seconds)

    monkeypatch.setattr(remote_module.asyncio, "sleep", fake_sleep)
    remote = RemoteDesktopExecutor(
        "http://guest", TOKEN, artifact_dir=tmp_path / "host", transport=httpx.MockTransport(handler)
    )
    return remote, calls, pauses


def test_a_500_capture_is_tried_again_and_the_step_goes_on(tmp_path, monkeypatch):
    remote, calls, pauses = _flaky_guest(tmp_path, [500, "ok"], monkeypatch)
    frame = asyncio.run(remote.capture())
    assert Path(frame.artifact_path).read_bytes() == PNG
    assert len(calls) == 2 and pauses == [1.0]


def test_a_dropped_connection_on_capture_is_tried_again(tmp_path, monkeypatch):
    remote, calls, pauses = _flaky_guest(tmp_path, [httpx.ConnectError, httpx.ConnectError, "ok"], monkeypatch)
    asyncio.run(remote.capture())
    assert len(calls) == 3 and pauses == [1.0, 2.0]


@pytest.mark.parametrize("error", [httpx.RemoteProtocolError, httpx.ReadError])
def test_a_drop_after_the_request_was_sent_is_not_tried_again(tmp_path, monkeypatch, error):
    """The first capture may still be running on the guest and would record a newer focus reference than the
    frame the model sees, so only a request that never reached the guest is tried again."""
    remote, calls, pauses = _flaky_guest(tmp_path, [error, "ok"], monkeypatch)
    with pytest.raises(GuestUnavailableError):
        asyncio.run(remote.capture())
    assert len(calls) == 1 and pauses == []


def test_the_retry_warning_says_what_failed(tmp_path, monkeypatch, caplog):
    remote, calls, pauses = _flaky_guest(tmp_path, [503, httpx.ConnectError, "ok"], monkeypatch)
    with caplog.at_level("WARNING", logger="operon.environments.remote"):
        asyncio.run(remote.capture())
    warnings = [r.getMessage() for r in caplog.records if "guest capture failed" in r.getMessage()]
    assert len(warnings) == 2 and "HTTP 503" in warnings[0] and "ConnectError" in warnings[1]


def test_a_capture_that_keeps_failing_ends_after_three_tries(tmp_path, monkeypatch):
    remote, calls, pauses = _flaky_guest(tmp_path, [503], monkeypatch)
    with pytest.raises(GuestUnavailableError) as info:  # labelled only after the retries (KAN-369)
        asyncio.run(remote.capture())
    assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
    assert info.value.__cause__.response.status_code == 503
    assert len(calls) == 3 and pauses == [1.0, 2.0]


def test_a_dropped_connection_that_never_returns_is_a_guest_unavailable_error(tmp_path, monkeypatch):
    remote, calls, _ = _flaky_guest(tmp_path, [httpx.ConnectError], monkeypatch)
    with pytest.raises(GuestUnavailableError):
        asyncio.run(remote.capture())
    assert len(calls) == 3


def test_a_4xx_capture_is_not_tried_again(tmp_path, monkeypatch):
    remote, calls, pauses = _flaky_guest(tmp_path, [401, "ok"], monkeypatch)
    with pytest.raises(GuestUnavailableError) as info:  # a 401 is the guest's own (KAN-369)
        asyncio.run(remote.capture())
    assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
    assert len(calls) == 1 and pauses == []


@pytest.mark.parametrize("timeout", [httpx.ReadTimeout, httpx.ConnectTimeout])
def test_a_capture_timeout_is_not_tried_again(tmp_path, monkeypatch, timeout):
    # ConnectTimeout is a timeout, not a ConnectError, so it is not retried either.
    remote, calls, pauses = _flaky_guest(tmp_path, [timeout, "ok"], monkeypatch)
    with pytest.raises(GuestUnavailableError):
        asyncio.run(remote.capture())
    assert len(calls) == 1 and pauses == []


def test_each_capture_retry_is_bounded_by_the_time_left(tmp_path, monkeypatch):
    import operon.environments.remote as remote_module

    remote, calls, _ = _flaky_guest(tmp_path, [500, "ok"], monkeypatch)
    asyncio.run(remote.capture())
    assert calls[0][1]["read"] == 120.0  # the first try keeps the client's limit
    assert calls[1][1]["read"] <= remote_module._CAPTURE_RETRY_BUDGET_S


def test_no_capture_retry_once_the_budget_is_spent(tmp_path, monkeypatch):
    import operon.environments.remote as remote_module

    monkeypatch.setattr(remote_module, "_CAPTURE_RETRY_BUDGET_S", 1.5)  # a 1 s pause leaves under a second
    remote, calls, pauses = _flaky_guest(tmp_path, [500, "ok"], monkeypatch)
    with pytest.raises(GuestUnavailableError) as info:
        asyncio.run(remote.capture())
    assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
    assert len(calls) == 1 and pauses == []


def test_a_retry_that_never_answers_is_cut_at_the_budget(tmp_path, monkeypatch):
    """A retry that never answers is cut by the whole-retry bound (wait_for), not by httpx's per-read limit."""
    import time as real_time

    import operon.environments.remote as remote_module

    # A retry needs budget - elapsed - 1 s pause >= 1 s; 5 s leaves 3 s of slack for a slow runner (KAN-211).
    # Measured: the hung retry is cut after about 5 s (the pause is faked), so the 20 s limit below is 4x that.
    monkeypatch.setattr(remote_module, "_CAPTURE_RETRY_BUDGET_S", 5.0)
    remote, calls, pauses = _flaky_guest(tmp_path, [500], monkeypatch)
    real_once = remote._capture_once
    hung: list[object] = []

    async def once(timeout=httpx.USE_CLIENT_DEFAULT):
        if not calls:
            return await real_once(timeout)
        hung.append(timeout)
        await asyncio.Event().wait()

    monkeypatch.setattr(remote, "_capture_once", once)
    started = real_time.monotonic()

    async def bounded() -> None:
        # An outer limit, so a retry left unbounded fails this test instead of hanging the run.
        await asyncio.wait_for(remote.capture(), timeout=30)

    with pytest.raises(GuestUnavailableError):
        asyncio.run(bounded())
    assert len(calls) == 1 and len(hung) == 1 and pauses == [1.0]
    assert real_time.monotonic() - started < 20.0


def test_the_peek_is_not_tried_again(tmp_path, monkeypatch):
    remote, calls, pauses = _flaky_guest(tmp_path, [500, "ok"], monkeypatch)
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(remote.peek_frame())
    assert [c[0] for c in calls] == ["/peek"] and pauses == []


def test_execute_is_not_tried_again(tmp_path, monkeypatch):
    remote, calls, pauses = _flaky_guest(tmp_path, [500], monkeypatch)
    with pytest.raises(GuestUnavailableError):  # a 5xx on /execute is the guest's own (KAN-369)
        asyncio.run(remote._post("/execute", {}))
    assert len(calls) == 1 and pauses == []
    result = asyncio.run(remote.execute(AgentAction(action_type=ActionType.WAIT, wait_ms=100)))
    assert not result.success
    assert [c[0] for c in calls] == ["/execute", "/execute"] and pauses == []


def test_a_batch_keeps_no_older_screenshot_than_its_last_child(remote, guest):
    """KAN-416: a last child that ran with no screenshot leaves the batch with none."""
    first = guest.execute

    async def second_without_screenshot(action):
        result = await first(action)
        if len([c for c in guest.calls if c[0] == "execute"]) == 2:
            return result.model_copy(update={"artifact_path": None})
        return result

    guest.execute = second_without_screenshot
    result = asyncio.run(remote.execute(_batch(_click(1), _click(2))))
    assert result.success and result.artifact_path is None


# --- KAN-429: a lost reply or a failed save keeps an action that ran -----------------------------------------------


def _replying_remote(tmp_path, handler):
    return RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path, transport=httpx.MockTransport(handler))


def _raising(error):
    def handler(request):
        raise error("simulated", request=request)

    return handler


def _ok_reply(**files):
    result = ExecutedAction(action=_click(1), success=True, detail="clicked").model_dump(mode="json")
    result["artifact_path"] = "/guest/after.png"
    return {"result": result, "files": files}


@pytest.mark.parametrize(
    ("handler", "may_have_run"),
    [
        (_raising(httpx.ReadTimeout), True),
        (_raising(httpx.RemoteProtocolError), True),
        (lambda request: httpx.Response(503), True),
        (_raising(httpx.ConnectError), False),
        (_raising(httpx.ConnectTimeout), False),
        (lambda request: httpx.Response(422), False),
    ],
    ids=["read_timeout", "dropped", "5xx", "connect_error", "connect_timeout", "4xx"],
)
def test_only_a_request_that_never_ran_is_called_unreachable(tmp_path, handler, may_have_run):
    result = asyncio.run(_replying_remote(tmp_path, handler).execute(_click(1)))
    assert not result.success and result.failure_category is FailureCategory.EXECUTION_ERROR
    expected = ("Run environment gave no good answer, the click may have partly run: " if may_have_run
                else "Run environment unreachable: ")
    assert result.detail.startswith(expected)


@pytest.mark.parametrize(
    "reply",
    [
        {"text": "<html>proxy error</html>"},
        {"json": {"files": {}}},
        {"json": ["not", "an", "object"]},
        {"json": {"result": None}},
        {"json": {"result": {"success": "sk-secret-value", "detail": "x"}}},
    ],
    ids=["not_json", "no_result", "a_list", "null_result", "invalid_result"],
)
def test_an_unreadable_reply_may_have_run_and_never_crashes(tmp_path, reply):
    remote = _replying_remote(tmp_path, lambda request: httpx.Response(200, **reply))
    result = asyncio.run(remote.execute(_click(1)))
    assert not result.success and result.failure_category is FailureCategory.EXECUTION_ERROR
    assert result.detail.startswith("Run environment gave no good answer, the click may have partly run: ")
    assert "sk-secret-value" not in result.detail


@pytest.mark.parametrize("failure", ["bad_base64", "write"])
def test_a_screenshot_that_cannot_be_saved_keeps_the_action_that_ran(tmp_path, monkeypatch, failure):
    good = base64.b64encode(b"{}").decode()
    png = "abc" if failure == "bad_base64" else base64.b64encode(PNG).decode()
    real_write = Path.write_bytes

    def write(path, data):
        if failure == "write" and path.suffix == ".png":
            raise OSError("disk full")
        return real_write(path, data)

    monkeypatch.setattr(Path, "write_bytes", write)
    reply = _ok_reply(artifact_path=png, execution_trace_artifact_path=good)
    result = asyncio.run(_replying_remote(tmp_path, lambda request: httpx.Response(200, json=reply)).execute(_click(1)))
    error = "Error" if failure == "bad_base64" else "OSError"
    assert result.success and result.artifact_path is None
    assert result.detail == f"clicked; its after screenshot could not be saved: {error}"
    assert Path(result.execution_trace_artifact_path).read_bytes() == b"{}"


def test_a_batch_child_whose_reply_times_out_may_have_run(tmp_path):
    sent = []

    def handler(request):
        sent.append(request)
        if len(sent) == 2:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json=_ok_reply())

    result = asyncio.run(_replying_remote(tmp_path, handler).execute(_batch(_click(1), _click(2), _click(3))))
    assert not result.success and result.batch_failed_index == 1 and len(sent) == 2
    assert "may have partly run" in result.detail


# --- KAN-435: takeover input says whether it may have run ----------------------------------------------------------


def _send_input(tmp_path, handler):
    remote = _replying_remote(tmp_path, handler)
    return asyncio.run(remote.user_input("run-1", input_type="type", text="typed-words"))


@pytest.mark.parametrize(
    ("handler", "may_have_run"),
    [
        (_raising(httpx.ReadTimeout), True),
        (_raising(httpx.RemoteProtocolError), True),
        (lambda request: httpx.Response(503), True),
        (_raising(httpx.ConnectError), False),
        (lambda request: httpx.Response(401), False),
        (lambda request: httpx.Response(422), False),
    ],
    ids=["read_timeout", "dropped", "5xx", "connect_error", "401", "422"],
)
def test_takeover_input_says_whether_it_may_have_run(tmp_path, handler, may_have_run):
    with pytest.raises(GuestUnavailableError) as caught:
        _send_input(tmp_path, handler)
    expected = (
        "The run environment gave no good answer; your input may have run. Check the screen before you send it again."
        if may_have_run else "The run environment is unreachable; your input did not run."
    )
    assert str(caught.value) == expected
    assert isinstance(caught.value.__cause__, httpx.HTTPError)


@pytest.mark.parametrize(
    "reply",
    [{"text": "<html>proxy error</html>"}, {"json": ["ok"]}, {"json": None}, {"json": {}}],
    ids=["not_json", "a_list", "null", "no_ok"],
)
def test_an_unreadable_takeover_reply_may_have_run(tmp_path, reply):
    with pytest.raises(GuestUnavailableError, match="your input may have run"):
        _send_input(tmp_path, lambda request: httpx.Response(200, **reply))


def test_a_takeover_reply_of_not_ok_is_still_false(tmp_path):
    assert _send_input(tmp_path, lambda request: httpx.Response(200, json={"ok": False})) is False


@pytest.mark.parametrize(
    "reply",
    [{"text": "<html>bad</html>"}, {"json": ["detail"]}, {"json": {}}, {"json": {"detail": [1]}}],
    ids=["not_json", "a_list", "no_detail", "detail_not_text"],
)
def test_a_takeover_400_without_a_reason_is_bad_input(tmp_path, reply):
    with pytest.raises(ValueError) as caught:
        _send_input(tmp_path, lambda request: httpx.Response(400, **reply))
    assert type(caught.value) is ValueError and str(caught.value) == "bad input"


# ── a screenshot the guest cannot read (KAN-674) ────────────────


class CountingGuestExecutor(FakeGuestExecutor):
    """Each capture writes its own file."""

    def __init__(self, tmp: Path) -> None:
        super().__init__(tmp)
        self.captured: list[Path] = []

    async def capture(self) -> CaptureFrame:
        path = self.tmp / f"guest_frame_{len(self.captured)}.png"
        path.write_bytes(PNG)
        self.captured.append(path)
        return CaptureFrame(artifact_path=str(path), width=1280, height=800, visual_velocity=0.01)


def _unreadable_guest(tmp_path, monkeypatch, failures):
    """The guest's screenshot reads fail ``failures`` times (None: always). No pause is slept."""
    guest = CountingGuestExecutor(tmp_path)
    remote = RemoteDesktopExecutor(
        "http://guest", TOKEN, artifact_dir=tmp_path / "host",
        transport=httpx.ASGITransport(app=create_guest_app(guest, TOKEN)),
    )
    read_bytes = Path.read_bytes
    reads: list[Path] = []

    def flaky(path):
        if path in guest.captured:
            reads.append(path)
            if failures is None or len(reads) <= failures:
                raise PermissionError(13, "Permission denied", str(path))
        return read_bytes(path)

    async def no_pause(seconds):
        return None

    monkeypatch.setattr(Path, "read_bytes", flaky)
    monkeypatch.setattr(asyncio, "sleep", no_pause)
    return remote, guest


def test_a_screenshot_read_that_fails_once_is_tried_again(tmp_path, monkeypatch):
    remote, guest = _unreadable_guest(tmp_path, monkeypatch, failures=1)
    frame = asyncio.run(remote.capture())
    assert Path(frame.artifact_path).read_bytes() == PNG
    assert len(guest.captured) == 1


def test_a_screenshot_read_that_keeps_failing_names_the_cause(tmp_path, monkeypatch):
    remote, guest = _unreadable_guest(tmp_path, monkeypatch, failures=None)
    with pytest.raises(GuestUnavailableError) as info:
        asyncio.run(remote.capture())
    assert "The screenshot could not be read: PermissionError: Permission denied" in str(info.value)
    assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
    assert len(guest.captured) == 3
    assert not any(path.exists() for path in guest.captured)


def test_a_screenshot_unreadable_for_one_capture_is_taken_again(tmp_path, monkeypatch):
    # Six reads are all one capture makes: the first and one after each wait.
    remote, guest = _unreadable_guest(tmp_path, monkeypatch, failures=6)
    frame = asyncio.run(remote.capture())
    assert Path(frame.artifact_path).read_bytes() == PNG
    assert len(guest.captured) == 2
    assert not any(path.exists() for path in guest.captured)


def _failing_capture(tmp_path, monkeypatch, **body):
    async def no_pause(seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_pause)
    transport = httpx.MockTransport(lambda request: httpx.Response(500, **body))
    return RemoteDesktopExecutor("http://guest", TOKEN, artifact_dir=tmp_path, transport=transport)


@pytest.mark.parametrize("body", [{"text": "boom"}, {"json": {"detail": 5}}, {"json": ["boom"]}])
def test_a_capture_500_without_a_text_detail_keeps_its_message(tmp_path, monkeypatch, body):
    remote = _failing_capture(tmp_path, monkeypatch, **body)
    with pytest.raises(GuestUnavailableError) as info:
        asyncio.run(remote.capture())
    assert str(info.value) == f"guest agent at http://guest failed on /capture: {info.value.__cause__}"


def test_a_capture_error_detail_is_masked(tmp_path, monkeypatch):
    remote = _failing_capture(tmp_path, monkeypatch, json={"detail": "cannot read hunter2-secret"})
    remote._secrets_used[""] = {"hunter2-secret"}
    with pytest.raises(GuestUnavailableError) as info:
        asyncio.run(remote.capture())
    assert "cannot read" in str(info.value) and "hunter2-secret" not in str(info.value)
