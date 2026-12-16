"""Tests for the desktop API routes."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from operon.core.runtime import current_runtime
from operon.models.common import (
    FailureCategory,
    RunFailureCause,
    RunResponse,
    RunStatus,
)
from operon.store.run_store import FileBackedRunStore


@pytest.fixture
def client():
    """Create a test client with mocked desktop agent loop."""
    from operon.api.server import app

    return TestClient(app)


def _mock_run_response(status: RunStatus = RunStatus.RUNNING) -> RunResponse:
    return RunResponse(
        run_id="test-run-1",
        status=status,
        intent="Open Calculator",
        step_count=1,
    )



def test_desktop_run_task(client: TestClient) -> None:
    """POST /desktop/run-task should create a desktop run."""
    mock_response = _mock_run_response(RunStatus.PENDING)

    with patch("operon.api.routes.desktop.get_desktop_agent_loop") as mock_loop:
        mock_loop.return_value.start_run = AsyncMock(return_value=mock_response)
        mock_loop.return_value.executor.reset_desktop = AsyncMock()
        resp = client.post(
            "/desktop/run-task",
            json={"intent": "Open Calculator"},
        )

    assert resp.status_code == 202
    data = resp.json()
    assert data["run_id"] == "test-run-1"
    assert data["intent"] == "Open Calculator"


def test_desktop_step(client: TestClient) -> None:
    """POST /desktop/step should advance a desktop run."""
    mock_response = _mock_run_response(RunStatus.RUNNING)

    with _saved_waiting(RunStatus.RUNNING), patch("operon.api.routes.desktop.get_desktop_agent_loop") as mock_loop:
        mock_loop.return_value.step_run = AsyncMock(return_value=mock_response)
        resp = client.post(
            "/desktop/step",
            json={"run_id": "test-run-1"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "running"


def test_desktop_step_not_found(client: TestClient) -> None:
    """POST /desktop/step with unknown run_id should return 404."""
    with patch("operon.api.routes.desktop.get_desktop_agent_loop") as mock_loop:
        mock_loop.return_value.step_run = AsyncMock(side_effect=ValueError("Run not found"))
        resp = client.post(
            "/desktop/step",
            json={"run_id": "nonexistent"},
        )

    assert resp.status_code == 404


async def _running_desktop_store(tmp_path):
    """A desktop run store with one live run, the state a step crash must finish."""
    store = FileBackedRunStore(tmp_path, environment="desktop")
    record = store.create_run("Open Calculator")
    record = await store.set_status(record.run_id, RunStatus.RUNNING)
    return store, record


def _crashing_desktop_loop(store: FileBackedRunStore, error: BaseException):
    return SimpleNamespace(
        run_store=store,
        step_run=AsyncMock(side_effect=error),
        _run_log_path=lambda run_id: str(store.run_log_path(run_id)),
    )


async def test_a_crashing_desktop_step_marks_the_run_failed_and_saves_why(client: TestClient, tmp_path) -> None:
    """A desktop step that raises must fail the run and record why, as the browser step does."""
    store, record = await _running_desktop_store(tmp_path)
    loop = _crashing_desktop_loop(store, RuntimeError("model exploded"))

    with (
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=loop),
        patch("operon.api.runtime.loops.desktop_read_view", return_value=SimpleNamespace(run_store=store)),
        patch("operon.api.runtime.events.publish_run_completed"),
    ):
        resp = client.post("/desktop/step", json={"run_id": record.run_id})

    assert resp.status_code == 200
    assert resp.json()["status"] == "failed"
    assert resp.json()["run_id"] == record.run_id
    state = await store.get_run(record.run_id)
    assert state is not None
    assert state.status is RunStatus.FAILED
    assert state.failure_cause is RunFailureCause.RUN_CRASHED
    assert state.failure_detail == "RuntimeError: model exploded"
    last = json.loads(store.run_log_path(record.run_id).read_text(encoding="utf-8").splitlines()[-1])
    assert last["record_type"] == "run_end"
    assert last["failure"]["category"] == FailureCategory.EXECUTION_ERROR.value
    assert last["failure_cause"] == "run_crashed"
    assert last["message"] == "RuntimeError: model exploded"


async def test_a_desktop_step_crashing_on_a_validation_error_marks_the_run_failed(client: TestClient, tmp_path) -> None:
    """A pydantic ValidationError is a ValueError, but it is a crash mid-step, not a missing run."""

    class _Strict(BaseModel):
        x: int

    try:
        _Strict(x="not a number")
    except ValueError as exc:
        crash = exc

    store, record = await _running_desktop_store(tmp_path)
    loop = _crashing_desktop_loop(store, crash)

    with (
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=loop),
        patch("operon.api.runtime.loops.desktop_read_view", return_value=SimpleNamespace(run_store=store)),
        patch("operon.api.runtime.events.publish_run_completed"),
    ):
        resp = client.post("/desktop/step", json={"run_id": record.run_id})

    assert resp.status_code == 200
    assert resp.json()["status"] == "failed"
    state = await store.get_run(record.run_id)
    assert state is not None
    assert state.status is RunStatus.FAILED
    assert state.failure_cause is RunFailureCause.RUN_CRASHED


def test_a_crashing_desktop_step_that_cannot_be_marked_failed_is_500(client: TestClient, tmp_path) -> None:
    """When the run is already gone, the crash is still reported instead of left running."""
    store = FileBackedRunStore(tmp_path, environment="desktop")
    loop = _crashing_desktop_loop(store, RuntimeError("model exploded"))

    with _saved_waiting(RunStatus.RUNNING, "test-run-1"), patch(
        "operon.api.routes.desktop.get_desktop_agent_loop", return_value=loop
    ):
        resp = client.post("/desktop/step", json={"run_id": "test-run-1"})

    assert resp.status_code == 500
    assert resp.json()["detail"] == "model exploded"


def test_desktop_get_run(client: TestClient) -> None:
    """GET /desktop/run/{id} should return run state."""
    from operon.models.state import AgentState

    mock_state = AgentState(
        run_id="test-run-1",
        intent="Open Calculator",
        status=RunStatus.RUNNING,
    )

    with patch("operon.api.runtime.loops.desktop_read_view") as mock_loop:
        mock_loop.return_value.run_store.get_run = AsyncMock(return_value=mock_state)
        resp = client.get("/desktop/run/test-run-1")

    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == "test-run-1"


def test_desktop_get_run_not_found(client: TestClient) -> None:
    """GET /desktop/run/{id} with unknown id should return 404."""
    with patch("operon.api.runtime.loops.desktop_read_view") as mock_loop:
        mock_loop.return_value.run_store.get_run = AsyncMock(return_value=None)
        resp = client.get("/desktop/run/nonexistent")

    assert resp.status_code == 404


def _saved_waiting(status: RunStatus = RunStatus.WAITING_FOR_USER, run_id: str = "run-1"):
    """A desktop run saved on disk: the route reads it before it starts the machine."""
    from operon.models.state import AgentState

    waiting = AgentState(run_id=run_id, intent="x", status=status)
    view = SimpleNamespace(run_store=SimpleNamespace(get_run=AsyncMock(return_value=waiting)))
    return patch("operon.api.runtime.loops.desktop_read_view", return_value=view)


def test_desktop_resume(client: TestClient) -> None:
    """POST /desktop/resume should resume a paused desktop run."""
    mock_response = _mock_run_response(RunStatus.RUNNING)

    with _saved_waiting(), patch("operon.api.routes.desktop.get_desktop_agent_loop") as mock_loop:
        mock_loop.return_value.resume_run = AsyncMock(return_value=mock_response)
        resp = client.post(
            "/desktop/resume",
            json={"run_id": "test-run-1"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "running"


def test_desktop_resume_not_found(client: TestClient) -> None:
    """POST /desktop/resume with bad run_id should return 404."""
    with patch("operon.api.routes.desktop.get_desktop_agent_loop") as mock_loop:
        mock_loop.return_value.resume_run = AsyncMock(side_effect=ValueError("invalid"))
        resp = client.post(
            "/desktop/resume",
            json={"run_id": "bad-id"},
        )

    assert resp.status_code == 404


def test_desktop_stop_cancels_desktop_store_run(client: TestClient) -> None:
    """POST /desktop/stop should cancel through the desktop loop/store."""
    from operon.models.state import AgentState

    mock_state = AgentState(
        run_id="test-run-1",
        intent="Open Calculator",
        status=RunStatus.RUNNING,
        step_count=3,
    )
    cancelled_state = mock_state.model_copy(update={"status": RunStatus.CANCELLED})
    mock_loop = SimpleNamespace(
        run_store=SimpleNamespace(
            get_run=AsyncMock(return_value=mock_state),
            set_status=AsyncMock(return_value=cancelled_state),
        ),
        _cleanup_completed_run=AsyncMock(),
    )

    with (
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=mock_loop),
        patch("operon.api.runtime.loops.desktop_read_view", return_value=mock_loop),
    ):
        resp = client.post(
            "/desktop/stop",
            json={"run_id": "test-run-1"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "cancelled"
    mock_loop.run_store.set_status.assert_awaited_once_with("test-run-1", RunStatus.CANCELLED)
    mock_loop._cleanup_completed_run.assert_awaited_once_with("test-run-1")


def test_desktop_stop_by_id(client: TestClient) -> None:
    """POST /desktop/run/{id}/stop should expose path-style cancellation."""
    from operon.models.state import AgentState

    cancelled_state = AgentState(
        run_id="test-run-1",
        intent="Open Calculator",
        status=RunStatus.CANCELLED,
        step_count=3,
    )
    mock_loop = SimpleNamespace(
        run_store=SimpleNamespace(get_run=AsyncMock(return_value=cancelled_state)),
        _cleanup_completed_run=AsyncMock(),
    )

    with (
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=mock_loop),
        patch("operon.api.runtime.loops.desktop_read_view", return_value=mock_loop),
    ):
        resp = client.post("/desktop/run/test-run-1/stop")

    assert resp.status_code == 200
    assert resp.json() == {"run_id": "test-run-1", "status": "cancelled"}


def test_desktop_cleanup(client: TestClient) -> None:
    """POST /desktop/cleanup should call executor.cleanup_run."""
    with patch("operon.api.routes.desktop.get_desktop_agent_loop") as mock_loop:
        mock_executor = mock_loop.return_value.executor
        mock_executor.cleanup_run.return_value = 2
        resp = client.post(
            "/desktop/cleanup",
            json={"run_id": "test-run-1"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == "test-run-1"
    assert data["closed_count"] == 2
    assert "2 application" in data["detail"]


def test_desktop_cleanup_no_apps(client: TestClient) -> None:
    """POST /desktop/cleanup with nothing to close returns 0."""
    with patch("operon.api.routes.desktop.get_desktop_agent_loop") as mock_loop:
        mock_executor = mock_loop.return_value.executor
        mock_executor.cleanup_run.return_value = 0
        resp = client.post(
            "/desktop/cleanup",
            json={"run_id": "test-run-empty"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["closed_count"] == 0


def test_browser_cleanup(client: TestClient) -> None:
    """POST /cleanup should call executor.cleanup_run for browser runs."""
    with patch("operon.api.routes.browser.get_agent_loop") as mock_loop:
        mock_executor = mock_loop.return_value.executor
        mock_executor.cleanup_run.return_value = 1
        resp = client.post(
            "/cleanup",
            json={"run_id": "browser-run-1"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == "browser-run-1"
    assert data["closed_count"] == 1
    assert "1 browser session" in data["detail"]


def test_browser_cleanup_without_support(client: TestClient) -> None:
    """POST /cleanup should return a no-op response if cleanup is unsupported."""
    with patch("operon.api.routes.browser.get_agent_loop") as mock_loop:
        del mock_loop.return_value.executor.cleanup_run
        resp = client.post(
            "/cleanup",
            json={"run_id": "browser-run-2"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == "browser-run-2"
    assert data["closed_count"] == 0
    assert "does not support cleanup" in data["detail"]


def test_browser_cleanup_waits_until_the_session_is_closed(client: TestClient) -> None:
    """POST /cleanup awaits aclose_run before it reports the browser closed."""
    events: list[str] = []

    async def aclose_run(run_id: str) -> int:
        events.append("start")
        await asyncio.sleep(0)
        events.append("done")
        return 1

    with patch("operon.api.routes.browser.get_agent_loop") as mock_loop:
        mock_executor = mock_loop.return_value.executor
        mock_executor.aclose_run = aclose_run
        mock_executor.cleanup_run = MagicMock(return_value=1)
        resp = client.post(
            "/cleanup",
            json={"run_id": "browser-run-1"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["closed_count"] == 1
    assert "1 browser session" in data["detail"]
    assert events == ["start", "done"]
    mock_executor.cleanup_run.assert_not_called()


# ── desktop agent loop configuration tests ──────────────────────


def test_desktop_agent_loop_is_built_with_the_thin_layers() -> None:
    """get_desktop_agent_loop wires the Gemini computer use backend into the thin policy,
    verifier and recovery."""
    import operon.api.runtime.loops as routes_module
    from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
    from operon.api.runtime_config import RuntimeModeConfig

    # Reset the singleton so it gets rebuilt
    original = current_runtime().desktop_loop
    current_runtime().desktop_loop = None

    config = RuntimeModeConfig(backend="computer_use", primary_model="gemini-3-flash-preview")

    try:
        with (
            patch("operon.api.runtime.loops.desktop_mode_config", return_value=config),
            patch("operon.api.runtime.services.desktop_mode_config", return_value=config),
            patch("operon.api.runtime.loops.desktop_provider"),
            patch("operon.api.runtime.loops.FileBackedRunStore"),
            patch("operon.api.runtime.loops.FileBackedMemoryStore"),
            patch("operon.api.runtime.loops.ScreenCaptureService"),
            patch("operon.api.runtime.loops.AgentLoop") as mock_loop,
        ):
            routes_module.get_desktop_agent_loop()

            kwargs = mock_loop.call_args.kwargs
            assert isinstance(kwargs["policy_service"], ThinPolicy)
            assert isinstance(kwargs["verifier_service"], OwnDoneVerifier)
            assert isinstance(kwargs["recovery_manager"], ThinRecovery)
            assert "harness_profile" not in kwargs
    finally:
        current_runtime().desktop_loop = original


# ── UIElementType._missing_ tests ──────────────────────────────


def test_ui_element_type_missing_accepts_arbitrary_strings() -> None:
    """UIElementType._missing_ should accept arbitrary strings like 'menu_item', 'toolbar'."""
    from operon.models.perception import UIElementType

    menu_item = UIElementType("menu_item")
    assert menu_item.value == "menu_item"
    assert isinstance(menu_item, UIElementType)

    toolbar = UIElementType("toolbar")
    assert toolbar.value == "toolbar"
    assert isinstance(toolbar, UIElementType)

    taskbar_icon = UIElementType("taskbar_icon")
    assert taskbar_icon.value == "taskbar_icon"
    assert isinstance(taskbar_icon, UIElementType)


def test_ui_element_type_known_values_still_work() -> None:
    """Known UIElementType values should still resolve normally."""
    from operon.models.perception import UIElementType

    assert UIElementType("button") is UIElementType.BUTTON
    assert UIElementType("window") is UIElementType.WINDOW
    assert UIElementType("unknown") is UIElementType.UNKNOWN


def test_ui_element_type_window_exists() -> None:
    """UIElementType.WINDOW should exist and have value 'window'."""
    from operon.models.perception import UIElementType

    assert hasattr(UIElementType, "WINDOW")
    assert UIElementType.WINDOW.value == "window"


# ── ActionType desktop additions ────────────────────────────────


def test_action_type_has_desktop_actions() -> None:
    """ActionType should include LAUNCH_APP, HOTKEY, and WAIT_FOR_USER."""
    from operon.models.policy import ActionType

    assert hasattr(ActionType, "LAUNCH_APP")
    assert ActionType.LAUNCH_APP.value == "launch_app"
    assert hasattr(ActionType, "HOTKEY")
    assert ActionType.HOTKEY.value == "hotkey"
    assert hasattr(ActionType, "WAIT_FOR_USER")
    assert ActionType.WAIT_FOR_USER.value == "wait_for_user"


# ── new desktop action type and validation tests ─────────────────


def test_action_type_has_all_new_types() -> None:
    """ActionType should include all 8 new desktop action types."""
    from operon.models.policy import ActionType

    new_types = {
        "DOUBLE_CLICK": "double_click",
        "RIGHT_CLICK": "right_click",
        "DRAG": "drag",
        "SCROLL": "scroll",
        "HOVER": "hover",
        "READ_CLIPBOARD": "read_clipboard",
        "WRITE_CLIPBOARD": "write_clipboard",
        "SCREENSHOT_REGION": "screenshot_region",
    }
    for attr, value in new_types.items():
        assert hasattr(ActionType, attr), f"ActionType missing {attr}"
        assert ActionType(value).value == value


def test_double_click_action_valid() -> None:
    """DOUBLE_CLICK with x,y should be valid."""
    from operon.models.policy import ActionType, AgentAction

    action = AgentAction(action_type=ActionType.DOUBLE_CLICK, x=100, y=200)
    assert action.action_type is ActionType.DOUBLE_CLICK
    assert action.x == 100
    assert action.y == 200


def test_double_click_rejects_text() -> None:
    """DOUBLE_CLICK with text should raise ValueError."""
    from operon.models.policy import ActionType, AgentAction

    with pytest.raises(Exception):
        AgentAction(action_type=ActionType.DOUBLE_CLICK, x=100, y=200, text="bad")


def test_drag_action_valid() -> None:
    """DRAG with all 4 coordinates should be valid."""
    from operon.models.policy import ActionType, AgentAction

    action = AgentAction(action_type=ActionType.DRAG, x=10, y=20, x_end=300, y_end=400)
    assert action.x_end == 300
    assert action.y_end == 400


def test_drag_missing_x_end_fails() -> None:
    """DRAG without x_end should raise ValueError."""
    from operon.models.policy import ActionType, AgentAction

    with pytest.raises(Exception):
        AgentAction(action_type=ActionType.DRAG, x=10, y=20, y_end=400)


def test_scroll_action_valid() -> None:
    """SCROLL with scroll_amount and coordinates should be valid."""
    from operon.models.policy import ActionType, AgentAction

    action = AgentAction(action_type=ActionType.SCROLL, scroll_amount=3, x=100, y=200)
    assert action.scroll_amount == 3


def test_scroll_zero_amount_fails() -> None:
    """SCROLL with scroll_amount=0 should raise ValueError."""
    from operon.models.policy import ActionType, AgentAction

    with pytest.raises(Exception):
        AgentAction(action_type=ActionType.SCROLL, scroll_amount=0, x=100, y=200)


def test_scroll_rejects_x_end() -> None:
    """SCROLL with x_end should raise ValueError."""
    from operon.models.policy import ActionType, AgentAction

    with pytest.raises(Exception):
        AgentAction(action_type=ActionType.SCROLL, scroll_amount=3, x=100, y=200, x_end=500)


def test_hover_action_valid() -> None:
    """HOVER with x,y should be valid."""
    from operon.models.policy import ActionType, AgentAction

    action = AgentAction(action_type=ActionType.HOVER, x=100, y=200)
    assert action.action_type is ActionType.HOVER


def test_read_clipboard_action_valid() -> None:
    """READ_CLIPBOARD with no fields should be valid."""
    from operon.models.policy import ActionType, AgentAction

    action = AgentAction(action_type=ActionType.READ_CLIPBOARD)
    assert action.action_type is ActionType.READ_CLIPBOARD


def test_read_clipboard_rejects_text() -> None:
    """READ_CLIPBOARD with text should raise ValueError."""
    from operon.models.policy import ActionType, AgentAction

    with pytest.raises(Exception):
        AgentAction(action_type=ActionType.READ_CLIPBOARD, text="bad")


def test_write_clipboard_action_valid() -> None:
    """WRITE_CLIPBOARD with text should be valid."""
    from operon.models.policy import ActionType, AgentAction

    action = AgentAction(action_type=ActionType.WRITE_CLIPBOARD, text="hello")
    assert action.text == "hello"


def test_write_clipboard_rejects_coords() -> None:
    """WRITE_CLIPBOARD with x,y should raise ValueError."""
    from operon.models.policy import ActionType, AgentAction

    with pytest.raises(Exception):
        AgentAction(action_type=ActionType.WRITE_CLIPBOARD, text="hello", x=100, y=200)


def test_screenshot_region_action_valid() -> None:
    """SCREENSHOT_REGION with all 4 coordinates should be valid."""
    from operon.models.policy import ActionType, AgentAction

    action = AgentAction(action_type=ActionType.SCREENSHOT_REGION, x=10, y=20, x_end=200, y_end=300)
    assert action.x_end == 200
    assert action.y_end == 300


def test_existing_click_rejects_new_fields() -> None:
    """CLICK with x_end should raise ValueError."""
    from operon.models.policy import ActionType, AgentAction

    with pytest.raises(Exception):
        AgentAction(action_type=ActionType.CLICK, x=100, y=200, x_end=300)


def test_existing_stop_rejects_new_fields() -> None:
    """STOP with scroll_amount should raise ValueError."""
    from operon.models.policy import ActionType, AgentAction

    with pytest.raises(Exception):
        AgentAction(action_type=ActionType.STOP, scroll_amount=5)


@pytest.mark.parametrize("path", ["/cleanup", "/desktop/cleanup"])
def test_cleanup_rejects_invalid_run_id(path: str) -> None:
    from operon.api.server import app

    resp = TestClient(app).post(path, json={"run_id": "../../etc"})
    assert resp.status_code == 404


def test_desktop_run_task_refuses_a_blocked_start_url(client: TestClient) -> None:
    """A start_url outside OPERON_TRUST_ALLOW_DOMAINS is a 400, not a run."""
    from operon.agent.loop import StartUrlBlockedError

    with patch("operon.api.routes.desktop.get_desktop_agent_loop") as mock_loop:
        mock_loop.return_value.start_run = AsyncMock(side_effect=StartUrlBlockedError("start_url blocked"))
        resp = client.post("/desktop/run-task", json={"intent": "Look around", "start_url": "https://evil.test/"})

    assert resp.status_code == 400
    assert "blocked" in resp.json()["detail"]


def test_desktop_stop_unknown_run_is_404(client: TestClient) -> None:
    mock_loop = SimpleNamespace(run_store=SimpleNamespace(get_run=AsyncMock(return_value=None)))

    with (
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=mock_loop),
        patch("operon.api.runtime.loops.desktop_read_view", return_value=mock_loop),
    ):
        resp = client.post("/desktop/stop", json={"run_id": "nope"})

    assert resp.status_code == 404


def test_desktop_stop_still_cancels_when_cleanup_fails(client: TestClient) -> None:
    from operon.models.state import AgentState

    running = AgentState(run_id="test-run-1", intent="Open Calculator", status=RunStatus.RUNNING)
    mock_loop = SimpleNamespace(
        run_store=SimpleNamespace(
            get_run=AsyncMock(return_value=running),
            set_status=AsyncMock(return_value=running.model_copy(update={"status": RunStatus.CANCELLED})),
        ),
        _cleanup_completed_run=AsyncMock(side_effect=RuntimeError("app would not close")),
    )

    with (
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=mock_loop),
        patch("operon.api.runtime.loops.desktop_read_view", return_value=mock_loop),
    ):
        resp = client.post("/desktop/stop", json={"run_id": "test-run-1"})

    assert resp.status_code == 200
    assert resp.json()["status"] == "cancelled"


def test_desktop_stop_leaves_a_finished_run_alone(client: TestClient) -> None:
    from operon.models.state import AgentState

    done = AgentState(run_id="test-run-1", intent="Open Calculator", status=RunStatus.SUCCEEDED)
    mock_loop = SimpleNamespace(
        run_store=SimpleNamespace(get_run=AsyncMock(return_value=done), set_status=AsyncMock()),
        _cleanup_completed_run=AsyncMock(),
    )

    with (
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=mock_loop),
        patch("operon.api.runtime.loops.desktop_read_view", return_value=mock_loop),
    ):
        resp = client.post("/desktop/stop", json={"run_id": "test-run-1"})

    assert resp.json()["status"] == "succeeded"
    mock_loop.run_store.set_status.assert_not_awaited()
    mock_loop._cleanup_completed_run.assert_not_awaited()


def test_desktop_resume_of_a_run_under_takeover_is_a_409(client: TestClient) -> None:
    from operon.agent.loop import TakeoverActiveError

    with _saved_waiting(), patch("operon.api.routes.desktop.get_desktop_agent_loop") as mock_loop:
        mock_loop.return_value.resume_run = AsyncMock(side_effect=TakeoverActiveError("hand it back"))
        resp = client.post("/desktop/resume", json={"run_id": "run-1"})

    assert resp.status_code == 409
