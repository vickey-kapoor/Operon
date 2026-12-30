"""What a step event tells a client (operon.api.runtime.events)."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from operon.agent import tools
from operon.agent.actions.translation import build_policy_decision
from operon.api import ws_stream
from operon.api.routes import browser as browser_routes
from operon.api.runtime import events as runtime_events
from operon.api.runtime import tasks
from operon.core import vault
from operon.core.runtime import current_runtime
from operon.executor import live_view
from operon.executor.desktop import DesktopExecutor
from operon.executor.live_view import LiveViewMixin
from operon.models.common import RunResponse, RunStatus, StepRequest, StopReason
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store import background_writer
from operon.store.run_logger import append_step_log
from tests.fixtures.batches import batch, failed_batch, stopped_batch, untyped
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, RecordingExecutor, build_loop
from tests.fixtures.step_rows import step_row


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    sent: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", sent.append)
    return sent


def _write_row(root: Path, decision: dict, perception: dict | None = None) -> None:
    """A raw step row, past the logger's own masking, so a test sees the masking of the event itself."""
    (root / "run-1").mkdir(parents=True)
    (root / "run-1" / "run.jsonl").write_text(json.dumps(_row(decision, perception)) + "\n", encoding="utf-8")


def _row(decision: object, perception: object = None) -> dict:
    return {"step_index": 1, "policy_decision": decision, "perception": perception}


def _loop(root: Path, executor=None):
    return SimpleNamespace(run_store=SimpleNamespace(root_dir=root), executor=executor or SimpleNamespace())


def _response() -> RunResponse:
    return RunResponse(run_id="run-1", status=RunStatus.RUNNING, intent="x", step_count=1)


@pytest.mark.parametrize(
    ("action", "target", "value"),
    [
        ({"action_type": "navigate", "url": "https://example.com/products?page=2"}, "example.com/products", None),
        ({"action_type": "type", "target_element_id": "email", "text": "ada@example.com"}, "email", "ada@example.com"),
        ({"action_type": "hotkey", "key": "ctrl+a"}, "ctrl+a", None),
        ({"action_type": "launch_app", "text": "notepad"}, "notepad", None),
        ({"action_type": "scroll", "scroll_amount": 300}, "up", None),
        ({"action_type": "scroll", "scroll_amount": -300}, "down", None),
        ({"action_type": "scroll", "scroll_amount": 300, "horizontal": True}, "right", None),
        ({"action_type": "scroll", "scroll_amount": -300, "horizontal": True}, "left", None),
        ({"action_type": "click", "target_element_id": "submit"}, "submit", None),
    ],
)
def test_each_action_type_reports_its_target(action: dict, target: str, value: str | None) -> None:
    assert runtime_events._action_target(action) == (target, value)


def test_a_tool_step_shows_the_tool_call_as_its_target(tmp_path: Path, published) -> None:
    # Built the way the backend builds it, so the event sees the real serialized action.
    decision = build_policy_decision(
        {"action": {"action_type": "tool", "tool": tools.READ_FILE, "tool_args": {"path": "notes.txt"}}, "rationale": "read it", "confidence": 0.8}
    )

    event = runtime_events._build_step_event(_response(), _row(decision.model_dump(mode="json")))

    assert event["action_type"] == "tool"
    assert event["action_target"] == tools.summary(tools.READ_FILE, {"path": "notes.txt"})
    assert "notes.txt" in event["action_target"]
    assert not [e for e in published if e["type"] == "action_intent"]  # a tool has no point on screen


def test_a_step_event_carries_the_decision_and_the_perception_summary(published) -> None:
    row = _row(
        {
            "action": {"action_type": "type", "target_element_id": "email", "text": "ada@example.com"},
            "confidence": 0.9,
            "active_subgoal": "fill the email",
            "rule_name": None,
            "rationale": "the email box is empty",
            "expected_change": "the box shows the address",
        },
        perception={"page_hint": "form", "visible_elements": [{"element_id": "e", "text": "Email"}, {}], "focused_element_id": "e"},
    )

    event = runtime_events._build_step_event(_response(), row)

    assert event == {
        "type": "step",
        "run_id": "run-1",
        "step": 1,
        "status": "running",
        "confidence": 0.9,
        "subgoal": "fill the email",
        "action_type": "type",
        "rule_name": None,
        "rationale": "the email box is empty",
        "action_expected_change": "the box shows the address",
        "action_target": "email",
        "action_value": "ada@example.com",
        "perception": "form . focus: Email",
    }


def test_the_perception_summary_counts_elements_when_nothing_has_focus() -> None:
    assert runtime_events._perception_summary({"page_hint": "list", "visible_elements": [{}, {}, {}]}) == "list . 3 elements"
    assert runtime_events._perception_summary(None) is None


@pytest.mark.parametrize("row", [None, {"step_index": 1}, _row("not a decision"), _row({"confidence": 0.9})])
def test_a_missing_or_broken_decision_still_sends_a_bare_step(published, row) -> None:
    event = runtime_events._build_step_event(_response(), row)

    assert event == {"type": "step", "run_id": "run-1", "step": 1, "status": "running"}
    assert published == []


def test_an_unknown_screen_size_falls_back_to_1920x1080(published) -> None:
    runtime_events._build_step_event(_response(), _row({"action": {"action_type": "click", "x": 10, "y": 20}}))

    [intent] = published
    assert (intent["x"], intent["y"], intent["viewport_w"], intent["viewport_h"]) == (10, 20, 1920, 1080)


async def test_a_desktop_point_is_sent_in_the_frame_of_the_screenshot(tmp_path: Path, monkeypatch, published) -> None:
    """A desktop executor names no viewport, and the saved point is on the whole virtual desktop."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    row = _row({"action": {"action_type": "click", "x": 2570, "y": 40}}, {"monitor_origin": [2560, 0]})
    row["before_artifact_path"] = str(tmp_path / "run-1" / "before.png")
    (tmp_path / "run-1").mkdir()
    Image.new("RGB", (1600, 900)).save(row["before_artifact_path"])
    (tmp_path / "run-1" / "run.jsonl").write_text(json.dumps(row), encoding="utf-8")

    await runtime_events.publish_step_outcome(_loop(tmp_path), _response(), runtime_events.StepStart(live=True))

    [intent] = [e for e in published if e["type"] == "action_intent"]
    assert (intent["x"], intent["y"], intent["viewport_w"], intent["viewport_h"]) == (10, 40, 1600, 900)


class _Store:
    def __init__(self, status: RunStatus | None, fail: bool = False) -> None:
        self.state = None if status is None else SimpleNamespace(run_id="run-1", status=status, intent="x", step_count=3)
        self.fail = fail

    async def get_run(self, run_id: str):
        if self.fail:
            raise OSError("disk gone")
        return self.state

    async def set_status(self, run_id: str, status: RunStatus):
        self.state.status = status
        return self.state


@pytest.mark.parametrize(
    "store",
    [_Store(RunStatus.SUCCEEDED), _Store(RunStatus.CANCELLED), _Store(None), _Store(RunStatus.RUNNING, fail=True)],
    ids=["already-succeeded", "already-cancelled", "gone", "store-error"],
)
async def test_mark_run_failed_leaves_finished_or_missing_runs_alone(published, store: _Store) -> None:
    before = None if store.state is None else store.state.status

    assert await runtime_events.mark_run_failed(SimpleNamespace(run_store=store), "run-1") is None
    assert published == []
    assert (None if store.state is None else store.state.status) == before


async def test_mark_run_failed_fails_a_live_run_and_announces_it(published) -> None:
    store = _Store(RunStatus.RUNNING)

    response = await runtime_events.mark_run_failed(SimpleNamespace(run_store=store), "run-1")

    assert response is not None and response.status is RunStatus.FAILED and response.step_count == 3
    assert published == [{"type": "run_completed", "run_id": "run-1", "status": "failed"}]


SECRET = "p@ss!word-4821"


def _secret_decision() -> dict:
    return {
        "action": {"action_type": "type", "target_element_id": f"box {SECRET}", "text": f"my {SECRET}", "x": 10, "y": 20},
        "confidence": 0.9,
        "active_subgoal": f"type {SECRET}",
        "rationale": f"I will use {SECRET}",
        "expected_change": f"the box shows {SECRET}",
    }


_SECRET_PERCEPTION = {"page_hint": f"form {SECRET}", "focused_element_id": "e", "visible_elements": [{"element_id": "e", "text": "x" * 32 + SECRET}]}


async def _publish_waiting_step(root: Path) -> None:
    async def get_run(run_id: str):
        return SimpleNamespace(hitl_message=f"Type {SECRET}?")

    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=root, get_run=get_run), executor=SimpleNamespace())
    response = RunResponse(run_id="run-1", status=RunStatus.WAITING_FOR_USER, intent="x", step_count=1)
    await runtime_events.publish_step_outcome(loop, response, runtime_events.StepStart(live=True))


async def test_every_step_event_masks_a_stored_secret(tmp_path: Path, monkeypatch, published) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    _write_row(tmp_path, _secret_decision(), _SECRET_PERCEPTION)

    await _publish_waiting_step(tmp_path)

    intent, step, hitl = published
    assert [e["type"] for e in published] == ["action_intent", "step", "hitl_required"]
    assert SECRET[:6] not in json.dumps(published)  # the focused text is cut at 40, inside the value
    assert step["rationale"] == intent["rationale"] == hitl["rationale"] == "I will use [secret]"
    assert step["subgoal"] == intent["subgoal"] == hitl["subgoal"] == "type [secret]"
    assert (step["action_target"], step["action_value"]) == ("box [secret]", "my [secret]")
    assert step["action_expected_change"] == "the box shows [secret]"
    assert step["perception"] == f"form [secret] . focus: {'x' * 32}[secret]"
    assert hitl["message"] == "Type [secret]?"
    assert (intent["x"], intent["y"], step["action_type"], step["confidence"]) == (10, 20, "type", 0.9)


@pytest.mark.parametrize(
    "action",
    [{"action_type": "navigate", "url": "https://example.com/" + "a" * 52 + SECRET}, {"action_type": "launch_app", "text": SECRET}],
    ids=["a-url-cut-inside-the-value", "an-app-name"],
)
def test_the_action_target_is_masked_before_it_is_shortened(tmp_path: Path, monkeypatch, published, action: dict) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)

    assert SECRET[:4] not in runtime_events._build_step_event(_response(), _row({"action": action}))["action_target"]


async def test_step_events_withhold_every_text_when_a_stored_secret_is_unreadable(tmp_path: Path, monkeypatch, published) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.vault_dir().mkdir(parents=True)
    (vault.vault_dir() / "broken.secret").write_bytes(b"\xff\xfe\x80")  # a real entry that is not valid UTF-8
    _write_row(tmp_path, _secret_decision(), _SECRET_PERCEPTION)

    await _publish_waiting_step(tmp_path)

    intent, step, hitl = published
    for event, keys in (
        (step, ("rationale", "subgoal", "action_target", "action_value", "action_expected_change")),
        (intent, ("rationale", "subgoal")),
        (hitl, ("rationale", "subgoal", "message")),
    ):
        assert [event[key] for key in keys] == [""] * len(keys)
    assert step["perception"] == "1 elements"  # a count, no text
    assert (step["action_type"], step["status"], intent["x"]) == ("type", "waiting_for_user", 10)


_TYPE = AgentAction(action_type=ActionType.TYPE, text="ada", x=1, y=2)
_CLICK = AgentAction(action_type=ActionType.CLICK, x=3, y=4)
_OUTCOME_KEYS = ("action_ok", "actions_ran", "actions_total", "stopped_before_typing", "failed_on")


def _ran(action: AgentAction, success: bool = True, **fields) -> ExecutedAction:
    return ExecutedAction(action=action, success=success, detail=fields.pop("detail", "done"), **fields)


async def _published_outcome(root: Path, published: list[dict]) -> dict:
    await runtime_events.publish_step_outcome(_loop(root), _response(), runtime_events.StepStart(live=True))
    [event] = [e for e in published if e["type"] == "step"]
    return {key: event[key] for key in _OUTCOME_KEYS if key in event}


def _log(root: Path) -> Path:
    (root / "run-1").mkdir(parents=True)
    return root / "run-1" / "run.jsonl"


@pytest.mark.parametrize(
    ("executed", "expected"),
    [
        (_ran(_CLICK), (True, 1, 1, False, None)),
        (untyped(_TYPE), (True, 1, 1, True, None)),
        (stopped_batch(batch(_CLICK, _TYPE, _CLICK), 1), (True, 2, 3, False, None)),
        (failed_batch(batch(_CLICK, _TYPE, _CLICK), 1), (False, 1, 3, False, "type")),
        (_ran(_CLICK, detail="Paused for user: sign in", handed_over=True), (None, 0, 1, False, None)),
        (_ran(_CLICK, detail="Paused for user: sign in"), (None, 0, 1, False, None)),
    ],
    ids=["success", "stopped-type", "stopped-batch", "failed-batch", "hand-over", "old-hand-over-row"],
)
async def test_the_step_event_says_how_far_the_step_got(tmp_path: Path, published, executed, expected) -> None:
    append_step_log(_log(tmp_path), step_row(executed))

    assert await _published_outcome(tmp_path, published) == dict(zip(_OUTCOME_KEYS, expected, strict=True))


async def test_a_real_loop_step_publishes_how_far_it_got(monkeypatch, tmp_path: Path, published) -> None:
    """The row the loop writes is found under the step number its response reports."""
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = loop.run_store.create_run("Save the form").run_id
    response = await loop.step_run(StepRequest(run_id=run_id))

    await runtime_events.publish_step_outcome(loop, response, runtime_events.StepStart(live=True))

    [event] = [e for e in published if e["type"] == "step"]
    assert (event["action_ok"], event["actions_ran"]) == (True, 1)


async def test_a_real_loop_step_publishes_the_decision(monkeypatch, tmp_path: Path, published) -> None:
    """KAN-468: from what the loop itself saves, with no file written by hand."""
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = loop.run_store.create_run("Save the form").run_id

    await runtime_events.publish_step_outcome(loop, await loop.step_run(StepRequest(run_id=run_id)), runtime_events.StepStart(live=True))

    intent, step = published
    assert (intent["type"], step["type"]) == ("action_intent", "step")
    assert (step["action_type"], step["action_target"], step["rationale"]) == ("click", "save", "because click")
    assert (step["confidence"], step["subgoal"], step["perception"]) == (0.9, "s", "unknown")
    assert (intent["action_type"], intent["x"], intent["y"], intent["viewport_w"]) == ("click", 10, 20, 100)


async def test_a_real_step_that_fails_early_does_not_repeat_the_last_action(monkeypatch, tmp_path: Path, published) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = loop.run_store.create_run("Save the form").run_id
    perceive = loop.perception_service.perceive
    perceive.side_effect = [perceive.return_value, RuntimeError("no screen")]

    await tasks.auto_run_loop(loop, run_id, 5)

    assert [e["type"] for e in published] == ["action_intent", "step", "step", "run_completed"]
    assert published[2] == {"type": "step", "run_id": run_id, "step": 1, "status": "failed"}


async def test_a_real_loop_pause_tells_the_client_why(monkeypatch, tmp_path: Path, published) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [PURCHASE])
    run_id = loop.run_store.create_run("Look at the form").run_id

    await runtime_events.publish_step_outcome(loop, await loop.step_run(StepRequest(run_id=run_id)), runtime_events.StepStart(live=True))

    assert executor.executed == []
    [hitl] = [e for e in published if e["type"] == "hitl_required"]
    assert (hitl["pending_action"], hitl["confidence"], hitl["rationale"]) == ("wait_for_user", 0.9, "because type")


async def test_a_real_loop_step_never_publishes_a_stored_secret(monkeypatch, tmp_path: Path, published) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    action = AgentAction(action_type=ActionType.TYPE, text=f"my {SECRET}", target_element_id="box", x=1, y=2)
    loop, _ = build_loop(monkeypatch, tmp_path / "runs", [action])
    run_id = loop.run_store.create_run("Fill the box").run_id

    await runtime_events.publish_step_outcome(loop, await loop.step_run(StepRequest(run_id=run_id)), runtime_events.StepStart(live=True))

    [step] = [e for e in published if e["type"] == "step"]
    assert step["action_value"] == "my [secret]"
    assert SECRET[:6] not in json.dumps(published)


async def test_the_outcome_is_the_last_step_row_of_this_step(tmp_path: Path, published) -> None:
    log = _log(tmp_path)
    append_step_log(log, step_row(_ran(_CLICK)))
    append_step_log(log, step_row(_ran(_CLICK, False)))
    append_step_log(log, step_row(_ran(_CLICK), step_index=2))
    await background_writer.bg_writer.flush()
    with log.open("a", encoding="utf-8") as fh:
        fh.write('{"record_type": "run_end", "step_index": 1}\n[1]\n{not json\n')

    assert (await _published_outcome(tmp_path, published))["action_ok"] is False


@pytest.mark.parametrize("log_text", [None, "{not json\n", '{"step_index": 2, "executed_action": {}}\n'])
async def test_no_row_for_this_step_adds_no_outcome(tmp_path: Path, published, log_text: str | None) -> None:
    log = _log(tmp_path)
    if log_text is not None:
        log.write_text(log_text, encoding="utf-8")

    assert await _published_outcome(tmp_path, published) == {}


async def test_a_row_still_queued_for_writing_is_seen(tmp_path: Path, published) -> None:
    log = _log(tmp_path)
    gate = threading.Event()
    background_writer._thread_pool.submit(gate.wait, 10)  # hold the one writer thread
    try:
        append_step_log(log, step_row(_ran(_CLICK)))
        publishing = asyncio.create_task(_published_outcome(tmp_path, published))
        await asyncio.wait({publishing}, timeout=0.2)
    finally:
        gate.set()

    assert (await publishing).get("action_ok") is True


async def test_the_outcome_holds_no_text_of_the_executed_action(tmp_path: Path, monkeypatch, published) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    action = AgentAction(action_type=ActionType.TYPE, text=f"my {SECRET}", x=1, y=2)
    append_step_log(_log(tmp_path), step_row(_ran(action, False, detail=f"Type failed: {SECRET}")))

    assert (await _published_outcome(tmp_path, published))["action_ok"] is False
    assert SECRET[:6] not in json.dumps(published)


_OTHER_LOOP = object()


def _watch(monkeypatch: pytest.MonkeyPatch, run_id: str) -> None:
    """Put ``run_id`` on screen, restored after the test."""
    stream = current_runtime().stream
    monkeypatch.setattr(stream, "active_run_id", run_id)
    monkeypatch.setattr(stream, "active_loop", _OTHER_LOOP)


def _on_screen() -> tuple:
    return current_runtime().stream.active_run_id, current_runtime().stream.active_loop


def _route_loop(monkeypatch: pytest.MonkeyPatch, root: Path, action: AgentAction, *, max_steps: int = 7):
    """A real loop behind the real /step route function, with one saved run."""
    loop, executor = build_loop(monkeypatch, root, [action])
    monkeypatch.setattr(browser_routes, "get_agent_loop", lambda: loop)
    run_id = loop.run_store.create_run("Look at the form", max_steps=max_steps).run_id
    return loop, executor, StepRequest(run_id=run_id)


def _completes(loop) -> None:
    """The next step ends the run."""
    done = VerificationResult(
        status=VerificationStatus.SUCCESS,
        expected_outcome_met=True,
        stop_condition_met=True,
        stop_reason=StopReason.TASK_COMPLETED,
        reason="done",
    )
    loop.verifier_service.verify = AsyncMock(return_value=done)


_STOP = AgentAction(action_type=ActionType.STOP)


async def test_stepping_a_finished_run_leaves_the_other_runs_live_view(monkeypatch, tmp_path: Path, published) -> None:
    loop, _, request = _route_loop(monkeypatch, tmp_path, _STOP)
    _completes(loop)
    assert (await browser_routes.step_run(request)).status is RunStatus.SUCCEEDED
    published.clear()
    _watch(monkeypatch, "other")

    assert (await browser_routes.step_run(request)).status is RunStatus.SUCCEEDED

    assert [e["type"] for e in published] == ["step"]
    assert _on_screen() == ("other", _OTHER_LOOP)


async def test_stepping_a_paused_run_asks_for_no_second_approval(monkeypatch, tmp_path: Path, published) -> None:
    _, executor, request = _route_loop(monkeypatch, tmp_path, PURCHASE)
    await browser_routes.step_run(request)
    await browser_routes.step_run(request)

    assert executor.executed == []
    assert [e["type"] for e in published].count("hitl_required") == 1


class _Desktop(LiveViewMixin, RecordingExecutor):
    """The desktop executors' run selection and live view (the real code), over a fake screen."""

    _current_run_id = None
    set_current_run_id = DesktopExecutor.set_current_run_id

    def _screen(self) -> dict:
        return {"left": 0, "top": 0, "width": 100, "height": 100}

    def _grab_jpeg(self) -> bytes:
        return b"jpeg"


@pytest.mark.parametrize("ended", [RunStatus.WAITING_FOR_USER, RunStatus.CANCELLED, RunStatus.SUCCEEDED])
async def test_a_refused_step_leaves_the_desktop_on_the_taken_over_run(monkeypatch, tmp_path: Path, published, ended) -> None:
    loop, _, request = _route_loop(monkeypatch, tmp_path, CLICK_SAVE)
    loop.executor = desktop = _Desktop()
    monkeypatch.setattr(live_view._desktop, "pyautogui", Mock(FAILSAFE_POINTS=[(0, 0)]))
    await loop.run_store.set_status(request.run_id, ended)
    desktop.set_current_run_id("taken-over")  # the person drives this run from the live view

    assert (await browser_routes.step_run(request)).status is ended

    assert await desktop.live_frame_png("taken-over") == b"jpeg"
    assert await desktop.user_input("taken-over", input_type="click", x_ratio=0.5, y_ratio=0.5) is True


async def test_a_run_of_another_environment_does_not_take_the_desktop(monkeypatch, tmp_path: Path, published) -> None:
    loop, _, request = _route_loop(monkeypatch, tmp_path, CLICK_SAVE)
    loop.executor = desktop = _Desktop()
    loop.check_resume_environment = Mock(side_effect=ValueError("started in another environment"))
    desktop.set_current_run_id("running")

    with pytest.raises(ValueError, match="another environment"):
        await loop.step_run(request)

    assert desktop._current_run_id == "running"


async def test_a_run_that_may_step_is_selected_before_the_capture(monkeypatch, tmp_path: Path, published) -> None:
    loop, _, request = _route_loop(monkeypatch, tmp_path, CLICK_SAVE)
    loop.executor = desktop = _Desktop()
    desktop.set_current_run_id("other")
    frame = loop.capture_service.capture.return_value
    selected: list[str | None] = []

    async def capture(*_args, **_kwargs):
        selected.append(desktop._current_run_id)
        return frame

    loop.capture_service.capture.side_effect = capture

    await browser_routes.step_run(request)

    assert selected[:1] == [request.run_id]


@pytest.mark.parametrize(("on_screen", "left"), [("other", ("other", _OTHER_LOOP)), ("run-1", (None, None))])
def test_a_completed_run_clears_only_its_own_live_view(monkeypatch, published, on_screen: str, left: tuple) -> None:
    _watch(monkeypatch, on_screen)

    runtime_events.publish_run_completed("run-1", RunStatus.SUCCEEDED)

    assert published == [{"type": "run_completed", "run_id": "run-1", "status": "succeeded"}]
    assert _on_screen() == left


async def _two_steps_at_once(loop, request: StepRequest, published: list[dict]) -> tuple[list[int], list[str]]:
    """Two /step calls on one run, the second arriving while the first is still looking at the screen.

    Returns the step numbers of the step events that carry an action, and the pause and ending events."""
    frame = loop.capture_service.capture.return_value

    async def slow_capture(*_args, **_kwargs):
        await asyncio.sleep(0.05)
        return frame

    loop.capture_service.capture.side_effect = slow_capture
    await asyncio.gather(browser_routes.step_run(request), browser_routes.step_run(request))
    steps = [e["step"] for e in published if e["type"] == "step" and "action_type" in e]
    return sorted(steps), [e["type"] for e in published if e["type"] in ("hitl_required", "run_completed")]


async def test_two_steps_at_once_send_each_step_once(monkeypatch, tmp_path: Path, published) -> None:
    loop, _, request = _route_loop(monkeypatch, tmp_path, CLICK_SAVE)

    assert await _two_steps_at_once(loop, request, published) == ([1, 2], [])


@pytest.mark.parametrize(
    ("action", "max_steps", "completes", "ending"),
    [(_STOP, 7, True, "run_completed"), (PURCHASE, 7, False, "hitl_required"), (CLICK_SAVE, 1, False, "run_completed")],
    ids=["the-run-ends", "the-run-pauses", "the-step-limit"],
)
async def test_a_second_step_at_once_repeats_nothing(
    monkeypatch, tmp_path: Path, published, action: AgentAction, max_steps: int, completes: bool, ending: str
) -> None:
    loop, _, request = _route_loop(monkeypatch, tmp_path, action, max_steps=max_steps)
    if completes:
        _completes(loop)

    assert await _two_steps_at_once(loop, request, published) == ([1], [ending])


@pytest.mark.parametrize("round_number", [1, 2])
def test_no_test_starts_with_another_tests_run_on_screen(round_number: int) -> None:
    """The first round leaves a run on screen without cleaning up; the second must not see it."""
    from operon.core.runtime import current_runtime

    stream = current_runtime().stream
    assert (stream.active_run_id, stream.active_loop) == (None, None)
    stream.active_run_id, stream.active_loop = f"left-behind-{round_number}", object()
