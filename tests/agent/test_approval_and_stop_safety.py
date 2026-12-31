"""Gated actions run only after a human approves them, and a stop stops (KAN-46)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from operon.agent.actions.translation import normalize_computer_use_actions
from operon.agent.loop import StartUrlBlockedError
from operon.agent.policy.trust_gate import TrustGate
from operon.core.runtime import current_runtime
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.perception import ScreenPerception
from operon.models.policy import ActionType, AgentAction
from tests.agent.backends.test_browser_computer_use_completion import (
    ScriptedClient,
    _backend,
    _click_reply,
    _frame,
    _state,
)
from tests.agent.test_trust_gate_resume import PURCHASE, _executed_types, _loop
from tests.fixtures.override_hint import queued_hint

SAFE = AgentAction(action_type=ActionType.TYPE, text="hello", target_element_id="box")


# G1: /step must not run a run that is paused, cancelled or finished.


@pytest.mark.parametrize(
    "status",
    [RunStatus.WAITING_FOR_USER, RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED],
)
async def test_step_does_not_run_a_run_that_is_not_active(monkeypatch: pytest.MonkeyPatch, status: RunStatus) -> None:
    loop, execute, state = _loop(monkeypatch, [SAFE])
    state.status = status

    response = await loop.step_run(StepRequest(run_id="run-1"))

    assert response.status is status
    execute.assert_not_called()
    loop.capture_service.capture.assert_not_called()


async def test_stepping_a_gate_pause_does_not_approve_it(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state = _loop(monkeypatch, [PURCHASE, PURCHASE])

    first = await loop.step_run(StepRequest(run_id="run-1"))
    assert first.status is RunStatus.WAITING_FOR_USER

    # A client calling /step instead of /resume: the gated action must not run.
    second = await loop.step_run(StepRequest(run_id="run-1"))

    assert second.status is RunStatus.WAITING_FOR_USER
    assert _executed_types(execute) == []


# G2: a Gemini turn with any call that needs confirmation pauses as a whole.


def _call(name: str, *, confirm: bool = False, **args) -> dict:
    if confirm:
        args["safety_decision"] = {"decision": "require_confirmation", "explanation": "Places the order."}
    return {"name": name, "args": args}


def test_a_turn_with_a_call_needing_confirmation_pauses_before_any_call_runs() -> None:
    action = normalize_computer_use_actions(
        [
            _call("click_at", x=100, y=100),
            _call("click_at", confirm=True, x=500, y=500),
            _call("navigate", url="https://example.com/next"),
        ],
        screen_width=1000,
        screen_height=1000,
    )

    assert action["action_type"] == "wait_for_user"
    assert action["text"] == "Places the order."
    assert "actions" not in action


def test_a_turn_without_confirmation_still_batches() -> None:
    action = normalize_computer_use_actions(
        [_call("click_at", x=100, y=100), _call("navigate", url="https://example.com/")],
        screen_width=1000,
        screen_height=1000,
    )

    assert action["action_type"] == "batch"
    assert len(action["actions"]) == 2


# G3: resuming with a correction drops Gemini's held calls instead of running them.


class _RecordingClient(ScriptedClient):
    def __init__(self, replies: list[dict]) -> None:
        super().__init__(replies)
        self.errors: list[str | None] = []

    def build_function_response_content(self, *, function_name, screenshot_path, current_url, error=None) -> dict:
        self.errors.append(error)
        return super().build_function_response_content(
            function_name=function_name, screenshot_path=screenshot_path, current_url=current_url, error=error
        )


def _confirm_reply() -> dict:
    call = _call("click_at", confirm=True, x=500, y=500)
    reply = _click_reply()
    return {**reply, "function_call": call, "function_calls": [call], "model_content": {"parts": [{"function_call": call}]}}


def _perception(tmp_path: Path, name: str) -> ScreenPerception:
    return ScreenPerception(summary="s", page_hint="unknown", visible_elements=[], capture_artifact_path=str(tmp_path / name))


async def test_a_correction_drops_the_held_calls_and_tells_the_model(tmp_path: Path) -> None:
    client = _RecordingClient([_confirm_reply(), _click_reply()])
    backend = _backend(client)

    await backend.perceive(_frame(tmp_path, "a.png"), _state())
    paused = await backend.choose_action(_state(), _perception(tmp_path, "a.png"))
    assert paused.action.action_type is ActionType.WAIT_FOR_USER

    backend.discard_held_actions("run-1", "Not executed: the user declined.")

    # The next step asks the model again instead of running the held click.
    await backend.perceive(_frame(tmp_path, "b.png"), _state())
    assert len(client.turns) == 2
    assert client.errors == ["Not executed: the user declined."]
    answer = client.turns[-1][-1]
    assert "safety_acknowledgement" not in answer["parts"][0]["function_response"]["response"]


async def test_resume_with_a_correction_discards_held_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Places the order.")
    loop, _, _ = _loop(monkeypatch, [ask])
    discarded: list[str] = []
    loop.policy_service.discard_held_actions = lambda run_id, reason: discarded.append(run_id)

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1", approve_gated_action=False)

    assert discarded == ["run-1"]


async def test_resume_with_approval_keeps_held_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Places the order.")
    loop, _, _ = _loop(monkeypatch, [ask])
    discarded: list[str] = []
    loop.policy_service.discard_held_actions = lambda run_id, reason: discarded.append(run_id)

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")

    assert discarded == []


async def test_approving_the_models_own_confirmation_counts_as_an_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Saves the file.")
    loop, _, _ = _loop(monkeypatch, [ask])
    loop.policy_service.has_held_actions = lambda run_id: True

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")

    assert (await loop.run_store.get_run("run-1")).approval_count == 1


async def test_continuing_after_the_model_asked_for_help_is_not_an_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Please log in.")
    loop, _, _ = _loop(monkeypatch, [ask])
    loop.policy_service.has_held_actions = lambda run_id: False

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")

    assert (await loop.run_store.get_run("run-1")).approval_count == 0


async def test_the_backend_reports_held_calls_until_they_run(tmp_path: Path) -> None:
    backend = _backend(_RecordingClient([_confirm_reply(), _click_reply()]))

    await backend.perceive(_frame(tmp_path, "a.png"), _state())
    assert backend.has_held_actions("run-1")
    await backend.perceive(_frame(tmp_path, "b.png"), _state())  # resumed: runs the held call
    assert not backend.has_held_actions("run-1")


# G4: a stop that lands during a step stops it for real.


async def test_a_stop_during_the_model_call_runs_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state = _loop(monkeypatch, [SAFE])
    choose = loop.policy_service.choose_action.side_effect

    async def stop_while_deciding(*args, **kwargs):
        state.status = RunStatus.CANCELLED  # /desktop/stop while the model thinks
        return choose(*args, **kwargs) if callable(choose) else next(choose)

    loop.policy_service.choose_action.side_effect = stop_while_deciding

    response = await loop.step_run(StepRequest(run_id="run-1"))

    assert response.status is RunStatus.CANCELLED
    assert state.status is RunStatus.CANCELLED
    execute.assert_not_called()


async def test_a_stop_during_execute_is_not_overwritten(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state = _loop(monkeypatch, [SAFE])

    async def stop_mid_action(action: AgentAction) -> ExecutedAction:
        state.status = RunStatus.CANCELLED
        return ExecutedAction(action=action, success=True, detail="ok")

    execute.side_effect = stop_mid_action

    response = await loop.step_run(StepRequest(run_id="run-1"))

    assert response.status is RunStatus.CANCELLED
    assert state.status is RunStatus.CANCELLED


async def test_the_run_store_keeps_a_stop_that_lands_during_capture(tmp_path: Path) -> None:
    from operon.store.run_store import FileBackedRunStore

    store = FileBackedRunStore(tmp_path)
    record = store.create_run("Open Calculator")
    await store.set_status(record.run_id, RunStatus.CANCELLED)

    updated = await store.update_state(
        record.run_id, ScreenPerception(summary="s", page_hint="unknown", visible_elements=[], capture_artifact_path="f.png")
    )

    assert updated.status is RunStatus.CANCELLED


async def test_no_status_write_overrides_a_stop(tmp_path: Path) -> None:
    # A step in flight (a recovery reset, a perception failure) ends with its own
    # status write after the stop landed: the stop must win.
    from operon.store.run_store import FileBackedRunStore

    store = FileBackedRunStore(tmp_path)
    record = store.create_run("Open Calculator")
    await store.set_status(record.run_id, RunStatus.CANCELLED)

    for status in (RunStatus.RUNNING, RunStatus.FAILED, RunStatus.SUCCEEDED):
        assert (await store.set_status(record.run_id, status)).status is RunStatus.CANCELLED


async def test_a_stop_during_a_batch_runs_none_of_its_later_children(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.executor.desktop import DesktopExecutor

    executor = DesktopExecutor.__new__(DesktopExecutor)
    ran: list[ActionType] = []

    async def fake_execute(action):
        if action.action_type is ActionType.BATCH:
            return await DesktopExecutor._execute_batch(executor, action)
        ran.append(action.action_type)
        stopped["now"] = True  # /desktop/stop lands while the first child runs
        return ExecutedAction(action=action, success=True, detail="ok")

    stopped = {"now": False}

    async def check(child):
        return "the run was stopped" if stopped["now"] else None

    executor.execute = fake_execute
    executor.batch_child_check = check
    executor._ok = lambda action, detail, path: ExecutedAction(action=action, success=True, detail=detail)
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.WAIT, wait_ms=100), SAFE.model_copy(update={"x": 5, "y": 5})])

    result = await executor.execute(batch)

    assert ran == [ActionType.WAIT]
    assert not result.success and "stopped" in result.detail


async def test_the_loop_installs_a_stop_check_for_every_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, _, state = _loop(monkeypatch, [SAFE])
    loop.executor.batch_child_check = None
    batch = AgentAction(action_type=ActionType.BATCH, actions=[SAFE, SAFE])

    loop._install_batch_child_check("run-1", batch)
    assert await loop.executor.batch_child_check(SAFE) is None
    state.status = RunStatus.CANCELLED
    assert await loop.executor.batch_child_check(SAFE) == "the run was stopped"


async def test_the_loop_installs_a_cancel_only_check_for_a_type(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, _, state = _loop(monkeypatch, [SAFE])
    loop.executor.batch_child_check = None
    typing = AgentAction(action_type=ActionType.TYPE, text="{{secret:pw}}", x=1, y=1)
    loop._trust_gate = MagicMock()  # the trust gate must not be consulted for a TYPE's pieces

    loop._install_batch_child_check("run-1", typing)
    assert await loop.executor.batch_child_check(typing) is None
    state.status = RunStatus.CANCELLED
    assert await loop.executor.batch_child_check(typing) == "the run was stopped"
    assert loop._trust_gate.mock_calls == []


async def test_a_correction_reaches_gemini_with_the_decline(tmp_path: Path) -> None:
    client = _RecordingClient([_confirm_reply(), _click_reply()])
    backend = _backend(client)

    await backend.perceive(_frame(tmp_path, "a.png"), _state())
    await backend.choose_action(_state(), _perception(tmp_path, "a.png"))
    backend.discard_held_actions("run-1", "Not executed: the user declined.")
    backend.add_advisory_hints(["Use the cheaper shipping option instead."], source="override", run_id="run-1")

    await backend.perceive(_frame(tmp_path, "b.png"), _state())
    answer = client.turns[-1][-1]
    texts = [part["text"] for part in answer["parts"] if "text" in part]
    assert any("Use the cheaper shipping option instead." in text for text in texts)


# G7: a start_url outside the domain allowlist is refused before the run exists.


async def test_start_url_outside_the_allowlist_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, _ = _loop(monkeypatch, [SAFE])
    loop._trust_gate = TrustGate(enabled=True, allow_domains=("example.com",))
    loop.run_store.create_run = lambda **_: pytest.fail("run must not be created")

    with pytest.raises(StartUrlBlockedError):
        await loop.start_run(RunTaskRequest(intent="Look around", start_url="https://evil.test/"))

    execute.assert_not_called()


async def test_start_url_inside_the_allowlist_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state = _loop(monkeypatch, [SAFE])
    loop._trust_gate = TrustGate(enabled=True, allow_domains=("example.com",))
    loop.run_store.create_run = lambda **_: state

    await loop.start_run(RunTaskRequest(intent="Look around", start_url="https://shop.example.com/"))

    assert [c.args[0].url for c in execute.call_args_list] == ["https://shop.example.com/"]


# KAN-191: a non-web start_url is refused outright, trust gate on or off.


@pytest.mark.parametrize("gate", [TrustGate(enabled=False), TrustGate(enabled=True)])
@pytest.mark.parametrize("url", ["file:///C:/Users/x/.ssh/id_rsa", "javascript:alert(1)", "example.com"])
async def test_non_web_start_url_is_refused(monkeypatch: pytest.MonkeyPatch, gate: TrustGate, url: str) -> None:
    loop, execute, _ = _loop(monkeypatch, [SAFE])
    loop._trust_gate = gate
    loop.run_store.create_run = lambda **_: pytest.fail("run must not be created")

    with pytest.raises(StartUrlBlockedError, match="only http and https"):
        await loop.start_run(RunTaskRequest(intent="Look around", start_url=url))

    execute.assert_not_called()


# KAN-197: a start_url the trust gate or the permission mode wants approved waits for the person.

CONFIRM_GATE = TrustGate(enabled=True, confirm=("checkout",))
CHECKOUT_URL = "https://shop.example.com/checkout"


async def _start_paused(monkeypatch: pytest.MonkeyPatch, *, gate: TrustGate = CONFIRM_GATE, mode: str | None = None):
    from operon.agent import hitl

    monkeypatch.setattr(hitl, "notify_desktop", lambda **_: None)
    loop, execute, state = _loop(monkeypatch, [SAFE])
    loop._trust_gate = gate
    loop.run_store.create_run = lambda **_: state
    hints: list[str] = []
    loop.perception_service.add_advisory_hints = lambda items, **_: hints.extend(items)
    response = await loop.start_run(
        RunTaskRequest(intent="Look around", start_url=CHECKOUT_URL, permission_mode=mode)
    )
    return loop, execute, state, response, hints


async def test_start_url_needing_approval_pauses_before_it_opens(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state, response, _ = await _start_paused(monkeypatch)

    assert response.status is RunStatus.WAITING_FOR_USER
    execute.assert_not_called()
    assert loop.pending_gate("run-1") == "trust"
    assert loop.pending_gate_verdict("run-1") == "confirm"
    assert CHECKOUT_URL in (state.pause_reason or "")


async def test_approving_the_start_url_opens_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state, _, _ = await _start_paused(monkeypatch)

    resumed = await loop.resume_run("run-1")

    assert resumed.status is RunStatus.RUNNING
    assert [c.args[0].url for c in execute.call_args_list] == [CHECKOUT_URL]
    assert state.approval_count == 1
    # The yes was for opening the start page only: no later action is pre-approved.
    assert loop._peek("run-1").approved_gate_action is None
    assert loop.pending_gate("run-1") is None


async def test_declining_the_start_url_leaves_it_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state, _, hints = await _start_paused(monkeypatch)

    resumed = await loop.resume_run("run-1", approve_gated_action=False)

    assert resumed.status is RunStatus.RUNNING
    execute.assert_not_called()
    assert state.approval_count == 0
    assert any("did not approve opening the start page" in hint for hint in hints)


async def test_ask_mode_asks_before_the_start_url(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, _, response, _ = await _start_paused(monkeypatch, gate=TrustGate(enabled=True), mode="ask")

    assert response.status is RunStatus.WAITING_FOR_USER
    execute.assert_not_called()
    assert loop.pending_gate("run-1") == "trust"


async def test_auto_mode_opens_a_confirm_start_url_unasked(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, _, response, _ = await _start_paused(monkeypatch, mode="auto")

    assert response.status is not RunStatus.WAITING_FOR_USER
    assert [c.args[0].url for c in execute.call_args_list] == [CHECKOUT_URL]
    assert loop.pending_gate("run-1") is None


async def test_start_url_pause_notifies_the_person_like_any_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.agent import hitl

    loop, _, _, _, _ = await _start_paused(monkeypatch)
    await asyncio.sleep(0)  # let the webhook task start

    hitl.post_hitl_webhook.assert_awaited_once()
    assert hitl.post_hitl_webhook.await_args.kwargs["url"] == CHECKOUT_URL


async def test_a_stop_while_approving_never_opens_the_start_url(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state, _, _ = await _start_paused(monkeypatch)

    async with loop._executor_lock:  # another run's step holds the executor
        approving = asyncio.create_task(loop.resume_run("run-1"))
        await asyncio.sleep(0.01)
        state.status = RunStatus.CANCELLED  # stopped while the approval waited
    await approving

    execute.assert_not_called()
    assert state.status is RunStatus.CANCELLED


async def test_a_takeover_while_the_approval_waits_never_navigates_under_the_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop, execute, state, _, _ = await _start_paused(monkeypatch)

    async with loop._executor_lock:  # another run's step holds the executor
        approving = asyncio.create_task(loop.resume_run("run-1"))
        await asyncio.sleep(0.01)
        # The takeover must wait for the approval's turn: it never returns "you are in
        # control" while the page is still to be opened.
        taking_over = asyncio.create_task(loop.take_over("run-1"))
        await asyncio.sleep(0.01)
        assert not taking_over.done()
    await approving
    await taking_over  # completes without error: the takeover wins over the approval's resume

    assert state.in_takeover is True
    assert state.status is RunStatus.WAITING_FOR_USER
    assert [c.args[0].url for c in execute.call_args_list] == [CHECKOUT_URL]


@pytest.mark.parametrize("fails", ["result", "raise"])
async def test_an_approved_start_url_that_fails_to_open_is_told_to_the_model(
    monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    loop, execute, _, _, hints = await _start_paused(monkeypatch)

    async def failing(action: AgentAction) -> ExecutedAction:
        if fails == "raise":
            raise RuntimeError("browser gone")
        return ExecutedAction(action=action, success=False, detail="net::ERR_NAME_NOT_RESOLVED")

    execute.side_effect = failing
    if fails == "raise":
        monkeypatch.setattr(loop, "_recovered", lambda *_: None)  # tests re-raise recovered errors
    await loop.resume_run("run-1")

    assert any("failed to open" in hint for hint in hints)


async def test_a_takeover_while_the_start_url_loads_keeps_the_person_in_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop, execute, state, _, _ = await _start_paused(monkeypatch)
    loading = asyncio.Event()
    finish = asyncio.Event()

    async def slow_open(action: AgentAction) -> ExecutedAction:
        loading.set()
        await finish.wait()
        return ExecutedAction(action=action, success=True, detail="ok")

    execute.side_effect = slow_open
    approving = asyncio.create_task(loop.resume_run("run-1"))
    await loading.wait()

    # A second answer while the page loads is refused, not run early.
    with pytest.raises(ValueError, match="start page is opening"):
        await loop.resume_run("run-1", approve_gated_action=False)

    # The takeover waits for the page load to end instead of handing over mid-navigation.
    taking_over = asyncio.create_task(loop.take_over("run-1"))
    await asyncio.sleep(0.01)
    assert not taking_over.done()
    finish.set()
    await approving
    await taking_over  # completes without error: the takeover wins over the approval's resume

    assert state.in_takeover is True
    assert state.status is RunStatus.WAITING_FOR_USER
    # The agent did not step: the only action ever executed is the start page itself.
    assert [c.args[0].url for c in execute.call_args_list] == [CHECKOUT_URL]


async def _approve_with_slow_open(monkeypatch: pytest.MonkeyPatch):
    """Approve the start page and leave it loading; returns what a test needs to answer meanwhile."""
    from operon.agent import control as run_control
    from operon.api import frontdoor, ws_stream

    run_control.set_override_hint("run-1", None)  # a note left by an earlier test would show here
    loop, execute, state, _, _ = await _start_paused(monkeypatch)
    monkeypatch.setattr(frontdoor, "_loop_of", lambda rid: loop)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    loading = asyncio.Event()
    finish = asyncio.Event()

    async def slow_open(action: AgentAction) -> ExecutedAction:
        loading.set()
        await finish.wait()
        return ExecutedAction(action=action, success=True, detail="ok")

    execute.side_effect = slow_open
    approving = asyncio.create_task(loop.resume_run("run-1"))
    await loading.wait()
    return loop, execute, finish, approving


async def test_a_refused_decline_while_the_start_page_opens_leaves_no_declined_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from operon.api import frontdoor

    _, execute, finish, approving = await _approve_with_slow_open(monkeypatch)

    with pytest.raises(frontdoor.FrontDoorError, match="start page is opening"):
        await frontdoor.decline("run-1")
    assert queued_hint("run-1") is None

    finish.set()
    await approving
    assert queued_hint("run-1") is None
    assert [c.args[0].url for c in execute.call_args_list] == [CHECKOUT_URL]


async def test_a_refused_decline_puts_back_the_note_that_was_queued_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from operon.agent import control as run_control
    from operon.api import frontdoor

    _, _, finish, approving = await _approve_with_slow_open(monkeypatch)
    run_control.set_override_hint("run-1", "earlier note")

    with pytest.raises(frontdoor.FrontDoorError):
        await frontdoor.decline("run-1", "other")

    assert queued_hint("run-1") == "earlier note"
    run_control.set_override_hint("run-1", None)
    finish.set()
    await approving


async def _note_after_decline_fails_before_acceptance(
    monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> str | None:
    """Decline while the resume fails before acceptance; returns the note left queued (then clears it)."""
    from operon.agent import control as run_control
    from operon.api import frontdoor, ws_stream

    run_control.set_override_hint("run-1", None)
    loop, _, _, _, _ = await _start_paused(monkeypatch)
    monkeypatch.setattr(frontdoor, "_loop_of", lambda rid: loop)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(loop, "restore_pending_approval", fail)
    run_control.set_override_hint("run-1", "earlier note")
    try:
        with pytest.raises(type(error)):
            await frontdoor.decline("run-1", "other")
        return queued_hint("run-1")
    finally:
        run_control.set_override_hint("run-1", None)


async def test_a_decline_that_fails_before_acceptance_puts_back_the_earlier_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert await _note_after_decline_fails_before_acceptance(monkeypatch, RuntimeError("boom")) == "earlier note"


async def test_a_decline_cancelled_before_acceptance_puts_back_the_earlier_note_and_reraises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert await _note_after_decline_fails_before_acceptance(monkeypatch, asyncio.CancelledError()) == "earlier note"


async def test_a_decline_failing_after_acceptance_keeps_the_declined_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from operon.agent import control as run_control
    from operon.api import frontdoor, ws_stream
    from operon.api.runtime import tasks

    run_control.set_override_hint("run-1", None)
    loop, _, _, _, _ = await _start_paused(monkeypatch)
    monkeypatch.setattr(frontdoor, "_loop_of", lambda rid: loop)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)

    def fail(*args, **kwargs):
        raise RuntimeError("could not schedule")

    monkeypatch.setattr(tasks, "schedule_auto_run", fail)
    try:
        with pytest.raises(RuntimeError, match="could not schedule"):
            await frontdoor.decline("run-1", "other")
        assert "declined" in (queued_hint("run-1") or "")
    finally:
        run_control.set_override_hint("run-1", None)


async def test_a_refused_override_message_leaves_no_stale_note(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.agent import control as run_control
    from operon.api import ws_stream

    loop, _, finish, approving = await _approve_with_slow_open(monkeypatch)
    events: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", events.append)
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-1")

    await ws_stream._handle_control({"type": "override", "run_id": "run-1", "hint": "go elsewhere"})
    assert "error" in events[-1]
    assert queued_hint("run-1") is None

    run_control.set_override_hint("run-1", "earlier note")
    await ws_stream._handle_control({"type": "override", "run_id": "run-1", "hint": "again"})
    assert queued_hint("run-1") == "earlier note"

    finish.set()
    await approving


async def test_a_handover_the_model_chose_counts_as_other(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-274: the model's own hand-over is a step it took, so the run totals count it."""
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Please log in.")
    loop, _, state = _loop(monkeypatch, [ask])

    await loop.step_run(StepRequest(run_id="run-1"))

    assert state.action_channels == {"other": 1}


async def test_an_action_held_by_the_trust_gate_counts_once_as_a_handover(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-274: a held action did not run, so it is not counted as pixels; the step ends in a hand-over."""
    loop, execute, state = _loop(monkeypatch, [PURCHASE])

    await loop.step_run(StepRequest(run_id="run-1"))

    assert execute.await_count == 0
    assert state.action_channels == {"other": 1}
