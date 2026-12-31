"""KAN-150: the Computer Use conversation stays in step with what Operon actually ran."""

from __future__ import annotations

from pathlib import Path

import pytest

from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.core.paths import prompts_dir
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction
from operon.models.perception import ScreenPerception
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from tests.fixtures.batches import failed_batch
from tests.fixtures.part_done import record_line


def _click_reply(x: int = 500) -> dict:
    call = {"name": "click_at", "args": {"x": x, "y": 500}}
    return {
        "perception": {"summary": "Tool call: click_at.", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
        "function_call": call,
        "function_calls": [call],
        "rationale": "click",
        "confidence": 0.7,
        "model_content": {"parts": [{"function_call": call}]},
    }


class ScriptedClient:
    def __init__(self, replies: list[dict]) -> None:
        self._replies = replies
        self.turns: list[list[dict]] = []

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.turns.append([dict(c, parts=list(c["parts"])) for c in contents])
        return self._replies[min(len(self.turns), len(self._replies)) - 1]

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict:
        return await self.generate_turn(contents=[{"role": "user", "parts": [{"text": prompt}]}])

    def build_function_response_content(self, *, function_name, screenshot_path, current_url, error=None) -> dict:
        response = {"url": current_url or ""}
        if error:
            response["error"] = error
        return {
            "role": "user",
            "parts": [{"function_response": {"name": function_name, "response": response}}, {"inline_data": {"data": ""}}],
        }


def _backend(client: ScriptedClient) -> BrowserComputerUseBackend:
    return BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")


def _frame(tmp_path: Path, name: str) -> CaptureFrame:
    path = tmp_path / name
    path.write_bytes(b"png")
    return CaptureFrame(artifact_path=str(path), width=1000, height=1000)


def _state(*outcomes: bool) -> AgentState:
    return AgentState(
        run_id="run-1",
        intent="Open the Products page",
        status=RunStatus.RUNNING,
        action_history=[
            ExecutedAction(action=AgentAction(action_type=ActionType.CLICK, x=1, y=1), success=ok, detail="ok" if ok else "missed")
            for ok in outcomes
        ],
    )


def _perception(frame: CaptureFrame) -> ScreenPerception:
    return ScreenPerception(summary="s", page_hint="unknown", visible_elements=[], capture_artifact_path=frame.artifact_path)


async def _step(backend, frame, state):
    await backend.perceive(frame, state)
    return await backend.choose_action(state, _perception(frame))


def _last_answer(client: ScriptedClient) -> dict:
    return client.turns[-1][-1]


def _texts(content: dict) -> list[str]:
    return [part["text"] for part in content["parts"] if "text" in part]


async def test_notes_queued_after_the_first_turn_reach_the_model(tmp_path: Path) -> None:
    client = ScriptedClient([_click_reply(), _click_reply(600)])
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())

    backend.add_advisory_hints(["The user says: use the second result"], source="override", run_id="run-1")
    await _step(backend, _frame(tmp_path, "b.png"), _state(True))

    assert any("use the second result" in text for text in _texts(_last_answer(client)))


async def test_a_turn_with_no_notes_sends_only_the_answer(tmp_path: Path) -> None:
    client = ScriptedClient([_click_reply(), _click_reply(600)])
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())
    await _step(backend, _frame(tmp_path, "b.png"), _state(True))

    assert _texts(_last_answer(client)) == []


async def test_a_gate_pause_holds_the_call_and_approval_runs_it_without_a_new_turn(tmp_path: Path) -> None:
    client = ScriptedClient([_click_reply(), _click_reply(600)])
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())

    backend.note_not_executed("run-1", "high-risk action needs approval")
    assert backend.has_held_actions("run-1")
    approved = await _step(backend, _frame(tmp_path, "b.png"), _state())

    assert approved.action.action_type is ActionType.CLICK
    assert len(client.turns) == 1
    # Not a model safety request: the answer must not claim an acknowledgement.
    await _step(backend, _frame(tmp_path, "c.png"), _state(True))
    response = _last_answer(client)["parts"][0]["function_response"]["response"]
    assert "safety_acknowledgement" not in response
    assert "error" not in response


async def test_a_gate_pause_declined_with_a_correction_reports_the_call_as_not_run(tmp_path: Path) -> None:
    client = ScriptedClient([_click_reply(), _click_reply(600)])
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())

    backend.note_not_executed("run-1", "high-risk action needs approval")
    backend.discard_held_actions("run-1", "Not executed: the user declined this action and sent a correction.")
    await _step(backend, _frame(tmp_path, "b.png"), _state())

    assert "declined" in _last_answer(client)["parts"][0]["function_response"]["response"]["error"]


async def test_decisions_of_two_runs_do_not_mix(tmp_path: Path) -> None:
    client = ScriptedClient([_click_reply(100), _click_reply(900)])
    backend = _backend(client)
    one, two = _state(), _state().model_copy(update={"run_id": "run-2"})

    await backend.perceive(_frame(tmp_path, "a.png"), one)
    await backend.perceive(_frame(tmp_path, "b.png"), two)

    assert (await backend.choose_action(one, _perception(_frame(tmp_path, "a.png")))).action.x == 100
    assert (await backend.choose_action(two, _perception(_frame(tmp_path, "b.png")))).action.x == 900


async def test_approving_held_calls_keeps_the_models_own_reason(tmp_path: Path) -> None:
    # A later gate (the trust gate reads the reason) must still see what the model said.
    reply = dict(_click_reply(), rationale="Click Place order to buy it")
    client = ScriptedClient([reply])
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())

    backend.note_not_executed("run-1", "low confidence")
    approved = await _step(backend, _frame(tmp_path, "b.png"), _state())

    assert approved.rationale == "Click Place order to buy it"


def _two_click_reply() -> dict:
    calls = [{"name": "click_at", "args": {"x": 500, "y": 500}}, {"name": "click_at", "args": {"x": 600, "y": 500}}]
    reply = _click_reply()
    return {
        **reply,
        "function_call": calls[0],
        "function_calls": calls,
        "model_content": {"parts": [{"function_call": c} for c in calls]},
    }


async def test_a_declined_dialog_tells_the_model_how_many_actions_of_the_turn_ran(tmp_path: Path) -> None:
    from operon.agent.loop import AgentLoop

    client = ScriptedClient([_two_click_reply(), _click_reply(700)])
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())

    backend.note_not_executed("run-1", "the page's confirm dialog was cancelled", ran=1)
    backend.discard_held_actions("run-1", AgentLoop._ran_before_text(1, "Not executed: the person declined"))
    await _step(backend, _frame(tmp_path, "b.png"), _state())

    error = _last_answer(client)["parts"][0]["function_response"]["response"]["error"]
    assert "first 1 action(s) of the turn DID run" in error and "must not be repeated" in error


async def test_an_approved_dialog_replays_only_the_calls_from_the_stopped_one(tmp_path: Path) -> None:
    client = ScriptedClient([_two_click_reply(), _click_reply(700)])
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())
    backend.note_not_executed("run-1", "the page's confirm dialog was cancelled", ran=1)

    assert backend.drop_held_calls_before("run-1", 1, 2) is True
    replay = await _step(backend, _frame(tmp_path, "b.png"), _state())

    assert replay.action.x is not None and len(client.turns) == 1  # one click replayed, no model turn


async def test_a_dialog_stopped_batch_reaches_the_gemini_backend_through_the_policy(tmp_path: Path) -> None:
    from operon.agent.policy.thin import ThinPolicy

    client = ScriptedClient([_two_click_reply(), _click_reply(700)])
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())

    ThinPolicy(backend).note_not_executed("run-1", "the page's confirm dialog was cancelled", ran=1)

    assert backend.has_held_actions("run-1")  # held: the person's answer replays from the stopped call
    assert backend.drop_held_calls_before("run-1", 1, 2) is True


async def test_a_failed_turn_after_a_declined_dialog_still_reports_the_decline_on_the_retry(tmp_path: Path) -> None:
    """KAN-173 rolls a failed turn back; the dialog decline (and the count of actions that ran) must survive it."""
    import pytest

    from operon.agent.backends.base import BackendCompatibilityError
    from operon.agent.loop import AgentLoop

    class FlakyClient(ScriptedClient):
        fail_next = False

        async def generate_turn(self, *, contents: list[dict]) -> dict:
            if self.fail_next:
                self.fail_next = False
                raise BackendCompatibilityError("HTTP 503")
            return await super().generate_turn(contents=contents)

    client = FlakyClient([_two_click_reply(), _click_reply(700)])
    answered_with: list[str] = []
    plain_build = client.build_function_response_content

    def recording_build(**kwargs):
        answered_with.append(kwargs["screenshot_path"])
        return plain_build(**kwargs)

    client.build_function_response_content = recording_build
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())
    backend.note_not_executed("run-1", "the page's confirm dialog was cancelled", ran=1)
    backend.discard_held_actions("run-1", AgentLoop._ran_before_text(1, "Not executed: the person declined"))

    client.fail_next = True
    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(_frame(tmp_path, "b.png"), _state())
    await _step(backend, _frame(tmp_path, "c.png"), _state())  # the retry

    error = _last_answer(client)["parts"][0]["function_response"]["response"]["error"]
    assert "declined" in error and "first 1 action(s) of the turn DID run" in error
    # The failed attempt answered with b.png and was rolled back; the retry carries the fresh screen.
    assert answered_with[-1].endswith("c.png") and answered_with.count(answered_with[-1]) == 1


async def test_replaying_approved_calls_records_no_usage(tmp_path: Path) -> None:
    # No model turn runs, so the client's latest usage is the previous turn's: recording it
    # again would bill that turn twice.
    from operon.models.usage import ModelUsage
    from operon.store.background_writer import bg_writer

    class UsageClient(ScriptedClient):
        def latest_usage(self) -> ModelUsage:
            return ModelUsage(provider="gemini", model="m", request_kind="computer_use", input_tokens=100 * len(self.turns))

    client = UsageClient([_click_reply()])
    backend = _backend(client)
    (tmp_path / "step_1").mkdir()
    (tmp_path / "step_2").mkdir()
    await _step(backend, _frame(tmp_path, "step_1/before.png"), _state())
    assert backend.latest_debug_artifacts().usage.input_tokens == 100

    backend.note_not_executed("run-1", "low confidence")
    await _step(backend, _frame(tmp_path, "step_2/before.png"), _state())
    await bg_writer.flush()

    assert len(client.turns) == 1
    debug = backend.latest_debug_artifacts()
    assert debug.usage is None and debug.usage_artifact_path is None
    assert not (tmp_path / "step_2" / "computer_use_usage.json").exists()
    assert (tmp_path / "step_1" / "computer_use_usage.json").exists()


async def test_a_long_gate_reason_does_not_cut_off_what_ran(tmp_path: Path) -> None:
    client = ScriptedClient([_two_click_reply(), _click_reply(700)])
    backend = _backend(client)
    await _step(backend, _frame(tmp_path, "a.png"), _state())
    backend._conversations["run-1"].last_calls = []  # calls already set aside: nothing is held for a replay
    backend.note_not_executed("run-1", "the trust gate paused " + "a risky action " * 30, ran=2)
    await _step(backend, _frame(tmp_path, "b.png"), _state())

    error = _last_answer(client)["parts"][0]["function_response"]["response"]["error"]
    assert "the first 2 action(s) of the turn DID run" in record_line(error)


@pytest.mark.parametrize(("index", "ran"), [(1, 1), (0, 0), (None, 0)])
async def test_a_batch_that_failed_part_way_says_how_many_ran(tmp_path: Path, index: int | None, ran: int) -> None:
    client = ScriptedClient([_two_click_reply(), _click_reply(700)])
    backend = _backend(client)
    state = _state()
    decision = await _step(backend, _frame(tmp_path, "a.png"), state)
    executed = failed_batch(decision.action, index or 0)
    if index is None:
        executed = executed.model_copy(update={"batch_failed_index": None})
    state.action_history.append(executed)
    await _step(backend, _frame(tmp_path, "b.png"), state)

    error = _last_answer(client)["parts"][0]["function_response"]["response"]["error"]
    said = f"Partly executed: the first {ran} action(s) of the turn DID run and must not be repeated. "
    assert error == (said if ran else "") + executed.detail


async def test_the_calls_intents_reach_the_decision_and_a_held_replay(tmp_path: Path) -> None:
    # KAN-551: the gates read what the model said with each call; it is never saved in a decision.
    calls = [{"name": "click", "args": {"x": 500, "y": 500, "intent": "Click the Send button"}},
             {"name": "click", "args": {"x": 600, "y": 500}}]
    reply = {**_click_reply(), "function_call": calls[0], "function_calls": calls,
             "model_content": {"parts": [{"function_call": c} for c in calls]}}
    client = ScriptedClient([reply])
    backend = _backend(client)

    first = await _step(backend, _frame(tmp_path, "a.png"), _state())
    backend.note_not_executed("run-1", "high-risk action needs approval")
    replay = await _step(backend, _frame(tmp_path, "b.png"), _state())

    for decision in (first, replay):
        assert decision.call_intents == ("Click the Send button", "")
        assert "call_intents" not in decision.model_dump(mode="json")
    assert len(client.turns) == 1  # the replay asked no model
