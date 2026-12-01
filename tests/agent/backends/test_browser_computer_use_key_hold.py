"""Computer Use backend: keys held with key_down carry across turns only once the turn ran."""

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


def _reply(*calls: dict) -> dict:
    names = ", ".join(call["name"] for call in calls)
    return {
        "perception": {"summary": f"Tool call: {names}.", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
        "function_call": calls[0],
        "function_calls": list(calls),
        "rationale": names,
        "confidence": 0.7,
        "active_subgoal": names,
        "model_content": {"parts": [{"function_call": call} for call in calls]},
    }


def _key_down(key: str) -> dict:
    return {"name": "key_down", "args": {"key": key}}


def _press(key: str) -> dict:
    return {"name": "press_key", "args": {"key": key}}


class ScriptedClient:
    """Replies in order; the function response carries the error so tests can read it."""

    def __init__(self, replies: list[dict]) -> None:
        self._replies = replies
        self.turns: list[list[dict]] = []

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.turns.append(list(contents))
        return self._replies[min(len(self.turns), len(self._replies)) - 1]

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict:
        return await self.generate_turn(contents=[{"role": "user", "parts": [{"text": prompt}]}])

    def build_function_response_content(self, *, function_name, screenshot_path, current_url, error=None) -> dict:
        response = {"error": error} if error else {}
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
    """A run whose recorded actions succeeded or failed as given."""
    return AgentState(
        run_id="run-1",
        intent="Select all the text",
        status=RunStatus.RUNNING,
        action_history=[
            ExecutedAction(action=AgentAction(action_type=ActionType.WAIT, wait_ms=100), success=ok, detail="ok" if ok else "failed")
            for ok in outcomes
        ],
    )


async def _decide(backend: BrowserComputerUseBackend, frame: CaptureFrame, state: AgentState):
    await backend.perceive(frame, state)
    perception = ScreenPerception(summary="s", page_hint="unknown", visible_elements=[], capture_artifact_path=frame.artifact_path)
    return await backend.choose_action(state, perception)


async def test_a_key_held_in_one_turn_joins_the_next_turns_key_press(tmp_path: Path) -> None:
    backend = _backend(ScriptedClient([_reply(_key_down("Control")), _reply(_press("a"))]))

    await _decide(backend, _frame(tmp_path, "a.png"), _state())
    decision = await _decide(backend, _frame(tmp_path, "b.png"), _state(True))

    assert decision.action.action_type is ActionType.HOTKEY
    assert decision.action.key == "Control+a"


async def test_a_hold_from_a_turn_that_failed_is_dropped(tmp_path: Path) -> None:
    backend = _backend(ScriptedClient([_reply(_key_down("Control")), _reply(_press("a"))]))

    await _decide(backend, _frame(tmp_path, "a.png"), _state())
    decision = await _decide(backend, _frame(tmp_path, "b.png"), _state(False))

    # The key_down never ran, so a plain "a" must not become Control+a.
    assert decision.action.action_type is ActionType.PRESS_KEY
    assert decision.action.key == "a"


async def test_a_hold_from_calls_dropped_by_a_re_look_is_dropped(tmp_path: Path) -> None:
    backend = _backend(ScriptedClient([_reply(_key_down("Control")), _reply(_press("a"))]))

    await _decide(backend, _frame(tmp_path, "a.png"), _state())
    # A mid-step re-look: perceive again before the key_down was recorded as run.
    decision = await _decide(backend, _frame(tmp_path, "b.png"), _state())

    assert decision.action.action_type is ActionType.PRESS_KEY
    assert decision.action.key == "a"


async def test_a_middle_click_with_a_key_held_is_reported_back_and_releases_the_key(tmp_path: Path) -> None:
    click = {"name": "middle_click", "args": {"x": 500, "y": 500}}
    client = ScriptedClient([_reply(_key_down("Control"), click), _reply(_press("a"))])
    backend = _backend(client)

    await _decide(backend, _frame(tmp_path, "a.png"), _state())
    decision = await _decide(backend, _frame(tmp_path, "b.png"), _state(True))

    answer = client.turns[-1][-1]
    errors = [part["function_response"]["response"].get("error", "") for part in answer["parts"] if "function_response" in part]
    assert errors and all(error.startswith("Not run: middle_click with Control held") for error in errors)
    # The skipped click ended the hold in the same turn, so there is no key to release.
    assert "release the key" not in errors[0].lower()
    assert "no key is held now" in errors[0]
    # The skipped click ended the hold, so the next press is a plain "a".
    assert decision.action.action_type is ActionType.PRESS_KEY
    assert decision.action.key == "a"


def _answer_errors(client: ScriptedClient) -> list[str]:
    answer = client.turns[-1][-1]
    return [part["function_response"]["response"].get("error", "") for part in answer["parts"] if "function_response" in part]


async def test_a_control_click_runs_with_control_held_and_the_hold_carries_to_the_next_turn(tmp_path: Path) -> None:
    click = {"name": "click", "args": {"x": 500, "y": 500}}
    client = ScriptedClient([_reply(_key_down("Control"), click), _reply(_press("a"))])
    backend = _backend(client)

    first = await _decide(backend, _frame(tmp_path, "a.png"), _state())
    second = await _decide(backend, _frame(tmp_path, "b.png"), _state(True))

    assert first.action.action_type is ActionType.BATCH
    clicked = first.action.actions[1]
    assert clicked.action_type is ActionType.CLICK and clicked.modifiers == ["Control"]
    # The click ran with its key, so the model is told nothing went wrong...
    errors = _answer_errors(client)
    assert errors and not any(errors)
    # ...and Control is still down for the next call: key_down Control, press a is Control+a.
    assert second.action.action_type is ActionType.HOTKEY and second.action.key == "Control+a"


@pytest.mark.parametrize(
    ("held", "call", "named"),
    [
        ("F4", {"name": "click", "args": {"x": 500, "y": 500}}, "click with F4 held (only shift, ctrl, alt"),
        ("F4", {"name": "scroll_document", "args": {"direction": "down"}}, "scroll_document with F4 held"),
        ("Control", {"name": "hover_at", "args": {"x": 500, "y": 500}}, "hover_at with Control held"),
        ("Control", {"name": "move", "args": {"x": 500, "y": 500}}, "move with Control held"),
        ("Control", {"name": "type_text_at", "args": {"x": 5, "y": 5, "text": "hi"}}, "type_text_at with Control held"),
        (None, {"name": "middle_click", "args": {"x": 500, "y": 500}}, "middle_click (there is no middle button"),
    ],
)
async def test_a_call_that_cannot_run_with_its_key_is_reported_not_raised_and_the_run_goes_on(
    tmp_path: Path, held: str | None, call: dict, named: str
) -> None:
    """These used to raise BackendCompatibilityError (ending the run) or run as a plain click, hover,
    type or scroll. The model is told, and the next turn works."""
    calls = ([_key_down(held)] if held else []) + [call]
    client = ScriptedClient([_reply(*calls), _reply(_press("a"))])
    backend = _backend(client)

    first = await _decide(backend, _frame(tmp_path, "a.png"), _state())
    second = await _decide(backend, _frame(tmp_path, "b.png"), _state(True))

    assert all(child.action_type is ActionType.WAIT for child in (first.action.actions or [first.action]))
    errors = _answer_errors(client)
    assert errors and all(error.startswith(f"Not run: {named}") for error in errors), errors
    # A skipped call ends the hold, so no key is left to release.
    assert "release the key" not in errors[0].lower()
    assert second.action.action_type is ActionType.PRESS_KEY and second.action.key == "a"


async def test_a_key_still_held_at_the_end_of_the_turn_is_told_to_be_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a call was skipped with a key held and the key is still down, the model is told to key_up."""
    from operon.agent.backends import browser_computer_use as module

    real = module.normalize_computer_use_actions

    def keep_the_key(function_calls, *, screen_width, screen_height, key_hold=None):
        action = real(function_calls, screen_width=screen_width, screen_height=screen_height, key_hold=key_hold)
        key_hold.keys[:] = ["Control"]  # the skip left the key down
        return action

    monkeypatch.setattr(module, "normalize_computer_use_actions", keep_the_key)
    hover = {"name": "hover_at", "args": {"x": 10, "y": 10}}
    client = ScriptedClient([_reply(_key_down("Control"), hover), _reply(_press("a"))])
    backend = _backend(client)
    await _decide(backend, _frame(tmp_path, "a.png"), _state())
    await _decide(backend, _frame(tmp_path, "b.png"), _state(True))
    errors = _answer_errors(client)
    assert errors[0].startswith("Not run: hover_at with Control held")
    assert "Release the key (key_up)" in errors[0]


async def test_a_cleared_hold_is_not_told_to_be_released(tmp_path: Path) -> None:
    """key_down, hover_at (skipped with it held), key_up: the batch stops at the skip, the hold is cleared."""
    hover = {"name": "hover_at", "args": {"x": 10, "y": 10}}
    key_up = {"name": "key_up", "args": {"key": "Control"}}
    client = ScriptedClient([_reply(_key_down("Control"), hover, key_up), _reply(_press("a"))])
    backend = _backend(client)
    await _decide(backend, _frame(tmp_path, "a.png"), _state())
    await _decide(backend, _frame(tmp_path, "b.png"), _state(True))
    errors = _answer_errors(client)
    assert errors[0].startswith("Not run: hover_at with Control held")
    assert "no key is held now" in errors[0]
    assert "Release the key" not in errors[0]


@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        ([_key_down("Control"), _press("Control")], "Control"),
        ([_key_down("Control"), {"name": "key_combination", "args": {"keys": "Control"}}], "Control"),
        ([_key_down("Control"), {"name": "key_combination", "args": {"keys": "control"}}], "Control"),
        ([_key_down("Control"), {"name": "hotkey", "args": {"keys": ["Control"]}}], "Control"),
        ([_key_down("Control"), {"name": "key_combination", "args": {"keys": "Control+a"}}], "Control+a"),
        ([_key_down("Control"), {"name": "type", "args": {"text": "a"}}], "Control+a"),
    ],
)
async def test_a_held_key_is_not_doubled_when_pressed_again(tmp_path: Path, calls: list[dict], expected: str) -> None:
    backend = _backend(ScriptedClient([_reply(*calls)]))
    decision = await _decide(backend, _frame(tmp_path, "a.png"), _state())
    last = decision.action.actions[-1]
    assert last.action_type is ActionType.HOTKEY
    assert last.key.lower() == expected.lower()
