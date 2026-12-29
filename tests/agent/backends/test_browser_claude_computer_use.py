"""Claude computer use backend: toolset turns, tool results, coordinate scaling and completion."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from operon.agent.actions.translation import (
    _claude_key,
    normalize_claude_computer_calls,
)
from operon.agent.backends.base import BackendCompatibilityError, ModelBlockedError
from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.clients.anthropic import AnthropicClientError
from operon.clients.anthropic_computer_use import AnthropicComputerUseHttpClient
from operon.core.paths import prompts_dir
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from operon.models.usage import ModelUsage


def _call(name: str, call_id: str, **tool_input) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "toolset_name": "computer", "input": tool_input}


def _reply(*blocks: dict, stop_reason: str = "tool_use", stop_details: dict | None = None) -> dict:
    reply = {"content": list(blocks), "stop_reason": stop_reason, "usage": {"input_tokens": 10, "output_tokens": 5}}
    if stop_details is not None:
        reply["stop_details"] = stop_details
    return reply


class ScriptedClient:
    def __init__(self, replies: list[dict | Exception]) -> None:
        self._replies = replies
        self.requests: list[list[dict]] = []

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        self.requests.append([dict(m) for m in messages])
        reply = self._replies[min(len(self.requests), len(self._replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    def latest_usage(self):
        return None


def _backend(client: ScriptedClient) -> BrowserClaudeComputerUseBackend:
    return BrowserClaudeComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt"
    )


def _frame(tmp_path: Path, name: str = "frame.png", size: tuple[int, int] = (1920, 1080)) -> CaptureFrame:
    path = tmp_path / name
    Image.new("RGB", size, "white").save(path)
    return CaptureFrame(artifact_path=str(path), width=size[0], height=size[1])


def _state(*executed: tuple[ActionType, bool]) -> AgentState:
    return AgentState(
        run_id="run-1",
        intent="Open the Products page",
        status=RunStatus.RUNNING,
        action_history=[
            ExecutedAction(
                action=AgentAction(action_type=a, x=1, y=1) if a is ActionType.CLICK else AgentAction(action_type=a, wait_ms=500),
                success=ok,
                detail="ok" if ok else "element not found",
            )
            for a, ok in executed
        ],
    )


async def test_first_turn_sends_the_task_and_a_downscaled_screenshot(tmp_path: Path) -> None:
    client = ScriptedClient([_reply(_call("left_click", "t1", coordinate=[640, 360]))])
    backend = _backend(client)
    state = _state()

    perception = await backend.perceive(_frame(tmp_path), state)
    decision = await backend.choose_action(state, perception)

    first = client.requests[0][0]
    assert first["role"] == "user"
    assert "Open the Products page" in first["content"][0]["text"]
    assert first["content"][1]["source"]["media_type"] == "image/jpeg"
    # The 1920x1080 screen is sent at 1280x720, so (640, 360) is the screen centre.
    assert decision.action.action_type is ActionType.CLICK
    assert (decision.action.x, decision.action.y) == (960, 540)


async def test_next_turn_answers_every_call_with_the_toolset_name_and_a_screenshot(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            _reply(_call("left_click", "t1", coordinate=[10, 10]), _call("key", "t2", text="Return")),
            _reply({"type": "text", "text": "Done."}, stop_reason="end_turn"),
        ]
    )
    backend = _backend(client)

    await backend.perceive(_frame(tmp_path, "a.png"), _state())
    await backend.perceive(_frame(tmp_path, "b.png"), _state((ActionType.CLICK, True)))

    answer = client.requests[1][-1]
    assert answer["role"] == "user"
    results = [block for block in answer["content"] if block["type"] == "tool_result"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert all(r["toolset_name"] == "computer" for r in results)
    assert results[0]["content"] == [{"type": "text", "text": "OK"}]
    # The screen after the batch rides on the last result.
    assert results[-1]["content"][-1]["type"] == "image"
    # The assistant turn is passed back unchanged before the answer.
    assert client.requests[1][1]["role"] == "assistant"


async def test_a_failed_batch_reports_the_error_and_skips_the_rest(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            _reply(_call("left_click", "t1", coordinate=[10, 10]), _call("key", "t2", text="Return")),
            _reply(_call("screenshot", "t3")),
        ]
    )
    backend = _backend(client)

    await backend.perceive(_frame(tmp_path, "a.png"), _state())
    await backend.perceive(_frame(tmp_path, "b.png"), _state((ActionType.CLICK, False)))

    content = client.requests[1][-1]["content"]
    first, second = content[0], content[1]
    assert first["is_error"] and "element not found" in first["content"]
    assert second["is_error"] and second["content"].startswith("Not executed")
    assert any(block["type"] == "image" for block in content[2:])


async def test_a_failed_batch_reports_each_call_by_where_it_stopped(tmp_path: Path) -> None:
    """Steps before the failure ran. Calling them 'not executed' made Claude type
    the same text twice or resubmit a form that went through."""
    client = ScriptedClient(
        [
            _reply(
                _call("left_click", "t1", coordinate=[10, 10]),
                _call("type", "t2", text="hello"),
                _call("key", "t3", text="Return"),
                _call("key", "t4", text="Tab"),
            ),
            _reply(_call("screenshot", "t5")),
        ]
    )
    backend = _backend(client)
    await backend.perceive(_frame(tmp_path, "a.png"), _state())

    # The click merges into the TYPE: batch [type, Return, Tab], stopping on Return.
    failed = ExecutedAction(
        action=AgentAction(action_type=ActionType.BATCH, actions=[
            AgentAction(action_type=ActionType.TYPE, text="hello", x=1, y=1),
            AgentAction(action_type=ActionType.PRESS_KEY, key="Enter"),
            AgentAction(action_type=ActionType.PRESS_KEY, key="Tab"),
        ]),
        success=False,
        detail="Batch failed on press_key: page closed",
        batch_failed_index=1,
    )
    state = _state()
    state.action_history.append(failed)
    await backend.perceive(_frame(tmp_path, "b.png"), state)

    results = {r["tool_use_id"]: r for r in client.requests[1][-1]["content"] if r["type"] == "tool_result"}
    assert results["t1"]["content"] == [{"type": "text", "text": "OK"}] and not results["t1"].get("is_error")
    assert results["t2"]["content"] == [{"type": "text", "text": "OK"}] and not results["t2"].get("is_error")
    assert results["t3"]["is_error"] and "page closed" in results["t3"]["content"]
    assert results["t4"]["is_error"] and results["t4"]["content"].startswith("Not executed")



async def test_an_osworld_batch_failure_is_reported_by_where_it_stopped(tmp_path: Path) -> None:
    """KAN-291 (Nov 25 run 45c9e8a3): the real OSWorldExecutor's failed batch must carry
    batch_failed_index, or the calls that already ran are answered 'Not executed'."""
    import httpx

    from operon.environments.osworld import OSWorldExecutor

    client = ScriptedClient(
        [
            _reply(_call("type", "t1", text="abc"), _call("key", "t2", text="Return"), _call("key", "t3", text="Tab")),
            _reply(_call("screenshot", "t4")),
        ]
    )
    backend = _backend(client)
    state = _state()
    perception = await backend.perceive(_frame(tmp_path, "a.png"), state)
    decision = await backend.choose_action(state, perception)
    batch = decision.action
    assert batch.action_type is ActionType.BATCH and len(batch.actions or []) == 3

    posts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(1)
            if len(posts) == 2:
                return httpx.Response(200, json={"status": "error", "returncode": 1})
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result = await executor.execute(batch)
    assert not result.success and len(posts) == 2

    state.action_history.append(result)
    await backend.perceive(_frame(tmp_path, "b.png"), state)
    results = {r["tool_use_id"]: r for r in client.requests[1][-1]["content"] if r["type"] == "tool_result"}
    assert results["t1"]["content"] == [{"type": "text", "text": "OK"}] and not results["t1"].get("is_error")
    assert results["t2"]["is_error"]
    assert results["t3"]["is_error"] and results["t3"]["content"].startswith("Not executed")


async def test_a_failed_batch_with_an_invented_tool_still_reports_each_call(tmp_path: Path) -> None:
    """A call to a tool that doesn't exist adds no batch action, so it must not shift
    which call the failure is pinned on."""
    client = ScriptedClient(
        [
            _reply(
                _call("key", "t1", text="Tab"),
                _call("navigate_placeholder", "t2", url="https://example.com"),
                _call("key", "t3", text="Return"),
                _call("key", "t4", text="Escape"),
            ),
            _reply(_call("screenshot", "t5")),
        ]
    )
    backend = _backend(client)
    await backend.perceive(_frame(tmp_path, "a.png"), _state())

    # Batch [Tab, Return, Escape] stopping on Return (index 1): t2 never became an action.
    failed = ExecutedAction(
        action=AgentAction(action_type=ActionType.BATCH, actions=[
            AgentAction(action_type=ActionType.PRESS_KEY, key="Tab"),
            AgentAction(action_type=ActionType.PRESS_KEY, key="Enter"),
            AgentAction(action_type=ActionType.PRESS_KEY, key="Escape"),
        ]),
        success=False,
        detail="Batch failed on press_key: page closed",
        batch_failed_index=1,
    )
    state = _state()
    state.action_history.append(failed)
    await backend.perceive(_frame(tmp_path, "b.png"), state)

    results = {r["tool_use_id"]: r for r in client.requests[1][-1]["content"] if r["type"] == "tool_result"}
    assert results["t1"]["content"] == [{"type": "text", "text": "OK"}] and not results["t1"].get("is_error")
    assert results["t2"]["is_error"] and "no navigate_placeholder tool" in results["t2"]["content"]
    assert results["t3"]["is_error"] and "page closed" in results["t3"]["content"]
    assert results["t4"]["is_error"] and results["t4"]["content"].startswith("Not executed")

async def test_a_failed_request_keeps_the_invented_tool_calls_for_the_next_answer(tmp_path: Path) -> None:
    """A failed request rolls the conversation back; without the unknown-call ids the
    next answer looked an invented call up in the batch spans and crashed."""
    client = ScriptedClient(
        [
            _reply(
                _call("key", "t1", text="Tab"),
                _call("navigate_placeholder", "t2", url="https://example.com"),
                _call("key", "t3", text="Return"),
            ),
            AnthropicClientError("Anthropic HTTP error 529: overloaded"),
            _reply(_call("screenshot", "t4")),
        ]
    )
    backend = _backend(client)
    await backend.perceive(_frame(tmp_path, "a.png"), _state())
    failed = ExecutedAction(
        action=AgentAction(action_type=ActionType.BATCH, actions=[
            AgentAction(action_type=ActionType.PRESS_KEY, key="Tab"),
            AgentAction(action_type=ActionType.PRESS_KEY, key="Enter"),
        ]),
        success=False,
        detail="Batch failed on press_key: page closed",
        batch_failed_index=1,
    )
    state = _state()
    state.action_history.append(failed)

    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(_frame(tmp_path, "b.png"), state)
    state.action_history.append(failed)  # still unanswered on the retry
    await backend.perceive(_frame(tmp_path, "c.png"), state)

    results = {r["tool_use_id"]: r for r in client.requests[2][-1]["content"] if r["type"] == "tool_result"}
    assert results["t2"]["is_error"] and "no navigate_placeholder tool" in results["t2"]["content"]
    assert results["t3"]["is_error"] and "page closed" in results["t3"]["content"]


def test_each_call_maps_to_the_batch_actions_it_became() -> None:
    from operon.agent.actions.translation import translate_claude_computer_calls

    calls = [
        {"name": "left_click", "input": {"coordinate": [1, 1]}},
        {"name": "type", "input": {"text": "x"}},
        {"name": "screenshot", "input": {}},
        {"name": "key", "input": {"text": "Tab", "repeat": 3}},
        {"name": "screenshot", "input": {}},
    ]
    payload, spans = translate_claude_computer_calls(calls, scale_x=1, scale_y=1, screen_width=100, screen_height=100)

    assert [a["action_type"] for a in payload["actions"]] == ["type", "press_key", "press_key", "press_key"]
    # click and type share the TYPE; each screenshot sits between actions; the key spans its presses.
    assert spans == [(0, 1), (0, 1), (1, 1), (1, 4), (4, 4)]


async def test_calls_a_gate_blocked_are_reported_as_not_executed(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            _reply(_call("left_click", "t1", coordinate=[10, 10]), _call("key", "t2", text="Return")),
            _reply(_call("left_click", "t3", coordinate=[10, 10])),
            _reply(_call("screenshot", "t4")),
        ]
    )
    backend = _backend(client)

    await backend.perceive(_frame(tmp_path, "a.png"), _state())
    backend.note_not_executed("run-1", "Trust gate: purchase needs approval")
    # Resumed: nothing ran, so action_history did not grow.
    await backend.perceive(_frame(tmp_path, "b.png"), _state())

    results = [b for b in client.requests[1][-1]["content"] if b["type"] == "tool_result"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert all(r["is_error"] and "paused for a human" in r["content"] for r in results)
    assert "Trust gate: purchase needs approval" in results[0]["content"]

    # Reported once: the next turn's answer is back to normal.
    await backend.perceive(_frame(tmp_path, "c.png"), _state((ActionType.CLICK, True)))
    assert client.requests[2][-1]["content"][0]["content"][0] == {"type": "text", "text": "OK"}


async def test_a_gate_note_reaches_the_backend_through_the_policy_wrapper() -> None:
    from operon.agent.policy.thin import ThinPolicy

    backend = _backend(ScriptedClient([]))
    seen: list[tuple[str, str]] = []
    backend.note_not_executed = lambda run_id, reason: seen.append((run_id, reason))

    ThinPolicy(backend).note_not_executed("run-1", "gated")

    assert seen == [("run-1", "gated")]


async def test_a_screenshot_call_is_answered_with_the_image(tmp_path: Path) -> None:
    client = ScriptedClient([_reply(_call("screenshot", "t1")), _reply(_call("scroll", "t2", scroll_direction="down", scroll_amount=3))])
    backend = _backend(client)
    state = _state()

    perception = await backend.perceive(_frame(tmp_path, "a.png"), state)
    decision = await backend.choose_action(state, perception)
    assert decision.action.action_type is ActionType.WAIT

    await backend.perceive(_frame(tmp_path, "b.png"), _state((ActionType.WAIT, True)))
    result = client.requests[1][-1]["content"][0]
    assert result["content"][0]["type"] == "image"


async def test_text_only_reply_after_acting_is_a_stop(tmp_path: Path) -> None:
    client = ScriptedClient([_reply({"type": "text", "text": "The Products page is showing."}, stop_reason="end_turn")])
    backend = _backend(client)
    state = _state((ActionType.CLICK, True))

    perception = await backend.perceive(_frame(tmp_path), state)
    decision = await backend.choose_action(state, perception)

    assert decision.action.action_type is ActionType.STOP
    assert perception.summary == "The Products page is showing."


async def test_text_only_reply_after_a_step_reported_failed_is_still_a_stop(tmp_path: Path) -> None:
    """A login whose submit was reported failed but worked used to loop on WAIT to max_steps."""
    client = ScriptedClient([_reply({"type": "text", "text": "Logged in successfully."}, stop_reason="end_turn")])
    backend = _backend(client)
    state = _state((ActionType.CLICK, False))

    perception = await backend.perceive(_frame(tmp_path), state)
    decision = await backend.choose_action(state, perception)

    assert decision.action.action_type is ActionType.STOP


async def test_text_only_reply_before_acting_waits_and_the_next_turn_nudges_on(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            _reply({"type": "text", "text": "Looking at the page."}, stop_reason="end_turn"),
            _reply(_call("left_click", "t1", coordinate=[1, 1])),
        ]
    )
    backend = _backend(client)
    state = _state()

    perception = await backend.perceive(_frame(tmp_path, "a.png"), state)
    assert (await backend.choose_action(state, perception)).action.action_type is ActionType.WAIT

    await backend.perceive(_frame(tmp_path, "b.png"), _state((ActionType.WAIT, True)))
    nudge = client.requests[1][-1]
    assert nudge["role"] == "user" and nudge["content"][0]["type"] == "text"


async def test_navigate_calls_are_answered_without_a_toolset_name(tmp_path: Path) -> None:
    navigate = {"type": "tool_use", "id": "n1", "name": "navigate", "input": {"url": "https://example.com"}}
    client = ScriptedClient([_reply(navigate), _reply({"type": "text", "text": "Done."}, stop_reason="end_turn")])
    backend = _backend(client)
    state = _state()

    perception = await backend.perceive(_frame(tmp_path, "a.png"), state)
    decision = await backend.choose_action(state, perception)
    assert decision.action.action_type is ActionType.NAVIGATE
    assert decision.action.url == "https://example.com"

    await backend.perceive(_frame(tmp_path, "b.png"), _state((ActionType.CLICK, True)))
    result = client.requests[1][-1]["content"][0]
    assert result["tool_use_id"] == "n1" and "toolset_name" not in result


async def test_a_refusal_hands_over_to_the_fallback_and_keeps_the_conversation(tmp_path: Path) -> None:
    client = ScriptedClient([_reply(stop_reason="refusal")])
    backend = _backend(client)

    with pytest.raises(ModelBlockedError) as caught:
        await backend.perceive(_frame(tmp_path), _state())
    assert str(caught.value) == "Claude declined the turn (refusal)."
    assert "Gemini" not in str(caught.value)
    assert backend._conversations["run-1"].messages == []


async def test_a_safety_refusal_names_its_category(tmp_path: Path) -> None:
    client = ScriptedClient([_reply(stop_reason="refusal", stop_details={"category": "safety"})])
    backend = _backend(client)

    with pytest.raises(ModelBlockedError) as caught:
        await backend.perceive(_frame(tmp_path), _state())
    assert str(caught.value) == "Claude declined the turn (safety)."
    assert caught.value.block_reason == "safety"


async def test_an_api_error_is_a_compatibility_error(tmp_path: Path) -> None:
    backend = _backend(ScriptedClient([AnthropicClientError("Anthropic HTTP error 400: bad")]))

    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(_frame(tmp_path), _state())


def _normalize(*calls: tuple[str, dict]) -> dict:
    return normalize_claude_computer_calls(
        [{"name": name, "input": tool_input} for name, tool_input in calls],
        scale_x=1.5,
        scale_y=1.5,
        screen_width=1920,
        screen_height=1080,
    )


def test_a_click_then_type_becomes_one_atomic_type() -> None:
    action = _normalize(("left_click", {"coordinate": [100, 200]}), ("type", {"text": "Ada"}))

    assert action == {
        "action_type": "type", "text": "Ada", "x": 150, "y": 300, "clear_before_typing": False, "press_enter": False,
    }


# ── KAN-292: keys held during a click, scroll or drag ──────────────────


def _translate(*calls: tuple[str, dict]) -> dict:
    from operon.agent.actions.translation import translate_claude_computer_calls

    payload, _ = translate_claude_computer_calls(
        [{"name": name, "input": tool_input} for name, tool_input in calls],
        scale_x=1, scale_y=1, screen_width=1000, screen_height=1000,
    )
    return payload


def test_a_shift_left_click_holds_shift() -> None:
    payload = _translate(("left_click", {"coordinate": [10, 20], "text": "shift"}))

    assert payload == {"action_type": "click", "x": 10, "y": 20, "modifiers": ["Shift"]}


def test_a_ctrl_shift_click_holds_both_keys_in_order() -> None:
    payload = _translate(("left_click", {"coordinate": [10, 20], "text": "ctrl + shift"}))

    assert payload["modifiers"] == ["Control", "Shift"]


@pytest.mark.parametrize(
    ("name", "action_type"),
    [("double_click", "double_click"), ("triple_click", "triple_click"), ("right_click", "right_click")],
)
def test_other_clicks_keep_their_held_keys(name: str, action_type: str) -> None:
    payload = _translate((name, {"coordinate": [10, 20], "text": "cmd"}))

    assert payload == {"action_type": action_type, "x": 10, "y": 20, "modifiers": ["Meta"]}


def test_a_ctrl_scroll_holds_ctrl() -> None:
    payload = _translate(("scroll", {"coordinate": [10, 20], "scroll_direction": "up", "scroll_amount": 2, "text": "ctrl"}))

    assert payload["action_type"] == "scroll" and payload["modifiers"] == ["Control"]
    assert payload["scroll_amount"] > 0


def test_a_modified_click_is_not_merged_into_the_next_type() -> None:
    payload = _translate(("left_click", {"coordinate": [10, 20], "text": "shift"}), ("type", {"text": "x"}))

    assert [a["action_type"] for a in payload["actions"]] == ["click", "type"]
    assert payload["actions"][0]["modifiers"] == ["Shift"]
    assert "x" not in payload["actions"][1]
    # A plain click still becomes one atomic TYPE; a blank text holds nothing.
    plain = _translate(("left_click", {"coordinate": [10, 20], "text": " "}), ("type", {"text": "x"}))
    assert plain["action_type"] == "type" and (plain["x"], plain["y"]) == (10, 20)


def test_held_keys_reach_the_agent_action() -> None:
    from operon.agent.actions.translation import translate_computer_use_action

    click = translate_computer_use_action(_translate(("left_click", {"coordinate": [10, 20], "text": "shift"})))
    scroll = translate_computer_use_action(
        _translate(("scroll", {"coordinate": [10, 20], "scroll_direction": "down", "text": "ctrl"}))
    )
    batch = translate_computer_use_action(
        _translate(("right_click", {"coordinate": [1, 1], "text": "alt"}), ("triple_click", {"coordinate": [2, 2], "text": "shift"}))
    )

    assert click.action_type is ActionType.CLICK and click.modifiers == ["Shift"]
    assert scroll.action_type is ActionType.SCROLL and scroll.modifiers == ["Control"]
    assert [child.modifiers for child in batch.actions or []] == [["Alt"], ["Shift"]]


@pytest.mark.parametrize("spelling", ["Shift_L", "shift_r", "Control_L", "Alt_R", "Super_L", "Meta_R"])
def test_an_xdotool_style_held_key_is_accepted_and_held(spelling: str) -> None:
    from operon.agent.actions.translation import translate_computer_use_action
    from operon.core.held_keys import held_key_pyautogui, held_key_refusal

    action = translate_computer_use_action(
        _translate(("left_click", {"coordinate": [10, 20], "text": spelling}))
    )

    assert action.action_type is ActionType.CLICK and action.modifiers is not None
    assert held_key_refusal(action.modifiers) is None
    assert held_key_pyautogui(action.modifiers[0]) in {"shift", "ctrl", "alt", "win"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Return", {"action_type": "press_key", "key": "Enter"}),
        ("Page_Down", {"action_type": "press_key", "key": "PageDown"}),
        ("aRrOw Up", {"action_type": "press_key", "key": "ArrowUp"}),
        ("Arrow Down", {"action_type": "press_key", "key": "ArrowDown"}),
        ("ctrl+Arrow Left", {"action_type": "hotkey", "key": "Control+ArrowLeft"}),
        ("Arrow Right", {"action_type": "press_key", "key": "ArrowRight"}),
        ("ctrl+a", {"action_type": "hotkey", "key": "Control+a"}),
        ("alt+Left", {"action_type": "hotkey", "key": "alt+left"}),
        ("altleft+Left", {"action_type": "hotkey", "key": "alt+left"}),
        ("Left+Alt", {"action_type": "hotkey", "key": "alt+left"}),
        ("option+Right", {"action_type": "hotkey", "key": "alt+right"}),
    ],
)
def test_key_names_map_to_playwright(text: str, expected: dict) -> None:
    assert _normalize(("key", {"text": text})) == expected


def test_scroll_drag_and_repeat_keys() -> None:
    assert _normalize(("scroll", {"scroll_direction": "down", "scroll_amount": 5})) == {
        "action_type": "scroll", "x": 960, "y": 540, "scroll_amount": -500,
    }
    assert _normalize(("left_click_drag", {"start_coordinate": [10, 10], "coordinate": [100, 10]})) == {
        "action_type": "drag", "x": 15, "y": 15, "x_end": 150, "y_end": 15,
    }
    batch = _normalize(("key", {"text": "Tab", "repeat": 3}))
    assert batch["action_type"] == "batch" and len(batch["actions"]) == 3


def test_coordinates_are_clamped_to_the_screen() -> None:
    assert _normalize(("mouse_move", {"coordinate": [5000, -10]})) == {"action_type": "hover", "x": 1919, "y": 0}


def test_a_triple_click_runs_as_a_triple_click_and_a_following_type_replaces_the_text() -> None:
    assert _normalize(("triple_click", {"coordinate": [100, 200]})) == {"action_type": "triple_click", "x": 150, "y": 300}


def test_a_type_after_a_triple_click_replaces_only_the_selection() -> None:
    """Merging them into a clearing TYPE clicked once and pressed Ctrl+A, so replacing
    one line of a document wiped the whole document."""
    batch = _normalize(("triple_click", {"coordinate": [100, 200]}), ("type", {"text": "C:\\Windows"}))

    assert batch == {
        "action_type": "batch",
        "actions": [
            {"action_type": "triple_click", "x": 150, "y": 300},
            {"action_type": "type", "text": "C:\\Windows", "clear_before_typing": False, "press_enter": False},
        ],
    }


def test_an_unsupported_member_is_a_compatibility_error() -> None:
    with pytest.raises(BackendCompatibilityError):
        _normalize(("zoom", {"region": [0, 0, 10, 10]}))


def test_the_request_declares_the_toolset_and_navigate_tool() -> None:
    client = AnthropicComputerUseHttpClient(model="claude-opus-5-5", effort="low")
    payload = client.build_payload(system="s", messages=[{"role": "user", "content": "hi"}])

    toolset, navigate = payload["tools"]
    assert toolset["type"] == "computer_toolset_20260801"
    assert "name" not in toolset and "display_width_px" not in toolset
    assert toolset["configs"]["zoom"] == {"enabled": False}
    assert navigate["name"] == "navigate"
    assert payload["output_config"] == {"effort": "low"}
    assert "thinking" not in payload and "tool_choice" not in payload


def test_the_shared_tools_and_system_prompt_get_their_own_cache_breakpoint() -> None:
    client = AnthropicComputerUseHttpClient(model="claude-opus-5-5", effort="low")
    payload = client.build_payload(system="s", messages=[{"role": "user", "content": "hi"}])

    # Render order is tools, system, messages: this breakpoint covers what every run shares.
    assert payload["system"] == [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]
    assert payload["cache_control"] == {"type": "ephemeral"}








def test_gemini_stays_the_default_without_an_anthropic_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.api.runtime_config import browser_mode_config, validate_modes

    monkeypatch.delenv("OPERON_BROWSER_BACKEND", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert browser_mode_config().backend == "computer_use"
    assert validate_modes() == []


def test_an_explicit_backend_wins_over_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.api.runtime_config import browser_mode_config

    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "computer_use")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")

    assert browser_mode_config().backend == "computer_use"


async def test_a_call_to_a_tool_that_does_not_exist_is_answered_with_an_error_and_the_rest_runs(tmp_path: Path) -> None:
    # Seen live: a batch ending in a made-up toolset member used to hand the whole run to the fallback.
    client = ScriptedClient(
        [
            _reply(_call("left_click", "t1", coordinate=[10, 10]), _call("navigate_placeholder", "t2")),
            _reply(_call("navigate_placeholder", "t3")),
            _reply({"type": "text", "text": "Done."}, stop_reason="end_turn"),
        ]
    )
    backend = _backend(client)

    state = _state()
    decision = await backend.choose_action(state, await backend.perceive(_frame(tmp_path, "a.png"), state))
    assert decision.action.action_type is ActionType.CLICK

    state = _state((ActionType.CLICK, True))
    decision = await backend.choose_action(state, await backend.perceive(_frame(tmp_path, "b.png"), state))
    content = client.requests[1][-1]["content"]
    assert content[0]["tool_use_id"] == "t1" and content[0]["content"][0] == {"type": "text", "text": "OK"}
    assert content[1]["is_error"] and "no navigate_placeholder tool" in content[1]["content"]
    assert content[-1]["type"] == "image"
    # A turn of only unknown calls runs nothing and is not taken as "done".
    assert decision.action.action_type is ActionType.WAIT

    await backend.perceive(_frame(tmp_path, "c.png"), _state((ActionType.CLICK, True), (ActionType.WAIT, True)))
    content = client.requests[2][-1]["content"]
    assert content[0]["tool_use_id"] == "t3" and content[0]["is_error"]
    assert any(block["type"] == "image" for block in content[1:])


def _zoom_client(replies: list[dict | Exception]) -> ScriptedClient:
    client = ScriptedClient(replies)
    client.zoom = True
    return client


async def test_a_zoom_is_answered_with_a_full_resolution_crop_in_the_same_step(tmp_path: Path) -> None:
    # Seen on ScreenSpot-Pro: on dense 4K screens Claude asks to zoom and, with zoom off, stops.
    client = _zoom_client(
        [
            _reply(_call("zoom", "z1", region=[0, 0, 640, 360])),
            _reply(_call("left_click", "t1", coordinate=[100, 50])),
        ]
    )
    backend = _backend(client)
    state = _state()

    decision = await backend.choose_action(state, await backend.perceive(_frame(tmp_path), state))

    assert len(client.requests) == 2
    result = client.requests[1][-1]["content"][0]
    assert result["tool_use_id"] == "z1" and result["toolset_name"] == "computer"
    image = result["content"][0]
    assert image["type"] == "image"
    import base64
    import io

    with Image.open(io.BytesIO(base64.b64decode(image["source"]["data"]))) as crop:
        # The top-left quarter of the 1920x1080 capture (960x540), enlarged to 1280 wide.
        assert crop.size == (1280, 720)
    # Coordinates stay in the full screenshot's space after a zoom.
    assert decision.action.action_type is ActionType.CLICK
    assert (decision.action.x, decision.action.y) == (150, 75)


async def test_zooms_stop_after_three_in_a_step_and_the_next_turn_says_why(tmp_path: Path) -> None:
    client = _zoom_client([_reply(_call("zoom", f"z{i}", region=[0, 0, 100, 100])) for i in range(5)])
    backend = _backend(client)

    state = _state()
    decision = await backend.choose_action(state, await backend.perceive(_frame(tmp_path, "a.png"), state))
    assert len(client.requests) == 4
    assert decision.action.action_type is ActionType.WAIT

    await backend.perceive(_frame(tmp_path, "b.png"), _state((ActionType.WAIT, True)))
    result = client.requests[4][-1]["content"][0]
    assert result["is_error"] and "Call zoom on its own" in result["content"]


async def test_a_zoom_with_a_bad_region_is_an_error_result(tmp_path: Path) -> None:
    client = _zoom_client(
        [_reply(_call("zoom", "z1", region=[5, 5, 5, 5])), _reply(_call("left_click", "t1", coordinate=[1, 1]))]
    )
    backend = _backend(client)
    state = _state()

    await backend.choose_action(state, await backend.perceive(_frame(tmp_path), state))

    result = client.requests[1][-1]["content"][0]
    assert result["is_error"] and "region" in result["content"]


async def test_without_the_flag_a_zoom_is_not_run(tmp_path: Path) -> None:
    client = ScriptedClient([_reply(_call("zoom", "z1", region=[0, 0, 10, 10])), _reply(_call("wait", "w1"))])
    backend = _backend(client)

    state = _state()
    decision = await backend.choose_action(state, await backend.perceive(_frame(tmp_path, "a.png"), state))
    assert len(client.requests) == 1 and decision.action.action_type is ActionType.WAIT
    await backend.perceive(_frame(tmp_path, "b.png"), _state((ActionType.WAIT, True)))
    assert "no zoom tool" in client.requests[1][-1]["content"][0]["content"]


def test_the_zoom_flag_turns_the_zoom_member_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPERON_CLAUDE_ZOOM", raising=False)
    assert AnthropicComputerUseHttpClient().zoom is False
    monkeypatch.setenv("OPERON_CLAUDE_ZOOM", "true")
    client = AnthropicComputerUseHttpClient()
    toolset = client.build_payload(system="s", messages=[])["tools"][0]
    assert client.zoom is True
    assert "zoom" not in toolset["configs"] and toolset["configs"]["hold_key"] == {"enabled": False}


@pytest.mark.parametrize("bucket", ["run-1", ""])
async def test_a_failed_request_keeps_the_queued_hint_for_the_next_turn(tmp_path: Path, bucket: str) -> None:
    client = ScriptedClient(
        [
            AnthropicClientError("Anthropic HTTP error 529: overloaded"),
            _reply(_call("screenshot", "t1")),
            _reply(_call("screenshot", "t2")),
        ]
    )
    backend = _backend(client)
    backend.add_advisory_hints(["try the left menu"], run_id=bucket)

    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(_frame(tmp_path, "a.png"), _state())
    assert backend._advisory_hints[bucket] == [("try the left menu", "")]

    await backend.perceive(_frame(tmp_path, "b.png"), _state())
    assert not backend._advisory_hints.get(bucket)
    assert str(client.requests[1]).count("try the left menu") == 1


async def test_a_batch_stopped_by_a_dialog_answers_the_calls_that_ran_as_ok(tmp_path: Path) -> None:
    """KAN-172: the first calls ran, the dialog-raising one and the rest did not complete."""
    client = ScriptedClient(
        [
            _reply(_call("key", "t1", text="Return"), _call("key", "t2", text="Tab"), _call("key", "t3", text="Tab")),
            _reply(_call("screenshot", "t4")),
        ]
    )
    backend = _backend(client)

    await backend.perceive(_frame(tmp_path, "a.png"), _state())
    backend.note_not_executed("run-1", "the page's confirm dialog was cancelled and the person was asked", ran=1)
    await backend.perceive(_frame(tmp_path, "b.png"), _state())  # after the person's answer

    results = {b["tool_use_id"]: b for b in client.requests[1][-1]["content"] if b["type"] == "tool_result"}
    assert results["t1"]["content"] == [{"type": "text", "text": "OK"}] and not results["t1"].get("is_error")
    assert results["t2"]["is_error"] and "paused for a human" in results["t2"]["content"]
    assert results["t3"]["is_error"] and "not" in results["t3"]["content"].lower()


async def test_a_dialog_stopped_batch_is_answered_per_call_through_the_policy(tmp_path: Path) -> None:
    from operon.agent.policy.thin import ThinPolicy

    client = ScriptedClient(
        [
            _reply(_call("key", "t1", text="Return"), _call("key", "t2", text="Tab")),
            _reply(_call("screenshot", "t3")),
        ]
    )
    backend = _backend(client)
    await backend.perceive(_frame(tmp_path, "a.png"), _state())

    ThinPolicy(backend).note_not_executed("run-1", "the page's confirm dialog was cancelled", ran=1)
    await backend.perceive(_frame(tmp_path, "b.png"), _state())

    results = {b["tool_use_id"]: b for b in client.requests[1][-1]["content"] if b["type"] == "tool_result"}
    assert results["t1"]["content"] == [{"type": "text", "text": "OK"}] and not results["t1"].get("is_error")
    assert results["t2"]["is_error"]


async def test_a_failed_request_keeps_the_count_of_actions_that_ran(tmp_path: Path) -> None:
    """KAN-172: the retry after a 529 still answers call 1 OK and call 2 as not executed."""
    client = ScriptedClient(
        [
            _reply(_call("key", "t1", text="Return"), _call("key", "t2", text="Tab")),
            AnthropicClientError("Anthropic HTTP error 529: overloaded"),
            _reply(_call("screenshot", "t3")),
        ]
    )
    backend = _backend(client)
    await backend.perceive(_frame(tmp_path, "a.png"), _state())
    backend.note_not_executed("run-1", "the page's confirm dialog was cancelled", ran=1)

    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(_frame(tmp_path, "b.png"), _state())
    await backend.perceive(_frame(tmp_path, "c.png"), _state())  # the retry

    results = {b["tool_use_id"]: b for b in client.requests[2][-1]["content"] if b["type"] == "tool_result"}
    assert results["t1"]["content"] == [{"type": "text", "text": "OK"}] and not results["t1"].get("is_error")
    assert results["t2"]["is_error"] and "paused for a human" in results["t2"]["content"]


async def test_every_zoom_turn_is_kept_and_the_raw_file_is_the_final_turn(tmp_path: Path) -> None:
    import json

    from operon.store.background_writer import bg_writer

    client = _zoom_client(
        [
            _reply(_call("zoom", "z1", region=[0, 0, 640, 360])),
            _reply(_call("left_click", "t1", coordinate=[100, 50])),
        ]
    )
    backend = _backend(client)
    state = _state()
    frame = _frame(tmp_path)

    await backend.perceive(frame, state)
    await bg_writer.flush()

    turns = json.loads((tmp_path / "computer_use_turns.json").read_text())
    raw = json.loads((tmp_path / "computer_use_raw.json").read_text())
    assert len(turns) == 2
    assert raw == turns[-1]
    assert not (tmp_path / "computer_use_answers.json").exists()


def test_a_shift_drag_keeps_its_keys() -> None:
    from operon.agent.actions.translation import translate_computer_use_action

    drag = _translate(("left_click_drag", {"start_coordinate": [1, 2], "coordinate": [30, 40], "text": "shift"}))

    assert drag == {"action_type": "drag", "x": 1, "y": 2, "x_end": 30, "y_end": 40, "modifiers": ["Shift"]}
    assert translate_computer_use_action(drag).modifiers == ["Shift"]
    # No text: nothing held, and the payload carries no modifiers key.
    assert "modifiers" not in _translate(("mouse_move", {"coordinate": [5, 6]}))
    assert "modifiers" not in _translate(("left_click_drag", {"start_coordinate": [1, 2], "coordinate": [3, 4]}))


def test_a_mouse_move_with_text_becomes_a_hover_the_executor_refuses() -> None:
    """Raising would end the run; a refused step is the tool error Claude reads and answers."""
    from operon.agent.actions.translation import translate_computer_use_action
    from operon.core.held_keys import hover_refusal

    payload = _translate(("mouse_move", {"coordinate": [5, 6], "text": "ctrl+alt"}))
    action = translate_computer_use_action(payload)

    assert payload == {"action_type": "hover", "x": 5, "y": 6, "modifiers": ["Control", "Alt"]}
    assert action.action_type is ActionType.HOVER and action.modifiers == ["Control", "Alt"]
    assert hover_refusal(action.modifiers) is not None


@pytest.mark.parametrize("call", ["left_click", "mouse_move", "scroll", "left_click_drag"])
@pytest.mark.parametrize("text", ["", " ", "  "])
def test_a_blank_text_holds_no_keys_on_any_call(call: str, text: str) -> None:
    args = {
        "left_click": {"coordinate": [5, 6]},
        "mouse_move": {"coordinate": [5, 6]},
        "scroll": {"coordinate": [5, 6], "scroll_direction": "down"},
        "left_click_drag": {"start_coordinate": [1, 2], "coordinate": [3, 4]},
    }[call]

    assert "modifiers" not in _translate((call, {**args, "text": text}))


@pytest.mark.parametrize(
    "text", ["+", " + + ", "ctrl++", "shift+", "+shift", "ctrl++shift", "shift+Shift_L", "ctrl+Control"]
)
@pytest.mark.parametrize("call", ["left_click", "mouse_move"])
def test_a_held_key_text_naming_no_key_is_refused_by_the_executor_not_dropped(text, call) -> None:
    """An empty part ("ctrl++") or one key twice used to be dropped or end the run: now the whole text
    goes on as one key name no executor can press, so the step fails and the model is told."""
    from operon.agent.actions.translation import translate_computer_use_action
    from operon.core.held_keys import held_key_refusal

    payload = _translate((call, {"coordinate": [10, 20], "text": text}))
    action = translate_computer_use_action(payload)

    assert action.modifiers == [text.strip()]
    assert held_key_refusal(action.modifiers) is not None


@pytest.mark.parametrize("text", [["shift"], 5, {"key": "shift"}])
def test_a_held_key_text_that_is_not_a_string_is_refused_by_the_executor(text) -> None:
    from operon.agent.actions.translation import translate_computer_use_action
    from operon.core.held_keys import held_key_refusal

    payload = _translate(("scroll", {"coordinate": [10, 20], "scroll_direction": "up", "text": text}))
    action = translate_computer_use_action(payload)

    assert action.modifiers == [repr(text)]
    assert held_key_refusal(action.modifiers) is not None


@pytest.mark.parametrize("click", ["left_click", "double_click", "triple_click", "right_click"])
def test_pointer_after_move_is_used_by_coordinate_free_click(click: str) -> None:
    payload = _normalize(("mouse_move", {"coordinate": [100, 200]}), (click, {}))

    assert (payload["actions"][1]["x"], payload["actions"][1]["y"]) == (150, 300)


def test_pointer_after_move_is_used_by_coordinate_free_scroll() -> None:
    payload = _normalize(("mouse_move", {"coordinate": [100, 200]}), ("scroll", {"scroll_direction": "up"}))

    assert payload["actions"][1] == {"action_type": "scroll", "x": 150, "y": 300, "scroll_amount": 300}


@pytest.mark.parametrize("move", ["left_click", "double_click", "triple_click", "right_click", "scroll"])
def test_pointer_after_coordinate_mouse_action_is_used_by_next_click(move: str) -> None:
    payload = _normalize((move, {"coordinate": [100, 200]}), ("left_click", {}))

    assert payload["actions"][1] == {"action_type": "click", "x": 150, "y": 300}


def test_pointer_after_drag_is_its_end_not_start() -> None:
    payload = _normalize(
        ("left_click_drag", {"start_coordinate": [10, 20], "coordinate": [100, 200]}),
        ("left_click", {}),
    )

    assert payload["actions"][1] == {"action_type": "click", "x": 150, "y": 300}


async def test_pointer_persists_across_turns_until_screen_size_changes(tmp_path: Path) -> None:
    backend = _backend(ScriptedClient([
        _reply(_call("left_click", "t1")),
        _reply(_call("left_click", "t2", coordinate=[5000, -10])),
        _reply(_call("left_click", "t3")),
        _reply(_call("left_click", "t4")),
    ]))

    for index, (size, expected) in enumerate([
        ((1920, 1080), (960, 540)),  # Nothing known: centre.
        ((1920, 1080), (1919, 0)),  # Store clamped screen coordinates.
        ((1920, 1080), (1919, 0)),  # Reuse without scaling again.
        ((800, 600), (400, 300)),  # Resize invalidates the old pointer.
    ]):
        state = _state(*[(ActionType.CLICK, True)] * index)
        frame = _frame(tmp_path, f"pointer-{index}.png", size=size)
        decision = await backend.choose_action(state, await backend.perceive(frame, state))
        assert decision.action.action_type is ActionType.CLICK
        assert (decision.action.x, decision.action.y) == expected


def test_pointer_at_origin_is_known() -> None:
    payload = _normalize(("mouse_move", {"coordinate": [0, 0]}), ("left_click", {}))
    assert (payload["actions"][1]["x"], payload["actions"][1]["y"]) == (0, 0)


def test_coordinate_free_click_merges_into_type_at_pointer() -> None:
    payload = _normalize(
        ("mouse_move", {"coordinate": [100, 200]}),
        ("left_click", {}),
        ("type", {"text": "hello"}),
    )
    assert len(payload["actions"]) == 2
    typed = payload["actions"][1]
    assert typed["action_type"] == "type"
    assert (typed["x"], typed["y"]) == (150, 300)


async def test_screenshot_only_turn_preserves_pointer(tmp_path: Path) -> None:
    backend = _backend(ScriptedClient([
        _reply(_call("mouse_move", "t1", coordinate=[100, 200])),
        _reply(_call("screenshot", "t2")),
        _reply(_call("left_click", "t3")),
    ]))
    state = _state()
    for index in range(3):
        decision = await backend.choose_action(
            state, await backend.perceive(_frame(tmp_path, f"shot-{index}.png"), state)
        )
        state.action_history.append(ExecutedAction(action=decision.action, success=True, detail="ok"))
    assert (decision.action.x, decision.action.y) == (150, 300)


@pytest.mark.parametrize(("outcome", "expected"), [
    ("failed_batch", (450, 600)),  # Only the first move completed before the failed click.
    ("partial_gate", (450, 600)),  # The dialog stopped the batch after its first move.
    ("gate", (150, 300)),  # No calls ran before the approval gate.
    ("instead", (150, 300)),  # A wait ran instead of the proposed batch.
    ("unrecorded", (150, 300)),  # No execution record confirms any new position.
    ("refused_hover", (150, 300)),  # The executor refused the proposed move.
])
async def test_pointer_tracks_only_executed_calls(
    tmp_path: Path, outcome: str, expected: tuple[int, int],
) -> None:
    proposed = (
        [_call("mouse_move", "t2", coordinate=[300, 400], text="shift")]
        if outcome == "refused_hover"
        else [
            _call("mouse_move", "t2", coordinate=[300, 400]),
            _call("screenshot", "t3"),
            _call("left_click", "t4", coordinate=[500, 600]),
            _call("mouse_move", "t5", coordinate=[700, 600]),
        ]
    )
    backend = _backend(ScriptedClient([
        _reply(_call("mouse_move", "t1", coordinate=[100, 200])),
        _reply(*proposed),
        _reply(_call("left_click", "t6")),
    ]))
    state = _state()
    frame = _frame(tmp_path)
    decision = await backend.choose_action(state, await backend.perceive(frame, state))
    state.action_history.append(ExecutedAction(action=decision.action, success=True, detail="ok"))
    perception = await backend.perceive(frame, state)
    decision = await backend.choose_action(state, perception)

    if outcome == "failed_batch":
        state.action_history.append(ExecutedAction(
            action=decision.action, success=False, detail="click failed", batch_failed_index=1,
        ))
    elif outcome == "partial_gate":
        backend.note_not_executed(state.run_id, "dialog cancelled", ran=1)
    elif outcome == "gate":
        backend.note_not_executed(state.run_id, "approval needed")
    elif outcome == "instead":
        state.action_history.append(ExecutedAction(
            action=AgentAction(action_type=ActionType.WAIT, wait_ms=500), success=True, detail="waited",
        ))
    elif outcome == "refused_hover":
        state.action_history.append(ExecutedAction(
            action=decision.action, success=False, detail="held keys not supported for hover",
        ))

    # A second decision with no new execution record must also retain the confirmed spot.
    decision = await backend.choose_action(state, perception)
    assert (decision.action.x, decision.action.y) == expected


@pytest.mark.parametrize("failure", ["api_error", "refusal"])
async def test_pointer_rollback_on_failed_turn(tmp_path: Path, failure: str) -> None:
    client = ScriptedClient([
        _reply(_call("mouse_move", "t1", coordinate=[100, 200])),
        _reply(_call("mouse_move", "t2", coordinate=[300, 400])),
        AnthropicClientError("Anthropic HTTP error 529: overloaded")
        if failure == "api_error" else _reply(stop_reason="refusal"),
        _reply(_call("left_click", "t3")),
    ])
    backend = _backend(client)
    state = _state()
    frame = _frame(tmp_path)
    for _ in range(2):
        decision = await backend.choose_action(state, await backend.perceive(frame, state))
        state.action_history.append(ExecutedAction(action=decision.action, success=True, detail="ok"))

    expected = ModelBlockedError if failure == "refusal" else BackendCompatibilityError
    with pytest.raises(expected):
        await backend.perceive(frame, state)

    # A failed model turn must roll back the tentative acknowledgement, not just its
    # messages. The retry must be able to acknowledge the same executed move again.
    conversation = backend._conversations[state.run_id]
    rolled_back_pointer = conversation.pointer
    rolled_back_pending = conversation.pending_pointers

    decision = await backend.choose_action(state, await backend.perceive(frame, state))
    assert (decision.action.x, decision.action.y) == (450, 600)
    assert rolled_back_pointer == (150, 300)
    assert rolled_back_pending == {"t2": (450, 600)}
    assert conversation.pointer == (450, 600)


def test_alt_left_with_a_literal_plus_is_not_history_navigation() -> None:
    assert _claude_key("alt+Left")["key"] == "alt+left"
    assert _claude_key("alt+Left++")["key"] != "alt+left"


async def test_a_call_with_no_text_has_an_empty_rationale_never_computer_use(tmp_path: Path) -> None:
    # KAN-346: a stand-in word is not the model's own reason.
    client = ScriptedClient([_reply(_call("left_click", "t1", coordinate=[10, 10]))])
    backend = _backend(client)
    state = _state()
    decision = await backend.choose_action(state, await backend.perceive(_frame(tmp_path), state))
    assert decision.action.action_type is ActionType.CLICK
    assert decision.rationale == ""


async def test_a_silent_finish_has_an_empty_rationale_never_task_complete(tmp_path: Path) -> None:
    client = ScriptedClient([_reply(stop_reason="end_turn")])
    backend = _backend(client)
    state = _state((ActionType.CLICK, True))
    decision = await backend.choose_action(state, await backend.perceive(_frame(tmp_path), state))
    assert decision.action.action_type is ActionType.STOP
    assert decision.rationale == ""


async def test_no_action_before_acting_has_an_empty_rationale_never_a_stand_in(tmp_path: Path) -> None:
    client = ScriptedClient([_reply(stop_reason="end_turn")])
    backend = _backend(client)
    state = _state()
    decision = await backend.choose_action(state, await backend.perceive(_frame(tmp_path), state))
    assert decision.action.action_type is ActionType.WAIT
    assert decision.rationale == ""


async def test_a_zoomed_claude_steps_usage_counts_both_requests(tmp_path: Path) -> None:
    """KAN-521: a zoom turn and the turn after it are two billed requests in one usage record."""
    client = _zoom_client(
        [_reply(_call("zoom", "z1", region=[0, 0, 640, 360])), _reply(_call("left_click", "t1", coordinate=[1, 1]))]
    )
    client.latest_usage = lambda: ModelUsage(
        provider="anthropic", model="claude-opus-5-5", request_kind="computer_use", input_tokens=10
    )
    backend = _backend(client)

    await backend.perceive(_frame(tmp_path), _state())

    usage = backend.latest_debug_artifacts().usage
    assert (usage.request_count, usage.input_tokens) == (2, 20)
