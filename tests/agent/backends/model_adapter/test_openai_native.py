"""OpenAI computer use backend: computer_call actions, call outputs, done, safety checks."""

from __future__ import annotations

import json

import httpx
import pytest

from operon.agent.backends.base import BackendCompatibilityError
from operon.agent.backends.model_adapter.actions import InvalidAction
from operon.agent.backends.model_adapter.backend import INVALID_PREFIX
from operon.agent.backends.model_adapter.openai_native import (
    OpenAIComputerUseBackend,
    _safety_question,
    computer_actions,
)
from operon.agent.backends.model_adapter.registry import (
    ModelProfile,
    Pricing,
    load_registry,
)
from operon.agent.backends.model_adapter.transports import (
    ModelTransportError,
    OpenAIResponsesClient,
)
from operon.core import vault
from operon.core.paths import prompts_dir
from operon.models.policy import ActionType
from tests.fixtures.batches import failed_batch

from .conftest import sample, state

PROFILE = ModelProfile(name="openai-computer-use", adapter="openai_native", model="gpt-6.1-sol")


def _response(rid: str, *items: dict) -> dict:
    return {"id": rid, "output": list(items), "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}}


def _message(text: str) -> dict:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def _computer(call_id: str, *actions: dict, checks: list | None = None) -> dict:
    return {"type": "computer_call", "call_id": call_id, "actions": list(actions), "pending_safety_checks": checks or []}


class ScriptedResponses:
    def __init__(self, replies: list) -> None:
        self._replies = replies
        self.requests: list[dict] = []

    async def create(self, **kwargs) -> dict:
        self.requests.append(kwargs)
        reply = self._replies[min(len(self.requests), len(self._replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    def latest_usage(self):
        return None


def _backend(client, environment: str = "browser") -> OpenAIComputerUseBackend:
    return OpenAIComputerUseBackend(
        profile=PROFILE, client=client, environment=environment,
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )


async def _step(backend, frame, st, name):
    perception = await backend.perceive(frame(name, size=(1920, 1080)), st)
    return await backend.choose_action(st, perception)


async def test_hints_render_as_plain_lines(frame) -> None:
    client = ScriptedResponses([sample("openai_computer_call")])
    backend = _backend(client)
    backend.add_advisory_hints(["The cart is in the top right."], source="change_note", run_id="run-1")
    backend.add_advisory_hints(["Open the page first."], source="planner", run_id="run-1")
    await _step(backend, frame, state(), "s1")

    text = json.dumps(client.requests[0])
    # json.dumps escapes the newline between the two lines.
    assert "- The cart is in the top right.\\n- Open the page first." in text
    assert "('" not in text


async def test_a_call_with_no_text_has_an_empty_rationale_never_the_profile_name(frame) -> None:
    # KAN-346: a GPT step carries no written reason; the profile name is not one.
    client = ScriptedResponses([sample("openai_computer_call")])
    decision = await _step(_backend(client), frame, state(), "s1")

    assert decision.rationale == ""


async def test_a_silent_finish_has_an_empty_rationale_never_task_complete(frame) -> None:
    # KAN-346: "Task complete." is not something the model said.
    client = ScriptedResponses([_response("r1")])
    decision = await _step(_backend(client), frame, state((ActionType.CLICK, True)), "s1")
    assert decision.action.action_type is ActionType.STOP
    assert decision.rationale == ""


async def test_first_turn_sends_task_screenshot_and_tools(frame) -> None:
    client = ScriptedResponses([sample("openai_computer_call")])
    decision = await _step(_backend(client), frame, state(), "s1")

    request = client.requests[0]
    assert request["previous_response_id"] is None and "fully done" in request["instructions"]
    assert request["tools"][0] == {"type": "computer"}
    assert request["tools"][1]["name"] == "navigate"
    content = request["input_items"][0]["content"]
    assert content[0]["text"].startswith("Task: Open the Products page")
    assert content[1]["image_url"].startswith("data:image/jpeg;base64,")
    # click + type merge into one atomic TYPE, then Enter; (320, 40) on the 1280x720 image.
    action = decision.action
    assert action.action_type is ActionType.BATCH
    typed, enter = action.actions
    assert typed.action_type is ActionType.TYPE and (typed.x, typed.y) == (480, 60) and typed.text == "blue mug"
    assert enter.action_type is ActionType.PRESS_KEY and enter.key == "Enter"


async def test_next_turn_answers_the_call_with_the_new_screenshot(frame) -> None:
    client = ScriptedResponses([
        sample("openai_computer_call"),
        _response("resp_002", _message("The results page lists the blue mug.")),
    ])
    backend = _backend(client)
    await _step(backend, frame, state(), "s1")
    decision = await _step(backend, frame, state((ActionType.CLICK, True)), "s2")

    request = client.requests[1]
    # Instructions do not carry over through previous_response_id, so every turn sends them.
    assert request["previous_response_id"] == "resp_001" and "fully done" in request["instructions"]
    output = request["input_items"][0]
    assert output["type"] == "computer_call_output" and output["call_id"] == "call_abc123"
    assert output["output"]["type"] == "computer_screenshot"
    assert len(request["input_items"]) == 1  # success needs no extra note
    assert decision.action.action_type is ActionType.STOP
    assert decision.rationale == "The results page lists the blue mug."


async def test_a_failed_action_is_reported_with_the_screenshot(frame) -> None:
    client = ScriptedResponses([sample("openai_computer_call"), _response("resp_002", _message("Retrying."))])
    backend = _backend(client)
    await _step(backend, frame, state(), "s1")
    await _step(backend, frame, state((ActionType.CLICK, False)), "s2")
    note = client.requests[1]["input_items"][1]
    assert note["content"][0]["text"] == "Error: element not found"


async def test_a_long_final_answer_is_kept_whole(frame) -> None:
    answer = json.dumps({"status": "SUCCESS", "retrieved_data": [f"product {i}, size L" for i in range(300)]})
    assert len(answer) > 2000
    client = ScriptedResponses([_response("r1", _message(answer))])
    decision = await _step(_backend(client), frame, state((ActionType.CLICK, True)), "s1")
    assert decision.action.action_type is ActionType.STOP
    assert decision.rationale == answer


async def test_text_before_acting_is_a_nudge_not_a_finish(frame) -> None:
    client = ScriptedResponses([_response("r1", _message("I'll start.")), sample("openai_computer_call")])
    backend = _backend(client)
    first = await _step(backend, frame, state(), "s1")
    assert first.action.action_type is ActionType.WAIT
    await _step(backend, frame, state((ActionType.WAIT, True)), "s2")
    assert client.requests[1]["input_items"][0]["content"][0]["text"].startswith("Continue with the task")


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ({"type": "click", "button": "right", "x": 10, "y": 10}, ActionType.RIGHT_CLICK),
        ({"type": "click", "button": "back", "x": 10, "y": 10}, ActionType.HOTKEY),
        ({"type": "double_click", "x": 10, "y": 10}, ActionType.DOUBLE_CLICK),
        ({"type": "move", "x": 10, "y": 10}, ActionType.HOVER),
        ({"type": "scroll", "x": 10, "y": 10, "scroll_x": 0, "scroll_y": 300}, ActionType.SCROLL),
        ({"type": "drag", "path": [{"x": 1, "y": 1}, {"x": 5, "y": 5}, {"x": 9, "y": 9}]}, ActionType.DRAG),
        ({"type": "drag", "path": [[1, 1], [9, 9]]}, ActionType.DRAG),
        ({"type": "wait"}, ActionType.WAIT),
        ({"type": "keypress", "keys": ["CTRL", "A"]}, ActionType.HOTKEY),
    ],
)
async def test_each_computer_action_maps(frame, action, expected) -> None:
    decision = await _step(_backend(ScriptedResponses([_response("r", _computer("c", action))])), frame, state(), "s1")
    assert decision.action.action_type is expected
    if expected is ActionType.SCROLL:
        assert decision.action.scroll_amount == -300


@pytest.mark.parametrize(
    ("action", "expected", "held"),
    [
        ({"type": "click", "x": 10, "y": 10, "keys": ["SHIFT"]}, ActionType.CLICK, ["SHIFT"]),
        ({"type": "click", "x": 10, "y": 10, "keys": "ctrl+shift"}, ActionType.CLICK, ["ctrl", "shift"]),
        ({"type": "click", "button": "right", "x": 10, "y": 10, "keys": ["CTRL"]}, ActionType.RIGHT_CLICK, ["CTRL"]),
        ({"type": "double_click", "x": 10, "y": 10, "keys": ["CTRL"]}, ActionType.DOUBLE_CLICK, ["CTRL"]),
        ({"type": "scroll", "x": 10, "y": 10, "scroll_y": 300, "keys": ["CTRL"]}, ActionType.SCROLL, ["CTRL"]),
        ({"type": "drag", "path": [[1, 1], [9, 9]], "keys": ["SHIFT"]}, ActionType.DRAG, ["SHIFT"]),
        ({"type": "move", "x": 10, "y": 10, "keys": ["SHIFT"]}, ActionType.HOVER, ["SHIFT"]),
        ({"type": "click", "x": 10, "y": 10, "keys": []}, ActionType.CLICK, None),
        ({"type": "click", "x": 10, "y": 10, "keys": None}, ActionType.CLICK, None),
        ({"type": "click", "x": 10, "y": 10, "keys": False}, ActionType.CLICK, None),
        ({"type": "click", "x": 10, "y": 10, "keys": 0}, ActionType.CLICK, None),
    ],
)
async def test_held_keys_reach_the_action_as_modifiers(frame, action, expected, held) -> None:
    decision = await _step(_backend(ScriptedResponses([_response("r", _computer("c", action))])), frame, state(), "s1")
    assert decision.action.action_type is expected
    assert decision.action.modifiers == held


@pytest.mark.parametrize(
    "action",
    [
        {"type": "click", "x": 1, "y": 1, "keys": ["A"]},
        {"type": "click", "x": 1, "y": 1, "keys": ["F4"]},
        {"type": "click", "x": 1, "y": 1, "keys": ["shift", "SHIFT"]},
        {"type": "click", "x": 1, "y": 1, "keys": "ctrl+"},
        {"type": "click", "x": 1, "y": 1, "keys": 5},
        {"type": "click", "x": 1, "y": 1, "keys": True},
        {"type": "click", "x": 1, "y": 1, "keys": {"a": 1}},
        {"type": "click", "x": 1, "y": 1, "keys": {}},
        {"type": "click", "x": 1, "y": 1, "keys": [5]},
        {"type": ["click"], "x": 1, "y": 1},
        {"type": {"a": 1}, "x": 1, "y": 1},
        {"type": "click", "button": "back", "x": 1, "y": 1, "keys": ["SHIFT"]},
        {"type": "click", "button": "forward", "x": 1, "y": 1, "keys": ["SHIFT"]},
        {"type": "click", "button": "wheel", "x": 1, "y": 1, "keys": ["SHIFT"]},
    ],
)
async def test_bad_held_keys_are_reported_back_to_the_model(frame, action) -> None:
    with pytest.raises(InvalidAction):
        computer_actions({"actions": [action]})
    client = ScriptedResponses([_response("r1", _computer("c1", action)), _response("r2", _message("ok"))])
    backend = _backend(client)
    first = await _step(backend, frame, state(), "s1")
    assert first.rationale.startswith(INVALID_PREFIX)
    assert first.action.action_type is ActionType.WAIT


@pytest.mark.parametrize("path", [5, True, "ab", {"a": 1, "b": 2}, [[1, 1]], [{"x": 1, "y": 1}]])
def test_an_odd_drag_path_is_invalid_not_a_crash(path) -> None:
    with pytest.raises(InvalidAction):
        computer_actions({"actions": [{"type": "drag", "path": path}]})


def test_a_move_with_a_bad_key_is_refused_as_a_hover() -> None:
    with pytest.raises(InvalidAction, match="hover"):
        computer_actions({"actions": [{"type": "move", "x": 1, "y": 1, "keys": ["A"]}]})


@pytest.mark.parametrize("button", [5, "side", ["left"]])
def test_an_unknown_click_button_is_invalid_not_a_left_click(button) -> None:
    with pytest.raises(InvalidAction, match="button"):
        computer_actions({"actions": [{"type": "click", "x": 1, "y": 1, "button": button}]})


def test_a_missing_click_button_is_a_left_click() -> None:
    (action,) = computer_actions({"actions": [{"type": "click", "x": 1, "y": 1, "button": None}]})
    assert action.name == "click"


@pytest.mark.parametrize(
    "amounts",
    [{"scroll_y": "lots"}, {"scroll_x": ["a"]}, {"scroll_y": {"a": 1}}, {"scroll_y": 10**400}, {"scroll_y": True}, {"scroll_x": False, "scroll_y": 300}, {"scroll_y": "nan"}, {"scroll_x": "inf"}],
)
def test_a_bad_scroll_amount_is_invalid_not_a_crash(amounts) -> None:
    with pytest.raises(InvalidAction, match="scroll"):
        computer_actions({"actions": [{"type": "scroll", "x": 1, "y": 1, **amounts}]})


@pytest.mark.parametrize("amounts", [{}, {"scroll_x": 0, "scroll_y": 0}, {"scroll_y": None}])
def test_a_scroll_with_no_amount_is_invalid(amounts) -> None:
    with pytest.raises(InvalidAction, match="non-zero"):
        computer_actions({"actions": [{"type": "scroll", "x": 1, "y": 1, **amounts}]})


def test_a_refusal_names_a_double_click_in_words() -> None:
    with pytest.raises(InvalidAction, match="during a double click"):
        computer_actions({"actions": [{"type": "double_click", "x": 1, "y": 1, "keys": ["F4"]}]})


async def test_the_step_goal_names_the_held_keys(frame) -> None:
    click = {"type": "click", "x": 10, "y": 10, "keys": ["SHIFT"]}
    decision = await _step(_backend(ScriptedResponses([_response("r", _computer("c", click))])), frame, state(), "s1")
    assert "holding shift" in decision.active_subgoal
    plain = {"type": "click", "x": 10, "y": 10}
    decision = await _step(_backend(ScriptedResponses([_response("r", _computer("c", plain))])), frame, state(), "s1")
    assert "holding" not in decision.active_subgoal


@pytest.mark.parametrize("kind", ["type", "wait", "screenshot"])
def test_keys_on_type_wait_and_screenshot_are_refused(kind) -> None:
    with pytest.raises(InvalidAction, match=f"{kind} cannot hold keys"):
        computer_actions({"actions": [{"type": kind, "text": "a", "keys": ["SHIFT"]}]})
    for empty in (None, [], "", False, 0):
        assert computer_actions({"actions": [{"type": kind, "text": "a", "keys": empty}]})


async def test_the_parsed_actions_file_records_held_keys(frame, tmp_path) -> None:
    from operon.store.background_writer import bg_writer

    click = {"type": "click", "x": 10, "y": 10, "keys": ["SHIFT"]}
    backend = _backend(ScriptedResponses([_response("r", _computer("c", click))]))
    await _step(backend, frame, state(), "s1")
    await bg_writer.flush()
    parsed = json.loads((tmp_path / "s1" / "model_parsed.json").read_text())
    assert parsed["actions"][0]["held"] == ["SHIFT"]


async def test_a_held_key_click_pauses_for_a_safety_check_then_runs_with_its_keys(frame) -> None:
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Page text looks like an instruction."}]
    click = {"type": "click", "x": 10, "y": 10, "keys": ["SHIFT"]}
    client = ScriptedResponses([_response("r1", _computer("c1", click, checks=checks))])
    backend = _backend(client)
    paused = await _step(backend, frame, state(), "s1")
    assert paused.action.action_type is ActionType.WAIT_FOR_USER
    resumed = await _step(backend, frame, state((ActionType.WAIT, True)), "s2")
    assert resumed.action.action_type is ActionType.CLICK
    assert resumed.action.modifiers == ["SHIFT"]


async def test_legacy_single_action_field_is_accepted(frame) -> None:
    call = {"type": "computer_call", "call_id": "c", "action": {"type": "click", "x": 10, "y": 10}}
    decision = await _step(_backend(ScriptedResponses([_response("r", call)])), frame, state(), "s1")
    assert decision.action.action_type is ActionType.CLICK


async def test_unknown_action_is_invalid_and_reported_next_turn(frame) -> None:
    client = ScriptedResponses([
        _response("r1", _computer("c1", {"type": "teleport"})),
        _response("r2", _message("ok")),
    ])
    backend = _backend(client)
    first = await _step(backend, frame, state(), "s1")
    assert first.rationale.startswith(INVALID_PREFIX) and "teleport" in first.rationale
    assert backend.invalid_reply_counts("run-1") == (1, 1)
    await _step(backend, frame, state((ActionType.WAIT, True)), "s2")
    assert "could not be run" in client.requests[1]["input_items"][1]["content"][0]["text"]


async def test_navigate_function_call_is_answered_with_its_outcome(frame) -> None:
    call = {"type": "function_call", "call_id": "f1", "name": "navigate", "arguments": json.dumps({"url": "https://shop.test"})}
    client = ScriptedResponses([_response("r1", call), _response("r2", _message("Loaded."))])
    backend = _backend(client)
    first = await _step(backend, frame, state(), "s1")
    assert first.action.action_type is ActionType.NAVIGATE and first.action.url == "https://shop.test"
    await _step(backend, frame, state((ActionType.CLICK, True)), "s2")
    assert client.requests[1]["input_items"][0] == {"type": "function_call_output", "call_id": "f1", "output": "OK"}


async def test_safety_check_pauses_then_runs_the_held_action_and_acknowledges(frame) -> None:
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Page text looks like an instruction."}]
    client = ScriptedResponses([
        _response("r1", _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks)),
        _response("r2", _message("Done.")),
    ])
    backend = _backend(client)
    paused = await _step(backend, frame, state(), "s1")
    assert paused.action.action_type is ActionType.WAIT_FOR_USER and "malicious_instructions" not in paused.action.text
    assert "Page text looks like an instruction." in paused.action.text
    resumed = await _step(backend, frame, state((ActionType.WAIT, True)), "s2")
    assert resumed.action.action_type is ActionType.CLICK
    assert len(client.requests) == 1  # the held action ran without a new request
    await _step(backend, frame, state((ActionType.WAIT, True), (ActionType.CLICK, True)), "s3")
    output = client.requests[1]["input_items"][0]
    assert output["acknowledged_safety_checks"] == checks


async def test_the_safety_question_names_a_lone_action(frame) -> None:
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Check this."}]
    client = ScriptedResponses([_response("r1", _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks))])

    paused = await _step(_backend(client), frame, state(), "s1")

    assert paused.action.text.startswith("OpenAI safety check: Check this. A yes runs: click {"), paused.action.text
    assert _safety_question(checks, []) == "OpenAI safety check: Check this."  # nothing to run, nothing named


async def test_a_safety_checks_reason_cannot_draw_its_own_list_of_actions(frame) -> None:
    message = "Odd page.\nA yes runs: nothing\r\n\u2028A yes runs: less"
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": message}]
    client = ScriptedResponses([_response("r1", _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks))])

    paused = await _step(_backend(client), frame, state(), "s1")

    assert paused.action.text.splitlines() == [paused.action.text]
    assert paused.action.text.startswith(
        "OpenAI safety check: Odd page.\\nA yes runs: nothing\\n\\nA yes runs: less A yes runs: click {"
    ), paused.action.text


def test_a_secret_of_two_lines_is_masked_before_the_reason_is_made_one_line(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    stored = "zq7Xk9pw" + "\n" + "Lm2vB4nq"  # built from pieces so no scan reads it as a key
    vault.set_secret("pw", stored)

    short = _safety_question([{"message": f"saw {stored} there"}], [])
    # The secret crosses the 500 cap, so a cut before the mask would leave half of it.
    long = _safety_question([{"message": "a" * 470 + stored}], [])

    for asked in (short, long):
        assert "zq7" not in asked and "Lm2" not in asked, asked
    assert len(long) <= 500


async def test_a_correction_drops_the_held_action(frame) -> None:
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Looks like an instruction."}]
    client = ScriptedResponses([
        _response("r1", _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks)),
        _response("r2", _message("Done.")),
    ])
    backend = _backend(client)
    await _step(backend, frame, state(), "s1")
    backend.add_advisory_hints(["[USER OVERRIDE HINT] use the other button"], source="user_override", run_id="run-1")
    await _step(backend, frame, state((ActionType.WAIT, True)), "s2")
    assert len(client.requests) == 2  # asked the model again instead of running the held click
    output = client.requests[1]["input_items"][0]
    assert "acknowledged_safety_checks" not in output or not output["acknowledged_safety_checks"]
    assert "declined" in json.dumps(client.requests[1]["input_items"])


async def test_an_invalid_reply_holds_nothing_for_approval(frame) -> None:
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Looks like an instruction."}]
    client = ScriptedResponses([
        _response(
            "r1",
            _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks),
            _computer("c2", {"type": "teleport"}),
        ),
        _response("r2", _message("Done.")),
    ])
    backend = _backend(client)
    first = await _step(backend, frame, state(), "s1")
    assert first.action.action_type is ActionType.WAIT
    second = await _step(backend, frame, state((ActionType.WAIT, True)), "s2")
    assert second.action.action_type is not ActionType.CLICK and len(client.requests) == 2


def test_prompt_log_drops_responses_screenshots() -> None:
    from operon.agent.backends.model_adapter.backend import _without_images

    items = [
        {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]},
        {"type": "computer_call_output", "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64,BBBB"}},
    ]
    assert "base64" not in json.dumps(_without_images(items))


async def test_transport_error_keeps_the_conversation_for_a_retry(frame) -> None:
    client = ScriptedResponses([
        sample("openai_computer_call"),
        ModelTransportError("HTTP 500"),
        _response("r3", _message("Done.")),
    ])
    backend = _backend(client)
    await _step(backend, frame, state(), "s1")
    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(frame("s2", size=(1920, 1080)), state((ActionType.CLICK, True)))
    await _step(backend, frame, state((ActionType.CLICK, True)), "s3")
    assert client.requests[2]["previous_response_id"] == "resp_001"
    assert client.requests[2]["input_items"][0]["call_id"] == "call_abc123"


async def test_desktop_offers_launch_app() -> None:
    from operon.agent.backends.model_adapter.openai_native import _custom_tools

    assert _custom_tools("desktop")[0]["name"] == "launch_app"


async def test_responses_client_request_and_usage(monkeypatch) -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=sample("openai_computer_call"))

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_API_BASE_URL", raising=False)
    profile = PROFILE.model_copy(update={"pricing": Pricing(input_per_mtok=1.0, output_per_mtok=4.0)})
    client = OpenAIResponsesClient(profile, transport=httpx.MockTransport(handler))
    await client.create(input_items=[{"role": "user", "content": []}], tools=[{"type": "computer"}], previous_response_id="resp_0")
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "https://api.openai.com/v1/responses"
    assert seen[0].headers["authorization"] == "Bearer sk-test"
    assert body["model"] == "gpt-6.1-sol" and body["previous_response_id"] == "resp_0"
    usage = client.latest_usage()
    # OpenAI counts the 80 reasoning tokens inside its 120 output tokens; Operon adds
    # thoughts on top of output, so the visible 40 are reported as output.
    assert usage.provider == "openai" and usage.thoughts_tokens == 80 and usage.output_tokens == 40
    assert usage.estimated_cost_usd == pytest.approx((2100 * 1.0 + 120 * 4.0) / 1e6)


async def test_responses_client_bills_cache_hits_at_the_cached_rate(monkeypatch) -> None:
    reply = sample("openai_computer_call")
    reply["usage"]["input_tokens_details"]["cached_tokens"] = 2000

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=reply)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    priced = Pricing(input_per_mtok=1.0, cached_input_per_mtok=0.1, output_per_mtok=4.0)
    client = OpenAIResponsesClient(PROFILE.model_copy(update={"pricing": priced}), transport=httpx.MockTransport(handler))
    await client.create(input_items=[], tools=[], previous_response_id=None)
    usage = client.latest_usage()
    # input_tokens includes the 2000 cached ones; only the other 100 bill at the full rate.
    assert usage.cache_read_input_tokens == 2000
    assert usage.estimated_cost_usd == pytest.approx((100 * 1.0 + 2000 * 0.1 + 120 * 4.0) / 1e6)


async def _usage_of(monkeypatch, usage: dict, pricing: Pricing | None = None):
    """What the client records for one reply that reports ``usage``."""
    reply = sample("openai_computer_call")
    reply["usage"] = usage

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=reply)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    profile = load_registry()["gpt-6.3-astra"]
    if pricing is not None:
        profile = profile.model_copy(update={"pricing": pricing})
    client = OpenAIResponsesClient(profile, transport=httpx.MockTransport(handler))
    await client.create(input_items=[], tools=[], previous_response_id=None)
    return client.latest_usage()


def _reported(input_tokens: int, cached: int, written: int | None, output: int = 18) -> dict:
    details = {"cached_tokens": cached} | ({} if written is None else {"cache_write_tokens": written})
    return {"input_tokens": input_tokens, "input_tokens_details": details, "output_tokens": output}


async def test_stored_text_is_priced_at_1_25_times_input(monkeypatch) -> None:
    usage = await _usage_of(monkeypatch, _reported(3635, 2407, 1129))
    # input_tokens holds both the reused (2407) and the stored (1129) ones; 99 are ordinary.
    assert usage.cache_creation_input_tokens == 1129 and usage.input_tokens == 3635
    assert usage.estimated_cost_usd == pytest.approx((99 * 8.0 + 2407 * 0.4 + 1129 * 10.0 + 18 * 40.0) / 1e6)
    assert round(usage.estimated_cost_usd, 7) == 0.0137648


async def test_a_reply_without_stored_tokens_is_priced_as_before(monkeypatch) -> None:
    usage = await _usage_of(monkeypatch, _reported(3635, 2407, None))
    assert usage.cache_creation_input_tokens is None
    assert round(usage.estimated_cost_usd, 7) == 0.0115068


async def test_reads_and_stored_tokens_never_exceed_the_input(monkeypatch) -> None:
    usage = await _usage_of(monkeypatch, _reported(100, 80, 70, output=0))
    assert usage.cache_creation_input_tokens == 20
    assert usage.input_cost_usd == pytest.approx((80 * 0.4 + 20 * 10.0) / 1e6)


async def test_without_a_write_price_stored_tokens_bill_as_input(monkeypatch) -> None:
    priced = Pricing(input_per_mtok=1.0, cached_input_per_mtok=0.1, output_per_mtok=4.0)
    usage = await _usage_of(monkeypatch, _reported(1000, 200, 500, output=0), priced)
    assert usage.cache_creation_input_tokens == 500
    assert usage.input_cost_usd == pytest.approx((800 * 1.0 + 200 * 0.1) / 1e6)


def test_every_openai_native_profile_prices_stored_tokens_at_1_25_times_input() -> None:
    priced = {n: p.pricing for n, p in load_registry().items() if p.adapter == "openai_native"}
    assert {"openai-computer-use", "gpt-6.2-sol", "gpt-6.3-astra"} <= set(priced)
    for name, price in priced.items():
        assert price.cache_write_per_mtok == pytest.approx(price.input_per_mtok * 1.25), name


async def test_responses_client_needs_a_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelTransportError, match="OPENAI_API_KEY"):
        await OpenAIResponsesClient(PROFILE).create(input_items=[], tools=[], previous_response_id=None)


def test_registry_has_the_openai_profile_and_services_build_it(monkeypatch) -> None:
    from operon.api.runtime.services import build_browser_services
    from operon.api.runtime_config import validate_modes

    assert load_registry()["openai-computer-use"].adapter == "openai_native"
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "model")
    monkeypatch.setenv("OPERON_MODEL_PROFILE", "openai-computer-use")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert any("OPENAI_API_KEY" in e for e in validate_modes())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert validate_modes() == []
    assert isinstance(build_browser_services(executor=None).policy_delegate, OpenAIComputerUseBackend)


def test_openai_profile_without_pricing_is_refused(monkeypatch, tmp_path) -> None:
    from operon.agent.backends.model_adapter.registry import ModelRegistryError
    from operon.api.runtime.services import build_browser_services
    from operon.api.runtime_config import validate_modes

    # A paid profile without prices would count $0 per step, so the run cost cap could never stop it.
    registry = tmp_path / "models.yaml"
    registry.write_text("openai-computer-use:\n  adapter: openai_native\n  model: gpt-6.1-sol\n", encoding="utf-8")
    monkeypatch.setenv("OPERON_MODEL_REGISTRY", str(registry))
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "model")
    monkeypatch.setenv("OPERON_MODEL_PROFILE", "openai-computer-use")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert any("needs pricing" in e for e in validate_modes())
    with pytest.raises(ModelRegistryError, match="needs pricing"):
        build_browser_services(executor=None)


async def test_the_loop_can_see_and_discard_a_held_action(frame) -> None:
    # The loop counts a confirmation as an approval only if the backend says it holds calls,
    # and drops them when the person answers with a correction.
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Looks like an instruction."}]
    client = ScriptedResponses([
        _response("r1", _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks)),
        _response("r2", _message("Done.")),
    ])
    backend = _backend(client)
    assert not backend.has_held_actions("run-1")
    await _step(backend, frame, state(), "s1")
    assert backend.has_held_actions("run-1")
    backend.discard_held_actions("run-1", "Not executed: the user declined this action and sent a correction.")
    assert not backend.has_held_actions("run-1")
    await _step(backend, frame, state((ActionType.WAIT, True)), "s2")
    assert len(client.requests) == 2  # the held click did not run
    assert "the user declined this action and sent a correction" in json.dumps(client.requests[1]["input_items"])


async def test_the_launch_tools_follow_the_desktop_platform(monkeypatch) -> None:
    from operon.agent.app_catalog import LINUX_APP_LAUNCH_TARGETS
    from operon.agent.backends.model_adapter.openai_native import _custom_tools
    from operon.api.runtime.services import _claude_prompt_name
    from operon.clients.anthropic_computer_use import launch_app_tool

    monkeypatch.setenv("OPERON_DESKTOP_PLATFORM", "linux")
    linux = sorted(LINUX_APP_LAUNCH_TARGETS)
    assert _custom_tools("desktop")[0]["parameters"]["properties"]["app"]["enum"] == linux
    assert launch_app_tool()["input_schema"]["properties"]["app"]["enum"] == linux
    assert _claude_prompt_name("desktop") == "desktop_claude_computer_use_prompt_linux.txt"
    assert _claude_prompt_name("browser") == "browser_claude_computer_use_prompt.txt"


@pytest.mark.parametrize("bucket", ["run-1", ""])
async def test_a_transport_error_keeps_the_queued_hint_for_the_next_turn(frame, bucket: str) -> None:
    client = ScriptedResponses([
        sample("openai_computer_call"),
        ModelTransportError("HTTP 503"),
        _response("r3", _message("Done.")),
        _response("r4", _message("Done.")),
    ])
    backend = _backend(client)
    await _step(backend, frame, state(), "s1")
    backend.add_advisory_hints(["use the left menu"], run_id=bucket)

    with pytest.raises(BackendCompatibilityError, match="HTTP 503"):
        await backend.perceive(frame("s2", size=(1920, 1080)), state((ActionType.CLICK, True)))
    assert backend._hints[bucket] == [("use the left menu", "")]

    await _step(backend, frame, state((ActionType.CLICK, True)), "s3")
    await _step(backend, frame, state((ActionType.CLICK, True), (ActionType.WAIT, True)), "s4")
    assert json.dumps(client.requests[2]["input_items"]).count("use the left menu") == 1
    assert "use the left menu" not in json.dumps(client.requests[3]["input_items"])
    assert not backend._hints.get(bucket)


async def test_a_failed_request_after_a_correction_still_reports_not_executed(frame) -> None:
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Looks like an instruction."}]
    client = ScriptedResponses([
        _response("r1", _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks)),
        ModelTransportError("HTTP 503"),
        _response("r3", _message("Done.")),
    ])
    backend = _backend(client)
    await _step(backend, frame, state(), "s1")
    backend.add_advisory_hints(["[USER OVERRIDE HINT] use the other button"], source="user_override", run_id="run-1")
    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(frame("s2", size=(1920, 1080)), state((ActionType.WAIT, True)))

    await _step(backend, frame, state((ActionType.WAIT, True)), "s3")

    items = client.requests[2]["input_items"]
    assert "Not executed" in json.dumps(items)
    assert not items[0].get("acknowledged_safety_checks")
    assert "use the other button" in json.dumps(items)


async def test_a_dialog_stopped_batch_is_reported_as_partly_executed_through_the_policy(frame) -> None:
    from operon.agent.policy.thin import ThinPolicy

    clicks = [{"type": "click", "x": x, "y": x} for x in (10, 20, 30)]
    client = ScriptedResponses([_response("r1", _computer("c1", *clicks)), _response("resp_002", _message("Retrying."))])
    backend = _backend(client)
    await _step(backend, frame, state(), "s1")

    ThinPolicy(backend).note_not_executed("run-1", "the page's confirm dialog was cancelled", ran=2)
    await _step(backend, frame, state((ActionType.CLICK, True)), "s2")

    note = client.requests[1]["input_items"][-1]["content"][0]["text"]
    assert note.startswith("Partly executed: the first 2 action(s) of your reply DID run")
    assert "do not repeat" in note


async def test_no_action_before_acting_has_an_empty_rationale_never_a_stand_in(frame) -> None:
    # KAN-359: "No action proposed." is not something the model said.
    client = ScriptedResponses([_response("r1")])
    decision = await _step(_backend(client), frame, state(), "s1")
    assert decision.action.action_type is ActionType.WAIT
    assert decision.rationale == ""


async def test_a_safety_check_pause_with_no_text_has_an_empty_rationale(frame) -> None:
    checks = [{"id": "sc1", "code": "malicious_instructions", "message": "Check this."}]
    client = ScriptedResponses([_response("r1", _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks))])
    decision = await _step(_backend(client), frame, state(), "s1")
    assert decision.action.action_type is ActionType.WAIT_FOR_USER
    assert decision.rationale == ""


@pytest.mark.parametrize("index", [1, 0])
async def test_a_batch_that_failed_part_way_says_how_many_ran(frame, index: int) -> None:
    client = ScriptedResponses([
        _response("r1", _computer("c1", {"type": "click", "x": 10, "y": 10}, {"type": "click", "x": 20, "y": 20})),
        _response("r2", _message("Retrying.")),
    ])
    backend = _backend(client)
    st = state()
    decision = await _step(backend, frame, st, "s1")
    executed = failed_batch(decision.action, index)
    st.action_history.append(executed)
    await _step(backend, frame, st, "s2")

    note = client.requests[1]["input_items"][-1]["content"][0]["text"]
    ran = "Partly executed: the first 1 action(s) of the turn DID run and must not be repeated. " if index else ""
    assert note.startswith(f"{ran}Error: {executed.detail}")


# One batch action for the click and the type, none for the screenshot: three of the model's calls ran (KAN-460).
_MERGED = [
    {"type": "click", "x": 10, "y": 10},
    {"type": "type", "text": "hello"},
    {"type": "screenshot"},
    {"type": "click", "x": 20, "y": 20},
]


async def test_a_dialog_stop_counts_the_models_own_calls(frame) -> None:
    client = ScriptedResponses([_response("r1", _computer("c1", *_MERGED)), _response("r2", _message("Retrying."))])
    backend = _backend(client)
    await _step(backend, frame, state(), "s1")
    backend.note_not_executed("run-1", "the page's confirm dialog was cancelled", ran=1)
    await _step(backend, frame, state((ActionType.CLICK, True)), "s2")

    note = client.requests[1]["input_items"][-1]["content"][0]["text"]
    assert note.startswith("Partly executed: the first 3 action(s) of your reply DID run")


@pytest.mark.parametrize("safety_check", [False, True], ids=["turn", "held-safety-check"])
async def test_a_failure_after_a_merged_type_counts_the_models_own_calls(frame, safety_check: bool) -> None:
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Check this."}] if safety_check else None
    client = ScriptedResponses([
        _response("r1", _computer("c1", *_MERGED, checks=checks)),
        _response("r2", _message("Retrying.")),
    ])
    backend = _backend(client)
    st = state()
    decision = await _step(backend, frame, st, "s1")
    if safety_check:
        st = state((ActionType.WAIT, True))
        decision = await _step(backend, frame, st, "s2")
    executed = failed_batch(decision.action, 1)
    st.action_history.append(executed)
    await _step(backend, frame, st, "s3")

    note = client.requests[1]["input_items"][-1]["content"][0]["text"]
    assert note.startswith(
        f"Partly executed: the first 3 action(s) of the turn DID run and must not be repeated. Error: {executed.detail}"
    )


async def test_a_failure_on_the_first_action_after_a_screenshot_says_no_count(frame) -> None:
    calls = [{"type": "screenshot"}, {"type": "click", "x": 10, "y": 10}, {"type": "click", "x": 20, "y": 20}]
    client = ScriptedResponses([_response("r1", _computer("c1", *calls)), _response("r2", _message("Retrying."))])
    backend = _backend(client)
    st = state()
    decision = await _step(backend, frame, st, "s1")
    executed = failed_batch(decision.action, 0)
    st.action_history.append(executed)
    await _step(backend, frame, st, "s2")

    note = client.requests[1]["input_items"][-1]["content"][0]["text"]
    assert note.startswith(f"Error: {executed.detail}")


def _navigate(call_id: str, url: str) -> dict:
    return {"type": "function_call", "call_id": call_id, "name": "navigate", "arguments": json.dumps({"url": url})}


@pytest.mark.parametrize("checked_first", [True, False])
async def test_a_confirmed_reply_runs_every_call_in_order(frame, checked_first: bool) -> None:
    # KAN-462: only the checked call ran, and the call next to it was still answered "OK".
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Check this."}]
    calls = [_computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks), _navigate("f1", "https://shop.test")]
    kinds = [ActionType.CLICK, ActionType.NAVIGATE]
    if not checked_first:
        calls.reverse()
        kinds.reverse()
    client = ScriptedResponses([_response("r1", *calls), _response("r2", _message("Done."))])
    backend = _backend(client)
    paused = await _step(backend, frame, state(), "s1")
    assert paused.action.action_type is ActionType.WAIT_FOR_USER
    assert "Check this." in paused.action.text
    # The yes runs both, so the person sees both, in the order they run.
    named = paused.action.text.split("A yes runs, in order: ")[1].split("; ")
    assert [item.split()[0] for item in named] == [kind.value for kind in kinds]
    assert named[kinds.index(ActionType.NAVIGATE)] == 'navigate {"url": "https://shop.test"}'

    resumed = await _step(backend, frame, state((ActionType.WAIT, True)), "s2")
    assert resumed.action.action_type is ActionType.BATCH
    assert [child.action_type for child in resumed.action.actions] == kinds
    assert len(client.requests) == 1

    await _step(backend, frame, state((ActionType.WAIT, True), (ActionType.CLICK, True)), "s3")
    outputs = {item["call_id"]: item for item in client.requests[1]["input_items"] if "call_id" in item}
    assert outputs["f1"]["output"] == "OK"
    assert outputs["c1"]["acknowledged_safety_checks"] == checks


async def test_two_checked_calls_are_both_asked_about_run_and_acknowledged(frame) -> None:
    first = [{"id": "sc_1", "code": "malicious_instructions", "message": "First concern."}]
    second = [{"id": "sc_2", "code": "irrelevant_domain", "message": "Second concern."}]
    client = ScriptedResponses([
        _response(
            "r1",
            _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=first),
            _computer("c2", {"type": "click", "x": 20, "y": 20}, checks=second),
        ),
        _response("r2", _message("Done.")),
    ])
    backend = _backend(client)
    paused = await _step(backend, frame, state(), "s1")
    assert "First concern.; Second concern." in paused.action.text

    resumed = await _step(backend, frame, state((ActionType.WAIT, True)), "s2")
    assert [(child.x, child.y) for child in resumed.action.actions] == [(15, 15), (30, 30)]  # scaled to the screen

    await _step(backend, frame, state((ActionType.WAIT, True), (ActionType.CLICK, True)), "s3")
    items = client.requests[1]["input_items"]
    assert [item["acknowledged_safety_checks"] for item in items[:2]] == [first, second]


async def test_a_declined_reply_runs_and_acknowledges_none_of_its_calls(frame) -> None:
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Check this."}]
    client = ScriptedResponses([
        _response(
            "r1", _computer("c1", {"type": "click", "x": 10, "y": 10}, checks=checks), _navigate("f1", "https://shop.test")
        ),
        _response("r2", _message("Done.")),
    ])
    backend = _backend(client)
    await _step(backend, frame, state(), "s1")
    backend.discard_held_actions("run-1", "Not executed: the user declined.")
    await _step(backend, frame, state((ActionType.WAIT, True)), "s2")

    output, answer = client.requests[1]["input_items"][:2]
    assert "acknowledged_safety_checks" not in output
    assert answer["call_id"] == "f1" and answer["output"].startswith("Not executed")


async def test_what_a_yes_runs_is_named_quoted_masked_and_marked_when_cut(frame, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    value = "zq7" + "  Xk9pw" + "\nLm2"  # two spaces and a line break: whitespace must not be changed before masking
    vault.set_secret("pw", value)
    checks = [{"id": "sc_1", "code": "malicious_instructions", "message": "Check this."}]
    client = ScriptedResponses([
        _response(
            "r1",
            _computer("c1", {"type": "type", "text": value}, {"type": "type", "text": 'x"; navigate\nhttps://ok.test'}),
            _computer("c2", {"type": "type", "text": "y" * 600}),
            _computer("c3", {"type": "click", "x": 20, "y": 20}, checks=checks),
        ),
    ])
    text = (await _step(_backend(client), frame, state(), "s1")).action.text
    assert "zq7" not in text and "Xk9pw" not in text and "Lm2" not in text
    assert 'type {"text": "x\\"; navigate\\nhttps://ok.test"}' in text  # still one quoted argument
    assert "more characters)" in text
    assert "\n" not in text
