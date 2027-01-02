"""KAN-539: Claude 5.6. A schema-failed reply runs nothing and is asked again, its history is never rewritten, and
its thinking stays on. Scripted clients, no network."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.desktop_claude_computer_use import (
    DesktopClaudeComputerUseBackend,
)
from operon.agent.backends.model_adapter.registry import (
    ModelRegistryError,
    load_registry,
    resolve_profile,
)
from operon.agent.perception.smart_capture import ExtraImage
from operon.api.runtime.services import build_chosen_backend, build_model_backend
from operon.api.runtime_config import validate_modes
from operon.clients.anthropic import (
    _reply_outcome,
    history_is_append_only,
    thinking_off_fields,
)
from operon.core.paths import prompts_dir
from operon.models.catalog import catalog
from operon.models.common import RunStatus
from operon.models.policy import ActionType
from operon.models.usage import ModelUsage, estimate_usage_cost

from ..test_words_only_stop import _loop_with_backend, _start
from .test_words_only_marking import _decide, _frame, _state

MODELS_56 = ["claude-sonnet-5-6", "claude-opus-5-6"]
FAILED = "schema_enforcement_failed"


def _click(call_id: str) -> dict:
    return {"type": "tool_use", "id": call_id, "name": "left_click", "toolset_name": "computer",
            "input": {"coordinate": [10, 10]}}


def _navigate(call_id: str) -> dict:
    return {"type": "tool_use", "id": call_id, "name": "navigate", "input": {"url": "https://example.com"}}


def _reply(*blocks: dict, stop_reason: str = "tool_use") -> dict:
    return {"content": list(blocks), "stop_reason": stop_reason}


def _failed(*blocks: dict) -> dict:
    return _reply(*blocks, stop_reason=FAILED)


class Client:
    def __init__(self, *replies: dict) -> None:
        self.replies, self.requests = list(replies), []
        self.on_request: Any = None

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        if self.on_request:
            self.on_request()
        self.requests.append(copy.deepcopy(messages))
        return self.replies[min(len(self.requests), len(self.replies)) - 1]

    def latest_usage(self) -> ModelUsage:
        return ModelUsage(provider="anthropic", model="claude-opus-5-6", request_kind="computer_use",
                          input_tokens=10, output_tokens=5)


def _backend(client: Client, cls: type = BrowserClaudeComputerUseBackend) -> BrowserClaudeComputerUseBackend:
    return cls(client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt")


def _assistant_turns(messages: list[dict]) -> list[dict]:
    return [m for m in messages if m["role"] == "assistant"]


@pytest.mark.parametrize("cls", [BrowserClaudeComputerUseBackend, DesktopClaudeComputerUseBackend])
@pytest.mark.parametrize(
    "bad",
    [pytest.param(_failed(), id="empty"), pytest.param(_failed(_click("b1"), _navigate("b2")), id="with-calls")],
)
async def test_a_schema_failed_reply_is_dropped_and_asked_again(tmp_path: Path, bad: dict, cls: type) -> None:
    client = Client(bad, _reply(_click("t1")), _reply({"type": "text", "text": "ok"}, stop_reason="end_turn"))
    backend = _backend(client, cls)
    state = _state()

    decision = await _decide(backend, tmp_path, state)

    assert decision.action.action_type is ActionType.CLICK and not decision.cut_off
    assert len(client.requests) == 2 and client.requests[1] == client.requests[0]
    assert backend.latest_debug_artifacts().usage.request_count == 2

    state = _state(ActionType.CLICK)
    await backend.perceive(_frame(tmp_path, "b"), state)
    sent = client.requests[-1]
    assert _assistant_turns(sent) == [{"role": "assistant", "content": [_click("t1")]}]
    assert "b1" not in json.dumps(sent) and "b2" not in json.dumps(sent)


@pytest.mark.parametrize(
    "bad",
    [pytest.param(_failed(), id="empty"),
     pytest.param(_failed({"type": "text", "text": "I am done."}, _click("b1")), id="with-calls")],
)
async def test_three_schema_failures_pause_and_are_never_done(tmp_path: Path, bad: dict) -> None:
    client = Client(bad, bad, bad, _reply(_click("t1")))
    backend = _backend(client)
    state = _state(ActionType.CLICK)

    decision = await _decide(backend, tmp_path, state)

    assert decision.action.action_type is ActionType.WAIT_FOR_USER
    assert "3 times in a row" in (decision.action.text or "")
    assert decision.rationale == "" and not decision.cut_off and decision.words_only is None
    assert len(client.requests) == 3
    usage = backend.latest_debug_artifacts().usage
    assert (usage.request_count, usage.input_tokens, usage.output_tokens) == (3, 30, 15)

    await backend.perceive(_frame(tmp_path, "b"), state)
    sent = client.requests[-1]
    assert not _assistant_turns(sent) and [m["role"] for m in sent] == ["user", "user"]
    assert sent[0] == client.requests[0][0]
    assert "tool_result" not in json.dumps(sent)


async def test_the_retry_count_starts_again_after_a_good_turn(tmp_path: Path) -> None:
    zoom = {"type": "tool_use", "id": "z1", "name": "zoom", "toolset_name": "computer",
            "input": {"region": [0, 0, 100, 100]}}
    client = Client(_failed(), _failed(), _reply(zoom), _failed(), _failed(), _reply(_click("t1")))
    client.zoom = True
    decision = await _decide(_backend(client), tmp_path, _state())
    assert decision.action.action_type is ActionType.CLICK and len(client.requests) == 6


async def test_three_schema_failures_after_a_zoom_keep_the_history_appended(tmp_path: Path) -> None:
    zoom = {"type": "tool_use", "id": "z1", "name": "zoom", "toolset_name": "computer",
            "input": {"region": [0, 0, 100, 100]}}
    client = Client(_reply(zoom), _failed(), _failed(), _failed(), _reply(_click("t1")))
    client.zoom = True
    backend = _backend(client)
    state = _state()

    decision = await _decide(backend, tmp_path, state)
    assert decision.action.action_type is ActionType.WAIT_FOR_USER and len(client.requests) == 4

    await backend.perceive(_frame(tmp_path, "b"), state)
    before, after = client.requests[3], client.requests[4]
    assert after[: len(before)] == before and [m["role"] for m in after[len(before):]] == ["user"]


async def test_the_cost_of_a_failed_try_is_saved_before_the_next_one(tmp_path: Path) -> None:
    client = Client(_failed(), _reply(_click("t1")))
    saved: list[int] = []
    usage_path = tmp_path / "step1" / "computer_use_usage.json"

    def look() -> None:
        saved.append(json.loads(usage_path.read_text())["request_count"] if usage_path.exists() else 0)

    client.on_request = look
    await _decide(_backend(client), tmp_path, _state())
    assert saved == [0, 1]


async def test_the_run_waits_for_the_person_after_three_schema_failures(tmp_path: Path) -> None:
    client = Client(_failed(_click("b1")))
    loop, run_store = _loop_with_backend(tmp_path, _backend(client))
    run = await _start(loop)
    from operon.models.common import StepRequest

    response = await loop.step_run(StepRequest(run_id=run.run_id))

    assert response.status is RunStatus.WAITING_FOR_USER
    state = await run_store.get_run(run.run_id)
    assert state is not None and "format of its tools" in (state.pause_reason or "")
    assert not loop.executor.execute.await_args_list


def test_a_schema_failed_reply_is_recorded_as_unusable() -> None:
    assert _reply_outcome(_failed(), "computer_use") == "unusable"


@pytest.mark.parametrize("model", MODELS_56)
def test_claude_5_6_thinking_is_never_turned_off(model: str) -> None:
    assert thinking_off_fields(model) == {"output_config": {"effort": "low"}}
    assert history_is_append_only(model)


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5", "claude-haiku-5-5", "claude-sonnet-5-60"])
def test_older_claude_models_are_not_append_only(model: str) -> None:
    assert not history_is_append_only(model)


_SETTINGS = [("OPERON_KEEP_SCREENSHOTS", "2"), ("OPERON_SHORT_CONTEXT", "on"), ("OPERON_SMART_CAPTURE", "on")]


@pytest.mark.parametrize("model", MODELS_56)
@pytest.mark.parametrize("environment", ["browser", "desktop"])
@pytest.mark.parametrize(("name", "value"), _SETTINGS)
def test_a_setting_that_rewrites_history_is_refused_for_5_6(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, environment: str, model: str
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")
    monkeypatch.setenv(name, value)
    with pytest.raises(ModelRegistryError, match=name):
        build_model_backend(environment, profile=resolve_profile(model))
    # A person's pick never edits history, and 5.5 still takes the setting.
    build_chosen_backend(environment, model)
    build_model_backend(environment, profile=resolve_profile("claude-opus-5-5"))


def test_the_refusal_names_every_setting_that_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in _SETTINGS:
        monkeypatch.setenv(name, value)
    with pytest.raises(ModelRegistryError) as refused:
        build_model_backend("browser", profile=resolve_profile("claude-opus-5-6"), client=Client())
    assert all(name in str(refused.value) for name, _ in _SETTINGS)


@pytest.mark.parametrize(("name", "value"), _SETTINGS)
def test_the_start_up_check_reports_the_same_refusal(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "model")
    monkeypatch.setenv("OPERON_DESKTOP_BACKEND", "computer_use")
    monkeypatch.setenv("OPERON_MODEL_PROFILE", "claude-opus-5-6")
    assert validate_modes() == []

    monkeypatch.setenv(name, value)
    with pytest.raises(ModelRegistryError) as refused:
        build_model_backend("browser")
    assert validate_modes() == [f"browser backend=model: {refused.value}"]

    monkeypatch.setenv("OPERON_MODEL_PROFILE", "claude-opus-5-5")
    assert validate_modes() == []


@pytest.mark.parametrize("model", [*MODELS_56, "claude-sonnet-5-6-20270101", "claude-opus-5-5"])
def test_a_backend_built_any_way_sends_5_6_its_history_unchanged(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setenv("OPERON_KEEP_SCREENSHOTS", "1")
    client = Client()
    client.model = model
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "eA=="}}
    messages = [{"role": "user", "content": [image]}, {"role": "user", "content": [image]}]
    sent = _backend(client)._messages_to_send(messages, "run-1")
    assert (sent == messages) is (model != "claude-opus-5-5")


@pytest.mark.parametrize(("model", "extra"), [("claude-opus-5-6", 0), ("claude-opus-5-5", 1)])
def test_smart_capture_turned_on_for_one_task_adds_no_pictures_for_5_6(model: str, extra: int) -> None:
    client = Client()
    client.model = model
    backend = _backend(client)
    backend.add_step_images([ExtraImage(b"x", "image/png", "smart_closeup.png")], "run-1", "a.png")
    assert len(backend.step_images_for("run-1", "a.png")) == extra


@pytest.mark.parametrize(
    ("model", "label", "prices", "fallbacks"),
    [
        ("claude-sonnet-5-6", "Claude Sonnet 5.6", (2.0, 10.0, 0.10), ("claude-sonnet-5-5", "claude-sonnet-5")),
        ("claude-opus-5-6", "Claude Opus 5.6", (4.0, 20.0, 0.20),
         ("claude-opus-5-5", "claude-opus-5", "claude-opus-4-8")),
    ],
)
def test_claude_5_6_is_priced_and_listed(model: str, label: str, prices: tuple, fallbacks: tuple) -> None:
    profile = load_registry()[model]
    assert (profile.adapter, profile.model, profile.effort, profile.label) == ("claude_native", model, "low", label)
    assert profile.run_room and profile.permitted_fallbacks == fallbacks
    assert profile.osworld is (model == "claude-sonnet-5-6")  # KAN-708: Opus 5.6 is not offered to OSWorld
    assert catalog().anthropic_prices[model] == prices
    assert catalog().run_room[model].profile == model
    cost = estimate_usage_cost(provider="anthropic", model=model, input_tokens=1_000_000, output_tokens=1_000_000,
                               cache_read_input_tokens=1_000_000)
    assert cost[2] == pytest.approx(sum(prices))
