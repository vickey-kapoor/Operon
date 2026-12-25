"""KAN-524: with ``OPERON_GIVE_UP_LINE`` on, the native Claude and GPT backends are told how to give up, and a
words-only give-up ends the run even before the model has acted. With it off nothing changes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.desktop_claude_computer_use import (
    DesktopClaudeComputerUseBackend,
)
from operon.agent.backends.model_adapter.openai_native import OpenAIComputerUseBackend
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.core.paths import prompts_dir
from operon.core.settings import get_settings
from operon.models.common import RunFailureCause, RunStatus, StepRequest, StopReason

from .backends.word_only_clients import (
    ClaudeClient,
    ResponsesClient,
    claude_text_reply,
    responses_text_reply,
)
from .test_words_only_stop import _loop_with_backend, _start

GAVE_UP = "Model gave up: the app the task asks for is not installed."
LINE = (
    "\n\nIf the task cannot be done (the app or the thing it asks for is not there, or it needs something you do not "
    'have), reply in words only, with no call, starting with "Model gave up: " and the reason.'
)
OPENAI_TODAY = (
    "You operate a computer to complete a task. When the task is fully done, reply with one short sentence saying "
    "what the screen shows and make no further calls. Put any answer the task asks for in that sentence."
)
PROFILE = ModelProfile(name="openai-computer-use", adapter="openai_native", model="gpt-6.1-sol")


class _Claude(ClaudeClient):
    def __init__(self, reply: dict[str, Any]) -> None:
        super().__init__(reply)
        self.instructions: list[str] = []

    async def generate_turn(self, *, system: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        self.instructions.append(system)
        return self.reply


class _Responses(ResponsesClient):
    def __init__(self, reply: dict[str, Any]) -> None:
        super().__init__(reply)
        self.instructions: list[str] = []

    async def create(self, **kwargs: Any) -> dict[str, Any]:
        self.instructions.append(kwargs["instructions"])
        return self.reply


def _claude(text: str, cls: type = BrowserClaudeComputerUseBackend, stop_reason: str = "end_turn"):
    client = _Claude({**claude_text_reply(text), "stop_reason": stop_reason})
    backend = cls(client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt")
    return backend, client


def _openai(text: str, status: str = "completed"):
    client = _Responses({**responses_text_reply(text), "status": status})
    backend = OpenAIComputerUseBackend(
        profile=PROFILE, client=client, environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )
    return backend, client


MAKERS = [
    pytest.param(lambda text: _claude(text), id="claude-browser"),
    pytest.param(lambda text: _claude(text, DesktopClaudeComputerUseBackend), id="claude-desktop"),
    pytest.param(_openai, id="openai"),
]


async def _run_one_step(tmp_path: Path, backend):
    loop, run_store = _loop_with_backend(tmp_path, backend)
    run = await _start(loop)
    await loop.step_run(StepRequest(run_id=run.run_id))
    state = await run_store.get_run(run.run_id)
    assert state is not None
    return state


@pytest.mark.parametrize("make", MAKERS)
async def test_the_give_up_line_is_sent_only_with_the_flag_on(tmp_path: Path, monkeypatch, make) -> None:
    monkeypatch.delenv("OPERON_GIVE_UP_LINE", raising=False)
    assert get_settings().give_up_line is False
    backend, client = make("Which account?")
    await _run_one_step(tmp_path / "off", backend)
    today = OPENAI_TODAY if isinstance(backend, OpenAIComputerUseBackend) else backend.system_prompt
    assert client.instructions == [today]

    monkeypatch.setenv("OPERON_GIVE_UP_LINE", "on")
    backend, client = make("Which account?")
    await _run_one_step(tmp_path / "on", backend)
    assert client.instructions == [today + LINE]


@pytest.mark.parametrize("make", MAKERS)
async def test_a_give_up_before_acting_ends_the_run_only_with_the_flag_on(tmp_path: Path, monkeypatch, make) -> None:
    monkeypatch.delenv("OPERON_GIVE_UP_LINE", raising=False)
    off = await _run_one_step(tmp_path / "off", make(GAVE_UP)[0])
    assert off.status is RunStatus.RUNNING and off.words_only_streak == 1 and off.failure_cause is None

    monkeypatch.setenv("OPERON_GIVE_UP_LINE", "on")
    state = await _run_one_step(tmp_path / "on", make(GAVE_UP)[0])
    assert state.status is RunStatus.FAILED and state.step_count == 1
    assert state.stop_reason is StopReason.COMPLETION_UNVERIFIED
    assert state.failure_cause is RunFailureCause.MODEL_GAVE_UP
    assert state.failure_detail == GAVE_UP


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: _claude("I think the Model gave up: no.")[0], id="claude-prefix-not-first"),
        pytest.param(lambda: _claude("I cannot do this task.")[0], id="claude-other-words"),
        pytest.param(lambda: _claude(GAVE_UP, stop_reason="max_tokens")[0], id="claude-cut-off"),
        pytest.param(lambda: _openai("I think the Model gave up: no.")[0], id="openai-prefix-not-first"),
        pytest.param(lambda: _openai("I cannot do this task.")[0], id="openai-other-words"),
        pytest.param(lambda: _openai(GAVE_UP, status="incomplete")[0], id="openai-cut-off"),
    ],
)
async def test_only_a_finished_reply_that_opens_with_the_words_is_a_give_up(tmp_path: Path, monkeypatch, make) -> None:
    monkeypatch.setenv("OPERON_GIVE_UP_LINE", "on")
    assert get_settings().give_up_line is True
    state = await _run_one_step(tmp_path, make())
    assert state.status is RunStatus.RUNNING and state.failure_cause is None
