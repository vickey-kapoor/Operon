"""KAN-368: every backend builds the tail of its first prompt through ``task_suffix``.

Each test renders the backend's first prompt with the flag on and off. On, the suffix is in it once; off, the
prompt is byte for byte what it was (the on prompt with the suffix cut out equals the off prompt). A backend
that goes back to its own concatenation, or skips the shared builder, fails by name.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import operon
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.task_suffix import task_suffix
from operon.core.settings import get_settings

from .. import test_browser_claude_computer_use as claude_tests
from . import test_backend as adapter_tests
from . import test_openai_native as openai_tests
from .conftest import ScriptedChat, chat_reply, sample, state

MARKER = "step number"


def _flag(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("OPERON_DONE_PROOF", value)


def _check(off: str, on: str, suffix: str) -> None:
    assert MARKER in suffix and MARKER not in off
    assert on.count(suffix) == 1
    assert on.replace(suffix, "") == off  # off is the on prompt without the shared tail, byte for byte


def test_the_suffix_is_empty_when_the_flag_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    _flag(monkeypatch, "off")
    assert task_suffix(get_settings()) == "" == task_suffix(get_settings(), proof_steps_field=True)
    _flag(monkeypatch, "on")
    assert MARKER in task_suffix(get_settings())
    assert "proof_steps" in task_suffix(get_settings(), proof_steps_field=True)
    assert "proof_steps" not in task_suffix(get_settings())


async def _claude_prompt(tmp_path: Path) -> str:
    client = claude_tests.ScriptedClient([claude_tests._reply(claude_tests._call("left_click", "t1", coordinate=[1, 1]))])
    backend = claude_tests._backend(client)
    st = claude_tests._state()
    await backend.choose_action(st, await backend.perceive(claude_tests._frame(tmp_path), st))
    return client.requests[0][0]["content"][0]["text"]


def _gemini_prompt() -> str:
    backend = BrowserComputerUseBackend.__new__(BrowserComputerUseBackend)
    backend._prompt_template = (Path(operon.__file__).parent / "prompts" / "browser_computer_use_prompt.txt").read_text(
        encoding="utf-8"
    )
    backend._skill_text = ""
    st = SimpleNamespace(intent="Submit", current_subgoal=None, step_count=1, observation_history=[], retry_counts={})
    return backend._render_prompt(st, None)


async def _adapter_prompt(frame) -> tuple[str, bool]:
    client = ScriptedChat([sample("qwen3_vl_click")])
    backend = adapter_tests._backend(client)
    await adapter_tests._step(backend, frame, state(), "s1")
    return client.requests[0]["messages"][1]["content"], backend.format.done_has_proof_steps


async def _openai_prompt(frame) -> str:
    client = openai_tests.ScriptedResponses([sample("openai_computer_call")])
    await openai_tests._step(openai_tests._backend(client), frame, state(), "s1")
    return client.requests[0]["input_items"][0]["content"][0]["text"]


async def test_claude_first_prompt_uses_the_shared_suffix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _flag(monkeypatch, "off")
    off = await _claude_prompt(tmp_path)
    _flag(monkeypatch, "on")
    _check(off, await _claude_prompt(tmp_path), task_suffix(get_settings()))


def test_gemini_first_prompt_uses_the_shared_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    _flag(monkeypatch, "off")
    off = _gemini_prompt()
    _flag(monkeypatch, "on")
    _check(off, _gemini_prompt(), task_suffix(get_settings()))


async def test_model_adapter_first_prompt_uses_the_shared_suffix(monkeypatch: pytest.MonkeyPatch, frame) -> None:
    _flag(monkeypatch, "off")
    off, _ = await _adapter_prompt(frame)
    _flag(monkeypatch, "on")
    on, has_field = await _adapter_prompt(frame)
    assert has_field  # the neutral tool format has the typed field, so its suffix also asks for it
    _check(off, on, task_suffix(get_settings(), proof_steps_field=True))


async def test_openai_native_first_prompt_uses_the_shared_suffix(monkeypatch: pytest.MonkeyPatch, frame) -> None:
    _flag(monkeypatch, "off")
    off = await _openai_prompt(frame)
    _flag(monkeypatch, "on")
    _check(off, await _openai_prompt(frame), task_suffix(get_settings()))


async def test_a_text_format_without_the_field_does_not_ask_for_it(monkeypatch: pytest.MonkeyPatch, frame) -> None:
    """ui_tars and opencua end with their own text ``done``: no typed field, so the suffix does not mention it."""
    _flag(monkeypatch, "on")
    ui_tars = adapter_tests.ModelProfile(
        name="ui-tars", adapter="openai_compat", model="m", coords="relative_1000", parser="ui_tars"
    )
    client = ScriptedChat([chat_reply(content="Thought: x\nAction: wait()")])
    backend = adapter_tests._backend(client, profile=ui_tars)
    assert not backend.format.done_has_proof_steps
    await adapter_tests._step(backend, frame, state(), "s1")
    sent = str(client.requests[0]["messages"])
    assert MARKER in sent and "proof_steps" not in sent
