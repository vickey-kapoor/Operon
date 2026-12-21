"""KAN-388: the running-plan note reaches the GPT native and Claude backends, and is byte-for-byte absent when off."""

from __future__ import annotations

from pathlib import Path

import pytest

from operon.agent.running_plan import parse_plan_block, plan_prompt_note

from .. import test_browser_claude_computer_use as claude_tests
from .test_task_suffix import _openai_prompt

PLAN = parse_plan_block("PLAN:\n[x] a\n[>] b\n[ ] c")

async def test_the_gpt_native_prompt_has_the_note_only_with_the_flag_on(monkeypatch: pytest.MonkeyPatch, frame) -> None:
    monkeypatch.delenv("OPERON_RUNNING_PLAN", raising=False)
    off = await _openai_prompt(frame)
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    on = await _openai_prompt(frame)
    assert plan_prompt_note() not in off and on.count(plan_prompt_note()) == 1
    assert on.replace(plan_prompt_note(), "") == off

@pytest.mark.parametrize("flag", ["on", "off"])
async def test_claude_later_turns_carry_the_saved_plan_only_with_the_flag_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: str
) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    client = claude_tests.ScriptedClient(
        [
            claude_tests._reply(claude_tests._call("left_click", "t1", coordinate=[10, 10])),
            claude_tests._reply(claude_tests._call("screenshot", "t2")),
        ]
    )
    backend = claude_tests._backend(client)
    first = claude_tests._state()
    await backend.perceive(claude_tests._frame(tmp_path, "a.png"), first)
    second = claude_tests._state((claude_tests.ActionType.CLICK, True))
    second.running_plan = PLAN
    await backend.perceive(claude_tests._frame(tmp_path, "b.png"), second)
    later = str(client.requests[1][-1]["content"])
    assert ("[>] b" in later) is (flag == "on")


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_gpt_native_later_turns_carry_the_saved_plan_only_with_the_flag_on(
    monkeypatch: pytest.MonkeyPatch, frame, flag: str
) -> None:
    from . import test_openai_native as openai_tests
    from .conftest import sample, state

    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    client = openai_tests.ScriptedResponses([sample("openai_computer_call"), sample("openai_computer_call")])
    backend = openai_tests._backend(client)
    st = state()
    await openai_tests._step(backend, frame, st, "s1")
    st.running_plan = PLAN
    await openai_tests._step(backend, frame, st, "s2")
    later = str(client.requests[1]["input_items"])
    assert ("[>] b" in later) is (flag == "on")
