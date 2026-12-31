"""KAN-671: ``OPERON_EXACT_TASK`` adds one line to the instructions every backend really sends; off changes nothing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from operon.agent.exact_task import exact_task_text
from operon.agent.task_suffix import task_suffix
from operon.clients.anthropic_computer_use import NAVIGATE_TOOL
from operon.core.paths import prompts_dir
from operon.core.settings import get_settings

from .backends import test_browser_claude_computer_use as claude_tests
from .backends.model_adapter import test_openai_native as openai_tests
from .backends.model_adapter.conftest import (
    ScriptedChat,
    chat_reply,
    frame,  # noqa: F401 - a fixture
    sample,
    state,
)
from .backends.word_only_clients import claude_text_reply
from .test_prompt_fingerprint import _all_backends, _claude, _run_fingerprint

LINE = (
    "Do exactly what the task asks, and nothing more. Change the file or setting it names, in place, unless it asks "
    "for a copy or a new file. Do not add titles, notes, totals, styling or other extras. If you leave out or cannot "
    "do any part, say so in your last sentence."
)
NAMES = sorted(_all_backends())


class _Gemini:
    """Keeps every request as sent; answers with a click, as a run that goes on does."""

    function_declarations: list = []

    def __init__(self) -> None:
        self.requests: list[str] = []

    async def generate_turn(self, *, contents: list) -> dict:
        self.requests.append(json.dumps(contents))
        call = {"name": "click_at", "args": {"x": 1, "y": 1}}
        return {
            "perception": {"summary": "s", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
            "action": {"action_type": "click", "x": 1, "y": 1},
            "rationale": "click",
            "confidence": 0.9,
            "active_subgoal": "click",
            "function_call": call,
            "function_calls": [call],
            "model_content": {"parts": [{"function_call": call}]},
        }

    def build_function_response_content(self, **kwargs: object) -> dict:
        return {"role": "user", "parts": [{"function_response": {"name": "click_at", "response": {}}}, {"text": "screen"}]}


async def _sent(name: str, make_frame) -> list[str]:
    """Two turns of one run: each request whole (system or instructions, and messages) as JSON text."""
    backend = _all_backends()[name]
    if name.startswith("gemini"):
        client = backend.client = _Gemini()
        requests = client.requests
    elif name.startswith("claude"):
        client = backend.client = claude_tests.ScriptedClient([claude_text_reply("Which account?")])
        client.custom_tools = (NAVIGATE_TOOL,)
        seen: list[str] = []
        real = client.generate_turn

        async def generate_turn(*, system: str, messages: list) -> dict:
            seen.append(json.dumps([system, messages], default=str))
            return await real(system=system, messages=messages)

        client.generate_turn = generate_turn
        requests = seen
    elif name.startswith("openai_native"):
        client = backend.client = openai_tests.ScriptedResponses([sample("openai_computer_call")])
        requests = client.requests
    else:
        reply = sample("qwen3_vl_click") if name.startswith("neutral") else chat_reply(content="Thought: x\nAction: wait()")
        client = backend.client = ScriptedChat([reply])
        requests = client.requests
    run = state()
    for turn in (1, 2):
        run.step_count = turn
        await backend.choose_action(run, await backend.perceive(make_frame(f"s{turn}"), run))
    return [r if isinstance(r, str) else json.dumps(r, default=str) for r in requests]


def _plain(text: str) -> str:
    # Each turn's screenshot lives in its own folder; the path is not part of the instructions.
    return text.replace("\\\\", "/")


@pytest.mark.parametrize("name", NAMES)
async def test_every_backend_sends_the_line_once_when_on_and_nothing_else_changes(
    name: str, monkeypatch: pytest.MonkeyPatch, frame  # noqa: F811
) -> None:
    monkeypatch.delenv("OPERON_EXACT_TASK", raising=False)
    unset = await _sent(name, frame)
    monkeypatch.setenv("OPERON_EXACT_TASK", "off")
    off = await _sent(name, frame)
    monkeypatch.setenv("OPERON_EXACT_TASK", "on")
    on = await _sent(name, frame)

    added = json.dumps(exact_task_text())[1:-1]
    assert [_plain(r) for r in unset] == [_plain(r) for r in off]
    assert LINE not in "".join(off)
    assert len(on) == len(off) == 2
    assert on[0].count(LINE) == 1 and on[1].count(LINE) <= 1
    assert [_plain(r.replace(added, "")) for r in on] == [_plain(r) for r in off]


def test_the_wording_and_order_with_the_done_proof(monkeypatch: pytest.MonkeyPatch) -> None:
    assert exact_task_text() == "\n\n" + LINE
    for name in ("osworld", "gmail", "thunderbird", "chrome", "libreoffice", "gimp", "benchmark", "windows", "linux"):
        assert name not in LINE.lower()
    monkeypatch.setenv("OPERON_DONE_PROOF", "on")
    proof = task_suffix(get_settings())
    monkeypatch.setenv("OPERON_EXACT_TASK", "on")
    assert task_suffix(get_settings()) == proof + exact_task_text()
    assert task_suffix(get_settings()).count(LINE) == 1


async def test_a_run_records_the_switch_and_its_fingerprint_changes(tmp_path: Path, monkeypatch) -> None:
    template = prompts_dir() / "browser_claude_computer_use_prompt.txt"
    monkeypatch.setenv("OPERON_EXACT_TASK", "off")
    off = await _run_fingerprint(tmp_path / "a", _claude(template))
    monkeypatch.setenv("OPERON_EXACT_TASK", "on")
    on = await _run_fingerprint(tmp_path / "b", _claude(template))

    assert off != on
    for folder, value in (("a", False), ("b", True)):
        (path,) = (tmp_path / folder).rglob("settings.json")
        assert json.loads(path.read_text(encoding="utf-8"))["OPERON_EXACT_TASK"] is value
