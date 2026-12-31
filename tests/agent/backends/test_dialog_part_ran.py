"""KAN-472: only a page dialog's pause says the stopped action ran in part; a safety gate's says it did not run."""

from __future__ import annotations

from pathlib import Path

import pytest

from operon.agent.backends.base import BackendCompatibilityError
from operon.agent.policy.thin import ThinPolicy
from operon.clients.anthropic import AnthropicClientError
from tests.agent.backends import test_browser_claude_computer_use as claude
from tests.agent.backends import test_browser_computer_use_sync as gemini
from tests.agent.backends.model_adapter import test_backend as adapter
from tests.agent.backends.model_adapter import test_openai_native as gpt
from tests.fixtures.part_done import record_line

REASON = "the page's confirm dialog was cancelled"


def _frames(tmp_path: Path):
    """The ``frame`` factory the model adapters' ``_step`` helpers take."""
    return lambda name, size=(1920, 1080): claude._frame(tmp_path, f"{name}.png", size)


class _Claude:
    def __init__(self, tmp_path: Path) -> None:
        turns = [
            claude._reply(claude._call("key", f"t{i}", text="Return"), claude._call("key", f"u{i}", text="Tab"))
            for i in range(3)
        ]
        self.client = claude.ScriptedClient(turns)
        self.backend, self.frame, self.state = claude._backend(self.client), claude._frame(tmp_path), claude._state()

    async def step(self) -> None:
        await self.backend.perceive(self.frame, self.state)

    def told(self) -> str:
        results = [b for b in self.client.requests[-1][-1]["content"] if b["type"] == "tool_result"]
        return results[0]["content"]


class _Gpt:
    def __init__(self, tmp_path: Path) -> None:
        clicks = [{"type": "click", "x": 10, "y": 10}, {"type": "click", "x": 20, "y": 20}]
        self.client = gpt.ScriptedResponses(
            [gpt._response(f"r{i}", gpt._computer(f"c{i}", *clicks)) for i in range(3)]
        )
        self.backend, self.frame, self.state = gpt._backend(self.client), _frames(tmp_path), gpt.state()

    async def step(self) -> None:
        await gpt._step(self.backend, self.frame, self.state, f"s{len(self.client.requests)}")

    def told(self) -> str:
        return self.client.requests[-1]["input_items"][-1]["content"][0]["text"]


class _Adapter:
    def __init__(self, tmp_path: Path) -> None:
        self.client = adapter.ScriptedChat([adapter._three_clicks() for _ in range(3)])
        self.backend, self.frame, self.state = adapter._backend(self.client), _frames(tmp_path), adapter.state()

    async def step(self) -> None:
        await adapter._step(self.backend, self.frame, self.state, f"s{len(self.client.requests)}")

    def told(self) -> str:
        said = [m["content"] for m in self.client.requests[-1]["messages"] if m["role"] == "tool"]
        return [text for text in said if text != "See above."][-1]  # one outcome per turn, latest last


class _GeminiSetAside:
    """Gemini with the calls already set aside: the reason is said at once, nothing is held for a replay."""

    def __init__(self, tmp_path: Path) -> None:
        self.client = gemini.ScriptedClient([gemini._two_click_reply() for _ in range(3)])
        self.backend, self.frame, self.state = gemini._backend(self.client), gemini._frame(tmp_path, "a.png"), gemini._state()

    async def step(self) -> None:
        await gemini._step(self.backend, self.frame, self.state)
        self.backend._conversations["run-1"].last_calls = []

    def told(self) -> str:
        return gemini._last_answer(self.client)["parts"][0]["function_response"]["response"]["error"]


BACKENDS = pytest.mark.parametrize("make", [_Claude, _Gpt, _Adapter, _GeminiSetAside],
                                   ids=["claude", "gpt", "adapter", "gemini"])


@BACKENDS
async def test_a_safety_gate_pause_still_says_not_executed(tmp_path: Path, make) -> None:
    run = make(tmp_path)
    await run.step()
    ThinPolicy(run.backend).note_not_executed("run-1", "trust gate: purchase")
    await run.step()

    assert "Not executed:" in run.told() and "ran at least in part" not in run.told()


@BACKENDS
async def test_a_dialog_pause_says_partly_executed_through_the_policy(tmp_path: Path, make) -> None:
    run = make(tmp_path)
    await run.step()
    ThinPolicy(run.backend).note_not_executed("run-1", REASON, part_ran=True)
    await run.step()

    assert "Partly executed: the action that opened the page's dialog" in run.told()
    assert REASON in run.told() and "Not executed:" not in run.told()


@pytest.mark.parametrize("answered", [True, False], ids=["next-turn", "before-the-answer"])
@BACKENDS
async def test_a_dialog_flag_does_not_leak_into_a_later_gate_pause(tmp_path: Path, make, answered: bool) -> None:
    run = make(tmp_path)
    await run.step()
    run.backend.note_not_executed("run-1", REASON, part_ran=True)
    if answered:
        await run.step()
    run.backend.note_not_executed("run-1", "trust gate: purchase")
    await run.step()

    assert "Not executed:" in run.told() and "ran at least in part" not in run.told()


async def test_claude_keeps_the_dialog_flag_when_the_request_fails(tmp_path: Path) -> None:
    client = claude.ScriptedClient([
        claude._reply(claude._call("key", "t1", text="Return")),
        AnthropicClientError("Anthropic HTTP error 529: overloaded"),
        claude._reply(claude._call("screenshot", "t2")),
    ])
    backend = claude._backend(client)
    await backend.perceive(claude._frame(tmp_path, "a.png"), claude._state())
    backend.note_not_executed("run-1", REASON, part_ran=True)

    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(claude._frame(tmp_path, "b.png"), claude._state())
    await backend.perceive(claude._frame(tmp_path, "c.png"), claude._state())  # the retry

    [result] = [b for b in client.requests[2][-1]["content"] if b["type"] == "tool_result"]
    assert result["is_error"] and "ran at least in part" in result["content"]


@pytest.mark.parametrize("ran", [0, 2])
def test_what_ran_is_said_before_a_condensed_result_is_cut(ran: int) -> None:
    from operon.agent.short_context import dialog_stop_text

    line = record_line(dialog_stop_text(ran, "a long reason " * 30))

    assert "ran at least in part" in line
    assert ("the first 2 action(s) of your reply DID run" in line) is bool(ran)


UNTYPED = "ran only its click: no text was typed"


@BACKENDS
async def test_a_dialog_before_typing_says_only_the_click_ran(tmp_path: Path, make) -> None:
    run = make(tmp_path)
    await run.step()
    ThinPolicy(run.backend).note_not_executed("run-1", REASON, part_ran=True, untyped=True)
    await run.step()

    assert UNTYPED in run.told()
    assert "ran at least in part" not in run.told() and "may already be there" not in run.told()


@BACKENDS
async def test_the_untyped_flag_does_not_leak_into_a_later_dialog(tmp_path: Path, make) -> None:
    run = make(tmp_path)
    await run.step()
    run.backend.note_not_executed("run-1", REASON, part_ran=True, untyped=True)
    await run.step()
    run.backend.note_not_executed("run-1", REASON, part_ran=True)
    await run.step()

    assert "ran at least in part" in run.told() and UNTYPED not in run.told()


@pytest.mark.parametrize("ran", [0, 2])
def test_no_text_typed_is_said_before_a_condensed_result_is_cut(ran: int) -> None:
    from operon.agent.short_context import dialog_stop_text

    assert UNTYPED in record_line(dialog_stop_text(ran, "a long reason " * 30, untyped=True))
