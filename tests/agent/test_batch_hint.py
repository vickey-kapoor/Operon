"""KAN-85 (a): OPERON_BATCH_HINT adds one line to the Gemini and Claude instructions, and only when on."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.backends.desktop_claude_computer_use import (
    DesktopClaudeComputerUseBackend,
)
from operon.agent.backends.desktop_computer_use import DesktopComputerUseBackend
from operon.agent.batch_hint import batch_instruction
from operon.core.paths import prompts_dir
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.state import AgentState

HINT = "send them together in one reply"


class _GeminiClient:
    environment = "ENVIRONMENT_DESKTOP"
    function_declarations = [{"name": "launch_app"}]


class _ClaudeClient:
    def __init__(self) -> None:
        self.systems: list[str] = []

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        self.systems.append(system)
        return {"content": [{"type": "text", "text": "Done."}], "stop_reason": "end_turn", "usage": {}}

    def latest_usage(self):
        return None


def _state() -> AgentState:
    return AgentState(run_id="run-1", intent="x", status=RunStatus.RUNNING)


def _gemini_backends():
    browser = BrowserComputerUseBackend(client=object(), prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")
    desktop = DesktopComputerUseBackend(client=_GeminiClient(), prompt_path=prompts_dir() / "desktop_computer_use_prompt.txt")
    return [browser, desktop]


def test_instruction_is_empty_when_the_flag_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPERON_BATCH_HINT", raising=False)
    assert batch_instruction() == ""
    monkeypatch.setenv("OPERON_BATCH_HINT", "on")
    assert HINT in batch_instruction()


@pytest.mark.parametrize("index", [0, 1])
def test_gemini_prompt_is_unchanged_off_and_gains_the_line_on(monkeypatch: pytest.MonkeyPatch, index: int) -> None:
    backend = _gemini_backends()[index]
    monkeypatch.delenv("OPERON_BATCH_HINT", raising=False)
    off = backend._render_prompt(_state())
    assert HINT not in off
    monkeypatch.setenv("OPERON_BATCH_HINT", "on")
    on = backend._render_prompt(_state())
    assert on == off + batch_instruction()
    assert on.count(HINT) == 1


@pytest.mark.parametrize("backend_class", [BrowserClaudeComputerUseBackend, DesktopClaudeComputerUseBackend])
@pytest.mark.parametrize("flag", ["off", "on"])
async def test_claude_system_prompt_gets_the_line_only_when_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backend_class, flag: str
) -> None:
    monkeypatch.setenv("OPERON_BATCH_HINT", flag)
    client = _ClaudeClient()
    backend = backend_class(client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt")
    path = tmp_path / "f.png"
    Image.new("RGB", (100, 100), "white").save(path)
    await backend.perceive(CaptureFrame(artifact_path=str(path), width=100, height=100), _state())
    (system,) = client.systems
    assert system.startswith(backend.system_prompt)
    if flag == "on":
        assert system == backend.system_prompt + batch_instruction()
        assert HINT in system
    else:
        assert system == backend.system_prompt
