"""KAN-578: every run's settings.json holds a fingerprint of the instruction texts the model gets."""

from __future__ import annotations

import ast
import importlib
import json
import re
from pathlib import Path

import pytest

from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.backends.desktop_claude_computer_use import (
    DesktopClaudeComputerUseBackend,
)
from operon.agent.backends.desktop_computer_use import DesktopComputerUseBackend
from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
from operon.agent.backends.model_adapter.openai_native import OpenAIComputerUseBackend
from operon.agent.backends.model_adapter.registry import load_registry
from operon.agent.prompt_version import helper_texts, prompt_fingerprint
from operon.clients.anthropic_computer_use import NAVIGATE_TOOL
from operon.core.paths import prompts_dir
from operon.models.common import RunTaskRequest

from .backends.word_only_clients import (
    ClaudeClient,
    GeminiClient,
    ResponsesClient,
    claude_text_reply,
)
from .test_words_only_stop import _loop_with_backend

AGENT_DIR = Path(__file__).resolve().parents[2] / "src" / "operon" / "agent"
TEMPLATE = "browser_claude_computer_use_prompt.txt"


def _claude(prompt_path: Path, cls: type = BrowserClaudeComputerUseBackend):
    client = ClaudeClient(claude_text_reply("Which account?"))
    client.custom_tools = (NAVIGATE_TOOL,)
    return cls(client=client, prompt_path=prompt_path)


async def _run_fingerprint(tmp_path: Path, backend, intent: str = "Open the Products page") -> str | None:
    loop, store = _loop_with_backend(tmp_path, backend)
    run = await loop.start_run(RunTaskRequest(intent=intent, max_steps=5))
    path = store.root_dir / run.run_id / "settings.json"
    return json.loads(path.read_text(encoding="utf-8"))["prompt_fingerprint"]


async def test_one_changed_template_line_changes_the_runs_fingerprint(tmp_path: Path) -> None:
    template = tmp_path / TEMPLATE
    original = (prompts_dir() / TEMPLATE).read_text(encoding="utf-8")
    template.write_text(original, encoding="utf-8")
    before = await _run_fingerprint(tmp_path / "a", _claude(template))
    other_task = await _run_fingerprint(tmp_path / "b", _claude(template), intent="Close every window")
    lines = original.splitlines(keepends=True)
    lines[0] = "Be careful. " + lines[0]
    template.write_text("".join(lines), encoding="utf-8")
    after = await _run_fingerprint(tmp_path / "c", _claude(template))

    assert before is not None and re.fullmatch(r"[0-9a-f]{16}", before)
    assert other_task == before  # the task is not part of the prompt version
    assert after != before


async def test_a_changed_hardcoded_instruction_changes_the_fingerprint(tmp_path: Path, monkeypatch) -> None:
    before = await _run_fingerprint(tmp_path / "a", _claude(prompts_dir() / TEMPLATE))
    monkeypatch.setattr(BrowserClaudeComputerUseBackend, "system_prompt", "You drive a browser. Be brief.")
    after = await _run_fingerprint(tmp_path / "b", _claude(prompts_dir() / TEMPLATE))

    assert before != after


async def test_a_backend_with_no_text_saves_null(tmp_path: Path) -> None:
    from unittest.mock import Mock

    assert await _run_fingerprint(tmp_path, Mock()) is None


async def test_a_failure_to_build_the_texts_does_not_stop_the_run(tmp_path: Path, monkeypatch) -> None:
    backend = _claude(prompts_dir() / TEMPLATE)

    def broken() -> dict[str, str]:
        raise OSError("gone")

    monkeypatch.setattr(backend, "prompt_texts", broken)
    loop, store = _loop_with_backend(tmp_path, backend)
    run = await loop.start_run(RunTaskRequest(intent="Open the Products page", max_steps=5))

    state = await store.get_run(run.run_id)
    assert state is not None and state.recovered_errors["prompt_fingerprint"] == 1


def _profile_backend(name: str, environment: str):
    profiles = load_registry()
    profile = next(p for p in profiles.values() if (p.parser == name or p.adapter == name))
    path = prompts_dir() / "model_adapter_task_prompt.txt"
    if name == "openai_native":
        return OpenAIComputerUseBackend(
            profile=profile, client=ResponsesClient({}), environment=environment, task_prompt_path=path
        )
    return ModelAdapterBackend(profile=profile, client=object(), environment=environment, task_prompt_path=path)


def _all_backends() -> dict[str, object]:
    gemini = GeminiClient({})
    gemini.function_declarations = []
    desktop_gemini = GeminiClient({})
    desktop_gemini.function_declarations = [{"name": "launch_app"}]
    backends: dict[str, object] = {
        "gemini-browser": BrowserComputerUseBackend(
            client=gemini, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt"
        ),
        "gemini-desktop": DesktopComputerUseBackend(
            client=desktop_gemini, prompt_path=prompts_dir() / "desktop_computer_use_prompt.txt"
        ),
        "claude-browser": _claude(prompts_dir() / TEMPLATE),
        "claude-desktop": _claude(
            prompts_dir() / "desktop_claude_computer_use_prompt.txt", DesktopClaudeComputerUseBackend
        ),
    }
    for name in ("neutral_tools", "ui_tars", "opencua", "openai_native"):
        for environment in ("browser", "desktop"):
            backends[f"{name}-{environment}"] = _profile_backend(name, environment)
    return backends


@pytest.mark.parametrize("name", sorted(_all_backends()))
def test_every_backend_reports_its_text(name: str) -> None:
    backend = _all_backends()[name]
    texts = backend.prompt_texts()

    assert texts and all(isinstance(value, str) for value in texts.values())
    assert prompt_fingerprint(backend) == prompt_fingerprint(backend)


def test_every_prompt_constant_is_part_of_the_fingerprint() -> None:
    """A new ``*_PROMPT`` in the agent must join ``helper_texts`` or a backend's ``prompt_texts``."""
    covered = "\n".join(
        [*helper_texts().values()]
        + [text for backend in _all_backends().values() for text in backend.prompt_texts().values()]
    )
    missing = []
    for path in sorted(AGENT_DIR.rglob("*.py")):
        module = ".".join(path.relative_to(AGENT_DIR.parents[1]).with_suffix("").parts)
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
            for target in targets:
                if isinstance(target, ast.Name) and target.id.endswith("_PROMPT"):
                    value = getattr(importlib.import_module(module), target.id)
                    if isinstance(value, str) and value.split("{")[0][:60] not in covered:
                        missing.append(f"{module}.{target.id}")

    assert not missing
