"""KAN-578: every run's settings.json holds a fingerprint of the instruction texts the model gets."""

from __future__ import annotations

import ast
import importlib
import json
import re
from pathlib import Path

import pytest

from operon.agent import (
    done_check,
    done_proof,
    follow_up,
    intent_check,
    lessons,
    loop_flag,
    running_plan,
    short_context,
    subtask_planner,
    task_files,
)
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
from operon.agent.perception import unchanged_note
from operon.agent.prompt_version import helper_texts, prompt_fingerprint
from operon.clients.anthropic_computer_use import NAVIGATE_TOOL
from operon.core import vault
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


async def _run_fingerprint(
    tmp_path: Path, backend, intent: str = "Open the Products page", review_plan: bool = False
) -> str | None:
    loop, store = _loop_with_backend(tmp_path, backend)
    loop.subtask_planner_client = object()  # only read with OPERON_SUBTASK_PLANNER on; never called at start
    run = await loop.start_run(RunTaskRequest(intent=intent, max_steps=5, review_plan=review_plan))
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


async def test_a_review_plan_run_hashes_the_plan_note_it_will_be_sent(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    plain = await _run_fingerprint(tmp_path / "a", _claude(prompts_dir() / TEMPLATE))
    reviewed = await _run_fingerprint(tmp_path / "b", _claude(prompts_dir() / TEMPLATE), review_plan=True)
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    flag_on = await _run_fingerprint(tmp_path / "c", _claude(prompts_dir() / TEMPLATE))

    assert reviewed == flag_on != plain


async def test_under_the_subtask_planner_the_plan_note_is_not_hashed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_SUBTASK_PLANNER", "on")
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    off = await _run_fingerprint(tmp_path / "a", _claude(prompts_dir() / TEMPLATE))
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    on = await _run_fingerprint(tmp_path / "b", _claude(prompts_dir() / TEMPLATE))

    assert off is not None and on == off


@pytest.mark.parametrize(
    "owner, name",
    [
        (subtask_planner, "_FINISH"),
        (subtask_planner, "_GIVE_UP"),
        (subtask_planner, "_FILES_LINE"),
        (subtask_planner, "subtask_note"),
        (subtask_planner, "done_note"),
        (subtask_planner, "impossible_note"),
        (subtask_planner, "solo_note"),
        (task_files, "task_files_note"),
        (task_files, "given_line"),
        (follow_up, "earlier_task_note"),
        (follow_up, "earlier_requests_line"),
        (running_plan, "plan_reminder"),
        (vault, "secrets_hint"),
        (loop_flag, "loop_note"),
        (unchanged_note, "NOTE"),
        (done_check, "rejection_note"),
        (done_proof, "unproven_note"),
        (done_proof, "steps_hint"),
        (short_context, "NOTES_HEADING"),
        (short_context, "kept_advice"),
        (short_context, "render_summary"),
        (intent_check, "_later_block"),
        (lessons, "LESSON_PROMPT"),
        (lessons, "LESSONS_PREFACE"),
    ],
    ids=lambda value: value if isinstance(value, str) else value.__name__.rsplit(".", 1)[-1],
)
def test_changed_wording_changes_the_fingerprint(monkeypatch, owner, name: str) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    backend = _claude(prompts_dir() / TEMPLATE)
    before = prompt_fingerprint(backend)
    old = getattr(owner, name)
    monkeypatch.setattr(owner, name, "Reworded." if isinstance(old, str) else lambda *a, **k: "Reworded.")

    assert prompt_fingerprint(backend) != before


@pytest.mark.parametrize("name", ["gemini-browser", "claude-browser", "neutral_tools-browser", "openai_native-browser"])
def test_every_backend_hashes_its_heading_over_the_notes(name: str) -> None:
    texts = _all_backends()[name].prompt_texts()

    assert any(text in texts["hints_heading"] for text in ("Advisory hints:\n", "Notes from Operon for this step:\n"))


@pytest.mark.parametrize("name", ["neutral_tools-browser", "openai_native-browser"])
async def test_the_notes_are_headed_as_before(name: str) -> None:
    backend = _all_backends()[name]
    backend.add_advisory_hints(["Try the menu."], run_id="run")
    notes = backend._note if name.startswith("neutral") else backend._notes

    assert (await notes("run"))[0] == "Advisory hints:\n- Try the menu."
