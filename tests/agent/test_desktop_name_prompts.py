"""KAN-611: the model is told which desktop it drives. OSWorld is Ubuntu GNOME, not XFCE."""

from __future__ import annotations

import json

import pytest

from operon.agent.app_catalog import launch_targets
from operon.agent.backends.model_adapter.formats.base import PromptContext
from operon.agent.backends.model_adapter.registry import load_registry, resolve_profile
from operon.api.runtime.services import (
    _claude_prompt_name,
    build_desktop_services,
    build_model_backend,
    desktop_prompt_name,
)
from operon.core.paths import prompts_dir


def _configure(monkeypatch, environment: str, platform: str | None) -> None:
    monkeypatch.setenv("OPERON_ENVIRONMENT", environment)
    if platform is None:
        monkeypatch.delenv("OPERON_DESKTOP_PLATFORM", raising=False)
    else:
        monkeypatch.setenv("OPERON_DESKTOP_PLATFORM", platform)


def _rules(platform: str, menu: str) -> str:
    return (
        f"You are driving a {platform} desktop. Each screenshot shows the whole screen. Open an app with the "
        f"launch_app action instead of the {menu}. Apps you can launch: {', '.join(sorted(launch_targets()))}."
    )


# The OSWorld machine is GNOME whatever the host's desktop platform says.
@pytest.mark.parametrize("platform", [None, "linux"])
def test_every_prompt_path_names_gnome_on_osworld(monkeypatch, platform) -> None:
    _configure(monkeypatch, "osworld", platform)
    texts = {
        "gemini": (prompts_dir() / desktop_prompt_name()).read_text(encoding="utf-8"),
        "claude": (prompts_dir() / _claude_prompt_name("desktop")).read_text(encoding="utf-8"),
        "rules": PromptContext.environment_rules("desktop"),
    }
    for path, text in texts.items():
        for wrong in ("XFCE", "Applications menu", "panel", "Windows"):
            assert wrong not in text, f"{path} says {wrong!r}"
        assert "GNOME" in text, path
    for path in ("gemini", "claude"):
        assert "{intent}" in texts[path] and "{advisory_hints}" in texts[path]
        assert "Activities, the dock or desktop icons" in texts[path]
        assert "the top bar and the dock" in texts[path]
    assert texts["rules"] == _rules("Linux (Ubuntu GNOME)", "Activities overview or dock")


@pytest.mark.parametrize(
    ("platform", "gemini", "claude", "name", "menu"),
    [
        (
            "linux",
            "desktop_computer_use_prompt_linux.txt",
            "desktop_claude_computer_use_prompt_linux.txt",
            "Linux (XFCE)",
            "Applications menu or panel",
        ),
        (None, "desktop_computer_use_prompt.txt", "desktop_claude_computer_use_prompt.txt", "Windows", "Start menu"),
    ],
)
def test_other_desktops_keep_their_wording(monkeypatch, platform, gemini, claude, name, menu) -> None:
    _configure(monkeypatch, "live", platform)
    assert desktop_prompt_name() == gemini
    assert _claude_prompt_name("desktop") == claude
    assert _claude_prompt_name("browser") == "browser_claude_computer_use_prompt.txt"
    assert PromptContext.environment_rules("desktop") == _rules(name, menu)


def _sent_to_the_models(monkeypatch) -> dict[str, str]:
    """The launch_app description and system prompt in what each built desktop backend sends."""
    for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "fake-test-key")
    monkeypatch.delenv("OPERON_DESKTOP_BACKEND", raising=False)

    gemini = build_desktop_services().policy_delegate
    declarations = gemini.client._build_payload(contents=[])["tools"][1]["functionDeclarations"]
    claude = build_model_backend("desktop", profile=resolve_profile("claude-opus-5-5"))
    payload = claude.client.build_payload(system=claude._instructions(), messages=[])
    openai = build_model_backend("desktop", profile=resolve_profile(_openai_profile()))
    openai_tools = json.loads(openai.prompt_texts()["tools"])

    def launch(tools) -> str:
        return next(tool["description"] for tool in tools if tool.get("name") == "launch_app")

    return {
        "gemini": launch(declarations),
        "claude": launch(payload["tools"]),
        "openai": launch(openai_tools),
        "claude_system": payload["system"][0]["text"],
    }


def _openai_profile() -> str:
    return next(name for name, profile in load_registry().items() if profile.adapter == "openai_native")


def _claude_system(platform: str) -> str:
    return f"You are a desktop automation agent on {platform}. You see the whole screen through screenshots"


@pytest.mark.parametrize("platform", [None, "linux"])
def test_the_built_backends_send_gnome_wording_on_osworld(monkeypatch, platform) -> None:
    _configure(monkeypatch, "osworld", platform)
    sent = _sent_to_the_models(monkeypatch)
    for path in ("gemini", "claude", "openai"):
        assert "clicking Activities, the dock or desktop icons" in sent[path], path
        assert "Start menu" not in sent[path] and "panel" not in sent[path], path
    assert sent["claude_system"].startswith(_claude_system("Linux (Ubuntu GNOME)"))


# "Elsewhere" means off the OSWorld machine: each desktop keeps its own wording, and live Linux is XFCE (KAN-620).
@pytest.mark.parametrize(
    ("environment", "platform", "name"),
    [("live", None, "Windows"), ("live", "linux", "Linux"), ("waa", None, "Windows"), ("waa", "linux", None)],
)
def test_the_built_backends_keep_their_wording_elsewhere(monkeypatch, environment, platform, name) -> None:
    _configure(monkeypatch, environment, platform)
    sent = _sent_to_the_models(monkeypatch)
    if (environment, platform) == ("live", "linux"):  # XFCE has no Start menu (KAN-620).
        gemini = claude = "Applications menu, panel or desktop icons"
        openai = "Applications menu or panel"
    else:
        gemini = "Start menu, taskbar or desktop icons"
        claude = "Start menu, taskbar, panel or desktop icons"
        openai = "Start menu or panel"
    opens = " Opening an app that is already running opens another window."
    assert sent["gemini"] == (
        f"Open a desktop application by name. Use this instead of clicking the {gemini}." + opens
    )
    assert sent["claude"] == (
        f"Open a desktop application by name. Use this instead of clicking the {claude}." + opens
    )
    assert sent["openai"] == f"Open a desktop application by name, instead of using the {openai}."
    if name:  # waa on a Linux host picks its system prompt by host platform; not KAN-620.
        assert sent["claude_system"].startswith(_claude_system(name))


# KAN-615: the tool notes are the same on every machine, so they name no one desktop's apps.
def test_the_tool_notes_fit_windows_and_linux() -> None:
    notes = {name: (prompts_dir() / "tools" / f"{name}.md").read_text(encoding="utf-8") for name in ("list_dir", "run_shell", "write_file")}
    assert "File Explorer" not in notes["list_dir"] and "a file manager" in notes["list_dir"]
    assert 'on Windows run_shell(command="Get-ChildItem Documents/photos' in notes["run_shell"]
    assert 'on Linux run_shell(command="ls -l Documents/photos")' in notes["run_shell"]
    assert "Notepad" not in notes["write_file"] and "edit it in a text editor" in notes["write_file"]
