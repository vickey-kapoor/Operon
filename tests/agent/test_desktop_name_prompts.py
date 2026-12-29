"""KAN-611: the model is told which desktop it drives. OSWorld is Ubuntu GNOME, not XFCE."""

from __future__ import annotations

import pytest

from operon.agent.app_catalog import launch_targets
from operon.agent.backends.model_adapter.formats.base import PromptContext
from operon.api.runtime.services import _claude_prompt_name, desktop_prompt_name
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
