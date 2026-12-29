"""Desktop backend for Claude's computer use toolset (``OPERON_DESKTOP_BACKEND=claude_computer_use``)."""

from __future__ import annotations

from operon.agent.app_catalog import LINUX, desktop_platform, on_osworld_machine
from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)


class DesktopClaudeComputerUseBackend(BrowserClaudeComputerUseBackend):
    """Drives the Windows desktop with Claude's computer use toolset.

    Same conversation, screenshot downscaling and coordinate mapping as the
    browser backend; the desktop executor runs the actions. Apps are opened with
    the ``launch_app`` custom tool instead of ``navigate``. There is no fallback
    backend, so API failures surface to the loop as step errors.
    """

    @property
    def system_prompt(self) -> str:  # type: ignore[override]
        if on_osworld_machine():
            platform = "Linux (Ubuntu GNOME)"
        else:
            platform = "Linux" if desktop_platform() == LINUX else "Windows"
        return (
            f"You are a desktop automation agent on {platform}. "
            "You see the whole screen through screenshots and act with the tools."
        )

    custom_tool_names = frozenset({"launch_app"})
    # scroll_amount is pixels, 100 a notch; the desktop executor converts to wheel clicks.
    scroll_step = 100
    screen_name = "Desktop"
