"""Anthropic client for Claude's computer use toolset (``computer_toolset_20260801``)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from operon.agent.app_catalog import (
    APP_LAUNCH_TARGETS,
    launch_targets,
    on_osworld_machine,
    on_xfce_machine,
)
from operon.clients.anthropic import AnthropicClientError, AnthropicHttpClient
from operon.core.settings import get_settings

TOOLSET_NAME = "computer"

# Toolset members the browser executor has no primitive for. Turning them off keeps
# Claude from planning around actions that would fail.
_DISABLED_MEMBERS = (
    "zoom",
    "left_mouse_down",
    "left_mouse_up",
    "cursor_position",
    "hold_key",
    # The executors have no middle button; a left click would do something else (open a
    # link in the same tab instead of a new one).
    "middle_click",
)

COMPUTER_TOOLSET: dict[str, Any] = {
    "type": "computer_toolset_20260801",
    "configs": {member: {"enabled": False} for member in _DISABLED_MEMBERS},
}

# Zoom is answered by the backend with a crop of the current screenshot rather than
# by the executor. Experimental: on only with OPERON_CLAUDE_ZOOM=true.
COMPUTER_TOOLSET_WITH_ZOOM: dict[str, Any] = {
    "type": "computer_toolset_20260801",
    "configs": {member: {"enabled": False} for member in _DISABLED_MEMBERS if member != "zoom"},
}


def zoom_enabled() -> bool:
    return get_settings().claude_zoom

# The screenshot shows only the page, with no address bar, so opening a URL needs a tool.
NAVIGATE_TOOL: dict[str, Any] = {
    "name": "navigate",
    "description": (
        "Open an http or https URL in the current browser tab. The screenshots show only the web page, "
        "with no address bar, so use this instead of typing into one."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"url": {"type": "string", "description": "Absolute http or https URL to open."}},
        "required": ["url"],
        "additionalProperties": False,
    },
    "strict": True,
}

# On the desktop, opening an app by name beats hunting through the Start menu.
# Only catalog apps can be launched; the executor refuses anything else.
def launch_app_tool(targets: dict[str, str] | None = None) -> dict[str, Any]:
    """The launch_app tool for ``targets`` (default: the configured platform's catalog)."""
    # Named targets (the Windows constant below) keep the Windows wording.
    if targets is None and on_osworld_machine():
        places = "Activities, the dock or desktop icons"
    elif targets is None and on_xfce_machine():
        places = "the Applications menu, panel or desktop icons"
    else:
        places = "the Start menu, taskbar, panel or desktop icons"
    return {
        "name": "launch_app",
        "description": (
            f"Open a desktop application by name. Use this instead of clicking {places}. "
            "Opening an app that is already running opens another window."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "app": {
                    "type": "string",
                    "enum": sorted(launch_targets() if targets is None else targets),
                    "description": "Application to open.",
                },
            },
            "required": ["app"],
            "additionalProperties": False,
        },
        "strict": True,
    }


# Windows catalog, kept for callers that name it directly.
LAUNCH_APP_TOOL: dict[str, Any] = launch_app_tool(APP_LAUNCH_TARGETS)

# Server-side refusal fallback: a declined turn is re-run on a fallback model in the same call.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicComputerUseHttpClient(AnthropicHttpClient):
    """Messages API client that drives one computer use conversation turn at a time."""

    def __init__(
        self,
        *,
        model: str = "claude-opus-5-5",
        effort: str | None = "low",
        timeout_seconds: float = 120.0,
        max_tokens: int = 16000,
        custom_tools: tuple[dict[str, Any], ...] = (NAVIGATE_TOOL,),
        zoom: bool | None = None,
        fallbacks: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, timeout_seconds=timeout_seconds, **kwargs)
        self.effort = effort
        self.max_tokens = max_tokens
        self.custom_tools = custom_tools
        self.zoom = zoom_enabled() if zoom is None else zoom
        # False: a declined turn is never re-run on another model (KAN-626, a model a person chose).
        self.fallbacks = fallbacks

    def build_payload(self, *, system: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # The tools and system prompt are the same for every run, so a breakpoint
            # here lets each new run read them from the cache instead of writing them.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "tools": [COMPUTER_TOOLSET_WITH_ZOOM if self.zoom else COMPUTER_TOOLSET, *self.custom_tools],
            "messages": messages,
            # Each turn resends the whole conversation; cache everything up to the newest turn.
            "cache_control": {"type": "ephemeral"},
        }
        if self.fallbacks:
            payload["fallbacks"] = "default"
        if self.effort:
            payload["output_config"] = {"effort": self.effort}
        return payload

    async def generate_turn(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        before_retry: Callable[[], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Send the conversation and return the raw response (``content``, ``stop_reason``, ...)."""
        response = await self._post_json(
            self.build_payload(system=system, messages=messages),
            request_kind="computer_use",
            extra_headers={"anthropic-beta": _FALLBACK_BETA} if self.fallbacks else None,
            before_retry=before_retry,
        )
        if not isinstance(response.get("content"), list):
            raise AnthropicClientError("Anthropic response missing content list.", status=200)
        return response
