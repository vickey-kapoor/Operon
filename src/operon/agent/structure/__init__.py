"""Structure tools (KAN-270): ``read_controls`` and ``act_on_controls``.

Off by default; ``OPERON_STRUCTURE=on`` turns them on. They need an executor with a structure
backend (see ``registry.py``). The model still sees pixels; the list is extra data it asked for.
"""

from __future__ import annotations

from typing import Any

from operon.agent.structure.backend import OPS
from operon.core.settings import get_settings

READ_CONTROLS = "read_controls"
ACT_ON_CONTROLS = "act_on_controls"
STRUCTURE_TOOL_NAMES: tuple[str, ...] = (READ_CONTROLS, ACT_ON_CONTROLS)

_ON = {"on", "true", "1", "yes"}


def structure_enabled(setting: str | None = None) -> bool:
    """Whether ``OPERON_STRUCTURE`` (or ``setting``) is on; off by default."""
    if setting is None:
        return get_settings().structure
    return setting.strip().lower() in _ON


def function_declarations() -> list[dict[str, Any]]:
    """The Gemini function declarations for the two structure tools."""
    return [
        {
            "name": READ_CONTROLS,
            "description": "List the labelled controls on screen (buttons, fields, links...), each with an id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_controls": {"type": "integer", "description": "Return at most this many controls."},
                },
            },
        },
        {
            "name": ACT_ON_CONTROLS,
            "description": "Act on one or more controls from the last read_controls, by id, in one call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "description": "The actions, run in order.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string", "description": "A control id such as a1."},
                                "op": {"type": "string", "enum": list(OPS), "description": "What to do."},
                                "value": {"type": "string", "description": "Text to type or option to select."},
                            },
                            "required": ["id", "op"],
                        },
                    },
                },
                "required": ["actions"],
            },
        },
    ]
