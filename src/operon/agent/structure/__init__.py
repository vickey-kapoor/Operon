"""Structure tools (KAN-270): ``read_controls`` and ``act_on_controls``.

Off by default; ``OPERON_STRUCTURE=on`` turns them on. They need an executor with a structure
backend (see ``registry.py``). The model still sees pixels; the list is extra data it asked for.
"""

from __future__ import annotations

from typing import Any

from operon.agent.structure.backend import OPS
from operon.core.paths import prompts_dir
from operon.core.settings import get_settings

READ_CONTROLS = "read_controls"
ACT_ON_CONTROLS = "act_on_controls"
STRUCTURE_TOOL_NAMES: tuple[str, ...] = (READ_CONTROLS, ACT_ON_CONTROLS)

# The only arguments a model's call to each tool may carry; anything else is dropped.
_ALLOWED_ARGS: dict[str, tuple[str, ...]] = {READ_CONTROLS: ("max_controls",), ACT_ON_CONTROLS: ("actions",)}

_ON = {"on", "true", "1", "yes"}


def structure_enabled(setting: str | None = None) -> bool:
    """Whether ``OPERON_STRUCTURE`` (or ``setting``) is on; off by default."""
    if setting is None:
        return get_settings().structure
    return setting.strip().lower() in _ON


def clean_args(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """``args`` cut to the arguments the structure tool ``name`` takes."""
    allowed = _ALLOWED_ARGS.get(name, ())
    return {key: value for key, value in (args or {}).items() if key in allowed}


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


def structure_skill_text() -> str:
    """The skill notes for the two structure tools, as a block to add to the prompt."""
    notes = [(prompts_dir() / "tools" / f"{name}.md").read_text(encoding="utf-8").strip() for name in STRUCTURE_TOOL_NAMES]
    return (
        "\n\nControls:\nYou can also read the labelled controls on the screen and act on them by id. "
        "The screen stays the ground truth: check it after acting.\n\n" + "\n\n".join(notes) + "\n"
    )


def summary(name: str, args: dict[str, Any]) -> str:
    """One line naming the call, for the gates and the client: ``act_on_controls: a12 click, a13 type``.
    Typed values are left out, since a value may be a secret."""
    if name != ACT_ON_CONTROLS:
        return name
    parts: list[str] = []
    items = args.get("actions")
    for item in (items if isinstance(items, list) else [])[:20]:
        if isinstance(item, dict):
            cid = " ".join(str(item.get("id", "?")).split())[:20]
            op = " ".join(str(item.get("op", "?")).split())[:20]
            parts.append(f"{cid} {op}")
    return f"{name}: {', '.join(parts)}" if parts else name
