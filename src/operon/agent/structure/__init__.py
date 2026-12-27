"""Structure tools (KAN-270): ``read_controls`` and ``act_on_controls``.

Off by default; ``OPERON_STRUCTURE=on`` turns both on, ``OPERON_STRUCTURE_READ=on`` only
``read_controls`` (KAN-562). They need an executor with a structure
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


# What a model that may only read is told in place of acting by id (KAN-562).
_READ_ONLY_NOTE = (
    "You can only read this list, not use it to act. To use a control, find it on the screenshot by its name and "
    "click there with the normal pixel actions. The numbers in brackets after a control are screen or page pixels, "
    "not click coordinates: click coordinates are on the screenshot's 0-1000 grid."
)


def structure_enabled(setting: str | None = None) -> bool:
    """Whether any structure tool is on (``OPERON_STRUCTURE`` or ``OPERON_STRUCTURE_READ``), or whether
    ``setting`` is an on value; off by default."""
    if setting is None:
        settings = get_settings()
        return settings.structure or settings.structure_read
    return setting.strip().lower() in _ON


def structure_read_only() -> bool:
    """Whether the model may read controls but not act on them by name (KAN-562)."""
    settings = get_settings()
    return settings.structure_read and not settings.structure


def offered_tool_names() -> tuple[str, ...]:
    """The structure tools the model is offered: none, ``read_controls`` alone, or both."""
    if not structure_enabled():
        return ()
    return (READ_CONTROLS,) if structure_read_only() else STRUCTURE_TOOL_NAMES


def clean_args(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """``args`` cut to the arguments the structure tool ``name`` takes."""
    allowed = _ALLOWED_ARGS.get(name, ())
    return {key: value for key, value in (args or {}).items() if key in allowed}


def function_declarations() -> list[dict[str, Any]]:
    """The Gemini function declarations for the structure tools: ``read_controls`` alone when
    reading only, else both."""
    declarations: list[dict[str, Any]] = [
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
    return declarations[:1] if structure_read_only() else declarations


def structure_skill_text() -> str:
    """The skill notes for the offered structure tools, as a block to add to the prompt."""
    read_only = structure_read_only()
    names = (READ_CONTROLS,) if read_only else STRUCTURE_TOOL_NAMES
    notes = [(prompts_dir() / "tools" / f"{name}.md").read_text(encoding="utf-8").strip() for name in names]
    intro = "You can also read the labelled controls on the screen and act on them by id. "
    if read_only:
        intro = "You can also read the labelled controls on the screen. "
        # The note's lines about the tool that is not offered are left out.
        notes = ["\n".join(line for line in note.splitlines() if ACT_ON_CONTROLS not in line) for note in notes]
        notes.append(_READ_ONLY_NOTE)
    return (
        f"\n\nControls:\n{intro}"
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
