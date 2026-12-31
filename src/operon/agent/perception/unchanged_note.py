"""One line for the model when its last action left the screen exactly as it was (KAN-613).

A command typed into a window that is not in front does nothing, and old output then reads as
proof. Screenshots are compared as decoded pixels, exactly: a wrong "did not change" is worse
than saying nothing, so any doubt means no note. The one the executor took after its wait must
equal the step's own, and then, because an app can redraw later, so must the next step's: the
one the model is about to see. Off by default (``OPERON_UNCHANGED_NOTE``). Hint only: the action is never
changed, repeated or blocked.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from operon.core import vault
from operon.core.secret_text import PRIVATE_MARKER
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction

NOTE = "The screen did not change after your last action."

# Actions that send input and are expected to show something. Not a wait, a hover, a clipboard or
# screen read, or a tool call.
_SHOWS_SOMETHING = frozenset({
    ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK, ActionType.RIGHT_CLICK,
    ActionType.TYPE, ActionType.SELECT, ActionType.PRESS_KEY, ActionType.HOTKEY, ActionType.DRAG,
    ActionType.SCROLL, ActionType.NAVIGATE, ActionType.LAUNCH_APP, ActionType.UPLOAD_FILE,
    ActionType.UPLOAD_FILE_NATIVE,
})


def expects_change(action: AgentAction) -> bool:
    """Whether ``action``, or a child of a batch, should show on screen. Never for a typed secret:
    a password prompt may show nothing at all."""
    if vault.action_uses_secret(action):
        return False
    if action.action_type is ActionType.BATCH:
        return any(expects_change(child) for child in action.actions or [])
    return action.action_type in _SHOWS_SOMETHING


def same_pixels(before_path: str, after_path: str) -> bool:
    """True only when both pictures can be read and are equal pixel for pixel."""
    try:
        with Image.open(before_path) as before, Image.open(after_path) as after:
            return before.size == after.size and before.convert("RGB").tobytes() == after.convert("RGB").tobytes()
    except (OSError, ValueError, SyntaxError):  # SyntaxError: PIL's word for some broken PNG files
        return False


def unchanged_note(before_path: str, executed: ExecutedAction) -> str | None:
    """The line for the model, or None. Reads and decodes files: call it off the event loop.

    A step marked private (KAN-552: a password or card field, a card number) gets none: its
    screen hides what was entered, so equal pictures there do not mean nothing happened."""
    if not executed.success or executed.artifact_path is None or not expects_change(executed.action):
        return None
    if (Path(before_path).parent / PRIVATE_MARKER).exists():
        return None
    return NOTE if same_pixels(before_path, executed.artifact_path) else None
