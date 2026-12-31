"""Lines telling the model to do exactly what the task asks (KAN-671, ``OPERON_EXACT_TASK``).

The model still chooses every action; the loop adds no rule, retry or check. ``task_suffix`` adds the text to the
first prompt of a run.
"""

from __future__ import annotations

from operon.core.settings import get_settings

_EXACT_TASK_INSTRUCTION = (
    "Do exactly what the task asks, and nothing more. Change the file or setting it names, in place, unless it asks "
    "for a copy or a new file. Do not add titles, notes, totals, styling or other extras. If you leave out or cannot "
    "do any part, say so in your last sentence."
)


def exact_task_text() -> str:
    """The extra text itself, whatever the flag says."""
    return "\n\n" + _EXACT_TASK_INSTRUCTION


def exact_task_instruction() -> str:
    """The extra text for the model's instructions: empty (nothing changes) unless ``OPERON_EXACT_TASK`` is on."""
    if not get_settings().exact_task:
        return ""
    return exact_task_text()
