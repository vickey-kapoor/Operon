"""The tail every backend adds to the first prompt of a run, built in one place (KAN-368).

Before this, four backends each concatenated ``proof_instruction()`` onto the task prompt on their own, so a
new prompt-wide addition meant four edits and a backend that missed one went unnoticed. They all call
:func:`task_suffix` now. With the flag off it is empty, so prompts are byte for byte what they were.

Skill text (Gemini only: it lists the tools that backend declares) and the batch hint (Claude's system prompt
and Gemini's prompt, not the other two) differ by backend, so they stay with their backends.
"""

from __future__ import annotations

from operon.agent.done_proof import proof_text
from operon.core.settings import Settings


def task_suffix(settings: Settings, *, proof_steps_field: bool = False) -> str:
    """The text added after the task prompt: the done-proof instruction when ``OPERON_DONE_PROOF`` is on.

    ``proof_steps_field``: the backend's done call has a typed ``proof_steps`` field (KAN-364), so the
    instruction also asks the model to fill it.
    """
    if settings.done_proof:
        return proof_text(steps_field=proof_steps_field)
    return ""
