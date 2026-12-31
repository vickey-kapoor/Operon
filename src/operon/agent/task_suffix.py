"""The tail every backend adds to the first prompt of a run, built in one place (KAN-368).

Before this, four backends each concatenated ``proof_instruction()`` onto the task prompt on their own, so a
new prompt-wide addition meant four edits and a backend that missed one went unnoticed. They all call
:func:`task_suffix` now. With the flag off it is empty, so prompts are byte for byte what they were.

Skill text (Gemini only: it lists the tools that backend declares) and the batch hint (Claude's system prompt
and Gemini's prompt, not the other two) differ by backend, so they stay with their backends.
"""

from __future__ import annotations

from operon.agent.done_proof import proof_text
from operon.agent.exact_task import exact_task_text
from operon.core.settings import Settings


def task_suffix(settings: Settings, *, proof_steps_field: bool = False) -> str:
    """The text added after the task prompt: the done-proof instruction when ``OPERON_DONE_PROOF`` is on, then the
    exact-task line when ``OPERON_EXACT_TASK`` is on (KAN-671).

    ``proof_steps_field``: the backend's done call has a typed ``proof_steps`` field (KAN-364), so the
    done-proof instruction also asks the model to fill it.
    """
    suffix = proof_text(steps_field=proof_steps_field) if settings.done_proof else ""
    if settings.exact_task:
        suffix += exact_task_text()
    return suffix
