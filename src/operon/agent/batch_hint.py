"""One line telling the model it may send several actions in one reply (KAN-85, ``OPERON_BATCH_HINT``).

Batching already works end to end (Gemini ``function_calls``, Claude's several ``tool_use`` blocks). This only
tells the model it may. The model chooses; the loop never batches for it.
"""

from __future__ import annotations

from operon.core.settings import get_settings

_BATCH_INSTRUCTION = (
    "When the next few actions are certain (for example click a field, type, press Enter), send them together "
    "in one reply; send one action when you need to see the result first."
)


def batch_instruction() -> str:
    """The extra line for the model's instructions: empty (nothing changes) unless ``OPERON_BATCH_HINT`` is on."""
    if not get_settings().batch_hint:
        return ""
    return "\n\n" + _BATCH_INSTRUCTION
