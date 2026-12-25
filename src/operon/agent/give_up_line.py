"""How the native Claude and GPT computer-use models give up (KAN-524, ``OPERON_GIVE_UP_LINE``).

Their tool sets have no give-up action, so one line in their instructions names the words that are read as one. The
model chooses; the loop never gives up for it.
"""

from __future__ import annotations

from operon.agent.backends.model_adapter.backend import GAVE_UP_PREFIX
from operon.agent.running_plan import visible_words
from operon.core.settings import get_settings

_GIVE_UP_INSTRUCTION = (
    "If the task cannot be done (the app or the thing it asks for is not there, or it needs something you do not "
    f'have), reply in words only, with no call, starting with "{GAVE_UP_PREFIX}" and the reason.'
)


def give_up_instruction() -> str:
    """The extra line for the model's instructions: empty (nothing changes) unless ``OPERON_GIVE_UP_LINE`` is on."""
    if not get_settings().give_up_line:
        return ""
    return "\n\n" + _GIVE_UP_INSTRUCTION


def says_gave_up(text: str | None) -> bool:
    """Whether a reply's words are a give-up that ends the run before any action: they start with the exact opening,
    and ``OPERON_GIVE_UP_LINE`` or ``OPERON_SUBTASK_PLANNER`` (whose notes name the same opening) is on. (After an
    action any words-only reply already ends the run.)"""
    settings = get_settings()
    return (settings.give_up_line or settings.subtask_planner) and visible_words(text).startswith(GAVE_UP_PREFIX)
