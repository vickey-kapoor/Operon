"""A reply cut off before it finished, at its length limit or otherwise (KAN-509): it is never "done" and none of its tool calls run.

The model gets another turn and is told why. After ``CUT_OFF_LIMIT`` cut-off replies in a row the run pauses for
the person."""

from __future__ import annotations

from typing import Any

from operon.agent.running_plan import visible_words
from operon.models.state import AgentState

CUT_OFF_LIMIT = 3

CUT_OFF_NOTE = (
    "Your last reply was cut off before it finished, so none of its actions ran. Reply again, and keep it short."
)
# For a reply the conversation never held: the calls answered beside it are older ones, which did run.
DROPPED_REPLY_NOTE = (
    "Your newest reply was cut off before it finished and was thrown away, so nothing in it ran. What is reported "
    "for your earlier calls still stands. Reply again, and keep it short."
)


def gemini_cut_off(response: dict[str, Any]) -> bool:
    """Whether a parsed Gemini reply stopped at its length limit."""
    return str((response.get("raw_candidate") or {}).get("finish_reason")).upper() == "MAX_TOKENS"


def cut_off_pause(words: str) -> dict[str, Any]:
    """The pause for the person after ``CUT_OFF_LIMIT`` cut-off replies in a row."""
    return {
        "action": {
            "action_type": "wait_for_user",
            "text": (
                f"The model's reply was cut off {CUT_OFF_LIMIT} times in a row, so none of it ran. "
                "Check the task and continue, or stop it."
            ),
        },
        # Without any PLAN block: a half-written plan must not replace the saved one.
        "rationale": visible_words(words),
        "confidence": 0.3,
        "active_subgoal": "reply was cut off",
        "cut_off": True,
    }


def cut_off_payload(state: AgentState, words: str) -> dict[str, Any]:
    """The decision payload for a cut-off reply: a harmless wait, or the pause on the last allowed one."""
    pause = cut_off_pause(words)
    if state.cut_off_streak + 1 >= CUT_OFF_LIMIT:
        return pause
    return {**pause, "action": {"action_type": "wait", "wait_ms": 1000}}
