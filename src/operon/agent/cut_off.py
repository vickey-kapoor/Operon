"""A reply cut off before it finished (KAN-509): it is never "done" and none of its tool calls run.

What counts as cut off:

- Claude: stop_reason "max_tokens" or "model_context_window_exceeded".
- Gemini: finish_reason MAX_TOKENS only.
- GPT: response status "incomplete", or "failed" or "cancelled" with calls.
- Open models: finish_reason "length".

The model gets another turn and is told why. After ``CUT_OFF_LIMIT`` cut-off replies in a row the run pauses for
the person."""

from __future__ import annotations

from typing import Any

from operon.agent.running_plan import visible_words
from operon.models.state import AgentState

CUT_OFF_LIMIT = 3
# Times one turn is asked while its reply misses the tools' format (KAN-539).
FORMAT_TRIES = 3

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
    """The pause for the person after repeated cut-off replies."""
    return {
        "action": {
            "action_type": "wait_for_user",
            "text": (
                # No count: the GPT transport's tries can also lead here.
                "The model's reply was cut off again and again, so none of it ran. "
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


def bad_format_pause() -> dict[str, Any]:
    """The pause after replies that missed their tools' format (KAN-539). Not a cut-off reply, and none of the
    replies' words are used."""
    return {
        "action": {
            "action_type": "wait_for_user",
            "text": (
                f"The model's reply did not match the format of its tools {FORMAT_TRIES} times in a row, "
                "so none of it ran. "
                "Check the task and continue, or stop it."
            ),
        },
        "rationale": "",
        "confidence": 0.3,
        "active_subgoal": "reply did not match the tools",
    }
