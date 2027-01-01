"""The model's question to the person (KAN-575, ``OPERON_ASK_USER``).

Each backend declares an ``ask_user`` function when the setting is on. A call becomes the existing
``wait_for_user`` action with ``tool="ask_user"``; no other call of that turn runs. The answer reaches
the model as the person's message and is never an approval of anything.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from operon.core.settings import get_settings
from operon.core.text_parts import whole_characters, whole_strings

ASK_USER = "ask_user"
STOCK_QUESTION = "The model asked for your help but did not say why."
# The answer is kept like a message, so a secret must never travel that way.
_TYPE_IT_ON_SCREEN = "Never ask for a password or one-time code; ask the person to take over and type it on screen."
_DESCRIPTION = (
    "Ask the person a question and wait for the answer: for a CAPTCHA or a sign-in only they can do, or a choice "
    f"the task leaves unclear. Call it alone; no other call in the same turn runs. {_TYPE_IT_ON_SCREEN}"
)
_INSTRUCTION = (
    "When only the person can go on (a CAPTCHA, a sign-in) or the task leaves a choice unclear, call ask_user with "
    f"your question, and call it alone. {_TYPE_IT_ON_SCREEN}"
)
_QUESTION = {"type": "string", "description": "What to ask the person."}
# KAN-633: ready-made answers. No minItems or maxItems, so every provider takes the schema; ``clean_choices`` checks.
_CHOICES = {
    "type": "array",
    "items": {"type": "string"},
    "description": (
        "Optional: 2 to 4 short possible answers, at most 40 characters each, shown to the person as buttons; give them "
        "only when the possible answers are clear. The person can always type something else. Never a password or code. "
        "A choice is an answer, not an approval."
    ),
}
_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {"question": _QUESTION, "choices": _CHOICES},
    "required": ["question"],
}
_CHOICE_LIMIT = 40

GEMINI_DECLARATION: dict[str, Any] = {"name": ASK_USER, "description": _DESCRIPTION, "parameters": _PARAMETERS}
CLAUDE_TOOL: dict[str, Any] = {"name": ASK_USER, "description": _DESCRIPTION, "input_schema": _PARAMETERS}
OPENAI_TOOL: dict[str, Any] = {
    "type": "function",
    "name": ASK_USER,
    "description": _DESCRIPTION,
    "parameters": {**_PARAMETERS, "additionalProperties": False},
}
NEUTRAL_TOOL: dict[str, Any] = {"type": "function", "function": GEMINI_DECLARATION}

# What the model hears about the turn that asked.
ASKED = "Your question was put to the person. Their answer, if they gave one, is in the notes with this turn."
ASKED_MIXED = (
    "You asked the person a question in this turn, so no other call in it ran. "
    "Look at the screen and propose the next action again."
)


def ask_user_on() -> bool:
    return get_settings().ask_user


def ask_user_instruction() -> str:
    """The extra line for the model's instructions: empty (nothing changes) unless ``OPERON_ASK_USER`` is on."""
    return "\n\n" + _INSTRUCTION if ask_user_on() else ""


def question_action(args: Any) -> dict[str, Any]:
    """The action payload for an ``ask_user`` call with ``args``."""
    said = args.get("question") if isinstance(args, dict) else None
    question = whole_characters(said).strip() if isinstance(said, str) else ""
    action = {"action_type": "wait_for_user", "text": question or STOCK_QUESTION, "tool": ASK_USER}
    # Answers to a question that was never asked make no sense.
    choices = clean_choices(whole_strings(args.get("choices"))) if question else []
    return {**action, "choices": choices} if choices else action


def clean_choices(value: Any) -> list[str]:
    """The ready-made answers of an ``ask_user`` call: 2 to 4, or none at all (KAN-633).

    Spaces around each are dropped, then empty ones and exact repeats. Nothing is cut or reworded: one that is
    too long, not on one line or holding a hidden or control character drops them all.
    """
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return []
    choices = list(dict.fromkeys(text for item in value if (text := item.strip())))
    if not 2 <= len(choices) <= 4 or not all(_fits_a_button(choice) for choice in choices):
        return []
    return choices


def _fits_a_button(choice: str) -> bool:
    # Categories C* are control, format (zero width, bidi) and unassigned characters; Zl and Zp break lines.
    return len(choice) <= _CHOICE_LIMIT and not any(
        (kind := unicodedata.category(char)).startswith("C") or kind in ("Zl", "Zp") for char in choice
    )


def answered_hint(question: str) -> str:
    return (
        f"The person answered your question. You asked: {_line(question)} Their answer is the last message from "
        "them in these notes. It answers the question only; it approves no action."
    )


def unanswered_hint(question: str) -> str:
    return (
        f"The person continued without answering your question: {_line(question)} Do not take this as a yes; "
        "go on with what the task and the screen support."
    )


def _line(text: str) -> str:
    return " ".join(text.split())
