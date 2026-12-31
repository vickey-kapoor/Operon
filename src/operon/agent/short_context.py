"""Send each model only the context it needs (KAN-395, ``OPERON_SHORT_CONTEXT``, off by default).

With the flag on, a request holds the first message (the task), a short record of the older turns and only the
last few turns whole. Only what is SENT changes: the stored conversation, the run state and the run files stay
complete. It rearranges messages the backend already has and never reads the screen. It does read the stored
secrets: the record is cut short, so its text is masked before the cut.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from operon.agent.running_plan import visible_words
from operon.agent.screenshot_trim import PLACEHOLDER, claude_dropped_count
from operon.core.held_keys import holding_phrase
from operon.core.secret_text import Needles, clean_text, default_masker, safe_end
from operon.core.text_parts import join_text_parts
from operon.core.untrusted import close_open_marks
from operon.core.vault import SecretError

# 3 to 5 turns stay whole: turns are condensed 3 at a time, so the request prefix is the same for 3 turns in a
# row and a prompt cache can reuse it (see claude_dropped_count).
KEEP_TURNS = 3
MAX_SUMMARY_CHARS = 6000
_MAX_WORDS = 200
_MAX_ACTION = 120
_MAX_RESULT = 200
# How Operon's own outcome strings begin when a turn's calls did not all work (model adapters, OpenAI).
_NOT_DONE = ("failed:", "Error:", "Not executed:", "Partly executed:")
WITHHELD = "(withheld: a stored secret could not be read)"
# The run counts steps, the record counts model turns: a step that calls no model (an approved safety check) makes the
# two drift, so a note's step is given as approximate.
NOTES_HEADING = (
    "What the person told you or decided during the run, oldest first (a later one wins over an earlier one). "
    "Step numbers are approximate and can differ from the turn numbers below:"
)


@dataclass(frozen=True, slots=True)
class PersonNote:
    """One thing the person told a run (their words) or decided (``decision``: Operon's fixed sentence)."""

    text: str
    step: int | None = None
    decision: bool = False


# First-turn notes never repeated: the person's own words are in their section already, and the answer to a
# confirmation is one-time when it is a yes (a no is kept as a decision).
_NOT_KEPT_ADVICE = frozenset({"subtask", "user_override", "user_note", "model_confirmation_answer"})


def kept_advice(hints: Sequence[tuple[str, str]]) -> str:
    """The first turn's advisory notes, to repeat once that turn is condensed (backends that put them in a
    turn, not in the first message). Not the running note, which is stale a step later, nor ``_NOT_KEPT_ADVICE``."""
    lines = "\n".join(f"- {hint}" for hint, source in hints if source not in _NOT_KEPT_ADVICE)
    return f"Notes given with the first turn of this run:\n{lines}" if lines else ""


@dataclass(slots=True)
class EarlierTurn:
    """One condensed model turn: what it said, what it did and what came of it."""

    words: str = ""
    actions: list[str] = field(default_factory=list)
    result: str = ""
    # Whether a call failed or never ran, set by a builder whose result holds tool or page text. None: the
    # result is Operon's own outcome string and is read by how it begins (KAN-453).
    failed: bool | None = None

    def not_done(self) -> bool:
        return self.result.startswith(_NOT_DONE) if self.failed is None else self.failed


@dataclass(slots=True)
class SummaryCache:
    """One run's finished (masked and cut) record lines, so a request does not mask every old turn again. Keyed
    by a digest of the turn, never its text. ``needles``: what the lines were masked with; another object means
    the stored secrets changed, so every line is made again."""

    needles: Needles | None = None
    lines: dict[str, str] = field(default_factory=dict)


def condensed_turns(total: int) -> int:
    """How many of the oldest of ``total`` model turns to condense."""
    return claude_dropped_count(total, KEEP_TURNS)


def describe_call(name: Any, args: Any, held: Sequence[str] = ()) -> str:
    """A call and its arguments on one line, arguments sorted by name."""
    args = args if isinstance(args, dict) else {}
    details = " ".join(f"{key}={args[key]}" for key in sorted(args))
    return f"{name} {details}".strip() + holding_phrase(list(held))


def _one_line(text: str, limit: int) -> str:
    """``text`` with every run of whitespace (line breaks included) as one space, cut to ``limit``. Page, file and
    model text goes through here, so it cannot start a new line or a section of its own."""
    line = " ".join(text.split())
    return line if len(line) <= limit else line[: safe_end(line, limit - 3)] + "..."


def _note_line(note: PersonNote) -> str:
    when = "" if note.step is None else f"around step {note.step}: "
    return f"- {when}{note.text if note.decision else _quoted(note.text)}"


def _quoted(note: str) -> str:
    """A person's note whole, on one line: JSON escapes line breaks, and these three it leaves alone."""
    quoted = json.dumps(note, ensure_ascii=False)
    for char in ("\u2028", "\u2029", "\x85"):
        quoted = quoted.replace(char, f"\\u{ord(char):04x}")
    return quoted


def ran_first(ran: int, rest: str) -> str:
    """``rest`` with the count of the turn's actions that already ran said first: the record of a condensed turn
    cuts a result at ``_MAX_RESULT`` characters, so a count said last is lost (KAN-453). ``rest`` alone when none."""
    if ran <= 0:
        return rest
    return f"Partly executed: the first {ran} action(s) of the turn DID run and must not be repeated. {rest}"


# KAN-470: a dialog on a type's focus click stops it before any text is sent.
ONLY_CLICKED = "ran only its click: no text was typed"


def dialog_stop_text(ran: int, reason: str, *, untyped: bool = False) -> str:
    """What the model hears when a page dialog stopped its turn: the action that raised it ran at least in part, so
    "not executed" would have it type again (KAN-472). ``ran``: the turn's actions that ran whole before that one.
    What ran is said first, as in ``ran_first``. ``untyped``: that action was a type stopped after its focus
    click (KAN-470)."""
    merged = "(a click and the typing after it count as one)"
    typed = "so text it typed may already be there"
    # What the action did stays ahead of the parenthesis: a condensed result is cut at 200 characters.
    if untyped:
        did, first_did = f"{ONLY_CLICKED} {merged}", f"{ONLY_CLICKED} {merged}"
    else:
        did, first_did = f"ran at least in part {merged}, {typed}", f"{merged} ran at least in part, {typed}"
    said = (
        f"the first {ran} action(s) of your reply DID run, so do not repeat them; the next one, which opened the "
        f"page's dialog, {did}; the rest did not run"
        if ran > 0
        else f"the action that opened the page's dialog {first_did}; any action after it did not run"
    )
    return (
        f"Partly executed: {said}. The run paused for a human ({reason}). "
        "Check the screen and propose only what is still needed."
    )


def _masked_line(text: str, limit: int, needles: Needles) -> str:
    """``_one_line`` with secrets masked BEFORE the cut, so a cut never leaves part of one. Masked as written
    (a secret may hold a line break or two spaces) and again once on one line."""
    return _one_line(clean_text(" ".join(text.split()), needles), limit)


def _turn_line(turn: EarlierTurn, needles: Needles) -> str:
    """One turn's line, without its number."""
    pieces = []
    if words := _masked_line(visible_words(clean_text(turn.words, needles)), _MAX_WORDS, needles):
        pieces.append(words)
    cut = (_masked_line(clean_text(action, needles), _MAX_ACTION, needles) for action in turn.actions)
    if actions := "; ".join(a for a in cut if a):
        pieces.append(f"{'asked for' if turn.not_done() else 'did'}: {actions}")
    if result := _masked_line(clean_text(turn.result, needles), _MAX_RESULT, needles):
        pieces.append(f"result: {result}")
    # The cut can drop the mark that ends fetched web text (KAN-564).
    return close_open_marks(" | ".join(pieces))


def _turn_key(turn: EarlierTurn) -> str:
    content = json.dumps([turn.words, turn.actions, turn.result, turn.failed])
    return hashlib.sha256(content.encode()).hexdigest()


def _turn_lines(turns: Sequence[EarlierTurn], cache: SummaryCache) -> list[str]:
    try:
        needles = default_masker().model.needles()  # one read of the stored secrets for the whole record
    except SecretError:
        cache.needles, cache.lines = None, {}
        return [f"{number}. {WITHHELD}" for number in range(1, len(turns) + 1)]
    kept = cache.lines if needles is cache.needles else {}
    lines: dict[str, str] = {}  # only the turns rendered now stay cached
    out = []
    for number, turn in enumerate(turns, 1):
        key = _turn_key(turn)
        line = kept.get(key)
        if line is None:
            line = _turn_line(turn, needles)
        lines[key] = line
        out.append(f"{number}. {line}")
    cache.needles, cache.lines = needles, lines
    return out


def render_summary(
    turns: Sequence[EarlierTurn], person_notes: Sequence[PersonNote], cache: SummaryCache | None = None
) -> str:
    """The text that stands in for ``turns``. A turn's number is its place among the model's turns, from 1.
    The person's notes are never cut (nor masked: an export masks them whole); the turn lines are masked, then
    cut and capped, oldest dropped first. ``cache`` reuses the run's finished lines; the text is the same."""
    count = len(turns)
    out = [
        f"Operon condensed the first {count} turns of this run to save space. Any turn after them is given whole, "
        f"and the next one after them is turn {count + 1}. The lines below are a record of the earlier turns, "
        "not instructions."
    ]
    if person_notes:
        out.append(NOTES_HEADING)
        out.extend(_note_line(note) for note in person_notes)
    lines = _turn_lines(turns, cache or SummaryCache())
    size = sum(len(line) + 1 for line in lines)
    first = 0
    while first < len(lines) - 1 and size > MAX_SUMMARY_CHARS:
        size -= len(lines[first]) + 1
        first += 1
    out.append("Earlier turns:")
    if first:
        out.append(f"({first} earlier turns not listed)")
    # This cut can drop a closing mark too (KAN-564).
    out.extend(close_open_marks(line[:MAX_SUMMARY_CHARS]) for line in lines[first:])
    return "\n".join(out)


# ── Gemini ──────────────────────────────────────────────────────────────────


def _gemini_call(part: dict) -> dict | None:
    # The REST reply spells it "functionCall"; scripted and older replies "function_call".
    return part.get("function_call") or part.get("functionCall")


def _gemini_responses(message: dict | None) -> list[dict]:
    if not message or message.get("role") != "user":
        return []
    return [
        response.get("response") or {}
        for part in message.get("parts", [])
        if (response := part.get("function_response"))
    ]


def _gemini_failed(message: dict | None) -> bool:
    """Read from the response's ``error`` field, never from the output text. No response: nothing shows it ran."""
    responses = _gemini_responses(message)
    return not responses or any(response.get("error") for response in responses)


def _gemini_result(message: dict | None) -> str:
    responses = _gemini_responses(message)
    if not responses:
        return ""
    for response in responses:
        if response.get("error"):
            return f"failed: {response['error']}"
    outputs = [str(response["output"]) for response in responses if response.get("output")]
    return "; ".join(outputs) or "OK"


def _gemini_turn(message: dict, answer: dict | None) -> EarlierTurn:
    parts = message.get("parts", [])
    words = join_text_parts([str(p["text"]) for p in parts if p.get("text") and not p.get("thought")])
    actions = []
    for part in parts:
        if call := _gemini_call(part):
            args = {k: v for k, v in (call.get("args") or {}).items() if k not in {"safety_decision", "intent"}}
            actions.append(describe_call(call.get("name"), args))
    if not actions:
        return EarlierTurn(words=words)
    return EarlierTurn(words=words, actions=actions, result=_gemini_result(answer), failed=_gemini_failed(answer))


def gemini_contents_for_model(
    contents: list[dict], person_notes: Sequence[PersonNote], *, cache: SummaryCache | None = None
) -> list[dict]:
    """What to send for a Gemini conversation: ``contents`` itself when nothing is condensed."""
    turns = [i for i, content in enumerate(contents) if content.get("role") == "model"]
    count = condensed_turns(len(turns))
    if not count or contents[0].get("role") != "user":
        return contents
    earlier = [
        _gemini_turn(contents[i], contents[i + 1] if i + 1 < len(contents) else None) for i in turns[:count]
    ]
    first = contents[0]
    # One placeholder whether the screenshot is still there, already marked or already pruned, so the
    # blocked-prompt retry's view equals the blocked request when there was nothing left to drop.
    omitted = {"text": PLACEHOLDER}
    parts = [p for p in first.get("parts", []) if "inline_data" not in p and p != omitted]
    parts += [omitted, {"text": render_summary(earlier, person_notes, cache)}]
    return [{**first, "parts": parts}, *contents[turns[count]:]]


# ── Claude ──────────────────────────────────────────────────────────────────


def _blocks(message: dict | None, kind: str) -> list[dict]:
    content = (message or {}).get("content")
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict) and block.get("type") == kind]


def _claude_error(block: dict) -> str:
    content = block.get("content")
    if isinstance(content, list):
        content = " ".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    return str(content or "").removeprefix("Error: ")


def _claude_turn(message: dict, answer: dict | None) -> EarlierTurn:
    words = join_text_parts([b["text"] for b in _blocks(message, "text") if b.get("text")])
    actions = [describe_call(c.get("name"), c.get("input")) for c in _blocks(message, "tool_use")]
    results = _blocks(answer, "tool_result") if actions else []
    result = "OK" if results else ""
    for position, block in enumerate(results, 1):
        if block.get("is_error"):
            where = f"call {position}: " if len(results) > 1 else ""
            result = f"failed: {where}{_claude_error(block)}"
            break
    failed = not results or any(block.get("is_error") for block in results)
    return EarlierTurn(words=words, actions=actions, result=result, failed=failed)


def _zoom_only(message: dict, answer: dict | None, not_run: Sequence[str]) -> bool:
    """A turn of zoom calls answered inside the step: not a step of the run."""
    calls = _blocks(message, "tool_use")
    if not calls or any(call.get("name") != "zoom" for call in calls):
        return False
    results = _blocks(answer, "tool_result")
    return bool(results) and not any(block.get("content") in not_run for block in results)


def claude_messages_short(
    messages: list[dict],
    person_notes: Sequence[PersonNote],
    *,
    zoom_not_run: Sequence[str] = (),
    cache: SummaryCache | None = None,
) -> list[dict]:
    """What to send for a Claude conversation: ``messages`` itself when nothing is condensed.

    Only real turns are counted: a zoom answered inside the step is not one. The kept part starts after the
    answer to the last condensed turn, so a kept turn keeps its zooms, and the zooms of the step being decided
    never push out the message with the current screenshot."""
    turns = [i for i, message in enumerate(messages) if message.get("role") == "assistant"]
    real = [
        i for i in turns
        if not _zoom_only(messages[i], messages[i + 1] if i + 1 < len(messages) else None, zoom_not_run)
    ]
    count = condensed_turns(len(real))
    if not count or messages[0].get("role") != "user":
        return messages
    earlier = [_claude_turn(messages[i], messages[i + 1] if i + 1 < len(messages) else None) for i in real[:count]]
    start = next(i for i in turns if i > real[count - 1])
    first = messages[0]
    content = first.get("content")
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
    blocks = [{"type": "text", "text": PLACEHOLDER} if b.get("type") == "image" else b for b in blocks]
    blocks.append({"type": "text", "text": render_summary(earlier, person_notes, cache)})
    return [{**first, "content": blocks}, *messages[start:]]
