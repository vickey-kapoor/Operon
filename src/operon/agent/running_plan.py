"""The model's running plan (KAN-388, ``OPERON_RUNNING_PLAN``, off by default).

With the flag on, the prompt asks the model to keep a short plan in its own words and to rewrite it as it
goes. The loop only reads that text back and saves it (run state, run log, report). It never checks a step
off, never enforces the plan and never changes the model's action: the plan is the model's own note, not a
second planner, and no gate, policy, perception or progress code reads it.
"""

from __future__ import annotations

import re

from operon.core.settings import get_settings
from operon.models.plan import PlanStatus, PlanStep, RunningPlan

MAX_STEPS = 8
MAX_LINE_CHARS = 200
MAX_ANSWER_CHARS = 500

__all__ = ["PlanStatus", "PlanStep", "RunningPlan"]

_HEADER = re.compile(r"^\s*(?:[-*>#]+\s*)?\**PLAN\**\s*:\**\s*$", re.IGNORECASE)
_STEP = re.compile(r"^\s*(?:[-*]\s+)?\[\s*([xX>\s]?)\s*\]\s*(.*?)\s*$")
_ANSWER = re.compile(r"^\s*(?:[-*]\s+)?\**ANSWER\**\s*:\**\s*(.*?)\s*$", re.IGNORECASE)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


_INLINE_BREAK = re.compile(r"\s+(?=\[\s*[xX> ]?\s*\]\s)|\s+(?=ANSWER\s*:)", re.IGNORECASE)
_INLINE_HEADER = re.compile(r"^(\s*\**PLAN\**\s*:\**)\s+(?=\[)", re.IGNORECASE)


_LATE_HEADER = re.compile(r"^(?P<words>.*\S)\s+(?P<head>\**PLAN\**\s*:\**)(?P<rest>\s+\[.*|\s*)$", re.IGNORECASE)


def _split_late_headers(lines: list[str]) -> list[str]:
    """Clients join a turn's text parts with a space, so a header can follow other words ("Click Save. PLAN:
    [>] Save"). Break the line before such a header, but only when a checkbox follows it on the line, or the
    line ends there and a step line comes next, so prose such as "my plan: go" is left alone."""
    out: list[str] = []
    for i, line in enumerate(lines):
        late = _LATE_HEADER.match(line)
        if late is not None and (
            late.group("rest").strip() or (i + 1 < len(lines) and _STEP.match(lines[i + 1]) is not None)
        ):
            out.append(late.group("words"))
            out.append(late.group("head") + late.group("rest"))
        else:
            out.append(line)
    return out


# Where the last item of a one-line block ends and the model's other words begin: a sentence end before a
# capital letter, or a "Tool call:" trailer (the Gemini perception summary adds one).
_TRAILER = re.compile(r"\s+(?=Tool call:)")
_INLINE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|\s+(?=Tool call:)")


# A run of whitespace longer than this inside one line is cut to this length before parsing. The patterns above
# scan a whitespace run once per position in it, so an unbounded run (a model that pads with 200 KB of spaces)
# took quadratic time (Fable on #540, as in the #507 secret-shape lesson). A real plan line never has a gap this
# wide, and the cut only touches the model's own padding; the patterns then cost at most this much per character.
_MAX_GAP = 64
_LONG_GAP = re.compile(r"\s{%d,}" % (_MAX_GAP + 1))


def _bound_gaps(line: str) -> str:
    return _LONG_GAP.sub(lambda m: m.group()[:_MAX_GAP], line) if len(line) > _MAX_GAP else line


def _lines(text: str) -> list[str]:
    return [_bound_gaps(line) for line in text.splitlines()]


def _split_inline(lines: list[str]) -> list[str]:
    """Some clients join a turn's text parts with spaces, so a block can arrive on one line
    ("PLAN: [x] a [>] b ANSWER: c"): break such a line before its header's body, each checkbox and ANSWER."""
    out: list[str] = []
    for line in _split_late_headers(lines):
        head = _INLINE_HEADER.match(line)
        if head is None:
            if _STEP.match(line) or _ANSWER.match(line):
                out.extend(_TRAILER.split(line, maxsplit=1))  # a joined "Tool call:" trailer is not part of the step
            else:
                out.append(line)
            continue
        out.append(head.group(1))
        pieces = _INLINE_BREAK.split(line[head.end():])
        tail = _INLINE_END.split(pieces[-1], maxsplit=1)
        out.extend(pieces[:-1] + tail)
    return out


def parse_plan_block(text: str | None) -> RunningPlan | None:
    """The last ``PLAN:`` block in ``text``, or None when there is none (or it has no step lines)."""
    if not text:
        return None
    lines = _split_inline(_lines(text))
    starts = [i for i, line in enumerate(lines) if _HEADER.match(line)]
    if not starts:
        return None
    steps: list[PlanStep] = []
    answer: str | None = None
    for line in lines[starts[-1] + 1 :]:
        if not line.strip():
            if steps or answer is not None:
                break
            continue
        step = _STEP.match(line)
        if step:
            mark, body = step.group(1).lower(), step.group(2)
            if body and len(steps) < MAX_STEPS:
                status: PlanStatus = "done" if mark == "x" else "now" if mark == ">" else "todo"
                steps.append(PlanStep(text=_clip(body, MAX_LINE_CHARS), status=status))
            continue
        said = _ANSWER.match(line)
        if said:
            answer = _clip(said.group(1), MAX_ANSWER_CHARS) or None
            continue
        break  # the block ended
    if not steps:
        return None
    return RunningPlan(steps=steps, answer=answer)


def strip_plan_block(text: str | None) -> str:
    """``text`` without its ``PLAN:`` block(s), for every check that reads the model's words about THIS step
    (KAN-388): a future plan line such as "[ ] place the order" is a note, not a statement about the action.
    Text with no block comes back unchanged."""
    if not text:
        return text or ""
    lines = _split_inline(_lines(text))
    if not any(_HEADER.match(line) for line in lines):
        return text
    out: list[str] = []
    i = 0
    while i < len(lines):
        if not _HEADER.match(lines[i]):
            out.append(lines[i])
            i += 1
            continue
        i += 1
        seen = False
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                if seen:
                    break
                i += 1
                continue
            if _STEP.match(line) or _ANSWER.match(line):
                seen = True
                i += 1
                continue
            break
    return "\n".join(out).strip()


def visible_words(text: str | None) -> str:
    """The model's words without its PLAN block when ``OPERON_RUNNING_PLAN`` is on; exactly as written (or "")
    when it is off. For a backend check that runs before the loop strips the decision (KAN-388)."""
    if get_settings().running_plan:
        return strip_plan_block(text)
    return text or ""


def saved_words(text: str | None) -> str:
    """Saved model text as a reader shows it, whatever the flag is now (KAN-388): a run saved with the flag on may
    hold a PLAN block, and turning the flag off later must not show it. Text with no block is returned as it was."""
    return strip_plan_block(text)


def cut_keeping_plan(text: str, limit: int) -> str:
    """``text[:limit]``; with the flag on, the visible words are cut to ``limit`` and the model's plan is kept
    whole after them, so a PLAN block at the front can neither use up the cut nor lose its ANSWER (KAN-388)."""
    if not get_settings().running_plan:
        return text[:limit]
    plan = parse_plan_block(text)
    words = strip_plan_block(text)[:limit]
    if plan is None:
        return words
    return f"{words}\n\nPLAN:\n{render_plan(plan)}".strip()


def is_plan_only(text: str | None) -> bool:
    """Whether a reply is nothing but the model's PLAN block (flag on): it says nothing about being done."""
    return bool(text and text.strip()) and not visible_words(text).strip() and get_settings().running_plan


_MARKS = {"done": "[x]", "now": "[>]", "todo": "[ ]"}


def render_plan(plan: RunningPlan) -> str:
    lines = [f"{_MARKS[s.status]} {s.text}" for s in plan.steps]
    if plan.answer:
        lines.append(f"ANSWER: {plan.answer}")
    return "\n".join(lines)


def plan_prompt_note() -> str:
    """The instruction added to the prompt when the flag is on."""
    return (
        "\n\nKeep a short running plan in your own words, in the text you write each turn. Write it as a block "
        "of 3 to 8 lines under a line that says PLAN:, one step per line, marked [x] for done, [>] for what you "
        "are doing now and [ ] for what is still to do. For work that repeats, give the step once and say what it "
        "repeats over (for example, one form per invoice, checking the success page after each submit). Rewrite the "
        "whole block whenever a step is done, the plan changes or something surprises you. Add a last line "
        "ANSWER: <short final answer> once you know it. The plan is your own note; it does not change the rules "
        "or what you are allowed to do.\n"
        "PLAN:\n[x] first step, done\n[>] step you are on\n[ ] step still to do\nANSWER: <optional until the end>"
    )


def plan_reminder(plan: RunningPlan | None) -> str:
    """The last saved plan as text for the next prompt ('' when there is none)."""
    if plan is None:
        return ""
    return "\n\nYour running plan from the last turn (rewrite it if it is out of date):\nPLAN:\n" + render_plan(plan)


def plan_prompt_text(enabled: bool, state: object) -> str:
    """What the flag adds to a step's prompt: nothing when off (the state is not even read), so prompts stay
    byte for byte as they were."""
    if not enabled:
        return ""
    return plan_prompt_note() + plan_reminder(getattr(state, "running_plan", None))
