"""The model's running plan (KAN-388, ``OPERON_RUNNING_PLAN``, off by default).

With the flag on, the prompt asks the model to keep a short plan in its own words and to rewrite it as it
goes. The loop reads that text back and saves it (run state, run log, report). It never checks a step off,
never enforces the plan and never changes the model's action: the plan is the model's own note, not a second
planner. Two lines of it are read: the ANSWER line joins the final message for the done proof and done check,
and the "[>]" (doing now) step joins the stated reason the trust gate reads, which can only ask for approval,
never allow. Done and future steps stay notes; no policy, perception or progress code reads the plan.
One ending rule reads it too (:func:`plan_ends_task`, KAN-627): a reply that is only a plan, with an ANSWER
and no step still to do, is a done.
"""

from __future__ import annotations

import re

from operon.agent.done_proof import GAVE_UP_PREFIX
from operon.core.answer_text import safe_cut
from operon.core.running_plan_switch import running_plan_on
from operon.core.secret_text import cut_without_fragment
from operon.models.plan import PlanStatus, PlanStep, RunningPlan

MAX_STEPS = 8
MAX_LINE_CHARS = 200
MAX_ANSWER_CHARS = 500

__all__ = ["PlanStatus", "PlanStep", "RunningPlan"]

# No pattern below has two neighbouring quantifiers that can match the same character (a star run after a bullet
# run, a space run on both sides of an optional mark), so none backtracks over its own input: every pattern runs
# in time linear in the line. The marks "x", ">" and the bullet stars are never whitespace; the optional pieces
# start with a character the piece before them cannot match.
_HEADER = re.compile(r"^\s*(?:[-*>#]+(?:\s+\**)?)?PLAN\**\s*:\**\s*$", re.IGNORECASE)
_STEP = re.compile(r"^\s*(?:[-*]\s+)?\[\s*(?:([xX>])\s*)?\]\s*(.*)$")
_ANSWER = re.compile(r"^\s*(?:[-*]\s+)?\**ANSWER\**\s*:\**\s*(.*)$", re.IGNORECASE)
# An open checkbox inside a step's own text ("[x] a [ ] b"): maybe a joined step still to do (KAN-627).
_OPEN_BOX = re.compile(r"\[\s*\]")


def clip_plan_text(text: str, limit: int) -> str:
    """Shorten a plan line for a view. Call this only after secrets have been masked."""
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# Where a checkbox or ANSWER starts inside a one-line block. Found by a search from each hit onward, and the
# whitespace before it is trimmed with a string loop, so no pattern has to match a whitespace run.
_MARK = re.compile(r"\[\s*(?:[xX>]\s*)?\]\s|ANSWER\s*:", re.IGNORECASE)
_INLINE_HEADER = re.compile(r"^(\s*\**PLAN\**\s*:\**)\s+(?=\[)", re.IGNORECASE)


_LATE_HEADER = re.compile(r"^(?P<words>.*\S)\s+(?P<head>\**PLAN\**\s*:\**)(?P<rest>\s+\[.*|\s*)$", re.IGNORECASE)


def _split_late_headers(lines: list[str]) -> list[str]:
    """Clients join a turn's text parts with a space, so a header can follow other words ("Click Save. PLAN:
    [>] Save"). Break the line before such a header, but only when a checkbox follows it on the line, or the
    line ends there and a step line comes next, so prose such as "my plan: go" is left alone."""
    out: list[str] = []
    for i, line in enumerate(lines):
        late = _LATE_HEADER.match(line) if line else None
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
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _trim_end(s: str, end: int, floor: int = 0) -> int:
    while end > floor and s[end - 1].isspace():
        end -= 1
    return end


def _tool_call_cut(s: str) -> tuple[int, int] | None:
    """(start of the whitespace before the first " Tool call:", where that trailer starts), or None."""
    at = s.find("Tool call:")
    while at != -1:
        if at > 0 and s[at - 1].isspace():
            return _trim_end(s, at), at
        at = s.find("Tool call:", at + 1)
    return None


def _split_trailer(s: str) -> list[str]:
    cut = _tool_call_cut(s)
    return [s] if cut is None else [s[: cut[0]], s[cut[1]:]]


def _split_end(s: str, spaced_answer: bool = True) -> list[str]:
    """Split once where the block's last item ends: the earlier of a sentence end and a "Tool call:" trailer."""
    cuts: list[tuple[int, int]] = []
    sentence = _SENTENCE_END.search(s)
    if sentence is not None and (spaced_answer or not s[sentence.end():].lstrip("*").upper().startswith("ANSWER")):
        cuts.append((sentence.start(), sentence.end()))
    trailer = _tool_call_cut(s)
    if trailer is not None:
        cuts.append(trailer)
    if not cuts:
        return [s]
    start, end = min(cuts)
    return [s[:start], s[end:]]


def _stuck_answer(s: str) -> int | None:
    """Where the first "ANSWER:" stuck to the word before it starts ("the heightANSWER: 3"), or None (KAN-627).
    Only that exact capital word after a small letter, a digit or ".!?)": quoted or bracketed text stays whole."""
    at = s.find("ANSWER:")
    while at != -1:
        before = s[at - 1] if at > 0 else " "
        if (before.isalnum() and not before.isupper()) or before in ".!?)":
            return at
        at = s.find("ANSWER:", at + 1)
    return None


def _split_marks(s: str, spaced_answer: bool = True) -> list[str]:
    """``s`` cut before each checkbox and ANSWER that follows whitespace (the whitespace goes), and before a
    stuck "ANSWER:". ``spaced_answer=False`` leaves an ANSWER after whitespace where it is."""
    cuts: list[int] = []
    pos = 0
    while (hit := _MARK.search(s, pos)) is not None:
        if hit.start() > 0 and s[hit.start() - 1].isspace() and (spaced_answer or s[hit.start()] == "["):
            cuts.append(hit.start())
        pos = hit.start() + 1
    stuck = _stuck_answer(s)
    if stuck is not None:
        cuts = sorted([*cuts, stuck])
    pieces: list[str] = []
    prev = 0
    for cut in cuts:
        pieces.append(s[prev : _trim_end(s, cut, prev)])
        prev = cut
    pieces.append(s[prev:])
    return pieces


# A run of whitespace longer than this inside one line is cut to this length before parsing, so no pattern ever
# scans a long run (a model that pads with 200 KB of spaces). A real plan line never has a gap this wide, and the
# cut only touches the model's own padding. The lookbehind makes the pattern start only at the start of a run,
# so it reads each run once.
_MAX_GAP = 64
_LONG_GAP = re.compile(r"(?<!\s)\s{%d,}" % (_MAX_GAP + 1))


def _bound_gaps(line: str) -> str:
    return _LONG_GAP.sub(lambda m: m.group()[:_MAX_GAP], line) if len(line) > _MAX_GAP else line


def _lines(text: str) -> list[str]:
    return [_bound_gaps(line) for line in text.splitlines()]


def _split_step(line: str) -> list[str]:
    """A step line with its joined "Tool call:" trailer and a stuck ANSWER on lines of their own."""
    step, *trailer = _split_trailer(line)
    stuck = _stuck_answer(step)
    return [step, *trailer] if stuck is None else [step[:stuck], step[stuck:], *trailer]


def _split_inline(lines: list[str], spaced_answer: bool = True) -> list[str]:
    """Some clients join a turn's text parts with spaces, so a block can arrive on one line
    ("PLAN: [x] a [>] b ANSWER: c"): break such a line before its header's body, each checkbox and ANSWER."""
    out: list[str] = []
    for line in _split_late_headers(lines):
        # splitlines() can produce one empty line per character. Keep the block
        # boundaries without running the header, step and answer patterns.
        if not line:
            out.append(line)
            continue
        head = _INLINE_HEADER.match(line)
        if head is None:
            if _STEP.match(line):
                out.extend(_split_step(line))  # a joined "Tool call:" trailer is not part of the step
            elif _ANSWER.match(line):
                out.extend(_split_trailer(line))
            else:
                out.append(line)
            continue
        out.append(head.group(1))
        pieces = _split_marks(line[head.end():], spaced_answer)
        tail = _split_end(pieces[-1], spaced_answer)
        out.extend(pieces[:-1] + tail)
    return out


def _may_hold_plan(text: str) -> bool:
    """A block needs a PLAN header, so text without the word never pays for the patterns."""
    return "plan" in text.lower()


def parse_plan_block(text: str | None) -> RunningPlan | None:
    """The last ``PLAN:`` block in ``text``, or None when there is none (or it has no step lines)."""
    if not text or not _may_hold_plan(text):
        return None
    lines = _split_inline(_lines(text))
    starts = [i for i, line in enumerate(lines) if line and _HEADER.match(line)]
    # The last header with a step or ANSWER line after it: the block strip_plan_block cuts (KAN-413).
    for start in reversed(starts):
        plan = _read_block(lines, start + 1)
        if plan is not None:
            return plan
    return None


def _read_block(lines: list[str], first: int) -> RunningPlan | None:
    """The block whose lines start at ``lines[first]``. Read by index: a copy per candidate header would make many
    bare headers quadratic (KAN-413)."""
    steps: list[PlanStep] = []
    answer: str | None = None
    for i in range(first, len(lines)):
        line = lines[i]
        if not line.strip():
            if steps or answer is not None:
                break
            continue
        step = _STEP.match(line)
        if step:
            mark, body = (step.group(1) or "").lower(), step.group(2).strip()
            if body and len(steps) < MAX_STEPS:
                status: PlanStatus = "done" if mark == "x" else "now" if mark == ">" else "todo"
                # Keep the full line: a view masks secrets, then clips. Clipping first
                # would leave a fragment the masker can no longer match (KAN-103).
                steps.append(PlanStep(text=body, status=status))
            continue
        said = _ANSWER.match(line)
        if said:
            answer = said.group(1).strip() or None
            continue
        break  # the block ended
    if not steps:
        return None
    return RunningPlan(steps=steps, answer=answer)


def strip_plan_block(text: str | None) -> str:
    """``text`` without its ``PLAN:`` block(s), for every check that reads the model's words about THIS step
    (KAN-388): a future plan line such as "[ ] place the order" is a note, not a statement about the action.
    Text with no block comes back unchanged."""
    if not text or not _may_hold_plan(text):
        return text or ""
    lines = _split_inline(_lines(text))
    if not any(line and _HEADER.match(line) for line in lines):
        return text
    out: list[str] = []
    i = 0
    while i < len(lines):
        if not lines[i] or not _HEADER.match(lines[i]):
            out.append(lines[i])
            i += 1
            continue
        header = lines[i]
        i += 1
        seen = False
        skipped = i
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
        if not seen:
            out.append(header)  # a header with no step or ANSWER line after it is the model's own words
            i = skipped
    return "\n".join(out).strip()


def visible_words(text: str | None) -> str:
    """The model's words without its PLAN block when ``OPERON_RUNNING_PLAN`` is on; exactly as written (or "")
    when it is off. For a backend check that runs before the loop strips the decision (KAN-388)."""
    if running_plan_on():
        return strip_plan_block(text)
    return text or ""


def saved_words(text: str | None) -> str:
    """Saved model text as a reader shows it, whatever the flag is now (KAN-388): a run saved with the flag on may
    hold a PLAN block, and turning the flag off later must not show it. Text with no block is returned as it was."""
    return strip_plan_block(text)


def cut_keeping_plan(text: str, limit: int) -> str:
    """``text[:limit]``; with the flag on, the visible words are cut to ``limit`` and the model's plan is kept
    whole after them, so a PLAN block at the front can neither use up the cut nor lose its ANSWER (KAN-388).
    A secret is masked before the cut; this becomes the rationale the gates and done checks read, so it is
    never replaced by the withheld line (KAN-426)."""
    if not running_plan_on():
        return safe_cut(text, limit, cut_without_fragment)
    plan = parse_plan_block(text)
    words = safe_cut(strip_plan_block(text), limit, cut_without_fragment)
    if plan is None:
        return words
    return f"{words}\n\nPLAN:\n{render_plan(plan)}".strip()


def with_plan_answer(said: str | None, plan_answer: str | None) -> str | None:
    """The model's words plus the plan's ANSWER line, once (KAN-388): the report's last message and the
    Run room's stop answer share this rule. None when there is no answer to add or the words hold it."""
    if not plan_answer or plan_answer in (said or ""):
        return None
    return f"{said} {plan_answer}" if said else plan_answer


def is_plan_only(text: str | None) -> bool:
    """Whether a reply is nothing but the model's PLAN block (flag on): it says nothing about being done,
    unless :func:`plan_ends_task` reads a finished plan with its answer."""
    return bool(text and text.strip()) and not visible_words(text).strip() and running_plan_on()


def plan_ends_task(text: str | None) -> bool:
    """Whether a reply that is only a plan is a done (KAN-627): its last block has an ANSWER that is not a
    give-up, and no step is still "[ ]". In a one-line block an "ANSWER:" after a space may be part of a step
    ("Type ANSWER: 42 in the box"), so it is not read as the answer here."""
    if not text or not is_plan_only(text):
        return False
    lines = _split_inline(_lines(text), spaced_answer=False)
    for start in reversed([i for i, line in enumerate(lines) if line and _HEADER.match(line)]):
        plan = _read_block(lines, start + 1)
        if plan is None:
            continue
        if not plan.answer or plan.answer.startswith(GAVE_UP_PREFIX.rstrip()):
            return False
        # Every later line, not ``plan.steps``: that drops an empty "[ ]" and the steps past MAX_STEPS.
        steps = (_STEP.match(lines[i]) for i in range(start + 1, len(lines)))
        return all(step is None or (step.group(1) and not _OPEN_BOX.search(step.group(2))) for step in steps)
    return False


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
        "repeats over (for example, one entry per row of a list, checking the success page after each submit). Rewrite the "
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
