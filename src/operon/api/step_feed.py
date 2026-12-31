"""What the Run room shows for each step (KAN-390): a plain label, the way the model acted, its
thought, tool cards and a screenshot link.

Everything here reads the saved run log (``StepLog`` rows) and adds fields to the step dicts that
``frontdoor._steps`` builds; no existing key changes. Every text field goes through the one masker
(``operon.core.secret_text``) before it is shortened, as the run log does, and a typed value is
never part of a label.

Per-tool approval is not recorded: the loop's approval audit (``approval_audit.jsonl``) names a
step, not a call, so a tool card says "needed" when its step was approved by a person and
"not_needed" otherwise. The audit's step is the one that paused (it wrote its own hand-over row);
the approved action runs in the first step after it, so an approval at step N marks that next row.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from operon.agent import channels
from operon.agent.done_proof import (
    ran_leaves,
    sent_back,
    sent_chars,
    typed_part_uncounted,
)
from operon.agent.pause_words import show_hidden
from operon.agent.running_plan import with_plan_answer
from operon.agent.structure import ACT_ON_CONTROLS, READ_CONTROLS
from operon.agent.structure import summary as structure_summary
from operon.agent.structure.runner import (
    failed_item_asked,
    failed_item_index,
    requested_items,
)
from operon.agent.subtask_planner import REPORTED_LABEL, REPORTED_REASON
from operon.agent.task_note import enter_failed, tried_to, typed_before_failing
from operon.agent.tools import (
    FILE_TOOLS,
    HTTP_GET,
    LIST_DIR,
    READ_FILE,
    RUN_SHELL,
    WRITE_FILE,
)
from operon.agent.tools import summary as tool_summary
from operon.api.run_export import effective_secret_steps, screenshot_is_secret
from operon.core.answer_text import safe_to_unmark
from operon.core.paths import safe_run_dir
from operon.core.secret_text import Needles, clean_text, default_masker
from operon.core.urls import site_of
from operon.core.vault import SecretError
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.store.approval_audit import read_events

logger = logging.getLogger(__name__)

RAN_LIMIT = 200
RESULT_LIMIT = 300
LABEL_LIMIT = 160
ANSWER_LIMIT = 4000
# A "done" the done proof or done check sent back (KAN-442): the run went on, so it has no final answer.
SENT_BACK_LABEL = "Done not accepted"
# A stop that ends the run (KAN-609): with words for the person, or without.
ANSWERED_LABEL = "Gave the answer"
ENDED_LABEL = "Ended the task"
GAVE_UP_LABEL = "Gave up"  # KAN-622: by the saved cause, never by the words
WAITING_LABEL = "Waiting for you"  # the Run room compares it
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
_FIELD_ROLES = frozenset({
    "textbox", "text", "entry", "edit", "input", "textarea", "searchbox", "password", "password_text", "combobox",
    "text_field", "textfield",
})
# One line of read_controls: ``a3 button "Submit" [focused] value="x" (10,20,30,40) options: a | b``.
_CONTROL_LINE = re.compile(r'^(a\d+) (\S+)(?: "(.+?)")?(?: \[[^\]]*\])?(?: value=".*?")?(?: \(\d+(?:,\d+)*\))?(?: options: .*)?$')

_CLICKS = {
    ActionType.CLICK: "Clicked",
    ActionType.DOUBLE_CLICK: "Double-clicked",
    ActionType.TRIPLE_CLICK: "Triple-clicked",
    ActionType.RIGHT_CLICK: "Right-clicked",
    ActionType.HOVER: "Hovered over",
}
_PLAIN = {
    ActionType.SELECT: "Chose an option",
    ActionType.WAIT: "Waited",
    ActionType.WAIT_FOR_USER: WAITING_LABEL,
    ActionType.STOP: ENDED_LABEL,
    ActionType.LAUNCH_APP: "Opened an app",
    ActionType.READ_CLIPBOARD: "Read the clipboard",
    ActionType.WRITE_CLIPBOARD: "Copied text",
    ActionType.SCREENSHOT_REGION: "Looked closer at the screen",
    ActionType.UPLOAD_FILE: "Uploaded a file",
    ActionType.UPLOAD_FILE_NATIVE: "Uploaded a file",
    ActionType.READ_TEXT: "Read text on the screen",
}
_TOOL_LABELS = {
    READ_CONTROLS: "Read the controls on screen",
    READ_FILE: "Read a file",
    LIST_DIR: "Listed a folder",
    WRITE_FILE: "Wrote a file",
    RUN_SHELL: "Ran a command",
}


@dataclass
class FeedContext:
    """What one ``_steps`` call needs once: the masker's needles, the approved steps, the secret
    steps, and the controls the model last read (a control is named by an id such as ``a3``)."""

    run_id: str
    run_dir: Path
    environment: str
    needles: Needles | None  # the masker's own object (never list(): that drops its encoded patterns)
    approved: set[int]  # the audit's steps: where a run paused and a person said yes
    secret_steps: set[int] | None
    controls: dict[str, tuple[str, str]] = field(default_factory=dict)
    approved_steps: set[int] = field(default_factory=set)  # the steps that ran after an approval
    # Texts a batch typed, by step, masked before the cut (KAN-675). Kept off the step dict so status and
    # the timeline never return them.
    batch_typed: dict[int, list[str]] = field(default_factory=dict)
    # Each step's (``ExecutedAction``, known controls), for comparing two runs (KAN-640). Off the step dict too.
    acted: dict[int, Any] = field(default_factory=dict)


def feed_context(run_id: str, root_dir: str | Path, environment: str | None) -> FeedContext:
    """The feed's masking and approval context for one run. The run folder comes from ``safe_run_dir``
    (a plain id, inside the root), which raises ``ValueError`` for any other id, so no caller can
    reach a folder outside the runs root."""
    run_dir = safe_run_dir(root_dir, run_id)
    try:
        needles: Needles | None = default_masker().needles()
    except SecretError:
        needles = None  # an unreadable secret: every text is withheld, as the run log does
    secret_steps: set[int] | None = None
    approved: set[int] = set()
    if run_dir.is_dir():
        try:
            secret_steps = effective_secret_steps(run_dir)
        except (OSError, SecretError):
            secret_steps = None  # cannot tell: no screenshot is offered
        for event in read_events(run_dir / "approval_audit.jsonl"):
            index = event.get("step_index")
            if event.get("outcome") == "approved" and isinstance(index, int):
                approved.add(index)
    return FeedContext(run_id, run_dir, environment or "browser", needles, approved, secret_steps)


def _mask(ctx: FeedContext, text: str, limit: int, *, keep_whitespace: bool = False) -> str:
    """Mask the whole text, then shorten it (a secret cut in half would no longer match). A label
    or summary collapses to one line; an answer or a tool result keeps its newlines and spaces."""
    if ctx.needles is None:
        return ""
    text = clean_text(text, ctx.needles)
    if not keep_whitespace:
        text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def public_text(ctx: FeedContext, text: str | None) -> str | None:
    """A saved text as a step dict may carry it (KAN-409): through the one masker, whole (no shortening, no
    change to spaces), and withheld when a stored secret cannot be read. None stays None."""
    if text is None:
        return None
    return "" if ctx.needles is None else clean_text(text, ctx.needles)


def public_screenshot(ctx: FeedContext, step_index: int, path: str | None) -> str | None:
    """A step's screenshot path, or None when it may show a typed secret (``screenshot_is_secret``, as the
    export does) or the secret steps could not be worked out."""
    if not path or ctx.secret_steps is None:
        return None
    return None if screenshot_is_secret(step_index, Path(str(path)).name != "after.png", ctx.secret_steps) else path


def _spot(x: int | None, y: int | None) -> str:
    return f" ({x}, {y})" if x is not None and y is not None else ""


def _field_word(role: str) -> str:
    return "field" if role.lower() in _FIELD_ROLES else role.lower()


def _control_label(op: str, role: str, name: str) -> str:
    word = _field_word(role)
    target = f"the '{name}' {word}" if name else f"a {word}"
    if op == "type":
        return f"Typed into {target}"
    if op == "select":
        return f"Chose an option in {target}"
    return f"Clicked {target}"


def _listed(parts: list[str]) -> str:
    if len(parts) <= 2:
        return " and ".join(parts)
    more = f" (+{len(parts) - 3} more)" if len(parts) > 3 else ""
    return ", ".join(parts[:3]) + more


def _act_on_controls_label(
    args: dict[str, Any], controls: dict[str, tuple[str, str]], output: str, failed: bool
) -> str:
    items = requested_items(args)
    parts: list[str] = []
    for item in items:
        role, name = controls.get(str(item.get("id", "")).strip(), ("control", ""))
        parts.append(_control_label(str(item.get("op", "click")), role, name))
    if not failed:
        return _listed(parts) or "Used the screen controls"
    at = failed_item_index(items, output)
    if at is None:
        return tried_to("Used the screen controls")  # refused or broke: which control, if any, is unknown
    if failed_item_asked(output, at):  # acted on: named as done, never as tried
        text = f"{_listed(parts[:at + 1])}, then the page asked a question"
    else:
        text = tried_to(parts[at])
        if at:
            text = f"{_listed(parts[:at])}, then {text}"
    left = len(parts) - at - 1
    return f"{text}; stopped before {left} more control{'s' if left != 1 else ''}" if left else text


def _tool_label(
    name: str | None, args: dict[str, Any], controls: dict[str, tuple[str, str]], output: str, failed: bool
) -> str:
    if name == ACT_ON_CONTROLS:
        return _act_on_controls_label(args, controls, output, failed)
    if name == HTTP_GET:
        host = site_of(str(args.get("url") or ""))
        label = f"Fetched {host}" if host else "Fetched a web page"
    else:
        label = _TOOL_LABELS.get(name or "", f"Used the {name} tool" if name else "Used a tool")
    return tried_to(label) if failed else label


def _done_label(action: Any, kind: ActionType) -> str:
    """The words for a single action that worked."""
    x, y = getattr(action, "x", None), getattr(action, "y", None)
    if kind in _CLICKS:
        return f"{_CLICKS[kind]}{_spot(x, y)}"
    if kind in _PLAIN:
        return _PLAIN[kind]
    if kind is ActionType.TYPE:
        return "Typed text and pressed Enter" if getattr(action, "press_enter", None) else "Typed text"
    if kind in (ActionType.PRESS_KEY, ActionType.HOTKEY):
        key = getattr(action, "key", None)
        return f"Pressed {key}" if key else "Pressed a key"
    if kind is ActionType.NAVIGATE:
        host = site_of(getattr(action, "url", None))
        return f"Visited {host}" if host else "Visited a page"
    if kind is ActionType.DRAG:
        end = _spot(getattr(action, "x_end", None), getattr(action, "y_end", None))
        return f"Dragged{_spot(x, y)} to{end}" if end else f"Dragged{_spot(x, y)}"
    if kind is ActionType.SCROLL:
        amount = getattr(action, "scroll_amount", None) or 0
        if getattr(action, "horizontal", None):
            return "Scrolled right" if amount > 0 else "Scrolled left"
        return "Scrolled up" if amount > 0 else "Scrolled down"
    return str(kind.value).replace("_", " ").capitalize()


def _typed_then_failed(executed: Any) -> str:
    """What a failed type did get in, or "" when nothing is confirmed. Never the text itself."""
    if enter_failed(executed):
        return "typed text, then tried to press Enter"
    part = sent_chars(executed) or typed_part_uncounted(executed)
    return "typed part of the text, then failed" if part else ""


def step_label(action: Any, controls: dict[str, tuple[str, str]] | None = None, executed: Any = None) -> str:
    """A plain sentence for one action. It never holds typed text. ``executed`` (what the executor
    reported) says how far it got: a failed or refused action is only tried (KAN-453), a batch names
    only what ran, and a type a dialog stopped before any text is not called typed."""
    text = _label(action, controls or {}, executed)
    return text[:1].upper() + text[1:]


def _label(
    action: Any,
    controls: dict[str, tuple[str, str]],
    executed: Any = None,
    *,
    output: Any = None,
    failed: bool = False,
    got_in: str = "",
) -> str:
    """``step_label`` before its first letter is raised, so it can follow ", then " in a batch.
    ``output`` (a tool leaf's own ``ToolOutput``), ``failed`` and ``got_in`` (``_typed_then_failed``)
    describe a batch child, which has no ``executed`` of its own."""
    kind = ActionType(action.action_type.value)
    if kind in (ActionType.STOP, ActionType.WAIT_FOR_USER):
        return _PLAIN[kind]  # never reworded
    if kind is ActionType.BATCH:
        return _batch_label(action, controls, executed)
    skipped = False
    if executed is not None:
        got = ran_leaves(executed)
        if got.untyped:
            click = _focus_click_label(action)
            return f"{click}; {_UNTYPED}" if click else _UNTYPED
        skipped = not got.ran and got.unrun > 0
        failed = getattr(executed, "success", None) is False
        got_in = _typed_then_failed(executed) if failed else ""
        output = next(iter(getattr(executed, "tool_outputs", None) or []), None)
    failed = failed or (output is not None and not output.ok)
    if kind is ActionType.TOOL:
        args = getattr(action, "tool_args", None) or {}
        text = _tool_label(getattr(action, "tool", None), args, controls, output.output if output else "", failed)
    elif not failed:
        text = _done_label(action, kind)
    elif kind is ActionType.TYPE and got_in:
        text = got_in
    elif kind is ActionType.TYPE and getattr(action, "press_enter", None):
        text = "tried to type text and press Enter"
    else:
        text = tried_to(_done_label(action, kind))
    return f"{text}; nothing was done" if skipped else text


def action_leaves(action: Any) -> list[Any]:
    if action.action_type is not ActionType.BATCH:
        return [action]
    found: list[Any] = []
    for child in getattr(action, "actions", None) or []:
        found.extend(action_leaves(child))
    return found


_UNTYPED = "stopped before typing"


def _focus_click_label(action: Any) -> str:
    """The click a type makes on its field first; "" for a type with no position."""
    spot = _spot(getattr(action, "x", None), getattr(action, "y", None))
    return f"Clicked{spot}" if spot else ""


def _batch_label(action: Any, controls: dict[str, tuple[str, str]], executed: Any) -> str:
    """The batch's actions that ran, the one it failed on as only tried, then how many did not run
    (a dialog stopped it, or a child failed)."""
    children = list(getattr(action, "actions", None) or [])
    if not children:
        return "Did several actions"
    unrun, untyped, unfinished = 0, False, None
    outputs: dict[int, Any] = {}
    if executed is not None:
        # Outputs are saved in the order the tool calls ran, as ``_tool_cards`` reads them.
        tools = [leaf for leaf in action_leaves(action) if leaf.action_type is ActionType.TOOL]
        outputs = {id(leaf): out for leaf, out in zip(tools, getattr(executed, "tool_outputs", None) or [])}
        children, unrun, untyped, unfinished = ran_leaves(executed)
        if getattr(executed, "success", None) is False and unfinished is None and not unrun:
            # No usable index: which parts ran is unknown, so none is claimed.
            return f"tried to do {len(children)} action{'s' if len(children) != 1 else ''} in a row"
    parts = [_label(child, controls, output=outputs.get(id(child))) for child in children]
    if untyped:
        click = _focus_click_label(children[-1])
        parts[-1:] = [click] if click else []
    more = f" (+{len(parts) - 3} more)" if len(parts) > 3 else ""
    text = ", then ".join(parts[:3]) + more
    if unfinished is not None:
        got_in = _typed_then_failed(executed)
        tried = _label(unfinished, controls, output=outputs.get(id(unfinished)), failed=True, got_in=got_in)
        text = f"{text}, then {tried}" if text else tried
        unrun -= 1
    tail = ""
    if untyped:
        tail = f"{_UNTYPED} and {unrun} more" if unrun else _UNTYPED
    elif unrun:
        tail = f"stopped before {unrun} more" if text else f"stopped before {unrun} action{'s' if unrun != 1 else ''}"
    if tail:
        text = f"{text}; {tail}" if text else tail
    return text


def _classify(action: Any) -> str:
    """``channels.classify_action``, also for a saved action object that only carries ``action_type.value``."""
    if isinstance(action, AgentAction):
        return channels.classify_action(action)
    return channels.classify_action(AgentAction.model_construct(action_type=ActionType(action.action_type.value), tool=getattr(action, "tool", None)))


def step_channel(entry: Any) -> str:
    """pixels, structure or code (``other`` for waiting, a hand-over, stop): the KAN-274 classification."""
    recorded = getattr(entry, "action_channels", None)
    if not recorded:
        executed = entry.executed_action
        if isinstance(executed, ExecutedAction):
            recorded = channels.count_channels(executed)
        else:
            recorded = {_classify(executed.action): 1}
    counts = {key: n for key, n in recorded.items() if key != channels.OTHER and n > 0}
    if not counts:
        return channels.OTHER
    best = max(counts.values())
    for key in (channels.PIXELS, channels.STRUCTURE, channels.CODE):
        if counts.get(key) == best:
            return key
    return channels.OTHER


def _remember_controls(ctx: FeedContext, executed: Any) -> None:
    """A read_controls answer names each control by id; keep the newest, as the runner does."""
    for out in getattr(executed, "tool_outputs", None) or []:
        if out.tool != READ_CONTROLS or not out.ok:
            continue
        found: dict[str, tuple[str, str]] = {}
        for line in out.output.splitlines():
            match = _CONTROL_LINE.match(line.strip())
            if match:
                found[match.group(1)] = (match.group(2), match.group(3) or "")
        if found:
            ctx.controls = found


def _note_approval(ctx: FeedContext, step_index: int) -> None:
    """An approval recorded at step N belongs to the first logged step after N: the pause wrote its
    own row at N, and the approved action runs in the next one (normally N + 1)."""
    for mark in sorted(ctx.approved):
        if mark < step_index:
            ctx.approved_steps.add(step_index)
            ctx.approved.discard(mark)


def _ran_text(ctx: FeedContext, tool: str, args: dict[str, Any]) -> str:
    """What a tool card says ran. A shell command or a file path is shown exactly, not as the one-line
    summary, which joins whitespace (KAN-501): hidden characters are written out, and so are a path's line
    breaks, since the page reads it back as one line. Masked first, so a stored secret still matches."""
    name, keep = ("command", "\n\t") if tool == RUN_SHELL else ("path", "") if tool in FILE_TOOLS else ("", "")
    exact = args.get(name)
    if isinstance(exact, str) and exact:
        return show_hidden(_mask(ctx, f"{tool}: {exact}", RAN_LIMIT, keep_whitespace=True), keep=keep)
    summarize = structure_summary if tool in (READ_CONTROLS, ACT_ON_CONTROLS) else tool_summary
    return _mask(ctx, summarize(tool, args), RAN_LIMIT)


def _tool_cards(ctx: FeedContext, entry: Any) -> list[dict[str, Any]]:
    executed = entry.executed_action
    outputs = getattr(executed, "tool_outputs", None) or []
    leaves = [leaf for leaf in action_leaves(executed.action) if leaf.action_type is ActionType.TOOL]
    approval = "needed" if entry.step_index in ctx.approved_steps else "not_needed"
    cards = []
    for index, out in enumerate(outputs):
        leaf = leaves[index] if index < len(leaves) else None
        args = (getattr(leaf, "tool_args", None) or {}) if leaf is not None else {}
        cards.append({
            "name": out.tool,
            "ran": _ran_text(ctx, out.tool, args),
            "result": _mask(ctx, out.output, RESULT_LIMIT, keep_whitespace=True),
            "ok": out.ok,
            "approval": approval,
        })
    return cards


def step_image(entry: Any, run_dir: Path, secret_steps: set[int] | None) -> Path | None:
    """The file the Run room may show for a step: its after-image, else its before-image. Never a
    secret step's image, never a file outside the run's own folder, and none when the secret steps
    could not be worked out."""
    if secret_steps is None:
        return None
    try:
        root = os.path.realpath(run_dir)
    except OSError:
        return None
    for raw, is_before in ((getattr(entry, "after_artifact_path", None), False), (getattr(entry, "before_artifact_path", None), True)):
        if not raw or screenshot_is_secret(entry.step_index, is_before, secret_steps):
            continue
        try:
            full = os.path.realpath(raw)
        except (OSError, ValueError):
            continue
        # realpath, a plain startswith in an if, and a skip: the form CodeQL reads as a path guard.
        if not full.startswith(root.rstrip(os.sep) + os.sep):
            continue
        if Path(full).suffix.lower() in _IMAGE_SUFFIXES and os.path.isfile(full):
            return Path(full)
    return None


def _block(ctx: FeedContext, channel: str) -> str | None:
    if channel not in (channels.PIXELS, channels.STRUCTURE):
        return None
    return "Using desktop" if ctx.environment == "desktop" else "Using web browser"


def _stop_words(entry: Any, thought: str) -> str:
    """What the model itself said at a stop: the stop text, else its thought, with the plan's ANSWER."""
    said = getattr(entry.executed_action.action, "text", None) or thought
    plan_answer = getattr(entry, "plan_answer", None)  # KAN-388: saved only with the flag on, shown whatever it says now
    return str(with_plan_answer(said, plan_answer) or said or "")


def _stop_answer(ctx: FeedContext, entry: Any, thought: str, handed_over: Any = False) -> str:
    """A stop's final answer, masked and whole: the model's words. A hand-over with none says why
    it paused, from the executor's detail."""
    executed = entry.executed_action
    if executed.action.action_type is not ActionType.STOP:
        return ""
    raw = _stop_words(entry, thought)
    if handed_over:
        raw = raw or getattr(executed, "detail", None) or ""
    elif not raw.strip():
        return ""
    return safe_to_unmark(_mask(ctx, safe_to_unmark(str(raw)), ANSWER_LIMIT, keep_whitespace=True))


def step_fields(ctx: FeedContext, entry: Any, thought: str) -> dict[str, Any]:
    """The Run room's fields for one logged step. ``thought`` is the already-filtered rationale."""
    executed = entry.executed_action
    _remember_controls(ctx, executed)
    _note_approval(ctx, entry.step_index)
    handed_over = getattr(executed, "handed_over", None) or str(getattr(executed, "detail", "")).startswith("Paused for user:")
    # A subtask report to the planner model (KAN-396) ended nothing, so it has no final answer.
    reason = getattr(getattr(entry, "verification_result", None), "reason", "") or ""
    reported = executed.action.action_type is ActionType.STOP and reason.startswith(REPORTED_REASON)
    # A report is UNCERTAIN too, so it goes first.
    rejected = (
        not reported
        and executed.action.action_type is ActionType.STOP
        and sent_back(getattr(entry, "verification_result", None))
    )
    gave_up = (
        not (handed_over or reported or rejected)
        and executed.action.action_type is ActionType.STOP
        and getattr(getattr(entry, "verification_result", None), "failure_category", None) is FailureCategory.MODEL_GAVE_UP
    )
    label = WAITING_LABEL if handed_over else step_label(executed.action, ctx.controls, executed)
    if reported:
        label = REPORTED_LABEL
    elif rejected:
        label = SENT_BACK_LABEL
    answer = "" if reported or rejected else _stop_answer(ctx, entry, thought, handed_over)
    if gave_up:
        label = GAVE_UP_LABEL
    elif answer.strip() and not handed_over:
        label = ANSWERED_LABEL
    if rejected:  # no answer line shows the stop's own words or the plan's ANSWER, and the thought is another text
        said = getattr(executed.action, "text", None)
        if said and said not in thought:
            thought = f"{thought} {said}".strip()
        thought = with_plan_answer(thought, getattr(entry, "plan_answer", None)) or thought
    channel = step_channel(entry)
    image = step_image(entry, ctx.run_dir, ctx.secret_steps)
    # A stop or a wait for the person changes nothing on screen, so its before-image is the screen after it too.
    changes_screen = executed.action.action_type not in (ActionType.STOP, ActionType.WAIT_FOR_USER)
    return {
        "label": _mask(ctx, label, LABEL_LIMIT),
        "channel": channel,
        "thought": _mask(ctx, thought, 4000),
        "answer": answer,
        "gave_up": gave_up,
        "tools": _tool_cards(ctx, entry),
        "screenshot_url": f"/app/api/runs/{ctx.run_id}/steps/{entry.step_index}/screenshot" if image else None,
        # The picture is the screen from before the step: it has no after-image to show.
        "screen_before": image is not None and image.name != "after.png" and changes_screen,
        "environment_block": _block(ctx, channel),
    }


def attempt_fields(ctx: FeedContext, attempt: Any) -> dict[str, Any]:
    """The same fields for an action the full harness retried: no thought, tools or image."""
    channel = _classify(attempt.action)
    return {
        "label": _mask(ctx, step_label(attempt.action, ctx.controls, attempt), LABEL_LIMIT),
        "channel": channel,
        "thought": "",
        "answer": "",
        "gave_up": False,
        "tools": [],
        "screenshot_url": None,
        "screen_before": False,
        "environment_block": _block(ctx, channel),
    }


SUMMARY_ITEMS = 8
VALUE_LIMIT = 120
_NOT_AN_ACTION = frozenset({"stop", "wait", "wait_for_user", "screenshot_region", "hover"})


def _mask_lines(ctx: FeedContext, text: str, limit: int) -> str:
    """Mask the whole text, then shorten it; line breaks stay (an answer can be a list)."""
    if ctx.needles is None:
        return ""
    text = clean_text(safe_to_unmark(text), ctx.needles).strip()
    return safe_to_unmark(text if len(text) <= limit else text[: limit - 1] + "…")


def _comparable(ctx: FeedContext, text: Any) -> str:
    """An error's text, whole and masked, in the form two copies of it compare equal."""
    return _mask(ctx, str(text or ""), 100_000).rstrip("\u2026. ").casefold()


def _masked_texts(action: Any, needles: Needles) -> Any:
    """A copy of a saved action tree with every ``text`` masked, nested batches too."""
    if not isinstance(action, dict):
        return action
    masked = dict(action)
    if isinstance(masked.get("text"), str):
        masked["text"] = clean_text(masked["text"], needles)
    if isinstance(masked.get("actions"), list):
        masked["actions"] = [_masked_texts(child, needles) for child in masked["actions"]]
    return masked


def batch_typed_values(ctx: FeedContext, executed: Any) -> list[str]:
    """Texts a batch actually typed, including a type that finished before a later child failed.

    The saved row is the batch, whose own text is empty. The done check already knows which
    children ran and which type sent no text, so the summary uses that same reading.
    That reading cuts a stopped type to the characters sent, so the texts are masked first:
    half a secret would no longer match (KAN-675).
    """
    if ctx.needles is None:
        return []
    from operon.agent import done_proof

    found: list[done_proof.LoggedAction] = []
    payload = executed.model_dump(mode="json") if hasattr(executed, "model_dump") else executed
    if isinstance(payload, dict):
        payload = {**payload, "action": _masked_texts(payload.get("action"), ctx.needles)}
    done_proof._collect_executed(payload, found)
    return [item.text for item in found if item.action_type == "type" and item.text]


def finished_summary(
    ctx: FeedContext,
    steps: list[dict[str, Any]],
    *,
    succeeded: bool,
    done_checked: bool | None,
    final_message: str | None,
    failure_detail: str | None,
) -> dict[str, Any]:
    """The Run room's summary card (KAN-394) for a run that ended, or that nothing runs any more
    (KAN-583), from the saved steps alone: no model call. Every text goes through the one masker, as the step feed does; a typed value is
    shown only from a step that is not a secret step, and none when the secret steps are unknown. A failed
    type shows only the part known to have gone in (KAN-467)."""
    rows = [s for s in steps if s.get("checked_by") != "retried"]
    done: list[str] = []
    for step in rows:
        label = step.get("label") or ""
        if not step.get("ok") or step.get("action_type") in _NOT_AN_ACTION or not label:
            continue
        if label == _UNTYPED.capitalize():
            continue  # nothing was done: not even a focus click to name
        if not done or done[-1] != label:
            done.append(label)
    values: list[dict[str, Any]] = []
    for step in rows:
        if ctx.secret_steps is None or step.get("step") in ctx.secret_steps:
            continue
        texts: list[str] = []
        if step.get("action_type") == "batch":
            # A batch row's own text is empty. The TYPE children that ran stay on the feed context.
            step_no = step.get("step")
            texts = [text for text in ctx.batch_typed.get(step_no, []) if text] if isinstance(step_no, int) else []
        else:
            text = step.get("text")
            if step.get("action_type") != "type" or not text:
                continue
            if not step.get("ok"):
                executed = ctx.acted.get(step["step"], (None, None))[0]
                text = typed_before_failing(executed, text)
                if not text:
                    continue
            elif str(step.get("detail") or "").startswith("Stopped before typing"):
                continue  # the focus click opened a dialog; no text was sent
            texts = [text]
        for text in texts:
            shown = _mask(ctx, text, VALUE_LIMIT)
            if shown:
                values.append({"step": step.get("step"), "value": shown})
    ran_fine = sum(1 for s in rows if s.get("ok"))
    checked: list[str] = []
    if succeeded:
        if done_checked is True:
            checked.append("A separate check agreed the task was done.")
        elif done_checked is False:
            checked.append("Nothing checked it. Operon itself said the task was done.")
        else:
            checked.append("No check was saved for this run.")
    else:
        checked.append("Not checked: the run did not finish the task.")
    if rows:
        checked.append(f"{ran_fine} of {len(rows)} steps ran without an error.")
    problems: list[str] = []
    why = _mask(ctx, failure_detail or "", 400)
    run_error = _comparable(ctx, why)  # the text as it is shown: a reason past its cut is not repeated there
    for step in rows:
        if step.get("ok") or step.get("action_type") in _NOT_AN_ACTION:
            continue
        reason = _mask(ctx, str(step.get("detail") or ""), VALUE_LIMIT)
        step_error = _comparable(ctx, step.get("detail"))
        if run_error and step_error and (step_error in run_error or run_error in step_error):
            reason = ""  # the run's own error is shown once, on its own (KAN-580)
        problems.append(f"Step {step.get('step')}: {step.get('label') or 'an action'}" + (f" ({reason})" if reason else " failed"))
    answer = _mask_lines(ctx, final_message or "", ANSWER_LIMIT)
    return {
        "done": done[:SUMMARY_ITEMS],
        "done_more": max(0, len(done) - SUMMARY_ITEMS),
        "values": values[:SUMMARY_ITEMS],
        "values_more": max(0, len(values) - SUMMARY_ITEMS),
        "checked": checked,
        "could_not": problems[:SUMMARY_ITEMS],
        "could_not_more": max(0, len(problems) - SUMMARY_ITEMS),
        "final_answer": answer,
        "why": why,
    }
