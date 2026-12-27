"""Runs ``read_controls`` and ``act_on_controls`` against a structure backend (KAN-270).

``read_controls`` numbers the controls a1, a2, ... and remembers them as the model's view.
``act_on_controls`` never trusts that view: before each control is acted on, the screen is
read again, and the control is looked up by its backend handle. If the window is not the
one the model looked at, or the control is gone, ambiguous or disabled, nothing is sent for
it and the model is told to read again. Typed text is never put in a result (it may be a
secret).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from operon.agent.structure import ACT_ON_CONTROLS, READ_CONTROLS
from operon.agent.structure.backend import (
    ASKED_AFTER_ACT,
    OPS,
    UNCERTAIN_ACT_NOTE,
    RawControl,
    StructureBackend,
    StructureSnapshot,
)
from operon.core.secret_text import (
    collapse_padded_entities,
    cut_without_fragment,
    deferred_cut,
    longest_secret,
    mark_private_step,
    mask_cards,
    masked_for_model,
    register_typed_secret,
    safe_end,
)
from operon.core.vault import has_placeholder
from operon.models.execution import ToolOutput
from operon.models.policy import ActionType, AgentAction

DEFAULT_CONTROLS = 150
MAX_CONTROLS = 400
MAX_ITEMS = 20
_VALUE_SHOWN = 80
_NAME_SHOWN = 80
# A text longer than this is masked only in part (a field value can be a whole document): half of it is kept, plus a
# margin of the other half or the longest encoded secret, whichever is more.
_MASK_WINDOW = 20_000
# A backend call is bounded so a hung driver cannot hold the step. A timed-out call is
# cancelled, but a backend must not rely on that for cleanup (see backend.py).
READ_TIMEOUT_S = 15.0
ACT_TIMEOUT_S = 20.0
_TIMED_OUT_UNCERTAIN = "timed out; the control may or may not have been acted on"
# A typed value shorter than this cannot be scrubbed from a note without garbling it.
_MIN_SCRUBBABLE = 4
_DONE_WORDS = {"click": "clicked", "type": "typed", "select": "selected"}
_HIDDEN_STATES = frozenset({"password", "protected", "secret"})

NOT_AVAILABLE = "not available on this screen, use the screenshot"
READ_AGAIN = "call read_controls again"


@dataclass(frozen=True)
class ControlRef:
    """One control the model named, as the last read_controls showed it."""

    id: str
    op: str
    role: str
    name: str
    # The typed text or the option to select. Judged by the gates, never shown or saved.
    value: str | None = field(default=None, repr=False)


class ControlAction(AgentAction):
    """A synthetic TOOL action naming one control, for the gates. Only the loop's gate code makes
    one, so a model's own call (plain ``AgentAction``) can never pass for one."""

    # Transient: the typed text, so the gates can judge it. Never dumped, shown or saved.
    typed_value: str | None = Field(default=None, exclude=True, repr=False)
    # The operator phrase the typed text matched (set by the loop), kept apart from ``text`` so a page
    # label that looks like the marker cannot fake or garble the display.
    typed_phrase: str | None = Field(default=None, exclude=True, repr=False)


# Asked before each control is acted on; returns why it must not run, or None.
ControlGate = Callable[[ControlRef], Awaitable[str | None]]


def _clean(text: str, limit: int, total: int | None = None) -> str:
    """``text`` on one line, cut for display. Never for the gates, which judge the full name. ``total`` is the true
    length when ``text`` is only the start of a longer one (KAN-464)."""
    raw = str(text)
    length = len(raw)
    total = length if total is None else total
    marker = deferred_cut("line", raw, limit, total, _MASK_WINDOW)  # on a guest, Operon cuts
    if marker is not None:
        return marker
    partial = length < total
    if partial or length > _MASK_WINDOW:
        raw = collapse_padded_entities(raw)  # so the margin below can bound an encoded secret
        margin = max(_MASK_WINDOW // 2, longest_secret())
        window = _MASK_WINDOW // 2 + margin
        if partial or len(raw) > window:
            masked = masked_for_model(raw[:window])
            # A secret across the window's end is left half, unmasked, in its last characters: never show those.
            head = masked[: max(0, len(masked) - margin)]
            line = " ".join(head.split())
            return line[: safe_end(line, limit - 1)] + "…"
    text = " ".join(raw.split())
    # The raw length: much whitespace before a secret must not let it through unmasked.
    if length <= limit:
        return text
    # Masked before the lines are joined too: joining changes a secret that holds repeated spaces or breaks.
    text = " ".join(masked_for_model(raw).split())
    return text if len(text) <= limit else text[: safe_end(text, limit - 1)] + "…"


def control_action(ref: ControlRef) -> ControlAction:
    """A synthetic TOOL action naming one control, for the trust gate. The typed value is
    never in its text: the gates judge the control (for ``select``, also the option, which is
    on the screen), and a typed value may be a secret."""
    # The FULL name: the gates match risk, deny and category phrases anywhere in it, so a
    # phrase past any display length must still be seen. Only display text is shortened.
    name = " ".join(str(ref.name).split())
    label = f'{ref.role} "{name}"' if name else ref.role
    args: dict[str, Any] = {"control": ref.id, "op": ref.op, "role": ref.role, "name": name}
    text = f"{ACT_ON_CONTROLS}: {ref.op} {ref.id} {label}"
    if ref.op == "select" and ref.value:
        option = " ".join(ref.value.split())
        args["option"] = option
        text += f' option "{option}"'
    return ControlAction(
        action_type=ActionType.TOOL,
        tool=ACT_ON_CONTROLS,
        tool_args=args,
        text=text,
        typed_value=ref.value if ref.op == "type" else None,
    )


def is_control_action(action: object) -> bool:
    """True for an action made by :func:`control_action` (one control, not a whole call)."""
    return isinstance(action, ControlAction) and isinstance(action.tool_args, dict) and "control" in action.tool_args


def hides_value(control: RawControl) -> bool:
    """A password or protected field: its content is never shown to the model."""
    return "password" in control.role.lower() or any(state.lower() in _HIDDEN_STATES for state in control.states)


def _format(control: RawControl, cid: str) -> str:
    line = f'{cid} {control.role}'
    if control.name:
        line += f' "{_clean(control.name, _NAME_SHOWN)}"'
    if control.states:
        line += f" [{','.join(control.states)}]"
    if control.value and not hides_value(control):
        line += f' value="{_clean(control.value, _VALUE_SHOWN)}"'
    if control.bounds:
        line += " (" + ",".join(str(int(n)) for n in control.bounds) + ")"
    if control.options:
        line += " options: " + " | ".join(_clean(o, 40) for o in control.options[:20])
        if len(control.options) > 20:
            line += f" | ... {len(control.options) - 20} more"
    return line


@dataclass
class _View:
    window: str
    controls: dict[str, RawControl]


class _TimedOut(Exception):
    """A backend call outlasted its bound; the message goes back to the model."""


class _Refused(Exception):
    """The call or item cannot run; the message goes back to the model."""


class StructureRunner:
    def __init__(self, backend_getter: Callable[[], StructureBackend | None]) -> None:
        self._backend_getter = backend_getter
        self._views: dict[str, _View] = {}

    def forget(self, run_id: str | None) -> None:
        self._views.pop(run_id or "", None)

    def referenced(self, run_id: str | None, args: dict[str, Any] | None) -> list[ControlRef]:
        """The controls an ``act_on_controls`` call names that the model's last view knows,
        without reading the screen. Used to show the gates what the call touches."""
        view = self._views.get(run_id or "")
        items = (args or {}).get("actions")
        if view is None or not isinstance(items, list):
            return []
        refs: list[ControlRef] = []
        for item in items[:MAX_ITEMS]:
            if not isinstance(item, dict):
                continue
            cid, op = item.get("id"), item.get("op")
            cid = cid.strip() if isinstance(cid, str) else None
            control = view.controls.get(cid) if cid else None
            value = item.get("value")
            if control is not None and cid and isinstance(op, str):
                refs.append(ControlRef(cid, op, control.role, control.name, value if isinstance(value, str) else None))
        return refs

    async def run(
        self, name: str, args: dict[str, Any] | None, run_id: str | None = None, gate: ControlGate | None = None
    ) -> ToolOutput:
        args = args or {}
        backend = self._backend_getter()
        if backend is None:
            return ToolOutput(tool=name, ok=False, output=f"{name} is {NOT_AVAILABLE}.")
        try:
            if name == READ_CONTROLS:
                return ToolOutput(tool=name, ok=True, output=await self._read(backend, args, run_id or ""))
            if name == ACT_ON_CONTROLS:
                ok, text = await self._act(backend, args, run_id or "", gate)
                return ToolOutput(tool=name, ok=ok, output=text)
        except _Refused as exc:
            return ToolOutput(tool=name, ok=False, output=f"{name} {exc}")
        except Exception as exc:  # a backend failure is the model's answer, not a crash
            return ToolOutput(tool=name, ok=False, output=cut_without_fragment(f"{name} failed: {type(exc).__name__}: {exc}", 300))
        return ToolOutput(tool=name, ok=False, output=f"There is no tool named {name}.")

    async def _read(self, backend: StructureBackend, args: dict[str, Any], run_id: str) -> str:
        limit = args.get("max_controls", DEFAULT_CONTROLS)
        if limit is None:
            limit = DEFAULT_CONTROLS
        if isinstance(limit, float) and limit.is_integer():
            limit = int(limit)  # a JSON number such as 150.0
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise _Refused("needs 'max_controls' as a whole number of 1 or more")
        limit = min(limit, MAX_CONTROLS)
        try:
            snapshot = await asyncio.wait_for(backend.read(), READ_TIMEOUT_S)
        except TimeoutError:
            raise _Refused("timed out reading the screen; use the screenshot or try again") from None
        shown = snapshot.controls[:limit]
        controls = {f"a{i}": control for i, control in enumerate(shown, start=1)}
        self._views[run_id] = _View(snapshot.window, controls)
        if not shown:
            return "No controls found on this screen. Use the screenshot."
        lines = [_format(control, cid) for cid, control in controls.items()]
        cut = len(snapshot.controls) - len(shown)
        if cut > 0:
            lines.append(f"[cut: {cut} more controls not shown; pass a larger max_controls or use the screenshot]")
        elif snapshot.truncated:
            lines.append("[the list is incomplete: the screen has more controls than the backend returned]")
        return "\n".join(lines)

    @staticmethod
    def _validate(args: dict[str, Any], view: _View | None) -> list[tuple[str, str, str | None]]:
        items = args.get("actions")
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
            raise _Refused(f"needs 'actions' as a list of 1 to {MAX_ITEMS} items")
        parsed: list[tuple[str, str, str | None]] = []
        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                raise _Refused(f"item {index} must be an object with id, op and value")
            cid, op, value = item.get("id"), item.get("op"), item.get("value")
            if not isinstance(cid, str) or not cid.strip():
                raise _Refused(f"item {index} needs 'id' as text such as a1")
            if op not in OPS:
                raise _Refused(f"item {index} needs 'op' to be one of {', '.join(OPS)}")
            # An empty value is allowed for type (the backend decides whether that clears the field).
            if op == "select" and (not isinstance(value, str) or value == ""):
                raise _Refused(f"item {index} ({cid} {op}) needs 'value' as text")
            if op == "type" and not isinstance(value, str):
                raise _Refused(f"item {index} ({cid} {op}) needs 'value' as text")
            if op == "click" and value is not None:
                raise _Refused(f"item {index} ({cid} click) must not carry a 'value'; leave it out. Nothing was done")
            if value is not None and not isinstance(value, str):
                raise _Refused(f"item {index} ({cid}) 'value' must be text")
            if has_placeholder(value):
                # The tool layer has no vault: typing the placeholder as-is would put the
                # words {{secret:NAME}} in the field. Nothing was done.
                raise _Refused(
                    f"item {index} ({cid}) puts a secret placeholder in a control, which is not supported. "
                    "Nothing was done. Use the normal type action on the field (its position is in the list from read_controls)"
                )
            parsed.append((cid.strip(), op, value))
        if view is None:
            raise _Refused(f"has no list to use yet: {READ_AGAIN} first. Nothing was done")
        for cid, _op, _value in parsed:
            if cid not in view.controls:
                raise _Refused(f"{cid} is not in the last read_controls list: {READ_AGAIN}. Nothing was done")
        return parsed

    async def _act(
        self, backend: StructureBackend, args: dict[str, Any], run_id: str, gate: ControlGate | None
    ) -> tuple[bool, str]:
        view = self._views.get(run_id)
        items = self._validate(args, view)
        assert view is not None
        lines: list[str] = []
        failure: str | None = None
        for index, (cid, op, value) in enumerate(items):
            try:
                problem, control = await self._item_problem(backend, view, cid, op, value, gate)
                if problem is None and control is not None:
                    if op == "type" and isinstance(value, str) and hides_value(control):
                        register_typed_secret(value)  # KAN-553: a password field, so no record keeps it
                    elif op == "type" and isinstance(value, str) and mask_cards(value) != value:
                        mark_private_step()  # KAN-552: a card number is on screen
                    try:
                        result = await asyncio.wait_for(backend.act(control, op, value), ACT_TIMEOUT_S)
                    except TimeoutError:
                        raise _TimedOut(
                            f"{_TIMED_OUT_UNCERTAIN} (outcome uncertain). "
                            f"{READ_AGAIN} and check the screenshot before trying again"
                        ) from None
                    # An uncertain failure is told in Operon's own words, never the backend's: scrubbing
                    # would drop the warning for a short typed value.
                    uncertain = result.uncertain and not result.ok
                    result_note = UNCERTAIN_ACT_NOTE if uncertain else _scrub(result.note, value)
                    if not result.ok and result.note.endswith(f", {ASKED_AFTER_ACT}"):
                        # Operon's own words too: scrubbing a short typed value would lose that it was acted on.
                        result_note = f"{_DONE_WORDS[op]}, {ASKED_AFTER_ACT}"
                    if result.ok:
                        lines.append(f"{cid} {op}: ok" + (f" - {result_note}" if result_note else ""))
                        continue
                    problem = result_note or "the backend could not do it"
            except _TimedOut as exc:
                problem = str(exc)
            except Exception as exc:  # one item's failure must not lose the lines already earned
                problem = _scrub(f"{type(exc).__name__}: {exc}", value)
            failure = problem
            lines.append(f"{cid} {op}: FAILED - {problem}")
            rest = [c for c, _o, _v in items[index + 1:]]
            if rest:
                lines.append(f"Not run: {', '.join(rest)}.")
            break
        lines.append(await self._after(backend, view, run_id))
        return failure is None, "\n".join(lines)

    async def _item_problem(
        self, backend: StructureBackend, view: _View, cid: str, op: str, value: str | None, gate: ControlGate | None
    ) -> tuple[str | None, RawControl | None]:
        """Re-read the screen: ``(why cid must not be acted on, None)`` or ``(None, the control as it is now)``."""
        try:
            snapshot = await asyncio.wait_for(backend.read(), READ_TIMEOUT_S)
        except TimeoutError:
            return f"timed out reading the screen; nothing was sent. {READ_AGAIN}", None
        if snapshot.window != view.window:
            return f"the window changed since your last read_controls; nothing was sent. {READ_AGAIN}", None
        wanted = view.controls[cid]
        matches = [c for c in snapshot.controls if c.handle == wanted.handle]
        if not matches:
            return f"{cid} is no longer on the screen; nothing was sent. {READ_AGAIN}", None
        if len(matches) > 1:
            return f"{cid} matches more than one control now; nothing was sent. {READ_AGAIN}", None
        control = matches[0]
        if (control.role, control.name) != (wanted.role, wanted.name):
            # Same handle, different control (a reorder, a relabel): the model chose another one.
            return f"{cid} changed since your last read_controls; nothing was sent. {READ_AGAIN}", None
        if "disabled" in control.states:
            return f"{cid} is disabled; nothing was sent. Use the screenshot to see why", None
        if gate is None:
            return f"no gate available to check {cid}; nothing was sent", None  # fail closed
        blocked = await gate(ControlRef(cid, op, control.role, control.name, value))
        if blocked is not None:
            return f"{blocked}; nothing was sent for {cid}", None
        return None, control

    async def _after(self, backend: StructureBackend, view: _View, run_id: str) -> str:
        """One line on what changed. A changed window makes the model's ids stale."""
        try:
            snapshot: StructureSnapshot | None = await asyncio.wait_for(backend.read(), READ_TIMEOUT_S)
        except Exception:  # only feeds a note
            snapshot = None
        if snapshot is None:
            self._views.pop(run_id, None)
            return f"Could not read the screen afterwards; {READ_AGAIN} before acting."
        if snapshot.window != view.window:
            self._views.pop(run_id, None)
            return f"Window changed: yes. {len(snapshot.controls)} controls now; the old ids are stale, {READ_AGAIN}."
        return f"Window changed: no. {len(snapshot.controls)} controls now; the ids from your last read still apply."


def requested_items(args: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The actions an ``act_on_controls`` call asked for."""
    requested = (args or {}).get("actions")
    return [item for item in requested if isinstance(item, dict)] if isinstance(requested, list) else []


def failed_item_index(items: list[dict[str, Any]], output: str) -> int | None:
    """The item of a failed controls call that the runner answered FAILED, or None when it names none.

    It answers ``<id> <op>: ok`` or ``<id> <op>: FAILED - ...`` per item, in order, and stops at the first
    failure. Only lines that match the items from the start count, so page text further down cannot."""
    for index, (item, line) in enumerate(zip(items, output.split("\n"))):
        head = f"{str(item.get('id', '')).strip()} {item.get('op')}: "
        if line.startswith(head + "FAILED - "):
            return index
        if not line.startswith(head + "ok"):
            break
    return None


def failed_item_uncertain(output: str, index: int) -> bool:
    """Whether the FAILED line of item ``index`` says the control may have been acted on all the same."""
    line = output.split("\n")[index]
    return UNCERTAIN_ACT_NOTE in line or _TIMED_OUT_UNCERTAIN in line


def failed_item_asked(output: str, index: int) -> bool:
    """Whether item ``index`` WAS acted on and only then stopped the call: the page asked a question."""
    return output.split("\n")[index].endswith(f", {ASKED_AFTER_ACT}")


def _scrub(note: str, value: str | None) -> str:
    """A backend's note with any typed text taken out: it may be a secret."""
    # Take the value out of the whole original text first (as typed, then in its
    # whitespace-normalised form), and only then tidy and shorten: shortening first could
    # cut the value in half and leave a prefix of it behind.
    note = str(note)
    if value and len(value.strip()) < _MIN_SCRUBBABLE:
        # Too short to take out of a sentence without garbling it ("a" would hit every word).
        return "details left out"
    if value and value.strip():
        note = re.sub(re.escape(value), "[text]", note, flags=re.IGNORECASE)
        note = " ".join(note.split())
        squeezed = " ".join(value.split())
        if squeezed:
            note = re.sub(re.escape(squeezed), "[text]", note, flags=re.IGNORECASE)
    return _clean(note, 200)
