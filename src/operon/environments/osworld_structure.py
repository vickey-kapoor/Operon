"""Structure backend for an OSWorld VM (KAN-273 part B): ``read_controls`` / ``act_on_controls`` there.

``read()`` asks the VM server's ``GET /accessibility`` (OSWorld's pyatspi tree as ``{"AT": "<xml>"}``) and
keeps the visible, showing controls that can be used or carry a label. Bounds are screen pixels, the same
pixels as the VM's screenshot and the model's click coordinates. This reads the accessibility tree, so it
exists only behind ``OPERON_STRUCTURE`` or ``OPERON_STRUCTURE_READ`` (default off), like the other opt-in perception data.

``act()`` never sends input itself: it builds a plain CLICK or TYPE action and runs it through
``OSWorldExecutor.execute`` so the visual servo, the key checks and the secret-type rules still apply.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from defusedxml import ElementTree as DefusedET
from PIL import Image

from operon.agent.structure.backend import ActResult, RawControl, StructureSnapshot
from operon.agent.structure.runner import ACT_TIMEOUT_S
from operon.environments.osworld import type_seconds
from operon.models.policy import ActionType, AgentAction

if TYPE_CHECKING:
    from operon.environments.osworld import OSWorldExecutor

logger = logging.getLogger(__name__)

MAX_CONTROLS = 400
# Typing must end well inside the runner's act timeout, leaving room for the click, the settle and the screenshot.
TYPE_LIMIT_S = ACT_TIMEOUT_S / 2
MAX_XML_BYTES = 8_000_000
# The tree walk on the VM can take seconds; this is its own bound, apart from the 120 s action limit (KAN-266).
READ_TIMEOUT = httpx.Timeout(20.0, connect=5.0)

_INTERACTIVE = {
    "push-button": "button", "toggle-button": "button", "button": "button",
    "entry": "textbox", "password-text": "textbox", "spin-button": "textbox", "text-box": "textbox",
    "check-box": "checkbox", "check-menu-item": "checkbox",
    "radio-button": "radio", "radio-menu-item": "radio",
    "link": "link", "combo-box": "combobox",
    "menu-item": "menuitem", "menu": "menuitem", "page-tab": "tab", "slider": "slider",
    "list-item": "listitem", "tree-item": "listitem",
}
_STATIC = {"label": "label", "heading": "heading", "table-cell": "cell", "cell": "cell", "table-column-header": "header"}
_ANCESTORS = 3  # the nearest named ancestors that join a handle as extra identity
_WINDOWS = {"frame", "dialog", "window", "alert", "file-chooser"}
_DOCTYPE = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_STATE_NS = "uri:deskat:state.at-spi.gnome.org"
_PAIR = re.compile(r"-?\d+")


class StructureUnavailable(RuntimeError):
    """The VM cannot give a control list; the message goes back to the model as the tool's failure."""


def _local(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def _pair(text: str | None) -> tuple[int, int] | None:
    found = _PAIR.findall(text or "")
    return (int(found[0]), int(found[1])) if len(found) >= 2 else None


def _clip(text: str | None) -> str:
    return " ".join((text or "").split())


def parse_tree(xml: str, *, screen: tuple[int, int] | None = None) -> StructureSnapshot:
    """The controls in an AT-SPI tree as ``StructureSnapshot``. ``screen`` (width, height) drops controls
    whose centre is off the screen; without it only zero-size and negative-corner controls are dropped."""
    raw = xml.encode("utf-8")
    if len(raw) > MAX_XML_BYTES:
        raise StructureUnavailable(f"the accessibility tree is too large ({len(raw)} bytes)")
    if _DOCTYPE.search(raw):
        raise StructureUnavailable("the accessibility tree holds a DOCTYPE or ENTITY, so it was not parsed")
    try:
        root = DefusedET.fromstring(raw)
    except (DefusedET.ParseError, ValueError) as exc:  # defusedxml refuses entities
        raise StructureUnavailable(f"the accessibility tree is not valid XML: {exc}") from None

    found: list[tuple[RawControl, bool, int | None]] = []  # (control, interactive, its window's index)
    wins: list[_Window] = []

    def visit(node: Any, path: str, app: str, depth: int, ancestors: tuple[str, ...] = (),
              win: int | None = None) -> None:
        counts: dict[str, int] = {}
        for child in node:
            tag = _local(child.tag)
            index = counts.get(tag, 0)
            counts[tag] = index + 1
            attrs = {_local(k): v for k, v in child.attrib.items()}
            if _hidden(child, attrs):
                continue  # nothing below a hidden node is on screen
            child_path = f"{path}/{tag}[{index}]"
            child_app = app
            name = _clip(attrs.get("name"))  # the FULL name: the trust gates match phrases anywhere in it
            if depth == 0 and tag == "application":
                child_app = name
            child_win = win
            if tag in _WINDOWS:
                at, size = _pair(attrs.get("screencoord")), _pair(attrs.get("size"))
                rect = (*at, *size) if at is not None and size is not None else None
                wins.append(_Window(f"{app}:{name}", attrs.get("active") == "true", tag != "window", rect))
                child_win = len(wins) - 1
            # GTK and LibreOffice give many editable fields the plain "text" role; only an editable one is a text field.
            kind = "entry" if tag == "text" and attrs.get("editable") == "true" else tag
            control = _control(child, kind, attrs, name, child_path, screen, ancestors)
            if control is not None:
                found.append((control, kind in _INTERACTIVE, win))
            near = (*ancestors, f"{tag}:{name[:30]}")[-_ANCESTORS:] if name else ancestors
            visit(child, child_path, child_app, depth + 1, near, child_win)

    visit(root, _local(root.tag), "", 0)
    # AT-SPI's "showing" does not mean unobscured: a window behind the active one still lists its controls, at
    # the same pixels as the active window's. A click there would land in the covering window, so a control of a
    # frame or dialog that is not active is dropped when its centre lies inside an active window. Plain "window"
    # nodes (popup menus, tooltips) are never active and open on top, so they are kept.
    active = [w.rect for w in wins if w.active and w.rect is not None]
    kept = [(c, i) for c, i, w in found if not (active and w is not None and _covered(c, wins[w], active))]
    interactive = [c for c, i in kept if i]
    static = [c for c, i in kept if not i]
    controls = interactive[:MAX_CONTROLS]
    controls += static[: MAX_CONTROLS - len(controls)]
    truncated = len(interactive) + len(static) > len(controls)
    # Which window is active is part of the window, so bringing another window forward makes old handles stale.
    windows = {w.key + ("*" if w.active else "") for w in wins}
    # A handle names a position, so a row removed, added, reordered or renamed would let an old handle resolve to
    # a different control with the same label. The digest of every kept control's handle (role, name, tree path and
    # named ancestors; never values or states, so typing and focus do not count) makes any such change a
    # "window changed": the model reads again.
    layout = hashlib.sha256("\n".join(c.handle for c in controls).encode("utf-8")).hexdigest()[:12]
    return StructureSnapshot("|".join(sorted(windows)) + "#" + layout, tuple(controls), truncated)


@dataclass(frozen=True)
class _Window:
    key: str
    active: bool
    stacks: bool  # a frame, dialog, alert or file chooser: one that another window can cover
    rect: tuple[int, ...] | None


def _covered(control: RawControl, window: _Window, active: list[tuple[int, ...]]) -> bool:
    if window.active or not window.stacks or control.bounds is None:
        return False
    x, y, w, h = control.bounds
    cx, cy = x + w // 2, y + h // 2
    return any(ax <= cx < ax + aw and ay <= cy < ay + ah for ax, ay, aw, ah in active)


def _hidden(node: Any, attrs: dict[str, str]) -> bool:
    """Explicit "false" hides a node. The OSWorld server writes only present states (all "true"), so a node that
    carries AT-SPI state attributes but neither showing nor visible "true" is hidden too; a node with no state
    attributes says nothing about it."""
    if attrs.get("showing") == "false" or attrs.get("visible") == "false":
        return True
    if "true" in (attrs.get("showing"), attrs.get("visible")):
        return False
    return any(k.startswith("{" + _STATE_NS + "}") for k in node.attrib)


def _lacks_enabled(node: Any, attrs: dict[str, str]) -> bool:
    """The OSWorld server writes only the states that are present (all "true"), so a disabled control simply has
    no enabled/sensitive. That counts only for a node that carries AT-SPI state attributes at all; a node with
    none says nothing about its state."""
    if "true" in (attrs.get("enabled"), attrs.get("sensitive")):
        return False
    return any(k.startswith("{" + _STATE_NS + "}") for k in node.attrib)


def _control(node: Any, tag: str, attrs: dict[str, str], name: str, path: str,
             screen: tuple[int, int] | None, ancestors: tuple[str, ...] = ()) -> RawControl | None:
    role = _INTERACTIVE.get(tag) or _STATIC.get(tag)
    if role is None:
        return None
    if not name and tag in _STATIC:
        name = _clip(node.text)
    if tag in _STATIC and not name:
        return None  # a static item counts only when it carries a label
    at, size = _pair(attrs.get("screencoord")), _pair(attrs.get("size"))
    if at is None or size is None or size[0] <= 0 or size[1] <= 0:
        return None
    x, y = at
    w, h = size
    if x + w <= 0 or y + h <= 0:
        return None
    if screen is not None and not (0 <= x + w // 2 < screen[0] and 0 <= y + h // 2 < screen[1]):
        return None
    states = []
    if tag == "password-text":
        states.append("password")  # its role reads "textbox": what is typed here is private (KAN-552)
    if attrs.get("focused") == "true":
        states.append("focused")
    if attrs.get("checked") == "true":
        states.append("checked")
    if attrs.get("selected") == "true":
        states.append("selected")
    if attrs.get("expanded") == "true":
        states.append("expanded")
    if attrs.get("enabled") == "false" or attrs.get("sensitive") == "false" or _lacks_enabled(node, attrs):
        states.append("disabled")
    value = None
    if tag in _INTERACTIVE and tag != "password-text":  # a password's content is never read out
        # Uncut and un-joined: the runner masks stored secrets before it joins and cuts.
        raw = attrs.get("value") or (node.text if role in ("textbox", "combobox") else "") or ""
        value = raw if raw.strip() else None
    return RawControl(handle="|".join((role, name[:60], path, *ancestors)), role=role, name=name, value=value,
                      states=tuple(states), bounds=(x, y, w, h))


class OSWorldStructureBackend:
    """``StructureBackend`` over an ``OSWorldExecutor``'s HTTP client."""

    def __init__(self, executor: OSWorldExecutor) -> None:
        self._executor = executor
        # Side channel for ToolExecutor: the newest after-screenshot of this tool call (ActResult has no field for it).
        self.last_artifact_path: str | None = None

    def _screen_size(self) -> tuple[int, int] | None:
        png = getattr(self._executor, "_seen_png", None)
        if not png:
            return None
        try:
            with Image.open(io.BytesIO(png)) as image:
                return image.size
        except Exception:  # only narrows the filter
            return None

    async def read(self) -> StructureSnapshot:
        try:
            response = await self._executor._http().get("/accessibility", timeout=READ_TIMEOUT)
        except httpx.HTTPError as exc:
            raise StructureUnavailable(f"the OSWorld VM gave no accessibility tree ({type(exc).__name__}: {exc})") from None
        if response.status_code in (404, 405, 501):
            raise StructureUnavailable("the OSWorld VM has no /accessibility endpoint; use the screenshot")
        if response.status_code != 200:
            raise StructureUnavailable(f"the OSWorld VM's /accessibility answered {response.status_code}")
        try:
            body = response.json()
        except ValueError:
            raise StructureUnavailable("the OSWorld VM's /accessibility answer was not JSON") from None
        tree = body.get("AT") if isinstance(body, dict) else None
        if not isinstance(tree, str):
            raise StructureUnavailable("the OSWorld VM's /accessibility answer had no tree")
        if not tree.strip():
            return StructureSnapshot("", ())
        return parse_tree(tree, screen=self._screen_size())

    async def act(self, control: RawControl, op: str, value: str | None) -> ActResult:
        if control.bounds is None:
            return ActResult(False, "the control has no position on screen")
        bx, by, bw, bh = control.bounds
        x, y = bx + bw // 2, by + bh // 2
        if op == "type" and control.role != "textbox":
            # A TYPE clicks first, so typing "into" a button would press it without the click's risk checks.
            return ActResult(False, "not an editable field; use click for this control")
        if op == "type" and type_seconds(value or "") > TYPE_LIMIT_S:
            # The runner's timeout cancels the wait, not the VM's command, which would keep typing after
            # the step was reported as timed out.
            return ActResult(False, "too long to type in one control action; use the type action for this text")
        if op == "type":
            # One atomic TYPE (focus and type together), like the model's own type action.
            action = AgentAction(action_type=ActionType.TYPE, x=x, y=y, text=value or "")
        else:  # click and select: press the control's centre; the visual servo runs inside execute()
            action = AgentAction(action_type=ActionType.CLICK, x=x, y=y)
        result, sent = await self._executor.execute_with_input(action)
        shot = result.artifact_path
        if shot:  # keep only the newest after-screenshot of a multi-control call
            old = self.last_artifact_path
            if old and old != shot:
                try:
                    Path(old).unlink(missing_ok=True)
                except OSError as exc:  # the input was sent: a clean-up that fails does not fail the control
                    logger.warning("Could not remove an old screenshot: %s", type(exc).__name__)
            self.last_artifact_path = shot
        if not result.success:
            # KAN-439: sent and not confirmed, unless the detail can say how far a long text got.
            return ActResult(False, result.detail, uncertain=sent and not (result.typed_prefix_chars or 0) > 0)
        if op == "select":
            return ActResult(True, "clicked it; the option is not chosen by name, check the screenshot")
        return ActResult(True, f"{op} at ({x}, {y})")
