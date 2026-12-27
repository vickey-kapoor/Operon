#!/usr/bin/python3
"""Linux accessibility-tree helper for the structure backend (KAN-272).

Runs with the SYSTEM python (python3-gi and gir1.2-atspi-2.0 live there; the project venv
cannot import ``gi``), so it uses the standard library and PyGObject only and never imports
``operon``. ``gi`` is imported lazily inside ``main`` so the pure functions below test anywhere.

    atspi_helper.py read                      -> {"window", "controls", "truncated", "error"?}
    atspi_helper.py act <handle> <op> [value] -> {"ok", "note"}

It prints one JSON object and nothing else. A handle is the control's own object id (bus
name + object path, not its place in the tree) plus role and name (":1.5/org/a11y/atspi/accessible/9|button|Save");
``act`` finds that object and refuses when it is gone or its role or name changed.
"""

from __future__ import annotations

import json
import sys
from typing import Any

MAX_CONTROLS = 150
MAX_VISITED = 6000
MAX_DEPTH = 40

# AT-SPI role nick -> plain role word. Anything not listed is not a control.
ROLE_WORDS = {
    "push-button": "button",
    "toggle-button": "button",
    "check-box": "checkbox",
    "radio-button": "radio",
    "text": "textbox",
    "entry": "textbox",
    "password-text": "textbox",
    "combo-box": "combobox",
    "list-item": "listitem",
    "menu-item": "menuitem",
    "check-menu-item": "menuitem",
    "radio-menu-item": "menuitem",
    "page-tab": "tab",
    "link": "link",
    "slider": "slider",
    "spin-button": "spinbutton",
    "table-cell": "cell",
}
NAMED_ONLY = {"cell", "listitem"}  # too many unlabelled ones to be useful
OPTION_ROLES = {"list-item", "menu-item", "check-menu-item", "radio-menu-item"}


class MayHaveActed(Exception):
    """The acting accessibility call failed after it was sent, so the control may have been acted on."""


def parse_handle(handle: str) -> tuple[str, str, str] | None:
    """(object id, role, name). The id is the accessibility object's own identity, never its
    position, so a reordered or shortened list cannot make a handle point at another control."""
    parts = handle.split("|", 2)
    if len(parts) != 3 or not parts[0]:
        return None
    return parts[0], parts[1], parts[2]


def build_handle(ident: str, role: str, name: str) -> str:
    return ident + "|" + role + "|" + name


def window_fingerprint(app: str, title: str, path: list[int]) -> str:
    return f"{app} | {title} | {'/'.join(str(p) for p in path)}"


def _control(node: Any, path: list[int], role: str, name: str) -> dict[str, Any]:
    st = node.states()
    states = []
    for s in ("focused", "checked", "expanded", "selected", "editable"):
        if s in st:
            states.append(s)
    if "enabled" not in st:
        states.append("disabled")
    password = node.raw_role() == "password-text"
    if password:
        states.append("password")  # KAN-553: what is typed into it is masked in every record
    value = None if password else node.value()
    options = list(node.options()) if role in ("combobox", "listitem") or node.raw_role() == "list" else []
    b = node.bounds()
    return {
        "handle": build_handle(node.ident(), role, name),
        "role": role,
        "name": name,
        "value": value,
        "states": states,
        "bounds": list(b) if b else None,
        "options": options,
    }


def collect_controls(
    window: Any, window_path: list[int], cap: int = MAX_CONTROLS
) -> tuple[list[dict[str, Any]], bool]:
    """Walk ``window``'s subtree and return (controls, truncated). Plain node objects only."""
    out: list[dict[str, Any]] = []
    visited = 0
    truncated = False

    def walk(node: Any, path: list[int], depth: int) -> None:
        nonlocal visited, truncated
        if truncated or depth > MAX_DEPTH:
            return
        visited += 1
        if visited > MAX_VISITED:
            truncated = True
            return
        st = node.states()
        if "showing" not in st or "visible" not in st:
            return  # an invisible node hides its subtree too
        role = ROLE_WORDS.get(node.raw_role())
        name = (node.name() or "").strip()
        if role is not None and not (role in NAMED_ONLY and not name):
            if len(out) >= cap:
                truncated = True
                return
            out.append(_control(node, path, role, name))
        for i, child in enumerate(node.children()):
            walk(child, [*path, i], depth + 1)

    walk(window, window_path, 0)
    return out, truncated


def focus_needs_masking(root: Any) -> bool:
    """Whether the focused node is a password field (KAN-553). Bounded, like the other walks."""
    visited = 0
    stack = [root]
    while stack and visited < MAX_VISITED:
        node = stack.pop()
        visited += 1
        st = node.states()
        if "focused" in st and node.raw_role() == "password-text":
            return True
        # An application or desktop node has no SHOWING state, so walk on through it.
        stack.extend(node.children())
    return False


def find_by_ident(root: Any, ident: str) -> Any | None:
    """The node whose object id is ``ident``, searching the whole tree (bounded), else None."""
    visited = 0
    stack = [root]
    while stack:
        node = stack.pop()
        visited += 1
        if visited > MAX_VISITED * 4:
            return None
        if node is not root and node.ident() == ident:
            return node
        stack.extend(node.children())
    return None


def perform(root: Any, handle: str, op: str, value: str | None) -> dict[str, Any]:
    """Find the control ``handle`` names by its object id and act. Refuses when it is gone or
    its role or name changed."""
    parsed = parse_handle(handle)
    if parsed is None:
        return {"ok": False, "note": "bad control handle"}
    ident, role, name = parsed
    node = find_by_ident(root, ident)
    if node is None:
        return {"ok": False, "note": "the control is gone"}
    if ROLE_WORDS.get(node.raw_role()) != role or (node.name() or "").strip() != name:
        return {"ok": False, "note": "the control changed; read the controls again"}
    try:
        if op == "click":
            ok = node.click()
            return {"ok": ok, "note": "clicked" if ok else "the control cannot be clicked"}
        if op == "type":
            if value is None:
                return {"ok": False, "note": "no text given"}
            ok = node.type_text(value)
            return {"ok": ok, "note": "typed" if ok else "the control is not editable"}
        if op == "select":
            if value is None:
                return {"ok": False, "note": "no option given"}
            ok = node.select(value)
            return {"ok": ok, "note": "selected" if ok else "no such option"}
    except MayHaveActed:
        # None of the words agent/channels.py reads as "did not run" (KAN-435).
        return {"ok": False, "uncertain": True, "note": (
            "the accessibility call failed after it was sent and the control may have been acted on. "
            "Read the controls again and check the screenshot before trying again"
        )}
    return {"ok": False, "note": f"unknown op {op}"}


def pick_windows(apps: list[Any]) -> list[tuple[Any, list[int], str]]:
    """Candidate windows: the active ones when any are, else the showing ones. The window
    manager reports its own window as active too (KAN-272, seen in the desktop container),
    so the caller keeps the candidate with the most controls: (window, path, app name)."""
    active, showing = [], []
    for i, app in enumerate(apps):
        for j, win in enumerate(app.children()):
            st = win.states()
            entry = (win, [i, j], app.name() or "")
            if "active" in st:
                active.append(entry)
            elif "showing" in st:
                showing.append(entry)
    return active or showing


def read_snapshot(root: Any) -> dict[str, Any]:
    best = None
    for win, path, app in pick_windows(root.children()):
        controls, truncated = collect_controls(win, path)
        if best is None or len(controls) > len(best[3]):
            best = (win, path, app, controls, truncated)
    if best is None:
        return {"window": "no-accessibility-tree", "controls": [], "truncated": False,
                "error": "no window with an accessibility tree"}
    win, path, app, controls, truncated = best
    return {
        "window": window_fingerprint(app, (win.name() or "").strip(), path),
        "controls": controls,
        "truncated": truncated,
    }


# ── real AT-SPI adapter (needs gi; built only in main) ─────────────


def _make_adapter(Atspi: Any) -> Any:
    class AtspiNode:
        def __init__(self, acc: Any) -> None:
            self.acc = acc

        def ident(self) -> str:
            # The object's own identity (bus name + object path), not its position in the tree.
            try:
                return f"{self.acc.app.bus_name}{self.acc.path}"
            except Exception:
                return ""

        def raw_role(self) -> str:
            try:
                return str(self.acc.get_role().value_nick)
            except Exception:
                return ""

        def name(self) -> str:
            try:
                return str(self.acc.get_name() or "")
            except Exception:
                return ""

        def children(self) -> list[Any]:
            try:
                n = self.acc.get_child_count()
                kids = [self.acc.get_child_at_index(i) for i in range(n)]
            except Exception:
                return []
            return [AtspiNode(k) if k is not None else _NullNode() for k in kids]

        def states(self) -> set[str]:
            names = {
                "showing": Atspi.StateType.SHOWING, "visible": Atspi.StateType.VISIBLE,
                "enabled": Atspi.StateType.ENABLED, "focused": Atspi.StateType.FOCUSED,
                "checked": Atspi.StateType.CHECKED, "expanded": Atspi.StateType.EXPANDED,
                "selected": Atspi.StateType.SELECTED, "editable": Atspi.StateType.EDITABLE,
                "active": Atspi.StateType.ACTIVE,
            }
            try:
                ss = self.acc.get_state_set()
                return {k for k, v in names.items() if ss.contains(v)}
            except Exception:
                return set()

        def bounds(self) -> tuple[int, int, int, int] | None:
            try:
                r = self.acc.get_component_iface().get_extents(Atspi.CoordType.SCREEN)
                return (int(r.x), int(r.y), int(r.width), int(r.height))
            except Exception:
                return None

        def value(self) -> str | None:
            try:
                t = self.acc.get_text_iface()
                if t is not None:
                    return str(Atspi.Text.get_text(t, 0, Atspi.Text.get_character_count(t)))
                v = self.acc.get_value_iface()
                if v is not None:
                    return str(Atspi.Value.get_current_value(v))
            except Exception:
                pass
            return None

        def options(self) -> list[str]:
            found: list[str] = []

            def walk(n: AtspiNode, depth: int) -> None:
                if depth > 3 or len(found) >= 50:
                    return
                for c in n.children():
                    if c.raw_role() in OPTION_ROLES and c.name():
                        found.append(c.name())
                    walk(c, depth + 1)

            walk(self, 0)
            return found

        def click(self) -> bool:
            try:
                a = self.acc.get_action_iface()
                if a is not None and a.get_n_actions() > 0:
                    try:
                        return bool(Atspi.Action.do_action(a, 0))
                    except Exception as exc:  # a lost D-Bus reply: the action may have happened
                        raise MayHaveActed from exc
                # No action on this control: say so, and the model clicks the pixels instead. A mouse
                # click made here would skip the desktop click gate (visual servo, monitor bounds).
                return False
            except MayHaveActed:
                raise
            except Exception:
                return False

        def type_text(self, text: str) -> bool:
            try:
                e = self.acc.get_editable_text_iface()
                if e is None:
                    return False
                c = self.acc.get_component_iface()
                if c is not None:
                    c.grab_focus()
                try:
                    return bool(Atspi.EditableText.set_text_contents(e, text))
                except Exception as exc:
                    raise MayHaveActed from exc
            except MayHaveActed:
                raise
            except Exception:
                return False

        def select(self, option: str) -> bool:
            def find(n: AtspiNode, depth: int) -> Any:
                if depth > 3:
                    return None
                for c in n.children():
                    if c.raw_role() in OPTION_ROLES and c.name() == option:
                        return c
                    hit = find(c, depth + 1)
                    if hit is not None:
                        return hit
                return None

            try:
                target = find(self, 0)
                if target is None:
                    return False
                parent = target.acc.get_parent()
                sel = parent.get_selection_iface() if parent is not None else None
                if sel is not None:
                    index = target.acc.get_index_in_parent()
                    try:
                        return bool(Atspi.Selection.select_child(sel, index))
                    except Exception as exc:
                        raise MayHaveActed from exc
                return target.click()
            except MayHaveActed:
                raise
            except Exception:
                return False

    class _NullNode(AtspiNode):
        def __init__(self) -> None:
            pass

        def ident(self) -> str:
            return ""

        def raw_role(self) -> str:
            return ""

        def name(self) -> str:
            return ""

        def children(self) -> list[Any]:
            return []

        def states(self) -> set[str]:
            return set()

    return AtspiNode


def main(argv: list[str]) -> int:
    try:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
    except Exception as exc:
        _print({"window": "no-accessibility-tree", "controls": [], "truncated": False,
                "error": f"AT-SPI is not available: {exc}", "ok": False, "note": "AT-SPI is not available"})
        return 0
    Node = _make_adapter(Atspi)
    try:
        Atspi.init()
        root = Node(Atspi.get_desktop(0))
        if len(argv) >= 2 and argv[1] == "focused":
            _print({"mask": focus_needs_masking(root)})
        elif len(argv) >= 2 and argv[1] == "read":
            _print(read_snapshot(root))
        elif len(argv) >= 4 and argv[1] == "act":
            _print(perform(root, argv[2], argv[3], argv[4] if len(argv) > 4 else None))
        else:
            _print({"ok": False, "note": "usage: read | act <handle> <op> [value]", "error": "usage"})
    except Exception as exc:
        _print({"window": "no-accessibility-tree", "controls": [], "truncated": False,
                "error": str(exc), "ok": False, "note": f"accessibility error: {exc}"})
    return 0


def _print(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj))
    sys.stdout.flush()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
