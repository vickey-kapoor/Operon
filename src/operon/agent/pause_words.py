"""The held action of a pause in a few plain words (KAN-584), so a page can ask "Can I press “Send”?".

Display only: no gate, fingerprint, reason or log reads it. Words that cannot be told truthfully are None."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

from operon.agent.ask_user import ASK_USER
from operon.agent.structure import ACT_ON_CONTROLS
from operon.agent.tools import HTTP_GET, READ_FILE, RUN_SHELL, WRITE_FILE
from operon.core.held_keys import held_keys_label
from operon.core.key_names import presses_enter, text_presses_enter
from operon.core.secret_text import WITHHELD, saved_text
from operon.core.urls import site_of
from operon.core.vault import action_uses_secret, has_placeholder
from operon.models.policy import ActionType, AgentAction
from operon.models.state import PauseAction

_LIMIT = 60
_SECRET = "type a saved secret"
# Emoji and Persian text need these two joiners, and they cannot erase or reorder a line.
KEPT_JOINERS = "\u200c\u200d"

# action type: (words before a name, words with no name, what a yes does)
_POINTED: dict[ActionType, tuple[str, str, str]] = {
    ActionType.CLICK: ("press", "click on the page", "press it"),
    ActionType.DOUBLE_CLICK: ("double-click", "double-click on the page", "double-click it"),
    ActionType.TRIPLE_CLICK: ("triple-click", "triple-click on the page", "triple-click it"),
    ActionType.RIGHT_CLICK: ("right-click", "right-click on the page", "right-click it"),
    ActionType.HOVER: ("hover over", "hover over the page", "hover over it"),
}

Clean = Callable[[str], str]


def show_hidden(text: str, *, keep: str = "") -> str:
    """``text`` with control, invisible format and line or paragraph separator characters (Unicode Cc, Cf, Zl and
    Zp) written as escapes, so ESC, backspace or a bidi override cannot erase or reorder what a person reads
    (KAN-486). The characters in ``keep`` stay as they are."""
    return "".join(
        c.encode("unicode_escape").decode("ascii")
        if c not in keep and unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp")
        else c
        for c in text
    )


def shown_lines(text: str) -> str:
    """``text`` of several lines as a terminal may print it: its line breaks and tabs stay, the rest of what is
    hidden is written out (KAN-635)."""
    return show_hidden(text.replace("\r\n", "\n"), keep="\n\t" + KEPT_JOINERS)


def pause_words(leaves: list[AgentAction], controls: list[AgentAction], clean: Clean) -> PauseAction | None:
    """The words for a held action, given its leaves (a batch flattened), the controls of a single
    ``act_on_controls`` leaf, and ``clean``, which masks a text and puts it on one visible line."""
    secret = any(action_uses_secret(leaf) or _call_uses_secret(leaf) for leaf in leaves) or any(
        has_placeholder(getattr(control, "typed_value", None) or "") for control in controls
    )
    if len(leaves) > 1:
        note = ", including typing a saved secret" if secret else ""
        return PauseAction(do=f"run these {len(leaves)} actions{note}", named=True)
    if not leaves:
        return None
    action = leaves[0]
    if action.action_type is ActionType.TOOL:
        return _tool_words(action, controls, clean, secret)
    name = _element_name(action, clean)
    kind = action.action_type
    if secret or kind is ActionType.TYPE:
        if kind is not ActionType.TYPE:
            return None
        do = _SECRET if secret else "type text"
        if name:
            do += f" into “{name}”"
        enter = action.press_enter or text_presses_enter(action.text)
        if enter:
            do += " and press Enter"
        return PauseAction(do=do, yes="type it" if secret else None, named=not enter)
    if kind in _POINTED:
        verb, unnamed, yes = _POINTED[kind]
        held = _holding(action, clean)
        if name:
            return PauseAction(do=f"{verb} “{name}”{held}", yes=yes, named=True)
        return PauseAction(do=unnamed + held, named=False)
    if kind is ActionType.DRAG:
        return PauseAction(do="drag something on the page" + _holding(action, clean), named=False)
    if kind is ActionType.SCROLL:
        return PauseAction(do="scroll the page" + _holding(action, clean), named=True)
    if kind is ActionType.WAIT:
        return PauseAction(do="wait", named=True)
    if kind in (ActionType.PRESS_KEY, ActionType.HOTKEY):
        return _key_words(action, clean)
    if kind is ActionType.NAVIGATE:
        host = _shown_host(action.url, clean)
        return PauseAction(do=f"open {host or 'a page'}", yes="open it", named=True)
    if kind in (ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE):
        return PauseAction(do=_file_words("upload", action.text, clean), named=True)
    return None


def _cut(text: str) -> str:
    return text if len(text) <= _LIMIT else text[: _LIMIT - 1] + "…"


def _shown(text: object, clean: Clean) -> str:
    """``text`` masked whole and only then cut; "" when there is none or it cannot be masked."""
    if not isinstance(text, str) or not text.strip():
        return ""
    cleaned = clean(text.strip())
    return "" if cleaned == WITHHELD else _cut(cleaned)


def _element_name(action: AgentAction, clean: Clean) -> str:
    context = action.target_context
    return _shown(getattr(getattr(context, "original_target", None), "primary_name", None), clean)


def _holding(action: AgentAction, clean: Clean) -> str:
    if not action.modifiers:
        return ""
    keys = "+".join(key.capitalize() for key in held_keys_label(action.modifiers).split("+"))
    return f" while holding {_shown(keys, clean) or 'a key'}"


def _key_words(action: AgentAction, clean: Clean) -> PauseAction | None:
    key = _shown(re.sub(r"[\r\n]", "Enter", action.key or ""), clean)  # a line-break key reads as Enter
    if not key:
        return None
    if action.x is not None and action.y is not None:  # a point is clicked before the key is pressed
        return PauseAction(do=f"click on the page and press {key}", named=False)
    return PauseAction(do=f"press {key}", named=not presses_enter(action.key))


def _shown_host(url: object, clean: Clean) -> str:
    """The host of ``url``; "" when it has none or masking takes it out of the URL (KAN-425). A long one is
    cut at the front, since its end says whose site it is."""
    if not isinstance(url, str):
        return ""
    host = site_of(url)
    if not host or host not in saved_text(url).lower() or clean(host) != host:
        return ""
    return host if len(host) <= _LIMIT else "…" + host[1 - _LIMIT :]


def _file_words(verb: str, path: object, clean: Clean) -> str:
    # Masked whole before the folders come off. A long name is cut in the middle, so its ending stays.
    masked = clean(path) if isinstance(path, str) and path.strip() else ""
    parts = [] if masked == WITHHELD else [part for part in re.split(r"[\\/]", masked) if part.strip()]
    if not parts:
        return f"{verb} a file"
    name = parts[-1]
    if len(name) > _LIMIT:
        name = f"{name[: _LIMIT - 17]}…{name[-16:]}"
    return f"{verb} the file “{name}”"


def _call_items(action: AgentAction) -> list:
    items = (action.tool_args or {}).get("actions") if action.tool == ACT_ON_CONTROLS else None
    return items if isinstance(items, list) else []


def _call_uses_secret(action: AgentAction) -> bool:
    return any(
        isinstance(value, str) and has_placeholder(value)
        for item in _call_items(action) if isinstance(item, dict)
        for value in item.values()
    )


def _tool_words(
    action: AgentAction, controls: list[AgentAction], clean: Clean, secret: bool
) -> PauseAction | None:
    args = action.tool_args or {}
    if action.tool == ACT_ON_CONTROLS:
        return _control_words(len(_call_items(action)), controls, clean, secret)
    if action.tool == RUN_SHELL:
        return PauseAction(do="run a command", named=True)
    if action.tool == HTTP_GET:
        host = _shown_host(args.get("url"), clean)
        return PauseAction(do=f"read a page from {host}" if host else "read a page", named=True)
    if action.tool in (WRITE_FILE, READ_FILE):
        verb = "write" if action.tool == WRITE_FILE else "read"
        return PauseAction(do=_file_words(verb, args.get("path"), clean), named=True)
    name = _shown(action.tool, clean)
    if not name or action.tool == ASK_USER:
        return None
    return PauseAction(do=f"use the {name} tool", named=True)


def _control_words(count: int, controls: list[AgentAction], clean: Clean, secret: bool) -> PauseAction | None:
    if count > 1:
        note = ", including typing a saved secret" if secret else ""
        return PauseAction(do=f"use {count} controls on the page{note}", named=False)
    if count != 1:
        return None
    args = (controls[0].tool_args or {}) if len(controls) == 1 else {}
    name = _shown(" ".join(str(args.get("name") or "").split()), clean)
    if secret:
        do = f"{_SECRET} into “{name}”" if name else _SECRET
        return PauseAction(do=do, yes="type it", named=True)
    words = {"click": "press", "type": "type into", "select": "choose an option in"}.get(str(args.get("op")))
    if not name or words is None:
        return PauseAction(do="use a control on the page", named=False)
    return PauseAction(do=f"{words} “{name}”", yes="press it" if words == "press" else None, named=True)
