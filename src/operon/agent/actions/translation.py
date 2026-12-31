from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from operon.agent import structure as _structure
from operon.agent import tools as _tools
from operon.agent.ask_user import ASK_USER, clean_choices
from operon.agent.backends.base import BackendCompatibilityError
from operon.core.held_keys import (
    held_key_duplicate,
    held_key_refusal,
    held_keys_label,
    same_held_key,
)
from operon.core.key_names import (
    CLAUDE_KEY_NAMES,
    KNOWN_KEYS,
    empty_key_message,
    hotkey_keys,
)
from operon.models.policy import ActionType, AgentAction, PolicyDecision


def _scale_grid_coord(value: int | float, size: int) -> int:
    grid_value = max(0.0, min(999.0, float(value)))
    if size <= 1:
        return 0
    return max(0, min(size - 1, round((grid_value / 999.0) * (size - 1))))


def _scale_grid_magnitude(value: int | float, size: int) -> int:
    scaled = round((max(0.0, min(999.0, float(value))) / 999.0) * max(size, 1))
    return max(1, scaled)


def _scroll_payload(direction: str, magnitude: int, x: int, y: int) -> dict[str, Any]:
    """A SCROLL payload. Executors scroll up (vertical) or right (horizontal) for a
    positive amount; left and right scroll sideways, never vertically."""
    payload: dict[str, Any] = {"action_type": "scroll", "x": x, "y": y}
    if direction in {"left", "right"}:
        payload["horizontal"] = True
        payload["scroll_amount"] = magnitude if direction == "right" else -magnitude
    else:
        payload["scroll_amount"] = magnitude if direction == "up" else -magnitude
    return payload


# Mouse calls whose meaning changes with a key held (Control-click, Shift-click,
# Control-scroll). With a key held they run with it as ``modifiers`` (KAN-292). A call the
# executors cannot hold a key for is skipped and reported back to the model, never run without
# the key: ``middle_click`` (no middle button, held or not), ``hover_at`` / ``move`` (a key
# held over a hover is released before the screen is read) and ``type_text_at`` (its focus
# click and typing are plain). A held key that is no modifier (alt+F4) is reported the same way.
_MODIFIED_MOUSE_CALLS = frozenset({
    "click_at", "scroll_at", "drag_and_drop", "click", "double_click",
    "triple_click", "right_click", "scroll", "scroll_document",
})
_SKIPPED_WITH_HELD_KEY = frozenset({"middle_click", "hover_at", "move", "type_text_at"})


@dataclass
class KeyHold:
    """Keys the model is holding down with Gemini 3.x's ``key_down`` / ``key_up``.

    ``keys`` join the next key press, so ``key_down Control``, ``press_key a``,
    ``key_up Control`` is Control+a. ``skipped`` names the calls that were not run, and why
    (see ``_SKIPPED_WITH_HELD_KEY``); the backend reports them to the model."""

    keys: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def copy(self) -> KeyHold:
        return KeyHold(keys=list(self.keys))

    def skip(self, what: str) -> dict[str, Any]:
        """Record a call that is not run and return the action that stands in for it."""
        self.skipped.append(what)
        return {"action_type": "wait", "wait_ms": 100}


def _chord(held: list[str], parts: list[str]) -> str:
    """Held keys plus the pressed ones as one hotkey; a held key already pressed is not doubled."""
    extra = [k for k in held if not any(same_held_key(k, p) for p in parts)]
    return "+".join([*extra, *parts])


def normalize_computer_use_function_call(
    function_call: dict[str, Any],
    *,
    screen_width: int,
    screen_height: int,
    key_hold: KeyHold | None = None,
) -> dict[str, Any]:
    """One Computer Use call as an Operon action payload.

    ``key_hold`` carries the keys the model holds down (``key_down`` / ``key_up``,
    often across turns) and is updated in place. Without it, a held key lasts only
    for this call."""
    name = function_call.get("name")
    args = function_call.get("args", {})
    hold = key_hold if key_hold is not None else KeyHold()
    held = hold.keys
    safety_decision = args.get("safety_decision")
    if isinstance(safety_decision, dict) and safety_decision.get("decision") == "require_confirmation":
        return {
            "action_type": "wait_for_user",
            "text": safety_decision.get(
                "explanation",
                "User confirmation is required before proceeding.",
            ),
        }

    if held and name in _MODIFIED_MOUSE_CALLS:
        refusal = held_key_refusal(held, "mouse action")
        if refusal is not None:
            # Raised, this would end the run: report it to the model like any call that cannot run.
            return hold.skip(f"{name} with {'+'.join(held)} held ({refusal})")
        payload = normalize_computer_use_function_call(
            function_call, screen_width=screen_width, screen_height=screen_height, key_hold=KeyHold()
        )
        return {**payload, "modifiers": list(held)}
    if held and name in _SKIPPED_WITH_HELD_KEY:
        return hold.skip(f"{name} with {'+'.join(held)} held")
    if name == "middle_click":
        # The executors have no middle button: a left click would do something else.
        return hold.skip("middle_click (there is no middle button here)")
    if name == "open_web_browser":
        return {"action_type": "launch_app", "text": "browser"}
    if name == "wait_5_seconds":
        return {"action_type": "wait", "wait_ms": 5000}
    if name == "go_back":
        return {"action_type": "hotkey", "key": "alt+left"}
    if name == "go_forward":
        return {"action_type": "hotkey", "key": "alt+right"}
    if name == "search":
        return {"action_type": "navigate", "url": "https://www.google.com"}
    if name == "navigate":
        return {"action_type": "navigate", "url": args["url"]}
    if name == "click_at":
        return {
            "action_type": "click",
            "x": _scale_grid_coord(args["x"], screen_width),
            "y": _scale_grid_coord(args["y"], screen_height),
        }
    if name == "hover_at":
        return {
            "action_type": "hover",
            "x": _scale_grid_coord(args["x"], screen_width),
            "y": _scale_grid_coord(args["y"], screen_height),
        }
    if name == "type_text_at":
        return {
            "action_type": "type",
            "text": args["text"],
            "x": _scale_grid_coord(args["x"], screen_width),
            "y": _scale_grid_coord(args["y"], screen_height),
            "clear_before_typing": bool(args.get("clear_before_typing", True)),
            "press_enter": bool(args.get("press_enter", True)),
        }
    if name == "key_combination":
        keys = str(args["keys"]).strip()
        if "+" in keys:
            return {"action_type": "hotkey", "key": _chord(held, keys.split("+"))}
        if held:
            return {"action_type": "hotkey", "key": _chord(held, [keys])}
        return {"action_type": "press_key", "key": keys}
    if name == "scroll_document":
        direction = str(args["direction"]).lower()
        return _scroll_payload(direction, 800, max(screen_width // 2, 0), max(screen_height // 2, 0))
    if name == "scroll_at":
        direction = str(args["direction"]).lower()
        axis_size = screen_height if direction in {"up", "down"} else screen_width
        magnitude = _scale_grid_magnitude(int(args.get("magnitude", 800)), axis_size)
        return _scroll_payload(
            direction, magnitude, _scale_grid_coord(args["x"], screen_width), _scale_grid_coord(args["y"], screen_height)
        )
    if name == "drag_and_drop":
        # Gemini 2.5 names the ends x/y and destination_x/y; Gemini 3.x start_* and end_*.
        return {
            "action_type": "drag",
            "x": _scale_grid_coord(args.get("start_x", args.get("x")), screen_width),
            "y": _scale_grid_coord(args.get("start_y", args.get("y")), screen_height),
            "x_end": _scale_grid_coord(args.get("end_x", args.get("destination_x")), screen_width),
            "y_end": _scale_grid_coord(args.get("end_y", args.get("destination_y")), screen_height),
        }
    # Action set of the Gemini 3.x models' built-in computer_use tool. Every call
    # carries an ``intent`` argument, the model's own words for it. It is not a target:
    # only the safety gates read it (``normalize_computer_use_actions``, KAN-551).
    if name in {"click", "double_click", "triple_click", "right_click", "move"}:
        action_type = {"click": "click", "move": "hover"}.get(name, name)
        return {
            "action_type": action_type,
            "x": _scale_grid_coord(args["x"], screen_width),
            "y": _scale_grid_coord(args["y"], screen_height),
        }
    if name == "type":
        text = args["text"]
        if held and isinstance(text, str) and len(text) == 1:
            # A single character typed with a modifier held is a shortcut (Control + a).
            return {"action_type": "hotkey", "key": _chord(held, [text])}
        if held and isinstance(text, str) and len(text) > 1:
            # Typing runs without the key down, so it would silently drop the held key.
            return hold.skip(f"type with {'+'.join(held)} held")
        return {
            "action_type": "type",
            "text": args["text"],
            "clear_before_typing": False,
            "press_enter": bool(args.get("press_enter", False)),
        }
    if name in {"key_down", "key_up"}:
        key = str(args["key"])
        if name == "key_down" and not any(same_held_key(key, other) for other in held):
            held.append(key)  # shift and Shift_L are one key: held once
        elif name == "key_up":
            held[:] = [other for other in held if not same_held_key(key, other)]
        # Nothing to run yet: the held key joins the next key press.
        return {"action_type": "wait", "wait_ms": 100}
    if name == "press_key":
        key = str(args["key"])
        if held:
            return {"action_type": "hotkey", "key": _chord(held, [key])}
        return {"action_type": "press_key", "key": key}
    if name == "hotkey":
        raw_keys = args["keys"]
        chord_keys = [str(k) for k in raw_keys] if isinstance(raw_keys, list) else str(raw_keys).split("+")
        return {"action_type": "hotkey", "key": _chord(held, chord_keys)}
    if name == "wait":
        return {"action_type": "wait", "wait_ms": int(float(args.get("seconds", 1)) * 1000)}
    if name == "launch_app":
        # Operon's custom desktop tool: the desktop environment has no navigate.
        app = args.get("app")
        if not isinstance(app, str) or not app.strip():
            raise BackendCompatibilityError("launch_app needs an app name.")
        return {"action_type": "launch_app", "text": app.strip()}
    if name == "take_screenshot":
        # Nothing to do on screen; the next turn carries a fresh screenshot.
        return {"action_type": "wait", "wait_ms": 250}
    if name == "scroll":
        direction = str(args["direction"]).lower()
        magnitude = int(args.get("magnitude_in_pixels", 300))
        return _scroll_payload(
            direction, magnitude, _scale_grid_coord(args["x"], screen_width), _scale_grid_coord(args["y"], screen_height)
        )
    if name in _tools.TOOL_NAMES or name in _structure.offered_tool_names():
        # A call to one of Operon's tools (RFC 0002): run by the ToolExecutor, and its
        # output goes back to the model as the answer to this call.
        tool_args = {key: value for key, value in args.items() if key != "safety_decision"}
        if name in _structure.STRUCTURE_TOOL_NAMES:
            tool_args = _structure.clean_args(name, tool_args)
        return {"action_type": "tool", "tool": name, "tool_args": tool_args}
    raise BackendCompatibilityError(f"Unsupported Computer Use function call: {name}")


def normalize_computer_use_actions(
    function_calls: list[dict[str, Any]],
    *,
    screen_width: int,
    screen_height: int,
    key_hold: KeyHold | None = None,
    action_ends: list[int] | None = None,
    intents: list[str] | None = None,
) -> dict[str, Any]:
    """One turn's calls as one payload. ``action_ends`` gets, per call that runs, how many
    actions the turn has once it is translated (see ``calls_run``). ``intents`` gets, per
    action of the payload, the model's ``intent`` for it, else "" (KAN-551). For a TYPE action
    it is only the ``intent`` of the click merged into it, "" for a type on its own: the gates
    judge those words as that click's, and the type's own words say what is typed, not pressed."""
    if not function_calls:
        raise BackendCompatibilityError("No Computer Use function calls were provided.")
    for function_call in function_calls:
        safety_decision = (function_call.get("args") or {}).get("safety_decision")
        if isinstance(safety_decision, dict) and safety_decision.get("decision") == "require_confirmation":
            # One call in the turn needs a human: pause before any of them runs. A
            # batch would run the calls before it, and keep going after the pause.
            if intents is not None:
                intents.append(_call_intent(function_call))
            return normalize_computer_use_function_call(
                function_call,
                screen_width=screen_width,
                screen_height=screen_height,
            )
    # One hold for the whole batch, so a key held early in it reaches later calls.
    hold = key_hold if key_hold is not None else KeyHold()
    normalized: list[dict[str, Any]] = []
    skipped_before = len(hold.skipped)
    for function_call in function_calls:
        action = normalize_computer_use_function_call(
            function_call,
            screen_width=screen_width,
            screen_height=screen_height,
            key_hold=hold,
        )
        if hold.skipped and action["action_type"] == "wait" and len(hold.skipped) > skipped_before:
            # A skipped click leaves the screen as it was, so the calls after it (a
            # Delete for the selection it should have made) must not run either.
            # Nothing physically holds a key, so the hold ends here too.
            hold.skipped[-1] += "; the calls after it were not run and no key is held now"
            hold.keys.clear()
            normalized.append(action)
            if intents is not None:
                intents.append(_call_intent(function_call))
            break
        previous = normalized[-1] if normalized else None
        words = "" if action["action_type"] == "type" else _call_intent(function_call)
        if (
            action["action_type"] == "type"
            and "x" not in action
            and previous is not None
            and previous["action_type"] == "click"
            and "modifiers" not in previous
        ):
            # Gemini 3.x's ``type`` has no target: focus and type in one atomic TYPE
            # at the click's point rather than a CLICK then a TYPE.
            normalized.pop()
            action = {**action, "x": previous["x"], "y": previous["y"]}
            if intents is not None:
                words = intents.pop()  # the click's words only
        normalized.append(action)
        if intents is not None:
            intents.append(words)
        if action_ends is not None:
            action_ends.append(len(normalized))
    if len(normalized) == 1:
        return normalized[0]
    return {"action_type": "batch", "actions": normalized}


def _call_intent(function_call: dict[str, Any]) -> str:
    """The call's ``intent`` argument when it is text, else ""."""
    words = (function_call.get("args") or {}).get("intent")
    return words if isinstance(words, str) else ""


def calls_run(action_ends: list[int], actions_ran: int) -> int:
    """How many of the model's first calls the first ``actions_ran`` actions stand for (KAN-460).

    A click merged into the type after it shares that action, and a screenshot has none of its
    own. Without ``action_ends`` the two are taken as one to one."""
    if actions_ran <= 0:
        return 0
    if not action_ends:
        return actions_ran
    return sum(1 for end in action_ends if end <= actions_ran)


# Claude's key names follow xdotool ("Return", "ctrl+s", "Page_Down"); Playwright's differ.
# The table is core/key_names.py's KEYS (KAN-339): add a new spelling there.
_CLAUDE_KEY_NAMES = CLAUDE_KEY_NAMES

# Pixels per scroll-wheel notch, as Chromium scrolls for one. scroll_amount is pixels on every
# environment; the desktop executor converts to wheel clicks.
_CLAUDE_SCROLL_STEP_PX = 100


def _claude_key(text: str) -> dict[str, Any]:
    parts = hotkey_keys(str(text), str.strip, KNOWN_KEYS | _CLAUDE_KEY_NAMES.keys())
    if not all(parts):
        raise BackendCompatibilityError(empty_key_message(str(text)))
    if len(parts) == 1:
        name = parts[0]
        return {"action_type": "press_key", "key": _CLAUDE_KEY_NAMES.get(name.lower(), name)}
    # The browser executor goes back or forward for these two chords.
    names = frozenset(held_keys_label([part]) for part in parts if part.strip())
    if names == {"alt", "left"}:
        return {"action_type": "hotkey", "key": "alt+left"}
    if names == {"alt", "right"}:
        return {"action_type": "hotkey", "key": "alt+right"}
    return {
        "action_type": "hotkey",
        "key": "+".join(
            "plus" if part == "+" and i < len(parts) - 1 else _CLAUDE_KEY_NAMES.get(part.lower(), part)
            for i, part in enumerate(parts)
        ),
    }


def _claude_modifiers(text: Any) -> list[str] | None:
    """Keys a click, scroll, drag or hover call's ``text`` holds down (``"shift"``,
    ``"ctrl+shift"``), in the executor's names, or None when it holds none (no ``text``, or a
    blank one). Odd names pass through: the executor fails the action for a key it cannot
    press (KAN-292), and the model reads that as the tool's error. A ``text`` that cannot be
    read as keys (not a string, an empty part as in ``"ctrl++"`` or ``"shift+"``, or one key
    twice) is passed on whole as one key name, so the executor refuses it the same way: raising
    here would end the run, and dropping it would run a plain click where a held one was asked."""
    if text is None:
        return None
    if not isinstance(text, str):
        return [repr(text)]
    if not text.strip():
        return None
    parts = [part.strip() for part in text.split("+")]
    if not all(parts) or held_key_duplicate(parts) is not None:
        return [text.strip()]
    return [_CLAUDE_KEY_NAMES.get(part.lower(), part) for part in parts]


def key_action(text: str) -> dict[str, Any]:
    """Action payload for a key or chord such as ``Return``, ``ctrl+s`` or ``Page_Down``
    (xdotool-style names map to the executor's)."""
    return _claude_key(text)


# Every call name ``normalize_claude_computer_calls`` translates. The click calls,
# ``left_click_drag`` and ``scroll`` may carry ``text`` naming keys to hold during the action; it becomes
# ``modifiers`` on the payload (KAN-292). On ``mouse_move`` it becomes ``modifiers`` too, and the
# executor fails the step: a key held over a hover is released before the screen is read.
CLAUDE_COMPUTER_CALLS = frozenset({
    "screenshot", "left_click", "double_click", "triple_click", "right_click", "mouse_move",
    "left_click_drag", "type", "key", "scroll", "wait", "navigate", "launch_app",
})


def normalize_claude_computer_calls(
    calls: list[dict[str, Any]],
    *,
    scale_x: float,
    scale_y: float,
    screen_width: int,
    screen_height: int,
) -> dict[str, Any]:
    """Map one turn of Claude computer use calls to an executor action payload.

    Each call is ``{"name": member, "input": {...}}``. Coordinates arrive in the
    pixel space of the screenshot Claude saw and are multiplied by ``scale_x`` /
    ``scale_y`` to reach screen space.
    """
    payload, _ = translate_claude_computer_calls(
        calls, scale_x=scale_x, scale_y=scale_y, screen_width=screen_width, screen_height=screen_height
    )
    return payload


def translate_claude_computer_calls(
    calls: list[dict[str, Any]],
    *,
    scale_x: float,
    scale_y: float,
    screen_width: int,
    screen_height: int,
    scroll_step: int = _CLAUDE_SCROLL_STEP_PX,
    pointer: tuple[int, int] | None = None,
    pointer_log: list[tuple[int, int] | None] | None = None,
) -> tuple[dict[str, Any], list[tuple[int, int]]]:
    """``normalize_claude_computer_calls`` plus, per call, the half-open range
    ``(start, end)`` of batch actions it maps to.

    A screenshot maps to the empty range at its position. A key with ``repeat``
    maps to all its presses, and a click merged into the TYPE after it shares
    that TYPE's action. A batch that fails on action ``f`` then answers each call
    exactly: done if ``end <= f``, failed if ``start <= f < end``, else not run.

    The pointer is in screen pixels, not screenshot pixels. Coordinate-free
    clicks and scrolls reuse it; pointer_log receives the translated position
    after each call (or None if still unknown). A screenshot call logs the
    pointer unchanged.
    """

    def point(value: Any) -> tuple[int, int]:
        x, y = value
        return (
            max(0, min(screen_width - 1, round(float(x) * scale_x))),
            max(0, min(screen_height - 1, round(float(y) * scale_y))),
        )

    def centre() -> tuple[int, int]:
        return screen_width // 2, screen_height // 2

    actions: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    for call in calls:
        name = call.get("name")
        args = call.get("input") or {}
        start = len(actions)
        if name == "screenshot":
            # Runs nothing; it is answered once everything before it has run.
            spans.append((start, start))
            if pointer_log is not None:
                pointer_log.append(pointer)
            continue  # every answer already carries a fresh screenshot
        if name == "middle_click":
            raise BackendCompatibilityError("middle_click is not supported: the executors have no middle button.")
        if name in {"left_click", "double_click", "triple_click", "right_click"}:
            pointer = point(args["coordinate"]) if args.get("coordinate") else (pointer or centre())
            x, y = pointer
            action_type = {"left_click": "click"}.get(name, name)
            clicked: dict[str, Any] = {"action_type": action_type, "x": x, "y": y}
            if (held := _claude_modifiers(args.get("text"))) is not None:
                clicked["modifiers"] = held
            actions.append(clicked)
        elif name == "mouse_move":
            x, y = point(args["coordinate"])
            pointer = (x, y)
            hovered: dict[str, Any] = {"action_type": "hover", "x": x, "y": y}
            if (held := _claude_modifiers(args.get("text"))) is not None:
                # Keys held over a hover would be released before the screen is read, so the
                # executor refuses the step and Claude gets the tool error; never run it plain.
                hovered["modifiers"] = held
            actions.append(hovered)
        elif name == "left_click_drag":
            x, y = point(args["start_coordinate"])
            x_end, y_end = point(args["coordinate"])
            pointer = (x_end, y_end)
            dragged: dict[str, Any] = {"action_type": "drag", "x": x, "y": y, "x_end": x_end, "y_end": y_end}
            if (held := _claude_modifiers(args.get("text"))) is not None:
                dragged["modifiers"] = held
            actions.append(dragged)
        elif name == "type":
            typed: dict[str, Any] = {
                "action_type": "type",
                "text": args["text"],
                "clear_before_typing": False,
                "press_enter": False,
            }
            previous = actions[-1] if actions else None
            # A triple-click is left as its own action: typing without coordinates
            # replaces exactly the line or paragraph it selected. Merging it into a
            # clearing TYPE would click once and Ctrl+A, wiping the whole field.
            # A click with keys held (a shift-click) is its own action too: a TYPE's
            # focus click is always plain.
            if previous is not None and previous["action_type"] == "click" and "modifiers" not in previous:
                # Focus and type in one atomic TYPE rather than a CLICK then a TYPE.
                actions.pop()
                typed.update(x=previous["x"], y=previous["y"])
            actions.append(typed)
        elif name == "key":
            repeat = max(1, min(100, int(args.get("repeat", 1) or 1)))
            actions.extend(_claude_key(args["text"]) for _ in range(repeat))
        elif name == "scroll":
            pointer = point(args["coordinate"]) if args.get("coordinate") else (pointer or centre())
            x, y = pointer
            direction = str(args.get("scroll_direction", "down")).lower()
            magnitude = max(1, int(args.get("scroll_amount", 3) or 3)) * scroll_step
            scrolled = _scroll_payload(direction, magnitude, x, y)
            if (held := _claude_modifiers(args.get("text"))) is not None:
                scrolled["modifiers"] = held
            actions.append(scrolled)
        elif name == "wait":
            seconds = min(float(args.get("duration", 1) or 1), 30.0)
            actions.append({"action_type": "wait", "wait_ms": int(seconds * 1000)})
        elif name == "navigate":
            actions.append({"action_type": "navigate", "url": args["url"]})
        elif name == "launch_app":
            actions.append({"action_type": "launch_app", "text": args["app"]})
        else:
            raise BackendCompatibilityError(f"Unsupported Claude computer use call: {name}")
        # A TYPE that absorbed the click before it replaced that action in place, so
        # it starts there too; both calls then map to the one TYPE action.
        start = min(start, len(actions) - 1)
        spans.append((start, len(actions)))

        if pointer_log is not None:
            pointer_log.append(pointer)

    if not actions:
        # Only screenshots were asked for: nothing to do on screen this step.
        return {"action_type": "wait", "wait_ms": 250}, spans
    if len(actions) == 1:
        return actions[0], spans
    return {"action_type": "batch", "actions": actions}, spans


def translate_computer_use_action(action_payload: dict[str, Any]) -> AgentAction:
    action_type = action_payload.get("action_type")

    if action_type == "click":
        return AgentAction(
            action_type=ActionType.CLICK,
            x=action_payload["x"],
            y=action_payload["y"],
            modifiers=action_payload.get("modifiers"),
        )

    if action_type == "right_click":
        return AgentAction(
            action_type=ActionType.RIGHT_CLICK,
            x=action_payload["x"],
            y=action_payload["y"],
            modifiers=action_payload.get("modifiers"),
        )

    if action_type == "double_click":
        return AgentAction(
            action_type=ActionType.DOUBLE_CLICK,
            x=action_payload["x"],
            y=action_payload["y"],
            modifiers=action_payload.get("modifiers"),
        )

    if action_type == "triple_click":
        return AgentAction(
            action_type=ActionType.TRIPLE_CLICK,
            x=action_payload["x"],
            y=action_payload["y"],
            modifiers=action_payload.get("modifiers"),
        )

    if action_type == "type":
        return AgentAction(
            action_type=ActionType.TYPE,
            text=action_payload["text"],
            x=action_payload.get("x"),
            y=action_payload.get("y"),
            clear_before_typing=action_payload.get("clear_before_typing"),
            press_enter=action_payload.get("press_enter"),
            target_element_id=action_payload.get("target_element_id"),
        )

    if action_type == "batch":
        return AgentAction(
            action_type=ActionType.BATCH,
            actions=[translate_computer_use_action(item) for item in action_payload["actions"]],
        )

    if action_type == "keypress":
        key = action_payload["key"]
        if "+" in key:
            return AgentAction(action_type=ActionType.HOTKEY, key=key)
        return AgentAction(action_type=ActionType.PRESS_KEY, key=key)

    if action_type == "hotkey":
        return AgentAction(action_type=ActionType.HOTKEY, key=action_payload["key"])

    if action_type == "press_key":
        return AgentAction(action_type=ActionType.PRESS_KEY, key=action_payload["key"])

    if action_type == "scroll":
        return AgentAction(
            action_type=ActionType.SCROLL,
            x=action_payload["x"],
            y=action_payload["y"],
            scroll_amount=action_payload["scroll_amount"],
            horizontal=action_payload.get("horizontal"),
            modifiers=action_payload.get("modifiers"),
        )

    if action_type == "drag":
        return AgentAction(
            action_type=ActionType.DRAG,
            x=action_payload["x"],
            y=action_payload["y"],
            x_end=action_payload["x_end"],
            y_end=action_payload["y_end"],
            modifiers=action_payload.get("modifiers"),
        )

    if action_type == "wait":
        return AgentAction(
            action_type=ActionType.WAIT,
            wait_ms=action_payload.get("wait_ms", 1000),
        )

    if action_type == "hover":
        return AgentAction(
            action_type=ActionType.HOVER,
            x=action_payload["x"],
            y=action_payload["y"],
            modifiers=action_payload.get("modifiers"),
        )

    if action_type == "launch_app":
        return AgentAction(
            action_type=ActionType.LAUNCH_APP,
            text=action_payload["text"],
        )

    if action_type == "navigate":
        return AgentAction(
            action_type=ActionType.NAVIGATE,
            url=action_payload["url"],
        )

    if action_type == "tool":
        name = action_payload["tool"]
        tool_args = dict(action_payload.get("tool_args") or {})
        if name in _structure.STRUCTURE_TOOL_NAMES:
            tool_args = _structure.clean_args(name, tool_args)
        url = tool_args.get("url") if name == _tools.HTTP_GET else None
        return AgentAction(
            action_type=ActionType.TOOL,
            tool=name,
            tool_args=tool_args,
            text=_structure.summary(name, tool_args) if name in _structure.STRUCTURE_TOOL_NAMES else _tools.summary(name, tool_args),
            url=url if isinstance(url, str) and url.strip() else None,
        )

    if action_type == "wait_for_user":
        asks = action_payload.get("tool") == ASK_USER
        return AgentAction(
            action_type=ActionType.WAIT_FOR_USER,
            text=action_payload["text"],
            # Only the model's own question names a tool (KAN-575); any other is dropped.
            tool=ASK_USER if asks else None,
            choices=(clean_choices(action_payload.get("choices")) or None) if asks else None,
        )

    if action_type == "stop":
        return AgentAction(action_type=ActionType.STOP)

    raise ValueError(f"Unsupported computer use action type: {action_type}")


def build_policy_decision(response_payload: dict[str, Any]) -> PolicyDecision:
    from operon.models.policy import ExpectedChange
    action = translate_computer_use_action(response_payload["action"])
    raw_ec = response_payload.get("expected_change", "none")
    try:
        expected_change = ExpectedChange(raw_ec)
    except ValueError:
        expected_change = ExpectedChange.NONE
    return PolicyDecision(
        action=action,
        rationale=response_payload.get("rationale", ""),
        confidence=float(response_payload.get("confidence", 0.7)),
        active_subgoal=response_payload.get("active_subgoal", "browser step"),
        expected_change=expected_change,
        words_only=response_payload.get("words_only"),
        cut_off=response_payload.get("cut_off", False),
        call_intents=tuple(response_payload.get("call_intents") or ()),
    )
