"""OSWorld task machine provider (KAN-169): drive an OSWorld VM from pixels.

OSWorld (xlang-ai) runs each task in an Ubuntu VM that exposes a small HTTP server
(``/screenshot``, ``/execute``). This provider points Operon at one such VM
(``OPERON_OSWORLD_URL``, for example ``http://127.0.0.1:5000``). The VM itself, task
setup and scoring belong to OSWorld and are driven by ``evals/osworld.py``; Operon's
own done-check is never the score.

Vision-only: the executor takes a screenshot and turns each action into plain
``pyautogui`` input on the VM. No accessibility tree, no DOM.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from PIL import Image

from operon.agent.perception.fresh_look import PEEK_REQUEST_TIMEOUT_S
from operon.agent.perception.settle import (
    QUIET_THRESHOLD,
    change_ratio,
    frame_signature,
    settle_after_action,
)
from operon.agent.perception.smart_capture import SmallFrameBuffer
from operon.agent.structure import structure_enabled, structure_read_only
from operon.agent.structure.backend import StructureBackend
from operon.agent.tools import enabled_tools
from operon.clients.errors import shown_text
from operon.core.held_keys import (
    held_key_pyautogui,
    held_key_refusal,
    holding_phrase,
    hover_refusal,
)
from operon.core.key_names import (
    KNOWN_KEYS,
    UNKNOWN_KEY_MESSAGE,
    blocked_chord,
    blocked_chord_message,
    empty_key_message,
    hotkey_keys,
    normalize_key,
    unknown_key_message,
    unknown_keys,
)
from operon.core.paths import desktop_artifacts_dir
from operon.core.secret_text import (
    note_step_frame,
)
from operon.core.settings import get_settings
from operon.core.vault import (
    SecretError,
    redact,
    resolve_text_spans,
    secret_endpoint_ok,
)
from operon.environments.base import (
    EnvironmentProvider,
    EnvironmentUnavailableError,
    ProviderCheck,
    request_may_have_run,
)
from operon.executor.batch_detail import batch_blocked_fields, batch_failure_fields
from operon.executor.scroll_units import WIN_WHEEL_DELTA, wheel_clicks
from operon.models.capture import CaptureFrame
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction

logger = logging.getLogger(__name__)
_TIMEOUT = httpx.Timeout(120.0, connect=10.0)
# The after-action screenshot is a best-effort record: a stuck VM must not hold the action this long.
_AFTER_SHOT_TIMEOUT = httpx.Timeout(15.0, connect=5.0)
# KAN-294: after a launch, poll the screen this often, for at most this long, for it to change.
_LAUNCH_WAIT_S = 10.0
_LAUNCH_POLL_S = 0.5
_LAUNCH_BEFORE_S = 5.0  # the grab before a launch gets at most this long; none means no wait
# KAN-370: one 500 from the VM's screenshot server ended a whole task (Dec 15 run, vs_code 9439a27b). A step's
# screenshot has no side effects, so a 5xx or a dropped connection is tried again: at most this many tries, these
# pauses between them, and every retry (pause and request) inside this budget. The budget clock starts before the
# first try, so it covers that try too: a 5xx that arrives after most of it gets no retry (the client's 120 s limit
# stays the outer bound). A read timeout is not retried: it already waited the client's full read limit. A connect
# timeout waited only 10 s, but it is not retried either (it is a timeout).
_CAPTURE_ATTEMPTS = 3
_CAPTURE_BACKOFF_S = (1.0, 2.0)
_CAPTURE_RETRY_BUDGET_S = 30.0
_SERVO_RADIUS = 50
_SERVO_THRESHOLD = 20.0  # DesktopExecutor._SERVO_THRESHOLD_DEFAULT: the uncalibrated visual-servo variance gate
# A blank square counts as the same blank when no colour channel's mean moved more than this (0-255).
# OSWorld screenshots are lossless PNGs of the same framebuffer, so an unchanged square has exactly the
# same mean; a caret or anti-aliased text already counts as content through the variance gate. Light
# theme backgrounds sit close to white (Yaru's #fafafa is 5 away, Adwaita's #f6f5f4 is 9), so keep it tight.
_SERVO_SAME_COLOUR = 2.0

# Runs on the OSWorld VM inside `python3 -c` (pyautogui is already imported). Imports come first,
# so a VM without python-xlib or an X display raises before anything is typed.
_UNICODE_TYPER = """\
def _operon_type(text):
    import re
    import time
    from Xlib import X, display
    from Xlib.ext import xtest
    d = display.Display()
    lo, hi = d.display.info.min_keycode, d.display.info.max_keycode
    table = d.get_keyboard_mapping(lo, hi - lo + 1)
    spare = [lo + i for i, row in enumerate(table) if not any(row)]
    kc = spare[0] if spare else hi
    saved = list(table[kc - lo])
    try:
        for run in re.findall(r"[\\x00-\\x3b\\x3d-\\x7f]+|[^\\x00-\\x3b\\x3d-\\x7f]", text):
            if run.isascii() and run != "<":
                pyautogui.write(run, interval=0.02)
                continue
            cp = ord(run)
            keysym = cp if cp == 0x3C or 0xA0 <= cp <= 0xFF else 0x01000000 + cp
            d.change_keyboard_mapping(kc, [(keysym,) * len(saved)])
            d.sync()
            time.sleep(0.05)
            xtest.fake_input(d, X.KeyPress, kc)
            xtest.fake_input(d, X.KeyRelease, kc)
            d.sync()
            time.sleep(0.05)  # sync() only waits for the server: let the app read the key first
            if not spare:
                # The borrowed key is the highest real keycode: give it back before anything else is
                # typed, or an ASCII character that lives only on it would mistype (KAN-301).
                d.change_keyboard_mapping(kc, [tuple(saved)])
                d.sync()
        time.sleep(0.2)
    finally:
        d.change_keyboard_mapping(kc, [tuple(saved)])
        d.sync()
"""


# Windows guest (Windows Agent Arena, KAN-184). Runs inside `python -c` on the VM (pyautogui is already
# imported). The struct definitions are a separate string so a test can build them on any OS (ctypes
# structures need no windll; the fixed-width types are what wintypes names on Windows, the same on every OS).
# The layout is the 64-bit one: INPUT is 40 bytes, with a ULONG_PTR dwExtraInfo.
_WINDOWS_INPUT_STRUCTS = """\
import ctypes

_ULONG_PTR = ctypes.c_size_t


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_int32), ("dy", ctypes.c_int32), ("mouseData", ctypes.c_uint32),
                ("dwFlags", ctypes.c_uint32), ("time", ctypes.c_uint32), ("dwExtraInfo", _ULONG_PTR)]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_uint16), ("wScan", ctypes.c_uint16), ("dwFlags", ctypes.c_uint32),
                ("time", ctypes.c_uint32), ("dwExtraInfo", _ULONG_PTR)]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_uint32), ("wParamL", ctypes.c_uint16), ("wParamH", ctypes.c_uint16)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_uint32), ("u", _INPUTUNION)]
"""

# Imports come first, so a VM without ctypes or windll raises before anything is typed.
_WINDOWS_UNICODE_TYPER = _WINDOWS_INPUT_STRUCTS + """\
_user32 = ctypes.windll.user32
_user32.SendInput.argtypes = (ctypes.c_uint32, ctypes.POINTER(_INPUT), ctypes.c_int)
_user32.SendInput.restype = ctypes.c_uint32


def _operon_key(unit, up):
    # KEYEVENTF_UNICODE (0x4) with a UTF-16 code unit in wScan; KEYEVENTF_KEYUP is 0x2.
    event = _INPUT(type=1)
    event.ki = _KEYBDINPUT(0, unit, 0x4 | (0x2 if up else 0), 0, 0)
    if _user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_INPUT)) != 1:
        raise OSError("SendInput refused a key event: " + str(ctypes.GetLastError()))


def _operon_type(text):
    import re
    import time
    for run in re.findall(r"[\\x00-\\x3b\\x3d-\\x7f]+|[^\\x00-\\x3b\\x3d-\\x7f]", text):
        if run.isascii() and run != "<":
            pyautogui.write(run, interval=0.02)
            continue
        data = run.encode("utf-16-le")
        for i in range(0, len(data), 2):  # a character outside the BMP is a surrogate pair: two units
            unit = int.from_bytes(data[i:i + 2], "little")
            _operon_key(unit, False)
            _operon_key(unit, True)
            time.sleep(0.02)
        time.sleep(0.05)  # let the app read the key before the next run
    time.sleep(0.2)
"""


_MOUSEEVENTF_HWHEEL = 0x01000  # as in executor/desktop.py


@dataclass(frozen=True)
class GuestOS:
    """What differs between the machines an ``OSWorldExecutor`` can drive (KAN-184): the interpreter the
    VM runs input scripts with, the argv that starts a catalog app, and the typer for text pyautogui
    cannot type. Every detail and error string stays the same on both."""

    name: str
    interpreter: str
    launch: Callable[[str], list[str]]  # a catalog command -> the argv that starts it
    typer: str
    structure: bool  # whether the OSWorld structure backend (AT-SPI) exists on it
    wheel_units: bool = False  # Windows: pyautogui.scroll takes raw wheel units (120 a notch), hscroll is vertical
    checks_launch_reply: bool = False  # Windows: `cmd /c start` reports a failed launch; Linux's nohup & never does


def _linux_launch(command: str) -> list[str]:
    return ["bash", "-c", f"DISPLAY=:0 nohup {command} >/dev/null 2>&1 &"]


def _windows_launch(command: str) -> list[str]:
    # A catalog value is one program and its fixed arguments ("soffice --calc"), never user text.
    return ["cmd", "/c", "start", "", *command.split()]


LINUX_GUEST = GuestOS("linux", "python3", _linux_launch, _UNICODE_TYPER, True)
WINDOWS_GUEST = GuestOS("windows", "python", _windows_launch, _WINDOWS_UNICODE_TYPER, False, True, True)


_HOLDABLE = ("shift", "ctrl", "alt", "win")


def _hold_keys(keys: list[str], body: str) -> str:
    """``body`` with ``keys`` held down, released in reverse order even when it raises
    (a shift-click, KAN-292). ``held_key_pyautogui`` raises for anything but a modifier, and the
    snippet checks its names against the fixed tuple of the four it may press, so a key that is
    not a modifier fails the step on the VM instead of clicking plainly (or pressing alt+F4)."""
    names = [held_key_pyautogui(k) for k in keys]
    lines = [f"for _k in {names!r}:",
             f"    if _k not in {_HOLDABLE!r}: raise SystemExit('cannot hold key ' + repr(_k))"]
    lines.append("_held = []")
    lines.append("try:")
    for k in names:
        # Recorded before the press: a key-up on a key that is not down is harmless.
        lines.append(f"    _held.append({k!r}); pyautogui.keyDown({k!r})")
    lines += ["    " + line for line in body.splitlines()]
    lines.append("finally:")
    lines += [
        "    if 'ctrl' not in _held and ('win' in _held or 'alt' in _held):",
        "        try:",
        "            try: pyautogui.keyDown('ctrl')",
        "            finally:",  # the tap's own release: a key that went down is let go
        "                try: pyautogui.keyUp('ctrl')",
        "                except Exception: pass",
        "        except Exception: pass",
        "    for _k in reversed(_held):",
        "        try: pyautogui.keyUp(_k)",
        "        except Exception: pass",
    ]
    return "\n".join(lines)


# KAN-301: one /execute command must finish well inside the 120 s request limit (OSWorld's server
# also stops a command after 120 s). The estimated time per command stays under this budget. It counts
# a fixed cost per command (python3 start, the pyautogui import, Display() and the keymap read, the 0.2 s
# closing sleep), pyautogui's 0.1 s pause after each write call and 0.02 s per key, and for a character
# with no key two 0.05 s sleeps plus the keymap round trips. The estimates are rounded up. The first
# command's click, field selection and Enter, and the extra keymap round trip for each special character with no
# spare keycode, are covered by the rounded-up per-character cost and the 2 s fixed cost.
_TYPE_BUDGET_S = 60.0
_COMMAND_FIXED_S = 2.0
_ASCII_RUN_S = 0.1
_ASCII_CHAR_S = 0.03
_SPECIAL_CHAR_S = 0.15


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sorted spans with overlapping ones joined (empty spans dropped)."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(s for s in spans if s[1] > s[0]):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def type_pieces(text: str, keep_spans: tuple[tuple[int, int], ...] = ()) -> list[str]:
    """``text`` cut into pieces whose estimated typing time on the VM each fits ``_TYPE_BUDGET_S``,
    in order (joined, they are ``text`` again). Short text is one piece. A cut never falls inside
    a ``keep_spans`` range (the exact (start, end) of each secret in ``text``, from
    ``resolve_text_spans``): it moves back to the start of that range, or, when that would leave
    the piece empty, the piece keeps the whole range even if that goes over budget."""
    spans = _merge_spans(list(keep_spans))
    pieces: list[str] = []
    start = 0
    i = 0
    cost = _COMMAND_FIXED_S
    previous_ascii: bool | None = None
    while i < len(text):
        is_ascii, step = _char_cost(text[i], previous_ascii)
        if i > start and cost + step > _TYPE_BUDGET_S:
            cut = i
            for span_start, span_end in spans:
                if span_start < cut < span_end:
                    cut = span_start if span_start > start else span_end
            pieces.append(text[start:cut])
            start = i = cut
            cost, previous_ascii = _COMMAND_FIXED_S, None
            continue
        cost += step
        previous_ascii = is_ascii
        i += 1
    if start < len(text) or not pieces:
        pieces.append(text[start:])
    return pieces


def _char_cost(char: str, previous_ascii: bool | None) -> tuple[bool, float]:
    """Whether ``char`` is typed with pyautogui.write, and its estimated typing time after a character of that kind."""
    is_ascii = char.isascii() and char != "<"
    step = _SPECIAL_CHAR_S if not is_ascii else _ASCII_CHAR_S + (_ASCII_RUN_S if previous_ascii is not True else 0.0)
    return is_ascii, step


def type_seconds(text: str) -> float:
    """The estimated time the VM takes to type ``text``, all its commands together, with ``type_pieces``'s costs."""
    total = 0.0
    for piece in type_pieces(text):
        total += _COMMAND_FIXED_S
        previous_ascii: bool | None = None
        for char in piece:
            previous_ascii, step = _char_cost(char, previous_ascii)
            total += step
    return total


def snippets_for_pieces(action: AgentAction, pieces: list[str] | None, *,
                        guest: GuestOS = LINUX_GUEST) -> list[str] | None:
    """The pyautogui statements for one action, one string per /execute command, or None when it
    needs no input. ``pieces`` are the TYPE text already cut by ``type_pieces`` (``None`` for any
    other action). Only a long TYPE takes several commands (KAN-301), and a TYPE never has held
    keys (``AgentAction`` refuses ``modifiers`` on it), so no key is held across separate processes,
    where it would stay down if a command were killed (KAN-292). Held keys wrap the one command of
    the actions that may have them."""
    snippets = _type_snippets(action, pieces, guest) if pieces is not None else None
    if snippets is None:
        snippet = _plain_snippet(action, guest)
        snippets = None if snippet is None else [snippet]
    if snippets is not None and action.modifiers:
        return [_hold_keys(action.modifiers, s) for s in snippets]
    return snippets


def _type_snippets(action: AgentAction, pieces: list[str], guest: GuestOS = LINUX_GUEST) -> list[str]:
    x, y = action.x, action.y
    snippets = []
    for index, piece in enumerate(pieces):
        lines = []
        if index == 0:
            if x is not None and y is not None:
                lines.append(f"pyautogui.click({int(x)}, {int(y)})")
            if action.clear_before_typing:
                # Like DesktopExecutor, let typing replace the selection. In Calc outside
                # cell edit mode, Ctrl+A selects the entire sheet and Delete clears it.
                # Backspace is not safe either: it opens a dialog in Calc.
                # As with DesktopExecutor, the selection stays highlighted after typing in Calc,
                # so the model sees it in its next screenshot.
                lines.append("pyautogui.hotkey('ctrl', 'a')")
        if piece.isascii() and "<" not in piece:
            lines.append(f"pyautogui.write({piece!r}, interval=0.02)")
        else:
            # pyautogui.write drops characters X11 has no key for and can type "<" as ">" (Linux guest);
            # the Windows guest has its own typer (SendInput Unicode). Each types what pyautogui cannot
            # through `guest.typer` (on Linux XTest on a temporarily remapped keycode, what `xdotool type`
            # does): no clipboard, and no fallback, so a VM that cannot do it fails the step.
            lines.append(guest.typer + f"_operon_type({piece!r})")
        if index == len(pieces) - 1 and action.press_enter:
            lines.append("pyautogui.press('enter')")
        snippets.append("\n".join(lines))
    return snippets


# Pause between two wheel clicks, the value DesktopExecutor uses: sent back to back over a window that is not active
# yet, a click can be lost while the window manager activates it (KAN-451, KAN-463).
_NOTCH_GAP_S = 0.03


def _linux_wheel(fn: str, clicks: int, at: str) -> str:
    """The statements that send ``clicks`` wheel clicks one at a time. ``_pause=False`` leaves out pyautogui's own
    0.1 s pause between two clicks; the last click keeps it, so a held key is released as long after it as before."""
    if abs(clicks) <= 1:
        return f"pyautogui.{fn}({clicks}{at})"
    notch = 1 if clicks > 0 else -1
    return (
        "import time\n"
        f"for _ in range({abs(clicks) - 1}):\n"
        f"    pyautogui.{fn}({notch}{at}, _pause=False)\n"
        f"    time.sleep({_NOTCH_GAP_S})\n"
        f"pyautogui.{fn}({notch}{at})"
    )


def _plain_snippet(action: AgentAction, guest: GuestOS = LINUX_GUEST) -> str | None:
    t = action.action_type
    x, y = action.x, action.y
    pos = f"{int(x)}, {int(y)}" if x is not None and y is not None else ""
    if t is ActionType.CLICK:
        return f"pyautogui.click({pos})"
    if t is ActionType.DOUBLE_CLICK:
        return f"pyautogui.doubleClick({pos})"
    if t is ActionType.TRIPLE_CLICK:
        return f"pyautogui.tripleClick({pos})"
    if t is ActionType.RIGHT_CLICK:
        return f"pyautogui.rightClick({pos})"
    if t is ActionType.HOVER:
        return f"pyautogui.moveTo({pos})"
    if t in (ActionType.PRESS_KEY, ActionType.HOTKEY):
        raw = action.key or ""
        keys = [normalize_key(raw)] if t is ActionType.PRESS_KEY else hotkey_keys(raw)
        fn = "press" if t is ActionType.PRESS_KEY else "hotkey"
        # X11 uses None or keycode 0 for keys absent from the guest layout.
        return ("_platform = getattr(pyautogui, 'platformModule', None)\n"
                "_mapping = getattr(_platform, 'keyboardMapping', None)\n"
                "_x11 = getattr(_platform, '__name__', '').endswith('_pyautogui_x11')\n"
                f"_unknown = [_k for _k in {keys!r} if _k not in pyautogui.KEYBOARD_KEYS "
                "or (_mapping is not None and (_mapping.get(_k) is None or (_x11 and _mapping.get(_k) == 0)))]\n"
                f"if _unknown: raise SystemExit({UNKNOWN_KEY_MESSAGE!r}.format(', '.join(_unknown), {raw!r}))\n"
                f"pyautogui.{fn}({', '.join(repr(k) for k in keys)})")
    if t is ActionType.SCROLL:
        fn = "hscroll" if action.horizontal else "scroll"
        at = f", x={int(x)}, y={int(y)}" if x is not None and y is not None else ""
        clicks = wheel_clicks(int(action.scroll_amount or 0))
        if guest.wheel_units:
            # Windows takes 120 wheel units a notch, and its hscroll scrolls vertically: send the
            # horizontal wheel event itself, as DesktopExecutor does (KAN-171, KAN-184).
            units = clicks * WIN_WHEEL_DELTA
            # On Windows pyautogui's wheel event does not move the pointer, so move it first (both axes).
            move = f"pyautogui.moveTo({int(x)}, {int(y)})\n" if x is not None and y is not None else ""
            if not action.horizontal:
                return f"{move}pyautogui.scroll({units})"
            return f"import ctypes\n{move}ctypes.windll.user32.mouse_event({_MOUSEEVENTF_HWHEEL}, 0, 0, {units}, 0)"
        return _linux_wheel(fn, clicks, at)
    if t is ActionType.DRAG:
        return (
            "import time\n"
            f"pyautogui.moveTo({pos})\n"
            "time.sleep(0.15)\n"
            "try:\n"
            "    pyautogui.mouseDown()\n"
            "    time.sleep(0.1)\n"
            f"    pyautogui.moveTo({int(action.x_end or 0)}, {int(action.y_end or 0)}, duration=0.6)\n"
            "    time.sleep(0.1)\n"
            "finally:\n"
            "    pyautogui.mouseUp()\n"
            "time.sleep(0.3)"
        )
    return None


class OSWorldProvider(EnvironmentProvider):
    name = "osworld"
    summary = "An OSWorld task VM reached at OPERON_OSWORLD_URL (benchmark runs, KAN-169)."
    # Not the host: the loop must not wrap this executor in the host ToolExecutor (host files and
    # shell). build_executor() wraps it itself, with a runner that acts on the VM (KAN-273).
    runs_on_host = False
    throwaway = True
    external_machine = True  # the VM is managed outside Operon: no guest agent, nothing booted (start budget 0)

    def __init__(self, *, url: str | None = None) -> None:
        self.url = (url if url is not None else get_settings().osworld_url).strip().rstrip("/")

    def platform(self) -> str:
        return "linux"

    def check(self) -> ProviderCheck:
        if not self.url:
            return ProviderCheck(False, ("Set OPERON_OSWORLD_URL to the OSWorld VM's server, "
                                         "for example http://127.0.0.1:5000.",))
        try:
            ok = httpx.get(f"{self.url}/screenshot", timeout=15, trust_env=False).status_code == 200
        except httpx.HTTPError as exc:
            return ProviderCheck(False, (f"The OSWorld VM at {self.url} did not answer ({exc}).",))
        return ProviderCheck(ok, () if ok else (f"The OSWorld VM at {self.url} did not return a screenshot.",))

    def build_executor(self):
        executor = OSWorldExecutor(self.url)
        tools = enabled_tools()
        structure = structure_enabled()
        if not tools and not structure:
            return executor
        from operon.executor.tools import ToolExecutor

        runner = None
        if tools:
            from operon.environments.osworld_tools import OSWorldToolRunner

            runner = OSWorldToolRunner(tools, executor._shell)
        # Structure tools alone (tools off) still need the wrapper; its default runner refuses file/shell calls.
        return ToolExecutor(
            executor, tools, structure_tools=structure, runner=runner, read_only=structure_read_only()
        )


# How the guards inside a snippet start their message; both exit before any key goes down.
_GUARD_REFUSALS = (UNKNOWN_KEY_MESSAGE.split("{")[0], "cannot hold key ")


def _guard_refused(reply: dict[str, Any]) -> bool:
    return any(line.startswith(_GUARD_REFUSALS) for line in str(reply.get("error") or "").splitlines())


class _StoppedBeforeLaunch(Exception):
    """A batch's stop check blocked a launch after the launch's own screenshot; the batch loop reports it."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _batch_stopped(batch: AgentAction, child: AgentAction, index: int, reason: str) -> ExecutedAction:
    return ExecutedAction(
        action=batch, success=False, failure_category=FailureCategory.EXECUTION_ERROR,
        **batch_blocked_fields(child, reason, index))


class OSWorldExecutor:
    """The executor surface the loop uses, over an OSWorld VM's HTTP server."""

    def __init__(self, base_url: str, *, artifact_dir: str | Path | None = None,
                 transport: httpx.AsyncBaseTransport | None = None, trusted_host: str | None = None,
                 post_action_wait_s: float | None = None, guest: GuestOS = LINUX_GUEST) -> None:
        self._guest = guest
        self.base_url = base_url.rstrip("/")
        self._trusted_host = trusted_host  # the one non-loopback address a secret may go to
        self._dir = Path(artifact_dir) if artifact_dir is not None else desktop_artifacts_dir()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self.batch_child_check = None
        self._current_run_id: str | None = None  # the run stepping on the VM, whose live picture this is
        # The screenshot the model last saw (KAN-293): the servo compares the target square with it.
        self._seen_png: bytes | None = None
        self._structure_backend: StructureBackend | None = None
        self._small_frames = SmallFrameBuffer()
        self._post_action_wait_s = (get_settings().osworld_post_action_wait_s
                                    if post_action_wait_s is None else max(0.0, post_action_wait_s))

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=_TIMEOUT,
                                             transport=self._transport, trust_env=False)
        return self._client

    @property
    def structure_backend(self) -> StructureBackend | None:
        """The control reader/actor for read_controls / act_on_controls (KAN-273), or None when
        both structure switches are off. Made on first use."""
        if not self._guest.structure or not structure_enabled():
            return None
        if self._structure_backend is None:
            from operon.environments.osworld_structure import OSWorldStructureBackend

            self._structure_backend = OSWorldStructureBackend(self)
        return self._structure_backend

    async def _shell(self, argv: list[str]) -> dict[str, Any]:
        response = await self._http().post("/execute", json={"command": argv, "shell": False})
        response.raise_for_status()
        reply = response.json()
        if not isinstance(reply, dict):
            # Valid JSON but not OSWorld's object: the command ran, the answer is unreadable.
            raise ValueError(f"OSWorld VM answered with a JSON {type(reply).__name__}, not an object")
        return reply

    async def capture(self) -> CaptureFrame:
        # Retry first (KAN-370), then label what is left as the VM's own failure (KAN-369), the same order
        # as the guest capture in remote.py: the retry sees the raw httpx error, the run sees environment_error.
        frame, png = await self._unavailable_on_error(self._grab_with_retry())
        self._seen_png = png  # the step's screenshot, the one the model decides on
        return frame

    async def _grab_with_retry(self) -> tuple[CaptureFrame, bytes]:
        """The step's screenshot, tried again on a 5xx or a dropped connection (KAN-370). Only GET /screenshot
        is retried: it changes nothing on the VM, while a retried click or type could run twice. The first try
        keeps the client's limit, as before; each retry and its pause fit in the time left of the budget. That
        budget starts before the first try, so a 5xx that arrives late (after about 28 s) gets no retry."""
        deadline = time.monotonic() + _CAPTURE_RETRY_BUDGET_S
        for attempt in range(_CAPTURE_ATTEMPTS):
            try:
                if attempt == 0:
                    return await self._grab()
                # httpx limits each connect and each read, not the whole request, so a server that trickles
                # its answer could outlast the budget: bound the whole retry by the time left (Codex on #505).
                left = deadline - time.monotonic()
                timeout = httpx.Timeout(left, connect=min(10.0, left))
                try:
                    return await asyncio.wait_for(self._grab(timeout=timeout), timeout=left)
                except asyncio.TimeoutError as exc:
                    raise httpx.ReadTimeout(f"OSWorld screenshot retry outlasted the {left:.1f} s left") from exc
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                if attempt == _CAPTURE_ATTEMPTS - 1 or not _retryable_grab_error(exc):
                    raise
                pause = _CAPTURE_BACKOFF_S[min(attempt, len(_CAPTURE_BACKOFF_S) - 1)]
                left = deadline - time.monotonic() - pause
                if left < 1.0:
                    raise
                logger.warning("OSWorld screenshot failed (%s); trying again in %.0f s (try %d of %d)",
                               _grab_error_text(exc), pause, attempt + 2, _CAPTURE_ATTEMPTS)
                await asyncio.sleep(pause)
        raise AssertionError("unreachable: the last try returns or raises")

    async def peek_frame(self) -> CaptureFrame | None:
        """The fresh look's extra screenshot (KAN-267): one GET /screenshot, which OSWorld
        answers with no side effects. It is not what the model saw, so the servo keeps the step's."""
        frame, _ = await self._unavailable_on_error(self._grab(timeout=PEEK_REQUEST_TIMEOUT_S))
        return frame

    @staticmethod
    async def _unavailable_on_error(grab: Awaitable[tuple[CaptureFrame, bytes]]) -> tuple[CaptureFrame, bytes]:
        """A screenshot grab, with the VM server's own failure raised as EnvironmentUnavailableError (KAN-369)."""
        try:
            return await grab
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                why = f"HTTP {exc.response.status_code}"
            else:
                why = f"{type(exc).__name__}: {exc}".rstrip(": ")
            raise EnvironmentUnavailableError(f"OSWorld VM screenshot failed: {why}") from exc

    async def _grab(self, timeout: Any = httpx.USE_CLIENT_DEFAULT) -> tuple[CaptureFrame, bytes]:
        response = await self._http().get("/screenshot", timeout=timeout)
        response.raise_for_status()
        path = self._dir / f"osworld_{uuid4().hex[:8]}.png"
        path.write_bytes(response.content)
        with Image.open(path) as image:
            width, height = image.size
        return CaptureFrame(artifact_path=str(path), width=width, height=height), response.content

    async def execute(self, action: AgentAction) -> ExecutedAction:
        result, _ = await self.execute_with_input(action)
        return result

    async def execute_with_input(self, action: AgentAction) -> tuple[ExecutedAction, bool]:
        """``execute``, plus whether input may have reached the VM (KAN-439)."""
        result, did_input = await self._execute_one(action)
        if did_input and self._post_action_wait_s > 0:
            # The VM replies before the app has finished reacting (a dialog still closing, an app
            # still opening), so let it settle before the loop's next screenshot. Once per action,
            # once per batch; also after a batch that failed part-way, since its earlier input ran.
            settings = get_settings()
            if settings.settle_detect or settings.smart_capture:
                await self._small_frames.settle(settle_after_action, self._grab_signature, self._post_action_wait_s)
            else:  # change notes (OPERON_CHANGE_NOTE) are not made here, so only settle detect switches it
                await asyncio.sleep(self._post_action_wait_s)
        if did_input:
            # The loop moves this file to the step's after.png. A failed capture never fails the action.
            after = await self._capture_after()
            if after is not None:
                result = result.model_copy(update={"artifact_path": after})
        return result, did_input

    def pop_small_frames(self) -> list[bytes]:
        """The small frames of a moving screen since the last call (OPERON_SMART_CAPTURE)."""
        return self._small_frames.pop()

    async def _grab_signature(self, keep: Callable[[bytes], None] | None = None) -> bytes | None:
        """A screen signature for settle detection and the launch wait; None on any error (never raises).
        ``keep`` also gets the grabbed image."""
        try:
            response = await self._http().get("/screenshot", timeout=_AFTER_SHOT_TIMEOUT)
            response.raise_for_status()
            if keep is not None:
                await asyncio.to_thread(keep, response.content)  # decoding and shrinking stay off the event loop
            return frame_signature(response.content)
        except Exception:  # a lost grab only ends the wait early
            logger.debug("OSWorld signature grab skipped", exc_info=True)
            return None

    async def _wait_for_screen_change(self, before: bytes | None) -> bool:
        """After a launch: poll the screen until it differs from ``before`` or the limit passes.
        True if a change was seen (or no wait was possible), False if the limit ran out."""
        if before is None:
            logger.debug("OSWorld launch wait skipped: the before screenshot failed")
            return True
        deadline = time.monotonic() + _LAUNCH_WAIT_S
        for _ in range(math.ceil(_LAUNCH_WAIT_S / _LAUNCH_POLL_S)):
            await asyncio.sleep(_LAUNCH_POLL_S)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:  # a slow screenshot endpoint must not stretch the wait past its limit
                now = await asyncio.wait_for(self._grab_signature(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            if now is not None and change_ratio(before, now) > QUIET_THRESHOLD:
                return True
        return False

    async def _capture_after(self) -> str | None:
        try:
            response = await self._http().get("/screenshot", timeout=_AFTER_SHOT_TIMEOUT)
            response.raise_for_status()
            path = self._dir / f"osworld_after_{uuid4().hex[:8]}.png"
            path.write_bytes(response.content)
            return str(path)
        except Exception:  # the after shot is a record; losing it must not fail the action
            logger.debug("OSWorld after screenshot skipped", exc_info=True)
            return None

    async def _execute_one(self, action: AgentAction, *, in_batch: bool = False) -> tuple[ExecutedAction, bool]:
        """Run one action; the flag says whether it sent input to the VM (so a post-action wait applies).
        A failed single action counts as input when its command may have reached the VM (no answer in time,
        a dropped or unreadable reply, a server error), when the VM refused its command (it did run and may
        have got part way, KAN-469; not when the command's own key guard stopped it first) and when a TYPE failed after its first command. One that never reached the VM (a
        connect error or timeout, no free connection, a 4xx) sent none; a part-failed batch reports its
        earlier children's input."""
        if action.action_type is ActionType.BATCH:
            detail: list[str] = []
            any_input = False
            for index, child in enumerate(action.actions or []):
                check = self.batch_child_check
                if index > 0 and check is not None:
                    blocked = await check(child)
                    if blocked is not None:
                        return _batch_stopped(action, child, index, blocked), any_input
                try:
                    result, child_input = await self._execute_one(child, in_batch=in_batch or index > 0)
                except _StoppedBeforeLaunch as stop:  # a stop seen after the launch's own screenshot
                    return _batch_stopped(action, child, index, stop.reason), any_input
                note_step_frame(result.artifact_path)  # KAN-552
                any_input = any_input or child_input
                detail.append(f"{child.action_type.value}:{'ok' if result.success else 'failed'}")
                if not result.success:
                    # KAN-291: batch_failed_index lets the adapter answer the calls before this one as "OK".
                    return ExecutedAction(
                        action=action, success=False,
                        **batch_failure_fields(child, result, index),
                        artifact_path=result.artifact_path, execution_trace=result.execution_trace,
                        failure_category=result.failure_category, failure_stage=result.failure_stage), any_input
            return ExecutedAction(action=action, success=True, detail=f"Executed batch: {', '.join(detail)}"), any_input
        t = action.action_type
        masks: tuple[str, ...] = ()  # replaced once the text is resolved, so every error below is masked
        try:
            if t in (ActionType.STOP, ActionType.WAIT_FOR_USER):
                return ExecutedAction(action=action, success=True, detail=f"{t.value}: nothing to do"), False
            if t is ActionType.WAIT:
                await asyncio.sleep((action.wait_ms or 1000) / 1000)
                return ExecutedAction(action=action, success=True, detail=f"Waited {action.wait_ms or 1000} ms"), False
            if t is ActionType.LAUNCH_APP:
                from operon.agent.app_catalog import launch_targets

                command = launch_targets().get((action.text or "").strip().lower())
                if command is None:
                    return _failed(action, f"launch_app: '{action.text}' is not a catalog application"), False
                # KAN-294: wait for the launch only when the post-action wait is on (0 turns it all off).
                waiting = self._post_action_wait_s > 0
                before = None
                if waiting and not in_batch:
                    # What the model saw: no extra await before the launch. Without it, skip the wait.
                    waiting = self._seen_png is not None
                    before = frame_signature(self._seen_png) if self._seen_png is not None else None
                elif waiting:  # in a batch earlier children changed the screen, so look fresh
                    try:
                        before = await asyncio.wait_for(self._grab_signature(), timeout=_LAUNCH_BEFORE_S)
                    except asyncio.TimeoutError:
                        before = None
                    # KAN-207: the fresh grab above is an await after the batch's stop check, so check again
                    # before launching. A launch with no fresh grab has no such await and needs no recheck.
                    recheck = self.batch_child_check
                    blocked = await recheck(action) if recheck is not None else None
                    if blocked is not None:
                        raise _StoppedBeforeLaunch(blocked)
                try:
                    launch_reply = await self._shell(self._guest.launch(command))
                except (httpx.HTTPError, ValueError) as exc:
                    if not request_may_have_run(exc):
                        raise  # nothing ran: the outer handler reports it as no input
                    return _failed(action, f"OSWorld VM gave no good answer, the launch may have run: {exc}"), True
                if self._guest.checks_launch_reply and (launch_reply.get("status") == "error"
                                                        or launch_reply.get("returncode", 0) not in (0, None)):
                    shown = shown_text(json.dumps(launch_reply))
                    return _failed(action, f"VM refused launch_app: the launch may have run: {shown}"), True  # may have run: counts as input
                seen = await self._wait_for_screen_change(before) if waiting else True
                note = "" if seen else f" (no screen change seen within {_LAUNCH_WAIT_S:g} s)"
                return ExecutedAction(action=action, success=True, detail=f"Launched {action.text}{note}"), True
            if t in (ActionType.PRESS_KEY, ActionType.HOTKEY):
                raw = action.key or ""
                blocked = blocked_chord(raw)
                if blocked is not None:
                    return _failed(action, blocked_chord_message(blocked)), False
                keys = [normalize_key(raw)] if t is ActionType.PRESS_KEY else hotkey_keys(raw)
                if "" in keys:
                    return _failed(action, empty_key_message(raw)), False
                unknown = unknown_keys(keys, KNOWN_KEYS)
                if unknown:
                    return _failed(action, unknown_key_message(unknown, raw)), False
            not_modifier = hover_refusal(action.modifiers) if t is ActionType.HOVER else None
            not_modifier = not_modifier or held_key_refusal(action.modifiers, t.value.replace("_", " "))
            if not_modifier is not None:
                return _failed(action, not_modifier), False
            # is_input_zone is never set. It does not skip the servo (KAN-194).
            if t in _SERVO_ACTIONS and action.x is not None and action.y is not None:
                blank = await self._blank_target(action)
                if blank is not None:
                    return blank, False
            # KAN-103: the value goes only into the snippet sent to the VM, never into `action`.
            secret_values: tuple[str, ...] = ()
            secret_spans: tuple[tuple[int, int], ...] = ()
            to_type = action
            if t is ActionType.TYPE and action.text:
                try:
                    resolved, secret_values, secret_spans = resolve_text_spans(action.text.replace("\r\n", "\n"))
                except SecretError as exc:
                    return _failed(action, f"type failed: {exc}"), False
                if secret_values and not secret_endpoint_ok(self.base_url, self._trusted_host):
                    return _failed(action, "type failed: the OSWorld VM is not at a loopback address"), False
                if secret_values and not resolved.isascii():
                    # Keep non-ASCII secrets and non-ASCII text mixed with secrets refused (fail closed).
                    # ASCII secrets may contain "<" or share text with it: _operon_type types "<" through the
                    # guest's typer (Linux: XTest on a remapped keycode; Windows: SendInput Unicode), never
                    # via the clipboard, and replies still mask secrets.
                    if any(not value.isascii() for value in secret_values):
                        return _failed(action, "type failed: this secret has a character with no key on this keyboard"), False
                    return _failed(action, "type failed: text with a secret can't also hold a character with no key "
                                           "on this keyboard; type the secret on its own"), False
                to_type = action.model_copy(update={"text": resolved})
            pieces = type_pieces(to_type.text or "", keep_spans=secret_spans) if t is ActionType.TYPE else None
            masks = secret_values
            snippets = snippets_for_pieces(to_type, pieces, guest=self._guest)
            if snippets is None:
                return _failed(action, f"{t.value} is not supported on an OSWorld machine"), False
            typed = 0
            total = len(to_type.text or "")
            for index, snippet in enumerate(snippets):
                check = self.batch_child_check
                if index > 0 and check is not None:
                    # Inside a BATCH this is the batch's full check; a top-level TYPE gets a stop-only
                    # check (loop.py `_install_batch_child_check`).
                    # `action`, not `to_type`: the check never sees a secret's value.
                    reason = await check(action)
                    if reason is not None:
                        return _typed_failed(action, redact(f"Stopped {_typed_phrase(typed, total, bool(secret_values))}: {reason}",
                                                            masks), typed, bool(secret_values)), True
                script = "import pyautogui; pyautogui.FAILSAFE = False\n" + snippet
                try:
                    reply = await self._shell([self._guest.interpreter, "-c", script])
                except (httpx.HTTPError, ValueError) as exc:
                    if index == 0:
                        if request_may_have_run(exc):
                            # The request may have reached the VM (no answer in time, the reply dropped or
                            # unreadable, or a server error): whatever the action, it may have clicked, pressed,
                            # selected the field or typed already, so count it as input. A connect or pool timeout, a connect error or a 4xx
                            # (nothing ran) still goes to the outer handler as no input.
                            no_answer = redact(f"OSWorld VM gave no good answer, the {t.value} may have partly run: {exc}", masks)
                            # KAN-432: the rest of a long text was never sent, so none of it is confirmed.
                            return (_typed_failed(action, no_answer, 0, bool(secret_values))
                                    if pieces is not None and len(pieces) > 1 else _failed(action, no_answer)), True
                        raise
                    return _typed_failed(action, redact(f"OSWorld VM unreachable {_typed_phrase(typed, total, bool(secret_values))}: {exc}",
                                                        masks), typed, bool(secret_values)), True
                if reply.get("status") == "error" or reply.get("returncode", 0) not in (0, None):
                    so_far = f" {_typed_phrase(typed, total, bool(secret_values))}" if index else ""
                    shown = shown_text(json.dumps(redact(reply, masks)))  # any stored value, not only the typed ones
                    # KAN-469: a refused command did run and may have got part way, so it counts as input.
                    # KAN-457: the done check reads the prefix "VM refused type: ", so the note goes after it.
                    # The snippet's own guard raised before any input: that command did not get part way.
                    guarded = t is not ActionType.TYPE and _guard_refused(reply)
                    if t is ActionType.TYPE:
                        half = "" if index else "the field may hold part of the text: "
                    elif guarded:
                        half = ""
                    else:
                        dropped = ", so something may have been dragged or dropped" if t is ActionType.DRAG else ""
                        half = f"the {t.value.replace('_', ' ')} may have partly run{dropped}: "
                    refused = redact(f"VM refused {t.value}{so_far}: {half}{shown}", masks)
                    # KAN-432: a TYPE refused on its first command confirms none of its text (typed is 0).
                    return (_typed_failed(action, refused, typed, bool(secret_values)) if t is ActionType.TYPE
                            else _failed(action, refused)), index > 0 or not guarded
                if pieces is not None:
                    typed += len(pieces[index])
            return ExecutedAction(action=action, success=True, detail=f"Executed {t.value}{holding_phrase(action.modifiers)} on the OSWorld VM"), True
        except httpx.HTTPError as exc:
            return _failed(action, redact(f"OSWorld VM unreachable: {exc}", masks)), False

    async def _blank_target(self, action: AgentAction) -> ExecutedAction | None:
        """Visual servo (an invariant: every click goes through it): refuse a click whose
        target region of the VM's screen is uniform now but was not in the screenshot the model
        saw, so stale coordinates do not spend the action. A spot that was already blank when the
        model chose it (an empty text box or document, KAN-293) is what the model meant to click."""
        x, y = int(action.x or 0), int(action.y or 0)
        try:
            response = await self._http().get("/screenshot")
            response.raise_for_status()
            variance = region_variance(response.content, x, y)
        except Exception:  # a screenshot that cannot be read must not block the action
            logger.debug("OSWorld visual servo skipped", exc_info=True)
            return None
        if variance is None or variance > _SERVO_THRESHOLD:
            return None
        same_blank = False
        if self._seen_png is not None:
            try:
                seen = region_variance(self._seen_png, x, y)
                if seen is not None and seen <= _SERVO_THRESHOLD:
                    # Still blank, and the same colour: a different blank thing (a dialog's plain area
                    # over a white field) has not moved over the spot.
                    before, now = region_mean(self._seen_png, x, y), region_mean(response.content, x, y)
                    same_blank = (before is not None and now is not None
                                  and max(abs(a - b) for a, b in zip(before, now)) <= _SERVO_SAME_COLOUR)
            except Exception:  # an unreadable earlier frame leaves the plain blank check
                logger.debug("OSWorld visual servo: model's screenshot unreadable", exc_info=True)
        if same_blank:
            logger.info("OSWorld visual servo: (%s, %s) was the same blank in the model's screenshot; allowed", x, y)
            return None
        logger.warning("CoordDriftWarning: uniform region at (%s, %s)", action.x, action.y)
        return _failed(
            action, f"visual servo: blank region at ({action.x}, {action.y}); target may have shifted",
            FailureCategory.EXECUTION_TARGET_NOT_FOUND,
        ).model_copy(update={"visual_variance": variance})

    # Surface the loop calls that has nothing to do on a task VM OSWorld resets itself.
    async def reset_desktop(self) -> None: ...
    async def context_reset(self) -> None: ...
    async def session_reset(self, start_url: str | None = None) -> None: ...
    def close_apps_when_done(self, run_id: str) -> None: ...
    async def aclose_run(self, run_id: str) -> int:
        return 0

    def set_current_run_id(self, run_id: str) -> None:
        self._current_run_id = run_id

    async def live_frame_png(self, run_id: str) -> bytes | None:
        """The VM's screen for the run on it, or None for any other run (KAN-606)."""
        if run_id is None or run_id != self._current_run_id:
            return None
        try:
            response = await self._http().get("/screenshot")
        except httpx.HTTPError:
            return None
        return response.content if response.status_code == 200 else None

    async def user_input(self, run_id: str, *, input_type: str, **kwargs: Any) -> bool:
        return False

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _retryable_grab_error(exc: Exception) -> bool:
    """A screenshot error worth one more try (KAN-370): a 5xx from the VM's server, or a connection that failed
    or dropped. A 4xx is a real refusal, and a timeout is not retried (a read timeout already waited the client's
    read limit, a connect timeout 10 s), so neither is retried."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError) and not isinstance(exc, httpx.TimeoutException)


def _grab_error_text(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


def _typed_phrase(typed: int, total: int, secret: bool = False) -> str:
    """How far a multi-command TYPE got: a piece that failed may have typed part of itself.
    With a secret in the text no counts are given: they would reveal the secret's length."""
    if secret:
        return "after typing part of the text"
    return f"after typing at least {typed} of {total} characters"


def _typed_failed(action: AgentAction, detail: str, typed: int, secret: bool) -> ExecutedAction:
    """A failed type that stopped between chunks: the confirmed prefix is data, not only text (KAN-344).
    A secret keeps none, so no count is given (it would show the secret's length)."""
    return ExecutedAction(action=action, success=False, detail=detail, failure_category=FailureCategory.EXECUTION_ERROR,
                          typed_prefix_chars=0 if secret else typed)


def _failed(action: AgentAction, detail: str,
            category: FailureCategory = FailureCategory.EXECUTION_ERROR) -> ExecutedAction:
    return ExecutedAction(action=action, success=False, detail=detail, failure_category=category)


# DRAG is gated on its start point (x, y), which is pressed like a click (KAN-174). TYPE is not
# gated, as on DesktopExecutor: typing goes into an empty editor or field, which is blank (KAN-293).
_SERVO_ACTIONS = {ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK, ActionType.RIGHT_CLICK,
                  ActionType.DRAG}


def _region_bytes(png: bytes, x: int, y: int, radius: int) -> bytes | None:
    """The RGB bytes of the square around (x, y), or None when it lies outside the image."""
    import io

    with Image.open(io.BytesIO(png)) as image:
        rgb = image.convert("RGB")
        box = (max(0, x - radius), max(0, y - radius), min(rgb.width, x + radius), min(rgb.height, y + radius))
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return rgb.crop(box).tobytes()


def region_variance(png: bytes, x: int, y: int, radius: int = _SERVO_RADIUS) -> float | None:
    """Variance of the RGB bytes in the square around (x, y), as DesktopExecutor's servo measures it."""
    raw = _region_bytes(png, x, y, radius)
    if raw is None:
        return None
    mean = sum(raw) / len(raw)
    return sum((b - mean) ** 2 for b in raw) / len(raw)


def region_mean(png: bytes, x: int, y: int, radius: int = _SERVO_RADIUS) -> tuple[float, float, float] | None:
    """Mean red, green and blue of the square around (x, y)."""
    raw = _region_bytes(png, x, y, radius)
    if raw is None:
        return None
    n = len(raw) // 3
    return sum(raw[0::3]) / n, sum(raw[1::3]) / n, sum(raw[2::3]) / n
