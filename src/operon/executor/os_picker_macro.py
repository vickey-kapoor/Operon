"""Deterministic OS file-picker macro.

This is the executor-layer primitive invoked by ``NativeBrowserExecutor`` after
it clicks an upload control that opens a real OS file dialog (headed mode
only). It is intentionally thin:

1. Poll for the run's own file window (Windows only): the common file dialog
   (window class ``#32770`` with a file view in it) that belongs to the run's
   browser process. Its title is localised and is not used; another program's
   file window is never taken.
2. Bring it to the front, then type the absolute file path in short pieces,
   checking before each piece that it is still in front.
3. Check once more, and press Enter to confirm.
4. Poll for that same window to close.

Elsewhere than on Windows the macro is unavailable: Operon cannot tell there
which window is the browser's own.

The macro does *no* LLM calls, no retries, and no higher-level reasoning. It
returns a :class:`PickerMacroResult` so the caller can translate failures into
the standard executor failure categories (``PICKER_NOT_DETECTED`` /
``FILE_NOT_REFLECTED`` / ``EXECUTION_ERROR``).
"""

from __future__ import annotations

import ctypes
import functools
import sys
import time
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace
from typing import Any

try:
    import pyautogui
    _PYAUTOGUI_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - headless CI path
    _PYAUTOGUI_IMPORT_ERROR = exc

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError("pyautogui is unavailable in this environment") from _PYAUTOGUI_IMPORT_ERROR

    pyautogui = SimpleNamespace(
        write=_unavailable,
        press=_unavailable,
    )


class PickerOutcome(str, Enum):
    """Outcome of a single OS picker macro invocation."""

    SUCCESS = "success"
    PICKER_NOT_DETECTED = "picker_not_detected"
    FILE_NOT_REFLECTED = "file_not_reflected"
    NOT_IN_FRONT = "not_in_front"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class PickerMacroResult:
    """Result returned by :func:`run_os_picker_macro`."""

    outcome: PickerOutcome
    detail: str


_DIALOG_CLASS = "#32770"
_FILE_VIEW_CLASS = "DUIViewWndClassName"  # the common file dialog's folder view
_GA_ROOTOWNER = 3
_PIECE_CHARS = 16
_FRONT_TIMEOUT_S = 1.0


def _can_check_windows() -> bool:
    """Whether this system can tell which window is the browser's own."""
    return sys.platform == "win32"


@functools.lru_cache(maxsize=1)
def _user32() -> Any:
    """A private ``user32`` with full signatures: 64-bit handles stay whole and ``ctypes.windll`` is untouched."""
    if sys.platform != "win32":
        raise OSError("user32 exists only on Windows")
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    for name, restype, argtypes in (
        ("IsWindow", wintypes.BOOL, [wintypes.HWND]),
        ("IsWindowVisible", wintypes.BOOL, [wintypes.HWND]),
        ("GetClassNameW", ctypes.c_int, [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]),
        ("FindWindowExW", wintypes.HWND, [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]),
        ("GetWindowThreadProcessId", wintypes.DWORD, [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]),
        ("GetAncestor", wintypes.HWND, [wintypes.HWND, wintypes.UINT]),
        ("GetForegroundWindow", wintypes.HWND, []),
        ("SetForegroundWindow", wintypes.BOOL, [wintypes.HWND]),
    ):
        function = getattr(user32, name)
        function.restype = restype
        function.argtypes = argtypes
    return user32


def _is_browser_picker(
    class_name: str, has_file_view: bool, pid: int, owner_pid: int, browser_pid: int
) -> bool:
    """Whether a visible window with these facts is the file window of the browser ``browser_pid``.

    ``owner_pid`` is the process of its root owner: Chromium may show the dialog from a helper
    process, owned by a browser window.
    """
    return class_name == _DIALOG_CLASS and has_file_view and browser_pid in (pid, owner_pid)


def _find_picker_window(browser_pid: int) -> int | None:
    """Return the handle of the browser's visible file window, or None."""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    user32 = _user32()
    found: list[int] = []

    def process_of(hwnd: int | None) -> int:
        pid = wintypes.DWORD(0)
        if hwnd:
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        class_name = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, class_name, 256)
        if _is_browser_picker(
            class_name.value,
            bool(user32.FindWindowExW(hwnd, None, _FILE_VIEW_CLASS, None)),
            process_of(hwnd),
            process_of(user32.GetAncestor(hwnd, _GA_ROOTOWNER)),
            browser_pid,
        ):
            found.append(hwnd)
            return False
        return True

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


def _is_in_front(hwnd: int) -> bool:
    if sys.platform != "win32":
        return False
    return _user32().GetForegroundWindow() == hwnd


def _bring_to_front(hwnd: int) -> None:
    """Ask Windows to put ``hwnd`` in front. It may refuse: the caller checks."""
    if sys.platform != "win32":
        return
    try:
        _user32().SetForegroundWindow(hwnd)
    except Exception:  # the caller sees it is not in front
        pass


def _is_open(hwnd: int) -> bool:
    if sys.platform != "win32":
        return False
    user32 = _user32()
    return bool(user32.IsWindow(hwnd) and user32.IsWindowVisible(hwnd))


def _poll_for_picker(browser_pid: int, timeout_s: float, interval_s: float = 0.1) -> int | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        hwnd = _find_picker_window(browser_pid)
        if hwnd is not None:
            return hwnd
        time.sleep(interval_s)
    return None


def _ensure_in_front(hwnd: int, timeout_s: float = _FRONT_TIMEOUT_S, interval_s: float = 0.1) -> bool:
    if _is_in_front(hwnd):
        return True
    _bring_to_front(hwnd)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _is_in_front(hwnd):
            return True
        time.sleep(interval_s)
    return _is_in_front(hwnd)


def _poll_for_picker_closed(hwnd: int, timeout_s: float, interval_s: float = 0.1) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _is_open(hwnd):
            return True
        time.sleep(interval_s)
    return False


def run_os_picker_macro(
    file_path: str,
    *,
    browser_pid: int,
    appear_timeout_s: float = 3.0,
    close_timeout_s: float = 3.0,
) -> PickerMacroResult:
    """Type ``file_path`` into the browser's open file window and confirm.

    Parameters
    ----------
    file_path:
        Absolute path to type into the picker's filename field.
    browser_pid:
        Process id of the run's browser. Only its file window is typed into.
    appear_timeout_s:
        Maximum time to wait for the picker window to appear after the caller
        has already clicked the trigger button.
    close_timeout_s:
        Maximum time to wait for the picker window to close after pressing
        Enter. If it does not close, we assume the filename was not accepted
        and return :attr:`PickerOutcome.FILE_NOT_REFLECTED`.
    """
    if _PYAUTOGUI_IMPORT_ERROR is not None:
        return PickerMacroResult(
            outcome=PickerOutcome.UNAVAILABLE,
            detail="os_picker_macro unavailable: pyautogui not importable (requires headed desktop session)",
        )
    if not _can_check_windows():
        return PickerMacroResult(
            outcome=PickerOutcome.UNAVAILABLE,
            detail=(
                "os_picker_macro unavailable: Operon cannot tell on this system which window "
                "is the browser's own (Windows only)"
            ),
        )

    hwnd = _poll_for_picker(browser_pid, appear_timeout_s)
    if hwnd is None:
        return PickerMacroResult(
            outcome=PickerOutcome.PICKER_NOT_DETECTED,
            detail=f"No file window of the run's own browser appeared within {appear_timeout_s:.1f}s",
        )

    if not _ensure_in_front(hwnd):
        return PickerMacroResult(
            outcome=PickerOutcome.NOT_IN_FRONT,
            detail="the browser's file window could not be brought to the front, so nothing was typed",
        )

    linux_xtest = sys.platform.startswith("linux") and "<" in file_path
    pieces = (
        [file_path]
        if linux_xtest
        else [file_path[start:start + _PIECE_CHARS] for start in range(0, len(file_path), _PIECE_CHARS)]
    )
    for index, piece in enumerate(pieces):
        if not _is_in_front(hwnd):
            stopped = "typing stopped part way" if index else "nothing was typed"
            return PickerMacroResult(
                outcome=PickerOutcome.NOT_IN_FRONT,
                detail=f"the browser's file window lost the front, so {stopped} and Enter was not pressed",
            )
        try:
            if linux_xtest:
                from operon.executor.linux_desktop import _write_ascii

                _write_ascii(piece, gui=pyautogui, interval=0.02)
            else:
                pyautogui.write(piece, interval=0.02)
        except Exception as exc:
            return PickerMacroResult(
                outcome=PickerOutcome.UNAVAILABLE,
                detail=f"typing the path failed: {exc}",
            )

    time.sleep(0.2)

    if not _is_in_front(hwnd):
        return PickerMacroResult(
            outcome=PickerOutcome.NOT_IN_FRONT,
            detail="the browser's file window lost the front after the path was typed, so Enter was not pressed",
        )

    try:
        pyautogui.press("enter")
    except Exception as exc:
        return PickerMacroResult(
            outcome=PickerOutcome.UNAVAILABLE,
            detail=f"pyautogui.press('enter') failed: {exc}",
        )

    if not _poll_for_picker_closed(hwnd, close_timeout_s):
        return PickerMacroResult(
            outcome=PickerOutcome.FILE_NOT_REFLECTED,
            detail=(
                f"OS file picker window did not close within {close_timeout_s:.1f}s "
                "after pressing Enter; filename may have been rejected"
            ),
        )

    return PickerMacroResult(
        outcome=PickerOutcome.SUCCESS,
        detail=f"os_picker_macro typed file path and confirmed: {file_path}",
    )
