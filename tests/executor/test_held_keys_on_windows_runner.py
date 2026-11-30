"""Held keys on a real Windows desktop (KAN-292), run by CI's "Test (Windows)" job.

GitHub's windows-latest runner has an interactive desktop, so the real ``DesktopExecutor`` can
move a real mouse and press real keys there. The module is skipped everywhere else, and also on
a developer's own Windows PC (it only runs when ``GITHUB_ACTIONS=true``), because it drives the
mouse and keyboard for real.

A small Tk window holds an extended-selection Listbox and a menu bar. The cases:

* a shift-click selects the range between two clicks (the bug: it ran as a plain click);
* five shift-clicks in a row do not open the Sticky Keys prompt;
* an alt-click and an alt+shift-click leave neither the menu bar active nor another keyboard
  layout behind, and no key is left held down.

The window is found by its rows' coordinates, which the app writes to a file once it is shown.
Waits are generous and every failure says what it saw: this module could not be run when it was
written.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

pytestmark = pytest.mark.skipif(
    not (sys.platform == "win32" and os.environ.get("GITHUB_ACTIONS") == "true"),
    reason="drives the real mouse and keyboard: only on GitHub's Windows runner",
)

ROWS = 6
APP_SOURCE = textwrap.dedent(
    '''
    import ctypes
    import json
    import os
    import sys
    import tkinter as tk

    try:
        ctypes.windll.user32.SetProcessDPIAware()  # real pixels, like the executor's own process
    except Exception:
        pass

    out = sys.argv[1]
    root = tk.Tk()
    root.title("Operon KAN-292 held keys")
    root.geometry("420x360+120+120")
    menubar = tk.Menu(root)
    file_menu = tk.Menu(menubar, tearoff=0)
    file_menu.add_command(label="Nothing")
    menubar.add_cascade(label="File", menu=file_menu, underline=0)
    root.config(menu=menubar)
    box = tk.Listbox(root, selectmode="extended", exportselection=False, font=("Segoe UI", 18))
    for index in range(%d):
        box.insert("end", "Item %%d" %% index)
    box.pack(fill="both", expand=True)
    root.attributes("-topmost", True)


    def write_selection(_event=None):
        with open(os.path.join(out, "selection.txt"), "w") as handle:
            handle.write(",".join(str(i) for i in box.curselection()))


    box.bind("<<ListboxSelect>>", write_selection)


    def ready():
        root.update_idletasks()
        rows = []
        for index in range(%d):
            x, y, width, height = box.bbox(index)
            rows.append([box.winfo_rootx() + x + 50, box.winfo_rooty() + y + height // 2])
        with open(os.path.join(out, "ready.tmp"), "w") as handle:
            json.dump({"rows": rows}, handle)
        os.replace(os.path.join(out, "ready.tmp"), os.path.join(out, "ready.json"))


    root.update()
    root.after(2000, ready)  # after the window has been placed on the desktop
    root.mainloop()
    '''
) % (ROWS, ROWS)

VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN = 0x10, 0x11, 0x12, 0x5B, 0x5C
GUI_INMENUMODE, GUI_SYSTEMMENUMODE, GUI_POPUPMENUMODE = 0x4, 0x8, 0x10


def _wait_for(predicate, what: str, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.25)
    pytest.fail(f"timed out after {timeout:.0f}s waiting for {what}")


def _visible_window_titles() -> list[str]:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    titles: list[str] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def collect(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            if buffer.value:
                titles.append(buffer.value)
        return True

    user32.EnumWindows(collect, 0)
    return titles


def _foreground_state() -> tuple[int, int]:
    """(keyboard layout handle, GUI flags) of the thread that owns the foreground window."""
    import ctypes
    from ctypes import wintypes

    class GUITHREADINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD), ("hwndActive", wintypes.HWND),
            ("hwndFocus", wintypes.HWND), ("hwndCapture", wintypes.HWND), ("hwndMenuOwner", wintypes.HWND),
            ("hwndMoveSize", wintypes.HWND), ("hwndCaret", wintypes.HWND), ("rcCaret", wintypes.RECT),
        ]

    user32 = ctypes.windll.user32
    user32.GetKeyboardLayout.restype = ctypes.c_void_p
    hwnd = user32.GetForegroundWindow()
    thread = user32.GetWindowThreadProcessId(hwnd, None)
    info = GUITHREADINFO()
    info.cbSize = ctypes.sizeof(GUITHREADINFO)
    flags = info.flags if user32.GetGUIThreadInfo(thread, ctypes.byref(info)) else 0
    return int(user32.GetKeyboardLayout(thread) or 0), int(flags)


def _keys_still_down() -> list[str]:
    import ctypes

    names = {VK_SHIFT: "shift", VK_CONTROL: "ctrl", VK_MENU: "alt", VK_LWIN: "left win", VK_RWIN: "right win"}
    return [name for vk, name in names.items() if ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    out = tmp_path_factory.mktemp("held_keys_app")
    process = subprocess.Popen([sys.executable, "-c", APP_SOURCE, str(out)])  # noqa: S603 - our own source
    try:
        ready = _wait_for(lambda: (out / "ready.json").exists(), "the Tk window to report its rows")
        assert ready
        rows = json.loads((out / "ready.json").read_text())["rows"]
        yield {"rows": rows, "selection": out / "selection.txt", "out": out}
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


@pytest.fixture
def executor(tmp_path):
    from operon.executor.desktop import DesktopExecutor

    # tests/conftest.py sets OPERON_TEST_SAFE_MODE, which skips the display baseline and the servo
    # calibration; the servo check itself still runs before every click.
    instance = DesktopExecutor(artifact_dir=tmp_path, post_action_delay=0.2)
    yield instance
    try:
        asyncio.run(instance.aclose())
    except Exception:  # noqa: BLE001 - nothing to clean up on a failed start
        pass


def _click(executor, rows, index: int, *modifiers: str):
    from operon.models.policy import ActionType, AgentAction

    x, y = rows[index]
    action = AgentAction(action_type=ActionType.CLICK, x=x, y=y, modifiers=list(modifiers) or None)
    result = asyncio.run(executor.execute(action))
    assert result.success, f"click on row {index} holding {modifiers or 'nothing'} failed: {result.detail}"
    time.sleep(0.4)
    return result


def _selection(app) -> list[int]:
    time.sleep(0.5)
    text = app["selection"].read_text() if app["selection"].exists() else ""
    return [int(part) for part in text.split(",") if part]


def test_a_shift_click_selects_the_range(app, executor) -> None:
    rows = app["rows"]
    _click(executor, rows, 1)
    assert _selection(app) == [1], "the plain click should select only row 1"

    _click(executor, rows, 4, "shift")

    assert _selection(app) == [1, 2, 3, 4], "a shift-click must extend the selection, not replace it"
    assert _keys_still_down() == []


def test_five_shift_clicks_in_a_row_do_not_open_sticky_keys(app, executor) -> None:
    rows = app["rows"]
    _click(executor, rows, 0)
    before = [t for t in _visible_window_titles() if "sticky keys" in t.lower()]

    for index in (1, 2, 3, 4, 5):  # five shift presses back to back: the Sticky Keys hotkey
        _click(executor, rows, index, "shift")
    time.sleep(2.0)  # the prompt appears a moment after the fifth press

    after = [t for t in _visible_window_titles() if "sticky keys" in t.lower()]
    assert after == before, f"a Sticky Keys window opened: {after}"
    assert _keys_still_down() == []


@pytest.mark.parametrize("modifiers", [("alt",), ("alt", "shift"), ("ctrl", "shift"), ("win",)])
def test_releasing_alt_win_or_a_layout_pair_does_nothing_else(app, executor, modifiers) -> None:
    rows = app["rows"]
    _click(executor, rows, 2)
    layout_before, _ = _foreground_state()

    _click(executor, rows, 3, *modifiers)
    time.sleep(1.0)
    layout_after, flags = _foreground_state()

    assert layout_after == layout_before, (
        f"the keyboard layout changed from {layout_before:#x} to {layout_after:#x} after {'+'.join(modifiers)}"
    )
    menu_modes = flags & (GUI_INMENUMODE | GUI_SYSTEMMENUMODE | GUI_POPUPMENUMODE)
    assert menu_modes == 0, f"a menu is active after releasing {'+'.join(modifiers)} (GUI flags {flags:#x})"
    assert _keys_still_down() == []
