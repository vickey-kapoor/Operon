"""Held keys on a real Windows desktop (KAN-292), run by CI's "Test (Windows)" job.

GitHub's windows-latest runner has an interactive desktop, so the real ``DesktopExecutor`` can
move a real mouse and press real keys there. The module is skipped everywhere else, and also on
a developer's own Windows PC (it only runs when ``GITHUB_ACTIONS=true``), because it drives the
mouse and keyboard for real.

A small Tk window holds an extended-selection Listbox and a menu bar. The cases:

* a shift-click selects the range between two clicks (the bug: it ran as a plain click);
* five shift-clicks in a row do not open the Sticky Keys prompt;
* an alt-click and a win-click leave neither the menu bar active nor the Start menu open, an
  alt+shift-click and a ctrl+shift-click leave the keyboard layout as it was (when a second layout
  is installed), the window in front is still ours, and no key is left held down;
* with the mask key switched off a win-click does leave a trace (proven on the runner), which shows
  the assertions above can fail. Alt, the Sticky Keys count and the layout pairs left no trace on the
  runner even without the mask (measured on CI job 141844244488), so their controls are strict
  xfails and those masks are kept as safeguards for real desktops, not reproduced here.

The window is found by its rows' coordinates, which the app writes to a file once it is shown.
Waits poll for the thing they wait for. A few cannot (they wait for something *not* to happen: a
prompt that would appear about a second after the fifth shift) and are long on purpose, with a
comment. Every failure says what it saw: this module could not be run locally.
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

from tests.desktop_e2e.helpers import WHEN_SHOWN_SOURCE

pytestmark = pytest.mark.skipif(
    not (sys.platform == "win32" and os.environ.get("GITHUB_ACTIONS") == "true"),
    reason="drives the real mouse and keyboard: only on GitHub's Windows runner",
)

ROWS = 6
APP_SOURCE = WHEN_SHOWN_SOURCE + textwrap.dedent(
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


    def row_points():
        rows = []
        for index in range(%d):
            cell = box.bbox(index)
            if cell is None:  # not laid out yet
                return []
            x, y, width, height = cell
            rows.append([box.winfo_rootx() + x + 50, box.winfo_rooty() + y + height // 2])
        return rows


    def ready():
        rows = row_points()
        with open(os.path.join(out, "ready.tmp"), "w") as handle:
            json.dump({"rows": rows}, handle)
        os.replace(os.path.join(out, "ready.tmp"), os.path.join(out, "ready.json"))


    root.update()
    when_shown(root, ready, spots=lambda: [(root, x, y) for x, y in row_points()])
    root.mainloop()
    '''
) % (ROWS, ROWS)

VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN = 0x10, 0x11, 0x12, 0x5B, 0x5C
SPI_GETSTICKYKEYS, SPI_SETSTICKYKEYS = 0x003A, 0x003B
SKF_STICKYKEYSON, SKF_HOTKEYACTIVE, SKF_CONFIRMHOTKEY = 0x1, 0x4, 0x8
WINDOW_TITLE = "Operon KAN-292 held keys"
GUI_INMENUMODE, GUI_SYSTEMMENUMODE, GUI_POPUPMENUMODE = 0x4, 0x8, 0x10


def _wait_for(predicate, what: str, timeout: float = 60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.25)
    # AssertionError, not pytest.fail: the strict xfail controls expect exactly this (raises=AssertionError)
    raise AssertionError(f"timed out after {timeout:.0f}s waiting for {what}")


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
def app(tmp_path_factory, layouts):
    out = tmp_path_factory.mktemp("held_keys_app")
    process = subprocess.Popen([sys.executable, "-c", APP_SOURCE, str(out)])  # our own source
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
    except Exception:  # nothing to clean up on a failed start
        pass


def _click(executor, rows, index: int, *modifiers: str):
    from operon.models.policy import ActionType, AgentAction

    x, y = rows[index]
    action = AgentAction(action_type=ActionType.CLICK, x=x, y=y, modifiers=list(modifiers) or None)
    result = asyncio.run(executor.execute(action))
    assert result.success, f"click on row {index} holding {modifiers or 'nothing'} failed: {result.detail}"
    return result


def _read_selection(app) -> list[int]:
    text = app["selection"].read_text() if app["selection"].exists() else ""
    return [int(part) for part in text.split(",") if part]


def _selection(app, expected: list[int], timeout: float = 15.0) -> list[int]:
    """The selection the app reports, polled until it is ``expected`` (the app writes the file from
    its own event loop, a moment after the click). Returns what it last saw when the time is up, so
    the assertion that follows says what was there instead of timing out blind."""
    deadline = time.monotonic() + timeout
    seen = _read_selection(app)
    while seen != expected and time.monotonic() < deadline:
        time.sleep(0.1)
        seen = _read_selection(app)
    return seen


def _foreground_title() -> str:
    import ctypes

    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    length = user32.GetWindowTextLengthW(hwnd)
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value


def _layout_handles() -> list[int]:
    import ctypes

    user32 = ctypes.windll.user32
    count = user32.GetKeyboardLayoutList(0, None)
    handles = (ctypes.c_void_p * max(count, 1))()
    user32.GetKeyboardLayoutList(count, handles)
    return [int(h or 0) for h in handles[:count]]


def _sticky_keys_flags() -> int:
    import ctypes
    from ctypes import wintypes

    class STICKYKEYS(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwFlags", wintypes.DWORD)]

    info = STICKYKEYS()
    info.cbSize = ctypes.sizeof(STICKYKEYS)
    assert ctypes.windll.user32.SystemParametersInfoW(SPI_GETSTICKYKEYS, info.cbSize, ctypes.byref(info), 0)
    return int(info.dwFlags)


def _set_sticky_keys_flags(flags: int) -> None:
    import ctypes
    from ctypes import wintypes

    class STICKYKEYS(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwFlags", wintypes.DWORD)]

    info = STICKYKEYS(ctypes.sizeof(STICKYKEYS), flags)
    ctypes.windll.user32.SystemParametersInfoW(SPI_SETSTICKYKEYS, info.cbSize, ctypes.byref(info), 0)


@pytest.fixture
def sticky_keys_hotkey():
    """Sticky Keys' five-shift shortcut switched on for the test (it can be off on a runner image,
    which would make the test pass for nothing), and the original setting put back after it."""
    original = _sticky_keys_flags()
    wanted = original | SKF_HOTKEYACTIVE | SKF_CONFIRMHOTKEY
    try:
        if wanted != original:
            _set_sticky_keys_flags(wanted)
        yield
    finally:
        _set_sticky_keys_flags(original)


@pytest.fixture(scope="module")
def layouts():
    """A second keyboard layout (German) loaded for the module, so that the layout-switch hotkeys
    have something to switch to; unloaded after if it was not there before. The list may still hold
    one layout on a runner that refuses the load: the layout test then skips itself."""
    import ctypes

    user32 = ctypes.windll.user32
    user32.LoadKeyboardLayoutW.restype = ctypes.c_void_p
    user32.UnloadKeyboardLayout.argtypes = [ctypes.c_void_p]
    before = _layout_handles()
    loaded = None
    if len(before) < 2:
        loaded = user32.LoadKeyboardLayoutW("00000407", 0)
    try:
        yield _layout_handles()
    finally:
        if loaded and int(loaded) not in before:
            user32.UnloadKeyboardLayout(ctypes.c_void_p(loaded))


@pytest.fixture(autouse=True)
def _no_real_mask_tap():
    """Shadows tests/executor/conftest.py's fixture of the same name: on the runner the real
    ``keybd_event`` must run, so the 0xE8 mask is proven and not just the F15 fallback."""
    yield


_MASK_WARNING = "could not tap virtual key 0xE8"


def _assert_real_mask_was_tapped(caplog) -> None:
    assert _MASK_WARNING not in caplog.text, "the 0xE8 tap failed and the F15 fallback was used"


def test_a_shift_click_selects_the_range(app, executor, caplog) -> None:
    rows = app["rows"]
    _click(executor, rows, 1)
    assert _selection(app, [1]) == [1], "the plain click should select only row 1"

    _click(executor, rows, 4, "shift")

    assert _selection(app, [1, 2, 3, 4]) == [1, 2, 3, 4], "a shift-click must extend the selection, not replace it"
    assert _keys_still_down() == []
    _assert_real_mask_was_tapped(caplog)


def test_five_shift_clicks_in_a_row_do_not_open_sticky_keys(app, executor, sticky_keys_hotkey, caplog) -> None:
    rows = app["rows"]
    _click(executor, rows, 0)
    assert _selection(app, [0]) == [0]
    before = [t for t in _visible_window_titles() if "sticky keys" in t.lower()]

    for index in (1, 2, 3, 4, 5):  # five shift presses back to back: the Sticky Keys hotkey
        _click(executor, rows, index, "shift")
    assert _selection(app, [0, 1, 2, 3, 4, 5]) == [0, 1, 2, 3, 4, 5], "the shift-clicks did not all land"
    # An absence cannot be polled for: Windows shows the prompt about a second after the fifth press,
    # so wait several times that before looking.
    time.sleep(4.0)

    after = [t for t in _visible_window_titles() if "sticky keys" in t.lower()]
    assert after == before, f"a Sticky Keys window opened: {after}"
    assert not _sticky_keys_flags() & SKF_STICKYKEYSON, "Sticky Keys was switched on without a prompt"
    assert _foreground_title() == WINDOW_TITLE
    assert _keys_still_down() == []
    _assert_real_mask_was_tapped(caplog)


def _settle() -> None:
    """Wait for a hotkey's effect to show up (the Start menu and menu mode appear a moment after the
    key goes up). It is a wait for something not to happen, so it is long on purpose."""
    time.sleep(2.5)


@pytest.mark.parametrize(
    "modifiers", [("alt",), ("win",), ("alt", "shift"), ("ctrl", "shift"), ("ctrl", "win"), ("ctrl", "alt")]
)
def test_releasing_alt_or_win_opens_no_menu_and_leaves_our_window_in_front(app, executor, modifiers, caplog) -> None:
    rows = app["rows"]
    _click(executor, rows, 2)
    assert _selection(app, [2]) == [2]

    _click(executor, rows, 3, *modifiers)
    _settle()
    _, flags = _foreground_state()

    menu_modes = flags & (GUI_INMENUMODE | GUI_SYSTEMMENUMODE | GUI_POPUPMENUMODE)
    assert menu_modes == 0, f"a menu is active after releasing {'+'.join(modifiers)} (GUI flags {flags:#x})"
    assert _foreground_title() == WINDOW_TITLE, (
        f"the window in front changed after releasing {'+'.join(modifiers)}: {_foreground_title()!r}"
    )
    assert _keys_still_down() == []
    if "shift" in modifiers:
        _assert_real_mask_was_tapped(caplog)


@pytest.mark.parametrize("modifiers", [("alt", "shift"), ("ctrl", "shift")])
def test_releasing_a_layout_pair_does_not_switch_the_keyboard_layout(app, executor, layouts, modifiers, caplog) -> None:
    if len(layouts) < 2:
        pytest.skip(f"only {len(layouts)} keyboard layout is installed here, so a layout switch cannot be seen")
    rows = app["rows"]
    _click(executor, rows, 2)
    assert _selection(app, [2]) == [2]
    layout_before, _ = _foreground_state()

    _click(executor, rows, 3, *modifiers)
    _settle()
    layout_after, _ = _foreground_state()

    assert layout_after == layout_before, (
        f"the keyboard layout changed from {layout_before:#x} to {layout_after:#x} after {'+'.join(modifiers)}"
    )
    assert _foreground_title() == WINDOW_TITLE
    assert _keys_still_down() == []
    _assert_real_mask_was_tapped(caplog)


def _bring_our_window_forward() -> None:
    """Ask Windows to put our window in front, by its handle (found by title)."""
    import ctypes

    user32 = ctypes.windll.user32
    user32.FindWindowW.restype = ctypes.c_void_p
    user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
    hwnd = user32.FindWindowW(None, WINDOW_TITLE)
    if hwnd:
        # Only a hint: Windows may refuse to move the foreground, so the return value is not
        # trusted; the caller checks the foreground title itself.
        user32.SetForegroundWindow(ctypes.c_void_p(hwnd))


def _put_our_window_back(app, executor) -> None:
    """After a test that let a hotkey fire: close what it opened and get our window to the front.

    One Esc and one click were not always enough on the runner (KAN-349), so within the same 15 s
    limit the cleanup repeats Esc, a click on our window and a SetForegroundWindow on its handle
    until it is in front."""
    import pyautogui

    def in_front() -> bool:
        # Always press Esc and click once, even when our title is already in front: the trace a
        # control test looks for can be menu mode with our title still in front.
        pyautogui.press("esc")
        try:
            _click(executor, app["rows"], 0)
        except AssertionError:
            # Precaution: a click could be refused mid-cleanup (e.g. by the visual servo while a
            # menu covers the row). Keep going and retry within the same time limit.
            pass
        _bring_our_window_forward()
        time.sleep(0.25)
        return _foreground_title() == WINDOW_TITLE

    _wait_for(in_front, "our window to be in front again", timeout=15.0)


def _release_without_mask_leaves_a_trace(app, executor, monkeypatch, modifier: str) -> None:
    monkeypatch.setattr("operon.executor.desktop._mask_key", lambda pressed: None)
    rows = app["rows"]
    _click(executor, rows, 2)
    assert _selection(app, [2]) == [2]
    try:
        _click(executor, rows, 3, modifier)

        def left_a_trace() -> bool:
            _, flags = _foreground_state()
            in_menu = flags & (GUI_INMENUMODE | GUI_SYSTEMMENUMODE | GUI_POPUPMENUMODE)
            return bool(in_menu) or _foreground_title() != WINDOW_TITLE

        _wait_for(left_a_trace, f"a menu mode or another window after an unmasked {modifier} release", timeout=10.0)
    finally:
        monkeypatch.undo()
        _put_our_window_back(app, executor)


def test_without_the_mask_key_releasing_win_across_a_click_leaves_a_trace(app, executor, monkeypatch) -> None:
    """Proves the win mask is needed (measured on the GitHub Windows runner): with the mask tap
    switched off the release is a lone win press and the Start menu / foreground window changes."""
    _release_without_mask_leaves_a_trace(app, executor, monkeypatch, "win")


@pytest.mark.xfail(strict=False, raises=AssertionError, reason=
    "on GitHub's Windows runner the injected input left no trace even without the mask "
    "(measured on job 141844244488); the mask stays as a cheap safeguard for real desktops. "
    "Not strict, so a change in the runner image cannot break unrelated PRs: if Windows starts reacting, this XPASSes and the mask is proven.")
def test_without_the_mask_key_releasing_alt_across_a_click_leaves_a_trace(app, executor, monkeypatch) -> None:
    _release_without_mask_leaves_a_trace(app, executor, monkeypatch, "alt")


_CONTROL = pytest.mark.xfail(
    strict=False,
    raises=AssertionError,
    reason=
    "on GitHub's Windows runner the injected input left no trace even without the mask "
    "(measured on job 141844244488); the mask stays as a cheap safeguard for real desktops. "
    "Not strict, so a change in the runner image cannot break unrelated PRs: if Windows starts reacting, this XPASSes and the mask is proven.",
)


@_CONTROL
def test_without_the_mask_key_five_shift_clicks_open_sticky_keys(app, executor, sticky_keys_hotkey, monkeypatch) -> None:
    """Control for the Sticky Keys case: with no mask, does the fifth shift open the prompt?"""
    monkeypatch.setattr("operon.executor.desktop._mask_key", lambda pressed: None)
    rows = app["rows"]
    _click(executor, rows, 0)
    assert _selection(app, [0]) == [0]
    before = [t for t in _visible_window_titles() if "sticky keys" in t.lower()]
    try:
        for index in (1, 2, 3, 4, 5):
            _click(executor, rows, index, "shift")

        def sticky_trace() -> bool:
            after = [t for t in _visible_window_titles() if "sticky keys" in t.lower()]
            return after != before or bool(_sticky_keys_flags() & SKF_STICKYKEYSON)

        _wait_for(sticky_trace, "a Sticky Keys trace without the mask", timeout=10.0)
    finally:
        monkeypatch.undo()
        _put_our_window_back(app, executor)


@_CONTROL
@pytest.mark.parametrize("modifiers", [("alt", "shift"), ("ctrl", "shift")])
def test_without_the_mask_key_a_layout_pair_switches_the_keyboard_layout(app, executor, layouts, monkeypatch, modifiers) -> None:
    """Control for the layout case: with no mask, does releasing the pair switch the layout?"""
    if len(layouts) < 2:
        pytest.skip(f"only {len(layouts)} keyboard layout is installed here, so a layout switch cannot be seen")
    monkeypatch.setattr("operon.executor.desktop._mask_key", lambda pressed: None)
    rows = app["rows"]
    _click(executor, rows, 2)
    assert _selection(app, [2]) == [2]
    layout_before, _ = _foreground_state()
    try:
        _click(executor, rows, 3, *modifiers)
        _wait_for(lambda: _foreground_state()[0] != layout_before, "the layout to change without the mask", timeout=10.0)
    finally:
        monkeypatch.undo()
        _put_our_window_back(app, executor)


def test_the_real_pyautogui_exposes_the_undecorated_release_functions() -> None:
    """The release path calls pyautogui.keyUp / keyDown / mouseUp through ``__wrapped__`` so the
    fail-safe corner check cannot stop a release; a pyautogui that drops it would break that silently."""
    import pyautogui

    for name in ("keyUp", "keyDown", "mouseUp"):
        assert hasattr(getattr(pyautogui, name), "__wrapped__"), f"pyautogui.{name} has no __wrapped__"
