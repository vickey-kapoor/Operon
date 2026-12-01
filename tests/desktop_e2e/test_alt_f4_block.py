"""Alt+F4 stays blocked on a real X desktop however alt is spelled (KAN-315).

What went wrong before: the hotkey block compared the text "alt+f4", so a shortcut spelled
"altleft+f4" (a real pyautogui key name), written "f4+alt", or with extra keys around it
("ctrl+alt+f4") reached pyautogui, and XFCE closed the focused window.

This test uses the free Linux desktop container. A small Tk window is focused, then each
spelling goes through ``translate_computer_use_action`` (the payload every model backend
produces) and the real executor (the guest agent's ``LinuxDesktopExecutor``). Each must be
refused, and the window must still be open afterwards. A control step closes the window with
a real alt+F4 sent straight to pyautogui in the container, to prove the desktop does close a window on that chord.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker.
"""

from __future__ import annotations

import asyncio
import subprocess
import time

import pytest

from operon.agent.actions.translation import translate_computer_use_action

from .helpers import sh

pytestmark = pytest.mark.desktop_container

READY_FILE = "/tmp/kan315_ready"
APP_PATTERN = "python3 /tmp/kan315_ap[p].py"  # the [p] keeps pkill from matching itself

APP_SOURCE = '''\
import tkinter as tk

root = tk.Tk()
root.title("Operon KAN-315")
root.geometry("400x300+200+150")
tk.Label(root, text="close me with alt+F4", font=("DejaVu Sans", 20)).pack(expand=True)


def ready():
    root.focus_force()
    open("/tmp/kan315_ready", "w").close()


root.update()
root.after(1500, ready)  # after the window manager has placed the window
root.mainloop()
'''

SPELLINGS = ["altleft+f4", "ALTRIGHT + F4", "f4+alt", "ctrl+alt+f4", "Alt+F4"]


def _stop(desktop) -> None:
    sh(desktop, f"pkill -f '{APP_PATTERN}'; rm -f {READY_FILE}")


def _app_running(desktop) -> bool:
    return sh(desktop, f"pgrep -f '{APP_PATTERN}'").returncode == 0


@pytest.fixture
def window(desktop):
    """Start the Tk window and wait until it is shown and focused."""
    _stop(desktop)
    try:
        time.sleep(0.5)
        written = subprocess.run(
            ["docker", "exec", "-i", desktop.container, "sh", "-c", "cat > /tmp/kan315_app.py"],
            input=APP_SOURCE.encode(), capture_output=True, timeout=30, check=False,
        )
        assert written.returncode == 0, written.stderr.decode(errors="replace")
        started = subprocess.run(
            ["docker", "exec", "-d", "-e", "DISPLAY=:1", desktop.container, "python3", "/tmp/kan315_app.py"],
            capture_output=True, timeout=30, check=False,
        )
        assert started.returncode == 0, started.stderr.decode(errors="replace")
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if sh(desktop, f"test -f {READY_FILE}").returncode == 0:
                time.sleep(0.5)
                yield
                return
            time.sleep(0.3)
        raise AssertionError("the Tk window never wrote its ready file (is tkinter available in the image?)")
    finally:
        _stop(desktop)


def _press(desktop, key: str):
    action = translate_computer_use_action({"action_type": "hotkey", "key": key})

    async def run():
        executor = desktop.build_executor()
        try:
            return await executor.execute(action)
        finally:
            await executor.aclose()

    return asyncio.run(run())


def _still_open_after(desktop, seconds: float = 2.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _app_running(desktop):
            return False
        time.sleep(0.2)
    return _app_running(desktop)


@pytest.mark.parametrize("key", SPELLINGS)
def test_every_spelling_of_alt_f4_is_refused_and_the_window_stays_open(desktop, window, key):
    result = _press(desktop, key)

    assert result.success is False, f"{key!r} was pressed: {result.detail}"
    assert "alt+f4 is blocked" in result.detail.lower()
    assert _still_open_after(desktop), f"{key!r} closed the focused window"


def test_control_a_real_alt_f4_does_close_the_window(desktop, window):
    """Without the block, alt+F4 closes the focused window on this desktop: the test above
    would catch a block that lets a spelling through."""
    pressed = sh(desktop, "DISPLAY=:1 python3 -c \"import pyautogui; pyautogui.hotkey('alt', 'f4')\"")
    assert pressed.returncode == 0, pressed.stderr

    assert not _still_open_after(desktop, 5.0), "alt+F4 did not close the window, so the control proves nothing"
