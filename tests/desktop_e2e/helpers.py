"""Helpers shared by the desktop container tests."""

from __future__ import annotations

import subprocess
import time


def sh(provider, command: str) -> subprocess.CompletedProcess:
    """A shell command inside the desktop container (to grade from its own state)."""
    return subprocess.run(
        ["docker", "exec", provider.container, "sh", "-c", command],
        capture_output=True, text=True, timeout=30, check=False,
    )


def wait_until(check, limit_s: float = 15.0):
    """Poll until ``check()`` is true or the limit passes; return its last answer."""
    deadline = time.monotonic() + limit_s
    while not (answer := check()) and time.monotonic() < deadline:
        time.sleep(0.1)
    return answer


# Prepended to the Tk fixtures: when_shown() calls ready() once the screen really shows the window
# (and, with ``focus``, that widget has the keyboard). No limit here: the host's wait has one.
WHEN_SHOWN_SOURCE = '''\
def corners(window):
    x, y = window.winfo_rootx(), window.winfo_rooty()
    return [(window, x, y), (window, x + window.winfo_width() - 1, y + window.winfo_height() - 1)]


def when_shown(window, ready, spots=None, focus=None):
    def shows(top, x, y):
        try:
            found = top.winfo_containing(x, y)
            return found is not None and str(found.winfo_toplevel()) == str(top) and bool(top.winfo_viewable())
        except KeyError:  # a window Tkinter did not make
            return False

    def focused():
        try:
            return focus is None or str(focus.focus_displayof()) == str(focus)
        except KeyError:
            return False

    def check():
        window.update_idletasks()
        seen = spots() if spots else corners(window)
        if seen and all(shows(*spot) for spot in seen) and focused():
            window.update()  # painted
            ready()
            return
        if focus is not None:
            focus.focus_force()
        window.after(50, check)

    window.after(50, check)


'''
