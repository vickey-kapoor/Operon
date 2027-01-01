"""Free desktop regressions for input bugs, on the Linux desktop container (KAN-212).

The real thin-harness loop drives the real XFCE desktop; only the model is scripted. A small Tk
window in the guest logs the X11 events it receives to a file, and each test grades from that
file before the executor closes, never from what the run claims.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time

import pytest

from operon.environments.osworld import _plain_snippet
from operon.models.common import RunStatus
from operon.models.policy import ActionType, AgentAction

from .helpers import sh
from .test_linux_desktop import call, run_script, say

pytestmark = pytest.mark.desktop_container

READY_FILE = "/tmp/inp-ready.json"
EVENT_LOG = "/tmp/inp-events.log"
FIXTURE_PATTERN = "python3 /tmp/in[p].py"  # the [p] keeps pkill from matching itself
SCREEN_W, SCREEN_H = 1280, 800  # OPERON_SCREEN in the guest
WAIT_LIMIT_S = 15  # for a ready file or for logged events

# A window that appends one line per X11 wheel notch (Button-4 up, Button-5 down) and, in
# "flat" mode, per left press. In "type" mode, log the entry on Return. Solid grey (equal RGB channels, so the servo sees zero variance) with one big text label.
WINDOW_SOURCE = '''\
import json
import os
import sys
import tkinter as tk

mode = sys.argv[1]  # "wheel", "flat", or "type"
root = tk.Tk()
root.title("Operon input fixture")
root.geometry("500x300+300+150")
root.configure(bg="#c8c8c8")
root.attributes("-topmost", True)


def log(line):
    with open("/tmp/inp-events.log", "a") as handle:
        handle.write(line + "\\n")


root.bind("<Button-4>", lambda e: log("wheel-up"))
root.bind("<Button-5>", lambda e: log("wheel-down"))
label = tk.Label(root, text="MMMMMM", font=("DejaVu Sans Mono", 60, "bold"), fg="#000000", bg="#c8c8c8")
if mode == "flat":
    label.place(x=20, y=20)
    root.bind("<ButtonPress-1>", lambda e: log("press"))


if mode == "type":
    entry = tk.Entry(root, font=("DejaVu Sans", 20))
    entry.pack(fill="x")
    entry.bind("<Return>", lambda e: log(entry.get()))


def centre(widget):
    return [widget.winfo_rootx() + widget.winfo_width() // 2,
            widget.winfo_rooty() + widget.winfo_height() // 2]


def ready():
    root.update_idletasks()
    data = {"window": [root.winfo_rootx() + root.winfo_width() // 2,
                       root.winfo_rooty() + root.winfo_height() // 2],
            "flat": [root.winfo_rootx() + 400, root.winfo_rooty() + 220],
            "label": centre(label) if mode == "flat" else None,
            "entry": centre(entry) if mode == "type" else None}
    if mode == "type":
        entry.focus_force()
    with open("/tmp/inp-ready.json.tmp", "w") as handle:
        json.dump(data, handle)
    os.replace("/tmp/inp-ready.json.tmp", "/tmp/inp-ready.json")


root.update()
root.after(1500, ready)
root.mainloop()
'''


def stop_window(desktop) -> None:
    sh(desktop, f"pkill -f '{FIXTURE_PATTERN}'; rm -f {READY_FILE} {EVENT_LOG}")


def write_source(desktop, name: str, source: str) -> None:
    written = subprocess.run(
        ["docker", "exec", "-i", desktop.container, "sh", "-c", f"cat > /tmp/{name}"],
        input=source.encode(), capture_output=True, timeout=30, check=False,
    )
    assert written.returncode == 0, written.stderr.decode(errors="replace")


def start_source(desktop, source: str, *args: str) -> dict:
    """Start a fixture window from ``source`` and wait for its ready file."""
    write_source(desktop, "inp.py", source)
    started = subprocess.run(
        ["docker", "exec", "-d", "-e", "DISPLAY=:1", desktop.container, "python3", "/tmp/inp.py", *args],
        capture_output=True, timeout=30, check=False,
    )
    assert started.returncode == 0, started.stderr.decode(errors="replace")
    deadline = time.monotonic() + WAIT_LIMIT_S
    while time.monotonic() < deadline:
        proc = sh(desktop, f"cat {READY_FILE}")
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
        time.sleep(0.3)
    raise AssertionError("the fixture window never wrote its ready file (is tkinter in the image?)")


def start_window(desktop, mode: str) -> dict:
    """Start the fixture window and wait for its ready file (the points to act on, in pixels)."""
    stop_window(desktop)
    time.sleep(0.5)
    return start_source(desktop, WINDOW_SOURCE, mode)


def grid(point: list[int]) -> dict:
    """Pixels to the model's 0-999 grid."""
    return {"x": round(point[0] / SCREEN_W * 999), "y": round(point[1] / SCREEN_H * 999)}


@pytest.fixture
def window(desktop):
    try:
        yield lambda mode: start_window(desktop, mode)
    finally:
        stop_window(desktop)


def events(desktop) -> list[str]:
    return sh(desktop, f"cat {EVENT_LOG} 2>/dev/null").stdout.split()


def settled_events(desktop, count: int) -> list[str]:
    """The log once it holds ``count`` events (or the limit passed), then a little later to catch extras."""
    deadline = time.monotonic() + WAIT_LIMIT_S
    while len(events(desktop)) < count and time.monotonic() < deadline:
        time.sleep(0.1)
    time.sleep(0.3)
    return events(desktop)


def test_scroll_at_sends_a_few_wheel_clicks_not_hundreds(desktop, window, tmp_path):
    """Regression for KAN-171: scroll_at sent the pixel amount as wheel clicks, so a ~300 px scroll
    became 300 notches. 300 px must reach the app as 3 wheel-down events."""
    points = window("wheel")
    magnitude = round(300 / SCREEN_H * 999)  # scaled by the 800 px vertical axis: 300 px
    script = [
        call("scroll_at", **grid(points["window"]), direction="down", magnitude=magnitude),
        say("The task is complete."),
    ]
    status, _steps, _client, log = asyncio.run(
        run_script(desktop, tmp_path, "Scroll down in the window", script, grade=lambda: events(desktop))
    )
    assert status is RunStatus.SUCCEEDED
    assert log == ["wheel-down"] * 3


# For the guest windows below: write the ready file only once each (window, x, y) shows that window on the real screen.
WHEN_SHOWN_SOURCE = '''\
import os
import tkinter as tk


def when_shown(spots):
    def shows(window, x, y):
        try:
            found = window.winfo_containing(x, y)
            return found is not None and str(found.winfo_toplevel()) == str(window) and bool(window.winfo_viewable())
        except KeyError:  # a window Tkinter did not make
            return False

    def check():
        if not all(shows(*spot) for spot in spots):
            spots[0][0].after(50, check)
            return
        with open("/tmp/inp-ready.json.tmp", "w") as handle:
            handle.write("{}")
        os.replace("/tmp/inp-ready.json.tmp", "/tmp/inp-ready.json")

    spots[0][0].after(50, check)
'''

# Two windows side by side that log each wheel notch, and a run of a real scroll (the desktop's or OSWorld's) that goes back and
# forth between them, so each scroll lands on the window that is not active yet.
TWO_WINDOWS_SOURCE = WHEN_SHOWN_SOURCE + '''\

left = tk.Tk()
left.geometry("400x300+50+150")
right = tk.Toplevel(left)
right.geometry("400x300+650+150")
for window in (left, right):
    window.bind("<Button-5>", lambda e: open("/tmp/inp-events.log", "a").write("wheel-down\\n"))
when_shown([(left, 250, 300), (right, 850, 300)])
left.mainloop()
'''
SCROLL_ROUNDS = 60
SCROLL_SPOTS = ((250, 300), (850, 300))  # one in each window
DESKTOP_SCROLL = "from operon.executor.desktop import _vscroll\n\n\ndef turn(x, y):\n    _vscroll(-300, x, y)\n"


def osworld_scroll() -> str:
    """The commands an OSWorld machine gets for the same two scrolls (KAN-463), run on this desktop."""
    commands = {spot: _plain_snippet(AgentAction(action_type=ActionType.SCROLL, x=spot[0], y=spot[1], scroll_amount=-300))
                for spot in SCROLL_SPOTS}
    return f"import pyautogui\n\nCOMMANDS = {commands!r}\n\n\ndef turn(x, y):\n    exec(COMMANDS[x, y])\n"


SCROLL_LOOP = f'''
import json
import time

counts = []
for i in range({SCROLL_ROUNDS}):
    open("/tmp/inp-events.log", "w").close()
    turn(*{SCROLL_SPOTS!r}[i % 2])
    time.sleep(0.2)  # extra clicks show
    late = time.monotonic() + 2  # for slow ones; not after a short count, which has failed the test already
    while min(counts, default=3) >= 3 and len(open("/tmp/inp-events.log").read().split()) < 3 and time.monotonic() < late:
        time.sleep(0.02)
    counts.append(len(open("/tmp/inp-events.log").read().split()))
print(json.dumps(counts))
'''


@pytest.mark.parametrize("scroll_source", [DESKTOP_SCROLL, osworld_scroll()], ids=["desktop", "osworld"])
def test_no_wheel_click_is_lost_on_a_window_that_is_not_active(desktop, window, scroll_source):
    """Regression for KAN-451: clicks sent back to back lost one in about 1 scroll of 20 while the window manager
    activated the window, so 60 scrolls in a row almost always show it (0.95 ** 60 is 5%).
    KAN-463: the OSWorld command sent them the same way. This is the XFCE desktop, not the OSWorld machine's own."""
    stop_window(desktop)
    write_source(desktop, "inp-scroll.py", scroll_source + SCROLL_LOOP)
    start_source(desktop, TWO_WINDOWS_SOURCE)
    ran = subprocess.run(
        ["docker", "exec", "-e", "DISPLAY=:1", "-e", "PYTHONPATH=/opt/operon-src", desktop.container,
         "python", "/tmp/inp-scroll.py"],
        capture_output=True, text=True, timeout=90, check=False,
    )
    assert ran.returncode == 0, ran.stderr
    assert json.loads(ran.stdout.splitlines()[-1]) == [3] * SCROLL_ROUNDS


# A borderless window over the top-left corner that logs each wheel notch, and one scroll each way at (0, 0).
CORNER_WINDOW_SOURCE = WHEN_SHOWN_SOURCE + '''\

root = tk.Tk()
root.overrideredirect(True)
root.geometry("300x200+0+0")
root.attributes("-topmost", True)
# Tk 8.6 has no button 6 (wheel left): it reports one as button 4 (wheel up) with Shift held.
root.bind("<Button-5>", lambda e: open("/tmp/inp-events.log", "a").write("down\\n"))
root.bind("<Shift-Button-4>", lambda e: open("/tmp/inp-events.log", "a").write("left\\n"))
root.bind("<Button-1>", lambda e: open("/tmp/inp-events.log", "a").write("press\\n"))
when_shown([(root, 0, 0), (root, 100, 100)])
root.mainloop()
'''
CORNER_SCROLLS = '''\
import pyautogui

from operon.executor.desktop import _hscroll, _vscroll

try:
    for scroll in (_vscroll, _hscroll):
        pyautogui.platformModule._moveTo(600, 400)
        scroll(-300, 0, 0)
finally:  # a pointer left in the corner would stop the input of every later test
    pyautogui.platformModule._moveTo(600, 400)
'''


def test_a_scroll_in_the_top_left_corner_sends_every_click(desktop, window):
    """Regression for KAN-475: pyautogui's emergency stop refused every click after the one that put the pointer
    in the corner."""
    stop_window(desktop)
    write_source(desktop, "inp-scroll.py", CORNER_SCROLLS)
    start_source(desktop, CORNER_WINDOW_SOURCE)
    ran = subprocess.run(
        ["docker", "exec", "-e", "DISPLAY=:1", "-e", "PYTHONPATH=/opt/operon-src", desktop.container,
         "python", "/tmp/inp-scroll.py"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert ran.returncode == 0, ran.stderr
    assert settled_events(desktop, 6) == ["down"] * 3 + ["left"] * 3


# Drags that start and end at (0, 0), then a scroll with nothing moving the pointer away in between.
CORNER_DRAGS = '''\
import pyautogui

from operon.executor.desktop import _drag_gesture, _vscroll

try:
    pyautogui.platformModule._moveTo(600, 400)
    _drag_gesture(0, 0, 100, 100)
    _drag_gesture(100, 100, 0, 0)
    _vscroll(-300, 100, 100)
finally:  # a pointer left in the corner would stop the input of every later test
    pyautogui.platformModule._moveTo(600, 400)
'''


def test_a_drag_from_and_to_the_top_left_corner_happens_and_leaves_input_allowed(desktop, window):
    """Regression for KAN-494: pyautogui's emergency stop refused a drag that started in the corner, and every
    action after one that left the pointer there."""
    stop_window(desktop)
    write_source(desktop, "inp-drag.py", CORNER_DRAGS)
    start_source(desktop, CORNER_WINDOW_SOURCE)
    ran = subprocess.run(
        ["docker", "exec", "-e", "DISPLAY=:1", "-e", "PYTHONPATH=/opt/operon-src", desktop.container,
         "python", "/tmp/inp-drag.py"],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert ran.returncode == 0, ran.stderr
    assert settled_events(desktop, 5) == ["press", "press"] + ["down"] * 3


def _drag_script(start: list[int], end: list[int]) -> list[dict]:
    s, e = grid(start), grid(end)
    return [
        call("drag_and_drop", start_x=s["x"], start_y=s["y"], end_x=e["x"], end_y=e["y"]),
        say("The task is complete."),
    ]


def _drag(desktop, tmp_path, start: list[int], end: list[int]) -> list[str]:
    _status, _steps, _client, log = asyncio.run(
        run_script(desktop, tmp_path, "Drag in the window", _drag_script(start, end),
                   grade=lambda: events(desktop))
    )
    return log


def test_drag_from_a_flat_area_is_refused_by_the_visual_servo(desktop, window, tmp_path):
    """Regression for KAN-174: a drag's start point skipped the visual-servo gate, so it pressed on
    empty space. Dragging from the flat area logs no press; a drag from the label logs one."""
    points = window("flat")
    end = [points["flat"][0] - 150, points["flat"][1]]
    assert _drag(desktop, tmp_path / "flat", points["flat"], end) == []
    sh(desktop, f"rm -f {EVENT_LOG}")
    assert _drag(desktop, tmp_path / "label", points["label"], end) == ["press"]


def test_less_than_arrives_intact_on_linux_desktop(desktop, window, tmp_path):
    points = window("type")
    text = "if a<b and c>d"
    script = [
        call("type_text_at", **grid(points["entry"]), text=text, press_enter=True),
        say("The task is complete."),
    ]
    status, _steps, _client, typed = asyncio.run(
        run_script(desktop, tmp_path, "Type the text exactly", script,
                   grade=lambda: sh(desktop, f"cat {EVENT_LOG}").stdout)
    )
    assert status is RunStatus.SUCCEEDED
    assert typed == text + "\n"
