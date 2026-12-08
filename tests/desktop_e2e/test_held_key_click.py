"""A shift-click from Claude's computer-use tool reaches a real X app as a shift-click (KAN-292).

What went wrong before: Claude's ``left_click`` carried ``text: "shift"``, and the translation
dropped it, so the click ran plain and a range selection silently became a single selection.

This test uses the free Linux desktop container. A small Tk window holds a Listbox with
``selectmode=extended`` and writes its selection to a file on every change. Two real Claude calls
go through ``translate_claude_computer_calls`` and ``translate_computer_use_action`` and then the
real executor (the guest agent's ``LinuxDesktopExecutor``): a plain ``left_click`` on item 1, then
a ``left_click`` on item 4 with ``text: "shift"``. The app must report items 1 to 4 selected. A
plain second click would leave only item 4.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time

import pytest

from operon.agent.actions.translation import (
    translate_claude_computer_calls,
    translate_computer_use_action,
)
from operon.environments.osworld import OSWorldExecutor

from .helpers import sh
from .test_dialog_ok_capture import DockerExecTransport

pytestmark = pytest.mark.desktop_container

READY_FILE = "/tmp/kan292_ready.json"
SELECTION_FILE = "/tmp/kan292_selection.txt"
APP_PATTERN = "python3 /tmp/kan292_ap[p].py"  # the [p] keeps pkill from matching itself
SCREEN_W, SCREEN_H = 1280, 800  # OPERON_SCREEN in the guest

APP_SOURCE = '''\
import json
import os
import tkinter as tk

root = tk.Tk()
root.title("Operon KAN-292")
root.geometry("400x300+200+150")
root.attributes("-topmost", True)
box = tk.Listbox(root, selectmode="extended", exportselection=False, font=("DejaVu Sans", 20))
for index in range(6):
    box.insert("end", "Item %d" % index)
box.pack(fill="both", expand=True)


def write_selection(_event=None):
    with open("/tmp/kan292_selection.txt", "w") as handle:
        handle.write(",".join(str(i) for i in box.curselection()))


box.bind("<<ListboxSelect>>", write_selection)


def ready():
    root.update_idletasks()
    centres = []
    for index in range(6):
        x, y, width, height = box.bbox(index)
        centres.append([box.winfo_rootx() + x + 60, box.winfo_rooty() + y + height // 2])
    with open("/tmp/kan292_ready.json.tmp", "w") as handle:
        json.dump({"items": centres}, handle)
    os.replace("/tmp/kan292_ready.json.tmp", "/tmp/kan292_ready.json")


root.update()
root.after(1500, ready)  # after the window manager has placed the window
root.mainloop()
'''


def _stop(desktop) -> None:
    sh(desktop, f"pkill -f '{APP_PATTERN}'; rm -f {READY_FILE} {SELECTION_FILE}")


@pytest.fixture
def item_points(desktop):
    """Start the Tk window and return the screen pixel centre of each list item."""
    _stop(desktop)
    try:
        time.sleep(0.5)
        written = subprocess.run(
            ["docker", "exec", "-i", desktop.container, "sh", "-c", "cat > /tmp/kan292_app.py"],
            input=APP_SOURCE.encode(), capture_output=True, timeout=30, check=False,
        )
        assert written.returncode == 0, written.stderr.decode(errors="replace")
        started = subprocess.run(
            ["docker", "exec", "-d", "-e", "DISPLAY=:1", desktop.container, "python3", "/tmp/kan292_app.py"],
            capture_output=True, timeout=30, check=False,
        )
        assert started.returncode == 0, started.stderr.decode(errors="replace")
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            proc = sh(desktop, f"cat {READY_FILE}")
            if proc.returncode == 0 and proc.stdout.strip():
                yield json.loads(proc.stdout)["items"]
                return
            time.sleep(0.3)
        raise AssertionError("the Tk window never wrote its ready file (is tkinter available in the image?)")
    finally:
        _stop(desktop)


def _claude_click(point: list[int], **extra) -> dict:
    return {"name": "left_click", "input": {"coordinate": point, **extra}}


def _run_claude_calls(desktop, calls: list[dict], tmp_path=None):
    """Each Claude turn goes through the real translation, then the real executor: the guest
    agent's by default, the OSWorld one (``docker exec`` in place of HTTP) when ``tmp_path`` is given."""
    payload, _ = translate_claude_computer_calls(
        calls, scale_x=1, scale_y=1, screen_width=SCREEN_W, screen_height=SCREEN_H,
    )
    action = translate_computer_use_action(payload)

    async def run():
        if tmp_path is None:
            executor = desktop.build_executor()
        else:
            executor = OSWorldExecutor("http://osworld.test", artifact_dir=tmp_path,
                                       transport=DockerExecTransport(desktop.container))
        try:
            return await executor.execute(action)
        finally:
            await executor.aclose()

    return asyncio.run(run())


def _selection(desktop) -> str:
    deadline = time.monotonic() + 10
    last = ""
    while time.monotonic() < deadline:
        proc = sh(desktop, f"cat {SELECTION_FILE} 2>/dev/null")
        last = proc.stdout.strip()
        if last == "1,2,3,4":
            break
        time.sleep(0.3)
    return last


def test_a_claude_shift_click_selects_a_range_in_a_real_app(desktop, item_points):
    first = _run_claude_calls(desktop, [_claude_click(item_points[1])])
    assert first.success, first.detail
    shifted = _run_claude_calls(desktop, [_claude_click(item_points[4], text="shift")])
    assert shifted.success, shifted.detail

    # A plain second click would leave only item 4 selected.
    assert _selection(desktop) == "1,2,3,4"


def test_a_claude_shift_click_selects_a_range_through_the_osworld_executor(desktop, item_points, tmp_path):
    """The same two Claude clicks through the real OSWorldExecutor, whose pyautogui snippet runs in the container."""
    first = _run_claude_calls(desktop, [_claude_click(item_points[1])], tmp_path)
    assert first.success, first.detail
    shifted = _run_claude_calls(desktop, [_claude_click(item_points[4], text="shift")], tmp_path)
    assert shifted.success, shifted.detail

    assert _selection(desktop) == "1,2,3,4"
