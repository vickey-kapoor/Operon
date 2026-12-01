"""Clicking and typing into an empty field works on an OSWorld machine (KAN-293).

What went wrong in a real run (Nov 25, Claude, Calc ecb0df7a, run 45c9e8a3, steps 6 and 7): Claude
aimed at the empty Entries box of a Validity dialog. The OSWorld executor's visual servo saw a plain
white square there and refused, for the click and for typing, so the list was saved empty.

This test uses the free Linux desktop container. A Tk window with one large, empty Text box is
started; every key release writes the box's text to a file. The real ``OSWorldExecutor`` (HTTP swapped
for ``docker exec``) takes the step's screenshot (the one the model sees), then runs Claude's batch:
a click into the middle of the empty box, then typing three lines there. The box must hold the three
lines. The test first checks that the target square really is blank in that screenshot, so it covers
the case the servo used to refuse.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path

import pytest

from operon.environments.osworld import (
    _SERVO_THRESHOLD,
    OSWorldExecutor,
    region_variance,
)
from operon.models.policy import ActionType, AgentAction

from .helpers import sh
from .test_dialog_ok_capture import DockerExecTransport, docker_exec

pytestmark = pytest.mark.desktop_container

READY_FILE = "/tmp/kan293_ready.json"
TYPED_FILE = "/tmp/kan293_typed.txt"
APP_PATTERN = "python3 /tmp/kan293_ap[p].py"  # the [p] keeps pkill from matching itself

APP_SOURCE = '''\
import json
import os
import tkinter as tk

root = tk.Tk()
root.title("Operon KAN-293")
root.geometry("500x360+200+150")
root.attributes("-topmost", True)
box = tk.Text(root, font=("DejaVu Sans", 16), bg="white", relief="flat", highlightthickness=0,
              insertofftime=0)
box.pack(fill="both", expand=True)


def write_typed(_event=None):
    with open("/tmp/kan293_typed.txt", "w", encoding="utf-8") as handle:
        handle.write(box.get("1.0", "end-1c"))


box.bind("<KeyRelease>", write_typed)


def ready():
    root.update_idletasks()
    data = {"box": [box.winfo_rootx() + box.winfo_width() // 2,
                    box.winfo_rooty() + box.winfo_height() // 2]}
    with open("/tmp/kan293_ready.json.tmp", "w") as handle:
        json.dump(data, handle)
    os.replace("/tmp/kan293_ready.json.tmp", "/tmp/kan293_ready.json")


root.update()
root.after(1500, ready)  # after the window manager has placed the window
root.mainloop()
'''


def _stop(container: str) -> None:
    docker_exec(container, ["pkill", "-f", APP_PATTERN], timeout=30)
    docker_exec(container, ["rm", "-f", READY_FILE, TYPED_FILE], timeout=30)


@pytest.fixture
def box_point(desktop):
    """Start the Tk window and return the centre of its empty Text box."""
    container = desktop.container
    _stop(container)
    try:
        time.sleep(0.5)
        written = docker_exec(container, ["sh", "-c", "cat > /tmp/kan293_app.py"], stdin=APP_SOURCE, timeout=30)
        assert written.returncode == 0, written.stderr.decode(errors="replace")
        started = subprocess.run(
            ["docker", "exec", "-d", "-e", "DISPLAY=:1", container, "python3", "/tmp/kan293_app.py"],
            capture_output=True, timeout=30, check=False,
        )
        assert started.returncode == 0, started.stderr.decode(errors="replace")
        deadline = time.monotonic() + 15
        raw = b""
        while time.monotonic() < deadline:
            proc = docker_exec(container, ["cat", READY_FILE], timeout=30)
            if proc.returncode == 0 and proc.stdout.strip():
                raw = proc.stdout
                break
            time.sleep(0.3)
        assert raw, "the Tk window never wrote its ready file (is tkinter available in the image?)"
        x, y = json.loads(raw)["box"]
        yield int(x), int(y)
    finally:
        _stop(container)


def test_click_and_type_into_an_empty_box_on_an_osworld_machine(desktop, box_point, tmp_path):
    x, y = box_point
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.CLICK, x=x, y=y),
        AgentAction(action_type=ActionType.TYPE, text="Pass\nFail\nHeld", x=x, y=y),
    ])

    async def run_batch():
        executor = OSWorldExecutor("http://osworld.test", artifact_dir=tmp_path,
                                   transport=DockerExecTransport(desktop.container))
        try:
            frame = await executor.capture()  # the step's screenshot, the one the model decides on
            seen = region_variance(Path(frame.artifact_path).read_bytes(), x, y)
            return seen, await executor.execute(batch)
        finally:
            await executor.aclose()

    seen, result = asyncio.run(run_batch())
    assert seen is not None and seen <= _SERVO_THRESHOLD, f"the target square is not blank (variance {seen})"
    assert result.success, result.detail

    deadline = time.monotonic() + 10
    typed = ""
    while time.monotonic() < deadline:
        proc = sh(desktop, f"cat {TYPED_FILE}")
        if proc.returncode == 0 and proc.stdout.count("\n") >= 2 and proc.stdout.endswith("Held"):
            typed = proc.stdout
            break
        time.sleep(0.3)
    assert typed == "Pass\nFail\nHeld"
