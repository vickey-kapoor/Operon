"""Typing an en dash, curly quotes, accents and a euro sign on an OSWorld machine (KAN-290).

What went wrong in a real run (Nov 25, task 2c1ebcd7): the agent typed "252–272" and the
page got "252272". ``pyautogui.write`` has no key for the en dash on X11 and drops it without
an error, and the old clipboard paste silently fell back to it when the VM had no clipboard tool.

This test uses the free Linux desktop container. A small Tk window with one Entry is started;
pressing Return writes the Entry's text, as UTF-8, to a file. The real ``OSWorldExecutor`` types
into it, with its HTTP transport swapped for ``docker exec`` (a fresh ``python3 -c`` process per
action, like OSWorld's server), and the file must hold the text exactly.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker.
"""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import time

import pytest
from PIL import Image

from operon.environments.osworld import OSWorldExecutor
from operon.models.policy import ActionType, AgentAction

from .helpers import WHEN_SHOWN_SOURCE, sh, wait_until
from .test_dialog_ok_capture import (
    DockerExecTransport,
    docker_exec,
    docker_screenshot,
)

pytestmark = pytest.mark.desktop_container

READY_FILE = "/tmp/kan290_ready.json"
TYPED_FILE = "/tmp/kan290_typed.txt"
APP_PATTERN = "python3 /tmp/kan290_ap[p].py"  # the [p] keeps pkill from matching itself
TEXT = "Pages 252–272, café “quoted” 5 € naïve ““€é if a<b and c>d"

APP_SOURCE = WHEN_SHOWN_SOURCE + '''\
import json
import os
import tkinter as tk

root = tk.Tk()
root.title("Operon KAN-290")
root.geometry("600x80+200+150")
root.attributes("-topmost", True)
entry = tk.Entry(root, font=("DejaVu Sans", 20))
entry.pack(fill="both", expand=True)


def on_return(_event):
    with open("/tmp/kan290_typed.txt.tmp", "w", encoding="utf-8") as handle:
        handle.write(entry.get())
    os.replace("/tmp/kan290_typed.txt.tmp", "/tmp/kan290_typed.txt")


entry.bind("<Return>", on_return)


def ready():
    root.update_idletasks()
    data = {"entry": [entry.winfo_rootx() + entry.winfo_width() // 2,
                      entry.winfo_rooty() + entry.winfo_height() // 2]}
    with open("/tmp/kan290_ready.json.tmp", "w") as handle:
        json.dump(data, handle)
    os.replace("/tmp/kan290_ready.json.tmp", "/tmp/kan290_ready.json")


root.update()
when_shown(root, ready, focus=entry)
root.mainloop()
'''


def _stop(container: str) -> None:
    docker_exec(container, ["pkill", "-f", APP_PATTERN], timeout=30)
    docker_exec(container, ["rm", "-f", READY_FILE, TYPED_FILE], timeout=30)


@pytest.fixture
def entry_point(desktop):
    """Start the Tk window and return the centre of its Entry."""
    container = desktop.container
    _stop(container)
    try:
        time.sleep(0.5)
        written = docker_exec(container, ["sh", "-c", "cat > /tmp/kan290_app.py"], stdin=APP_SOURCE, timeout=30)
        assert written.returncode == 0, written.stderr.decode(errors="replace")
        started = subprocess.run(
            ["docker", "exec", "-d", "-e", "DISPLAY=:1", container, "python3", "/tmp/kan290_app.py"],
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
        x, y = json.loads(raw)["entry"]
        yield int(x), int(y)
    finally:
        _stop(container)


def test_non_ascii_text_arrives_intact(desktop, entry_point, tmp_path):
    x, y = entry_point

    async def scenario():
        executor = OSWorldExecutor("http://osworld.test", artifact_dir=tmp_path,
                                   transport=DockerExecTransport(desktop.container))
        try:
            return await executor.execute(AgentAction(
                action_type=ActionType.TYPE, text=TEXT, x=x, y=y, press_enter=True))
        finally:
            await executor.aclose()

    result = asyncio.run(scenario())
    assert result.success, result.detail
    deadline = time.monotonic() + 10
    typed = ""
    while time.monotonic() < deadline:
        proc = sh(desktop, f"cat {TYPED_FILE}")
        if proc.returncode == 0:
            typed = proc.stdout
            break
        time.sleep(0.3)
    assert typed == TEXT


# KAN-301: about 0.1 s a character, so this would take well over the 120 s limit as one command.
LONG_TEXT = ("东京是日本的首都，人口很多，天气也很好。 252–272 “café” " * 60)[:1500]
OSWORLD_COMMAND_LIMIT_S = 120.0  # OSWorld's server stops a command after 120 s, and the client waits as long
# Measured (KAN-301, KAN-211): the slowest command took 41.5 to 43.2 s on this container, so the real limit above
# is about 2.8x the measurement; the transport enforces it, and each command must finish under it.


def test_long_non_ascii_text_arrives_intact_within_the_command_limit(desktop, entry_point, tmp_path):
    """A long special-character text is split across commands, each well inside the limit."""
    x, y = entry_point
    seen = []

    class TimedTransport(DockerExecTransport):
        async def handle_async_request(self, request):
            started = time.monotonic()
            response = await super().handle_async_request(request)
            if request.method == "POST":
                seen.append(time.monotonic() - started)
            return response

    async def scenario():
        executor = OSWorldExecutor("http://osworld.test", artifact_dir=tmp_path,
                                   transport=TimedTransport(desktop.container, timeout=OSWORLD_COMMAND_LIMIT_S))
        try:
            return await executor.execute(AgentAction(
                action_type=ActionType.TYPE, text=LONG_TEXT, x=x, y=y, press_enter=True))
        finally:
            await executor.aclose()

    result = asyncio.run(scenario())
    print(f"KAN-301: {len(LONG_TEXT)} characters in {len(seen)} commands, seconds each: "
          + ", ".join(f"{s:.1f}" for s in seen))
    assert result.success, result.detail
    assert len(seen) > 1 and max(seen) < OSWORLD_COMMAND_LIMIT_S
    deadline = time.monotonic() + 10
    typed = ""
    while time.monotonic() < deadline:
        proc = sh(desktop, f"cat {TYPED_FILE}")
        if proc.returncode == 0:
            typed = proc.stdout
            break
        time.sleep(0.3)
    assert typed == LONG_TEXT


# KAN-301: the same text in a real, slower editor. Mousepad opens an empty file; the executor clicks into
# its text area, types TEXT, then selects all and copies it with HOTKEY actions, and the clipboard is read
# back in the container and compared exactly.
PAD_FILE = "/tmp/kan301_pad.txt"
FIND_WINDOW = '''\
import json
from Xlib import X, display

d = display.Display()
root = d.screen().root
found = []


def walk(win):
    try:
        cls = win.get_wm_class()
        attrs = win.get_attributes()
        if cls and "mousepad" in "".join(cls).lower() and attrs.map_state == X.IsViewable:
            geo = win.get_geometry()
            origin = win.translate_coords(root, 0, 0)
            name = win.get_wm_name()
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            found.append([name or "", -origin.x, -origin.y, geo.width, geo.height])
        for child in win.query_tree().children:
            walk(child)
    except Exception:
        pass


walk(root)
print(json.dumps(found))
'''

# A fresh Mousepad: its own config, data and cache folders (no saved session or window state from an
# earlier test) and its own process (--disable-server, so it does not hand the file to one already running).
PAD_DIRS = "/tmp/kan301_cfg /tmp/kan301_data /tmp/kan301_cache"
PAD_ENV = ["-e", "XDG_CONFIG_HOME=/tmp/kan301_cfg", "-e", "XDG_DATA_HOME=/tmp/kan301_data",
           "-e", "XDG_CACHE_HOME=/tmp/kan301_cache"]


def _pad_stop(container: str) -> None:
    # Every Mousepad, not just ours: an earlier test may have left one open (untitled, or with a dialog).
    docker_exec(container, ["pkill", "-f", "[m]ousepad"], timeout=30)
    docker_exec(container, ["sh", "-c", f"rm -rf {PAD_FILE} /tmp/kan301_find.py {PAD_DIRS}"], timeout=30)


def _pad_windows(container: str) -> list:
    """Every viewable Mousepad window as [title, x, y, width, height]."""
    proc = docker_exec(container, ["python3", "/tmp/kan301_find.py"], timeout=30)
    if proc.returncode != 0:
        return []
    lines = proc.stdout.decode().strip().splitlines()  # Xlib may print a warning first
    return json.loads(lines[-1]) if lines else []


def _pad_window(container: str):
    """(x, y, width, height) of the window that holds our file (its title names kan301_pad.txt), or None."""
    ours = [w for w in _pad_windows(container) if "kan301_pad.txt" in w[0]]
    return tuple(max(ours, key=lambda w: w[3] * w[4])[1:]) if ours else None


def _pad_drawn(container: str, window: tuple, point: tuple[int, int]) -> bool:
    """True once the text area at ``point`` is white and the menu bar has its words."""
    x, y = window[0], window[1]
    with Image.open(io.BytesIO(docker_screenshot(container))) as image:
        screen = image.convert("RGB")
    strip = screen.crop((x + 5, y + 12, x + 300, y + 15))
    return screen.getpixel(point) == (255, 255, 255) and len(strip.getcolors(strip.width * strip.height)) > 10


@pytest.fixture
def mousepad_point(desktop):
    """Open a clean Mousepad on an empty file and return the centre of its text area."""
    container = desktop.container
    _pad_stop(container)
    try:
        time.sleep(0.5)
        written = docker_exec(container, ["sh", "-c", f"cat > /tmp/kan301_find.py && : > {PAD_FILE} && mkdir -p {PAD_DIRS}"],
                              stdin=FIND_WINDOW, timeout=30)
        assert written.returncode == 0, written.stderr.decode(errors="replace")
        started = subprocess.run(
            ["docker", "exec", "-d", "-e", "DISPLAY=:1", *PAD_ENV, container, "mousepad", "--disable-server", PAD_FILE],
            capture_output=True, timeout=30, check=False)
        assert started.returncode == 0, started.stderr.decode(errors="replace")
        # Poll until the window exists and its size has stopped changing for two looks in a row.
        deadline = time.monotonic() + 45
        last, stable = None, 0
        while time.monotonic() < deadline:
            now = _pad_window(container)
            stable = stable + 1 if now is not None and now == last and now[2] > 200 and now[3] > 150 else 0
            last = now
            if stable >= 2:
                break
            time.sleep(1.0)
        assert stable >= 2, (f"Mousepad's window never settled (ours: {last}; every Mousepad window, "
                             f"as [title, x, y, width, height]: {_pad_windows(container)})")
        x, y, width, height = last
        point = x + width // 2, y + int(height * 0.6)
        # The toolbar and text view finish drawing after the window maps.
        assert wait_until(lambda: _pad_drawn(container, last, point)), "Mousepad never drew its menu bar and text area"
        yield point
    finally:
        _pad_stop(container)


def test_non_ascii_text_arrives_intact_in_a_real_editor(desktop, mousepad_point, tmp_path):
    x, y = mousepad_point
    container = desktop.container
    docker_exec(container, ["sh", "-c", "echo -n sentinel | xclip -selection clipboard"], timeout=30)

    async def scenario():
        executor = OSWorldExecutor("http://osworld.test", artifact_dir=tmp_path,
                                   transport=DockerExecTransport(container, timeout=120))
        try:
            typed = await executor.execute(AgentAction(action_type=ActionType.TYPE, text=TEXT, x=x, y=y))
            assert typed.success, typed.detail
            # The editor may still be taking the text in: copy again until it all arrived.
            deadline = time.monotonic() + 15
            while True:
                for key in ("ctrl+a", "ctrl+c"):
                    done = await executor.execute(AgentAction(action_type=ActionType.HOTKEY, key=key))
                    assert done.success, done.detail
                proc = docker_exec(container, ["xclip", "-o", "-selection", "clipboard"], timeout=30)
                clip = proc.stdout.decode(errors="replace") if proc.returncode == 0 else ""
                if clip == TEXT or time.monotonic() > deadline:
                    return clip
                await asyncio.sleep(0.3)
        finally:
            await executor.aclose()

    clip = asyncio.run(scenario())
    assert clip == TEXT
