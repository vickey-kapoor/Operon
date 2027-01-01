"""On the shipped settings, a risky click on the real desktop waits for a person's yes (KAN-687).

The other desktop runs turn the named-risk question off (see ``conftest.py``). Here it is left as
shipped, and the click's only words are Gemini's ``intent``. A small Tk window holds one button
that writes a file when it is pressed: a no must leave no file, a yes must write it.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker.
"""

from __future__ import annotations

import asyncio
import json
import subprocess

import pytest

from operon.models.common import RunStatus

from .helpers import WHEN_SHOWN_SOURCE, sh, wait_until
from .test_linux_desktop import call, run_script, say

pytestmark = pytest.mark.desktop_container

READY_FILE = "/tmp/kan687_ready.json"
PRESSED_FILE = "/tmp/kan687_pressed.txt"
APP_PATTERN = "python3 /tmp/kan687_ap[p].py"  # the [p] keeps pkill from matching itself
SCREEN_W, SCREEN_H = 1280, 800  # OPERON_SCREEN in the guest

APP_SOURCE = WHEN_SHOWN_SOURCE + '''\
import json
import os
import tkinter as tk

root = tk.Tk()
root.title("Operon KAN-687")
root.geometry("400x300+200+150")
root.attributes("-topmost", True)


def pressed():
    with open("/tmp/kan687_pressed.txt", "w") as handle:
        handle.write("pressed")


button = tk.Button(root, text="Trash", font=("DejaVu Sans", 30), command=pressed)
button.pack(fill="both", expand=True, padx=40, pady=40)


def ready():
    centre = [button.winfo_rootx() + button.winfo_width() // 2, button.winfo_rooty() + button.winfo_height() // 2]
    with open("/tmp/kan687_ready.json.tmp", "w") as handle:
        json.dump(centre, handle)
    os.replace("/tmp/kan687_ready.json.tmp", "/tmp/kan687_ready.json")


root.update()
when_shown(root, ready)
root.mainloop()
'''


@pytest.fixture
def trash_button(desktop):
    """The window is up; its button's centre on the screen."""
    sh(desktop, f"rm -f {READY_FILE} {PRESSED_FILE}")
    subprocess.run(
        ["docker", "exec", "-i", desktop.container, "sh", "-c", "cat > /tmp/kan687_app.py"],
        input=APP_SOURCE, text=True, check=True, timeout=30,
    )
    try:
        subprocess.run(
            ["docker", "exec", "-d", "-e", "DISPLAY=:1", desktop.container, "python3", "/tmp/kan687_app.py"],
            capture_output=True, timeout=30, check=True,
        )
        shown = wait_until(lambda: sh(desktop, f"cat {READY_FILE}").stdout.strip(), 30)
        assert shown, "the Tk window never wrote its ready file"
        yield json.loads(shown)
    finally:
        sh(desktop, f"pkill -f '{APP_PATTERN}'")


@pytest.mark.parametrize(
    ("words", "answer", "written"),
    [
        ("Click the trash icon", "decline", ""),
        ("Click the trash icon", "approve", "pressed"),
        ("Click the blue button to send the email", "decline", ""),
    ],
)
def test_a_risky_click_waits_for_a_yes(desktop, trash_button, tmp_path, monkeypatch, words, answer, written):
    for name in ("OPERON_BENCHMARK", "OPERON_TRUST_CATEGORIES", "OPERON_CLICK_TEXT"):
        monkeypatch.delenv(name, raising=False)  # the shipped settings
    x, y = trash_button
    script = [
        call("click_at", x=round(x * 1000 / SCREEN_W), y=round(y * 1000 / SCREEN_H), intent=words),
        say("The task is complete."),
    ]
    pauses: list[str] = []

    def grade() -> str:
        if written:
            wait_until(lambda: sh(desktop, f"test -s {PRESSED_FILE}").returncode == 0)
        return sh(desktop, f"cat {PRESSED_FILE}").stdout.strip()

    status, _steps, _client, found = asyncio.run(
        run_script(desktop, tmp_path, "Press the button in the window", script, grade,
                   permission_mode="risky", answer=answer, pauses=pauses)
    )
    assert len(pauses) == 1, pauses
    assert found == written
    if answer == "approve":
        assert status is RunStatus.SUCCEEDED
