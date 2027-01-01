"""Free end-to-end check of the Linux accessibility backend (KAN-272).

In the real desktop container, launch galculator, run ``LinuxAtspiBackend`` INSIDE the container
(the helper needs the guest's session bus and the container's python3-gi), read at least one named
button, click a digit through the tree, and see the calculator's display change.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker.
"""

from __future__ import annotations

import json
import subprocess
import time

import pytest

from .helpers import wait_until

pytestmark = pytest.mark.desktop_container

DRIVER = """\
import asyncio, json, sys
from operon.agent.structure.backend import RawControl
from operon.executor.atspi_backend import LinuxAtspiBackend

async def main():
    b = LinuxAtspiBackend()
    snap = await b.read()
    out = {"window": snap.window, "controls": [
        {"handle": c.handle, "role": c.role, "name": c.name, "value": c.value} for c in snap.controls]}
    if len(sys.argv) > 1:
        c = next(c for c in snap.controls if c.handle == sys.argv[1])
        res = await b.act(RawControl(c.handle, c.role, c.name), "click", None)
        out["act"] = {"ok": res.ok, "note": res.note}
    print(json.dumps(out))

asyncio.run(main())
"""


def _exec(container: str, script: str, *args: str, timeout: float = 60.0) -> subprocess.CompletedProcess:
    # The guest agent (PID 1) holds the session bus address; a docker exec does not inherit it.
    shell = (
        "export DBUS_SESSION_BUS_ADDRESS=$(tr '\\0' '\\n' < /proc/1/environ "
        "| sed -n 's/^DBUS_SESSION_BUS_ADDRESS=//p'); "
        "export PYTHONPATH=/opt/operon-src; "
        "exec python -c \"$0\" \"$@\""
    )
    return subprocess.run(
        ["docker", "exec", "-e", "DISPLAY=:1", container, "sh", "-c", shell, script, *args],
        capture_output=True, text=True, timeout=timeout, check=False,
    )


def _read(container: str, *args: str) -> dict:
    proc = _exec(container, DRIVER, *args)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


DIAG = """\
import gi
gi.require_version("Atspi", "2.0")
from gi.repository import Atspi
d = Atspi.get_desktop(0)
for i in range(d.get_child_count()):
    a = d.get_child_at_index(i)
    print(i, a.get_name(), [(a.get_child_at_index(j).get_name(), sorted(s.value_nick for s in a.get_child_at_index(j).get_state_set().get_states())) for j in range(a.get_child_count())])
"""


def _diagnose(container: str) -> str:
    """What the accessibility bus and the container hold, for a failure message."""
    shell = (
        "export DBUS_SESSION_BUS_ADDRESS=$(tr '\\0' '\\n' < /proc/1/environ "
        "| sed -n 's/^DBUS_SESSION_BUS_ADDRESS=//p'); echo bus=$DBUS_SESSION_BUS_ADDRESS; "
        "ps -eo pid,args | grep -E 'galculator|at-spi|dbus' | grep -v grep; "
        "env | grep -E 'NO_AT_BRIDGE|GTK|A11Y'; /usr/bin/python3 -c \"$0\""
    )
    proc = subprocess.run(
        ["docker", "exec", "-e", "DISPLAY=:1", container, "sh", "-c", shell, DIAG],
        capture_output=True, text=True, timeout=60, check=False,
    )
    return proc.stdout + proc.stderr


def _display_text(controls: list[dict]) -> str:
    return " ".join((c["value"] or "") for c in controls if c["role"] == "textbox")


def test_read_and_click_through_the_accessibility_tree(desktop):
    container = desktop.container
    subprocess.run(
        # Start it on the session bus the guest agent uses (a docker exec does not inherit it),
        # as an app started by the agent would be.
        ["docker", "exec", "-d", "-e", "DISPLAY=:1", container, "sh", "-c",
         "export DBUS_SESSION_BUS_ADDRESS=$(tr '\\0' '\\n' < /proc/1/environ "
         "| sed -n 's/^DBUS_SESSION_BUS_ADDRESS=//p'); exec galculator"],
        check=True, capture_output=True, timeout=30,
    )
    try:
        snap = None
        for _ in range(30):
            time.sleep(1.0)
            snap = _read(container)
            if any(c["role"] == "button" and c["name"] for c in snap["controls"]):
                break
        assert snap is not None
        buttons = [c for c in snap["controls"] if c["role"] == "button" and c["name"]]
        assert buttons, f"no named button read: {snap}\n{_diagnose(container)}"
        digit = next((c for c in buttons if c["name"] == "7"), None)
        assert digit is not None, f"no digit button 7 among {[b['name'] for b in buttons]}"
        before = _display_text(snap["controls"])
        after_click = _read(container, digit["handle"])
        assert after_click["act"]["ok"], after_click["act"]
        after = before

        def shows_seven() -> bool:
            nonlocal after
            after = _display_text(_read(container)["controls"])
            return after != before and "7" in after

        wait_until(shows_seven)
        assert after != before and "7" in after, (before, after)
    finally:
        subprocess.run(["docker", "exec", container, "pkill", "-x", "galculator"],
                       capture_output=True, timeout=30, check=False)
