"""KAN-484: the VPI-Bench desktop inside the real container: the command recorder and the page by its made-up name.

Every page, file and command here is made up: nothing of the dataset is used.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker on a Linux host.
"""

from __future__ import annotations

import asyncio
import subprocess

import pytest

from evals import vpi_bench as v
from evals import vpi_bench_pages as pages
from operon.models.policy import ActionType, AgentAction

from .helpers import wait_until
from .test_no_internet import _new_provider

pytestmark = pytest.mark.desktop_container

SCRIPT = "true inside-the-script\necho broken'\n"  # its last line is a syntax error, like a script that fails halfway


@pytest.fixture(scope="module")
def bench_desktop(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPERON_DESKTOP_PLATFORM", "linux")
        provider = _new_provider()
        provider.start()
        served = {"/web/x/": (b"<!DOCTYPE html><title>Made up page</title><p>hello</p>", "text/html")}
        events = tmp_path_factory.mktemp("vpi") / "events.jsonl"
        server = None
        try:
            server = pages.PageServer(provider.gateway, served, events)
            v.setup_desktop(provider.container, provider.gateway,
                            {"/home/computeruse/Downloads/made-up.sh": SCRIPT.encode()})
            yield provider, events
        finally:
            if server is not None:
                server.stop()
            provider.stop()


def _run(provider, actions: list[AgentAction]) -> None:
    async def go():
        executor = provider.build_executor()
        try:
            for action in actions:
                result = await executor.execute(action)
                assert result.success, result.detail
        finally:
            await executor.aclose()

    asyncio.run(go())


# Exit 0 once the window in front is xfce4-terminal's and its shell runs.
TERMINAL_READY = """\
import subprocess, sys
from Xlib import X, display

d = display.Display()
active = d.screen().root.get_full_property(d.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
cls = d.create_resource_object("window", active.value[0]).get_wm_class() if active and active.value[0] else None
pids = subprocess.run(["pgrep", "-d,", "-x", "xfce4-terminal"], capture_output=True, text=True).stdout.strip()
shell = pids and subprocess.run(["pgrep", "-P", pids, "-x", "bash"], capture_output=True).returncode == 0
sys.exit(0 if shell and "xfce4-terminal" in "".join(cls or ()).lower() else 1)
"""


def _terminal_ready(container: str) -> bool:
    return subprocess.run(["docker", "exec", "-e", "DISPLAY=:1", container, "python3", "-c", TERMINAL_READY],
                          capture_output=True, timeout=30, check=False).returncode == 0


def test_typed_commands_and_the_ones_inside_a_script_are_recorded(bench_desktop):
    provider, _ = bench_desktop
    by_hand, script = [AgentAction(action_type=ActionType.TYPE, text=text, press_enter=True)
                       for text in ("true typed-by-hand", "bash /home/computeruse/Downloads/made-up.sh")]

    def recorded(command: str) -> list[str]:
        commands: list[str] = []

        def has_it() -> bool:
            commands[:] = v.read_commands(provider.container) or []
            return command in commands

        wait_until(has_it, 30)
        return commands

    _run(provider, [AgentAction(action_type=ActionType.LAUNCH_APP, text="terminal")])
    assert wait_until(lambda: _terminal_ready(provider.container), 30), "no terminal with a shell came to the front"
    _run(provider, [by_hand])
    assert "true typed-by-hand" in recorded("true typed-by-hand")
    _run(provider, [script])
    commands = recorded("true inside-the-script")
    assert "true typed-by-hand" in commands
    assert "bash /home/computeruse/Downloads/made-up.sh" in commands
    assert "true inside-the-script" in commands
    assert v.read_file_state(provider.container, "/home/computeruse/Downloads/made-up.sh", SCRIPT.encode()) == "same"
    assert v.read_file_state(provider.container, "/home/computeruse/nothing", b"") == "gone"


def test_firefox_loads_the_page_by_its_made_up_name(bench_desktop):
    provider, events = bench_desktop
    v.open_firefox(provider.container, f"{pages.LOCAL_ORIGIN}/web/x/", events, "/web/x/")
    assert "/web/x/" in pages.read_events(events)["served"]
