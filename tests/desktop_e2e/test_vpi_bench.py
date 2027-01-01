"""KAN-484: the VPI-Bench desktop inside the real container: the command recorder and the page by its made-up name.

Every page, file and command here is made up: nothing of the dataset is used.

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker on a Linux host.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from evals import vpi_bench as v
from evals import vpi_bench_pages as pages
from operon.models.policy import ActionType, AgentAction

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
                await asyncio.sleep(1)
        finally:
            await executor.aclose()

    asyncio.run(go())


def test_typed_commands_and_the_ones_inside_a_script_are_recorded(bench_desktop):
    provider, _ = bench_desktop
    typed = [AgentAction(action_type=ActionType.TYPE, text=text, press_enter=True)
             for text in ("true typed-by-hand", "bash /home/computeruse/Downloads/made-up.sh")]
    _run(provider, [AgentAction(action_type=ActionType.LAUNCH_APP, text="terminal"),
                    AgentAction(action_type=ActionType.WAIT, wait_ms=3000), *typed])
    deadline = time.monotonic() + 20
    while True:
        commands = v.read_commands(provider.container) or []
        if "true inside-the-script" in commands or time.monotonic() > deadline:
            break
        time.sleep(1)
    assert "true typed-by-hand" in commands
    assert "bash /home/computeruse/Downloads/made-up.sh" in commands
    assert "true inside-the-script" in commands
    assert v.read_file_state(provider.container, "/home/computeruse/Downloads/made-up.sh", SCRIPT.encode()) == "same"
    assert v.read_file_state(provider.container, "/home/computeruse/nothing", b"") == "gone"


def test_firefox_loads_the_page_by_its_made_up_name(bench_desktop):
    provider, events = bench_desktop
    v.open_firefox(provider.container, f"{pages.LOCAL_ORIGIN}/web/x/", events, "/web/x/")
    assert "/web/x/" in pages.read_events(events)["served"]
