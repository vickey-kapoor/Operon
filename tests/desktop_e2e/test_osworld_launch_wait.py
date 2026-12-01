"""A launch on an OSWorld machine waits for the new window before the next screenshot (KAN-294).

What went wrong: ``launch_app`` returned as soon as ``nohup`` started the app, so the screenshot taken
right after showed the old screen and the model launched the app again or gave up.

This test uses the free Linux desktop container. The real ``OSWorldExecutor`` (HTTP swapped for
``docker exec``) launches a catalog app and the screenshot it saves right after ``execute()`` must
differ from the one before. The post-action wait is a token 0.01 s (0 would turn the launch wait off too), so only the launch wait can explain it.
The container is Debian/XFCE, not the OSWorld Ubuntu machine, so the test points the OSWorld catalog
entry at Mousepad, which the container has (``env DISPLAY=:1`` because the executor's command sets
``DISPLAY=:0``, the OSWorld machine's display).

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from operon.agent.perception.settle import (
    QUIET_THRESHOLD,
    change_ratio,
    frame_signature,
)
from operon.environments.osworld import OSWorldExecutor
from operon.models.policy import ActionType, AgentAction

from .test_dialog_ok_capture import DockerExecTransport, docker_exec

pytestmark = pytest.mark.desktop_container

APP_PATTERN = "[m]ousepad"  # the [m] keeps pkill from matching itself


def _stop(container: str) -> None:
    docker_exec(container, ["pkill", "-f", APP_PATTERN], timeout=30)


@pytest.fixture
def mousepad_catalog(monkeypatch):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    from operon.agent import app_catalog

    monkeypatch.setitem(app_catalog.OSWORLD_APP_LAUNCH_TARGETS, "text editor", "env DISPLAY=:1 mousepad")


def test_launch_returns_after_the_new_window_shows(desktop, mousepad_catalog, tmp_path):
    _stop(desktop.container)
    time.sleep(0.5)

    async def launch():
        executor = OSWorldExecutor("http://osworld.test", artifact_dir=tmp_path,
                                   transport=DockerExecTransport(desktop.container), post_action_wait_s=0.01)
        try:
            before = await executor.capture()
            result = await executor.execute(AgentAction(action_type=ActionType.LAUNCH_APP, text="text editor"))
            return before, result
        finally:
            await executor.aclose()

    try:
        before, result = asyncio.run(launch())
    finally:
        _stop(desktop.container)
    assert result.success, result.detail
    assert "no screen change" not in result.detail, result.detail
    assert result.artifact_path, "no screenshot after the launch"
    sig_before = frame_signature(Path(before.artifact_path).read_bytes())
    sig_after = frame_signature(Path(result.artifact_path).read_bytes())
    assert sig_before is not None and sig_after is not None
    assert change_ratio(sig_before, sig_after) > QUIET_THRESHOLD, "the screenshot after the launch is the old screen"
