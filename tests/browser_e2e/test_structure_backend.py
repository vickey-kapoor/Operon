"""Free end-to-end check for KAN-271: the structure backend of a real NativeBrowserExecutor reads a
real page's controls, clicks a link by handle, and sees the new page. Run:
``pytest tests/browser_e2e/test_structure_backend.py -m browser_e2e -o addopts=""``.
"""

from __future__ import annotations

import pytest

from operon.agent.structure.registry import backend_of
from operon.executor.browser_native import NativeBrowserExecutor
from operon.models.policy import ActionType, AgentAction

from .site import VIEWPORT


@pytest.fixture
async def executor(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    ex = NativeBrowserExecutor(
        artifact_dir=tmp_path / "artifacts",
        viewport_width=VIEWPORT[0],
        viewport_height=VIEWPORT[1],
        headless=True,
        record_video=False,
        post_action_delay=0.1,
    )
    ex.set_current_run_id("kan271-structure")
    try:
        yield ex
    finally:
        await ex.aclose()


async def test_read_then_click_a_link_by_handle(executor, site):
    result = await executor.execute(AgentAction(action_type=ActionType.NAVIGATE, url=site.url("/t/home")))
    assert result.success, result.detail
    backend = backend_of(executor)
    assert backend is not None

    before = await backend.read()
    links = [c for c in before.controls if c.role == "link"]
    assert links, before.controls
    target = links[0]
    assert target.bounds and target.bounds[2] > 0

    acted = await backend.act(target, "click", None)
    assert acted.ok, acted.note

    after = await backend.read()
    assert after.window != before.window
