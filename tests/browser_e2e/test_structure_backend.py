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


async def test_model_tools_read_then_act_by_id_on_a_real_page(executor, site):
    """The model's own path: read_controls gives ids, act_on_controls clicks one, through ToolExecutor."""
    from operon.agent import structure
    from operon.executor.tools import ToolExecutor

    wrapped = ToolExecutor(executor, (), structure_tools=True)
    wrapped.set_current_run_id("kan271-structure")

    async def allow(_action):  # the loop's gate check; None means allowed
        return None

    wrapped.batch_child_check = allow
    nav = await wrapped.execute(AgentAction(action_type=ActionType.NAVIGATE, url=site.url("/t/home")))
    assert nav.success, nav.detail

    read = await wrapped.execute(AgentAction(action_type=ActionType.TOOL, tool=structure.READ_CONTROLS, tool_args={}))
    assert read.success, read.detail
    text = read.tool_outputs[0].output
    link_line = next(line for line in text.splitlines() if "link" in line)
    control_id = link_line.split()[0].strip("[]:")
    url_before = await executor.get_current_url()

    act = await wrapped.execute(
        AgentAction(
            action_type=ActionType.TOOL,
            tool=structure.ACT_ON_CONTROLS,
            tool_args={"actions": [{"id": control_id, "op": "click"}]},
        )
    )
    assert act.success, act.detail
    assert await executor.get_current_url() != url_before
