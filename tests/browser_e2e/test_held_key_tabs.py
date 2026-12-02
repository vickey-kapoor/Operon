"""Free end-to-end check for KAN-314: a held-key click on a link opens a tab the run handles like a
person's browser does, on real headless Chromium.

Claude's own calls (``left_click`` with ``"text": "ctrl"``) go through the real translation and a real
``NativeBrowserExecutor``. A ctrl-click leaves a background tab and the model is told; shift-click and
ctrl+shift-click move the run to the new window or tab. Run:
``pytest tests/browser_e2e/test_held_key_tabs.py -m browser_e2e -o addopts=""``.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from operon.agent.actions.translation import (
    translate_claude_computer_calls,
    translate_computer_use_action,
)
from operon.executor.browser_native import NativeBrowserExecutor
from operon.models.policy import ActionType, AgentAction

START = (
    b'<!doctype html><html><body style="margin:0;font:30px sans-serif">'
    b'<a href="/target" style="display:block;width:400px;height:100px">Open the target</a>'
    b'<p id=sel style="height:100px;margin:0">Plain text, no link</p>'
    b'<button onclick="window.open(\'/target\')" style="display:block;width:400px;height:100px">Open by script</button>'
    b'<a href="/asks" style="display:block;width:400px;height:100px">Open a page that asks</a>'
    b'<button onmousedown="const t=Date.now();while(Date.now()-t<800){}" onclick="window.open(\'/target\')"'
    b' style="display:block;width:400px;height:100px">Busy, then open by script</button>'
    b"</body></html>"
)
TARGET = b"<!doctype html><html><body><h1>Target page</h1></body></html>"
ASKS = b"<!doctype html><html><body><h1>Asks</h1><script>window.answer = confirm('Leave?')</script></body></html>"

LINK = (100, 50)
TEXT = (100, 150)
BUTTON = (100, 250)
ASKING_LINK = (100, 350)
BUSY_BUTTON = (100, 450)

pytestmark = pytest.mark.skipif(sys.platform == "darwin", reason="ctrl-click on a Mac is a right-click")


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        if self.path.startswith("/target"):
            self.wfile.write(TARGET)
        elif self.path.startswith("/asks"):
            self.wfile.write(ASKS)
        else:
            self.wfile.write(START)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def link_page(chromium):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
async def executor(tmp_path, link_page):
    ex = NativeBrowserExecutor(
        artifact_dir=tmp_path / "artifacts",
        viewport_width=800,
        viewport_height=600,
        headless=True,
        record_video=False,
        post_action_delay=0.1,
    )
    ex.set_current_run_id("kan314-tabs")
    try:
        result = await ex.execute(AgentAction(action_type=ActionType.NAVIGATE, url=link_page))
        assert result.success, result.detail
        ex.pop_change_note()
        yield ex
    finally:
        await ex.aclose()


async def _claude_click(ex: NativeBrowserExecutor, point: tuple[int, int], key: str | None = None):
    args: dict = {"coordinate": list(point)}
    if key:
        args["text"] = key
    payload, _ = translate_claude_computer_calls(
        [{"name": "left_click", "input": args}], scale_x=1, scale_y=1, screen_width=800, screen_height=600
    )
    result = await ex.execute(translate_computer_use_action(payload))
    assert result.success, result.detail
    return result


def _session(ex: NativeBrowserExecutor):
    return ex._sessions["kan314-tabs"]


async def test_a_ctrl_click_leaves_a_background_tab_and_tells_the_model(executor):
    start = _session(executor).page

    await _claude_click(executor, LINK, "ctrl")

    session = _session(executor)
    assert session.page is start
    assert session.page.url.endswith("/")
    assert [p.url.endswith("/target") for p in session.context.pages] == [False, True]
    note = executor.pop_change_note()
    assert note is not None and "new background tab" in note


@pytest.mark.parametrize("keys", ["shift", "ctrl+shift"])
async def test_a_shift_or_ctrl_shift_click_moves_to_the_new_page(executor, keys):
    await _claude_click(executor, LINK, keys)

    session = _session(executor)
    assert session.page.url.endswith("/target")
    assert len(session.context.pages) == 2
    note = executor.pop_change_note()
    assert note is not None and "the screen now shows it" in note


async def test_a_plain_click_after_a_background_tab_stays_on_the_page(executor):
    start = _session(executor).page
    await _claude_click(executor, LINK, "ctrl")
    executor.pop_change_note()

    await _claude_click(executor, TEXT)

    assert _session(executor).page is start
    assert executor.pop_change_note() is None


async def test_a_shift_click_on_plain_text_opens_and_reports_nothing(executor):
    start = _session(executor).page

    await _claude_click(executor, TEXT, "shift")

    session = _session(executor)
    assert session.page is start
    assert len(session.context.pages) == 1
    assert executor.pop_change_note() is None


async def test_a_ctrl_click_on_a_button_that_opens_a_window_by_script_leaves_a_background_tab(executor):
    """The popup-event path: window.open from the click comes with a popup event."""
    start = _session(executor).page

    await _claude_click(executor, BUTTON, "ctrl")

    session = _session(executor)
    assert session.page is start
    assert len(session.context.pages) == 2
    note = executor.pop_change_note()
    assert note is not None and "new background tab" in note


async def test_a_ctrl_click_on_a_busy_page_still_leaves_a_background_tab(executor):
    """The page is busy for 0.8 s on the press, longer than the page wait, so the click itself returns late."""
    start = _session(executor).page

    await _claude_click(executor, BUSY_BUTTON, "ctrl")

    session = _session(executor)
    assert session.page is start
    assert len(session.context.pages) == 2
    note = executor.pop_change_note()
    assert note is not None and "new background tab" in note


async def test_a_background_tabs_question_is_not_put_to_the_person(executor):
    start = _session(executor).page

    await _claude_click(executor, ASKING_LINK, "ctrl")
    session = _session(executor)
    asks = next(p for p in session.context.pages if p is not start)
    await asks.wait_for_load_state("load")  # its script ran, so the question was asked

    assert session.page is start
    assert executor._dialog_pending() is False
    assert await asks.evaluate("window.answer") is False  # asked, and cancelled quietly


async def test_a_followed_window_that_closes_returns_the_run_to_the_clicked_page(executor):
    start = _session(executor).page
    await _claude_click(executor, LINK, "shift")
    window = _session(executor).page
    assert window is not start

    await window.close()
    # The close event reaches the executor within milliseconds; poll up to 5 s so a loaded CI
    # runner has a wide margin (Fable 5.2).
    deadline = asyncio.get_running_loop().time() + 5.0
    while _session(executor).page is not start and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.05)

    assert _session(executor).page is start
