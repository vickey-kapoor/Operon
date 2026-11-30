"""Free end-to-end check for KAN-292: a Claude click with a held key really holds it.

Claude's own computer-use calls (``left_click`` with ``"text": "shift"`` / ``"ctrl"``) go through the real
``translate_claude_computer_calls`` + ``translate_computer_use_action`` and run on a real headless
``NativeBrowserExecutor`` against a local page whose list does range selection on shift-click and toggling on
ctrl-click. Run: ``pytest tests/browser_e2e -m browser_e2e -o addopts=""``.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from operon.agent.actions.translation import (
    translate_claude_computer_calls,
    translate_computer_use_action,
)
from operon.executor.browser_native import NativeBrowserExecutor
from operon.models.policy import ActionType, AgentAction

ITEMS = b"".join(
    b'<li data-i="%d" style="height:60px;border:1px solid #888;padding:10px">Item %d</li>' % (i, i)
    for i in range(6)
)
PAGE = (
    b'<!doctype html><html><body style="margin:0;font:20px sans-serif">'
    b'<ul id=l style="list-style:none;margin:0;padding:0">'
    + ITEMS
    + b"""</ul><pre id=out></pre><script>
let anchor=null; const sel=new Set();
function show(){document.getElementById('out').textContent=JSON.stringify([...sel].sort());
 document.querySelectorAll('li').forEach(li=>li.style.background=sel.has(+li.dataset.i)?'#9cf':'')}
document.getElementById('l').addEventListener('click',e=>{const i=+e.target.dataset.i;
 if(e.shiftKey&&e.ctrlKey&&anchor!==null){for(let k=Math.min(anchor,i);k<=Math.max(anchor,i);k++)sel.add(k)}
 else if(e.shiftKey&&anchor!==null){sel.clear();for(let k=Math.min(anchor,i);k<=Math.max(anchor,i);k++)sel.add(k)}
 else if(e.ctrlKey){sel.has(i)?sel.delete(i):sel.add(i);anchor=i}
 else{sel.clear();sel.add(i);anchor=i} show()});
</script></body></html>"""
)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(PAGE)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def selection_page(chromium):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()


def y(i: int) -> int:
    """Vertical centre of list item i (60px tall, 1px borders, 10px padding)."""
    return 40 + 82 * i


def click(i: int, key: str | None = None) -> dict:
    args: dict = {"coordinate": [200, y(i)]}
    if key:
        args["text"] = key
    return {"name": "left_click", "input": args}


CASES = {
    "shift-click selects a range": ([click(1), click(4, "shift")], [1, 2, 3, 4]),
    "ctrl-click adds one item": ([click(0), click(3, "ctrl")], [0, 3]),
    "ctrl+shift-click adds a range": ([click(0), click(2, "ctrl+shift")], [0, 1, 2]),
    "plain click selects one item": ([click(2)], [2]),
}


@pytest.mark.parametrize("name", list(CASES))
async def test_held_key_click_reaches_the_page(name, tmp_path, selection_page):
    calls, expected = CASES[name]
    executor = NativeBrowserExecutor(
        artifact_dir=tmp_path / "artifacts",
        viewport_width=800,
        viewport_height=600,
        headless=True,
        record_video=False,
        post_action_delay=0.1,
    )
    executor.set_current_run_id("kan292-held-key")
    try:
        await executor.execute(AgentAction(action_type=ActionType.NAVIGATE, url=selection_page))
        # Each call is its own model turn: the first sets the anchor, the second is the held-key click.
        for one in calls:
            payload, _ = translate_claude_computer_calls(
                [one], scale_x=1, scale_y=1, screen_width=800, screen_height=600
            )
            executed = await executor.execute(translate_computer_use_action(payload))
            assert executed.success, executed
        page = await executor._current_page(foreground=False)
        assert page is not None
        # Test-only verification outside the agent path: reads the page's own selection state.
        # The agent never sees the DOM; the vision-only invariant applies to it, not to this assertion.
        text = await page.inner_text("#out")
        assert json.loads(text) == expected
    finally:
        await executor.aclose()


LINK_PAGE = (
    b'<!doctype html><html><body style="margin:0"><a href="/second" target="_blank" '
    b'style="position:absolute;left:20px;top:20px;width:300px;height:80px;background:#9cf">open</a>'
    b"</body></html>"
)


class _LinkHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(b"<!doctype html><title>second</title>second" if self.path == "/second" else LINK_PAGE)

    def log_message(self, *args):
        pass


async def test_ctrl_click_on_a_new_tab_link_keeps_the_executor_on_the_page(tmp_path, chromium):
    server = HTTPServer(("127.0.0.1", 0), _LinkHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    executor = NativeBrowserExecutor(
        artifact_dir=tmp_path / "artifacts",
        viewport_width=800,
        viewport_height=600,
        headless=True,
        record_video=False,
        post_action_delay=0.1,
    )
    executor.set_current_run_id("kan292-background-tab")
    try:
        await executor.execute(
            AgentAction(action_type=ActionType.NAVIGATE, url=f"http://127.0.0.1:{server.server_port}/")
        )
        payload, _ = translate_claude_computer_calls(
            [{"name": "left_click", "input": {"coordinate": [100, 60], "text": "ctrl"}}],
            scale_x=1, scale_y=1, screen_width=800, screen_height=600,
        )
        executed = await executor.execute(translate_computer_use_action(payload))
        assert executed.success, executed
        await asyncio.sleep(1.0)  # a late popup event would have fired by now
        page = await executor._current_page(foreground=False)
        assert page.url.endswith(f":{server.server_port}/")
        assert len(page.context.pages) == 2  # the tab did open, in the background
    finally:
        await executor.aclose()
        server.shutdown()
        server.server_close()
