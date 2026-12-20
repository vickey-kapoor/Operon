"""The Run room page (KAN-389) in a real Chromium, against the real API and a scripted model ($0).

The real FastAPI app runs on a free loopback port in a background thread. Only two things are set
up by the test: the browser loop the API starts runs is the production-wired loop of ``harness.py``
over a ``ScriptedClient`` (so no model call is made), and the front door starts the run in batch
mode, which does not need the CDP port 9222 that an observable run owns. The page itself is driven
by Playwright exactly as a person would: open it with the key in the URL fragment, type a task,
press Send, watch the run, reload, find the run in the sidebar.
"""

from __future__ import annotations

import asyncio
import functools
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.loop import AgentLoop
from operon.agent.perception.capture import ScreenCaptureService
from operon.api import frontdoor, ws_stream
from operon.api.runtime.loops import _loop_layers
from operon.api.runtime.services import RuntimeServices
from operon.api.server import create_app
from operon.core.contracts.perception import Environment
from operon.core.paths import prompts_dir
from operon.core.runtime import current_runtime
from operon.executor.browser_native import NativeBrowserExecutor
from operon.store.memory import FileBackedMemoryStore
from operon.store.run_store import FileBackedRunStore

from .harness import ScriptedClient, call, say
from .site import VIEWPORT, grid_point

_KEY = "run-room-e2e-key-0123456789abcdef"
INTENT = "Click the button labelled B"
# Longer than the 80-character action summary, so the step log has to show the whole answer.
ANSWER = ("The task is complete. I clicked the button labelled B, and the page now shows that "
          "button as pressed, so nothing else is left to do.")


def _scripted_loop(tmp_path: Path, script: list[dict]) -> tuple[AgentLoop, NativeBrowserExecutor]:
    executor = NativeBrowserExecutor(
        artifact_dir=tmp_path / "artifacts", viewport_width=VIEWPORT[0], viewport_height=VIEWPORT[1],
        headless=True, record_video=False,
    )
    backend = BrowserComputerUseBackend(
        client=ScriptedClient(script), prompt_path=prompts_dir() / "browser_computer_use_prompt.txt",
        browser_runtime=executor, tools=(),
    )
    run_store = FileBackedRunStore(tmp_path / "runs")
    layers = _loop_layers(services=RuntimeServices(perception_service=backend, policy_delegate=backend))
    loop = AgentLoop(
        capture_service=ScreenCaptureService(executor=executor, root_dir=run_store.root_dir),
        perception_service=backend, run_store=run_store, executor=executor,
        memory_store=FileBackedMemoryStore(tmp_path / "memory"), environment=Environment.BROWSER, **layers,
    )
    return loop, executor


@pytest.fixture
def server(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("API_KEYS", _KEY)
    monkeypatch.delenv("OPERON_ALLOW_UNAUTHENTICATED", raising=False)
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "false")  # the run is stepped in the background
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    script = [call("navigate", url=site.url("/t/buttons")), call("click_at", **grid_point("btn_bravo")),
              say(ANSWER)]
    loop, executor = _scripted_loop(tmp_path, script)
    runtime = current_runtime()
    previous = runtime.browser_loop
    runtime.browser_loop = loop
    ws_stream.set_executor(executor)
    ws_stream.set_agent_loop(loop)
    monkeypatch.setattr(frontdoor, "start_task", functools.partial(frontdoor.start_task, live_view=False))

    config = uvicorn.Config(create_app(), host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    uv = uvicorn.Server(config)
    thread = threading.Thread(target=lambda: asyncio.run(uv.serve()), name="run-room-api", daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not uv.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert uv.started, "the API did not start"
    port = uv.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        uv.should_exit = True  # the lifespan closes the executors the run built
        thread.join(timeout=30)
        runtime.browser_loop = previous


def test_start_a_run_from_the_page_and_find_it_again(server: str) -> None:
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))

            def slow_once(route):  # hold the first start and the first status read so their states can be seen
                time.sleep(0.8)
                route.continue_()

            starts: list[int] = []

            def slow_start(route):
                starts.append(1)
                slow_once(route)

            page.route("**/app/api/runs", lambda route: slow_start(route) if route.request.method == "POST" else route.continue_())
            page.route("**/app/api/runs/*", lambda route: (slow_once(route) if not seen_status else route.continue_())
                       or seen_status.append(1))
            seen_status: list[int] = []

            page.goto(f"{server}/app#key={_KEY}")
            expect(page.get_by_role("heading", name="What should Operon do?")).to_be_visible()
            assert page.evaluate("window.location.hash") == ""  # the key left the address
            assert _KEY not in page.url
            expect(page.get_by_placeholder("Type a task, or try a sample task")).to_be_visible()

            page.get_by_role("button", name="Open example.com and read me the page title").click()
            assert page.input_value("#task-input") == "Open example.com and read me the page title"
            page.fill("#task-input", INTENT)
            page.select_option("#mode-select", "auto")
            page.get_by_role("button", name="Send").click()
            expect(page.locator("#send")).to_have_text("Sending")
            page.locator("#task-input").press("Control+Enter")  # a second start while the first is in flight

            page.wait_for_url("**/app/runs/*")
            run_url = page.url
            expect(page.locator("#status-pill")).to_have_text("Starting run...")
            expect(page.locator("#run-title")).to_have_text(INTENT)
            expect(page.locator("#status-pill")).to_have_text("In progress", timeout=20_000)
            expect(page.get_by_text("Operon can make mistakes. Watch it and step in if needed.")).to_be_visible()
            expect(page.locator("#steps")).to_be_visible()
            expect(page.locator("#composer")).to_be_attached()

            # the run ends: the pill shows the outcome and a picture of the screen is on the page
            expect(page.locator("#status-pill")).not_to_have_text("In progress", timeout=60_000)
            assert page.locator("#status-pill").inner_text() not in {"Starting run...", "In progress"}
            expect(page.locator("#live-img")).to_be_visible(timeout=15_000)
            expect(page.locator("#step-counter")).to_contain_text("Step 3 of 25")
            assert len(starts) == 1, "a repeated Ctrl+Enter started the task twice"
            expect(page.locator("#steps .step-row .step-answer")).to_have_text("Final answer: " + ANSWER)  # in the row, whole, not 80 characters

            # the step log (KAN-390): a labelled row per step, a browser group, a Thought block, a loaded thumbnail
            expect(page.locator("#steps .step-row .step-label", has_text="Clicked (").first).to_be_visible(timeout=15_000)
            expect(page.locator("#steps details.env-group > summary").first).to_have_text("Using web browser")
            thought = page.locator("#steps details.thought").first
            expect(thought).to_be_attached()
            assert thought.get_attribute("open") is None
            thought.locator("summary").click()
            expect(thought).to_have_attribute("open", "")
            page.wait_for_function(
                "() => { const i = document.querySelector('#steps img.thumb'); return !!i && i.naturalWidth > 0; }",
                timeout=15_000,
            )
            page.locator("#steps img.thumb").first.click()
            expect(page.locator(".lightbox-img")).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.locator(".lightbox")).to_have_count(0)
            assert "Step 1" not in page.locator("#steps").inner_text()  # the old "Step N: action" lines are gone

            # a reload comes back to the same run, and the run is in the sidebar
            page.reload()
            assert page.url == run_url
            expect(page.locator("#run-title")).to_have_text(INTENT)
            expect(page.locator("#recent a").first).to_contain_text(INTENT)
            expect(page.locator("#recent a").first).to_contain_text("3 steps")

            # the live toggle and the expand button work without a running run
            page.get_by_role("button", name="Expand live view").click()
            expect(page.locator("#run")).to_have_class("run expanded")
            page.get_by_role("button", name="LIVE", exact=True).click()
            expect(page.locator("#live-toggle")).to_have_attribute("aria-pressed", "false")
            expect(page.locator("#live-img")).to_be_hidden()
            page.get_by_role("button", name="LIVE", exact=True).click()  # back on: the picture comes back
            expect(page.locator("#live-img")).to_be_visible(timeout=15_000)

            # moving to another run (here one that does not exist) never keeps this run's picture
            before = len(problems)
            page.evaluate("history.pushState(null, '', '/app/runs/no-such-run');"
                          "window.dispatchEvent(new PopStateEvent('popstate'))")
            expect(page.locator("#live-img")).to_be_hidden()
            page.wait_for_timeout(500)
            assert all("404" in text for text in problems[before:]), problems[before:]  # that run is unknown
            del problems[before:]

            # a wrong key opens the Connect panel instead of failing quietly
            page.evaluate("localStorage.setItem('operon.apiKey', 'wrong')")
            page.goto(f"{server}/app")
            expect(page.get_by_role("dialog", name="Connect")).to_be_visible()
            assert not problems or all("401" in text for text in problems), problems
        finally:
            browser.close()
