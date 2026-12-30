"""The real API in a thread, over a scripted browser loop, for the Run room page tests ($0).

Shared by ``test_run_room_page.py`` (KAN-389) and ``test_run_room_actions.py`` (KAN-391). The browser
loop the API starts runs is the production-wired loop of ``harness.py`` over a ``ScriptedClient``, so no
model call is made, and the front door starts the run in batch mode, which does not need the CDP port
9222 that an observable run owns.
"""

from __future__ import annotations

import asyncio
import functools
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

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
from operon.executor.tools import ToolExecutor
from operon.store.memory import FileBackedMemoryStore
from operon.store.run_store import FileBackedRunStore

from .harness import ScriptedClient
from .site import VIEWPORT

KEY = "run-room-e2e-key-0123456789abcdef"


class Hold:
    """A script entry whose reply the model gives only once the test sets ``release``, so the run stays
    "Working" while the test looks at the page. Gives up after a minute, so a failed test cannot hang."""

    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.release = threading.Event()


class RecordingClient(ScriptedClient):
    """A ScriptedClient that keeps every request the model was sent, to see what reached it.

    A script entry may be a function: it is given the request's contents and returns the reply, for a call
    that needs something only known at run time (a path the prompt names)."""

    def __init__(self, script: list, *, tools: tuple[str, ...] = ()) -> None:
        super().__init__(script, tools=tools)
        self.requests: list[str] = []

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.requests.append(repr(contents))
        if self._script and isinstance(self._script[0], Hold):
            held = self._script[0]
            deadline = time.monotonic() + 60
            while not held.release.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.05)  # never block the server's event loop: the page is still polling
            self._script[0] = held.reply
        if self._script and callable(self._script[0]):
            self._script[0] = self._script[0](contents)
        return await super().generate_turn(contents=contents)


def scripted_loop(
    tmp_path: Path, client: ScriptedClient, tools: tuple[str, ...] = (), planner: Any = None
) -> tuple[AgentLoop, NativeBrowserExecutor]:
    executor = NativeBrowserExecutor(
        artifact_dir=tmp_path / "artifacts", viewport_width=VIEWPORT[0], viewport_height=VIEWPORT[1],
        headless=True, record_video=False,
    )
    backend = BrowserComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt",
        browser_runtime=executor, tools=tools,
    )
    run_store = FileBackedRunStore(tmp_path / "runs")
    layers = _loop_layers(services=RuntimeServices(perception_service=backend, policy_delegate=backend))
    loop = AgentLoop(
        capture_service=ScreenCaptureService(executor=executor, root_dir=run_store.root_dir),
        perception_service=backend, run_store=run_store,
        executor=ToolExecutor(executor, tools) if tools else executor,
        memory_store=FileBackedMemoryStore(tmp_path / "memory"), environment=Environment.BROWSER,
        subtask_planner_client=planner, **layers,
    )
    return loop, executor


def open_options(page: Any) -> None:
    """Show Home's options (mode, files, schedule), which start closed (KAN-581)."""
    options = page.locator("#options")
    if options.is_hidden():
        page.locator("#options-btn").click()
    options.wait_for(state="visible")


def fits(page: Any, where: str) -> None:
    """No sideways scroll on a wide window, a narrow one, at 200% zoom or on a phone; then back to 1280."""
    for width in (1280, 800, 640, 360):
        page.set_viewport_size({"width": width, "height": 800})
        page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
        assert page.evaluate("[document.documentElement, ...document.querySelectorAll('.main, .sidebar, .approve-card,"
                             " .folder-card, .connect-card')].every(e => e.scrollWidth <= e.clientWidth)"), (where, width)
    page.set_viewport_size({"width": 1280, "height": 800})


def press_yes(page) -> None:
    """Press the card's Yes if it can be pressed now. One step in the page: the card can leave between two."""
    page.evaluate("""() => {
        const yes = [...document.querySelectorAll(".approve-card .btn-approve")].find(
            (b) => !b.disabled && b.getClientRects().length && b.textContent.startsWith("Yes"));
        if (!yes) return;
        yes.scrollIntoView({ block: "nearest" });
        const box = yes.getBoundingClientRect();
        // A DOM click would go through whatever lies over the button; a person's would not.
        if (yes.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2))) yes.click();
    }""")


@contextmanager
def serve_run_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: list, tools: tuple[str, ...] = (), *, planner: Any = None
) -> Iterator[tuple[str, RecordingClient]]:
    """Serve the API on a free loopback port; yield its URL and the scripted model client."""
    monkeypatch.setenv("API_KEYS", KEY)
    monkeypatch.delenv("OPERON_ALLOW_UNAUTHENTICATED", raising=False)
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "false")  # the run is stepped in the background
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    client = RecordingClient(script, tools=tools)
    loop, executor = scripted_loop(tmp_path, client, tools, planner)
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
        yield f"http://127.0.0.1:{port}", client
    finally:
        uv.should_exit = True  # the lifespan closes the executors the run built
        thread.join(timeout=30)
        runtime.browser_loop = previous
