"""Real Chromium lifecycle coverage using local pages and WebSockets.

Marked ``browser_e2e``: run with ``-m browser_e2e -o addopts=""`` after playwright install chromium.
CI's "Browser end to end (Chromium)" job runs it.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from playwright.async_api import async_playwright

from operon.api import ws_stream
from operon.browser.manager import (
    BrowserManager,
    get_active_manager,
    set_active_manager,
)
from operon.core.runtime import current_runtime
from operon.executor.browser_native import NativeBrowserExecutor
from operon.models.policy import AgentAction

pytestmark = pytest.mark.browser_e2e


def drain(queue):
    while not queue.empty():
        queue.get_nowait()


async def color_frame(queue, expected):
    async with asyncio.timeout(5):
        while True:
            data = await queue.get()
            if not isinstance(data, bytes):
                continue
            image = Image.open(io.BytesIO(data)).convert("RGB")
            actual = image.getpixel((image.width // 2, image.height // 2))
            if all(abs(a - b) < 15 for a, b in zip(actual, expected)):
                return image


@pytest.fixture
async def connected_browser():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            headless=True, args=[f"--remote-debugging-port={port}"]
        )
        page = await browser.new_page(viewport={"width": 800, "height": 600})
        await page.set_content(
            '<body style="margin:0;background:rgb(25,70,130)"></body>'
        )
        await page.screenshot()
        manager = BrowserManager()
        queue = asyncio.Queue()
        current_runtime().stream.subscribers.append(queue)
        try:
            await manager.connect(port)
            yield browser, page, manager, queue, port
        finally:
            await manager.disconnect()
            current_runtime().stream.subscribers.remove(queue)
            await browser.close()


async def test_popup_chain_dialog_and_next_run(tmp_path: Path, serve_dir: str):
    (tmp_path / "index.html").write_text(
        '<body style="margin:0"><a href="child.html" target="_blank" style="display:block;width:200px;height:100px">child</a>'
    )
    (tmp_path / "child.html").write_text(
        '<body style="margin:0"><a href="grandchild.html" target="_blank" style="display:block;width:200px;height:100px">grandchild</a>'
    )
    (tmp_path / "grandchild.html").write_text(
        '<body style="margin:0"><input id="entry" style="width:300px;height:100px"><button style="display:block;width:300px;height:100px" onclick="alert(\'grandchild dialog\')">dialog</button>'
    )
    executor = NativeBrowserExecutor(
        artifact_dir=tmp_path / "artifacts", headless=True, record_video=False
    )
    run_id = "chain"
    executor.configure_run(run_id, headless=True, mode="batch")
    executor.set_current_run_id(run_id)
    try:
        result = await executor.execute(
            AgentAction(action_type="navigate", url=f"{serve_dir}/index.html")
        )
        assert result.success, result.detail
        for target in ["child.html", "grandchild.html"]:
            page = executor._sessions[run_id].page
            async with page.expect_popup(timeout=5000) as event:
                result = await executor.execute(
                    AgentAction(action_type="click", x=50, y=50)
                )
            assert result.success, result.detail
            popup = await event.value
            await popup.wait_for_load_state()
            assert (
                await executor.current_url_for_run(run_id)
                == f"{serve_dir}/{target}"
            )
        result = await executor.execute(
            AgentAction(action_type="type", x=50, y=50, text="grandchild input")
        )
        assert result.success, result.detail
        assert await popup.input_value("#entry") == "grandchild input"
        result = await executor.execute(AgentAction(action_type="click", x=50, y=150))
        assert result.success, result.detail
        assert executor.pop_last_dialog_message(run_id) == "grandchild dialog"
        old_browser = executor._sessions[run_id].browser
        old_pages = list(executor._sessions[run_id].context.pages)
        assert len(old_pages) == 3
        executor.configure_run("next", headless=True, mode="batch")
        executor.set_current_run_id("next")
        result = await executor.execute(
            AgentAction(action_type="navigate", url=f"{serve_dir}/index.html")
        )
        assert result.success, result.detail
        assert not old_browser.is_connected()
        assert all(p.is_closed() for p in old_pages)
        assert run_id not in executor._sessions
        assert len(executor._sessions["next"].context.pages) == 1
    finally:
        for key in list(executor._sessions):
            await executor.aclose_run(key)
        await executor.aclose()


async def test_stream_rate_stop_restart_reconnect(connected_browser):
    browser, page, manager, queue, port = connected_browser
    await manager.start_screencast(fps=5)
    await color_frame(queue, (25, 70, 130))
    # At 5fps, frequent rendering must be coalesced and still publish the final color.
    drain(queue)
    await page.evaluate("""() => { let n=0; window.animation=setInterval(() => {
      document.body.style.background = `rgb(${n++ % 255},70,130)`;
    }, 10); }""")
    times = []
    start = asyncio.get_running_loop().time()
    while asyncio.get_running_loop().time() - start < 1.2:
        await asyncio.wait_for(queue.get(), 2)
        times.append(asyncio.get_running_loop().time())
    assert 3 <= len(times) <= 8, times
    assert all(b - a > 0.15 for a, b in zip(times, times[1:])), times
    await page.evaluate(
        "clearInterval(window.animation); document.body.style.background='rgb(40,150,70)'"
    )
    await color_frame(queue, (40, 150, 70))
    # Queue a delayed frame, stop before its throttle deadline, and check cancellation.
    await page.evaluate("document.body.style.background='rgb(180,50,60)'")
    async with asyncio.timeout(3):
        while manager._pending_frame is None:
            await asyncio.sleep(0.005)
    await manager.stop_screencast()
    drain(queue)
    await asyncio.sleep(0.3)
    assert queue.empty(), "A stopped stream published a pending frame"
    assert manager._cdp is None
    assert manager.latest_frame is None
    for _ in range(3):
        await manager.start_screencast(fps=5)
        await manager.start_screencast(fps=5)
        await color_frame(queue, (180, 50, 60))
        await manager.stop_screencast()
        await manager.stop_screencast()
        drain(queue)
    await manager.disconnect()
    assert browser.is_connected()
    await manager.connect(port)
    await manager.start_screencast(fps=5)
    await color_frame(queue, (180, 50, 60))


async def test_task_tab_switch_stream_and_input(connected_browser):
    browser, original, manager, queue, _port = connected_browser
    await manager.start_screencast(fps=5)
    await color_frame(queue, (25, 70, 130))
    _, task = await manager.new_task_context()
    await task.set_content(
        '<body style="margin:0;background:rgb(40,150,70)"><input id="entry" style="position:absolute;left:70%;top:70%;width:20%;height:20%"></body>'
    )
    await color_frame(queue, (40, 150, 70))
    await manager.inject_input(0.8, 0.8, "type", text="task input")
    assert await task.input_value("#entry") == "task input"
    _, next_task = await manager.new_task_context()
    assert task.is_closed()
    assert not original.is_closed(), "User tab must survive task replacement"
    await next_task.set_content('<body style="background:rgb(180,50,60)"></body>')
    await color_frame(queue, (180, 50, 60))
    await manager.disconnect()
    assert browser.is_connected()
    assert not original.is_closed()


async def test_browser_websocket_clients_receive_static_frame_and_reconnect(
    connected_browser, monkeypatch, caplog
):
    import uvicorn
    from fastapi import FastAPI

    browser, page, manager, queue, _port = connected_browser
    monkeypatch.setenv("API_KEYS", "browser-regression-key")
    app = FastAPI()
    app.include_router(ws_stream.router)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    )
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    ws_port = sock.getsockname()[1]
    server_task = asyncio.create_task(server.serve(sockets=[sock]))
    prior_manager = current_runtime().stream.browser_manager
    ws_stream.set_browser_manager(manager)
    clients = await browser.new_context()
    try:
        async with asyncio.timeout(5):
            while not server.started:
                await asyncio.sleep(0.02)
        await manager.start_screencast(fps=15)
        await color_frame(queue, (25, 70, 130))
        await asyncio.sleep(
            0.2
        )  # Let the static scene settle before either client connects.
        for _ in range(2):
            client = await clients.new_page()
            # The stream's Origin gate refuses a blank page's "null" origin: load a page from the
            # server itself (a 404 is fine), so the handshake is a same-origin loopback one.
            await client.goto(f"http://127.0.0.1:{ws_port}/")
            await client.evaluate(
                """url => new Promise((resolve, reject) => {
                window.framesReceived = 0;
                window.ws = new WebSocket(url, ['x-api-key', 'browser-regression-key']);
                ws.binaryType = 'arraybuffer';
                ws.onmessage = async event => {
                    if (event.data instanceof ArrayBuffer) {
                        const img = await createImageBitmap(new Blob([event.data], {type:'image/jpeg'}));
                        const canvas = document.createElement('canvas');
                        canvas.width=img.width; canvas.height=img.height;
                        const ctx=canvas.getContext('2d'); ctx.drawImage(img,0,0);
                        window.pixel=Array.from(ctx.getImageData(img.width/2,img.height/2,1,1).data);
                        window.framesReceived++;
                    }
                };
                ws.onopen = resolve;
                ws.onerror = reject;
            })""",
                f"ws://127.0.0.1:{ws_port}/ws/stream",
            )
            await client.wait_for_function("window.framesReceived > 0", timeout=3000)
            pixel = await client.evaluate("window.pixel")
            assert all(abs(a - b) < 15 for a, b in zip(pixel[:3], (25, 70, 130)))
            await client.evaluate(
                """() => new Promise(resolve => { ws.onclose=resolve; ws.close(); })"""
            )
            await client.close()
        async with asyncio.timeout(3):
            while len(current_runtime().stream.subscribers) != 1:
                await asyncio.sleep(0.02)
    finally:
        await clients.close()
        server.should_exit = True
        await asyncio.wait_for(server_task, 10)
        sock.close()
        ws_stream.set_browser_manager(prior_manager)
    assert not [
        record
        for record in caplog.records
        if record.name == "uvicorn.error" and record.levelno >= 40
    ]


# ── KAN-601: the live picture follows the task's page, or stops ─────────────

BLUE, GREEN, RED, PLUM = (25, 70, 130), (40, 150, 70), (180, 50, 60), (120, 40, 140)


def colour_page(path: Path, colour, body: str = "", click: str = "") -> None:
    """A page of one solid colour. ``click`` runs on a click on its top-left block."""
    path.write_text(
        f'<body style="margin:0;background:rgb{colour}">'
        f'<div onclick="{click}" style="width:200px;height:100px"></div>{body}'
    )


@pytest.fixture
async def live_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An observable-mode executor factory and a subscriber to the live stream."""
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "off")
    queue: asyncio.Queue = asyncio.Queue()
    current_runtime().stream.subscribers.append(queue)
    executors: list[NativeBrowserExecutor] = []

    def make() -> NativeBrowserExecutor:
        executor = NativeBrowserExecutor(artifact_dir=tmp_path / "artifacts", headless=True, record_video=False)
        executors.append(executor)
        return executor

    try:
        yield make, queue
    finally:
        for executor in executors:
            await executor.aclose()
        manager = get_active_manager()
        if manager is not None:
            await manager.disconnect()
        set_active_manager(None)
        ws_stream.set_browser_manager(None)
        current_runtime().stream.subscribers.remove(queue)


async def open_run(executor, run_id: str, url: str) -> None:
    executor.configure_run(run_id, mode="observable")
    executor.set_current_run_id(run_id)
    result = await executor.execute(AgentAction(action_type="navigate", url=url))
    assert result.success, result.detail


async def click_block(executor) -> None:
    result = await executor.execute(AgentAction(action_type="click", x=50, y=50))
    assert result.success, result.detail


async def shown(executor, queue, colour, name: str) -> None:
    """A real frame of ``colour`` reaches the viewer, from the page called ``name``."""
    await color_frame(queue, colour)
    await asyncio.gather(*executor._live_view_tasks)
    manager = get_active_manager()
    assert manager._page is not None and manager._page.url.endswith(name), manager._page


async def test_live_view_follows_several_new_tabs_in_a_row(tmp_path: Path, serve_dir: str, live_run):
    make, queue = live_run
    for number, colour in enumerate((BLUE, GREEN, RED, PLUM)):
        link = f"window.open('tab{number + 1}.html', '_blank', 'noopener')"
        colour_page(tmp_path / f"tab{number}.html", colour, click=link)
    executor = make()
    await open_run(executor, "tabs", f"{serve_dir}/tab0.html")
    await shown(executor, queue, BLUE, "tab0.html")
    for number, colour in enumerate((GREEN, RED, PLUM), start=1):
        drain(queue)
        await click_block(executor)
        await shown(executor, queue, colour, f"tab{number}.html")


async def test_live_view_follows_a_popup_and_back_when_it_closes_itself(tmp_path: Path, serve_dir: str, live_run):
    make, queue = live_run
    colour_page(tmp_path / "opener.html", BLUE, click="window.open('popup.html', 'p', 'width=800,height=600')")
    colour_page(tmp_path / "popup.html", GREEN, click="setTimeout(() => window.close(), 200)")  # after the click has returned
    executor = make()
    await open_run(executor, "popup", f"{serve_dir}/opener.html")
    await shown(executor, queue, BLUE, "opener.html")
    drain(queue)
    await click_block(executor)
    await shown(executor, queue, GREEN, "popup.html")
    drain(queue)
    await click_block(executor)  # the popup closes itself
    await shown(executor, queue, BLUE, "opener.html")


@pytest.mark.parametrize("profile", ["off", "on"])
async def test_live_view_reconnects_after_the_browser_is_restarted(
    tmp_path: Path, serve_dir: str, live_run, monkeypatch: pytest.MonkeyPatch, profile: str
):
    make, queue = live_run
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", profile)
    colour_page(tmp_path / "one.html", BLUE)
    colour_page(tmp_path / "two.html", GREEN)
    executor = make()
    await open_run(executor, "one", f"{serve_dir}/one.html")
    await shown(executor, queue, BLUE, "one.html")
    old = get_active_manager()
    await executor.aclose_run("one")
    await executor.close_persistent_browser()  # with the profile on, closing the run already stopped it
    async with asyncio.timeout(5):
        while old.is_connected:
            await asyncio.sleep(0.02)
    drain(queue)
    executor = make()
    await open_run(executor, "two", f"{serve_dir}/two.html")
    await shown(executor, queue, GREEN, "two.html")
    assert get_active_manager() is not old


class SlowNewTabs:
    """The live view's browser connection, hearing of each new tab only ``delay`` seconds late."""

    def __init__(self, browser, delay: float) -> None:
        self._real, self._delay = browser, delay
        self._known = [page for context in browser.contexts for page in context.pages]
        self._first_seen: dict = {}

    def __getattr__(self, name):
        return getattr(self._real, name)

    @property
    def contexts(self):
        return [SimpleNamespace(pages=self._heard_of(context.pages)) for context in self._real.contexts]

    def _heard_of(self, pages):
        now = asyncio.get_running_loop().time()
        return [p for p in pages if p in self._known or now - self._first_seen.setdefault(p, now) >= self._delay]


async def test_live_view_follows_a_tab_its_connection_hears_of_late(tmp_path: Path, serve_dir: str, live_run):
    make, queue = live_run
    colour_page(tmp_path / "opener.html", BLUE, click="window.open('late.html', '_blank')")
    colour_page(tmp_path / "late.html", GREEN)
    executor = make()
    await open_run(executor, "late", f"{serve_dir}/opener.html")
    await shown(executor, queue, BLUE, "opener.html")
    manager = get_active_manager()
    manager._browser = SlowNewTabs(manager._browser, 0.5)
    drain(queue)
    await click_block(executor)
    await shown(executor, queue, GREEN, "late.html")


async def test_live_view_stops_and_refuses_input_when_the_tab_is_never_found(
    tmp_path: Path, serve_dir: str, live_run
):
    make, queue = live_run
    # The opener keeps repainting, so a stream still on it would keep sending frames.
    repaint = (
        "<script>window.got=[];for(const t of ['click','keydown'])addEventListener(t,e=>got.push(t),true);"
        "let n=0;setInterval(()=>{document.body.style.background=`rgb(25,70,${130+n++%3})`},20)</script>"
    )
    colour_page(tmp_path / "opener.html", BLUE, repaint, click="window.open('new.html', '_blank')")
    colour_page(tmp_path / "new.html", GREEN)
    executor = make()
    await open_run(executor, "lost", f"{serve_dir}/opener.html")
    await shown(executor, queue, BLUE, "opener.html")
    opener = executor._sessions["lost"].page
    manager = get_active_manager()
    manager._browser = SlowNewTabs(manager._browser, float("inf"))

    await click_block(executor)  # succeeds, with the live view still looking for the tab
    assert any(not task.done() for task in executor._live_view_tasks), "the step waited for the live view"
    received = await opener.evaluate("got.length")
    drain(queue)
    with pytest.raises(ValueError, match="nothing was sent"):
        await executor.user_input("lost", input_type="click", x_ratio=0.5, y_ratio=0.5)
    await ws_stream._handle_control({"type": "inject_input", "input_type": "key", "key": "a"})
    await asyncio.gather(*executor._live_view_tasks)
    await asyncio.sleep(0.3)

    items = [queue.get_nowait() for _ in range(queue.qsize())]
    assert not [item for item in items if isinstance(item, bytes)], "the old page was still streamed"
    assert [item["action"] for item in items if isinstance(item, dict) and item.get("error")] == ["inject_input"]
    assert manager.latest_frame is None and manager._page is None
    assert await opener.evaluate("got.length") == received


@pytest.mark.parametrize("how", ["crashed", "closed"])
async def test_the_next_run_gets_a_new_shared_browser_after_the_old_one_dies(
    tmp_path: Path, serve_dir: str, monkeypatch: pytest.MonkeyPatch, how: str
):
    """KAN-604: the next run used to fail on the dead browser, and every run after it."""
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "off")
    (tmp_path / "index.html").write_text('<body style="margin:0;background:rgb(25,70,130)"></body>')
    executor = NativeBrowserExecutor(artifact_dir=tmp_path / "artifacts", headless=True, record_video=False)
    previous = get_active_manager()
    set_active_manager(None)
    queue = asyncio.Queue()
    current_runtime().stream.subscribers.append(queue)

    async def open_page(run_id: str):
        executor.configure_run(run_id, headless=True, mode="observable")
        executor.set_current_run_id(run_id)
        return await executor.execute(AgentAction(action_type="navigate", url=f"{serve_dir}/index.html"))

    try:
        first = await open_page("first")
        assert first.success, first.detail
        browser = executor._obs_browser
        gone = asyncio.Event()
        browser.on("disconnected", lambda _browser: gone.set())
        if how == "crashed":
            cdp = await browser.new_browser_cdp_session()
            with contextlib.suppress(Exception):  # the reply is lost with the browser
                await cdp.send("Browser.crash")
        else:
            await browser.close()
        async with asyncio.timeout(10):
            await gone.wait()
        drain(queue)

        second = await open_page("second")

        assert second.success, second.detail
        assert executor._obs_browser is not browser
        await color_frame(queue, (25, 70, 130))
    finally:
        await executor.aclose()
        manager = get_active_manager()
        if manager is not None:
            await manager.disconnect()
        set_active_manager(previous)
        ws_stream.set_browser_manager(previous)
        current_runtime().stream.subscribers.remove(queue)


async def test_no_run_on_screen_still_takes_no_click_on_a_running_tasks_page(
    tmp_path: Path, serve_dir: str, live_run, monkeypatch: pytest.MonkeyPatch
):
    # KAN-616: a run resumed after another one finished is not marked as on screen.
    make, queue = live_run
    clicks = "<script>window.got=0;addEventListener('click',()=>got++,true)</script>"
    colour_page(tmp_path / "p.html", BLUE, clicks)
    executor = make()
    await open_run(executor, "run-a", f"{serve_dir}/p.html")
    await shown(executor, queue, BLUE, "p.html")
    page = executor._sessions["run-a"].page
    record = SimpleNamespace(status=SimpleNamespace(value="running"), in_takeover=False)

    async def get_run(run_id: str):
        return record

    monkeypatch.setattr(current_runtime(), "browser_loop", SimpleNamespace(run_store=SimpleNamespace(get_run=get_run)))
    stream = current_runtime().stream
    for name, value in (("browser_manager", get_active_manager()), ("browser_executor", executor),
                        ("active_loop", None), ("active_run_id", None)):
        monkeypatch.setattr(stream, name, value)

    click = {"type": "inject_input", "input_type": "click", "x_ratio": 0.5, "y_ratio": 0.5}
    await ws_stream._handle_control(click)
    record.in_takeover = True  # the click that is let through arrives; the refused one never does
    await ws_stream._handle_control(click)
    async with asyncio.timeout(5):
        while not await page.evaluate("got"):
            await asyncio.sleep(0.02)
    await asyncio.sleep(0.3)
    assert await page.evaluate("got") == 1
