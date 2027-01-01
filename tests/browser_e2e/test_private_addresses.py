"""KAN-356 in a real Chromium: a page on 127.0.0.1, and every way to reach it from a public page, is refused
unless OPERON_BROWSER_ALLOW_PRIVATE is on. The "public" site is a local server: its name resolves to a public
address by patch, and the guard proxy's dial to that address is pointed back at it."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import socket
import ssl
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from playwright.async_api import Error

from operon.browser import guard_proxy
from operon.core import addresses
from operon.executor.browser_native import NativeBrowserExecutor
from operon.models.policy import ActionType, AgentAction

PUBLIC_IP = "93.184.216.34"


@pytest.fixture
def server(chromium):
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            port = self.server.server_address[1]
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{port}/secret")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = b"<title>secret</title>SECRET"
            if self.path == "/public":
                # ``ended`` counts the image, fetch and socket as each one ends, however it ends.
                body = (f'<title>public</title><script>window.ended = 0</script>'
                        f'<img src="http://127.0.0.1:{port}/from-img" onload="ended++" onerror="ended++">'
                        f'<script>fetch("http://localhost:{port}/from-fetch").catch(()=>{{}}).finally(()=>ended++);'
                        f'new WebSocket("ws://127.0.0.1:{port}/from-socket").onclose = () => ended++</script>').encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield httpd.server_address[1], hits
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def public_name(monkeypatch):
    real_resolve, real_open, real_socket = addresses.resolve, guard_proxy._open, guard_proxy._open_socket

    async def resolve(host, port):
        return [PUBLIC_IP] if host == "public.test" else await real_resolve(host, port)

    async def dial(host, port, *, tls=False):
        return await real_open("127.0.0.1" if host == PUBLIC_IP else host, port, tls=tls)

    monkeypatch.setattr(addresses, "resolve", resolve)
    async def dial_socket(host, port):
        return await real_socket("127.0.0.1" if host == PUBLIC_IP else host, port)

    monkeypatch.setattr(guard_proxy, "_open", dial)
    monkeypatch.setattr(guard_proxy, "_open_socket", dial_socket)
    monkeypatch.setattr(guard_proxy.urllib.request, "getproxies", lambda: {})


async def _open(tmp_path, url: str, mode: str = "batch") -> tuple[str, str]:
    """Load ``url`` the way a redirect or a link does (no NAVIGATE check); returns (final url, page text)."""
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    executor.configure_run("run-private", headless=True, mode=mode)
    executor.set_current_run_id("run-private")
    try:
        page = await executor._current_page()
        try:
            await page.goto(url)
            # The page's own image, fetch and socket; other pages do not count them.
            await page.wait_for_function("window.ended === undefined || window.ended === 3", timeout=10_000)
            return page.url, await page.content()
        except Exception as exc:
            return "", str(exc)
    finally:
        await executor.aclose_run("run-private")
        await executor.aclose()


@pytest.mark.parametrize("path", ["/secret", "/redirect"])
async def test_a_loopback_page_and_a_redirect_to_it_load_only_with_the_setting(
    server, public_name, tmp_path, monkeypatch, path
):
    port, hits = server
    url = f"http://127.0.0.1:{port}{path}" if path == "/secret" else f"http://public.test:{port}{path}"

    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    _, text = await _open(tmp_path, url)
    assert "OPERON_BROWSER_ALLOW_PRIVATE" in text and "SECRET" not in text
    assert "/secret" not in hits

    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    final, text = await _open(tmp_path, url)
    assert final.endswith("/secret") and "SECRET" in text


async def test_a_public_pages_own_requests_cannot_reach_loopback(server, public_name, tmp_path, monkeypatch):
    port, hits = server
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    _, text = await _open(tmp_path, f"http://public.test:{port}/public")
    assert "<title>public</title>" in text
    assert [h for h in hits if h.startswith("/from-")] == []

    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    await _open(tmp_path, f"http://public.test:{port}/public")
    assert {"/from-img", "/from-fetch", "/from-socket"} <= set(hits)


@pytest.mark.parametrize(("mode", "profile"), [("batch", "on"), ("observable", "off"), ("observable", "on")])
async def test_every_way_of_launching_the_browser_uses_the_proxy(server, public_name, tmp_path, monkeypatch, mode, profile):
    port, hits = server
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", profile)
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    _, text = await _open(tmp_path, f"http://127.0.0.1:{port}/secret", mode)
    assert "OPERON_BROWSER_ALLOW_PRIVATE" in text and hits == []


async def test_navigate_says_why(server, tmp_path, monkeypatch):
    port, hits = server
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    executor.set_current_run_id("run-private")
    try:
        result = await executor.execute(
            AgentAction(action_type=ActionType.NAVIGATE, url=f"http://127.0.0.1:{port}/secret")
        )
    finally:
        await executor.aclose_run("run-private")
        await executor.aclose()
    assert not result.success and "OPERON_BROWSER_ALLOW_PRIVATE" in result.detail and hits == []


async def test_a_pages_fetch_sees_a_private_name_as_an_unknown_one(server, public_name, tmp_path, monkeypatch):
    """KAN-690: a difference would tell a public page which internal names exist."""
    port, _ = server
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    patched = addresses.resolve

    async def resolve(host, port):
        if host == "intranet.test":
            return ["10.0.0.5"]
        if host == "nosuch.test":
            raise OSError("no such name")
        return await patched(host, port)

    monkeypatch.setattr(addresses, "resolve", resolve)
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    executor.set_current_run_id("run-probe")
    try:
        page = await executor._current_page()
        await page.goto(f"http://public.test:{port}/secret")
        seen = await page.evaluate("""() => Promise.all(['intranet.test', 'nosuch.test'].map(name =>
            fetch(`http://${name}/`, {mode: 'no-cors'}).then(r => `answered: ${r.type}`, String)))""")
    finally:
        await executor.aclose_run("run-probe")
        await executor.aclose()
    assert seen[0] == seen[1] and "TypeError" in seen[0], seen


def _frame(handler: BaseHTTPRequestHandler) -> None:
    """Accept a websocket and send the text ``hi``."""
    key = handler.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
    handler.send_response(101)
    handler.send_header("Upgrade", "websocket")
    handler.send_header("Connection", "Upgrade")
    handler.send_header("Sec-WebSocket-Accept", base64.b64encode(hashlib.sha1(key.encode()).digest()).decode())
    handler.end_headers()
    handler.wfile.write(b"\x81\x02hi")
    handler.wfile.flush()


_EVERY_KIND = """<title>kinds</title><script>
const done = []; const say = (what) => { done.push(what); document.title = done.sort().join(' '); };
const ws = new WebSocket(location.origin.replace('http', 'ws') + '/socket'); ws.onmessage = () => say('socket');
fetch('/fetch').then(() => say('fetch'));
new Worker(URL.createObjectURL(new Blob([`fetch('${location.origin}/worker').then(() => postMessage(1))`])))
  .onmessage = () => say('worker');
window.open('/popup'); addEventListener('message', () => say('popup'));
if (navigator.serviceWorker) navigator.serviceWorker.register('/sw.js')
  .then(() => navigator.serviceWorker.ready).then(() => say('service-worker'));
</script>"""


class _Kinds(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/socket":
            _frame(self)
            return
        body, kind = b"ok", "text/plain"
        if self.path == "/":
            body, kind = _EVERY_KIND.encode(), "text/html"
        elif self.path == "/popup":
            body, kind = b"<script>opener.postMessage(1, '*')</script>", "text/html"
        elif self.path == "/sw.js":
            body, kind = b"self.oninstall = (e) => e.waitUntil(fetch('/from-service-worker'))", "text/javascript"
        self.server.hits.append(self.path)
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


@pytest.fixture(params=["http", "https"])
def kinds(request, chromium, tmp_path, monkeypatch):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Kinds)
    httpd.hits = []
    if request.param == "https":
        cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj",
                        "/CN=localhost", "-keyout", str(key), "-out", str(cert)], check=True, capture_output=True)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert, key)
        httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
        # The certificate is self-signed; only this test's contexts and Chromium accept it.
        real = NativeBrowserExecutor._context_kwargs

        def kwargs(self, run_id):
            made, video = real(self, run_id)
            return {**made, "ignore_https_errors": True}, video

        monkeypatch.setattr(NativeBrowserExecutor, "_context_kwargs", kwargs)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield request.param, httpd.server_address[1], httpd.hits
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.parametrize(("mode", "profile"), [("batch", "off"), ("batch", "on"), ("observable", "off")])
async def test_every_kind_of_request_gives_the_proxy_its_password(
    kinds, public_name, tmp_path, monkeypatch, mode, profile
):
    """Plain and TLS pages, their websockets, fetches, workers and popups all pass the proxy's password."""
    scheme, port, hits = kinds
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", profile)
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    expected = {"socket", "fetch", "worker", "popup"}
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    executor.configure_run("run-kinds", headless=True, mode=mode)
    executor.set_current_run_id("run-kinds")
    try:
        page = await executor._current_page()
        await page.goto(f"{scheme}://public.test:{port}/")
        await page.wait_for_function(
            "want => want.every(w => document.title.split(' ').includes(w))", arg=sorted(expected), timeout=10_000
        )
    finally:
        await executor.aclose_run("run-kinds")
        await executor.aclose()
    assert {"/fetch", "/worker", "/popup"} <= set(hits)


async def test_a_service_worker_gives_the_proxy_its_password(chromium, tmp_path, monkeypatch):
    """A service worker needs a secure context, so this page is on localhost, with the setting on."""
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Kinds)
    httpd.hits = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    executor.set_current_run_id("run-sw")
    try:
        page = await executor._current_page()
        await page.goto(f"http://localhost:{httpd.server_address[1]}/")
        await page.wait_for_function("document.title.includes('service-worker')", timeout=10_000)
    finally:
        await executor.aclose_run("run-sw")
        await executor.aclose()
        httpd.shutdown()
        httpd.server_close()
    assert {"/sw.js", "/from-service-worker"} <= set(httpd.hits)


class _Cacheable(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.hits.append(self.path)
        body = b"<title>cached</title>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Cache-Control", "max-age=600")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


@pytest.mark.parametrize(("mode", "profile"), [("batch", "off"), ("batch", "on"), ("observable", "off"), ("observable", "on")])
async def test_the_proxy_sign_in_leaves_no_request_interception_on(chromium, tmp_path, monkeypatch, mode, profile):
    """With interception on, a request Chromium starts again is never continued (every app task hung on
    google.com) and the HTTP cache is off. The cache is what a local page can see: the second fetch of a cacheable
    address must not reach the server. A websocket as the first request shows the sign-in happened before it."""
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", profile)
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    # Headers of the run's own change how the sign-in request is made (a CORS preflight comes first).
    monkeypatch.setenv("OPERON_BROWSER_EXTRA_HEADERS", '{"Authorization": "Bearer fake", "X-Mine": "value-1"}')
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Cacheable)
    httpd.hits = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    executor.configure_run("run-cache", headless=True, mode=mode)
    executor.set_current_run_id("run-cache")
    origin = f"127.0.0.1:{httpd.server_address[1]}"
    try:
        page = await executor._current_page()
        await page.evaluate(f"new Promise(done => {{ const s = new WebSocket('ws://{origin}/first'); "
                            "s.onopen = s.onerror = s.onclose = done })")
        await page.goto(f"http://{origin}/page")
        for _ in range(2):
            await page.evaluate("fetch('/kept').then(r => r.text())")
    finally:
        await executor.aclose_run("run-cache")
        await executor.aclose()
        httpd.shutdown()
        httpd.server_close()
    assert httpd.hits.count("/kept") == 1
    assert "/first" in httpd.hits


_EVERY_LAUNCH = [("batch", "off"), ("batch", "on"), ("observable", "off"), ("observable", "on")]

_STUN = """async port => {
    const peer = new RTCPeerConnection({iceServers: [{urls: `stun:127.0.0.1:${port}`}]});
    peer.createDataChannel('x');
    await peer.setLocalDescription(await peer.createOffer());
    await new Promise(done => {
        peer.onicegatheringstatechange = () => peer.iceGatheringState === 'complete' && done();
        setTimeout(done, 3000);
    });
    peer.close();
}"""


@pytest.mark.parametrize(("mode", "profile"), _EVERY_LAUNCH)
async def test_webrtc_sends_no_udp_around_the_proxy(server, public_name, tmp_path, monkeypatch, mode, profile):
    port, _ = server
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", profile)
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    executor.configure_run("run-rtc", headless=True, mode=mode)
    executor.set_current_run_id("run-rtc")
    packets = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.setblocking(False)
        try:
            page = await executor._current_page()
            await page.goto(f"http://public.test:{port}/secret")
            await page.evaluate(_STUN, listener.getsockname()[1])
        finally:
            await executor.aclose_run("run-rtc")
            await executor.aclose()
        with contextlib.suppress(BlockingIOError):
            while listener.recv(2048):
                packets += 1
    assert packets == 0


class _AsksForProxySignIn(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.hits.append(self.path)
        refused = self.path != "/good"
        body = b"<title>good</title>"
        self.send_response(407 if refused else 200)
        if refused:
            self.send_header("Proxy-Authenticate", 'Basic realm="Operon"')
        self.send_header("Content-Type", "text/html")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


async def test_a_sites_407_does_not_end_the_browsers_sign_in(chromium, public_name, tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _AsksForProxySignIn)
    httpd.hits = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    executor.set_current_run_id("run-407")
    origin = f"public.test:{httpd.server_address[1]}"
    try:
        page = await executor._current_page()
        await page.goto(f"http://{origin}/good")
        await page.evaluate(f"new Promise(done => {{ const s = new WebSocket('ws://{origin}/socket'); "
                            "s.onopen = s.onerror = s.onclose = done })")
        with contextlib.suppress(Error):  # a failed load, as for a dead server
            await page.goto(f"http://{origin}/sign-in")
        with contextlib.suppress(Error):  # let the error page arrive, so it does not interrupt the next load
            await page.wait_for_url("chrome-error://**", timeout=3000)
        answer = await page.goto(f"http://{origin}/good")
        assert answer is not None and answer.status == 200 and await page.title() == "good"
    finally:
        await executor.aclose_run("run-407")
        await executor.aclose()
        httpd.shutdown()
        httpd.server_close()
    assert "/sign-in" in httpd.hits and httpd.hits.count("/good") == 2


@pytest.mark.parametrize(("mode", "profile"), _EVERY_LAUNCH)
async def test_the_har_never_holds_the_proxy_password(server, public_name, tmp_path, monkeypatch, mode, profile):
    port, _ = server
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", profile)
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    monkeypatch.setenv("OPERON_BROWSER_HAR_DIR", str(tmp_path / "har"))
    executor = NativeBrowserExecutor(artifact_dir=tmp_path / "artifacts", headless=True, record_video=False)
    executor.configure_run("run-har", headless=True, mode=mode)
    executor.set_current_run_id("run-har")
    url = f"http://public.test:{port}/secret"
    try:
        page = await executor._current_page()
        await page.goto(url)
        assert executor._guard_proxy is not None
        password = executor._guard_proxy.password
    finally:
        await executor.aclose_run("run-har")
        await executor.aclose()
    (har,) = (tmp_path / "har").iterdir()
    text = har.read_text(encoding="utf-8")
    assert har.name == "run-har.har"
    assert password not in text and base64.b64encode(f"operon:{password}".encode()).decode() not in text
    assert "proxy-authorization" not in text.lower()
    assert url in [entry["request"]["url"] for entry in json.loads(text)["log"]["entries"]]


@pytest.mark.parametrize("mode", ["batch", "observable"])
async def test_a_cancelled_close_leaves_only_a_clean_har(server, public_name, tmp_path, monkeypatch, mode):
    port, _ = server
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "off")
    monkeypatch.setenv("OPERON_BROWSER_HAR_DIR", str(tmp_path / "har"))
    executor = NativeBrowserExecutor(artifact_dir=tmp_path / "artifacts", headless=True, record_video=False)
    executor.configure_run("run-cut", headless=True, mode=mode)
    executor.set_current_run_id("run-cut")
    try:
        page = await executor._current_page()
        await page.goto(f"http://public.test:{port}/secret")
        # A HAR large enough that Playwright is still writing it when the cancel arrives.
        await page.evaluate("Promise.all([...Array(300).keys()].map(i => fetch('/secret?' + i).then(r => r.text())))")
        assert executor._guard_proxy is not None
        password = executor._guard_proxy.password
        context = executor._sessions["run-cut"].context
        closing, close = asyncio.Event(), context.close

        async def noted_close() -> None:
            closing.set()
            await close()

        monkeypatch.setattr(context, "close", noted_close)
        ending = asyncio.create_task(executor.aclose_run("run-cut"))
        await asyncio.wait_for(closing.wait(), timeout=10)
        await asyncio.sleep(0.002)  # into the close, before Playwright has written the HAR
        assert ending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ending
    finally:
        await executor.aclose_run("run-cut")
        await executor.aclose()
    (har,) = (tmp_path / "har").iterdir()
    text = har.read_text(encoding="utf-8")
    assert har.name == "run-cut.har" and json.loads(text)["log"]["entries"]
    assert password not in text and "proxy-authorization" not in text.lower()


async def test_a_refused_upload_shows_the_servers_answer(chromium, public_name, tmp_path, monkeypatch):
    """The server answers 413 and closes with the body unread, as a size limit does."""
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "false")

    async def serve(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        status = b"413 Payload Too Large" if head.startswith(b"POST") else b"200 OK"
        writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Type: text/html\r\nContent-Length: 3\r\n\r\nbig")
        await writer.drain()
        writer.close()

    site = await asyncio.start_server(serve, "127.0.0.1", 0)
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)
    executor.set_current_run_id("run-upload")
    try:
        page = await executor._current_page()
        await page.goto(f"http://public.test:{site.sockets[0].getsockname()[1]}/")
        for size in (300_000, 2_000_000, 20_000_000):
            answers = await page.evaluate("""async size => {
                const got = [];
                for (let i = 0; i < 5; i++)
                    got.push(await fetch('/up', {method: 'POST', body: new Uint8Array(size)}).then(r => r.status, String));
                return got;
            }""", size)
            assert answers == [413] * 5, size
    finally:
        await executor.aclose_run("run-upload")
        await executor.aclose()
        site.close()
