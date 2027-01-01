"""A loopback forward proxy that every request of Operon's browser goes through (KAN-356).

Checking a URL before ``goto`` misses redirects, clicked links, page scripts, subresources, popups and
websockets. All of them reach the network through this proxy, which resolves the host, checks every address
(``operon.core.addresses``) and connects to a checked one, so a second DNS answer cannot change where a
request goes. ``CONNECT`` is tunnelled; plain HTTP is forwarded one request at a time, each one checked.

Only a client that gives the proxy's random password is served (anyone else gets 407), so another process on
this machine cannot use it, or the upstream proxy credentials behind it. The password is never on the browser's
command line: ``sign_in`` answers the proxy's challenge once for each browser context, and Chromium then sends it
by itself. Playwright is not given it, because it would then intercept every request: the HTTP cache goes off,
and a request Chromium starts again (as for google.com's client hints) is never continued.

The machine's own HTTP(S) proxy (environment or system settings; PAC files and SOCKS are not read) is used
for public hosts. It gets the name, not the checked address, because such proxies commonly refuse bare
addresses; a name that does not resolve here is left to it.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import ipaddress
import logging
import secrets
import socket
import ssl
import urllib.request
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

import h11

from operon.core import addresses as address_rules
from operon.core.addresses import (
    PUBLIC,
    AddressRefused,
    checked_addresses,
    classify_address,
)
from operon.core.urls import parse_web_url

if TYPE_CHECKING:
    from playwright.async_api import BrowserContext, Page

logger = logging.getLogger(__name__)

USERNAME = "operon"
_SIGN_IN_HOST = "operon-proxy.invalid"  # a name only the proxy answers; it is never looked up
SIGN_IN_URL = f"http://{_SIGN_IN_HOST}/"
_SIGN_IN_TIMEOUT_S = 15.0
_LOAD_PICTURE = """url => new Promise(done => {
    const picture = new Image();
    picture.onload = () => done(true);
    picture.onerror = () => done(false);
    picture.src = url;
})"""
_CONNECT_TIMEOUT_S = 15.0
_NEXT_ADDRESS_S = 0.25  # an address that has not answered by then gets company (RFC 8305's delay)
_REFUSED_UPLOAD_S = 5.0  # how long the rest of an upload is taken after the server has already answered
_SLOW_DIAL_S = 2.0  # a connection this slow is logged with what each address did
_CHUNK = 65536
_MAX_HEAD = 256 * 1024  # a request or response head; bodies are streamed, never held
_HOP_HEADERS = frozenset({
    b"connection", b"proxy-connection", b"keep-alive", b"proxy-authorization", b"te", b"upgrade", b"expect", b"host",
})

Stream = tuple[asyncio.StreamReader, asyncio.StreamWriter]


class _Socket:
    """Both ends of a plain connection to a server. An asyncio or uvloop stream drops the connection, unread answer
    included, when one write fails; here the answer can still be read, as a browser does (KAN-356)."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._out = b""

    async def read(self, size: int) -> bytes:
        return await asyncio.get_running_loop().sock_recv(self._sock, size)

    def write(self, data: bytes) -> None:
        self._out += data

    async def drain(self) -> None:
        data, self._out = self._out, b""
        if data:
            await asyncio.get_running_loop().sock_sendall(self._sock, data)

    def can_write_eof(self) -> bool:
        return True

    def write_eof(self) -> None:
        self._sock.shutdown(socket.SHUT_WR)

    def close(self) -> None:
        self._sock.close()


Reader = asyncio.StreamReader | _Socket
Writer = asyncio.StreamWriter | _Socket


class _Unreachable(OSError):
    pass


@dataclass(frozen=True)
class _Upstream:
    host: str
    port: int
    tls: bool
    authorization: str | None


def _host_and_port(url: str) -> tuple[str, int] | None:
    """The host and port of an http or https URL, read as a browser reads it (KAN-209)."""
    web = parse_web_url(url)
    if web.network_host is None or web.href is None:
        return None
    return web.network_host, urlsplit(web.href).port or (443 if web.scheme == "https" else 80)


def _upstream_for(scheme: str, host: str, port: int) -> _Upstream | None:
    url = urllib.request.getproxies().get(scheme)
    if not url or urllib.request.proxy_bypass(f"{host}:{port}"):
        return None
    url = url if "://" in url else f"http://{url}"
    where = _host_and_port(url)
    if where is None:
        return None
    parts = urlsplit(url)
    authorization = None
    if parts.username is not None:
        pair = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
        authorization = "Basic " + base64.b64encode(pair.encode()).decode()
    return _Upstream(*where, parts.scheme.lower() == "https", authorization)


async def _open(host: str, port: int, *, tls: bool = False, server_name: str | None = None) -> Stream:
    """``server_name`` is what a TLS certificate is checked against when ``host`` is one of its addresses."""
    context = ssl.create_default_context() if tls else None
    async with asyncio.timeout(_CONNECT_TIMEOUT_S):
        return await asyncio.open_connection(host, port, ssl=context, server_hostname=server_name)


async def _open_socket(host: str, port: int) -> tuple[_Socket, _Socket]:
    loop = asyncio.get_running_loop()
    error: OSError | None = None
    async with asyncio.timeout(_CONNECT_TIMEOUT_S):
        for family, kind, proto, _, where in await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM):
            sock = socket.socket(family, kind, proto)
            try:
                sock.setblocking(False)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                await loop.sock_connect(sock, where)
            except BaseException as exc:
                sock.close()
                if not isinstance(exc, OSError):
                    raise
                error = exc
            else:
                both = _Socket(sock)
                return both, both
    raise error or OSError(f"no address for {host}")


async def _route(scheme: str, host: str, port: int) -> tuple[list[str], _Upstream | None]:
    """The checked addresses of ``host``, and the machine's proxy when the request goes through it."""
    try:
        addresses = await checked_addresses(host, port)
    except OSError as exc:
        upstream = _upstream_for(scheme, host, port)
        if upstream is None:
            raise _Unreachable(f"could not resolve {host}") from exc
        return [], upstream
    # A private address the person allowed is on this machine's network: always reached directly.
    public = all(classify_address(ipaddress.ip_address(a)) == PUBLIC for a in addresses)
    return addresses, _upstream_for(scheme, host, port) if public else None


async def _dial[S: (Stream, tuple[_Socket, _Socket])](
    addresses: list[str], port: int, connect: Callable[[str, int], Coroutine[Any, Any, S]]
) -> S:
    """Connect to the first of these (checked) addresses that answers. The next one is started when one
    fails or has not answered after ``_NEXT_ADDRESS_S``, so a dead address does not hold the page."""
    loop = asyncio.get_running_loop()
    started = loop.time()
    waiting = list(addresses)
    running: dict[asyncio.Task[S], str] = {}
    tried: list[str] = []
    winner: asyncio.Task[S] | None = None
    try:
        while winner is None and (waiting or running):
            if waiting:
                address = waiting.pop(0)
                running[asyncio.create_task(connect(address, port))] = address
            done, _ = await asyncio.wait(
                running, timeout=_NEXT_ADDRESS_S if waiting else None, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                error = task.exception()
                if error is None:
                    winner = winner or task
                    continue
                address = running.pop(task)
                if not isinstance(error, OSError):  # TimeoutError is one
                    raise error
                tried.append(f"{address}: {type(error).__name__} after {loop.time() - started:.1f} s")
    finally:
        await _drop([task for task in running if task is not winner])
    took = loop.time() - started
    if took >= _SLOW_DIAL_S:
        logger.warning("guard proxy: %s after %.1f s to port %d of %s (%s)",
                       "connected" if winner else "no connection", took, port, ", ".join(addresses),
                       "; ".join(tried) or "no address failed")
    if winner is None:
        raise _Unreachable(f"could not connect ({'; '.join(tried)})")
    return winner.result()


async def _drop[S: (Stream, tuple[_Socket, _Socket])](attempts: list[asyncio.Task[S]]) -> None:
    """End connection attempts nobody needs, closing one that connected in the meantime."""
    for attempt in attempts:
        attempt.cancel()
    for result in await asyncio.gather(*attempts, return_exceptions=True):
        if not isinstance(result, BaseException):
            result[1].close()


async def _dial_upstream[S: (Stream, tuple[_Socket, _Socket])](
    upstream: _Upstream, connect: Callable[[str, int], Coroutine[Any, Any, S]]
) -> S:
    """Connect to the machine's proxy. Its addresses are tried as a server's are, so a dead one does not hold
    the page (KAN-690). They are not judged: it is the person's own proxy and may well be private."""
    async with asyncio.timeout(_CONNECT_TIMEOUT_S):
        found = await address_rules.resolve(upstream.host, upstream.port)
        return await _dial(found, upstream.port, connect)


async def _tunnel(upstream: _Upstream, host: str, port: int) -> Stream:
    connect = partial(_open, tls=True, server_name=upstream.host) if upstream.tls else _open
    reader, writer = await _dial_upstream(upstream, connect)
    try:
        target = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        auth = f"Proxy-Authorization: {upstream.authorization}\r\n" if upstream.authorization else ""
        writer.write(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n{auth}\r\n".encode("latin-1"))
        await writer.drain()
        async with asyncio.timeout(_CONNECT_TIMEOUT_S):
            head = await reader.readuntil(b"\r\n\r\n")
        status = head.split(b"\r\n", 1)[0].split()
        if len(status) < 2 or status[1] != b"200":
            raise _Unreachable(f"the machine's proxy refused the connection ({status[1:2]})")
    except BaseException:
        writer.close()
        raise
    return reader, writer


async def _pump(reader: Reader, writer: Writer) -> None:
    while data := await reader.read(_CHUNK):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()
    else:
        writer.close()


async def _splice(client: Stream, server: tuple[Reader, Writer]) -> None:
    pumps = [asyncio.create_task(_pump(client[0], server[1])), asyncio.create_task(_pump(server[0], client[1]))]
    try:
        await asyncio.gather(*pumps)
    finally:
        for pump in pumps:
            pump.cancel()
        await asyncio.gather(*pumps, return_exceptions=True)


async def _next_event(connection: h11.Connection, reader: Reader):
    while True:
        event = connection.next_event()
        if event is h11.NEED_DATA:
            connection.receive_data(await reader.read(_CHUNK))
            continue
        return event


async def _send(connection: h11.Connection, writer: Writer, event) -> None:
    data = connection.send(event)
    if data:
        writer.write(data)
        await writer.drain()


async def _upload(
    client: h11.Connection, reader: asyncio.StreamReader, outgoing: h11.Connection, writer: Writer
) -> None:
    """Send the browser's request body on. Once the server stops taking it, the rest is read and dropped."""
    taken = True
    while True:
        event = await _next_event(client, reader)
        if not isinstance(event, h11.Data | h11.EndOfMessage):
            raise EOFError("the browser went away during its request")
        if taken:
            try:
                await _send(outgoing, writer, event)
            except (OSError, RuntimeError):  # uvloop's word for a stream that is already closed
                taken = False  # its answer may still be there to read
        if isinstance(event, h11.EndOfMessage):
            return


async def _answer_event(outgoing: h11.Connection, reader: Reader, upload: asyncio.Task[None]):
    """The next event of the server's answer; a browser that goes away during its upload ends the wait."""
    answer = asyncio.create_task(_next_event(outgoing, reader))
    try:
        await asyncio.wait([answer, upload], return_when=asyncio.FIRST_COMPLETED)
        if not answer.done():
            await upload
        return await answer
    finally:
        await _end(answer)


async def _end(task: asyncio.Task) -> None:
    """Stop a task and wait until it is gone, so that nothing uses its socket after this."""
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def _discard(client: h11.Connection, reader: asyncio.StreamReader) -> None:
    """Take the rest of an upload that was already answered: closing on unread data would lose the answer."""
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(_REFUSED_UPLOAD_S):
            while client.their_state is h11.SEND_BODY:
                await _next_event(client, reader)


async def _reply(
    client: h11.Connection, writer: asyncio.StreamWriter, status: int, text: str,
    extra: tuple[tuple[str, str], ...] = (),
) -> None:
    """Answer in the proxy's own name and close."""
    body = f"Operon proxy: {text}\n".encode()
    headers = [("Content-Type", "text/plain; charset=utf-8"), ("Content-Length", str(len(body))), ("Connection", "close"), *extra]
    await _send(client, writer, h11.Response(status_code=status, headers=headers))
    await _send(client, writer, h11.Data(data=body))
    await _send(client, writer, h11.EndOfMessage())


# A 1x1 GIF. The sign-in is a picture load: unlike a fetch it is never preceded by a CORS preflight, which
# OPERON_BROWSER_EXTRA_HEADERS would cause and which cannot sign in.
_PIXEL = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")


async def _send_sign_in_picture(client: h11.Connection, writer: asyncio.StreamWriter) -> None:
    # no-store: a kept profile's cache must never answer this, or a new browser would not sign in at all.
    headers = [("Content-Type", "image/gif"), ("Content-Length", str(len(_PIXEL))), ("Cache-Control", "no-store"),
               ("Connection", "close")]
    await _send(client, writer, h11.Response(status_code=200, headers=headers))
    await _send(client, writer, h11.Data(data=_PIXEL))
    await _send(client, writer, h11.EndOfMessage())


def _forward_headers(request: h11.Request | h11.Response | h11.InformationalResponse) -> list[tuple[bytes, bytes]]:
    named = {
        token.strip().lower()
        for name, value in request.headers if name == b"connection"
        for token in value.split(b",")
    }
    return [
        (name, value) for name, value in request.headers.raw_items()
        if name.lower() not in _HOP_HEADERS and name.lower() not in named
    ]


async def sign_in(context: BrowserContext, page: Page, password: str) -> None:
    """Sign ``context`` in to the proxy from its new, blank ``page``. Only the sign-in request is intercepted, and
    only until it is answered."""
    cdp = await context.new_cdp_session(page)
    replies: set[asyncio.Task] = set()

    def reply(method: str, params: dict) -> None:
        task = asyncio.ensure_future(cdp.send(method, params))
        replies.add(task)

    def on_auth(event: dict) -> None:
        answer = {"response": "Default"}
        if event["authChallenge"].get("source") == "Proxy":
            answer = {"response": "ProvideCredentials", "username": USERNAME, "password": password}
        reply("Fetch.continueWithAuth", {"requestId": event["requestId"], "authChallengeResponse": answer})

    try:
        cdp.on("Fetch.authRequired", on_auth)
        cdp.on("Fetch.requestPaused", lambda event: reply("Fetch.continueRequest", {"requestId": event["requestId"]}))
        async with asyncio.timeout(_SIGN_IN_TIMEOUT_S):
            await cdp.send("Fetch.enable", {"handleAuthRequests": True, "patterns": [{"urlPattern": SIGN_IN_URL}]})
            signed_in = await page.evaluate(_LOAD_PICTURE, SIGN_IN_URL)
        if signed_in is not True:
            raise RuntimeError("the browser could not sign in to Operon's proxy")
    finally:
        # Disables Fetch with it. Replies still on their way are for a request that is over.
        await cdp.detach()
        await asyncio.gather(*replies, return_exceptions=True)


class GuardProxy:
    """One proxy on 127.0.0.1 and a random port, on the event loop that started it."""

    def __init__(self) -> None:
        self._starting: asyncio.Task[asyncio.Server] | None = None  # shared by concurrent starts
        self._clients: set[asyncio.Task] = set()
        self.password = secrets.token_urlsafe(32)
        pair = f"{USERNAME}:{self.password}".encode()
        self._authorization = b"Basic " + base64.b64encode(pair)

    async def start(self) -> str:
        """Start it if it is not running on this loop; returns its URL."""
        loop = asyncio.get_running_loop()
        starting = self._starting
        if starting is None or starting.get_loop() is not loop or (
            starting.done() and (starting.cancelled() or starting.exception() is not None)
        ):
            starting = self._starting = loop.create_task(asyncio.start_server(self._serve, "127.0.0.1", 0))
        server = await asyncio.shield(starting)
        return f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"

    async def aclose(self) -> None:
        starting, self._starting = self._starting, None
        if starting is None or starting.get_loop() is not asyncio.get_running_loop():
            return
        try:
            server = await starting
        except OSError:
            return  # it never listened; start() has raised it
        server.close()
        clients = list(self._clients)
        for task in clients:
            task.cancel()
        await asyncio.gather(*clients, return_exceptions=True)
        await server.wait_closed()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None  # a connection handler runs as a task
        self._clients.add(task)
        client = h11.Connection(h11.SERVER, max_incomplete_event_size=_MAX_HEAD)
        try:
            while await self._one_request(client, reader, writer):
                client.start_next_cycle()
        except asyncio.CancelledError:
            pass  # aclose()
        except (OSError, EOFError, h11.ProtocolError, asyncio.LimitOverrunError):
            logger.debug("guard proxy: a connection broke off", exc_info=True)
        finally:
            self._clients.discard(task)
            writer.close()

    async def _one_request(
        self, client: h11.Connection, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> bool:
        """Serve one request; True when the client connection may carry another."""
        request = await _next_event(client, reader)
        if not isinstance(request, h11.Request):
            return False
        given = [value for name, value in request.headers if name == b"proxy-authorization"]
        if len(given) != 1 or not hmac.compare_digest(given[0], self._authorization):
            await _reply(client, writer, 407, "this proxy serves only Operon's own browser",
                         (("Proxy-Authenticate", 'Basic realm="Operon"'),))
            return False
        target = request.target.decode("latin-1")
        connect = request.method == b"CONNECT"
        # CONNECT names "host:port"; its default port is 443, so it reads as an https URL.
        url = f"https://{target}" if connect else target
        where = _host_and_port(url)
        if where is None or (not connect and parse_web_url(url).scheme != "http"):
            await _reply(client, writer, 400, "not a proxy request")
            return False
        host, port = where
        if host == _SIGN_IN_HOST and not connect:
            await _send_sign_in_picture(client, writer)
            return False
        try:
            if connect:
                await self._connect(client, reader, writer, host, port)
                return False
            return await self._forward(client, reader, writer, request, target, host, port)
        except AddressRefused as exc:
            logger.warning("guard proxy refused a request: %s", exc)
            # KAN-690: a page's no-cors fetch must not learn which internal names exist, so on plain HTTP a
            # refused name is answered as an unknown one would be here: by silence, or by an answer when the
            # machine's proxy would get it. Only a page load is told why anyway: Chromium puts this header on
            # one, and a script cannot add it cross-site. A tunnel's 403 looks to a page like its 502.
            page_load = any(name == b"upgrade-insecure-requests" for name, _ in request.headers)
            if connect or page_load or _upstream_for("http", host, port) is not None:
                await _reply(client, writer, 403, str(exc))
        except (_Unreachable, TimeoutError, h11.RemoteProtocolError) as exc:
            logger.debug("guard proxy could not reach a server: %s", exc)
            # Plain HTTP gets no answer, so the navigation fails as it did without the proxy: a 502 page
            # would count as a page that loaded. A tunnel can say 502, which the browser treats as a failure.
            if connect and client.our_state is h11.SEND_RESPONSE:
                await _reply(client, writer, 502, str(exc))
        return False

    async def _connect(
        self, client: h11.Connection, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, host: str, port: int
    ) -> None:
        addresses, upstream = await _route("http" if port == 80 else "https", host, port)
        server = await (_tunnel(upstream, host, port) if upstream else _dial(addresses, port, _open))
        try:
            writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            server[1].write(client.trailing_data[0])
            await _splice((reader, writer), server)
        finally:
            server[1].close()

    async def _forward(
        self, client: h11.Connection, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
        request: h11.Request, target: str, host: str, port: int,
    ) -> bool:
        addresses, upstream = await _route("http", host, port)
        server: tuple[Reader, Writer]
        if upstream is None:
            server = await _dial(addresses, port, _open_socket)
        elif upstream.tls:
            server = await _dial_upstream(upstream, partial(_open, tls=True, server_name=upstream.host))
        else:
            server = await _dial_upstream(upstream, _open_socket)
        upload: asyncio.Task[None] | None = None
        try:
            headers = _forward_headers(request)
            netloc = f"[{host}]" if ":" in host else host
            if port != 80:
                netloc = f"{netloc}:{port}"
            headers.insert(0, (b"Host", netloc.encode("latin-1")))
            upgrade = next((value for name, value in request.headers if name == b"upgrade"), None)
            if upgrade is not None:
                headers += [(b"Upgrade", upgrade), (b"Connection", b"Upgrade")]
            else:
                headers.append((b"Connection", b"close"))
            # The path and query exactly as the browser sent them.
            after_scheme = target.partition("//")[2].partition("#")[0]
            start = min((i for i in (after_scheme.find("/"), after_scheme.find("?")) if i >= 0), default=-1)
            path = after_scheme[start:] if start >= 0 else "/"
            path = path if path.startswith("/") else f"/{path}"
            if upstream is not None:
                path = f"http://{netloc}{path}"
                if upstream.authorization:
                    headers.append((b"Proxy-Authorization", upstream.authorization.encode("latin-1")))
            outgoing = h11.Connection(h11.CLIENT, max_incomplete_event_size=_MAX_HEAD)
            await _send(outgoing, server[1], h11.Request(method=request.method, target=path, headers=headers))
            if client.they_are_waiting_for_100_continue:
                await _send(client, writer, h11.InformationalResponse(status_code=100, headers=[]))
            # Side by side with the answer: a server may refuse a large upload before it has read it all.
            upload = asyncio.create_task(_upload(client, reader, outgoing, server[1]))
            while True:
                event = await _answer_event(outgoing, server[0], upload)
                if isinstance(event, h11.InformationalResponse):
                    kept = _forward_headers(event)
                    if event.status_code == 101 and upgrade is not None:
                        kept += [(b"Upgrade", upgrade), (b"Connection", b"Upgrade")]
                    await _send(client, writer, h11.InformationalResponse(
                        status_code=event.status_code, headers=kept, reason=event.reason))
                    if event.status_code == 101:
                        await upload
                        writer.write(outgoing.trailing_data[0])
                        server[1].write(client.trailing_data[0])
                        await server[1].drain()
                        await _splice((reader, writer), server)
                        return False
                elif isinstance(event, h11.Response):
                    # Chromium would take a 407 for this proxy refusing its password, and drop its sign-in.
                    if event.status_code == 407:
                        raise _Unreachable(f"{host} or the machine's proxy asked for a proxy sign-in (407)")
                    await _send(client, writer, h11.Response(
                        status_code=event.status_code, headers=_forward_headers(event), reason=event.reason))
                elif isinstance(event, h11.Data):
                    await _send(client, writer, h11.Data(data=event.data))
                elif isinstance(event, h11.EndOfMessage):
                    await _send(client, writer, h11.EndOfMessage(headers=event.headers))
                    await _end(upload)
                    await _discard(client, reader)
                    break
                else:  # the server closed without an answer
                    raise _Unreachable("the server closed the connection without a response")
            return client.our_state is h11.DONE and client.their_state is h11.DONE
        finally:
            if upload is not None:
                await _end(upload)
            server[1].close()
