"""The browser's guard proxy (KAN-356), driven over loopback sockets. Name resolution is patched and the
dial to a "public" address is redirected to a local test server, so nothing leaves the machine."""

from __future__ import annotations

import asyncio
import base64
import contextlib

import pytest

from operon.browser import guard_proxy
from operon.core import addresses

PUBLIC_IP = "93.184.216.34"


class Site:
    """A keep-alive HTTP server that records each request head and body."""

    def __init__(self) -> None:
        self.requests: list[bytes] = []

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(OSError, asyncio.IncompleteReadError):
            first = await reader.readexactly(4)
            if first == b"ping":  # raw bytes through a tunnel
                writer.write(b"echo:ping")
                await writer.drain()
                writer.close()
                return
            head = first + await reader.readuntil(b"\r\n\r\n")
            if head.startswith(b"CONNECT "):
                self.requests.append(head)
                writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
                head = b""
            lower = head.lower()
            if not head or b"upgrade: websocket" in lower:
                if head:
                    self.requests.append(head)
                    if b" /sign-in " in head.split(b"\r\n")[0]:
                        writer.write(b"HTTP/1.1 407 No\r\nContent-Length: 0\r\n\r\n")
                        await writer.drain()
                        writer.close()
                        return
                    writer.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
                while data := await reader.read(100):  # echo
                    writer.write(b"echo:" + data)
                    await writer.drain()
                return
            body = b""
            if b"content-length:" in lower:
                body = await reader.readexactly(int(lower.split(b"content-length:")[1].split()[0]))
            self.requests.append(head + body)
            if b" /sign-in " in head.split(b"\r\n")[0]:
                writer.write(b'HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm="x"\r\n'
                             b"Content-Length: 0\r\n\r\n")
            elif b" /redirect " in head.split(b"\r\n")[0]:
                writer.write(b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/secret\r\nContent-Length: 0\r\n\r\n")
            else:
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
            await writer.drain()
        writer.close()


def _connect_with(monkeypatch, dial) -> None:
    """``dial`` opens every connection of the proxy, for tunnels and for plain HTTP."""
    monkeypatch.setattr(guard_proxy, "_open", dial)
    monkeypatch.setattr(guard_proxy, "_open_socket", dial)


class World:
    def __init__(self) -> None:
        self.names: dict[str, list[list[str]]] = {}
        self.dialed: list[tuple[str, int]] = []
        self.lookups: list[str] = []
        self.site = Site()
        self.port = 0


@pytest.fixture
async def world(monkeypatch):
    world = World()
    server = await asyncio.start_server(world.site.serve, "127.0.0.1", 0)
    world.port = server.sockets[0].getsockname()[1]

    async def resolve(host: str, port: int) -> list[str]:
        world.lookups.append(host)
        answers = world.names.get(host)
        if not answers:
            raise OSError("no such name")
        return answers.pop(0) if len(answers) > 1 else answers[0]

    async def dial(host: str, port: int, *, tls: bool = False):
        world.dialed.append((host, port))
        return await asyncio.open_connection("127.0.0.1", world.port)

    monkeypatch.setattr(addresses, "resolve", resolve)
    _connect_with(monkeypatch, dial)
    monkeypatch.setattr(guard_proxy.urllib.request, "getproxies", lambda: {})
    monkeypatch.delenv("OPERON_BROWSER_ALLOW_PRIVATE", raising=False)
    proxy = guard_proxy.GuardProxy()
    world.url = await proxy.start()
    world.auth = b"Proxy-Authorization: Basic " + base64.b64encode(f"operon:{proxy.password}".encode()) + b"\r\n"
    try:
        yield world
    finally:
        await proxy.aclose()
        server.close()


class _Signed:
    """A writer that adds the proxy's password to each request head, as the browser does."""

    def __init__(self, writer: asyncio.StreamWriter, auth: bytes) -> None:
        self._writer, self._auth = writer, auth

    def write(self, data: bytes) -> None:
        if b" HTTP/1.1\r\n" in data:
            data = data.replace(b" HTTP/1.1\r\n", b" HTTP/1.1\r\n" + self._auth, 1)
        self._writer.write(data)

    def close(self) -> None:
        self._writer.close()


async def _client(world: World, *, signed: bool = True):
    reader, writer = await asyncio.open_connection("127.0.0.1", int(world.url.rsplit(":", 1)[1]))
    return reader, _Signed(writer, world.auth) if signed else writer


async def _response(reader: asyncio.StreamReader) -> tuple[bytes, bytes]:
    async with asyncio.timeout(5):
        head = await reader.readuntil(b"\r\n\r\n")
        lower = head.lower()
        length = int(lower.split(b"content-length:")[1].split()[0]) if b"content-length:" in lower else 0
        return head, await reader.readexactly(length)


async def _ask(world: World, request: bytes) -> tuple[bytes, bytes]:
    reader, writer = await _client(world)
    writer.write(request)
    try:
        return await _response(reader)
    finally:
        writer.close()


def _get(url: str, extra: str = "") -> bytes:
    return f"GET {url} HTTP/1.1\r\nHost: ignored.example\r\n{extra}\r\n".encode()


# What Chromium puts on a page load; only such a request is told why it was refused (KAN-690).
PAGE_LOAD = "Upgrade-Insecure-Requests: 1\r\n"


async def _answer_to(world: World, request: bytes) -> bytes:
    """Every byte the proxy sends for one request, up to the close of the connection."""
    reader, writer = await _client(world)
    writer.write(request)
    try:
        async with asyncio.timeout(5):
            return await reader.read()
    finally:
        writer.close()


async def test_every_request_on_a_kept_connection_is_checked(world) -> None:
    world.names = {"public.example": [[PUBLIC_IP]], "intranet.example": [["10.0.0.5"]]}
    reader, writer = await _client(world)
    writer.write(_get("http://public.example/a?q=%20"))
    head, body = await _response(reader)
    assert head.startswith(b"HTTP/1.1 200") and body == b"hello"
    writer.write(_get("http://public.example/b"))
    assert (await _response(reader))[1] == b"hello"
    writer.write(_get("http://intranet.example/", PAGE_LOAD))
    head, body = await _response(reader)
    writer.close()

    assert head.startswith(b"HTTP/1.1 403") and b"OPERON_BROWSER_ALLOW_PRIVATE" in body
    assert world.dialed == [(PUBLIC_IP, 80), (PUBLIC_IP, 80)]
    first = world.site.requests[0]
    assert first.startswith(b"GET /a?q=%20 HTTP/1.1") and b"Host: public.example\r\n" in first
    assert b"ignored.example" not in first


@pytest.mark.parametrize("request_head", [
    b"GET http://public.example/ HTTP/1.1\r\nHost: x\r\n",
    b"CONNECT public.example:443 HTTP/1.1\r\nHost: x\r\n",
])
@pytest.mark.parametrize("authorization", [b"", b"Proxy-Authorization: Basic b3Blcm9uOndyb25n\r\n"])
async def test_a_client_without_the_password_gets_407(world, request_head, authorization) -> None:
    world.names = {"public.example": [[PUBLIC_IP]]}
    reader, writer = await _client(world, signed=False)
    writer.write(request_head + authorization + b"\r\n")
    head, _ = await _response(reader)
    writer.close()
    assert head.startswith(b"HTTP/1.1 407") and b'Proxy-Authenticate: Basic realm="Operon"' in head
    assert world.dialed == [] and world.lookups == []


async def test_the_password_is_new_for_each_proxy_and_never_sent_on(world) -> None:
    assert guard_proxy.GuardProxy().password != guard_proxy.GuardProxy().password
    world.names = {"public.example": [[PUBLIC_IP]]}
    await _ask(world, _get("http://public.example/"))
    assert b"proxy-authorization" not in world.site.requests[0].lower()


async def test_the_sign_in_address_is_answered_by_the_proxy_and_only_with_the_password(world) -> None:
    head, body = await _ask(world, _get("http://operon-proxy.invalid/"))
    assert head.startswith(b"HTTP/1.1 200") and b"Cache-Control: no-store\r\n" in head and body.startswith(b"GIF89a")
    reader, writer = await _client(world, signed=False)
    writer.write(_get("http://operon-proxy.invalid/"))
    assert (await _response(reader))[0].startswith(b"HTTP/1.1 407")
    writer.close()
    assert world.dialed == [] and world.lookups == []


async def test_a_request_body_is_forwarded(world) -> None:
    world.names = {"public.example": [[PUBLIC_IP]]}
    head, _ = await _ask(world, b"POST http://public.example/f HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\n\r\nabc")
    assert head.startswith(b"HTTP/1.1 200") and world.site.requests[0].endswith(b"\r\n\r\nabc")


async def _refused_upload(closes: bool, size: int) -> tuple[bytes, bytes]:
    """What a browser gets for an upload that a server answers with 413 before it has read the body."""
    done = asyncio.Event()

    async def refuse(reader, writer):
        await reader.readuntil(b"\r\n\r\n")  # and never the body
        writer.write(b"HTTP/1.1 413 Payload Too Large\r\nContent-Length: 3\r\n\r\nbig")
        await writer.drain()
        if not closes:
            await done.wait()
        writer.close()  # with the body unread, so the connection is reset

    site = await asyncio.start_server(refuse, "127.0.0.1", 0)
    proxy = guard_proxy.GuardProxy()
    proxy_port = int((await proxy.start()).rsplit(":", 1)[1])
    login = base64.b64encode(f"operon:{proxy.password}".encode()).decode()
    reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
    try:
        writer.write(f"POST http://127.0.0.1:{site.sockets[0].getsockname()[1]}/f HTTP/1.1\r\nHost: x\r\n"
                     f"Proxy-Authorization: Basic {login}\r\nContent-Length: {size}\r\n\r\n".encode() + bytes(size))
        async with asyncio.timeout(4):
            await writer.drain()  # the whole upload is taken, so nothing resets the answer
        return await _response(reader)
    finally:
        done.set()
        writer.close()
        await proxy.aclose()
        site.close()


@pytest.mark.parametrize("loop", ["asyncio", "uvloop"])
@pytest.mark.parametrize("closes", [False, True])
@pytest.mark.parametrize("size", [300_000, 2_000_000, 50_000_000])
def test_an_answer_before_the_upload_ends_reaches_the_browser(monkeypatch, loop, closes, size) -> None:
    run = asyncio.run if loop == "asyncio" else pytest.importorskip("uvloop").run
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    for _ in range(5):  # a lost answer is a race
        head, body = run(_refused_upload(closes, size))
        assert head.startswith(b"HTTP/1.1 413") and body == b"big"


async def test_a_redirect_to_a_private_address_is_refused_when_followed(world) -> None:
    world.names = {"public.example": [[PUBLIC_IP]]}
    head, _ = await _ask(world, _get("http://public.example/redirect"))
    assert head.startswith(b"HTTP/1.1 302")
    location = head.split(b"Location: ")[1].split(b"\r\n")[0].decode()
    head, _ = await _ask(world, _get(location, PAGE_LOAD))
    assert head.startswith(b"HTTP/1.1 403")
    assert await _answer_to(world, _get(location)) == b""
    assert world.dialed == [(PUBLIC_IP, 80)]


@pytest.mark.parametrize("target", ["127.0.0.1:443", "[::1]:443", "localhost:80", "intranet.example:443"])
async def test_connect_to_a_private_address_is_refused_unless_allowed(world, monkeypatch, target) -> None:
    world.names = {"intranet.example": [["192.168.0.2"]]}
    request = f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode()
    head, _ = await _ask(world, request)
    assert head.startswith(b"HTTP/1.1 403") and world.dialed == []

    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    head, _ = await _ask(world, request)
    assert head.startswith(b"HTTP/1.1 200") and len(world.dialed) == 1


@pytest.mark.parametrize("request_line", [
    "GET http://169.254.169.254/latest/ HTTP/1.1", "CONNECT metadata.google.internal:443 HTTP/1.1",
    "GET http://rebound.example/ HTTP/1.1",
])
async def test_metadata_is_refused_with_the_setting_on(world, monkeypatch, request_line) -> None:
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    world.names = {"rebound.example": [["169.254.169.254"]]}
    head, _ = await _ask(world, f"{request_line}\r\nHost: x\r\n{PAGE_LOAD}\r\n".encode())
    assert head.startswith(b"HTTP/1.1 403") and world.dialed == []
    if not request_line.startswith("CONNECT"):  # not a page load: no answer, and still nothing dialed
        assert await _answer_to(world, f"{request_line}\r\nHost: x\r\n\r\n".encode()) == b""
        assert world.dialed == []


@pytest.mark.parametrize("address", ["10.0.0.5", "169.254.169.254"])
async def test_a_pages_fetch_cannot_tell_a_private_name_from_an_unknown_one(world, caplog, address) -> None:
    world.names = {"intranet.example": [[address]]}
    fetch = "Origin: http://public.example\r\nAccept: */*\r\n"
    refused = await _answer_to(world, _get("http://intranet.example/", fetch))
    unknown = await _answer_to(world, _get("http://nosuch.example/", fetch))
    assert refused == unknown == b""
    assert world.dialed == []
    assert "guard proxy refused a request: intranet.example" in caplog.text


async def test_the_checked_address_is_dialed_so_a_second_dns_answer_changes_nothing(world) -> None:
    world.names = {"rebind.example": [[PUBLIC_IP], ["127.0.0.1"]]}
    head, _ = await _ask(world, _get("http://rebind.example/"))
    assert head.startswith(b"HTTP/1.1 200")
    assert world.lookups == ["rebind.example"] and world.dialed == [(PUBLIC_IP, 80)]
    head, _ = await _ask(world, _get("http://rebind.example/", PAGE_LOAD))
    assert head.startswith(b"HTTP/1.1 403") and len(world.dialed) == 1


async def test_an_unreachable_server_is_a_failed_load_not_a_page(world, monkeypatch) -> None:
    async def refuse(host, port, *, tls=False):
        raise ConnectionRefusedError

    world.names = {"public.example": [[PUBLIC_IP]]}
    _connect_with(monkeypatch, refuse)
    for url in ("http://public.example/", "http://unknown.example/"):
        reader, writer = await _client(world)
        writer.write(_get(url))
        async with asyncio.timeout(5):
            assert await reader.read() == b""
        writer.close()
    head, _ = await _ask(world, b"CONNECT public.example:443 HTTP/1.1\r\nHost: x\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 502")


@pytest.mark.parametrize("extra", ["", "Upgrade: websocket\r\nConnection: Upgrade\r\n"])
async def test_a_407_from_a_server_is_never_passed_on(world, extra) -> None:
    """Chromium would take it for this proxy refusing its password and drop its sign-in."""
    world.names = {"public.example": [[PUBLIC_IP]]}
    reader, writer = await _client(world)
    writer.write(_get("http://public.example/sign-in", extra))
    async with asyncio.timeout(5):
        assert await reader.read() == b""
    writer.close()
    assert len(world.site.requests) == 1


async def test_starts_at_the_same_time_share_one_listener(monkeypatch) -> None:
    real, servers = asyncio.start_server, []

    async def start_server(*args, **kwargs):
        await asyncio.sleep(0)
        servers.append(await real(*args, **kwargs))
        return servers[-1]

    monkeypatch.setattr(guard_proxy.asyncio, "start_server", start_server)
    proxy = guard_proxy.GuardProxy()
    urls = await asyncio.gather(*(proxy.start() for _ in range(3)))
    assert len(set(urls)) == 1 and len(servers) == 1
    await proxy.aclose()
    assert not servers[0].is_serving()


def test_a_proxy_starts_again_on_a_new_event_loop() -> None:
    proxy = guard_proxy.GuardProxy()

    async def use() -> None:
        url, other = await asyncio.gather(proxy.start(), proxy.start())
        assert url == other
        _, writer = await asyncio.open_connection("127.0.0.1", int(url.rsplit(":", 1)[1]))
        writer.close()

    asyncio.run(use())
    asyncio.run(use())


@pytest.mark.parametrize("request_head", [
    _get("http://public.example/"), b"CONNECT public.example:443 HTTP/1.1\r\nHost: x\r\n\r\n",
])
async def test_a_dead_first_address_does_not_hold_the_page(world, monkeypatch, request_head) -> None:
    dead = ["2606:2800:220:1::1", "2606:2800:220:1::2"]
    dropped = []
    answer = guard_proxy._open

    async def dial(host, port, *, tls=False):
        if host not in dead:
            return await answer(host, port, tls=tls)
        world.dialed.append((host, port))
        try:
            await asyncio.Event().wait()  # never answers
        finally:
            dropped.append(host)

    _connect_with(monkeypatch, dial)
    world.names = {"public.example": [[*dead, PUBLIC_IP]]}
    head, _ = await _ask(world, request_head)  # gives up after 5 s
    assert head.startswith(b"HTTP/1.1 200")
    assert [host for host, _ in world.dialed] == [*dead, PUBLIC_IP]  # in order, and only checked addresses
    assert sorted(dropped) == dead


async def test_an_address_that_refuses_hands_over_to_the_next_at_once(world, monkeypatch) -> None:
    answer = guard_proxy._open

    async def dial(host, port, *, tls=False):
        if host == "2606:2800:220:1::1":
            raise ConnectionRefusedError
        return await answer(host, port, tls=tls)

    _connect_with(monkeypatch, dial)
    monkeypatch.setattr(guard_proxy, "_NEXT_ADDRESS_S", 60)
    world.names = {"public.example": [["2606:2800:220:1::1", PUBLIC_IP]]}
    head, _ = await _ask(world, _get("http://public.example/"))
    assert head.startswith(b"HTTP/1.1 200")


def test_a_real_connection_opens_on_the_servers_own_event_loop() -> None:
    """Uvicorn runs Operon on uvloop where it is installed, and uvloop takes fewer arguments than asyncio."""
    uvloop = pytest.importorskip("uvloop")

    async def main(connect) -> bytes:
        site = Site()
        server = await asyncio.start_server(site.serve, "127.0.0.1", 0)
        try:
            reader, writer = await guard_proxy._dial(
                ["127.0.0.1"], server.sockets[0].getsockname()[1], connect)
            writer.write(b"ping")
            await writer.drain()
            async with asyncio.timeout(5):
                answer = await reader.read(9)
            writer.close()
            return answer
        finally:
            server.close()

    for connect in (guard_proxy._open, guard_proxy._open_socket):
        assert uvloop.run(main(connect)) == b"echo:ping"


async def test_an_address_that_loses_the_race_is_closed(monkeypatch) -> None:
    class Writer:
        closed = False

        def close(self) -> None:
            self.closed = True

    writers = {"first": Writer(), "second": Writer()}
    go = asyncio.Event()

    async def dial(host, port, *, tls=False):
        if host == "second":
            go.set()
        await go.wait()  # both connect in the same moment
        return None, writers[host]

    _connect_with(monkeypatch, dial)
    monkeypatch.setattr(guard_proxy, "_NEXT_ADDRESS_S", 0.01)
    _, won = await guard_proxy._dial(["first", "second"], 443, dial)
    assert [writer.closed for writer in writers.values()].count(True) == 1 and not won.closed


async def test_a_tunnel_and_a_websocket_upgrade_carry_bytes_both_ways(world) -> None:
    world.names = {"public.example": [[PUBLIC_IP]]}
    for request, status in (
        (b"CONNECT public.example:443 HTTP/1.1\r\nHost: public.example:443\r\n\r\n", b"200"),
        (_get("http://public.example/ws", "Upgrade: websocket\r\nConnection: Upgrade\r\n"), b"101"),
    ):
        reader, writer = await _client(world)
        writer.write(request)
        head, _ = await _response(reader)
        assert status in head.split(b"\r\n")[0]
        writer.write(b"ping")
        async with asyncio.timeout(5):
            assert await reader.readexactly(9) == b"echo:ping"
        writer.close()


async def test_public_requests_go_through_the_machines_proxy_after_the_check(world, monkeypatch) -> None:
    monkeypatch.setattr(guard_proxy.urllib.request, "getproxies",
                        lambda: {"http": "http://u:p@corp.example:3128", "https": "http://corp.example:3128"})
    monkeypatch.setattr(guard_proxy.urllib.request, "proxy_bypass", lambda host: False)
    world.names = {"public.example": [[PUBLIC_IP]], "intranet.example": [["10.0.0.5"]],
                   "corp.example": [["10.9.9.9"]]}  # the person's own proxy may well be private

    head, _ = await _ask(world, _get("http://public.example/x"))
    assert head.startswith(b"HTTP/1.1 200")
    assert world.site.requests[-1].startswith(b"GET http://public.example/x HTTP/1.1")
    assert b"Proxy-Authorization: Basic " in world.site.requests[-1]
    head, _ = await _ask(world, b"CONNECT only-the-proxy-knows.example:443 HTTP/1.1\r\nHost: x\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200")
    assert world.site.requests[-1].startswith(b"CONNECT only-the-proxy-knows.example:443 ")
    assert set(world.dialed) == {("10.9.9.9", 3128)}
    head, _ = await _ask(world, _get("http://intranet.example/"))
    assert head.startswith(b"HTTP/1.1 403")


@pytest.mark.parametrize("bypassed", [False, True])
async def test_a_refused_name_is_answered_as_an_unknown_one_would_be_with_a_machine_proxy(
    world, monkeypatch, bypassed
) -> None:
    """An unknown name goes to the machine's proxy, which answers; one that bypasses it gets silence."""
    monkeypatch.setattr(guard_proxy.urllib.request, "getproxies", lambda: {"http": "http://corp.example:3128"})
    monkeypatch.setattr(guard_proxy.urllib.request, "proxy_bypass", lambda host: bypassed)
    world.names = {"intranet.example": [["10.0.0.5"]]}
    answer = await _answer_to(world, _get("http://intranet.example/"))
    if bypassed:
        assert answer == b""
    else:
        assert answer.startswith(b"HTTP/1.1 403")
    assert world.dialed == []


@pytest.mark.parametrize("request_head", [
    _get("http://public.example/"), b"CONNECT public.example:443 HTTP/1.1\r\nHost: x\r\n\r\n",
])
async def test_a_dead_first_address_of_the_machines_proxy_does_not_hold_the_page(
    world, monkeypatch, request_head
) -> None:
    answer = guard_proxy._open

    async def dial(host, port, *, tls=False):
        if host != "10.9.9.1":
            return await answer(host, port, tls=tls)
        world.dialed.append((host, port))
        await asyncio.Event().wait()  # never answers

    _connect_with(monkeypatch, dial)
    monkeypatch.setattr(guard_proxy.urllib.request, "getproxies",
                        lambda: {"http": "http://corp.example:3128", "https": "http://corp.example:3128"})
    monkeypatch.setattr(guard_proxy.urllib.request, "proxy_bypass", lambda host: False)
    world.names = {"public.example": [[PUBLIC_IP]], "corp.example": [["10.9.9.1", "10.9.9.2"]]}
    head, _ = await _ask(world, request_head)  # gives up after 5 s
    assert head.startswith(b"HTTP/1.1 200")
    assert world.dialed == [("10.9.9.1", 3128), ("10.9.9.2", 3128)]


@pytest.mark.parametrize("request_head", [
    _get("http://public.example/"), b"CONNECT public.example:443 HTTP/1.1\r\nHost: x\r\n\r\n",
])
async def test_a_tls_proxys_certificate_is_checked_against_its_name(world, monkeypatch, request_head) -> None:
    real, opened = asyncio.open_connection, []

    async def open_connection(host, port, **kwargs):
        if port != 3128:
            return await real(host, port, **kwargs)
        opened.append((host, kwargs["ssl"] is not None, kwargs.get("server_hostname")))
        return await real("127.0.0.1", world.port)

    monkeypatch.undo()  # the real _open, down to asyncio.open_connection
    monkeypatch.setattr(asyncio, "open_connection", open_connection)

    async def resolve(host: str, port: int) -> list[str]:
        return {"public.example": [PUBLIC_IP], "corp.example": ["10.9.9.9"]}[host]

    monkeypatch.setattr(addresses, "resolve", resolve)
    monkeypatch.setattr(guard_proxy.urllib.request, "getproxies",
                        lambda: {"http": "https://corp.example:3128", "https": "https://corp.example:3128"})
    monkeypatch.setattr(guard_proxy.urllib.request, "proxy_bypass", lambda host: False)
    head, _ = await _ask(world, request_head)
    assert head.startswith(b"HTTP/1.1 200")
    assert opened == [("10.9.9.9", True, "corp.example")]
