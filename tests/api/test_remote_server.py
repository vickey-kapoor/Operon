"""KAN-557 (RFC 0005): when the phone's port is opened."""

from __future__ import annotations

import asyncio
import logging
import signal
import socket
import sys

import httpx
import pytest
import uvicorn

from operon import cli
from operon.api import server as main_server
from operon.api.remote import server as remote_server
from operon.core.settings import get_settings
from tests.fixtures.remote import LOGIN
from tests.test_app_window import FakeWebview

API_VALUE = "a-main-port-value"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _listening(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


@pytest.fixture
def port(monkeypatch: pytest.MonkeyPatch, tmp_path) -> int:
    value = _free_port()
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setenv("OPERON_REMOTE", "on")
    monkeypatch.setenv("OPERON_REMOTE_PORT", str(value))
    monkeypatch.setenv("OPERON_REMOTE_USER", LOGIN)
    monkeypatch.setenv("API_KEYS", API_VALUE)
    return value


async def test_off_by_default(monkeypatch, port) -> None:
    monkeypatch.delenv("OPERON_REMOTE")
    assert get_settings().remote is False and get_settings().remote_user == LOGIN
    assert await remote_server.start_remote_server(get_settings()) is None
    assert not _listening(port)


def test_the_default_port(monkeypatch) -> None:
    monkeypatch.delenv("OPERON_REMOTE_PORT", raising=False)
    assert get_settings().remote_port == 8081


@pytest.mark.parametrize(
    "env, said",
    [
        ({"OPERON_REMOTE_USER": ""}, "OPERON_REMOTE_USER"),
        ({"OPERON_TRUST_GATE": "off"}, "OPERON_TRUST_GATE"),
        ({"OPERON_MAX_TASK_USD": "0"}, "OPERON_MAX_TASK_USD"),
        ({"OPERON_BROWSER_MODEL": "gemini-9-unpriced"}, "no price for the model"),
        ({"API_KEYS": "", "OPERON_ALLOW_UNAUTHENTICATED": "true"}, "OPERON_ALLOW_UNAUTHENTICATED"),
    ],
)
async def test_no_port_when_a_guarantee_would_not_hold(monkeypatch, port, caplog, env, said) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with caplog.at_level(logging.ERROR):
        assert await remote_server.start_remote_server(get_settings()) is None
    assert said in caplog.text and not _listening(port)


async def test_it_serves_on_loopback_and_stops_cleanly(port) -> None:
    before = signal.getsignal(signal.SIGINT)
    server = await remote_server.start_remote_server(get_settings())
    try:
        assert server is not None
        async with httpx.AsyncClient(trust_env=False) as c:
            page = await c.get(f"http://127.0.0.1:{port}/", headers={"Tailscale-User-Login": LOGIN})
        assert page.status_code == 200
        assert signal.getsignal(signal.SIGINT) is before
    finally:
        await server.stop()
    assert not _listening(port)


async def test_a_busy_port_logs_and_goes_on(port, caplog) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", port))
        taken.listen()
        with caplog.at_level(logging.ERROR):
            assert await remote_server.start_remote_server(get_settings()) is None
    assert "not opened" in caplog.text


async def test_the_main_apps_lifespan_opens_and_closes_it(port) -> None:
    async with main_server._lifespan(main_server.app):
        assert _listening(port)
    assert not _listening(port)


def test_operon_serve_on_the_phone_port_keeps_the_main_api(monkeypatch, port, caplog) -> None:
    bindable: list[bool] = []

    def run(*_args, **kwargs) -> None:
        async def start() -> None:
            async with main_server._lifespan(main_server.app):
                with socket.socket() as main_socket:  # what uvicorn does next
                    main_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    main_socket.bind(("127.0.0.1", kwargs["port"]))
                    main_socket.listen()
                bindable.append(True)

        asyncio.run(start())

    monkeypatch.setattr(uvicorn, "run", run)
    with caplog.at_level(logging.ERROR):
        assert cli.main(["serve", "--port", str(port)]) == 0
    assert bindable == [True]
    assert "main API's port" in caplog.text


def test_the_app_window_on_the_phone_port_still_opens(monkeypatch, port, caplog) -> None:
    seen: list[int] = []

    def while_open(_fake) -> None:
        seen.append(httpx.get(f"http://127.0.0.1:{port}/health", timeout=5, trust_env=False).status_code)

    monkeypatch.setitem(sys.modules, "webview", FakeWebview(while_open))
    with caplog.at_level(logging.ERROR):
        assert cli.main(["app", "--port", str(port)]) == 0
    assert seen == [200]
    assert "main API's port" in caplog.text


async def test_a_server_that_ends_before_starting_is_not_reported_as_listening(monkeypatch, port, caplog) -> None:
    async def fails(*_args, **_kwargs) -> None:
        raise RuntimeError("no start")

    monkeypatch.setattr(uvicorn.Server, "serve", fails)
    with caplog.at_level(logging.INFO):
        assert await remote_server.start_remote_server(get_settings()) is None
    assert "listening for a paired phone" not in caplog.text and "not opened" in caplog.text
    assert not _listening(port)
