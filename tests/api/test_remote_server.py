"""KAN-557 (RFC 0005): when the phone's port is opened."""

from __future__ import annotations

import logging
import signal
import socket

import httpx
import pytest

from operon.api import server as main_server
from operon.api.remote import server as remote_server
from operon.core.settings import get_settings
from tests.fixtures.remote import LOGIN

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
