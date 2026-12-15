"""KAN-286: the live-server fixtures fail, not skip, when CI says the API must be up. Offline: nothing listens."""

from __future__ import annotations

import socket

import pytest
import requests

from tests.integration.server_check import REQUIRE_SERVER_ENV, ensure_server


@pytest.fixture
def dead_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"  # the port is free again: nothing listens


def test_a_down_server_fails_when_the_switch_is_set(dead_url, monkeypatch):
    monkeypatch.setenv(REQUIRE_SERVER_ENV, "true")
    with pytest.raises(pytest.fail.Exception, match="not reachable"):
        ensure_server(dead_url, lambda: requests.get(f"{dead_url}/health", timeout=2))


def test_a_down_server_skips_without_the_switch(dead_url, monkeypatch):
    monkeypatch.delenv(REQUIRE_SERVER_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match="not reachable"):
        ensure_server(dead_url, lambda: requests.get(f"{dead_url}/health", timeout=2))


@pytest.mark.parametrize("value", ["false", "0", "off", ""])
def test_a_false_switch_still_skips(dead_url, monkeypatch, value):
    monkeypatch.setenv(REQUIRE_SERVER_ENV, value)
    with pytest.raises(pytest.skip.Exception):
        ensure_server(dead_url, lambda: requests.get(f"{dead_url}/health", timeout=2))


def test_a_bad_status_fails_when_the_switch_is_set(monkeypatch):
    monkeypatch.setenv(REQUIRE_SERVER_ENV, "true")
    bad = requests.Response()
    bad.status_code = 503
    with pytest.raises(pytest.fail.Exception, match="status=503"):
        ensure_server("http://x", lambda: bad)
