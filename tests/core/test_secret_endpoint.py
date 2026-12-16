"""KAN-341: a secret goes only where the HTTP client really connects (WHATWG and HTTPX agree)."""

from __future__ import annotations

import pytest

from operon.core.urls import transport_host
from operon.core.vault import secret_endpoint_ok

TRICK = "http://localhost\\@evil.example/"


def test_a_url_the_two_parsers_read_differently_is_refused() -> None:
    assert transport_host(TRICK) is None
    assert secret_endpoint_ok(TRICK) is False
    assert secret_endpoint_ok(TRICK, trusted_host="evil.example") is False


@pytest.mark.parametrize(
    "url",
    ["http://localhost:5000", "http://127.0.0.1:5000/x", "http://[::1]:5000/", "https://localhost/"],
)
def test_loopback_is_allowed(url: str) -> None:
    assert secret_endpoint_ok(url) is True


def test_the_trusted_host_is_allowed_and_others_are_not() -> None:
    assert secret_endpoint_ok("http://203.0.113.9:5000", trusted_host="203.0.113.9") is True
    assert secret_endpoint_ok("http://203.0.113.10:5000", trusted_host="203.0.113.9") is False


@pytest.mark.parametrize("url", ["http://10.0.0.5/", "http://192.168.1.2/", "http://example.com/", "", "file:///x"])
def test_private_public_and_odd_addresses_are_refused(url: str) -> None:
    assert secret_endpoint_ok(url) is False


@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("http://localhost:80/", "localhost"),
        ("https://example.com:443/x", "example.com"),
        ("http://localhost:5000", "localhost"),
        ("http://[::1]:5000/", "::1"),
    ],
)
def test_the_same_port_in_both_parsers_is_accepted(url: str, host: str) -> None:
    assert transport_host(url) == host


def test_a_port_the_two_parsers_read_differently_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same host and scheme, a different port: the secret would go to another service."""
    import httpx

    real = httpx.URL

    def other_port(url: str) -> httpx.URL:
        return real(url).copy_with(port=9999)

    monkeypatch.setattr("operon.core.urls.httpx.URL", other_port)
    assert transport_host("http://localhost:5000/") is None
    assert transport_host("https://localhost/") is None
