"""KAN-607: whether a started guest machine still answers, offline."""

from __future__ import annotations

import httpx
import pytest

from operon.environments import remote
from operon.environments.base import GuestProvider
from operon.environments.live import LiveDesktopProvider
from tests.environments.test_azure_vm import Fake, FakeProc, make


class Guest(GuestProvider):
    def platform(self) -> str:
        return "linux"


def _probe(replies: list[int | Exception]) -> tuple[bool, list[httpx.Request], list[float]]:
    seen: list[httpx.Request] = []
    pauses: list[float] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        reply = replies[len(seen) - 1]
        if isinstance(reply, int):
            return httpx.Response(reply, json={})
        raise reply

    alive = remote.probe_guest("http://127.0.0.1:9", "tok", transport=httpx.MockTransport(handle), sleep=pauses.append)
    return alive, seen, pauses


def test_the_probe_asks_health_with_the_token_and_stops_at_the_first_answer():
    alive, seen, pauses = _probe([200])
    assert alive and len(seen) == 1 and pauses == []
    assert seen[0].url.path == "/health" and seen[0].headers["Authorization"] == "Bearer tok"
    assert seen[0].extensions["timeout"]["read"] == 10.0


def test_a_busy_guest_that_answers_on_the_third_try_is_alive():
    alive, seen, pauses = _probe([httpx.ReadTimeout("busy"), 500, 200])
    assert alive and len(seen) == 3 and len(pauses) == 2


def test_a_guest_is_dead_only_after_three_failed_tries():
    alive, seen, pauses = _probe([httpx.ConnectError("gone"), httpx.ReadTimeout("gone"), 401])
    assert not alive and len(seen) == 3 and len(pauses) == 2


def test_alive_probes_only_a_started_guest(monkeypatch):
    asked: list[tuple[str, str]] = []
    monkeypatch.setattr(remote, "probe_guest", lambda url, token: asked.append((url, token)) or False)
    guest = Guest()
    assert guest.alive() and asked == []
    guest._endpoint, guest._token = "http://127.0.0.1:9", "tok"
    assert not guest.alive()
    assert asked == [("http://127.0.0.1:9", "tok")]
    assert LiveDesktopProvider().alive()


@pytest.mark.parametrize("exit_code", [None, 255])
def test_azure_vm_with_an_exited_tunnel_is_dead_without_a_probe(monkeypatch, exit_code):
    asked: list[str] = []
    monkeypatch.setattr(remote, "probe_guest", lambda url, token: asked.append(url) or True)
    provider = make(Fake())
    provider._endpoint, provider._token = "http://127.0.0.1:9", "tok"
    tunnel = FakeProc(["ssh"])
    tunnel.returncode = exit_code
    provider._tunnel = tunnel
    assert provider.alive() is (exit_code is None)
    assert asked == (["http://127.0.0.1:9"] if exit_code is None else [])
