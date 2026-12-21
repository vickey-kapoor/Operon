"""KAN-80 part 3: the Windows 365 Cloud PC provider (offline: a fake Graph transport, no network)."""

from __future__ import annotations

import logging

import httpx
import pytest

from operon.environments import get_provider, provider_names
from operon.environments import windows365 as w365
from operon.environments.cli import list_environments
from operon.environments.remote import (
    GuestUnavailableError,
    RemoteDesktopExecutor,
    wait_for_guest,
)
from operon.environments.windows365 import GraphCloudPc, GraphError, Windows365Provider

GRAPH_TOKEN = "graph-token-value-123"
GUEST_TOKEN = "guest-token-value-456"
PC = "11111111-2222-3333-4444-555555555555"
URL = "http://127.0.0.1:18765"


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for name in ("W365_GRAPH_TOKEN", "W365_GUEST_TOKEN", "OPERON_W365_CLOUD_PC_ID", "OPERON_W365_GUEST_URL",
                 "OPERON_W365_POWER", "OPERON_W365_START_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def configure(monkeypatch, *, power=False, url=URL, graph=GRAPH_TOKEN, guest=GUEST_TOKEN, pc=PC):
    for name, value in (("W365_GRAPH_TOKEN", graph), ("W365_GUEST_TOKEN", guest), ("OPERON_W365_CLOUD_PC_ID", pc),
                        ("OPERON_W365_GUEST_URL", url)):
        if value:
            monkeypatch.setenv(name, value)
    if power:
        monkeypatch.setenv("OPERON_W365_POWER", "true")


class FakeGraph:
    """Records each request the transport sees; answers by (method, path suffix)."""

    def __init__(self, *, status=200, off_status=None):
        self.requests: list[httpx.Request] = []
        self.status, self.off_status = status, off_status

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status = self.off_status if self.off_status and request.url.path.endswith("powerOff") else self.status
        if status >= 300:
            return httpx.Response(status, json={"error": {"code": "Forbidden", "message": f"nope {GRAPH_TOKEN}"}})
        return httpx.Response(status, json={"id": PC, "status": "provisioned"} if request.method == "GET" else None)


def provider(monkeypatch, fake, *, waits=None, **cfg):
    configure(monkeypatch, **cfg)
    graph = GraphCloudPc(GRAPH_TOKEN, transport=httpx.MockTransport(fake))
    calls = waits if waits is not None else []
    return Windows365Provider(graph=graph, wait=lambda *a, **k: calls.append((a, k)), start_timeout_s=5)


def test_no_tokens_fails_with_clear_message():
    result = get_provider("windows365").check()
    assert not result.ok
    text = " ".join(result.problems)
    assert "operon keys set W365_GRAPH_TOKEN" in text
    assert "operon keys set W365_GUEST_TOKEN" in text
    assert "OPERON_W365_CLOUD_PC_ID" in text
    assert "OPERON_W365_GUEST_URL" in text


def test_check_passes_when_everything_is_set_and_makes_no_request(env):
    configure(env)
    p = get_provider("windows365")
    assert p.check().ok


@pytest.mark.parametrize("url", [
    "http://10.0.0.5:8765", "http://203.0.113.9:8765", "https://127.0.0.1:8765", "http://127.0.0.1",
    "http://127.0.0.1:8765/x", "http://user:pw@127.0.0.1:8765", "http://evil.com:8765",
    "http://127.0.0.1.evil.com:8765", "http://127.0.0.1:8765?a=b",
])
def test_a_non_loopback_guest_url_is_refused(env, url):
    configure(env, url=url)
    result = get_provider("windows365").check()
    assert not result.ok
    assert "OPERON_W365_GUEST_URL" in " ".join(result.problems)
    with pytest.raises(RuntimeError):
        get_provider("windows365").start()


@pytest.mark.parametrize("url", ["http://127.0.0.1:8765", "http://localhost:8765", "http://[::1]:8765"])
def test_loopback_urls_are_accepted(env, url):
    configure(env, url=url)
    assert get_provider("windows365").check().ok


def test_start_reads_the_cloud_pc_then_waits_for_the_guest_over_loopback(env):
    fake = FakeGraph()
    waits: list = []
    p = provider(env, fake, waits=waits)
    p.start()
    assert [(r.method, r.url.path) for r in fake.requests] == [
        ("GET", f"/beta/deviceManagement/virtualEndpoint/cloudPCs/{PC}")]
    (args, kwargs), = waits
    assert args == (URL, GUEST_TOKEN) and kwargs == {"timeout_s": 5}
    executor = p.build_executor()
    assert isinstance(executor, RemoteDesktopExecutor)
    assert executor.base_url == URL
    assert executor._local_endpoint()  # secrets may be sent: it is loopback, no trusted host needed


def test_power_on_and_off_requests_are_built_exactly(env):
    fake = FakeGraph(status=202)
    p = provider(env, fake, power=True)
    p.start()
    p.stop()
    base = f"/beta/deviceManagement/virtualEndpoint/cloudPCs/{PC}"
    assert [(r.method, r.url.path) for r in fake.requests] == [
        ("GET", base), ("POST", base + "/powerOn"), ("POST", base + "/powerOff")]
    for request in fake.requests:
        assert request.url.host == "graph.microsoft.com" and request.url.scheme == "https"
        assert request.headers["Authorization"] == f"Bearer {GRAPH_TOKEN}"
        assert GRAPH_TOKEN not in str(request.url) and not request.content


def test_power_off_is_not_called_when_power_control_is_off(env):
    fake = FakeGraph()
    p = provider(env, fake)
    p.start()
    p.stop()
    assert [r.method for r in fake.requests] == ["GET"]


def test_stop_is_idempotent_and_safe_before_start(env):
    fake = FakeGraph(status=202)
    p = provider(env, fake, power=True)
    p.stop()
    assert fake.requests == []
    p.start()
    p.stop()
    p.stop()
    assert [r.url.path.rsplit("/", 1)[-1] for r in fake.requests].count("powerOff") == 1


def test_a_failed_power_off_is_reported_loudly_and_retried_by_the_next_stop(env, capsys, caplog):
    fake = FakeGraph(status=202, off_status=500)
    p = provider(env, fake, power=True)
    p.start()
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="could NOT power off"):
        p.stop()
    assert "may still be running" in capsys.readouterr().err
    assert GRAPH_TOKEN not in caplog.text
    assert p._started and p._powered_on  # still owed: the flags clear only once the power-off worked
    with pytest.raises(RuntimeError, match="could NOT power off"):
        p.stop()  # a real retry, not a silent no-op
    fake.off_status = None
    p.stop()
    assert not p._started and not p._powered_on
    assert [r.url.path.rsplit("/", 1)[-1] for r in fake.requests].count("powerOff") == 3
    p.stop()  # now it is clean: nothing more is sent
    assert [r.url.path.rsplit("/", 1)[-1] for r in fake.requests].count("powerOff") == 3


def test_a_guest_that_never_answers_stops_the_machine_and_fails(env):
    fake = FakeGraph(status=202)

    def never(*args, **kwargs):
        raise GuestUnavailableError("did not start")

    configure(env, power=True)
    graph = GraphCloudPc(GRAPH_TOKEN, transport=httpx.MockTransport(fake))
    p = Windows365Provider(graph=graph, wait=never, start_timeout_s=1)
    with pytest.raises(RuntimeError, match="did not start"):
        p.start()
    assert fake.requests[-1].url.path.endswith("powerOff")
    with pytest.raises(RuntimeError):
        p.build_executor()


def test_the_guest_wait_is_bounded(env):
    def refuse(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(GuestUnavailableError):
        wait_for_guest(URL, GUEST_TOKEN, timeout_s=0.01, interval_s=0.01, transport=httpx.MockTransport(refuse))


def test_the_default_wait_gets_the_configured_timeout(env, monkeypatch):
    env.setenv("OPERON_W365_START_TIMEOUT", "7")
    configure(env)
    seen = {}
    monkeypatch.setattr("operon.environments.remote.wait_for_guest",
                        lambda url, token, *, timeout_s: seen.update(url=url, timeout=timeout_s))
    p = Windows365Provider(graph=GraphCloudPc(GRAPH_TOKEN, transport=httpx.MockTransport(FakeGraph())))
    p.start()
    assert seen == {"url": URL, "timeout": 7.0}


def test_a_failed_graph_call_never_shows_the_token(env, caplog):
    fake = FakeGraph(status=403)
    p = provider(env, fake)
    with caplog.at_level(logging.DEBUG), pytest.raises(RuntimeError) as err:
        p.start()
    assert GRAPH_TOKEN not in str(err.value) and GRAPH_TOKEN not in caplog.text
    assert "HTTP 403" in str(err.value) and "Forbidden" in str(err.value)


def test_a_transport_error_is_a_graph_error_without_the_token():
    def boom(request):
        raise httpx.ConnectError(f"cannot reach {GRAPH_TOKEN}")

    graph = GraphCloudPc(GRAPH_TOKEN, transport=httpx.MockTransport(boom))
    with pytest.raises(GraphError) as err:
        graph.get(PC)
    assert GRAPH_TOKEN not in str(err.value)


def test_a_redirect_is_not_followed_and_fails():
    seen = []

    def redirect(request):
        seen.append(request.url.host)
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"})

    graph = GraphCloudPc(GRAPH_TOKEN, transport=httpx.MockTransport(redirect))
    with pytest.raises(GraphError, match="HTTP 302"):
        graph.get(PC)
    assert seen == ["graph.microsoft.com"]


def test_the_cloud_pc_id_cannot_change_the_request_path():
    fake = FakeGraph()
    GraphCloudPc(GRAPH_TOKEN, transport=httpx.MockTransport(fake)).get("a/../../me")
    assert fake.requests[0].url.raw_path.decode().endswith("/cloudPCs/a%2F..%2F..%2Fme")


def test_tokens_are_secret_settings_stored_in_the_credential_store(env):
    from operon.core import keystore
    from operon.core.settings import SECRET_VARIABLES, Settings

    for name in ("W365_GRAPH_TOKEN", "W365_GUEST_TOKEN"):
        assert name in keystore.known_names() and name in SECRET_VARIABLES
    effective = Settings.from_env({"W365_GRAPH_TOKEN": GRAPH_TOKEN, "W365_GUEST_TOKEN": GUEST_TOKEN}).effective()
    assert effective["W365_GRAPH_TOKEN"] == "<set>" and effective["W365_GUEST_TOKEN"] == "<set>"


def test_registered_and_listed_as_experimental(env, capsys, monkeypatch):
    assert "windows365" in provider_names()
    provider_ = get_provider("windows365")
    assert provider_.experimental and provider_.platform() == "windows" and not provider_.runs_on_host
    monkeypatch.setattr("operon.environments.cli.provider_names", lambda: [name for name in provider_names() if name in ("live", "windows365")])
    assert list_environments() == 0
    out = capsys.readouterr().out
    assert "windows365" in out and "(experimental)" in out


def test_other_providers_are_not_marked_experimental():
    assert not get_provider("linux-container").experimental
    assert w365.GRAPH_BASE_URL.startswith("https://graph.microsoft.com/")


class _Boom(FakeGraph):
    """Power-on reaches Graph, then the call dies the way ``raises`` says."""

    def __init__(self, raises):
        super().__init__(status=202)
        self.raises = raises

    def __call__(self, request):
        if request.url.path.endswith("powerOn"):
            self.requests.append(request)
            raise self.raises
        return super().__call__(request)


@pytest.mark.parametrize("raises", [httpx.ReadTimeout("timed out"), KeyboardInterrupt()])
def test_a_power_on_that_dies_still_tries_power_off(env, capsys, raises):
    fake = _Boom(raises)
    p = provider(env, fake, power=True)
    with pytest.raises((RuntimeError, KeyboardInterrupt)):
        p.start()
    assert [r.url.path.rsplit("/", 1)[-1] for r in fake.requests] == [PC, "powerOn", "powerOff"]
    p.stop()  # already attempted: no second power-off
    assert [r.url.path.rsplit("/", 1)[-1] for r in fake.requests].count("powerOff") == 1


def test_a_failed_power_off_after_a_dead_power_on_warns_about_billing(env, capsys):
    fake = _Boom(httpx.ReadTimeout("timed out"))
    fake.off_status = 500
    p = provider(env, fake, power=True)
    with pytest.raises(RuntimeError):
        p.start()
    assert "may still be running and billing" in capsys.readouterr().err


def test_a_later_stop_after_a_failed_start_tries_power_off(env):
    fake = _Boom(KeyboardInterrupt())
    p = provider(env, fake, power=True)
    # the in-start cleanup itself is cut short, so only a later stop() can power off
    real_stop, calls = p.stop, []
    env.setattr(p, "stop", lambda: calls.append("in-start"))
    with pytest.raises(KeyboardInterrupt):
        p.start()
    assert calls == ["in-start"] and not fake.requests[-1].url.path.endswith("powerOff")
    real_stop()
    assert fake.requests[-1].url.path.endswith("powerOff")


def _failed_start_and_failed_power_off(env):
    """Guest startup fails, then the cleanup power-off hits a transient Graph error."""
    fake = FakeGraph(status=202, off_status=500)

    def never(*args, **kwargs):
        raise GuestUnavailableError("did not start")

    configure(env, power=True)
    graph = GraphCloudPc(GRAPH_TOKEN, transport=httpx.MockTransport(fake))
    p = Windows365Provider(graph=graph, wait=never, start_timeout_s=1)
    with pytest.raises(RuntimeError, match="did not start"):
        p.start()
    return p, fake


def _power_offs(fake):
    return [r.url.path.rsplit("/", 1)[-1] for r in fake.requests].count("powerOff")


def test_a_failed_start_with_a_failed_power_off_keeps_the_machine_marked_powered(env):
    p, fake = _failed_start_and_failed_power_off(env)
    assert p._started and p._powered_on and _power_offs(fake) == 1
    with pytest.raises(RuntimeError):
        p.build_executor()  # a failed start never hands out an executor


def test_a_later_stop_retries_the_power_off_and_clears_the_flags_once_it_works(env):
    p, fake = _failed_start_and_failed_power_off(env)
    fake.off_status = None
    p.stop()
    assert _power_offs(fake) == 2 and not p._started and not p._powered_on


def test_a_start_after_a_failed_cleanup_retries_the_power_off_first(env):
    p, fake = _failed_start_and_failed_power_off(env)
    with pytest.raises(RuntimeError, match="could NOT power off"):
        p.start()
    assert _power_offs(fake) == 2


class _AlreadyOn(FakeGraph):
    def __call__(self, request):
        if request.method == "GET":
            self.requests.append(request)
            return httpx.Response(200, json={"id": PC, "status": "provisioned", "powerState": "running"})
        return super().__call__(request)


def test_a_cloud_pc_that_was_already_on_is_not_powered_on_or_off(env):
    fake = _AlreadyOn(status=202)
    p = provider(env, fake, power=True)
    p.start()
    p.stop()
    assert [r.method for r in fake.requests] == ["GET"]  # no powerOn, no powerOff


def test_a_cloud_pc_reported_off_is_still_powered_on_and_off(env):
    fake = FakeGraph(status=202)
    p = provider(env, fake, power=True)
    p.start()
    p.stop()
    assert [r.url.path.rsplit("/", 1)[-1] for r in fake.requests][-2:] == ["powerOn", "powerOff"]
