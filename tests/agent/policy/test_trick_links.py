"""KAN-209: an allowlist and http_get read the site the way Chrome opens the link."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from operon.agent.policy.trust_gate import TrustGate, TrustVerdict
from operon.agent.tools.runner import ToolRunner
from operon.core.urls import is_web_url

# A backslash, which Chrome treats as a slash in an https URL.
_EVIL_AT_GOOD = "https://evil.com\\@good.com/"
_PORT_AT_EVIL = "https://example.com:443\\@evil.com/a"
_CYRILLIC_E = "https://\u0435xample.com/"
_AUML = "ex\u00e4mple.com"


def _nav(url: str) -> SimpleNamespace:
    return SimpleNamespace(text=None, url=url, target_context=None)


@pytest.mark.parametrize(
    ("url", "allow", "verdict", "matched"),
    [
        pytest.param(_EVIL_AT_GOOD, "good.com", TrustVerdict.DENY, "evil.com", id="backslash-at-is-evil"),
        pytest.param("https://good.com@evil.com/", "good.com", TrustVerdict.DENY, "evil.com", id="userinfo-is-not-the-site"),
        pytest.param("https://user:pass@example.com/a", "example.com", TrustVerdict.ALLOW, "", id="userinfo-kept-off-the-site"),
        pytest.param("https://evil%2ecom/", "evil.com", TrustVerdict.ALLOW, "", id="encoded-dot"),
        pytest.param("https://%65%78%61%6d%70%6c%65%2e%63%6f%6d/", "example.com", TrustVerdict.ALLOW, "", id="encoded-example"),
        pytest.param("https://good.com%00.evil.com/", "evil.com", TrustVerdict.DENY, "(unparseable url)", id="encoded-null"),
        pytest.param("https://good.com%2f.evil.com/", "evil.com", TrustVerdict.DENY, "(unparseable url)", id="encoded-slash"),
        pytest.param("https://good.com%2e.evil.com/", "evil.com", TrustVerdict.DENY, "(unparseable url)", id="encoded-empty-label"),
        pytest.param("https://Example.COM/Path", "example.com", TrustVerdict.ALLOW, "", id="mixed-case"),
        pytest.param("https://example.com./a", "example.com", TrustVerdict.ALLOW, "", id="one-trailing-dot"),
        pytest.param("https://example.com.evil.com./", "example.com", TrustVerdict.DENY, "example.com.evil.com", id="dotted-parent"),
        pytest.param("https://example.com../", "example.com", TrustVerdict.DENY, "(unparseable url)", id="double-trailing-dot"),
        pytest.param("https://example.com:443/x", "example.com", TrustVerdict.ALLOW, "", id="default-port"),
        pytest.param("https://example.com:444/a", "example.com", TrustVerdict.ALLOW, "", id="other-port"),
        pytest.param(_PORT_AT_EVIL, "evil.com", TrustVerdict.DENY, "example.com", id="port-then-backslash"),
        pytest.param("http://2130706433/", "127.0.0.1", TrustVerdict.ALLOW, "", id="decimal-ipv4"),
        pytest.param("http://127.1/", "127.0.0.1", TrustVerdict.ALLOW, "", id="short-ipv4"),
        pytest.param("http://0x7f.0.0.1/", "127.0.0.1", TrustVerdict.ALLOW, "", id="hex-ipv4"),
        pytest.param("http://2130706433/", "example.com", TrustVerdict.DENY, "127.0.0.1", id="decimal-ipv4-not-on-the-list"),
        pytest.param(_CYRILLIC_E, "example.com", TrustVerdict.DENY, "xn--xample-2of.com", id="cyrillic-homograph"),
        pytest.param("https://\u2603.net/", "xn--n3h.net", TrustVerdict.ALLOW, "", id="snowman-punycode"),
        pytest.param("https://\u00df.example/", "ss.example", TrustVerdict.DENY, "xn--zca.example", id="eszett-is-not-ss"),
        pytest.param(f"https://{_AUML}/", _AUML, TrustVerdict.ALLOW, "", id="unicode-allowlist-entry"),
        pytest.param("not-a-url", "example.com", TrustVerdict.DENY, "(unparseable url)", id="not-a-url"),
    ],
)
def test_allowlist_uses_the_chrome_host(url: str, allow: str, verdict: TrustVerdict, matched: str) -> None:
    result = TrustGate(enabled=True, allow_domains=(allow,)).evaluate(_nav(url))
    assert result.verdict is verdict
    assert result.matched == matched


def test_about_blank_is_not_blocked_by_an_allowlist() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    result = gate.evaluate(SimpleNamespace(text="click", url=None, target_context=None), current_url="about:blank")
    assert result.verdict is TrustVerdict.ALLOW


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.com%00.good.com/",
        "https://good.com%09.evil.com/",
        "https://example.com../",
        "https://.example.com/",
    ],
)
def test_an_unclear_site_is_not_a_web_url(url: str) -> None:
    assert is_web_url(url) is False


@pytest.mark.parametrize(
    "url",
    [
        _EVIL_AT_GOOD,
        "https://example.com./",
        "https://Example.COM/",
        "http://2130706433/",
    ],
)
def test_a_chrome_site_is_a_web_url(url: str) -> None:
    assert is_web_url(url) is True


def test_a_symbol_host_chrome_punycodes_is_a_web_url() -> None:
    assert is_web_url("https://\u2603.net/") is True
    assert is_web_url("https://\u2615.example/") is True


def test_a_symbol_beside_eszett_is_not_rewritten_to_ss() -> None:
    # ß stays xn--zca. The IDNA2003 codec would rewrite the whole name to ss.xn--n3h.example.
    url = "https://\u00df.\u2603.example/"
    denied = TrustGate(enabled=True, allow_domains=("ss.xn--n3h.example",)).evaluate(_nav(url))
    assert denied.verdict is TrustVerdict.DENY
    assert denied.matched == "xn--zca.xn--n3h.example"
    allowed = TrustGate(enabled=True, allow_domains=("xn--zca.xn--n3h.example",)).evaluate(_nav(url))
    assert allowed.verdict is TrustVerdict.ALLOW


def test_a_long_port_of_zeros_is_the_port_chrome_reads() -> None:
    # 5000 zeros then 80 is port 80. int() of the raw digit string raises; the parse must not.
    url = "http://example.com:" + ("0" * 5000) + "80/"
    assert is_web_url(url) is True
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    assert gate.evaluate(_nav(url)).verdict is TrustVerdict.ALLOW


def test_a_port_past_65535_is_not_a_web_url() -> None:
    assert is_web_url("https://example.com:65536/") is False
    assert is_web_url("http://example.com:" + "9" * 5000 + "/") is False


def test_a_huge_numeric_host_is_refused_quickly() -> None:
    import time

    started = time.process_time()
    assert is_web_url("http://" + "9" * 200_000 + "/") is False
    assert time.process_time() - started < 2.0


def test_a_hyphen_in_a_unicode_label_is_the_host_chrome_uses() -> None:
    url = "https://ab--\u00e9.example/"
    assert is_web_url(url) is True
    result = TrustGate(enabled=True, allow_domains=("xn--ab---epa.example",)).evaluate(_nav(url))
    assert result.verdict is TrustVerdict.ALLOW


def test_an_international_host_the_task_names_is_on_task() -> None:
    gate = TrustGate(enabled=True)
    action = SimpleNamespace(
        text="http_get: https://b\u00fccher.example/",
        url="https://b\u00fccher.example/",
        target_context=None,
        tool="http_get",
        action_type=SimpleNamespace(value="tool"),
    )
    result = gate.evaluate(action, intent="Read https://b\u00fccher.example/")
    assert result.verdict is TrustVerdict.ALLOW


async def test_http_get_trick_link_connects_to_the_chrome_host(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text="ok")

    real = httpx.AsyncClient
    monkeypatch.setattr(
        "operon.agent.tools.runner.httpx.AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs),
    )

    async def resolve(host: str, port: int) -> list[str]:
        assert host == "evil.com"
        return ["93.184.216.34"]

    monkeypatch.setattr("operon.agent.tools.runner._resolve", resolve)
    result = await ToolRunner(("http_get",)).run("http_get", {"url": "https://evil.com\\@good.com/a"})
    assert result.ok
    assert seen[0].headers["host"] == "evil.com"
    assert seen[0].url.host == "93.184.216.34"
    assert seen[0].url.path == "/@good.com/a"
    assert "good.com" not in seen[0].headers["host"]


async def test_http_get_keeps_the_trailing_dns_dot(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.headers["host"])
        return httpx.Response(200, text="ok")

    real = httpx.AsyncClient
    monkeypatch.setattr(
        "operon.agent.tools.runner.httpx.AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs),
    )

    async def resolve(host: str, port: int) -> list[str]:
        seen.append(host)
        return ["93.184.216.34"]

    monkeypatch.setattr("operon.agent.tools.runner._resolve", resolve)
    result = await ToolRunner(("http_get",)).run("http_get", {"url": "http://service./"})
    assert result.ok
    assert seen == ["service."]
    assert hosts == ["service."]
    gate = TrustGate(enabled=True, allow_domains=("service",))
    assert gate.evaluate(_nav("http://service./")).verdict is TrustVerdict.ALLOW


async def test_http_get_encoded_null_needs_a_valid_url_and_opens_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_client(**kwargs: object) -> None:
        raise AssertionError("a connection was opened")

    async def resolve(host: str, port: int) -> list[str]:
        raise AssertionError(f"resolved {host}")

    monkeypatch.setattr("operon.agent.tools.runner.httpx.AsyncClient", no_client)
    monkeypatch.setattr("operon.agent.tools.runner._resolve", resolve)
    result = await ToolRunner(("http_get",)).run("http_get", {"url": "https://evil.com%00.good.com/"})
    assert not result.ok
    assert "valid URL" in result.output
    assert "resolve" not in result.output
