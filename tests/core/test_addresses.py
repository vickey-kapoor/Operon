"""Which addresses Operon's browser may open (KAN-356). No network: name resolution is patched."""

from __future__ import annotations

import asyncio
import ipaddress
from types import SimpleNamespace

import pytest

from evals.bench_runner import benchmark_env
from operon.agent.loop import StartUrlBlockedError
from operon.agent.tools.runner import ToolRunner
from operon.core import addresses
from operon.core.addresses import (
    METADATA,
    PRIVATE,
    PUBLIC,
    browser_url_refusal,
    classify_address,
)
from operon.executor.browser_native import NativeBrowserExecutor
from operon.models.common import RunTaskRequest
from operon.models.policy import ActionType, AgentAction
from tests.agent.test_trust_gate_resume import _loop

_NAMES = {"public.example": ["93.184.216.34"], "intranet.example": ["10.1.2.3"],
          "mixed.example": ["93.184.216.34", "127.0.0.1"], "rebound.example": ["169.254.169.254"]}


@pytest.fixture(autouse=True)
def _dns(monkeypatch):
    async def resolve(host: str, port: int) -> list[str]:
        if host.rstrip(".") not in _NAMES:
            raise OSError("no such name")
        return _NAMES[host.rstrip(".")]

    monkeypatch.setattr(addresses, "resolve", resolve)
    monkeypatch.delenv("OPERON_BROWSER_ALLOW_PRIVATE", raising=False)


@pytest.mark.parametrize(("address", "kind"), [
    ("169.254.169.254", METADATA), ("169.254.170.2", METADATA), ("fe80::1", METADATA),
    ("168.63.129.16", METADATA), ("100.100.100.200", METADATA), ("192.0.0.192", METADATA),
    ("fd00:ec2::254", METADATA), ("::ffff:169.254.169.254", METADATA), ("64:ff9b::a9fe:a9fe", METADATA),
    ("::a9fe:a9fe", METADATA), ("::ffff:0:a9fe:a9fe", METADATA), ("2002:a9fe:a9fe::1", METADATA),
    ("127.0.0.1", PRIVATE), ("10.0.0.1", PRIVATE), ("172.16.0.1", PRIVATE), ("192.168.1.1", PRIVATE),
    ("0.0.0.0", PRIVATE), ("::", PRIVATE), ("::1", PRIVATE), ("100.64.0.1", PRIVATE), ("224.0.0.1", PRIVATE),
    ("fc00::1", PRIVATE), ("fec0::1", PRIVATE), ("::ffff:127.0.0.1", PRIVATE), ("64:ff9b::7f00:1", PRIVATE),
    ("93.184.216.34", PUBLIC), ("2606:4700::1111", PUBLIC), ("64:ff9b::5db8:d822", PUBLIC),
])
def test_addresses_are_classified(address: str, kind: str) -> None:
    assert classify_address(ipaddress.ip_address(address)) == kind


@pytest.mark.parametrize("address", [
    "64:ff9b:1::a9fe:a9fe",  # the last 32 bits
    "64:ff9b:1:a9fe:a9:fe00::",  # a /48 prefix
    "64:ff9b:1:a9:fe:a9fe::",  # /56
    "64:ff9b:1:0:a9:fea9:fe00:0",  # /64
    "64:ff9b:1:ffff::6464:64c8",  # 100.100.100.200
    "2001:0:a9fe:a9fe::f7f7:f7f7",  # Teredo server 169.254.169.254
    "2001:0:5db8:d822::5601:5601",  # Teredo client 169.254.169.254
])
async def test_metadata_carried_by_teredo_or_local_nat64_is_refused_with_the_setting_on(address, monkeypatch) -> None:
    assert classify_address(ipaddress.ip_address(address)) == METADATA
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    refusal = await browser_url_refusal(f"http://[{address}]/")
    assert refusal and "cloud-metadata" in refusal


@pytest.mark.parametrize("address", [
    "64:ff9b:1::5db8:d822", "64:ff9b:1::7f00:1", "2001:0:5db8:d822::a247:27dd",
])
def test_other_teredo_and_local_nat64_addresses_stay_private(address: str) -> None:
    assert classify_address(ipaddress.ip_address(address)) == PRIVATE


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8000/", "http://2130706433/", "http://0x7f000001/", "http://0177.0.0.1/", "http://127.1/",
    "http://localhost./", "http://app.localhost/", "http://[::1]/", "http://intranet.example/",
    "http://mixed.example/",
])
async def test_local_and_private_urls_are_refused_until_the_setting_allows_them(url, monkeypatch) -> None:
    refusal = await browser_url_refusal(url)
    assert refusal and "OPERON_BROWSER_ALLOW_PRIVATE" in refusal

    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    _NAMES.setdefault("localhost", ["127.0.0.1"])
    assert await browser_url_refusal(url) is None


@pytest.mark.parametrize("url", [
    "http://169.254.169.254/latest/meta-data/", "http://2852039166/", "http://metadata.google.internal/",
    "http://Metadata./", "http://rebound.example/", "http://[fd00:ec2::254]/", "https://168.63.129.16/",
])
async def test_cloud_metadata_is_refused_even_with_the_setting_on(url, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    refusal = await browser_url_refusal(url)
    assert refusal and "cloud-metadata" in refusal


@pytest.mark.parametrize("url", ["https://public.example/", "http://unknown.example/"])
async def test_public_and_unresolved_urls_are_not_refused_here(url) -> None:
    assert await browser_url_refusal(url) is None


async def test_a_lookup_that_hangs_does_not_hold_the_url_check(monkeypatch) -> None:
    async def never(host: str, port: int) -> list[str]:
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(addresses, "resolve", never)
    monkeypatch.setattr(addresses, "LOOKUP_LIMIT_S", 0.05, raising=False)
    async with asyncio.timeout(5):
        assert await browser_url_refusal("http://slow.example/") is None  # as a name that does not resolve


async def test_the_guard_proxys_own_lookup_is_not_cut_short(monkeypatch) -> None:
    """A name that fails to resolve goes to the machine's proxy, so giving up sooner there would loosen the check."""

    async def slow(host: str, port: int) -> list[str]:
        await asyncio.sleep(0.2)
        return ["10.0.0.5"]

    monkeypatch.setattr(addresses, "resolve", slow)
    monkeypatch.setattr(addresses, "LOOKUP_LIMIT_S", 0.01, raising=False)
    with pytest.raises(addresses.AddressRefused):
        await addresses.checked_addresses("slow.example", 80)


def test_browser_benchmarks_ask_for_their_local_sites() -> None:
    """The default refuses 127.0.0.1, where the browser benchmarks and dry runs serve their sites."""
    env = benchmark_env("browser", extra={}, runs_root=None, model="", gemini_model="", done_check=False)
    assert env["OPERON_BROWSER_ALLOW_PRIVATE"] == "true"


async def test_http_get_refuses_the_metadata_address_that_looks_public() -> None:
    runner = ToolRunner(("http_get",))
    for url in ("http://168.63.129.16/", "http://metadata.google.internal/"):
        output = await runner.run("http_get", {"url": url})
        assert not output.ok and "refused" in output.output


async def test_navigate_to_a_private_address_fails_with_a_message_and_opens_nothing(tmp_path) -> None:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path)
    opened: list[str] = []

    async def current_page(**_):
        return SimpleNamespace(goto=opened.append)

    executor._current_page = current_page
    executor._capture_after = lambda: None

    result = await executor.execute(AgentAction(action_type=ActionType.NAVIGATE, url="http://127.0.0.1:9/"))

    assert not result.success and "OPERON_BROWSER_ALLOW_PRIVATE" in result.detail
    assert opened == []


async def test_session_reset_does_not_open_a_private_start_url(tmp_path, monkeypatch) -> None:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path)
    calls: list[str] = []

    async def goto(url, **_):
        calls.append(url)

    async def reload(**_):
        calls.append("reload")

    async def current_page(**_):
        return SimpleNamespace(goto=goto, reload=reload, url="https://public.example/")

    executor._current_page = current_page
    await executor.session_reset("http://127.0.0.1:9/")

    assert calls == ["reload"]
    assert "OPERON_BROWSER_ALLOW_PRIVATE" in executor.last_reset_actions[0]


async def test_a_private_start_url_is_refused_before_the_run_exists(monkeypatch) -> None:
    loop, execute, _ = _loop(monkeypatch, [])
    loop.run_store.create_run = lambda **_: pytest.fail("run must not be created")

    with pytest.raises(StartUrlBlockedError, match="OPERON_BROWSER_ALLOW_PRIVATE"):
        await loop.start_run(RunTaskRequest(intent="Look around", start_url="http://intranet.example/"))

    execute.assert_not_called()
