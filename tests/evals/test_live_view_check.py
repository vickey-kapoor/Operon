"""The live view check's bookkeeping (evals/live_view_check.py), offline."""

from __future__ import annotations

import httpx
import pytest

from evals import live_view_check


def test_only_binary_frames_count_and_takeover_frames_are_counted_apart() -> None:
    watch = live_view_check.Watch()
    watch.on_frame(b"\xff\xd8jpeg")
    watch.on_frame('{"type": "run_started"}')  # an event, not a frame
    watch.in_takeover = True
    watch.on_frame(bytearray(b"\xff\xd8jpeg"))

    assert watch.frames == 2
    assert watch.frames_in_takeover == 1


def test_main_needs_a_key(monkeypatch, capsys) -> None:
    monkeypatch.delenv("API_KEYS", raising=False)
    with pytest.raises(SystemExit):
        live_view_check.main([])
    assert "--key" in capsys.readouterr().err


async def test_the_check_refuses_a_server_that_keeps_sign_ins(tmp_path, monkeypatch) -> None:
    """KAN-573: as evals.live_bench, no eval run may start with the sign-ins an earlier one left."""
    posted: list[str] = []

    def server(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posted.append(request.url.path)
        return httpx.Response(200, json={"browser_profile": "on"})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    with pytest.raises(SystemExit, match="OPERON_BROWSER_PROFILE=off"):
        await live_view_check.check("http://test", "k", tmp_path / "out", max_steps=1, timeout_s=1)
    assert posted == []


@pytest.mark.parametrize("lessons", ["on", None])
async def test_the_check_refuses_a_server_that_keeps_lessons(tmp_path, monkeypatch, lessons) -> None:
    """KAN-572: as evals.live_bench, no eval run may learn from an earlier one."""
    posted: list[str] = []
    settings = {"browser_profile": "off"} | ({"lessons": lessons} if lessons else {})

    def server(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posted.append(request.url.path)
        return httpx.Response(200, json=settings)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    with pytest.raises(SystemExit, match="OPERON_LESSONS=off"):
        await live_view_check.check("http://test", "k", tmp_path / "out", max_steps=1, timeout_s=1)
    assert posted == []


@pytest.mark.parametrize("stuck", ["on", None])
async def test_the_check_refuses_a_server_with_a_second_model(tmp_path, monkeypatch, stuck) -> None:
    """KAN-574: as evals.live_bench, the check runs on one model."""
    posted: list[str] = []
    settings = {"browser_profile": "off", "lessons": "off", "trust_categories": "off"} | ({"stuck_model": stuck} if stuck else {})

    def server(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posted.append(request.url.path)
        return httpx.Response(200, json=settings)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    with pytest.raises(SystemExit, match="OPERON_STUCK_MODEL"):
        await live_view_check.check("http://test", "k", tmp_path / "out", max_steps=1, timeout_s=1)
    assert posted == []


@pytest.mark.parametrize("waits", ["on", None])
async def test_the_check_refuses_a_server_that_waits_after_giving_up(tmp_path, monkeypatch, waits) -> None:
    """KAN-634: nobody can help the check's task."""
    posted: list[str] = []
    settings = {"browser_profile": "off", "lessons": "off", "stuck_model": "off", "trust_categories": "off"}
    settings |= {"wait_before_giving_up": waits} if waits else {}

    def server(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posted.append(request.url.path)
        return httpx.Response(200, json=settings)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    with pytest.raises(SystemExit, match="OPERON_WAIT_BEFORE_GIVING_UP=off"):
        await live_view_check.check("http://test", "k", tmp_path / "out", max_steps=1, timeout_s=1)
    assert posted == []


async def test_the_check_refuses_a_server_that_does_not_open_local_addresses(tmp_path, monkeypatch) -> None:
    """KAN-356: the check's site is on 127.0.0.1."""
    posted: list[str] = []
    settings = {"browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off",
                "browser_allow_private": "off", "trust_categories": "off"}

    def server(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posted.append(request.url.path)
        return httpx.Response(200, json=settings)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    with pytest.raises(SystemExit, match="OPERON_BROWSER_ALLOW_PRIVATE=true"):
        await live_view_check.check("http://test", "k", tmp_path / "out", max_steps=1, timeout_s=1)
    assert posted == []


@pytest.mark.parametrize("categories", ["on", None])
async def test_the_check_refuses_a_server_that_asks_before_named_risks(tmp_path, monkeypatch, categories) -> None:
    """KAN-551: on by default, so only the server's own "off" lets the check start."""
    posted: list[str] = []
    settings = {"browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off",
                "browser_allow_private": "on"}
    settings |= {"trust_categories": categories} if categories else {}

    def server(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posted.append(request.url.path)
        return httpx.Response(200, json=settings)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    with pytest.raises(SystemExit, match="OPERON_BENCHMARK=on"):
        await live_view_check.check("http://test", "k", tmp_path / "out", max_steps=1, timeout_s=1)
    assert posted == []
