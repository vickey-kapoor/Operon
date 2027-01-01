"""The live view check's bookkeeping (evals/live_view_check.py), offline."""

from __future__ import annotations

import asyncio
import errno
from pathlib import Path

import httpx
import pytest

from evals import fixture_site, live_bench, live_view_check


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


class _Site:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        pass

    def url(self, path: str) -> str:
        return "http://site" + path

    def state(self) -> dict:
        return {}


async def _checked(tmp_path, monkeypatch, *, start=None, status=None, stop=200, timeout_s=60.0) -> list[str]:
    """Run the check against a mock server, with no site, stream or waiting; return the calls after the guards."""
    calls: list[str] = []
    settings = {"browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off",
                "browser_allow_private": "on", "trust_categories": "off"}

    def server(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/observer/api/settings":
            return httpx.Response(200, json=settings)
        calls.append(f"{request.method} {path}")
        if request.method == "POST" and path == "/app/api/runs":
            if isinstance(start, Exception):
                raise start
            return start or httpx.Response(202, json={"run_id": "r1"})
        if path == "/app/api/runs":
            run = {"run_id": "r1", "intent": live_view_check.TASK, "started_at": 2e10}
            return httpx.Response(200, json={"runs": [run]})
        if path.endswith("/stop"):
            return httpx.Response(stop, json={})
        if path == "/app/api/runs/r1":
            if isinstance(status, Exception):
                raise status
            return status if isinstance(status, httpx.Response) else httpx.Response(200, json=status or {"done": False})
        return httpx.Response(200, json={})

    async def listen(*args) -> None:
        pass

    async def no_wait(_seconds) -> None:
        pass

    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    monkeypatch.setattr(fixture_site, "FixtureSite", _Site)
    monkeypatch.setattr(live_view_check, "_listen", listen)
    monkeypatch.setattr(asyncio, "sleep", no_wait)
    try:
        await live_view_check.check("http://test", "k", tmp_path / "out", max_steps=1, timeout_s=timeout_s)
    finally:
        monkeypatch.undo()
    return calls


START, STOP = "POST /app/api/runs", "POST /app/api/runs/r1/stop"


@pytest.mark.parametrize(("start", "error", "looked"), [
    (httpx.ReadTimeout("slow"), httpx.ReadTimeout, True),
    (httpx.Response(202, text="<html>"), httpx.DecodingError, True),
    (httpx.Response(500, json={}), httpx.HTTPStatusError, True),
    (httpx.Response(409, json={}), httpx.HTTPStatusError, False),
    (httpx.ConnectError("refused"), httpx.ConnectError, False),
], ids=["timeout", "not-json", "500", "4xx", "refused"])
async def test_the_check_stops_a_run_whose_start_reply_was_lost(tmp_path, monkeypatch, start, error, looked) -> None:
    """KAN-445: the run may be going, so it is found and stopped, and the error is still raised."""
    calls: list[str] = []
    real = live_bench.find_lost_run

    async def find(client, intent, since):
        calls.append("look")
        return await real(client, intent, since)

    stopped: list[str] = []

    async def stop(http, run_id):
        stopped.append(run_id)

    with monkeypatch.context() as patched:
        patched.setattr(live_bench, "find_lost_run", find)
        patched.setattr(live_view_check, "_stop", stop)
        with pytest.raises(error):
            await _checked(tmp_path, patched, start=start)
    assert calls == (["look"] if looked else [])
    assert stopped == (["r1"] if looked else [])


async def test_the_check_says_when_a_lost_start_is_not_found(tmp_path, monkeypatch, capsys) -> None:
    async def find(client, intent, since):
        return None

    monkeypatch.setattr(live_bench, "find_lost_run", find)
    with pytest.raises(httpx.ReadTimeout):
        await _checked(tmp_path, monkeypatch, start=httpx.ReadTimeout("slow"))
    assert "may have started but was not found" in capsys.readouterr().err


@pytest.mark.parametrize("stop", [200, 500], ids=["stopped", "stop-refused"])
async def test_the_check_stops_a_run_after_a_lost_status_reply(tmp_path, monkeypatch, capsys, stop) -> None:
    calls: list[str] = []
    real = live_view_check._stop

    async def spy(http, run_id):
        calls.append(run_id)
        await real(http, run_id)

    monkeypatch.setattr(live_view_check, "_stop", spy)
    with pytest.raises(httpx.ReadTimeout):  # the original error, also when the stop fails
        await _checked(tmp_path, monkeypatch, status=httpx.ReadTimeout("slow"), stop=stop)
    assert calls == ["r1"]
    assert ("could not stop run r1" in capsys.readouterr().err) == (stop == 500)


@pytest.mark.parametrize(("status", "error"), [
    (httpx.Response(200, json=["x"]), httpx.DecodingError),
    (httpx.Response(200, json="text"), httpx.DecodingError),
    (httpx.Response(200, json=3), httpx.DecodingError),
    (httpx.Response(200, json=None), httpx.DecodingError),
    (httpx.Response(200, json={"a": 1}), httpx.DecodingError),
    (httpx.Response(200, text="<html>"), httpx.DecodingError),
    (httpx.Response(500, json={"detail": "boom"}), httpx.HTTPStatusError),
], ids=["list", "text", "number", "null", "no-done", "not-json", "500"])
async def test_the_check_stops_a_run_after_an_unreadable_status_reply(tmp_path, monkeypatch, status, error) -> None:
    """The run is stopped and the first error is the one that is raised (review of #869)."""
    stopped: list[str] = []

    async def stop(http, run_id):
        stopped.append(run_id)

    monkeypatch.setattr(live_view_check, "_stop", stop)
    with pytest.raises(error):
        await _checked(tmp_path, monkeypatch, status=status)
    assert stopped == ["r1"]


@pytest.mark.parametrize(("status", "timeout_s", "stopped"), [
    ({"done": True, "status": "succeeded"}, 60.0, False),
    (None, 0.0, True),  # the check's own time limit
], ids=["finished", "time-limit"])
async def test_the_check_stops_only_a_run_that_is_not_done(tmp_path, monkeypatch, status, timeout_s, stopped) -> None:
    calls = await _checked(tmp_path, monkeypatch, status=status, timeout_s=timeout_s)
    assert calls[0] == START
    assert (STOP in calls) == stopped


async def test_kan_685_a_result_that_cannot_be_saved_is_still_returned(tmp_path, monkeypatch, capsys) -> None:
    results: list[dict] = []
    real_check, real_write = live_view_check.check, Path.write_text

    async def keep(*args, **kwargs):
        results.append(await real_check(*args, **kwargs))
        return results[-1]

    def full_disk(self, text, *args, **kwargs):
        if self.name == "result.json":
            real_write(self, text[: len(text) // 2], *args, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(self, text, *args, **kwargs)

    monkeypatch.setattr(live_view_check, "check", keep)
    monkeypatch.setattr(Path, "write_text", full_disk)
    await _checked(tmp_path, monkeypatch, status={"done": True, "status": "succeeded"})
    assert results[0]["final_status"] == "succeeded"
    assert "::warning::result.json could not be saved" in capsys.readouterr().err
    assert not (tmp_path / "out" / "result.json").exists()
