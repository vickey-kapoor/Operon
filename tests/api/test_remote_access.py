"""KAN-557 (RFC 0005): who may use the phone's port, and what it offers."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import sys

import pytest

from operon.api.remote import app as remote_app
from operon.api.remote import pairing
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop
from tests.fixtures.remote import LOGIN, client, pair_device, set_up_remote

MASTER = "master-value-for-the-main-port"


@pytest.fixture(autouse=True)
def _no_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    async def now(_seconds: float) -> None:
        return None

    monkeypatch.setattr(remote_app, "_slow_down", now)


@pytest.fixture
def remote(monkeypatch: pytest.MonkeyPatch, tmp_path):
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    set_up_remote(monkeypatch, tmp_path, loop)
    return loop


async def _runs(token, **kwargs) -> int:
    async with client(token, **kwargs) as c:
        return (await c.get("/api/runs")).status_code


async def test_a_paired_device_is_let_in(remote) -> None:
    token = pair_device()
    assert await _runs(token) == 200
    assert await _runs(token, login=LOGIN.upper()) == 200


async def test_no_key_a_wrong_key_and_the_master_key_are_refused(remote, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", MASTER)
    token = pair_device()
    assert await _runs(None) == 401
    assert await _runs(token + "x") == 401
    assert await _runs(MASTER) == 401
    async with client(None) as c:
        assert (await c.get("/api/runs", headers={"X-API-Key": token})).status_code == 401
        assert (await c.get("/api/runs", params={"key": token})).status_code == 401
        assert (await c.get("/api/runs", headers={"Cookie": f"Authorization=Bearer {token}"})).status_code == 401


async def test_an_expired_or_removed_key_is_refused(remote, monkeypatch) -> None:
    token = pair_device()
    real = pairing.time.time
    monkeypatch.setattr(pairing.time, "time", lambda: real() + 30 * 86400 + 1)
    assert await _runs(token) == 401
    monkeypatch.setattr(pairing.time, "time", real)
    other = pair_device("tablet")
    assert pairing.remove("phone") == ["phone"]
    assert await _runs(token) == 401 and await _runs(other) == 200
    assert pairing.remove(None) == ["tablet"]
    assert await _runs(other) == 401


@pytest.mark.parametrize(
    "login, base",
    [
        (None, "https://pc.tail1234.ts.net"),
        ("someone@example.com", "https://pc.tail1234.ts.net"),
        (LOGIN, "https://evil.example"),
        (LOGIN, "https://ts.net.evil.example"),
    ],
)
async def test_the_tailscale_login_and_the_host_are_checked_on_every_path(remote, login, base) -> None:
    token = pair_device()
    async with client(token, login=login, base=base) as c:
        for path in ("/", "/remote.js", "/api/runs", "/nothing"):
            assert (await c.get(path)).status_code == 403, path
        assert (await c.post("/api/pair", json={"code": "AAAA-AAAA"})).status_code == 403


async def test_two_login_headers_are_refused(remote) -> None:
    async with client(pair_device()) as c:
        both = [("Tailscale-User-Login", LOGIN), ("Tailscale-User-Login", LOGIN)]
        c.headers.pop("Tailscale-User-Login")
        assert (await c.get("/api/runs", headers=both)).status_code == 403


async def test_an_empty_user_setting_lets_nobody_in(remote, monkeypatch) -> None:
    token = pair_device()
    monkeypatch.setenv("OPERON_REMOTE_USER", "")
    assert await _runs(token, login="") == 403


async def test_loopback_and_allowed_hosts_are_accepted(remote) -> None:
    token = pair_device()
    assert await _runs(token, base="http://127.0.0.1:8081") == 200
    assert await _runs(token, base="http://testserver") == 200  # OPERON_ALLOWED_HOSTS in conftest


async def test_only_the_listed_routes_exist(remote) -> None:
    app = remote_app.create_remote_app()
    found = {(method, route.path) for route in app.routes for method in route.methods - {"HEAD"}}
    run = "/api/runs/{run_id}"
    assert found == {
        ("GET", "/"), ("GET", "/remote.js"), ("GET", "/remote.css"), ("POST", "/api/pair"),
        ("GET", "/api/runs"), ("POST", "/api/runs"), ("GET", run), ("GET", f"{run}/report"),
        ("GET", f"{run}/steps/{{step}}/screenshot"), ("POST", f"{run}/stop"), ("POST", f"{run}/pause"),
        ("POST", f"{run}/message"), ("POST", f"{run}/answer"), ("POST", f"{run}/approve"),
        ("POST", f"{run}/decline"), ("POST", f"{run}/end"),
    }
    async with client(pair_device(), app=app) as c:
        for path in ("/docs", "/redoc", "/openapi.json", "/health", "/app", "/app/api/runs", "/observer",
                     "/run-task", "/api/runs/", "/api/runs/abc/takeover", "/ws/stream", "/api/keys"):
            assert (await c.get(path)).status_code == 404, path
            assert (await c.post(path, json={})).status_code == 404, path
        assert (await c.delete("/api/runs")).status_code == 404


async def test_the_page_is_served_with_strict_headers(remote) -> None:
    async with client(None) as c:
        page = await c.get("/")
        script = await c.get("/remote.js")
        style = await c.get("/remote.css")
    assert page.status_code == script.status_code == style.status_code == 200
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "script-src 'self'" in policy and "unsafe" not in policy
    assert page.headers["cache-control"] == "no-store"
    assert "innerHTML" not in script.text and "http://" not in page.text and "https://" not in page.text


async def test_a_pairing_code_works_once_and_for_ten_minutes(remote, monkeypatch) -> None:
    code = pairing.create_code("phone").code
    async with client(None) as c:
        first = await c.post("/api/pair", json={"code": code.lower()})
        again = await c.post("/api/pair", json={"code": code})
    assert first.status_code == 200 and first.json()["name"] == "phone"
    assert again.status_code == 401
    assert await _runs(first.json()["token"]) == 200

    late = pairing.create_code("tablet").code
    real = pairing.time.time
    monkeypatch.setattr(pairing.time, "time", lambda: real() + 601)
    async with client(None) as c:
        assert (await c.post("/api/pair", json={"code": late})).status_code == 401


async def test_five_wrong_codes_cancel_the_code(remote) -> None:
    code = pairing.create_code("phone").code
    async with client(None) as c:
        for _ in range(5):
            assert (await c.post("/api/pair", json={"code": "WRONG-ONE"})).status_code == 401
        assert (await c.post("/api/pair", json={"code": code})).status_code == 401


async def test_only_hashes_are_stored_owner_only_and_nothing_secret_is_logged(remote, caplog) -> None:
    caplog.set_level("DEBUG")
    code = pairing.create_code("phone").code
    waiting = pairing.state_file().read_text(encoding="utf-8")
    token = pairing.claim(code).token
    assert await _runs(token) == 200
    assert await _runs("a-wrong-value-000") == 401
    saved = pairing.state_file().read_text(encoding="utf-8")
    for value in (code, code.replace("-", ""), token):
        assert value not in waiting and value not in saved and value not in caplog.text
    assert "a-wrong-value-000" not in caplog.text and "wrong device key" in caplog.text
    assert pairing.list_devices()[0]["last_used"] is not None
    if sys.platform != "win32":
        assert os.stat(pairing.state_file()).st_mode & 0o077 == 0


async def test_wrong_keys_are_limited_and_never_lock_out_a_paired_phone(remote) -> None:
    token = pair_device()
    app = remote_app.create_remote_app()
    async with client("wrong", app=app) as c:
        codes = [(await c.get("/api/runs")).status_code for _ in range(12)]
    assert codes[:10] == [401] * 10 and codes[10:] == [429, 429]
    assert await _runs(token, app=app) == 200
    assert len(app.state.wrong_keys) <= 11  # a flood does not grow without end


@pytest.mark.parametrize("content", ["not json", "[]", '{"devices": {"a": {}}}', '{"extra": 1}'])
async def test_a_corrupt_state_file_refuses_everything(remote, content) -> None:
    token = pair_device()
    pairing.state_file().write_text(content, encoding="utf-8")
    assert await _runs(token) == 503
    async with client(None) as c:
        assert (await c.post("/api/pair", json={"code": "AAAA-AAAA"})).status_code == 503
        assert (await c.post("/api/runs", json={"intent": "x"})).status_code == 401
    with pytest.raises(pairing.PairingError):
        pairing.create_code("phone")
    pairing.remove(None)  # the way back
    assert await _runs(token) == 401


async def test_an_unreadable_state_file_refuses(remote) -> None:
    token = pair_device()
    pairing.state_file().unlink()
    pairing.state_file().mkdir()
    assert await _runs(token) == 503


async def test_a_large_or_unsized_body_is_refused(remote) -> None:
    async with client(None) as c:
        assert (await c.post("/api/pair", content=b"x" * 70_000)).status_code == 413

        async def chunks():
            yield b"{}"

        assert (await c.post("/api/pair", content=chunks())).status_code == 411


async def test_bad_input_is_not_echoed(remote) -> None:
    async with client(None) as c:
        answer = await c.post("/api/pair", json={"code": "AAAA", "extra": "echo-me-please"})
    assert answer.status_code == 422 and "echo-me-please" not in answer.text


async def test_the_daily_limit_is_kept_on_disk(remote, monkeypatch) -> None:
    token = pair_device()
    async with client(token) as c:
        for _ in range(10):
            assert (await c.post("/api/runs", json={"intent": "Save the form"})).status_code == 202
    async with client(token) as c:  # a new app, as after a restart
        assert (await c.post("/api/runs", json={"intent": "Save the form"})).status_code == 429
    assert len(json.loads(pairing.state_file().read_text(encoding="utf-8"))["starts"]) == 10
    pairing.remove(None)
    token = pair_device()
    async with client(token) as c:
        assert (await c.post("/api/runs", json={"intent": "Save the form"})).status_code == 429
    real = pairing.time.time
    monkeypatch.setattr(pairing.time, "time", lambda: real() + 86401)
    async with client(token) as c:
        assert (await c.post("/api/runs", json={"intent": "Save the form"})).status_code == 202


async def test_parallel_starts_cannot_pass_the_limit(remote) -> None:
    async with client(pair_device()) as c:
        answers = await asyncio.gather(*(c.post("/api/runs", json={"intent": "Save the form"}) for _ in range(14)))
    assert sorted(a.status_code for a in answers).count(202) == 10


def test_the_waiting_code_is_hashed_with_a_random_salt(remote) -> None:
    saved = []
    for _ in range(2):
        code = pairing.create_code("phone").code.replace("-", "")
        waiting = json.loads(pairing.state_file().read_text(encoding="utf-8"))["code"]
        assert waiting["digest"] == hmac.new(bytes.fromhex(waiting["salt"]), code.encode(), "sha256").hexdigest()
        saved.append(waiting["salt"])
    assert saved[0] != saved[1] and len(saved[0]) == 32


@pytest.mark.parametrize("name, value", [("OPERON_MAX_TASK_USD", "0"), ("OPERON_BROWSER_MODEL", "gemini-9-unpriced")])
async def test_no_phone_task_starts_without_a_dollar_limit(remote, monkeypatch, tmp_path, name, value) -> None:
    token = pair_device()
    monkeypatch.setenv(name, value)  # changed after the port was opened
    async with client(token) as c:
        response = await c.post("/api/runs", json={"intent": "Save the form"})
    assert response.status_code == 409 and "dollar limit" in response.json()["detail"]
    assert not list(tmp_path.glob("*/state.json"))
    assert json.loads(pairing.state_file().read_text(encoding="utf-8"))["starts"] == []
