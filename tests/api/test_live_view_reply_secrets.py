"""Live view replies and API error answers never carry a stored secret (KAN-430)."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from operon.agent.loop import StartUrlBlockedError
from operon.api import frontdoor, ws_stream
from operon.api.server import app
from operon.browser.manager import BrowserManager
from operon.core import vault
from operon.core.runtime import current_runtime
from operon.models.common import RunResponse, RunStatus
from operon.store.run_store import FileBackedRunStore

SECRET = "hunter2-Sup3r!pass"
NOT_SHOWN = "The request failed. The error text is not shown."


@pytest.fixture(autouse=True)
def stored_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("PW", SECRET)


def _break_the_vault() -> None:
    (vault.vault_dir() / "broken.secret").write_bytes(b"\xff\xfe\x80")  # a real entry that is not valid UTF-8


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    sent: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", sent.append)
    return sent


async def _waiting_run(tmp_path: Path):
    store = FileBackedRunStore(tmp_path / "runs", environment="browser")
    record = store.create_run("Sign in")
    await store.set_status(record.run_id, RunStatus.WAITING_FOR_USER)
    return store, record.run_id


def _stream_on(monkeypatch: pytest.MonkeyPatch, loop, run_id: str) -> None:
    monkeypatch.setattr(ws_stream, "_control_loop", lambda: loop)
    monkeypatch.setattr(ws_stream._stream(), "active_run_id", run_id)


def _failing_resume(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    monkeypatch.setattr(ws_stream, "_resume_run", AsyncMock(side_effect=ValueError(text)))


async def test_the_pause_error_reply_is_masked(tmp_path, monkeypatch, published) -> None:
    loop = SimpleNamespace(pause_run=AsyncMock(side_effect=ValueError(f"cannot pause after typing {SECRET}")))
    _stream_on(monkeypatch, loop, "run-1")

    await ws_stream._handle_control({"type": "pause", "run_id": "run-1"})

    assert published == [{"type": "control_ack", "action": "pause", "run_id": "run-1", "error": "cannot pause after typing [secret]"}]


async def test_the_resume_error_reply_is_masked(monkeypatch, published) -> None:
    _stream_on(monkeypatch, SimpleNamespace(), "run-1")
    _failing_resume(monkeypatch, f"no resume for {SECRET}")

    await ws_stream._handle_control({"type": "resume", "run_id": "run-1"})

    assert published == [{"type": "control_ack", "action": "resume", "run_id": "run-1", "error": "no resume for [secret]"}]


async def test_the_override_error_reply_is_masked(tmp_path, monkeypatch, published) -> None:
    store, run_id = await _waiting_run(tmp_path)
    _stream_on(monkeypatch, SimpleNamespace(run_store=store), run_id)
    _failing_resume(monkeypatch, f"no resume for {SECRET}")

    await ws_stream._handle_control({"type": "override", "hint": f"use {SECRET}", "run_id": run_id})

    assert published == [
        {"type": "control_ack", "action": "override", "run_id": run_id, "hint": "use [secret]", "error": "no resume for [secret]"}
    ]


async def test_the_override_reply_is_masked_and_the_model_keeps_the_real_words(tmp_path, monkeypatch, published) -> None:
    store, run_id = await _waiting_run(tmp_path)
    _stream_on(monkeypatch, SimpleNamespace(run_store=store), run_id)
    monkeypatch.setattr(ws_stream, "_resume_run", AsyncMock())

    await ws_stream._handle_control({"type": "override", "hint": f"use {SECRET}", "run_id": run_id})

    assert published == [{"type": "control_ack", "action": "override", "run_id": run_id, "hint": "use [secret]"}]
    assert current_runtime().run(run_id).override_hint == f"use {SECRET}"


async def test_the_override_reply_with_no_loop_is_masked(monkeypatch, published) -> None:
    _stream_on(monkeypatch, None, "run-no-loop")

    await ws_stream._handle_control({"type": "override", "hint": f"use {SECRET}", "run_id": "run-no-loop"})

    assert published == [{"type": "control_ack", "action": "override", "run_id": "run-no-loop", "hint": "use [secret]"}]
    assert current_runtime().run("run-no-loop").override_hint == f"use {SECRET}"


async def test_an_unreadable_secret_gives_a_non_empty_error_with_none_of_the_text(monkeypatch, published) -> None:
    _break_the_vault()
    _stream_on(monkeypatch, SimpleNamespace(), "run-1")
    _failing_resume(monkeypatch, f"no resume for {SECRET}")

    await ws_stream._handle_control({"type": "resume", "run_id": "run-1"})

    assert published == [{"type": "control_ack", "action": "resume", "run_id": "run-1", "error": NOT_SHOWN}]


async def test_a_plain_error_is_unchanged(monkeypatch, published) -> None:
    _stream_on(monkeypatch, SimpleNamespace(), "run-1")
    _failing_resume(monkeypatch, "no active run to resume")

    await ws_stream._handle_control({"type": "resume", "run_id": "run-1"})

    assert published == [{"type": "control_ack", "action": "resume", "run_id": "run-1", "error": "no active run to resume"}]


def _start_loop(store: FileBackedRunStore) -> SimpleNamespace:
    async def start_run(request):
        record = store.create_run(request.intent)
        record = await store.set_status(record.run_id, RunStatus.RUNNING)
        return RunResponse(run_id=record.run_id, status=record.status, intent=record.intent, step_count=0)

    return SimpleNamespace(
        run_store=store,
        start_run=start_run,
        executor=SimpleNamespace(),
        _run_log_path=lambda run_id: str(store.run_log_path(run_id)),
        _cleanup_completed_run=AsyncMock(),
    )


async def test_run_started_masks_the_intent(tmp_path, published) -> None:
    loop = _start_loop(FileBackedRunStore(tmp_path / "runs", environment="desktop"))
    request = frontdoor.RunTaskRequest(intent=f"Sign in with {SECRET}")

    await frontdoor.begin_run(request, "desktop", auto_run=False, loop_factory=lambda: loop, close_apps_when_done=False)

    (event,) = [e for e in published if e["type"] == "run_started"]
    assert event["intent"] == "Sign in with [secret]"


@pytest.mark.parametrize("unreadable", [False, True])
async def test_a_crashed_start_answers_500_without_the_secret(tmp_path, unreadable: bool) -> None:
    store = FileBackedRunStore(tmp_path / "runs", environment="browser")
    loop = _start_loop(store)
    if unreadable:
        _break_the_vault()
    with (
        patch("operon.api.dependencies.get_agent_loop", return_value=loop),
        patch("operon.api.routes.browser.get_agent_loop", return_value=loop),
        patch("operon.api.frontdoor._ws_stream.set_active_run", side_effect=RuntimeError(f"ws saw {SECRET}")),
        patch("operon.api.runtime.events.publish_run_completed"),
    ):
        resp = TestClient(app).post("/run-task", json={"intent": "x"})

    assert resp.status_code == 500
    assert resp.json()["detail"] == (NOT_SHOWN if unreadable else "RuntimeError: ws saw [secret]")


async def test_a_start_that_failed_in_the_loop_answers_500_without_the_secret(tmp_path) -> None:
    store = FileBackedRunStore(tmp_path / "runs", environment="browser")
    loop = _start_loop(store)
    record = store.create_run("x")
    exc = frontdoor.RunStartFailed(record.run_id)
    exc.__cause__ = RuntimeError(f"navigate saw {SECRET}")
    loop.start_run = AsyncMock(side_effect=exc)
    with patch("operon.api.runtime.events.publish_run_completed"), pytest.raises(frontdoor.FrontDoorError) as info:
        await frontdoor.begin_run(
            frontdoor.RunTaskRequest(intent="x"), "browser", auto_run=False, loop_factory=lambda: loop
        )

    assert str(info.value) == "RuntimeError: navigate saw [secret]"


@pytest.mark.parametrize(
    ("crash", "code"), [(RuntimeError(f"step saw {SECRET}"), 500), (ValueError(f"step saw {SECRET}"), 404)]
)
async def test_a_step_route_error_answer_is_masked(crash: Exception, code: int) -> None:
    loop = SimpleNamespace(run_store=SimpleNamespace(get_run=AsyncMock(return_value=None)), step_run=AsyncMock(side_effect=crash))
    with (
        patch("operon.api.routes.browser._loop_of_run", return_value=loop),
        patch("operon.api.dependencies.run_scope_for_store"),
        patch("operon.api.dependencies.mark_run_failed", new=AsyncMock(return_value=None)),  # it cannot be marked
        patch("operon.api.runtime.loops.release_parallel_run", new=AsyncMock()),
    ):
        resp = TestClient(app).post("/step", json={"run_id": "run-1"})

    assert resp.status_code == code
    assert resp.json()["detail"] == "step saw [secret]"


@pytest.mark.parametrize("path", ["/run-task", "/desktop/run-task", "/app/api/runs"])
def test_a_refused_start_url_answer_is_masked(path: str) -> None:
    refused = StartUrlBlockedError(f"start_url refused: https://example.com/?q={SECRET}")
    with (
        patch("operon.api.frontdoor.begin_run", new=AsyncMock(side_effect=refused)),
        patch("operon.api.routes.frontdoor.test_safe_mode_enabled", return_value=True),
    ):
        resp = TestClient(app).post(path, json={"intent": "x"})

    assert resp.status_code == 400
    assert resp.json()["detail"] == "start_url refused: https://example.com/?q=[secret]"


def test_the_front_doors_own_messages_stay_readable_when_a_secret_is_unreadable() -> None:
    _break_the_vault()

    resp = TestClient(app).get("/app/api/runs/00000000-0000-0000-0000-000000000000")

    assert resp.status_code == 404
    assert resp.json()["detail"] == "Run not found"


def test_a_422_for_a_too_long_note_does_not_send_the_note_back() -> None:
    note = SECRET + "x" * 5000

    with patch("operon.api.routes.frontdoor.test_safe_mode_enabled", return_value=True):
        resp = TestClient(app).post("/app/api/runs/run-1/handback", json={"note": note})

    assert resp.status_code == 422
    assert SECRET not in resp.text
    (error,) = resp.json()["detail"]
    assert set(error) == {"type", "loc", "msg"}
    assert error["loc"] == ["body", "note"]
    assert error["type"] == "string_too_long" and "characters" in error["msg"]


def test_a_422_for_a_missing_field_does_not_send_the_body_back() -> None:
    resp = TestClient(app).post("/run-task", json={SECRET: f"use {SECRET}"})

    assert resp.status_code == 422
    assert SECRET not in resp.text
    errors = {tuple(error["loc"]): error for error in resp.json()["detail"]}
    assert errors[("body", "intent")]["msg"] == "Field required"
    assert ("body", "[secret]") in errors  # the refused key's own name is masked


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        (f"{{not json {SECRET}", "'unparsed'"),
        (f'{{"type": "set_confidence_threshold", "threshold": "{SECRET}"}}', "'set_confidence_threshold'"),
        (f'["{SECRET}"]', "'unparsed'"),
    ],
)
def test_the_log_of_a_failed_control_message_holds_no_raw_text(
    raw: str, kind: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.setattr(current_runtime().stream, "browser_manager", None)
    monkeypatch.setattr(current_runtime().stream, "subscribers", [])
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.0)
    stream_app = FastAPI()
    stream_app.include_router(ws_stream.router)

    with caplog.at_level(logging.WARNING, logger="operon.api.ws_stream"):
        with TestClient(stream_app).websocket_connect("/ws/stream") as ws:
            ws.send_text(raw)
            ws.send_json({"type": "set_confidence_threshold", "threshold": 0.25})
            assert ws.receive_json()["threshold"] == 0.25

    (record,) = [r for r in caplog.records if "control message that failed" in r.getMessage()]
    assert f"type={kind}" in record.getMessage()
    assert record.exc_info is None
    assert SECRET not in caplog.text


@pytest.mark.parametrize(
    ("raw", "action"),
    [
        ('{"type": "pause"}', "pause"),
        (f'{{"type": "{SECRET}"}}', "[secret]"),
        (f'{{"type": "{SECRET}{"x" * 40}"}}', "unparsed"),
        (f'{{"type": ["{SECRET}"]}}', "unparsed"),
        (f'["{SECRET}"]', "unparsed"),
    ],
)
def test_the_view_only_reply_never_echoes_the_raw_type(raw: str, action: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_runtime().stream, "browser_manager", None)
    monkeypatch.setattr(current_runtime().stream, "subscribers", [])
    monkeypatch.setattr("operon.api.auth.websocket_stream_scope", lambda ws: "view")
    stream_app = FastAPI()
    stream_app.include_router(ws_stream.router)

    with TestClient(stream_app).websocket_connect("/ws/stream") as ws:
        ws.send_text(raw)
        ws.send_json({"type": "resume"})  # also shows the connection is still up, and that a missing reply fails
        assert ws.receive_json() == {"type": "control_ack", "action": action, "error": "view-only stream"}
        assert ws.receive_json()["action"] == "resume"


async def test_the_inject_input_failure_log_names_only_the_error_type(caplog: pytest.LogCaptureFixture) -> None:
    typed = "not-a-stored-secret-Q"
    manager = BrowserManager()
    manager._browser = SimpleNamespace(is_connected=lambda: True)
    manager._page = SimpleNamespace(
        is_closed=lambda: False,
        keyboard=SimpleNamespace(press=AsyncMock(side_effect=RuntimeError(f'Unknown key: "{typed}"'))),
    )

    with caplog.at_level(logging.WARNING, logger="operon.browser.manager"):
        await manager.inject_input(0.5, 0.5, "key", key=typed)

    assert "inject_input failed: RuntimeError" in caplog.text
    assert typed not in caplog.text


async def test_the_unknown_input_type_log_holds_no_client_text(caplog: pytest.LogCaptureFixture) -> None:
    sent = "not-a-known-type-Q"
    manager = BrowserManager()
    manager._browser = SimpleNamespace(is_connected=lambda: True)
    manager._page = SimpleNamespace(is_closed=lambda: False)

    with caplog.at_level(logging.WARNING, logger="operon.browser.manager"):
        await manager.inject_input(0.5, 0.5, sent)

    assert "inject_input: unknown input type" in caplog.text
    assert sent not in caplog.text
