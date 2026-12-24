"""KAN-424: a run answer never shows a stored secret that sits in the saved task text.

The observer already masked it (KAN-409); the run answers (``GET /run``, ``POST /stop``, the desktop twins,
``POST /desktop/step`` of a finished run, and the loop's and the crash handler's answers) returned the saved
``intent`` as it was. They mask it now, and a stored secret that cannot be read becomes a non-empty placeholder,
because ``RunResponse.intent`` may not be empty. The saved ``state.intent`` the model reads stays real.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from operon.agent.loop import AgentLoop
from operon.api.routes import browser, desktop
from operon.api.runtime import events as runtime_events
from operon.api.runtime import loops
from operon.api.server import app
from operon.core import vault
from operon.core.secret_text import INTENT_WITHHELD, intent_for_api
from operon.models.common import RunStatus, RunTaskRequest
from operon.store.run_store import FileBackedRunStore
from tests.agent.test_trust_gate_resume import _loop as _gate_loop
from tests.api.test_observer_secret_steps import _unreadable_secret

SECRET = "hunter2-vault-value-XYZ"
LEAK = "leak-me-4242"

ROUTES = [
    ("get", "/run/{run_id}"),
    ("get", "/desktop/run/{run_id}"),
    ("post", "/stop"),
    ("post", "/desktop/stop"),
    ("post", "/desktop/step"),
]


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FileBackedRunStore:
    """One real run store behind both the browser and the desktop routes, and a vault holding one secret."""
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    run_store = FileBackedRunStore(tmp_path / "runs")
    loop = SimpleNamespace(run_store=run_store)
    monkeypatch.setattr(browser, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "desktop_read_view", lambda: loop)
    monkeypatch.setattr(browser, "efficiency_for_response", AsyncMock(return_value=None))
    monkeypatch.setattr(desktop, "efficiency_for_response", AsyncMock(return_value=None))
    return run_store


def _finished_run(store: FileBackedRunStore, intent: str) -> str:
    record = store.create_run(intent)
    record.status = RunStatus.SUCCEEDED  # finished: a stop and a step only read it, and start no machine
    return record.run_id


def _call(method: str, path: str, run_id: str):
    client = TestClient(app, base_url="http://127.0.0.1:8080")
    url = path.format(run_id=run_id)
    if method == "get":
        return client.get(url)
    return client.post(url, json={"run_id": run_id})


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_a_run_answer_masks_a_stored_secret_in_the_intent(store: FileBackedRunStore, method: str, path: str) -> None:
    run_id = _finished_run(store, f"log in with the password {SECRET} and open the page")

    response = _call(method, path, run_id)

    assert response.status_code == 200
    assert SECRET not in response.text
    assert response.json()["intent"] == "log in with the password [secret] and open the page"


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_a_plain_intent_is_unchanged(store: FileBackedRunStore, method: str, path: str) -> None:
    run_id = _finished_run(store, "open the settings page")

    response = _call(method, path, run_id)

    assert response.status_code == 200
    assert response.json()["intent"] == "open the settings page"


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_the_saved_intent_stays_real_after_a_masked_answer(store: FileBackedRunStore, method: str, path: str) -> None:
    run_id = _finished_run(store, f"password is {SECRET}")

    assert _call(method, path, run_id).status_code == 200

    saved = json.loads((store.root_dir / run_id / "state.json").read_text(encoding="utf-8"))
    assert saved["intent"] == f"password is {SECRET}"  # what the model reads
    assert store._runs[run_id].intent == f"password is {SECRET}"


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_an_unreadable_stored_secret_gives_a_placeholder_not_a_500(
    store: FileBackedRunStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, path: str
) -> None:
    run_id = _finished_run(store, f"use {LEAK} to sign in")
    _unreadable_secret(tmp_path, monkeypatch)

    response = _call(method, path, run_id)

    assert response.status_code == 200
    assert response.json()["intent"] == INTENT_WITHHELD
    assert LEAK not in response.text


def test_the_helper_masks_and_never_returns_an_empty_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    assert intent_for_api(f"pay with {SECRET}") == "pay with [secret]"
    assert intent_for_api("open the page") == "open the page"
    _unreadable_secret(tmp_path, monkeypatch)
    placeholder = intent_for_api(f"pay with {LEAK}")
    assert placeholder == INTENT_WITHHELD and placeholder and LEAK not in placeholder


async def test_the_start_answer_masks_the_intent_and_the_saved_run_keeps_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    loop, _execute, state = _gate_loop(monkeypatch, [])
    state.intent = f"sign in with {SECRET}"
    loop.run_store.create_run = lambda **_: state

    response = await loop.start_run(RunTaskRequest(intent=state.intent))

    assert response.intent == "sign in with [secret]"
    assert state.intent == f"sign in with {SECRET}"


def test_the_cancelled_answer_masks_the_intent(store: FileBackedRunStore) -> None:  # the fixture stores the secret
    record = SimpleNamespace(run_id="run-1", step_count=2, intent=f"password {SECRET}")
    answer = AgentLoop._cancelled_response(record)
    assert answer.intent == "password [secret]"


async def test_the_crash_answer_masks_the_intent(store: FileBackedRunStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_events, "publish_run_completed", lambda *args, **kwargs: None)
    record = store.create_run(f"password {SECRET}")
    record.status = RunStatus.RUNNING

    async def set_status(run_id: str, status: RunStatus):
        record.status = status
        return record

    monkeypatch.setattr(store, "set_status", set_status)
    answer = await runtime_events.mark_run_failed(SimpleNamespace(run_store=store), record.run_id, RuntimeError("boom"))

    assert answer is not None and answer.status is RunStatus.FAILED
    assert answer.intent == "password [secret]"
    assert record.intent == f"password {SECRET}"
