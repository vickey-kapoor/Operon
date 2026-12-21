"""KAN-414: a stored secret that cannot be read withholds the HITL webhook text and refuses the cleaned export.

Every test uses a real vault entry that is not valid UTF-8 (``_unreadable_secret``, no mock of the vault reader)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from evals import dashboard
from operon.agent.hitl import post_hitl_webhook
from operon.api import frontdoor, observer
from operon.api.routes.observer import observer_export_run
from operon.api.run_export import clean_entries, effective_secret_steps, write_clean_zip
from operon.core import vault
from operon.models.common import RunStatus
from operon.models.state import AgentState
from tests.api.test_observer_secret_steps import _unreadable_secret

RUN_ID = "run-414"
WITHHELD_TEXT = "(withheld: a stored secret could not be read)"  # pinned: the words the webhook shows
HOOK = "https://hooks.example.com/services/T0/B0/kan414token"


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("OPERON_BROWSER_ARTIFACTS_ROOT", str(tmp_path / "browser"))
    folder = tmp_path / "runs" / RUN_ID
    (folder / "step_1").mkdir(parents=True)
    (folder / "step_1" / "after.png").write_bytes(b"\x89PNG")
    (folder / "notes.txt").write_text("plain text", encoding="utf-8")
    (folder / "state.json").write_text(
        AgentState(run_id=RUN_ID, intent="x", status=RunStatus.SUCCEEDED, step_count=1).model_dump_json(), encoding="utf-8")
    return folder


def _client(received: dict, *, fail: Exception | None = None, status: int = 200, body: str = "ok"):
    response = MagicMock(is_success=status < 300, status_code=status, text=body)

    async def post(url, *, content, headers):
        if fail is not None:
            raise fail
        received.update(json.loads(content))
        return response

    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = post
    return client


@pytest.mark.asyncio
async def test_webhook_withholds_every_text_when_a_stored_secret_is_unreadable(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HITL_WEBHOOK_URL", HOOK)
    _unreadable_secret(tmp_path, monkeypatch)
    received: dict = {}
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=_client(received)):
        await post_hitl_webhook(run_id="run-1", intent="visible-intent", page_hint="visible-hint",
                                message="visible-message", url="https://example.com/visible")
    assert received["run_id"] == "run-1" and received["event"] == "hitl_triggered"  # the person is still told
    assert {received[k] for k in ("intent", "page_hint", "message", "url")} == {WITHHELD_TEXT}


@pytest.mark.asyncio
async def test_webhook_failure_text_is_withheld_when_a_stored_secret_is_unreadable(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setenv("HITL_WEBHOOK_URL", HOOK)
    _unreadable_secret(tmp_path, monkeypatch)
    caplog.set_level(logging.DEBUG, logger="operon.agent.hitl")
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=_client({}, fail=RuntimeError("visible-failure"))):
        await post_hitl_webhook(run_id="r", intent="i", page_hint="p", message="m", url=None)
    assert "visible-failure" not in caplog.text
    assert WITHHELD_TEXT in caplog.text


@pytest.mark.asyncio
async def test_webhook_non_2xx_reply_text_is_withheld_when_a_stored_secret_is_unreadable(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.setenv("HITL_WEBHOOK_URL", HOOK)
    _unreadable_secret(tmp_path, monkeypatch)
    caplog.set_level(logging.DEBUG, logger="operon.agent.hitl")
    received: dict = {}
    client = _client(received, status=500, body="server echoed hunter2-reply-secret")
    with patch("operon.agent.hitl.httpx.AsyncClient", return_value=client):
        await post_hitl_webhook(run_id="r", intent="visible-intent", page_hint="p", message="m", url=None)
    assert received["intent"] == WITHHELD_TEXT and received["message"] == WITHHELD_TEXT
    assert "returned 500" in caplog.text  # the failure is still logged
    assert "hunter2-reply-secret" not in caplog.text
    assert WITHHELD_TEXT in caplog.text


def test_effective_secret_steps_raises_when_a_stored_secret_is_unreadable(run_dir: Path, tmp_path: Path, monkeypatch) -> None:
    _unreadable_secret(tmp_path, monkeypatch)
    with pytest.raises(vault.SecretError):
        effective_secret_steps(run_dir)


def test_the_cleaned_export_refuses_when_a_stored_secret_is_unreadable(run_dir: Path, tmp_path: Path, monkeypatch) -> None:
    _unreadable_secret(tmp_path, monkeypatch)
    entries = [("notes.txt", run_dir / "notes.txt", Path("notes.txt"))]
    with pytest.raises(vault.SecretError):
        clean_entries(run_dir, entries)
    out = tmp_path / "trace.zip"
    with pytest.raises(vault.SecretError):
        write_clean_zip(run_dir, out)
    assert not out.exists()  # never a partial zip
    with pytest.raises(vault.SecretError):
        observer.build_run_bundle(RUN_ID)
    assert observer.build_run_bundle(RUN_ID, raw=True)  # the raw download is the person's explicit choice


@pytest.mark.asyncio
async def test_the_export_route_answers_409_with_no_zip(run_dir: Path, tmp_path: Path, monkeypatch) -> None:
    _unreadable_secret(tmp_path, monkeypatch)
    with pytest.raises(HTTPException) as caught:
        await observer_export_run(RUN_ID, raw=False)
    assert caught.value.status_code == 409
    assert "stored secret" in str(caught.value.detail)


def test_the_front_door_shows_no_screenshot_when_a_stored_secret_is_unreadable(run_dir: Path, tmp_path: Path, monkeypatch) -> None:
    step_png = str(run_dir / "step_1" / "after.png")
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path / "runs"))
    step = {"step": 1, "screenshot": step_png}
    assert frontdoor._public_screenshot(loop, RUN_ID, step) == step_png  # readable vault: shown
    _unreadable_secret(tmp_path, monkeypatch)
    assert frontdoor._public_screenshot(loop, RUN_ID, step) is None


def test_the_dashboard_uploads_no_trace_zip_for_a_run_it_cannot_clean(run_dir: Path, tmp_path: Path, monkeypatch) -> None:
    screens = tmp_path / "screens"
    screens.mkdir()
    (tmp_path / "work").mkdir()
    _unreadable_secret(tmp_path, monkeypatch)
    # trace_files (PR 569's area) is stood in for; the vault and the export are real
    monkeypatch.setattr(dashboard, "trace_files", lambda _screens, _task: (None, [], run_dir))
    report = {"results": [{"task": "t", "attempt": 1}], "run_id": "r", "config": {}, "summary": {}}
    monkeypatch.setattr(dashboard, "run_key", lambda _report: "key")
    uploaded: list = []
    assert dashboard.attach_traces(report, screens, lambda files: uploaded.extend(files) or [], tmp_path / "work") == 0
    assert uploaded == [] and "trace_url" not in report["results"][0]
