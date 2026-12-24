"""KAN-409: the observer and the front door's step dicts follow the export's secret rules (KAN-103)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from operon.api import frontdoor, observer
from operon.api.runtime import loops
from operon.api.server import app
from operon.core import vault
from operon.models.common import RunStatus
from operon.models.policy import ActionType
from operon.models.state import AgentState
from tests.api.test_step_feed import RUN_ID, SECRET, _act, _row, _write


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("OPERON_BROWSER_ARTIFACTS_ROOT", str(tmp_path / "browser"))
    vault.set_secret("bank", SECRET)
    run_dir = tmp_path / "runs" / RUN_ID
    run_dir.mkdir(parents=True)
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path / "runs"))
    monkeypatch.setattr(loops, "loop_for_run", lambda run_id: loop)
    return run_dir


def _secret_run(run: Path) -> None:
    """Step 1 is plain, step 2 types a vault placeholder and the page echoes the value, step 3 is plain."""
    typed = _act(action_type=ActionType.TYPE, text="{{secret:bank}}")
    long_text = "x" * 70 + SECRET  # the value sits across the 80-character cut of the action summary
    _write(run, [
        _row(run, 1, _act(action_type=ActionType.TYPE, text=long_text), thought=f"I will use {SECRET}.", detail=f"typed {SECRET}"),
        _row(run, 2, typed, thought=f"Typing it ({SECRET}).", detail=f"field now shows {SECRET}"),
        _row(run, 3, _act(action_type=ActionType.STOP, text=f"Done, code {SECRET}")),
    ])
    (run / "state.json").write_text(
        AgentState(run_id=RUN_ID, intent="x", status=RunStatus.SUCCEEDED, step_count=3).model_dump_json(), encoding="utf-8")


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def test_the_artifact_route_refuses_a_secret_steps_images_and_serves_a_normal_one(run: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    _secret_run(run)
    auth = {"X-API-Key": "s3cret"}

    async def get(name: str) -> httpx.Response:
        async with _client() as client:
            return await client.get("/observer/api/artifact", params={"path": str(run / name)}, headers=auth)

    assert (await get("step_1/after.png")).content == b"after"
    for name in ("step_2/before.png", "step_2/after.png", "step_3/before.png"):  # the step after a secret one: its before-screen
        assert (await get(name)).status_code == 404
    (run / "step_2" / "zoom_crop.png").write_bytes(b"zoom")
    assert (await get("step_2/zoom_crop.png")).status_code == 404
    assert (await get("step_3/after.png")).status_code == 200


async def test_the_artifact_route_serves_everything_in_a_run_with_no_secret(run: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "other-config"))  # an empty vault
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    async with _client() as client:
        for name in ("before.png", "after.png"):
            response = await client.get("/observer/api/artifact", params={"path": str(run / "step_1" / name)}, headers={"X-API-Key": "s3cret"})
            assert response.status_code == 200


def test_the_front_door_step_dicts_mask_the_stored_value_and_drop_a_secret_steps_screenshot(run: Path) -> None:
    _secret_run(run)
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=run.parent))
    steps = frontdoor._steps(loop, RUN_ID)
    assert SECRET not in json.dumps(steps)
    assert steps[0]["action"].startswith("type \"" + "x" * 70) and "[secret]" in steps[0]["action"]
    assert "[secret]" in steps[0]["why"] and "[secret]" in steps[0]["detail"] and "[secret]" in steps[0]["text"]
    assert "[secret]" in steps[2]["text"]
    assert steps[0]["screenshot"].endswith("after.png")
    assert steps[1]["screenshot"] is None  # the secret step
    assert steps[2]["screenshot"].endswith("after.png")  # the step after keeps its after-screen only


def test_the_observer_snapshot_masks_text_and_hides_a_secret_steps_image_paths(run: Path) -> None:
    _secret_run(run)
    snapshot = observer.load_run_snapshot(RUN_ID)
    assert SECRET not in json.dumps(snapshot)
    by_index = {step["step_index"]: step for step in snapshot["steps"]}
    assert "[secret]" in by_index[1]["plan"]["rationale"] and "[secret]" in by_index[1]["execution"]["detail"]
    assert "[secret]" in by_index[1]["execution"]["action"]["text"]
    assert by_index[1]["before_artifact_path"] and by_index[1]["after_artifact_path"]
    assert by_index[2]["before_artifact_path"] is None and by_index[2]["after_artifact_path"] is None
    assert by_index[3]["before_artifact_path"] is None and by_index[3]["after_artifact_path"]
    shown = [e["detail"] for e in snapshot["event_log"] if e["event"] == "screenshot_captured"]
    assert shown[0] is not None and shown[1] is None and shown[2] is None


def _video(tmp_path: Path) -> Path:
    video = tmp_path / "browser" / RUN_ID / "session_video" / "run.webm"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"video")
    return video


def test_the_session_video_of_a_run_with_a_secret_is_refused_and_not_listed(run: Path, tmp_path: Path) -> None:
    _secret_run(run)
    video = _video(tmp_path)
    state = AgentState(run_id=RUN_ID, intent="x", status=RunStatus.SUCCEEDED, step_count=3, artifact_paths=[str(video)])
    (run / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
    assert observer.artifact_is_secret(video) is True
    assert observer.load_run_snapshot(RUN_ID)["run"]["session_video_path"] is None


def test_the_session_video_of_a_run_with_no_secret_is_served_and_listed(run: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "other-config"))  # an empty vault
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    video = _video(tmp_path)
    state = AgentState(run_id=RUN_ID, intent="x", status=RunStatus.SUCCEEDED, step_count=1, artifact_paths=[str(video)])
    (run / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
    assert observer.artifact_is_secret(video) is False
    assert observer.load_run_snapshot(RUN_ID)["run"]["session_video_path"] == str(video)


def test_the_session_video_is_refused_when_the_secrets_cannot_be_read(run: Path, tmp_path: Path, monkeypatch) -> None:
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    video = _video(tmp_path)

    def broken(*args, **kwargs):
        raise vault.SecretError("unreadable")

    monkeypatch.setattr(vault, "stored_secret_values", broken)
    assert observer.artifact_is_secret(video) is True


async def test_the_report_and_status_mask_the_failure_detail_and_pause_text(run: Path, monkeypatch) -> None:
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    failed = AgentState(run_id=RUN_ID, intent="x", status=RunStatus.FAILED, step_count=1, failure_detail=f"page said {SECRET}")
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=run.parent))

    async def require(run_id: str, *, drive: bool = True):
        return loop, failed

    async def settle(run_id: str) -> None:
        return None

    monkeypatch.setattr(frontdoor, "_require_run", require)
    monkeypatch.setattr(frontdoor, "settle_run", settle)
    report = await frontdoor.build_report(RUN_ID)
    assert SECRET not in json.dumps(report, default=str) and "[secret]" in report["failure_detail"]
    assert SECRET not in frontdoor.format_report(report)

    waiting = AgentState(run_id=RUN_ID, intent="x", status=RunStatus.WAITING_FOR_USER, step_count=1, hitl_message=f"enter {SECRET}?")
    assert "[secret]" in frontdoor._waiting(loop, waiting)["reason"]
    assert SECRET not in frontdoor._waiting(loop, waiting)["reason"]


def test_the_run_route_and_the_observer_current_url_are_masked(run: Path, monkeypatch) -> None:
    from unittest.mock import AsyncMock, patch

    from fastapi.testclient import TestClient

    client = TestClient(app)
    paused = AgentState(run_id=RUN_ID, intent="x", status=RunStatus.WAITING_FOR_USER, step_count=1, hitl_message=f"type {SECRET}")
    with (
        patch("operon.api.routes.browser.get_agent_loop") as get_loop,
        patch("operon.api.routes.browser.efficiency_for_response", new=AsyncMock(return_value=None)),
    ):
        get_loop.return_value.run_store.get_run = AsyncMock(return_value=paused)
        body = client.get(f"/run/{RUN_ID}").json()
    assert SECRET not in json.dumps(body) and "[secret]" in body["hitl_message"]

    _secret_run(run)

    class _Executor:
        async def current_url_for_run(self, requested_run_id: str) -> str | None:
            return f"https://example.com/?token={SECRET}"

    with patch("operon.api.routes.observer._executor_of_run", return_value=_Executor()):
        shown = client.get(f"/observer/api/run/{RUN_ID}").json()
    assert SECRET not in json.dumps(shown) and "[secret]" in shown["run"]["current_url"]


def _unreadable_secret(tmp_path: Path, monkeypatch) -> None:
    """A real stored secret that cannot be read: its file is not valid UTF-8 (no mock of the vault reader)."""
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "broken-config"))  # a vault with only this entry
    folder = vault.vault_dir()
    folder.mkdir(parents=True)
    (folder / "broken.secret").write_bytes(b"\xff\xfe\x80")
    assert vault.stored_secret_values() == []  # the default read skips it
    with pytest.raises(vault.SecretError):
        vault.stored_secret_values(strict=True)


def test_a_run_with_no_secret_step_is_withheld_when_a_stored_secret_is_unreadable(run: Path, tmp_path: Path, monkeypatch) -> None:
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    video = _video(tmp_path)
    state = AgentState(run_id=RUN_ID, intent="x", status=RunStatus.SUCCEEDED, step_count=1, artifact_paths=[str(video)])
    (run / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
    _unreadable_secret(tmp_path, monkeypatch)
    assert observer.artifact_is_secret(video) is True
    assert observer.artifact_is_secret(run / "step_1" / "after.png") is True
    assert observer.load_run_snapshot(RUN_ID)["run"]["session_video_path"] is None


def test_a_snapshot_with_an_unreadable_secret_holds_no_free_text(run: Path, tmp_path: Path, monkeypatch) -> None:
    leak = "leak-me-7731"
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    state = AgentState(
        run_id=RUN_ID, intent=f"use {leak}", status=RunStatus.FAILED, step_count=1,
        failure_detail=f"page said {leak}", current_subgoal=f"enter {leak}", benchmark=f"bench {leak}",
        hitl_message=f"type {leak}", progress_state={"recent_failures": [f"bad {leak}"], "completed_subgoals": [leak]},
    )
    (run / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
    _unreadable_secret(tmp_path, monkeypatch)
    snapshot = observer.load_run_snapshot(RUN_ID)
    assert leak not in json.dumps(snapshot)
    assert snapshot["run"]["status"] == "failed" and snapshot["run"]["run_id"] == RUN_ID
    assert snapshot["steps"] == [] and snapshot["current_step"] is None
    assert snapshot["progress_state"]["recent_failures"] == []

# KAN-422: the artifact route and the run lists follow the export and mask_for_api.

SECRET_INTENT = f"log in to the bank with {SECRET}"
SECRET_URL = f"https://bank.example/?token={SECRET}"


def _save_state(run: Path, **fields) -> AgentState:
    values = {"run_id": RUN_ID, "intent": SECRET_INTENT, "status": RunStatus.SUCCEEDED, "step_count": 3, "start_url": SECRET_URL}
    state = AgentState(**{**values, **fields})
    (run / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
    return state


async def _artifact(run: Path, name: str) -> httpx.Response:
    async with _client() as client:
        return await client.get("/observer/api/artifact", params={"path": str(run / name)}, headers={"X-API-Key": "s3cret"})


async def test_the_artifact_route_masks_text_and_json_of_a_run_with_a_secret(run: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    _secret_run(run)
    (run / "step_2" / "perception_raw.txt").write_text(f"the page says {SECRET}", encoding="utf-8")
    (run / "step_2" / "notes.json").write_text(json.dumps({"seen": f"value {SECRET}", "n": 1}), encoding="utf-8")
    (run / "step_2" / "events.jsonl").write_text(json.dumps({"line": SECRET}) + "\n", encoding="utf-8")
    before = sorted(p.name for p in (run / "step_2").iterdir())

    text = await _artifact(run, "step_2/perception_raw.txt")
    assert text.status_code == 200 and SECRET not in text.text and "[secret]" in text.text
    as_json = await _artifact(run, "step_2/notes.json")
    assert as_json.status_code == 200 and SECRET not in as_json.text and as_json.json()["n"] == 1
    as_jsonl = await _artifact(run, "step_2/events.jsonl")
    assert as_jsonl.status_code == 200 and SECRET not in as_jsonl.text
    log = await _artifact(run, "run.jsonl")
    assert log.status_code == 200 and SECRET not in log.text
    # the cleaned bytes are returned; nothing is written into the run folder, and the file on disk is untouched
    assert sorted(p.name for p in (run / "step_2").iterdir()) == before
    assert SECRET in (run / "step_2" / "perception_raw.txt").read_text(encoding="utf-8")


async def test_the_artifact_route_refuses_a_binary_the_export_drops_in_a_run_with_a_secret(run: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    _secret_run(run)
    (run / "step_1" / "blob.bin").write_bytes(b"\x00\x01" + SECRET.encode())
    assert (await _artifact(run, "step_1/blob.bin")).status_code == 404
    assert (await _artifact(run, "step_2/before.png")).status_code == 404  # the KAN-409 image refusal stays
    assert (await _artifact(run, "step_1/after.png")).content == b"after"


async def test_the_artifact_route_serves_text_and_binary_unchanged_in_a_run_with_no_secret(run: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "other-config"))  # an empty vault
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    (run / "step_1" / "perception_raw.txt").write_text("a plain page", encoding="utf-8")
    (run / "step_1" / "blob.bin").write_bytes(b"\x00\x01data")
    text = await _artifact(run, "step_1/perception_raw.txt")
    assert text.status_code == 200 and text.text == "a plain page"
    blob = await _artifact(run, "step_1/blob.bin")
    assert blob.status_code == 200 and blob.content == b"\x00\x01data"


async def test_the_artifact_route_serves_no_raw_text_when_a_stored_secret_cannot_be_read(run: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    leak = "leak-me-7731"
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    (run / "step_1" / "perception_raw.txt").write_text(f"the page says {leak}", encoding="utf-8")
    (run / "step_1" / "blob.bin").write_bytes(b"\x00\x01")
    _unreadable_secret(tmp_path, monkeypatch)
    assert (await _artifact(run, "step_1/perception_raw.txt")).status_code == 404
    assert (await _artifact(run, "step_1/blob.bin")).status_code == 404


def _assert_no_raw_intent(shown: object) -> None:
    dumped = json.dumps(shown, default=str)
    assert SECRET not in dumped


def test_list_runs_masks_the_intent_and_keeps_a_plain_one(run: Path, tmp_path: Path, monkeypatch) -> None:
    _save_state(run)
    runs = observer.list_runs()
    _assert_no_raw_intent(runs)
    assert runs[0]["intent"] == f"log in to the bank with {vault.REDACTED}"
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "other-config"))  # an empty vault
    assert observer.list_runs()[0]["intent"] == SECRET_INTENT


async def test_run_status_masks_the_intent(run: Path, monkeypatch) -> None:
    state = _save_state(run)
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=run.parent))

    async def require(run_id: str, *, drive: bool = True):
        return loop, state

    monkeypatch.setattr(frontdoor, "_require_run", require)
    status = await frontdoor.run_status(RUN_ID)
    _assert_no_raw_intent(status)
    assert status["intent"] == f"log in to the bank with {vault.REDACTED}"


async def test_build_report_masks_the_intent_and_start_url(run: Path, monkeypatch) -> None:
    shown = [_save_state(run)]
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=run.parent))

    async def require(run_id: str, *, drive: bool = True):
        return loop, shown[0]

    async def settle(run_id: str) -> None:
        return None

    monkeypatch.setattr(frontdoor, "_require_run", require)
    monkeypatch.setattr(frontdoor, "settle_run", settle)
    report = await frontdoor.build_report(RUN_ID)
    _assert_no_raw_intent(report)
    _assert_no_raw_intent(frontdoor.format_report(report))
    assert report["intent"] == f"log in to the bank with {vault.REDACTED}"
    assert "[secret]" in report["start_url"]
    # a run with no start_url keeps None
    shown[0] = _save_state(run, start_url=None)
    assert (await frontdoor.build_report(RUN_ID))["start_url"] is None


def test_recent_runs_and_interrupted_runs_mask_the_intent(run: Path, monkeypatch) -> None:
    from operon.models.common import StopReason

    monkeypatch.setenv("OPERON_CHECKPOINTS", "on")
    _save_state(run, status=RunStatus.WAITING_FOR_USER, stop_reason=StopReason.INTERRUPTED)
    recent = frontdoor.recent_runs(root=run.parent)
    interrupted = frontdoor.interrupted_runs(run.parent)
    assert recent and interrupted  # the interrupted listing must hold the run, or the check below proves nothing
    _assert_no_raw_intent([recent, interrupted])
    assert recent[0]["intent"] == interrupted[0]["intent"] == f"log in to the bank with {vault.REDACTED}"


def test_the_usage_view_masks_the_intent_and_keeps_a_plain_one(run: Path, tmp_path: Path, monkeypatch) -> None:
    from operon.api.run_usage import usage_dashboard

    _save_state(run)
    shown = usage_dashboard()
    _assert_no_raw_intent(shown)
    assert shown["runs"][0]["intent"] == f"log in to the bank with {vault.REDACTED}"
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "other-config"))  # an empty vault
    assert usage_dashboard()["runs"][0]["intent"] == SECRET_INTENT


def test_the_run_lists_hold_no_intent_when_a_stored_secret_cannot_be_read(run: Path, tmp_path: Path, monkeypatch) -> None:
    from operon.api.run_usage import usage_dashboard

    _save_state(run, intent="use leak-me-7731")
    _unreadable_secret(tmp_path, monkeypatch)
    assert observer.list_runs()[0]["intent"] == ""
    assert frontdoor.recent_runs(root=run.parent)[0]["intent"] == ""
    assert usage_dashboard()["runs"][0]["intent"] == ""
