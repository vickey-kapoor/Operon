"""Files or a folder through the API (KAN-397): refusals, the saved run, the download and the routes."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from operon.agent import task_files
from operon.agent.loop import AgentLoop, RunStartFailed
from operon.api import frontdoor
from operon.api.server import create_app
from operon.core import vault
from operon.core.runtime import current_runtime
from operon.models.common import RunTaskRequest
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.store.run_store import FileBackedRunStore

_KEY = "task-files-test-key-0123456789abcdef"
_DATA = base64.b64encode(b"private,numbers\n1,2\n").decode()
_FILES = [{"name": "data.csv", "data": _DATA}]


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)
    (tmp_path / "work").mkdir()
    (tmp_path / "runs").mkdir()
    return tmp_path / "runs"


def _loop(root: Path) -> AgentLoop:
    return AgentLoop(
        capture_service=MagicMock(), perception_service=MagicMock(), run_store=FileBackedRunStore(root),
        policy_service=MagicMock(), executor=SimpleNamespace(), verifier_service=MagicMock(),
        recovery_manager=MagicMock(),
    )


def _no_runs(runs: Path) -> bool:
    return not [p for p in runs.iterdir() if p.is_dir()]


def _post_each_route(client: TestClient, extra: dict) -> list:
    return [
        client.post("/app/api/runs", json={"intent": "x", **extra}),
        client.post("/run-task", json={"intent": "x", **extra}),
        client.post("/desktop/run-task", json={"intent": "x", **extra}),
    ]


@pytest.fixture
def nothing_starts(monkeypatch: pytest.MonkeyPatch):
    """Fails the test if a refused start brings up a browser, a loop or a desktop."""
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "false")
    started = AsyncMock(side_effect=AssertionError("something was started"))
    boom = MagicMock(side_effect=AssertionError("something was started"))
    with (
        patch("operon.api.dependencies.ensure_cdp_ready", started),
        patch("operon.api.routes.browser.ensure_cdp_ready", started),
        patch("operon.api.runtime.loops.ensure_desktop_provider", started),
        patch("operon.api.runtime.loops.get_agent_loop", boom),
        patch("operon.api.runtime.loops.get_desktop_agent_loop", boom),
        patch("operon.api.routes.browser.get_agent_loop", boom),
        patch("operon.api.routes.desktop.get_desktop_agent_loop", boom),
    ):
        yield


def _refused(responses: list, status: int, words: str) -> None:
    for response in responses:
        assert response.status_code == status, response.text
        assert words in response.json()["detail"]


def test_refused_when_the_setting_is_off(runs, nothing_starts, monkeypatch) -> None:
    monkeypatch.delenv("OPERON_TASK_FILES")
    _refused(_post_each_route(TestClient(create_app()), {"files": _FILES}), 400, "OPERON_TASK_FILES")
    assert _no_runs(runs)


@pytest.mark.parametrize(
    ("setting", "value", "extra"),
    [
        ("OPERON_BROWSER_BACKEND", "model", {"files": _FILES}),
        ("OPERON_TOOLS", "off", {"files": _FILES}),
        ("OPERON_TOOLS", "list_dir", {"files": _FILES}),
        ("OPERON_TOOLS", "read_file", {"work_folder": "work"}),
    ],
)
def test_refused_when_the_model_cannot_read(runs, nothing_starts, monkeypatch, setting, value, extra) -> None:
    monkeypatch.setenv(setting, value)
    if setting == "OPERON_BROWSER_BACKEND":
        monkeypatch.setenv("OPERON_DESKTOP_BACKEND", value)
    if "work_folder" in extra:
        extra = {"work_folder": str(runs.parent / "work")}
    _refused(_post_each_route(TestClient(create_app()), extra), 400, "cannot read files")
    assert _no_runs(runs)


def test_refused_for_a_desktop_on_another_machine_without_starting_it(runs, nothing_starts, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_ENVIRONMENT", "linux-container")
    client = TestClient(create_app())
    with patch("operon.environments.linux_container.LinuxContainerProvider.start", side_effect=AssertionError):
        for response in (
            client.post("/app/api/runs", json={"intent": "x", "environment": "desktop", "files": _FILES}),
            client.post("/desktop/run-task", json={"intent": "x", "files": _FILES}),
        ):
            assert response.status_code == 400 and "another machine" in response.json()["detail"]
    assert _no_runs(runs)


@pytest.mark.parametrize(
    ("extra", "status", "words"),
    [
        ({"files": [{"name": "a", "data": "!!"}]}, 400, "bad base64"),
        ({"files": _FILES, "work_folder": "/tmp/x"}, 400, "not both"),
        ({"work_folder": "//server/share"}, 400, "network"),
    ],
)
def test_bad_inputs_are_refused_before_a_run_exists(runs, nothing_starts, extra, status, words) -> None:
    _refused(_post_each_route(TestClient(create_app()), extra), status, words)
    assert _no_runs(runs)


def test_too_big_is_413(runs, nothing_starts, monkeypatch) -> None:
    monkeypatch.setattr(task_files, "MAX_TOTAL_BYTES", 4)
    _refused(_post_each_route(TestClient(create_app()), {"files": _FILES}), 413, "over")
    assert _no_runs(runs)


@pytest.mark.parametrize("route", ["/app/api/runs", "/run-task", "/desktop/run-task"])
def test_a_started_upload_is_decoded_twice_at_most(runs, monkeypatch, route: str) -> None:
    """Once to refuse a bad one before anything starts, once to save it."""
    loop = _loop(runs)
    decoded: list[str] = []
    decode = base64.b64decode

    def counting(data, *args, **kwargs):
        if data == _DATA:
            decoded.append(data)
        return decode(data, *args, **kwargs)

    monkeypatch.setattr(base64, "b64decode", counting)
    with (
        patch.object(frontdoor, "_loop_for_environment", return_value=loop),
        patch("operon.api.routes.browser.get_agent_loop", return_value=loop),
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=loop),
        patch("operon.api.runtime.loops.ensure_desktop_provider", AsyncMock()),
    ):
        response = TestClient(create_app()).post(route, json={"intent": "x", "files": _FILES})
    assert response.status_code == 202, response.text
    assert len(decoded) == 2


async def test_files_are_saved_before_the_planner(runs) -> None:
    loop = _loop(runs)
    seen: list[list[str]] = []

    async def plan(record) -> None:
        seen.append([Path(p).read_text(encoding="utf-8") for p in record.task_files])

    loop._write_plan = plan
    response = await loop.start_run(RunTaskRequest(intent="x", files=_FILES))
    assert seen == [["private,numbers\n1,2\n"]]
    saved = await FileBackedRunStore(runs).get_run(response.run_id)
    assert saved is not None
    assert saved.task_files == [str(runs.resolve() / response.run_id / "files" / "data.csv")]


async def test_a_failed_save_fails_the_start(runs) -> None:
    with patch.object(task_files, "save_files", side_effect=OSError("disk full")), pytest.raises(RunStartFailed):
        await _loop(runs).start_run(RunTaskRequest(intent="x", files=_FILES))


async def test_a_resumed_run_keeps_its_files_and_folder(runs) -> None:
    work = runs.parent / "work"
    first = await _loop(runs).start_run(RunTaskRequest(intent="x", work_folder=str(work)))
    after_restart = _loop(runs)
    state = await after_restart.run_store.get_run(first.run_id)
    assert state is not None and state.work_folder == str(work.resolve())

    def gate(path: Path) -> str | None:
        action = AgentAction(action_type=ActionType.TOOL, tool="read_file", tool_args={"path": str(path)})
        decision = PolicyDecision(action=action, rationale="r", confidence=0.9, active_subgoal="s")
        return after_restart._pre_execution_gate_text(
            decision, intent=state.intent, run_id=state.run_id, work_folder=state.work_folder
        )

    assert gate(work / "a.txt") is None
    assert "Blocked" in (gate(runs.parent / "a.txt") or "")


async def test_status_names_the_files_and_the_folder(runs, monkeypatch) -> None:
    loop = _loop(runs)
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(current_runtime(), "desktop_loop", None)
    with patch.object(frontdoor, "_loop_for_environment", return_value=loop):
        status = await frontdoor.start_task(frontdoor.FrontDoorTask(intent="x", files=_FILES), auto_run=False)
        assert status["files"] == ["data.csv"] and status["work_folder"] is None
        folder = frontdoor.FrontDoorTask(intent="x", work_folder=str(runs.parent / "work"))
        status = await frontdoor.start_task(folder, auto_run=False)
        assert status["files"] == [] and status["work_folder"] == str((runs.parent / "work").resolve())


async def test_the_download_drops_the_files_and_the_observer_refuses_them(runs) -> None:
    response = await _loop(runs).start_run(RunTaskRequest(intent="x", files=_FILES))
    run_dir = runs / response.run_id
    client = TestClient(create_app())

    cleaned = ZipFile(io.BytesIO(client.get(f"/observer/api/export/{response.run_id}").content))
    name = f"runs/{response.run_id}/files/data.csv"
    assert name not in cleaned.namelist()
    dropped = json.loads(cleaned.read("export_manifest.json"))["dropped"]
    assert {"file": name, "reason": "a file you gave this task; it may hold private data"} in dropped
    assert "text the model read from it stays in the log" in json.loads(cleaned.read("export_manifest.json"))["note"]
    raw = ZipFile(io.BytesIO(client.get(f"/observer/api/export/{response.run_id}?raw=true").content))
    assert name in raw.namelist()

    def fetch(path: Path) -> int:
        return client.get("/observer/api/artifact", params={"path": str(path)}).status_code

    assert fetch(run_dir / "state.json") == 200
    assert fetch(run_dir / "files" / "data.csv") == 404


def test_the_setting_and_folder_routes(runs, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", _KEY)
    monkeypatch.delenv("OPERON_ALLOW_UNAUTHENTICATED", raising=False)
    client = TestClient(create_app())
    headers = {"X-API-Key": _KEY}
    for path in ("/app/api/task-files", "/app/api/folders"):
        assert client.get(path).status_code == 401
    assert client.get("/app/api/task-files", headers=headers).json() == {
        "on": True, "max_files": 10, "max_bytes": 20 * 1024 * 1024,
    }
    listing = client.get("/app/api/folders", params={"path": str(runs.parent)}, headers=headers)
    assert listing.status_code == 200 and "work" in listing.json()["folders"]
    refused = client.get("/app/api/folders", params={"path": "//server/share"}, headers=headers)
    assert refused.status_code == 400 and "network" in refused.json()["detail"]
    monkeypatch.setenv("OPERON_TASK_FILES", "off")
    assert client.get("/app/api/task-files", headers=headers).json()["on"] is False
    assert client.get("/app/api/folders", headers=headers).status_code == 404


async def test_the_download_note_is_unchanged_without_files(runs) -> None:
    response = await _loop(runs).start_run(RunTaskRequest(intent="x"))
    client = TestClient(create_app())
    cleaned = ZipFile(io.BytesIO(client.get(f"/observer/api/export/{response.run_id}").content))
    assert "stays in the log" not in json.loads(cleaned.read("export_manifest.json"))["note"]


async def test_the_download_note_is_said_for_a_work_folder(runs) -> None:
    work = runs.parent / "work"
    response = await _loop(runs).start_run(RunTaskRequest(intent="x", work_folder=str(work)))
    client = TestClient(create_app())
    cleaned = ZipFile(io.BytesIO(client.get(f"/observer/api/export/{response.run_id}").content))
    assert "stays in the log" in json.loads(cleaned.read("export_manifest.json"))["note"]


async def test_a_secret_in_a_dropped_file_name_is_not_in_the_cleaned_export(runs, monkeypatch) -> None:
    stored = "hunter2-Zebra-Quartz-77"
    monkeypatch.setattr(vault, "stored_secret_values", lambda strict=False: [stored])
    files = [{"name": f"a {stored}.csv", "data": _DATA}]
    response = await _loop(runs).start_run(RunTaskRequest(intent="x", files=files))
    content = TestClient(create_app()).get(f"/observer/api/export/{response.run_id}").content
    cleaned = ZipFile(io.BytesIO(content))
    for name in cleaned.namelist():
        assert stored not in name
        assert stored.encode() not in cleaned.read(name), name
    dropped = json.loads(cleaned.read("export_manifest.json"))["dropped"]
    assert f"runs/{response.run_id}/files/a {vault.REDACTED}.csv" in [row["file"] for row in dropped]


def test_a_refusal_at_the_start_itself_keeps_its_status_on_every_route(runs, monkeypatch) -> None:
    """The files can stop being usable between the route's check and the start."""
    loop = _loop(runs)
    monkeypatch.setattr(task_files, "MAX_TOTAL_BYTES", 4)
    with (
        patch.object(frontdoor, "check_task_files", AsyncMock()),
        patch.object(frontdoor, "_loop_for_environment", return_value=loop),
        patch("operon.api.routes.browser.get_agent_loop", return_value=loop),
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=loop),
        patch("operon.api.runtime.loops.ensure_desktop_provider", AsyncMock()),
    ):
        client = TestClient(create_app(), raise_server_exceptions=False)
        _refused(_post_each_route(client, {"files": _FILES}), 413, "over")
    assert _no_runs(runs)
