"""OPERON_WORK_FOLDER (KAN-563): file actions use only the work folder and the run's own folder."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from operon.agent import task_files
from operon.agent.loop import AgentLoop
from operon.agent.policy.file_guard import blocked_file_path
from operon.agent.tools.runner import ToolRunner
from operon.api.server import create_app
from operon.core.settings import get_settings
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.store.run_store import FileBackedRunStore
from tests.agent.test_loop_file_guard import _loop as _stub_loop
from tests.fixtures.pdfs import pdf_bytes


@pytest.fixture
def dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    for name in ("OPERON_ALLOWED_FILE_ROOTS", "OPERON_TASK_FILES", "OPERON_WORK_FOLDER", "OPERON_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)
    made = SimpleNamespace(**{name: tmp_path.resolve() / name for name in ("work", "other", "run", "runs")})
    for folder in vars(made).values():
        folder.mkdir()
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(made.runs))
    return made


def _tool(name: str, path: Path | str) -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool=name, tool_args={"path": str(path)})


def _text(action_type: ActionType, path: Path | str) -> AgentAction:
    return AgentAction(action_type=action_type, text=str(path), x=1, y=1, selector="main")


def _file_actions(path: Path) -> list[AgentAction]:
    return [
        *(_tool(name, path) for name in ("read_file", "list_dir", "write_file")),
        *(_text(kind, path) for kind in (ActionType.READ_TEXT, ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE)),
    ]


def _blocked(action: AgentAction, dirs: SimpleNamespace, intent: str = "x", work: Path | None = None) -> bool:
    return blocked_file_path(action, intent=intent, run_dir=dirs.run, work_folder=work) is not None


def test_only_the_work_folder_and_the_run_folder_are_open(dirs, monkeypatch) -> None:
    inside, outside = dirs.work / "a.txt", dirs.other / "a.txt"
    monkeypatch.setenv("OPERON_ALLOWED_FILE_ROOTS", str(dirs.other))
    intent = f"read {outside}"
    for action in _file_actions(outside):
        assert not _blocked(action, dirs, intent)  # off: a named path or an allowed root opens it

    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    for action in _file_actions(outside):
        assert _blocked(action, dirs, intent), action
    for action in _file_actions(inside)[:4]:  # the file tools and read_text
        assert not _blocked(action, dirs), action
    for action in _file_actions(dirs.run / "files" / "a.txt"):
        assert not _blocked(action, dirs), action


def test_an_upload_from_the_work_folder_must_also_be_named(dirs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    path = dirs.work / "cv.pdf"
    for kind in (ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE):
        assert _blocked(_text(kind, path), dirs)
        assert not _blocked(_text(kind, path), dirs, f"upload {path}")
        assert _blocked(_text(kind, dirs.other / "cv.pdf"), dirs, f"upload {dirs.other / 'cv.pdf'}")


def test_a_picked_folder_narrows_the_setting_and_never_leaves_it(dirs, monkeypatch) -> None:
    (dirs.work / "sub").mkdir()
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    narrow = dirs.work / "sub"
    assert not _blocked(_tool("read_file", narrow / "a"), dirs, work=narrow)
    assert _blocked(_tool("read_file", dirs.work / "a"), dirs, work=narrow)
    # A folder saved outside the ceiling (before the limit, or before it changed) opens nothing.
    assert _blocked(_tool("read_file", dirs.other / "a"), dirs, work=dirs.other)
    assert _blocked(_tool("read_file", dirs.work / "a"), dirs, work=dirs.other)
    assert not _blocked(_tool("read_file", dirs.run / "a"), dirs, work=dirs.other)
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work / "missing"))
    assert _blocked(_tool("read_file", narrow / "a"), dirs, work=narrow)


def test_a_retargeted_link_opens_nothing_the_run_never_had(dirs, monkeypatch) -> None:
    link = dirs.work.parent / "link"
    try:
        link.symlink_to(dirs.work, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks cannot be created here")
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(link))
    assert not _blocked(_tool("read_file", dirs.work / "a"), dirs, work=dirs.work)
    link.unlink()
    link.symlink_to(dirs.other, target_is_directory=True)
    for path in (dirs.other / "a", dirs.work / "a", link / "a"):
        assert _blocked(_tool("read_file", path), dirs, work=dirs.work), path
    assert not _blocked(_tool("read_file", dirs.run / "a"), dirs, work=dirs.work)
    assert not _blocked(_tool("read_file", link / "a"), dirs)  # no saved folder: the setting's
    loop, _ = _stub_loop("x", _tool("read_file", "/"), monkeypatch)
    message = _pause(loop, _tool("read_file", link / "a"), "x", work=dirs.work)
    assert "no longer inside OPERON_WORK_FOLDER" in message
    assert "Put the file in the work folder" not in message


def test_a_folder_cannot_be_uploaded(dirs, monkeypatch) -> None:
    folders = (dirs.work / "sub", dirs.run / "files")
    for folder in folders:
        folder.mkdir()
    intent = " ".join(f"upload {folder}" for folder in folders)
    loop, _ = _stub_loop("x", _tool("read_file", "/"), monkeypatch)
    for kind in (ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE):
        for folder in folders:
            assert not _blocked(_text(kind, folder), dirs, intent)  # off: as before
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    for kind in (ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE):
        for folder in folders:
            assert _blocked(_text(kind, folder), dirs, intent), (kind, folder)
    assert "is a folder" in _pause(loop, _text(ActionType.UPLOAD_FILE, folders[0]), intent)


@pytest.mark.parametrize("route", ["/app/api/runs", "/run-task", "/desktop/run-task"])
def test_a_picked_folder_outside_the_setting_is_refused(dirs, monkeypatch, route) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "false")
    started = AsyncMock(side_effect=AssertionError("something was started"))
    with (
        patch("operon.api.dependencies.ensure_cdp_ready", started),
        patch("operon.api.routes.browser.ensure_cdp_ready", started),
        patch("operon.api.runtime.loops.ensure_desktop_provider", started),
    ):
        response = TestClient(create_app()).post(route, json={"intent": "x", "work_folder": str(dirs.other)})
    assert response.status_code == 400, response.text
    assert "OPERON_WORK_FOLDER" in response.json()["detail"]
    assert not list(dirs.runs.glob("*/state.json"))


async def test_the_loop_keeps_a_picked_folder_inside_the_setting(dirs, monkeypatch) -> None:
    (dirs.work / "sub").mkdir()
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    with pytest.raises(task_files.TaskFilesError, match="OPERON_WORK_FOLDER"):
        await _real_loop(dirs.runs).start_run(RunTaskRequest(intent="x", work_folder=str(dirs.other)))
    assert not list(dirs.runs.iterdir())
    for picked in (dirs.work, dirs.work / "sub"):
        response = await _real_loop(dirs.runs).start_run(RunTaskRequest(intent="x", work_folder=str(picked)))
        saved = await FileBackedRunStore(dirs.runs).get_run(response.run_id)
        assert saved is not None and saved.work_folder == str(picked)


def test_read_text_and_uploads_are_judged_as_the_executor_opens_them(dirs, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(dirs.other.parent))
    monkeypatch.setenv("USERPROFILE", str(dirs.other.parent))
    path = "~/work/out.txt"
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    assert not _blocked(_tool("write_file", path), dirs, work=dirs.work)  # the tool does expand "~"
    # The executor does not expand "~": the file would land under the current folder.
    assert _blocked(_text(ActionType.READ_TEXT, path), dirs, work=dirs.work)
    # A file picker reads a relative path from its own folder, not ours.
    monkeypatch.chdir(dirs.work)
    assert _blocked(_text(ActionType.UPLOAD_FILE_NATIVE, "a.txt"), dirs, "upload a.txt")


def test_a_work_folder_that_cannot_be_used_leaves_only_the_run_folder(dirs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_ALLOWED_FILE_ROOTS", str(dirs.work))
    assert not _blocked(_tool("read_file", dirs.work / "a"), dirs)
    for bad in (str(dirs.work.parent / "missing"), str(Path.home()), "relative"):
        monkeypatch.setenv("OPERON_WORK_FOLDER", bad)
        assert _blocked(_tool("read_file", dirs.work / "a"), dirs), bad
        assert not _blocked(_tool("read_file", dirs.run / "a"), dirs), bad


@pytest.mark.parametrize("environment", ["osworld", "waa"])
def test_a_benchmark_vm_ignores_the_setting(dirs, monkeypatch, environment) -> None:
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    action = _tool("read_file", dirs.other / "a")
    assert _blocked(action, dirs, f"read {dirs.other / 'a'}")
    monkeypatch.setenv("OPERON_ENVIRONMENT", environment)
    assert get_settings().file_limit_folder == ""
    assert not _blocked(action, dirs, f"read {dirs.other / 'a'}")


def _pause(loop: AgentLoop, action: AgentAction, intent: str, work: Path | None = None) -> str:
    decision = PolicyDecision(action=action, rationale="r", confidence=0.9, active_subgoal="s")
    return loop._pre_execution_gate_text(
        decision, intent=intent, run_id="run-1", work_folder=str(work) if work else None
    ) or ""


def test_the_pause_says_why_and_never_suggests_a_way_around(dirs, monkeypatch) -> None:
    loop, _ = _stub_loop("x", _tool("read_file", "/"), monkeypatch)
    outside = _pause(loop, _tool("read_file", dirs.other / "a"), "x")
    assert "OPERON_ALLOWED_FILE_ROOTS" in outside  # off: the message as before
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    outside = _pause(loop, _tool("read_file", dirs.other / "a"), "x")
    assert outside.startswith("Blocked read_file: ") and "outside the work folder and the run's own folder" in outside
    unnamed = _pause(loop, _text(ActionType.UPLOAD_FILE, dirs.work / "a"), "x")
    assert "inside the work folder but not named in the task" in unnamed
    for message in (outside, unnamed):
        assert "OPERON_ALLOWED_FILE_ROOTS" not in message and "allow its folder" not in message


@pytest.mark.parametrize(("folder", "status"), [("work", RunStatus.RUNNING), ("other", RunStatus.WAITING_FOR_USER)])
async def test_a_step_runs_inside_the_folder_and_pauses_outside(dirs, monkeypatch, folder, status) -> None:
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    path = getattr(dirs, folder) / "article.txt"
    # Inside, no path needs naming. Outside, naming it (enough on its own before) does not help.
    intent = "save the article" if folder == "work" else f"save it to {path}"
    loop, executor = _stub_loop(intent, _text(ActionType.READ_TEXT, path), monkeypatch)
    response = await loop.step_run(StepRequest(run_id="run-1"))
    assert (response.status is RunStatus.WAITING_FOR_USER) == (status is RunStatus.WAITING_FOR_USER)
    assert executor.execute.called == (folder == "work")


def _real_loop(root: Path) -> AgentLoop:
    return AgentLoop(
        capture_service=MagicMock(), perception_service=MagicMock(), run_store=FileBackedRunStore(root),
        policy_service=MagicMock(), executor=SimpleNamespace(), verifier_service=MagicMock(),
        recovery_manager=MagicMock(),
    )


async def test_a_run_saves_the_folder_it_is_limited_to(dirs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    response = await _real_loop(dirs.runs).start_run(RunTaskRequest(intent="x"))
    saved = await FileBackedRunStore(dirs.runs).get_run(response.run_id)
    assert saved is not None and saved.work_folder == str(dirs.work)


async def test_the_loop_refuses_a_bad_folder_before_a_run_exists(dirs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work / "missing"))
    with pytest.raises(task_files.TaskFilesError, match="OPERON_WORK_FOLDER"):
        await _real_loop(dirs.runs).start_run(RunTaskRequest(intent="x"))
    assert not list(dirs.runs.iterdir())


@pytest.mark.parametrize("route", ["/app/api/runs", "/run-task", "/desktop/run-task"])
def test_a_bad_folder_is_refused_before_anything_starts(dirs, monkeypatch, route) -> None:
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work / "missing"))
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "false")
    started = AsyncMock(side_effect=AssertionError("something was started"))
    with (
        patch("operon.api.dependencies.ensure_cdp_ready", started),
        patch("operon.api.routes.browser.ensure_cdp_ready", started),
        patch("operon.api.runtime.loops.ensure_desktop_provider", started),
    ):
        response = TestClient(create_app()).post(route, json={"intent": "x"})
    assert response.status_code == 400, response.text
    assert "OPERON_WORK_FOLDER" in response.json()["detail"]
    assert not list(dirs.runs.glob("*/state.json"))


def test_the_model_and_the_checkers_are_told_the_folder(dirs, monkeypatch) -> None:
    state = SimpleNamespace(task_files=[], work_folder=str(dirs.work))
    assert task_files.task_files_note(state) == task_files.given_line(state) == ""
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    quoted = json.dumps(str(dirs.work), ensure_ascii=False)  # both quote the path, doubling Windows backslashes
    assert quoted in task_files.task_files_note(state)
    assert quoted in task_files.given_line(state)
    state.task_files = [str(dirs.run / "files" / "data.csv")]
    note, line = task_files.task_files_note(state), task_files.given_line(state)
    assert "data.csv" in note and quoted in note
    assert "data.csv" in line and quoted in line


async def test_read_file_returns_a_pdfs_text_with_task_files_off(dirs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(dirs.work))
    (dirs.work / "report.pdf").write_bytes(pdf_bytes("Total is 42"))
    result = await ToolRunner(("read_file",)).run("read_file", {"path": str(dirs.work / "report.pdf")})
    assert result.ok and "[page 1]\nTotal is 42" in result.output, result.output
