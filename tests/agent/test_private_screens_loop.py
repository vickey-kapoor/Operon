"""KAN-552: a step that shows something private is marked, hidden from exports, and deleted when the run ends."""

from __future__ import annotations

import asyncio
from pathlib import Path
from zipfile import ZipFile

import pytest

from operon.api.run_export import effective_secret_steps, write_clean_zip
from operon.core import secret_text
from operon.models.common import StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.store.background_writer import bg_writer
from tests.executor.test_browser_native_more_actions import _executor
from tests.executor.test_typed_field_secrets import CARD, WORD, _focused_page
from tests.fixtures.frontdoor import build_loop


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    monkeypatch.setenv("OPERON_BROWSER_ARTIFACTS_ROOT", str(tmp_path / "browser"))


def _write(*paths: Path) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x89PNG\0")


@pytest.mark.asyncio
async def test_a_password_step_is_hidden_from_the_zip_and_deleted_at_run_end(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    action = AgentAction(action_type=ActionType.TYPE, text=WORD, x=5, y=5)
    loop, _ = build_loop(monkeypatch, runs, [action])
    executor = _executor(tmp_path, _focused_page(True))
    executor.set_current_run_id = lambda _run_id: None
    loop.executor = loop.executor_adapter = executor
    record = loop.run_store.create_run("Fill in the form")
    record.max_steps = 1
    run_dir = runs / record.run_id

    await loop.step_run(StepRequest(run_id=record.run_id))
    await bg_writer.flush()

    assert (run_dir / "step_1" / "private_screen").is_file()
    private = [run_dir / "step_1" / "before.png", run_dir / "step_1" / "after.png", run_dir / "step_2" / "before.png"]
    recordings = [run_dir / "run_recording.mp4", tmp_path / "browser" / record.run_id / "session_video" / "session.webm"]
    kept = [run_dir / "step_2" / "after.png", run_dir / "files" / "mine.png"]
    _write(*private, *recordings, *kept)
    assert effective_secret_steps(run_dir) == {1, 2}  # step 2 has no log row yet, so it is hidden too
    write_clean_zip(run_dir, tmp_path / "clean.zip")
    with ZipFile(tmp_path / "clean.zip") as bundle:
        images = {name for name in bundle.namelist() if name.endswith(".png")}
    assert images == set()
    assert all(path.exists() for path in private + recordings)  # the run can still go on

    await loop.step_run(StepRequest(run_id=record.run_id))  # over the step limit: the run ends

    assert not any(path.exists() for path in private + recordings)
    assert all(path.exists() for path in kept)


@pytest.mark.parametrize(
    "action",
    [
        AgentAction(action_type=ActionType.TYPE, text=CARD, x=5, y=5),
        AgentAction(
            action_type=ActionType.BATCH,
            actions=[
                AgentAction(action_type=ActionType.CLICK, x=1, y=1),
                AgentAction(action_type=ActionType.TYPE, text=f"card {CARD}", x=5, y=5),
            ],
        ),
    ],
    ids=["type", "batch"],
)
@pytest.mark.asyncio
async def test_a_typed_card_number_marks_the_step(monkeypatch, tmp_path: Path, action: AgentAction) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [action])
    run_id = loop.run_store.create_run("Pay").run_id

    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    assert effective_secret_steps(tmp_path / run_id) == {1}


@pytest.mark.asyncio
async def test_ordinary_text_marks_nothing(monkeypatch, tmp_path: Path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [AgentAction(action_type=ActionType.TYPE, text="hello", x=5, y=5)])
    run_id = loop.run_store.create_run("Say hello").run_id

    await loop.step_run(StepRequest(run_id=run_id))

    assert not list(tmp_path.rglob("private_screen"))


@pytest.mark.asyncio
async def test_a_registration_in_a_child_task_or_thread_marks_the_step(tmp_path: Path) -> None:
    async def register(value: str) -> None:
        secret_text.register_typed_secret(value)

    with secret_text.step_folder_scope(str(tmp_path / "step_1")):
        await asyncio.wait_for(register("{{secret:NAME}}"), 1)  # a placeholder marks too
    with secret_text.step_folder_scope(str(tmp_path / "step_2")):
        await asyncio.to_thread(secret_text.register_typed_secret, "  ")
    secret_text.register_typed_secret("outside any step")

    assert sorted(p.parent.name for p in tmp_path.rglob("private_screen")) == ["step_1", "step_2"]
