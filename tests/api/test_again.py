"""KAN-640: run an ended task again with changes. Offline: a real front door over a scripted loop."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from operon.agent.policy.file_guard import writes_run_record
from operon.api import again, frontdoor, scheduler
from operon.api.runtime import loops
from operon.api.server import app
from operon.core.runtime import current_runtime
from operon.core.settings import Settings
from operon.models import task_model
from operon.models.common import TaskFile
from operon.models.policy import ActionType, AgentAction
from operon.store.run_store import FileBackedRunStore
from tests.api.test_compare import _click, _done, _get, _Runs, costs, runs

__all__ = ["costs", "runs"]  # the fixtures of test_compare.py

_DATA = b"private,numbers\n1,2\n"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")  # a started run is not stepped by itself


async def _post(path: str, body: dict) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080") as client:
        return await client.post(path, json=body)


def _made(runs: _Runs) -> set[str]:
    return {folder.name for folder in runs.root.iterdir() if (folder / "state.json").is_file()}


async def _record(runs: _Runs, run_id: str):
    return await FileBackedRunStore(runs.root).get_run(run_id)  # a fresh view: what a restart reads


async def _again(runs: _Runs, run_id: str, **body) -> str:
    before = _made(runs)
    response = await _post(f"/app/api/runs/{run_id}/again", body)
    assert response.status_code == 202, response.text
    new = response.json()["run_id"]
    assert _made(runs) - before == {new}
    return new


async def _refused(runs: _Runs, run_id: str, words: str, status: int = 409, **body) -> None:
    before = _made(runs)
    response = await _post(f"/app/api/runs/{run_id}/again", body)
    assert response.status_code == status, response.text
    assert words in response.json()["detail"]
    assert _made(runs) == before


async def test_the_box_starts_nothing_and_start_makes_one_run_from_the_first(runs, costs) -> None:
    first = await runs.make(
        [_click(10, 20), _done()], intent="Find the hours", start_url="https://example.com/", max_steps=7,
        permission_mode="auto")
    costs[first] = 0.03
    before = _made(runs)

    box = (await _get(f"/app/api/runs/{first}/again")).json()

    assert _made(runs) == before
    assert "why_not" in box, box
    assert (box["why_not"], box["cost_usd"], box["limit_usd"], box["permission_mode"]) == (None, 0.03, 1.0, "auto")
    assert box["model"] and box["same_folder"] is False and box["cannot_repeat"] == []
    assert {"change_note", "batch_hint"} <= {row["id"] for row in box["rows"]}
    assert not {"task_files", "browser_profile_locked"} & {row["id"] for row in box["rows"]}

    new = await _again(runs, first, abilities={"batch_hint": True}, permission_mode="risky")

    record, old = await _record(runs, new), await _record(runs, first)
    assert (record.intent, record.start_url, record.max_steps, record.model) == (
        old.intent, old.start_url, 7, old.model)
    assert (record.permission_mode, record.compare_with, record.max_cost_usd) == ("risky", first, old.max_cost_usd)
    assert record.abilities["batch_hint"] is True
    assert (await _get(f"/app/api/runs/{new}")).json()["compare_with"] == first
    assert record.plan_review is None and record.follow_up_of is None


async def test_plan_first_and_a_follow_up_stay_as_the_first_run_had_them(runs) -> None:
    earlier = await runs.make([_done()], intent="Open the shop")
    first = await runs.make([_done()], steps=0, cancel=True, intent="Now buy it", follow_up_of=earlier,
                            review_plan=True)

    record = await _record(runs, await _again(runs, first))

    assert record.plan_review is not None and record.follow_up_of == earlier
    shutil.rmtree(runs.root / earlier)
    await _refused(runs, first, "no run", status=404)


async def test_same_as_the_first_run_holds_after_a_server_setting_changed(runs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CHANGE_NOTE", "on")
    monkeypatch.setenv("OPERON_INTENT_CHECK", "false")
    first = await runs.make([_done()])
    monkeypatch.setenv("OPERON_CHANGE_NOTE", "off")
    monkeypatch.setenv("OPERON_INTENT_CHECK", "true")

    box = (await _get(f"/app/api/runs/{first}/again")).json()
    record = await _record(runs, await _again(runs, first))

    assert {row["id"]: row["on"] for row in box["rows"]}["change_note"] is True
    assert record.abilities["change_note"] is True
    # A safety setting the owner turned on since stays on, and the box says so.
    assert box["cannot_repeat"] == ["Double-check risky steps"]
    assert "intent_check" not in record.abilities and _ran_with(runs, record.run_id, "intent_check") is True


def _ran_with(runs: _Runs, run_id: str, field: str):
    saved = json.loads((runs.root / run_id / "settings.json").read_text(encoding="utf-8"))
    return saved[Settings.env_names()[field]]


async def test_what_the_owner_turned_off_since_is_shown_and_not_brought_back_unsaid(
    runs, monkeypatch, tmp_path: Path,
) -> None:
    for name in ("OPERON_CHANGE_NOTE", "OPERON_BROWSER_PROFILE", "OPERON_TASK_FILES"):
        monkeypatch.setenv(name, "on")
    given = [TaskFile(name="data.csv", data=base64.b64encode(_DATA).decode())]
    first, with_files = await runs.make([_done()]), await runs.make([_done()], files=given)
    for name in ("OPERON_CHANGE_NOTE", "OPERON_BROWSER_PROFILE", "OPERON_TASK_FILES"):
        monkeypatch.setenv(name, "false")

    box = (await _get(f"/app/api/runs/{first}/again")).json()
    rows = {row["id"]: row for row in box["rows"]}

    # A task may switch this one on: the box shows it on and says the computer has it off now.
    assert (rows["change_note"]["on"], rows["change_note"]["off_now"]) == (True, True)
    # A task cannot switch this one on: said under "Cannot be repeated now".
    assert "browser_profile" not in rows and "Stay signed in" in " ".join(box["cannot_repeat"])
    new = await _again(runs, first)
    assert (await _record(runs, new)).abilities == {"change_note": True}
    assert _ran_with(runs, new, "browser_profile") is False
    off = await _again(runs, first, abilities={"change_note": False})
    assert _ran_with(runs, off, "change_note") is False
    # Files have no switch in the box, so they are not switched back on for it.
    await _refused(runs, with_files, "files or a folder is off", status=400)


async def test_the_safety_rules_of_a_start_apply_to_the_changes(runs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "false")
    first = await runs.make([_done()])

    await _refused(runs, first, "Stay signed in", status=400, abilities={"browser_profile": True})
    await _refused(runs, first, "Run commands", status=400, permission_mode="auto", abilities={"run_shell": True})
    await _refused(runs, first, "no ability", status=400, abilities={"everything": True})
    await _refused(runs, first, "does not offer", status=400, model="gemini-not-a-model")


async def test_a_double_press_starts_one_run(runs, monkeypatch) -> None:
    first = await runs.make([_done()])
    start, waiting, go = frontdoor.start_task, asyncio.Event(), asyncio.Event()

    async def slow(*args, **kwargs):
        waiting.set()
        await go.wait()
        return await start(*args, **kwargs)

    monkeypatch.setattr(frontdoor, "start_task", slow)
    before = _made(runs)
    one = asyncio.create_task(_post(f"/app/api/runs/{first}/again", {}))
    await asyncio.wait_for(waiting.wait(), 10)
    two = await _post(f"/app/api/runs/{first}/again", {})
    go.set()

    assert (two.status_code, two.json()["detail"]) == (409, again.BUSY)
    assert (await one).status_code == 202
    assert len(_made(runs) - before) == 1
    assert current_runtime().again_starting is False


@pytest.mark.parametrize("environment", ["browser", "desktop"])
async def test_another_task_running_is_refused(runs, monkeypatch, environment: str) -> None:
    first = await runs.make([_done()])
    build = again.build

    async def here(*args):
        task, _environment = await build(*args)
        return task, environment

    monkeypatch.setattr(again, "build", here)
    if environment == "browser":
        running = asyncio.get_running_loop().create_future()
        monkeypatch.setattr(current_runtime(), "runs", {"other": type("C", (), {"auto_run_task": running})()})
    else:
        monkeypatch.setattr(current_runtime(), "desktop_starts", 1)

    # KAN-645: a desktop task says what any desktop start says.
    await _refused(runs, first, frontdoor.DESKTOP_BUSY if environment == "desktop" else again.BUSY)
    assert scheduler._busy(environment) is True


async def test_uploaded_files_are_sent_again_only_unchanged(runs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    given = [TaskFile(name="data.csv", data=base64.b64encode(_DATA).decode())]
    first = await runs.make([_done()], files=given)
    saved = runs.root / first / "files" / "data.csv"
    # Why they are checked: the file guard lets a run write over its own uploaded files.
    write = AgentAction(
        action_type=ActionType.TOOL, tool="write_file", tool_args={"path": str(saved), "content": "x"})
    assert writes_run_record(write, run_dir=runs.root / first) is None

    new = await _again(runs, first)

    assert (runs.root / new / "files" / "data.csv").read_bytes() == _DATA
    assert (await _record(runs, new)).task_file_digests == (await _record(runs, first)).task_file_digests

    saved.write_bytes(_DATA.replace(b"1,2", b"9,9"))  # the same size
    await _refused(runs, first, "has changed")
    assert "has changed" in (await _get(f"/app/api/runs/{first}/again")).json()["why_not"]
    saved.write_bytes(_DATA * 3)
    await _refused(runs, first, "has changed")
    saved.unlink()
    await _refused(runs, first, "no longer on this computer")
    saved.write_bytes(_DATA)
    store = FileBackedRunStore(runs.root)
    record = await store.get_run(first)
    record.task_file_digests = []  # a run saved before they were recorded
    await store.save_state(record)
    runs.loop.run_store._runs.pop(first, None)
    await _refused(runs, first, "cannot check")


async def test_the_same_folder_is_used_and_a_gone_folder_is_refused(runs, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    folder = tmp_path.parent / f"{tmp_path.name}-work"
    folder.mkdir()
    first = await runs.make([_done()], work_folder=str(folder))

    assert (await _get(f"/app/api/runs/{first}/again")).json()["same_folder"] is True
    new = await _again(runs, first)
    assert (await _record(runs, new)).work_folder == str(folder.resolve())

    folder.rmdir()
    await _refused(runs, first, "folder", status=400)


@pytest.mark.parametrize(("change", "words"), [
    ({"from_phone": True}, "from a phone"),
    ({"benchmark": "osworld"}, "benchmark"),
    ({"intent": "Sign in with [secret]"}, "Type the task again"),
])
async def test_what_a_run_cannot_repeat_is_said_and_nothing_starts(runs, change: dict, words: str) -> None:
    first = await runs.make([_done()])
    store = runs.loop.run_store
    record = await store.get_run(first)
    for name, value in change.items():
        setattr(record, name, value)
    await store.save_state(record)

    assert words in (await _get(f"/app/api/runs/{first}/again")).json()["why_not"]
    await _refused(runs, first, words)


async def test_a_run_that_has_not_ended_is_refused(runs) -> None:
    first = await runs.make([_click(10, 20), _done()], steps=1)

    await _refused(runs, first, "has not ended")
    assert (await _get(f"/app/api/runs/{first}/again")).status_code == 409


async def test_no_dollar_limit_is_said(runs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_MAX_TASK_USD", "0")
    first = await runs.make([_done()])

    box = (await _get(f"/app/api/runs/{first}/again")).json()

    assert box["limit_usd"] is None and box["model"] in box["no_limit"]


_SCREEN_ONLY = "works from the screen only"


@pytest.fixture
def company_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")  # never called: the model is scripted
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-key")


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "gpt-6.1-sol"])
@pytest.mark.parametrize("given", ["upload", "folder", "configured folder"])
async def test_a_screen_only_model_does_not_take_over_files_or_a_folder(
    runs, company_keys, monkeypatch, tmp_path: Path, model: str, given: str,
) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    folder = tmp_path.parent / f"{tmp_path.name}-work"
    folder.mkdir()
    task: dict = {"work_folder": str(folder)} if given == "folder" else {}
    if given == "upload":
        task["files"] = [TaskFile(name="data.csv", data=base64.b64encode(_DATA).decode())]
    if given == "configured folder":  # the start would leave it out of a Claude or GPT run without a word
        monkeypatch.setenv("OPERON_WORK_FOLDER", str(folder))
    first = await runs.make([_done()], **task)

    box = (await _get(f"/app/api/runs/{first}/again?model={model}")).json()

    used = "files" if given == "upload" else "a folder"
    words = f"{task_model.name_of(model)} {_SCREEN_ONLY}, and the first run used {used}. Pick a Gemini model."
    assert (box["model_why"], box["why_not"]) == (words, None)
    await _refused(runs, first, words, model=model)
    assert (await _get(f"/app/api/runs/{first}/again")).json()["model_why"] is None  # the first model still can


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "gpt-6.1-sol"])
async def test_the_tools_a_screen_only_model_cannot_have_stay_grey_with_homes_reason(
    runs, company_keys, monkeypatch, model: str,
) -> None:
    monkeypatch.setenv("OPERON_TOOLS", "read_file,list_dir")
    first = await runs.make([_done()])

    box = (await _get(f"/app/api/runs/{first}/again?model={model}")).json()

    rows = {row["id"]: row for row in box["rows"]}
    home = (await _get(f"/app/api/defaults?model={model}&permission_mode=risky")).json()["abilities"]["browser"]
    greyed = {row["id"]: row["why_not"] for row in home if not row["available"] and row["id"] != "task_files"}
    assert {i: row["why_not"] for i, row in rows.items() if not row["available"]} == greyed
    assert greyed["read_file"] == greyed["structure"] == "Needs a Gemini model."
    assert box["why_not"] is None and box["greyed_were_on"] >= 2
    assert not {"Read files", "Look in folders"} & set(box["cannot_repeat"])
    gemini = (await _get(f"/app/api/runs/{first}/again")).json()
    assert all(row["available"] for row in gemini["rows"]) and gemini["greyed_were_on"] == 0
    await _refused(runs, first, "Needs a Gemini model", status=400, model=model, abilities={"structure": True})
    new = await _again(runs, first, model=model)
    assert (await _record(runs, new)).model == model


async def test_a_picked_model_with_no_key_is_said_before_start(runs, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    first = await runs.make([_done()])

    box = (await _get(f"/app/api/runs/{first}/again?model=claude-sonnet-5-5")).json()

    assert "ANTHROPIC_API_KEY" in (box["why_not"] or ""), box["why_not"]
    await _refused(runs, first, "ANTHROPIC_API_KEY", status=400, model="claude-sonnet-5-5")


async def test_a_setting_the_core_refuses_is_said_in_plain_words(runs, monkeypatch) -> None:
    first = await runs.make([_done()])
    monkeypatch.setenv("OPERON_FRESH_LOOK", "on")  # a guard switched on since, which a task cannot switch off
    monkeypatch.setenv("OPERON_LESSON_MODEL", "a-model-with-no-price")

    await _refused(runs, first, "Turned on for every task", status=400, abilities={"fresh_look": False})
    await _refused(runs, first, "has no price for the model", status=400, abilities={"lessons": True})
    box = (await _get(f"/app/api/runs/{first}/again")).json()
    assert box["why_not"] is None and len(box["cannot_repeat"]) == 1, box["cannot_repeat"]
    await _again(runs, first)


async def test_what_the_first_run_had_is_read_by_its_own_machine_and_the_new_run_by_todays(runs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CHANGE_NOTE", "on")
    first = await runs.make([_done()])
    path = runs.root / first / "settings.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**saved, "OPERON_ENVIRONMENT": "live"}), encoding="utf-8")
    view = runs.loop
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: True)
    monkeypatch.setattr(loops, "loop_for_run", lambda run_id: None)
    monkeypatch.setattr(loops, "desktop_read_view", lambda: view)
    monkeypatch.setattr(current_runtime(), "desktop_provider", SimpleNamespace(runs_on_host=False))

    box = (await _get(f"/app/api/runs/{first}/again")).json()

    assert "Notice what flashes by" in box["cannot_repeat"], box


def _upload() -> list[TaskFile]:
    return [TaskFile(name="data.csv", data=base64.b64encode(_DATA).decode())]


@pytest.mark.parametrize("now", ["other", "unset"])
async def test_uploads_in_the_set_folder_are_not_run_again_in_another_or_none(
    runs, monkeypatch, tmp_path: Path, now: str,
) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    folder, other = tmp_path.parent / f"{tmp_path.name}-work", tmp_path.parent / f"{tmp_path.name}-other"
    folder.mkdir()
    other.mkdir()
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(folder))
    first = await runs.make([_done()], files=_upload())
    again_there = await _record(runs, await _again(runs, first))
    assert again_there.work_folder == (await _record(runs, first)).work_folder and again_there.task_files
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(other) if now == "other" else "")

    box = (await _get(f"/app/api/runs/{first}/again")).json()

    words = "The first run used attached files and the folder OPERON_WORK_FOLDER named then"
    assert words in box["why_not"] and box["same_folder"] is False and box["new_folder"] is False
    await _refused(runs, first, words)


@pytest.mark.parametrize("files", [True, False])
async def test_a_folder_set_since_is_said_before_start(
    runs, company_keys, monkeypatch, tmp_path: Path, files: bool,
) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    first = await runs.make([_done()], **({"files": _upload()} if files else {}))
    assert (await _get(f"/app/api/runs/{first}/again")).json()["new_folder"] is False
    folder = tmp_path.parent / f"{tmp_path.name}-work"
    folder.mkdir()
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(folder))

    box = (await _get(f"/app/api/runs/{first}/again")).json()

    assert (box["new_folder"], box["same_folder"], box["why_not"]) == (True, False, None)
    assert (await _record(runs, await _again(runs, first))).work_folder == str(folder.resolve())
    claude = (await _get(f"/app/api/runs/{first}/again?model=claude-sonnet-5-5")).json()
    assert claude["new_folder"] is False  # its start gets no folder


@pytest.mark.parametrize("gone", ["removed", "no key"])
async def test_another_model_runs_it_when_the_first_cannot_be_used(runs, company_keys, monkeypatch, gone: str) -> None:
    first = await runs.make([_done()], **({"model": "claude-sonnet-5-5"} if gone == "no key" else {}))
    if gone == "no key":
        monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    else:
        record = await runs.loop.run_store.get_run(first)
        record.model = "gemini-not-a-model"
        await runs.loop.run_store.save_state(record)

    box = (await _get(f"/app/api/runs/{first}/again")).json()

    assert box["model_why"].startswith("The first run's model cannot be used.") and box["why_not"] is None
    assert box["model"] in [option["id"] for option in box["models"]["options"]]
    await _refused(runs, first, "first run's model")
    pick = task_model.default_model("browser")
    picked = (await _get(f"/app/api/runs/{first}/again?model={pick}")).json()
    assert (picked["model_why"], picked["why_not"]) == (None, None)
    assert (await _record(runs, await _again(runs, first, model=pick))).model == pick


async def test_a_switch_with_an_unpriced_model_says_no_dollar_limit_works(runs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_DONE_CHECK", "false")
    monkeypatch.setenv("OPERON_DONE_CHECK_MODEL", "gemini-with-no-price")
    first = await runs.make([_done()])
    monkeypatch.setenv("OPERON_DONE_CHECK", "true")

    box = (await _get(f"/app/api/runs/{first}/again")).json()

    rows = {row["id"]: row for row in box["rows"]}
    assert (rows["done_check"]["on"], rows["done_check"]["unpriced"], rows["batch_hint"]["unpriced"]) == (False, True, False)
    assert box["model"] not in box["no_limit"]  # off, as in the first run: the limit holds until it is switched on


@pytest.mark.parametrize("model", [None, "claude-sonnet-5-5", "gpt-6.1-sol"])
async def test_an_unpriced_check_that_cannot_be_switched_off_leaves_no_dollar_limit(
    runs, company_keys, monkeypatch, model: str | None,
) -> None:
    monkeypatch.setenv("OPERON_INTENT_CHECK", "true")
    monkeypatch.setenv("OPERON_INTENT_CHECK_MODEL", "gemini-with-no-price")
    first = await runs.make([_done()])

    box = (await _get(f"/app/api/runs/{first}/again" + (f"?model={model}" if model else ""))).json()

    assert set(box["no_limit"]) == {option["id"] for option in box["models"]["options"]}


async def test_with_no_model_to_pick_the_set_one_runs_it_and_the_box_says_so(runs, monkeypatch) -> None:
    first = await runs.make([_done()])
    assert (await _record(runs, first)).model
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "model")  # another model service: no model to pick
    monkeypatch.setenv("OPERON_MODEL_PROFILE", "claude-sonnet-5-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")

    box = (await _get(f"/app/api/runs/{first}/again")).json()

    assert (box["models"], box["model"], box["model_why"], box["why_not"]) == (None, None, None, None)
    assert box["model_note"] == again.MODEL_REPLACED
    assert (await _record(runs, await _again(runs, first))).model is None
