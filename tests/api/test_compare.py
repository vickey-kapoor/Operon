"""KAN-640: compare two saved runs, and its download. Offline: a real front door over a scripted loop."""

from __future__ import annotations

import base64
import io
import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import httpx
import pytest

from operon.agent import abilities
from operon.agent.policy.thin import OwnDoneVerifier
from operon.api import compare, frontdoor, ws_stream
from operon.api.runtime import loops
from operon.api.server import app
from operon.core import vault
from operon.core.runtime import current_runtime
from operon.models import task_model
from operon.models.common import RunFailureCause, RunStatus, StepRequest, TaskFile
from operon.models.policy import ActionType, AgentAction
from tests.api.test_observer_secret_steps import _unreadable_secret
from tests.fixtures.frontdoor import build_loop

SECRET = "hunter2-vault-value-XYZ"
ANSWER = "Open daily from 9 am to 5 pm."
START = datetime(2026, 1, 5, 14, 0, tzinfo=UTC)


def _click(x: int, y: int) -> AgentAction:
    return AgentAction(action_type=ActionType.CLICK, x=x, y=y)


def _done(text: str = ANSWER) -> AgentAction:
    return AgentAction(action_type=ActionType.STOP, text=text)


@pytest.fixture
def costs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, float | None]:
    """The cost of each run by id (a scripted model reports no usage); a run not named has none recorded."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    by_run: dict[str, float | None] = {}
    monkeypatch.setattr(frontdoor, "_cost_and_step_table", lambda run_id, *a: (by_run.get(run_id), None))
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    return by_run


class _Runs:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
        self.monkeypatch, self.root, self.made = monkeypatch, root / "runs", 0

    async def make(
        self, actions: list[AgentAction], *, intent: str = "Find the opening hours", seconds: float = 60,
        steps: int | None = None, cancel: bool = False, **task,
    ) -> str:
        loop, _ = build_loop(self.monkeypatch, self.root, actions)
        loop.verifier_service = OwnDoneVerifier()
        self.monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
        self.loop = loop
        run_id = (await frontdoor.start_task(
            frontdoor.FrontDoorTask(intent=intent, **task), auto_run=False, live_view=False))["run_id"]
        for _ in range(len(actions) if steps is None else steps):
            await loop.step_run(StepRequest(run_id=run_id))
        if cancel:
            await loop.run_store.set_status(run_id, RunStatus.CANCELLED)
        record = await loop.run_store.get_run(run_id)
        self.made += 1
        record.started_at = START + timedelta(minutes=self.made)
        if record.status in frontdoor.TERMINAL:
            record.ended_at = record.started_at + timedelta(seconds=seconds)
            record.active_seconds = seconds - 5  # nearly all of it inside steps
        await loop.run_store.save_state(record)
        await frontdoor.settle_run(run_id)
        return run_id


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, costs) -> _Runs:
    return _Runs(monkeypatch, tmp_path)


async def _get(path: str) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080") as client:
        return await client.get(path)


async def _compared(a: str, b: str) -> dict:
    response = await _get(f"/app/api/runs/{a}/compare/{b}")
    assert response.status_code == 200, response.text
    return response.json()


async def test_the_columns_hold_each_runs_own_report_numbers_and_the_older_is_first(runs, costs) -> None:
    a = await runs.make([_click(10, 20), _click(100, 100), _done()], seconds=72)
    b = await runs.make([_click(10, 20), _done("open  daily from 9 AM to 5 pm.")], seconds=52)
    costs.update({a: 0.0349, b: 0.0351})

    data = await _compared(b, a)  # asked the other way round

    assert (data["first"]["run_id"], data["second"]["run_id"]) == (a, b)
    for side, run_id in (("first", a), ("second", b)):
        report = (await _get(f"/app/api/runs/{run_id}/report")).json()
        column = data[side]
        for key in ("intent", "state", "state_label", "steps", "cost_usd", "started_at"):
            assert column[key] == report[key], key
        assert column["answer"] == report["final_message"]
        assert column["seconds"] == round(report["duration_s"])
        assert [s["step"] for s in column["step_list"]] == [s["step"] for s in report["timeline"]]
        assert [s["screenshot_url"] for s in column["step_list"]] == [s["screenshot_url"] for s in report["timeline"]]
    # $0.0349 and $0.0351 show as $0.03 and $0.04: a cent apart, as the columns read.
    assert data["sentence"] == ("Same model and tools. Same answer. The second run took 1 step fewer, "
                                "was 20 seconds faster and cost $0.01 more.")
    assert data["caveat"] == "One run each can be luck."
    assert data["first"]["changes"] == data["second"]["changes"] == []
    assert data["differ_from"] == 1
    listed = (await _get("/app/api/runs")).json()["runs"]
    assert {row["run_id"]: row["started_at"] for row in listed}[a] == data["first"]["started_at"]


@pytest.mark.parametrize(("model", "company"), [
    ("claude-3-opus-20240229", "Anthropic"), ("gpt-4o", "OpenAI"), ("claude-opus-5-5", "Anthropic"),
])
async def test_an_old_runs_model_and_company_are_named_as_its_own(runs, model, company) -> None:
    a, b = await runs.make([_done()]), await runs.make([_done()])
    record = await runs.loop.run_store.get_run(b)
    record.model, record.status, record.failure_cause = model, RunStatus.FAILED, RunFailureCause.API_ERROR
    await runs.loop.run_store.save_state(record)

    data = await _compared(a, b)

    assert data["second"]["model"] == task_model.name_of(model) != data["first"]["model"]
    assert [c["value"] for c in data["second"]["changes"] if c["label"] == "Model"] == [task_model.name_of(model)]
    note = data["second"]["state_note"]
    assert company in f"{note['title']} {note['text']}", note


async def test_a_missing_cost_is_never_zero_and_drops_out(runs, costs) -> None:
    a = await runs.make([_done()], seconds=10)
    b = await runs.make([_done("Closed today.")], seconds=11)
    costs[a] = 0.03

    data = await _compared(a, b)

    assert data["second"]["cost_usd"] is None
    assert data["sentence"] == "Same model and tools. The second run was 1 second slower."
    assert "cost: not recorded" in compare.comparison_text(data)


@pytest.mark.parametrize(("x", "differ"), [(15, None), (40, None), (41, 0), (400, 0)])
async def test_two_clicks_differ_only_over_30_px(runs, x: int, differ: int | None) -> None:
    a = await runs.make([_click(10, 20), _done()])
    b = await runs.make([_click(x, 20), _done()])

    assert (await _compared(a, b))["differ_from"] == differ


async def test_one_list_a_prefix_of_the_other_differs_at_its_end(runs) -> None:
    a = await runs.make([_click(10, 20), _click(100, 100)], steps=2, cancel=True)
    b = await runs.make([_click(10, 20), _click(100, 100), _done()])

    data = await _compared(a, b)

    assert data["differ_from"] == 2
    assert data["first"]["state_label"] == "Stopped"
    assert data["sentence"] == "Same model and tools. The second run finished and the first did not."
    text = compare.comparison_text(data)
    assert text.count("From here they differ") == 1  # before the longer list's third step


async def test_failed_and_stopped_runs_are_compared_without_faster_or_cheaper(runs, costs) -> None:
    a = await runs.make([_click(10, 20)], steps=3, max_steps=1, seconds=5)
    b = await runs.make([_click(10, 20)], steps=1, cancel=True, seconds=90)
    costs.update({a: 0.01, b: 0.5})

    data = await _compared(a, b)

    assert data["first"]["state_label"] == "Couldn't finish"
    assert data["second"]["state_label"] == "Stopped"
    assert data["sentence"] == "Same model and tools. Neither run finished."


async def test_different_tasks_say_so_and_have_no_differ_mark(runs) -> None:
    a = await runs.make([_done()])
    b = await runs.make([_click(10, 20), _done()], intent="Find the ticket price")

    data = await _compared(a, b)

    assert data["different_tasks"] is True and data["differ_from"] is None
    assert data["sentence"] == "These are two different tasks."
    assert [data[s]["intent"] for s in ("first", "second")] == ["Find the opening hours", "Find the ticket price"]


async def test_waiting_and_takeovers_are_said_and_time_leaves_the_sentence(runs) -> None:
    a = await runs.make([_done()], seconds=100)
    record = await runs.loop.run_store.get_run(a)
    record.active_seconds, record.takeover_count = 70, 1  # 30 s outside its steps
    await runs.loop.run_store.save_state(record)
    b = await runs.make([_done()], seconds=10)

    data = await _compared(a, b)

    assert data["first"]["time_note"] == "Includes time outside its steps, such as waiting for you"
    assert data["first"]["takeover_note"] == "You took over once"
    assert data["second"]["time_note"] is None and data["second"]["takeover_note"] is None
    assert data["sentence"] == "Same model and tools. Same answer. Both runs finished."


async def test_tools_and_ask_me_compare_what_each_run_saved_not_todays_settings(runs, monkeypatch) -> None:
    a = await runs.make([_done()])
    b = await runs.make([_done()], permission_mode="ask", abilities={"loop_flag": True})
    monkeypatch.setenv("OPERON_LOOP_FLAG", "on")  # changed on the server since the first run
    monkeypatch.setenv("OPERON_PERMISSION_MODE", "auto")

    data = await _compared(a, b)

    first, second = data["first"]["changes"], data["second"]["changes"]
    assert first[0] == {"label": "Ask me", "value": "Before risky steps"}
    assert first[1]["label"] == "Tools" and first[1]["value"].endswith(" tools on")
    assert second == [{"label": "Ask me", "value": "Before every step"},
                      {"label": "Tool turned on", "value": "Notice going in circles"}]
    assert "Same model and tools" not in data["sentence"]


async def test_a_setting_an_old_run_did_not_save_is_not_recorded(runs) -> None:
    a = await runs.make([_done()])
    b = await runs.make([_done()])
    path = runs.root / a / "settings.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["OPERON_LOOP_FLAG"]
    path.write_text(json.dumps(saved), encoding="utf-8")

    data = await _compared(a, b)

    assert data["first"]["changes"] == [{"label": "Tools", "value": "Not recorded"}]
    assert data["second"]["changes"][0]["value"].endswith(" tools on")
    assert "Same model and tools" not in data["sentence"]


async def test_a_running_an_unknown_and_the_same_run_are_refused(runs) -> None:
    a = await runs.make([_done()])
    b = await runs.make([_click(10, 20), _done()], steps=1)

    for path, status, words in (
        (f"{a}/compare/{b}", 409, "That task has not ended yet"),
        (f"{a}/compare/{b}/download", 409, "That task has not ended yet"),
        (f"{a}/compare/nope", 404, "Run not found"),
        (f"{a}/compare/{a}", 400, "Pick two different runs"),
    ):
        response = await _get(f"/app/api/runs/{path}")
        assert (response.status_code, response.json()["detail"]) == (status, words), path


async def test_the_download_holds_the_text_and_both_cleaned_runs(runs, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("password", SECRET)
    a = await runs.make([_done(f"The password is {SECRET}.")], intent=f"Sign in with {SECRET}")
    b = await runs.make([_done(f"The password is {SECRET}.")], intent=f"Sign in with {SECRET}")

    data = await _compared(a, b)
    assert SECRET not in json.dumps(data)
    assert "Same answer" not in data["sentence"]  # two masked texts prove nothing
    response = await _get(f"/app/api/runs/{a}/compare/{b}/download")

    assert response.status_code == 200, response.text
    assert response.headers["content-disposition"] == f'attachment; filename="comparison-{a}-{b}.zip"'
    with ZipFile(io.BytesIO(response.content)) as bundle:
        assert bundle.namelist() == ["comparison.txt", "first-run.zip", "second-run.zip"]
        text = bundle.read("comparison.txt").decode("utf-8")
        assert SECRET not in text and data["sentence"] in text and "First run" in text and a in text
        for name, run_id in (("first-run.zip", a), ("second-run.zip", b)):
            with ZipFile(io.BytesIO(bundle.read(name))) as inner:
                assert f"runs/{run_id}/state.json" in inner.namelist() and "export_manifest.json" in inner.namelist()
                assert all(SECRET.encode() not in inner.read(entry) for entry in inner.namelist())


async def test_no_handed_out_state_holds_a_digest_of_a_given_file(runs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    given = [TaskFile(name="pin.txt", data=base64.b64encode(b"4821\n").decode())]
    a, b = await runs.make([_done()], files=given), await runs.make([_done()], files=given)
    saved = json.loads((runs.root / a / "state.json").read_text(encoding="utf-8"))
    digest = saved["task_file_digests"][0].split(":")[1]

    def states(data: bytes) -> list[bytes]:
        found: list[bytes] = []
        with ZipFile(io.BytesIO(data)) as bundle:
            for name in bundle.namelist():
                if name.endswith(".zip"):
                    found += states(bundle.read(name))
                else:
                    assert digest.encode() not in bundle.read(name), name
                    if name.endswith("/state.json"):
                        found.append(bundle.read(name))
        return found

    for path, count in (
        (f"/observer/api/export/{a}", 1), (f"/observer/api/export/{a}?raw=true", 1),
        (f"/app/api/runs/{a}/compare/{b}/download", 2),
    ):
        response = await _get(path)
        assert response.status_code == 200, response.text
        handed = states(response.content)
        assert len(handed) == count and all(json.loads(s)["run_id"] for s in handed), path
    served = await _get(f"/observer/api/artifact?path={(runs.root / a / 'state.json').as_posix()}")
    assert served.status_code == 200 and digest not in served.text and served.json()["run_id"] == a
    assert json.loads((runs.root / a / "state.json").read_text(encoding="utf-8")) == saved


async def test_an_unreadable_stored_secret_refuses_the_download(runs, monkeypatch, tmp_path) -> None:
    a, b = await runs.make([_done()]), await runs.make([_done()])
    _unreadable_secret(tmp_path, monkeypatch)

    response = await _get(f"/app/api/runs/{a}/compare/{b}/download")

    assert response.status_code == 409 and response.json()["detail"].startswith("Export withheld")


async def test_the_files_are_read_and_zipped_off_the_event_loop(runs, monkeypatch) -> None:
    a, b = await runs.make([_done()]), await runs.make([_done()])
    seen: dict[str, set[int]] = {}

    def noting(name: str, function):
        def call(*args, **kwargs):
            seen.setdefault(name, set()).add(threading.get_ident())
            return function(*args, **kwargs)
        return call

    monkeypatch.setattr(compare, "_saved_settings", noting("settings", compare._saved_settings))
    monkeypatch.setattr(compare, "build_run_bundle", noting("bundle", compare.build_run_bundle))
    assert (await _get(f"/app/api/runs/{a}/compare/{b}/download")).status_code == 200

    assert set(seen) == {"settings", "bundle"}
    assert all(threading.get_ident() not in threads for threads in seen.values())


async def test_comparing_desktop_runs_never_starts_a_machine(runs, monkeypatch) -> None:
    a, b = await runs.make([_done()]), await runs.make([_done()])
    started: list[str] = []

    async def start_machine() -> None:
        started.append("machine")

    view = runs.loop
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: True)
    monkeypatch.setattr(loops, "loop_for_run", lambda run_id: None)
    monkeypatch.setattr(loops, "desktop_read_view", lambda: view)
    monkeypatch.setattr(loops, "ensure_desktop_provider", start_machine)

    assert (await _get(f"/app/api/runs/{a}/compare/{b}/download")).status_code == 200
    assert started == []


async def test_a_batch_differs_by_what_its_own_actions_typed_and_where(runs) -> None:
    def batch(x: int, text: str) -> AgentAction:
        return AgentAction(action_type=ActionType.BATCH, actions=[_click(x, 20), AgentAction(action_type=ActionType.TYPE, text=text)])

    a = await runs.make([batch(10, "museum"), _done()], permission_mode="auto")
    near, far = [await runs.make([batch(x, "museum"), _done()], permission_mode="auto") for x in (15, 200)]

    assert (await _compared(a, near))["differ_from"] is None
    assert (await _compared(a, far))["differ_from"] == 0
    other = await runs.make([batch(10, "zoo"), _done()], permission_mode="auto")
    assert (await _compared(a, other))["differ_from"] == 0


async def test_a_batch_inside_a_batch_differs_by_what_it_typed_and_where(runs) -> None:
    def nested(x: int, text: str) -> AgentAction:
        inner = AgentAction(action_type=ActionType.BATCH, actions=[_click(x, 20), AgentAction(action_type=ActionType.TYPE, text=text)])
        return AgentAction(action_type=ActionType.BATCH, actions=[inner])

    a = await runs.make([nested(10, "museum"), _done()], permission_mode="auto")
    same = await runs.make([nested(15, "museum"), _done()], permission_mode="auto")
    far = await runs.make([nested(200, "museum"), _done()], permission_mode="auto")
    other = await runs.make([nested(10, "zoo"), _done()], permission_mode="auto")

    assert (await _compared(a, same))["differ_from"] is None
    assert (await _compared(a, far))["differ_from"] == 0
    assert (await _compared(a, other))["differ_from"] == 0


@pytest.mark.parametrize(("ran_on", "today_on_host", "on"), [
    ("live", False, True),  # ran on this PC; the server now points at a container
    ("linux-container", True, False),  # ran on a container; the server now points at this PC
    (None, False, True),  # names no provider: this PC, never today's setting
])
async def test_an_old_desktop_run_is_read_by_the_machine_it_ran_on(runs, monkeypatch, ran_on, today_on_host, on) -> None:
    a, b = await runs.make([_done()]), await runs.make([_done()])
    for run_id, change_note in ((a, False), (b, True)):
        path = runs.root / run_id / "settings.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved.update({"OPERON_CHANGE_NOTE": change_note, "OPERON_ENVIRONMENT": ran_on})
        path.write_text(json.dumps(saved), encoding="utf-8")
    record = await runs.loop.run_store.get_run(b)
    record.abilities = {"change_note": True}
    await runs.loop.run_store.save_state(record)
    view = runs.loop
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: True)
    monkeypatch.setattr(loops, "loop_for_run", lambda run_id: None)
    monkeypatch.setattr(loops, "desktop_read_view", lambda: view)
    monkeypatch.setattr(current_runtime(), "desktop_provider", SimpleNamespace(runs_on_host=today_on_host))
    label = abilities.named({"change_note": True})[0]["name"]

    changes = (await _compared(a, b))["second"]["changes"]
    report = await frontdoor.build_report(b)

    assert report["environment"] == "desktop"
    assert (label in report["abilities"]) is on
    assert bool(changes) is on


async def test_a_tool_a_safety_rule_dropped_never_reads_as_on(runs) -> None:
    a = await runs.make([_done()])
    b = await runs.make([_done()])
    record = await runs.loop.run_store.get_run(b)
    record.abilities = {"loop_flag": True}  # asked for, but settings.json says the run did not have it
    await runs.loop.run_store.save_state(record)

    assert (await _compared(a, b))["second"]["changes"] == []

    path = runs.root / b / "settings.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["OPERON_LOOP_FLAG"]  # only then does the saved choice answer
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert (await _compared(a, b))["second"]["changes"] == [
        {"label": "Tool turned on", "value": "Notice going in circles"}]


async def test_a_browser_run_beside_a_desktop_run_says_where_each_worked(runs) -> None:
    a = await runs.make([_done()])
    b = await runs.make([_done()])
    record = await runs.loop.run_store.get_run(b)
    record.environment = "desktop"
    await runs.loop.run_store.save_state(record)
    runs.monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: run_id == b)
    runs.monkeypatch.setattr(loops, "loop_for_run", lambda run_id: runs.loop)

    data = await _compared(a, b)

    assert data["first"]["changes"][0] == {"label": "Worked in", "value": "A hidden browser"}
    assert data["second"]["changes"][0] == {"label": "Worked in", "value": "This PC's desktop"}
    assert "Same model and tools" not in data["sentence"]


def _tool(name: str, **args) -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool=name, tool_args=args)


def _set(cid: str, value: str, op: str = "type") -> AgentAction:
    return _tool("act_on_controls", actions=[{"id": cid, "op": op, "value": value}])


def _go(url: str) -> AgentAction:
    return AgentAction(action_type=ActionType.NAVIGATE, url=url)


def _typed(**flags) -> AgentAction:
    return AgentAction(action_type=ActionType.TYPE, text="museum", **flags)


def _key(key: str) -> AgentAction:
    return AgentAction(action_type=ActionType.PRESS_KEY, key=key)


def _fourth(action: AgentAction) -> AgentAction:
    """``action`` as a batch's fourth, which the batch's label does not name."""
    return AgentAction(action_type=ActionType.BATCH, actions=[_click(1, 1), _click(2, 2), _click(3, 3), action])


def _scroll(amount: int, horizontal: bool | None = None) -> AgentAction:
    return AgentAction(action_type=ActionType.SCROLL, x=5, y=5, scroll_amount=amount, horizontal=horizontal)


# Pairs whose step labels read the same, so only what was passed tells them apart.
_UNSAID = {
    "scroll up or down": (_fourth(_scroll(300)), _fourth(_scroll(-300))),
    "scroll down or sideways": (_fourth(_scroll(-300)), _fourth(_scroll(-300, horizontal=True))),
    "clear first": (_typed(), _typed(clear_before_typing=True)),
    "full address": (_go("https://example.com/tickets"), _go("https://example.com/hours")),
    "held keys": (_click(10, 20), AgentAction(action_type=ActionType.CLICK, x=10, y=20, modifiers=["ctrl"])),
    "app": (AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad"),
            AgentAction(action_type=ActionType.LAUNCH_APP, text="calc")),
    "control value": (_set("a1", "museum"), _set("a1", "zoo")),
    "control option": (_set("a1", "1", "select"), _set("a1", "2", "select")),
    "read path": (_tool("read_file", path="a.txt"), _tool("read_file", path="b.txt")),
    "folder": (_tool("list_dir", path="a"), _tool("list_dir", path="b")),
    "written content": (_tool("write_file", path="a", content="one"), _tool("write_file", path="a", content="two")),
    "command": (_tool("run_shell", command="ls /tmp"), _tool("run_shell", command="ls /var")),
    "fetched page": (_tool("http_get", url="https://example.com/a"), _tool("http_get", url="https://example.com/b")),
}


@pytest.mark.parametrize("what", _UNSAID)
async def test_steps_differ_by_what_their_labels_do_not_say(runs, monkeypatch, what: str) -> None:
    monkeypatch.setenv("OPERON_ALLOWED_FILE_ROOTS", str(Path.home()))  # or the file guard pauses the run
    one, other = _UNSAID[what]
    a = await runs.make([one, _done()], permission_mode="auto")
    same = await runs.make([one, _done()], permission_mode="auto")
    b = await runs.make([other, _done()], permission_mode="auto")

    assert (await _compared(a, same))["differ_from"] is None
    compared = await _compared(a, b)
    first, second = (compared[side]["step_list"][0]["label"] for side in ("first", "second"))
    assert first == second  # the case is one the labels cannot tell apart
    assert compared["differ_from"] == 0


async def test_the_models_words_about_a_call_and_small_jitter_do_not_count(runs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_ALLOWED_FILE_ROOTS", str(Path.home()))
    def steps(intent: str, amount: int, wait: int) -> list[AgentAction]:
        return [
            _tool("read_file", path="a.txt", intent=intent),
            _tool("act_on_controls", actions=[{"id": "a1", "op": "click", "intent": intent}]),
            _scroll(amount),
            _fourth(_scroll(amount * 2)),
            AgentAction(action_type=ActionType.WAIT, wait_ms=wait),
            _done(),
        ]

    a = await runs.make(steps("open the list", -300, 1000), permission_mode="auto")
    b = await runs.make(steps("see the hours", -330, 1200), permission_mode="auto")

    assert (await _compared(a, b))["differ_from"] is None


_LIST = 'a1 field "Name"\na2 button "Send"'


@pytest.mark.parametrize(("second_list", "second_id", "value", "differs"), [
    ('a7 field "Name"', "a7", "museum", False),  # only the id is another
    ('a7 field "Name"', "a7", "zoo", True),
    ('a1 field "City"', "a1", "museum", True),  # the same id now names another control
])
@pytest.mark.parametrize("batched", [False, True])
async def test_a_control_is_compared_by_name_and_value_not_by_id(
    runs, batched: bool, second_list: str, second_id: str, value: str, differs: bool,
) -> None:
    def steps(listed: str, cid: str, value: str) -> list[AgentAction]:
        act = _set(cid, value)
        if batched:  # a label names three of a batch's actions; the control is the fourth, one level down
            inner = AgentAction(action_type=ActionType.BATCH, actions=[act])
            act = AgentAction(action_type=ActionType.BATCH, actions=[_click(1, 1), _click(2, 2), _click(3, 3), inner])
        return [_tool("read_controls"), act, _done()]

    async def make(listed: str, cid: str, value: str) -> str:
        run_id = await runs.make(steps(listed, cid, value), permission_mode="auto")
        path = runs.root / run_id / "run.jsonl"
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        read = next(line for line in lines if "executed_action" in line)
        read["executed_action"]["tool_outputs"] = [{"tool": "read_controls", "ok": True, "output": listed}]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        return run_id

    a = await make(_LIST, "a1", "museum")
    b = await make(second_list, second_id, value)

    assert (await _compared(a, b))["differ_from"] == (1 if differs else None)


async def test_what_the_steps_are_compared_by_is_never_sent(runs, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_ALLOWED_FILE_ROOTS", str(Path.home()))
    def steps(word: str) -> list[AgentAction]:
        return [
            _go(f"https://example.com/{word}-page"),
            _set("a1", f"{word}-value"),
            _tool("write_file", path=f"{word}.txt", content=f"{word}-content"),
            _done(),
        ]

    a = await runs.make(steps("quokka"), permission_mode="auto")
    b = await runs.make(steps("narwhal"), permission_mode="auto")

    answer = json.dumps(await _compared(a, b))

    for word in ("quokka", "narwhal"):
        assert f"{word}-page" not in answer and f"{word}-value" not in answer and f"{word}-content" not in answer


async def test_a_failure_the_cut_label_cannot_show_still_differs(runs) -> None:
    names = "\n".join(f'a{i} button "{letter * 80}"' for i, letter in enumerate("xyz", start=1))
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        _set("a1", "", "click"), _set("a2", "", "click"), _set("a3", "", "click"), _click(1, 1)])

    async def make(**result) -> str:
        run_id = await runs.make([_tool("read_controls"), batch, _done()], permission_mode="auto")
        path = runs.root / run_id / "run.jsonl"
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        read, acted = [line for line in lines if "executed_action" in line][:2]
        read["executed_action"]["tool_outputs"] = [{"tool": "read_controls", "ok": True, "output": names}]
        acted["executed_action"].update({"success": True, "batch_failed_index": None, "tool_outputs": None}, **result)
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        return run_id

    a, b = await make(), await make(success=False, batch_failed_index=3)

    compared = await _compared(a, b)

    first, second = (compared[side]["step_list"][1]["label"] for side in ("first", "second"))
    assert first == second  # both labels are cut before the failed click
    assert compared["differ_from"] == 1


async def test_one_run_alone_is_one_column_and_says_which_screen_it_shows(runs) -> None:
    a = await runs.make([_click(10, 20), _done()])

    response = await _get(f"/app/api/runs/{a}/compare")

    data = response.json()
    assert (response.status_code, data["second"], data["sentence"]) == (200, None, "")
    report = (await _get(f"/app/api/runs/{a}/report")).json()
    assert [s["screen_before"] for s in data["first"]["step_list"]] == [s["screen_before"] for s in report["timeline"]]
    assert data["first"]["changes"] == []
