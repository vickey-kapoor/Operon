"""KAN-557 (RFC 0005): what a task started from a phone can and cannot do."""

from __future__ import annotations

import pytest

from operon.agent import control
from operon.agent.phone_limits import phone_refusal
from operon.agent.policy.file_guard import FILE_PATH_ACTIONS
from operon.agent.policy.trust_gate import TrustGate
from operon.api import frontdoor
from operon.api.runtime import tasks
from operon.core.runtime import current_runtime
from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.store.run_store import FileBackedRunStore
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, build_loop
from tests.fixtures.remote import client, pair_device, set_up_remote

SIGN_IN = AgentAction(action_type=ActionType.TYPE, text="{{secret:SITE_LOGIN}}", target_element_id="pw")
STOP = AgentAction(action_type=ActionType.STOP)


def _tool(name: str, **args) -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool=name, tool_args=args)


def _setup(monkeypatch, tmp_path, actions, **kwargs):
    loop, executor = build_loop(monkeypatch, tmp_path, actions, **kwargs)
    set_up_remote(monkeypatch, tmp_path, loop)
    return loop, executor


async def _start(c, **body) -> str:
    response = await c.post("/api/runs", json={"intent": "Save the form", **body})
    assert response.status_code == 202, response.text
    return response.json()["run_id"]


async def _status(c, run_id: str) -> dict:
    response = await c.get(f"/api/runs/{run_id}")
    assert response.status_code == 200, response.text
    return response.json()


async def _step(loop, run_id: str):
    return await loop.step_run(StepRequest(run_id=run_id))


@pytest.mark.parametrize("asked, stored", [(None, "risky"), ("risky", "risky"), ("ask", "ask")])
async def test_a_phone_task_is_marked_and_never_auto(monkeypatch, tmp_path, asked, stored) -> None:
    monkeypatch.setenv("OPERON_PERMISSION_MODE", "auto")
    loop, _ = _setup(monkeypatch, tmp_path, [CLICK_SAVE])
    body = {} if asked is None else {"permission_mode": asked}
    async with client(pair_device()) as c:
        run_id = await _start(c, **body)
        assert (await _status(c, run_id))["permission_mode"] == stored
    record = await loop.run_store.get_run(run_id)
    assert record.from_phone is True and record.permission_mode == stored
    assert record.environment in (None, "browser")
    reread = await FileBackedRunStore(tmp_path).get_run(run_id)  # survives a restart
    assert reread.from_phone is True


@pytest.mark.parametrize(
    "extra",
    [
        {"permission_mode": "auto"}, {"max_steps": 200}, {"environment": "desktop"}, {"work_folder": "/tmp"},
        {"files": []}, {"follow_up_of": "abc"}, {"max_cost_usd": 100}, {"max_minutes": 0}, {"review_plan": True},
        {"headless": False},
    ],
)
async def test_a_phone_task_takes_words_and_a_start_page_only(monkeypatch, tmp_path, extra) -> None:
    loop, _ = _setup(monkeypatch, tmp_path, [CLICK_SAVE])
    async with client(pair_device()) as c:
        response = await c.post("/api/runs", json={"intent": "Save the form", **extra})
    assert response.status_code == 422
    assert not list(tmp_path.glob("*/state.json"))


async def test_the_pc_runs_are_not_found_on_the_phone(monkeypatch, tmp_path) -> None:
    loop, _ = _setup(monkeypatch, tmp_path, [PURCHASE])
    pc = await frontdoor.start_task(frontdoor.FrontDoorTask(intent="On the PC"), auto_run=False, live_view=False)
    run_id = pc["run_id"]
    await _step(loop, run_id)
    async with client(pair_device()) as c:
        mine = await _start(c)
        listed = [run["run_id"] for run in (await c.get("/api/runs")).json()["runs"]]
        assert listed == [mine]
        for path in (f"/api/runs/{run_id}", f"/api/runs/{run_id}/report", f"/api/runs/{run_id}/steps/1/screenshot",
                     "/api/runs/nope", "/api/runs/..%2F.."):
            assert (await c.get(path)).status_code == 404, path
        for action, body in [("stop", None), ("pause", None), ("message", {"note": "hi"}),
                             ("answer", {"text": "a", "question": "q"}), ("approve", {"question": "q"}),
                             ("decline", {"question": "q"})]:
            assert (await c.post(f"/api/runs/{run_id}/{action}", json=body)).status_code == 404, action
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER


async def test_status_and_report_hold_only_listed_fields(monkeypatch, tmp_path) -> None:
    loop, _ = _setup(monkeypatch, tmp_path, [CLICK_SAVE, STOP])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        status = await _status(c, run_id)
        report = (await c.get(f"/api/runs/{run_id}/report")).json()
        listed = (await c.get("/api/runs")).json()
    assert set(status) == {
        "run_id", "intent", "status", "outcome", "done", "over", "state", "state_label", "step_count",
        "max_steps", "permission_mode", "in_takeover", "waiting", "steps",
    }
    assert set(status["steps"][0]) == {"step", "label", "ok", "thought", "answer", "screenshot"}
    assert set(report) == {
        "run_id", "intent", "status", "outcome", "state_label", "summary", "final_message", "steps",
        "approvals", "takeovers", "duration_s", "cost_usd", "stop_reason", "failure_cause",
    }
    assert str(tmp_path) not in f"{status} {report} {listed}"


@pytest.mark.parametrize("choices", [["Yes, today", "No"], None], ids=["choices", "none"])
async def test_the_phone_is_told_the_possible_answers_only_when_there_are_some(monkeypatch, tmp_path, choices) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="When?", tool="ask_user", choices=choices)
    loop, _ = _setup(monkeypatch, tmp_path, [ask])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        waiting = (await _status(c, run_id))["waiting"]

    assert waiting["kind"] == "question" and waiting.get("choices") == choices
    assert ("choices" in waiting) is bool(choices)


async def test_yes_no_and_answer_need_the_question(monkeypatch, tmp_path) -> None:
    loop, executor = _setup(monkeypatch, tmp_path, [PURCHASE])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        waiting = (await _status(c, run_id))["waiting"]
        assert waiting["kind"] == "approval" and waiting["pc_only"] is False
        for action, body in [("approve", None), ("approve", {}), ("approve", {"question": ""}),
                             ("decline", {}), ("answer", {"text": "a"})]:
            assert (await c.post(f"/api/runs/{run_id}/{action}", json=body)).status_code == 422, (action, body)
        for action in ("approve", "decline"):
            stale = await c.post(f"/api/runs/{run_id}/{action}", json={"question": "0" * 16})
            assert stale.status_code == 409, action
        plan = await c.post(f"/api/runs/{run_id}/approve", json={"question": waiting["question"], "plan": ["x"]})
        assert plan.status_code == 422
        ok = await c.post(f"/api/runs/{run_id}/approve", json={"question": waiting["question"]})
        assert ok.status_code == 200, ok.text
        await _step(loop, run_id)
    assert [a.text for a in executor.executed] == ["purchase now"]


async def test_no_stops_the_step_and_pause_and_stop_work(monkeypatch, tmp_path) -> None:
    loop, executor = _setup(monkeypatch, tmp_path, [PURCHASE])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        question = (await _status(c, run_id))["waiting"]["question"]
        assert (await c.post(f"/api/runs/{run_id}/decline", json={"question": question})).status_code == 200
        assert (await c.post(f"/api/runs/{run_id}/message", json={"note": "be careful"})).status_code == 200
        assert (await c.post(f"/api/runs/{run_id}/pause")).status_code == 200
        stopped = await c.post(f"/api/runs/{run_id}/stop")
    assert stopped.json()["status"] == "cancelled" and executor.executed == []


# -- files and the shell ------------------------------------------------------------------

FORBIDDEN = [
    _tool("read_file", path="/etc/passwd"),
    _tool("list_dir", path="/"),
    _tool("write_file", path="/tmp/x", content="y"),
    _tool("run_shell", command="id"),
    _tool("a_tool_added_later"),
    AgentAction(action_type=ActionType.UPLOAD_FILE, x=1, y=2, text="/etc/passwd"),
    AgentAction(action_type=ActionType.UPLOAD_FILE_NATIVE, x=1, y=2, text="/etc/passwd"),
    AgentAction(action_type=ActionType.READ_TEXT, selector="body", text="/tmp/out.txt"),
    AgentAction(action_type=ActionType.BATCH, actions=[CLICK_SAVE, _tool("run_shell", command="id")]),
]


@pytest.mark.parametrize("action", FORBIDDEN, ids=lambda a: a.tool or a.action_type.value)
async def test_a_phone_run_cannot_use_files_or_the_shell(monkeypatch, tmp_path, action) -> None:
    loop, executor = _setup(monkeypatch, tmp_path, [action])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        response = await _step(loop, run_id)
    assert executor.executed == []
    assert response.status is RunStatus.RUNNING  # a failed action, not a pause
    record = await loop.run_store.get_run(run_id)
    assert record.action_history[-1].success is False
    assert "from a phone" in record.action_history[-1].detail


@pytest.mark.parametrize("action", [_tool("http_get", url="https://example.com"), CLICK_SAVE])
def test_the_rest_still_runs(action) -> None:
    assert phone_refusal(action) is None


async def test_each_refused_tool_call_gets_an_answer(monkeypatch, tmp_path) -> None:
    batch = AgentAction(
        action_type=ActionType.BATCH,
        actions=[_tool("http_get", url="https://example.com"), _tool("read_file", path="/etc/passwd")],
    )
    loop, executor = _setup(monkeypatch, tmp_path, [batch])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
    outputs = (await loop.run_store.get_run(run_id)).action_history[-1].tool_outputs
    assert [(o.tool, o.ok) for o in outputs] == [("http_get", False), ("read_file", False)]
    assert executor.executed == []


async def test_a_resume_from_the_pc_keeps_the_limits(monkeypatch, tmp_path) -> None:
    read = _tool("read_file", path="/etc/passwd")
    loop, executor = _setup(monkeypatch, tmp_path, [PURCHASE, PURCHASE, read])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
    await frontdoor.approve(run_id)  # the PC
    await _step(loop, run_id)
    await _step(loop, run_id)
    assert [a.action_type for a in executor.executed] == [ActionType.TYPE]


async def test_a_held_call_approved_from_the_pc_is_still_refused(monkeypatch, tmp_path) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Confirm?")
    shell = _tool("run_shell", command="id")
    loop, executor = _setup(monkeypatch, tmp_path, [ask, shell])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
    await frontdoor.approve(run_id)
    await _step(loop, run_id)
    assert executor.executed == []


# -- a saved secret is approved on the PC only ---------------------------------------------


@pytest.fixture
def secrets_on(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_SECRETS", "on")


async def _assert_pc_only(c, loop, run_id: str, executor) -> None:
    waiting = (await _status(c, run_id))["waiting"]
    assert waiting["pc_only"] is True
    record = await loop.run_store.get_run(run_id)
    assert record.pending_approval.uses_secret is True
    refused = await c.post(f"/api/runs/{run_id}/approve", json={"question": waiting["question"]})
    assert refused.status_code == 409 and "approve this on the PC" in refused.json()["detail"]
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER
    assert not any("secret:" in (a.text or "") for a in executor.executed)


def _batch(*actions: AgentAction) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=list(actions))


@pytest.mark.parametrize("action", [SIGN_IN, _batch(CLICK_SAVE, SIGN_IN)], ids=["type", "batch"])
@pytest.mark.parametrize("mode", ["risky", "ask"])
async def test_a_secret_at_the_trust_gate(monkeypatch, tmp_path, secrets_on, action, mode) -> None:
    loop, executor = _setup(monkeypatch, tmp_path, [action])
    async with client(pair_device()) as c:
        run_id = await _start(c, permission_mode=mode)
        await _step(loop, run_id)
        await _assert_pc_only(c, loop, run_id, executor)
        question = (await _status(c, run_id))["waiting"]["question"]
        assert (await c.post(f"/api/runs/{run_id}/decline", json={"question": question})).status_code == 200


async def test_a_secret_at_the_confidence_gate_then_at_the_trust_gate(monkeypatch, tmp_path, secrets_on) -> None:
    loop, executor = _setup(monkeypatch, tmp_path, [SIGN_IN])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.99)
        await _step(loop, run_id)
        assert (await _status(c, run_id))["waiting"]["gate"] == "confidence"
        await _assert_pc_only(c, loop, run_id, executor)
        await frontdoor.approve(run_id)  # the PC says yes to the confidence question
        await _step(loop, run_id)
        assert (await _status(c, run_id))["waiting"]["gate"] == "trust"
        await _assert_pc_only(c, loop, run_id, executor)


async def test_a_secret_at_the_thrash_guard(monkeypatch, tmp_path, secrets_on) -> None:
    action = _batch(CLICK_SAVE, SIGN_IN)
    loop, executor = _setup(monkeypatch, tmp_path, [action])
    monkeypatch.setattr(loop, "_coordinate_thrash_detected", lambda state, chosen: True)
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        assert (await _status(c, run_id))["waiting"]["gate"] == "coordinate_thrash"
        await _assert_pc_only(c, loop, run_id, executor)


def _confirming(loop, held: AgentAction | None) -> None:
    """The backend holds calls it wants a yes for (Gemini's require_confirmation)."""
    loop.policy_service.has_held_actions = lambda run_id: True
    loop.policy_service.held_action = lambda run_id, index=0, action_count=None: held


@pytest.mark.parametrize("held", [_batch(CLICK_SAVE, SIGN_IN), None], ids=["secret", "unknown"])
async def test_a_secret_in_a_held_call(monkeypatch, tmp_path, secrets_on, held) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Confirm?")
    loop, executor = _setup(monkeypatch, tmp_path, [ask])
    _confirming(loop, held)
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        await _assert_pc_only(c, loop, run_id, executor)


async def test_a_held_call_without_a_secret_can_be_approved(monkeypatch, tmp_path, secrets_on) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Confirm?")
    loop, executor = _setup(monkeypatch, tmp_path, [ask, SIGN_IN])
    _confirming(loop, CLICK_SAVE)
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        waiting = (await _status(c, run_id))["waiting"]
        assert waiting["pc_only"] is False
        yes = await c.post(f"/api/runs/{run_id}/approve", json={"question": waiting["question"]})
        assert yes.status_code == 200
        _confirming(loop, SIGN_IN)
        await _step(loop, run_id)  # that yes does not cover a secret: it pauses again
        await _assert_pc_only(c, loop, run_id, executor)


async def test_a_yes_to_another_step_never_types_a_later_secret(monkeypatch, tmp_path, secrets_on) -> None:
    loop, executor = _setup(monkeypatch, tmp_path, [PURCHASE, PURCHASE, SIGN_IN])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        question = (await _status(c, run_id))["waiting"]["question"]
        await c.post(f"/api/runs/{run_id}/approve", json={"question": question})
        await _step(loop, run_id)
        await _step(loop, run_id)
        await _assert_pc_only(c, loop, run_id, executor)
        assert (await c.post(f"/api/runs/{run_id}/approve", json={"question": question})).status_code == 409
    assert [a.text for a in executor.executed] == ["purchase now"]


async def test_a_secret_after_the_site_changed(monkeypatch, tmp_path, secrets_on) -> None:
    loop, executor = _setup(monkeypatch, tmp_path, [SIGN_IN])
    pages = ["https://one.example/login"]

    async def url_for_run(run_id: str) -> str:
        return pages[0]

    executor.current_url_for_run = url_for_run
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        await frontdoor.approve(run_id)
        pages[0] = "https://two.example/login"
        await _step(loop, run_id)
        assert "page changed" in (await _status(c, run_id))["waiting"]["reason"]
        await _assert_pc_only(c, loop, run_id, executor)


async def test_a_secret_pause_after_a_restart(monkeypatch, tmp_path, secrets_on) -> None:
    monkeypatch.setenv("OPERON_CHECKPOINTS", "on")
    first, _ = _setup(monkeypatch, tmp_path, [SIGN_IN])
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(first, run_id)
    control.reset()
    loop, executor = _setup(monkeypatch, tmp_path, [SIGN_IN])
    async with client(pair_device("again")) as c:
        await _assert_pc_only(c, loop, run_id, executor)


async def test_the_screenshot_route(monkeypatch, tmp_path) -> None:
    loop, _ = _setup(monkeypatch, tmp_path, [CLICK_SAVE])
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG")

    async def found(run_id: str, step: int):
        return image if step == 1 else None

    monkeypatch.setattr(frontdoor, "step_screenshot", found)
    async with client(pair_device()) as c:
        run_id = await _start(c)
        ok = await c.get(f"/api/runs/{run_id}/steps/1/screenshot")
        assert ok.status_code == 200 and ok.content == b"\x89PNG" and ok.headers["cache-control"] == "no-store"
        assert (await c.get(f"/api/runs/{run_id}/steps/2/screenshot")).status_code == 404


async def test_a_start_that_fails_says_nothing_about_the_pc(monkeypatch, tmp_path) -> None:
    loop, _ = _setup(monkeypatch, tmp_path, [CLICK_SAVE])

    async def broken(*args, **kwargs):
        raise frontdoor.FrontDoorError(f"cannot open {tmp_path}/browser.exe", 500)

    monkeypatch.setattr(frontdoor, "begin_run", broken)
    async with client(pair_device()) as c:
        response = await c.post("/api/runs", json={"intent": "Save the form"})
    assert response.status_code == 500 and str(tmp_path) not in response.text


async def test_a_secret_step_that_raised_a_page_dialog(monkeypatch, tmp_path, secrets_on) -> None:
    loop, executor = _setup(monkeypatch, tmp_path, [SIGN_IN])
    dialogs = [("confirm", "Sign in now?", None)]
    executor.pop_pending_dialog = lambda run_id: dialogs.pop() if executor.executed and dialogs else None
    executor.arm_accept_next_dialog = lambda run_id, kind, message: None
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        await frontdoor.approve(run_id)  # the PC lets the secret be typed
        await _step(loop, run_id)  # the page asks its own question
        waiting = (await _status(c, run_id))["waiting"]
        assert waiting["gate"] == "dialog" and waiting["pc_only"] is True
        refused = await c.post(f"/api/runs/{run_id}/approve", json={"question": waiting["question"]})
        assert refused.status_code == 409 and "approve this on the PC" in refused.json()["detail"]


async def test_a_start_page_the_policy_refuses(monkeypatch, tmp_path) -> None:
    _setup(monkeypatch, tmp_path, [CLICK_SAVE])
    async with client(pair_device()) as c:
        response = await c.post("/api/runs", json={"intent": "x", "start_url": "file:///etc/passwd"})
    assert response.status_code == 400 and "start_url" in response.json()["detail"]


async def test_a_blocked_step_is_approved_on_the_pc_only(monkeypatch, tmp_path) -> None:
    gate = TrustGate(enabled=True, deny=("purchase",))
    loop, executor = _setup(monkeypatch, tmp_path, [PURCHASE], gate=gate)
    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        waiting = (await _status(c, run_id))["waiting"]
        assert waiting["verdict"] == "deny" and waiting["pc_only"] is True
        refused = await c.post(f"/api/runs/{run_id}/approve", json={"question": waiting["question"]})
        assert refused.status_code == 409 and "approve this on the PC" in refused.json()["detail"]
        assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER
        no = await c.post(f"/api/runs/{run_id}/decline", json={"question": waiting["question"]})
        assert no.status_code == 200
    assert executor.executed == []


async def test_a_no_for_an_older_question_does_not_land_on_a_newer_one(monkeypatch, tmp_path) -> None:
    loop, executor = _setup(monkeypatch, tmp_path, [PURCHASE])
    resume = tasks.resume_and_schedule

    async def another_pause_lands_first(a_loop, run_id, **kwargs):
        record = await a_loop.run_store.get_run(run_id)
        record.pause_reason = "A newer question"
        record.pending_approval = record.pending_approval.model_copy(update={"reason": "A newer question"})
        return await resume(a_loop, run_id, **kwargs)

    async with client(pair_device()) as c:
        run_id = await _start(c)
        await _step(loop, run_id)
        question = (await _status(c, run_id))["waiting"]["question"]
        monkeypatch.setattr(tasks, "resume_and_schedule", another_pause_lands_first)
        no = await c.post(f"/api/runs/{run_id}/decline", json={"question": question})
    assert no.status_code == 409, no.text
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER
    assert control.peek_override_hint(run_id) is None and executor.executed == []


def test_every_file_action_of_the_file_guard_is_refused_for_a_phone() -> None:
    assert ActionType.TOOL in FILE_PATH_ACTIONS  # tools have their own allow-list
    refused = {ActionType.READ_TEXT, ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE}
    assert refused <= FILE_PATH_ACTIONS
    for kind in FILE_PATH_ACTIONS - {ActionType.TOOL}:
        assert phone_refusal(AgentAction(action_type=kind, x=1, y=2, text="/etc/passwd", selector="body")), kind


@pytest.mark.parametrize(
    "error", [OSError("disk gone"), frontdoor.FrontDoorError("Run not found", 404)], ids=["oserror", "404"]
)
async def test_a_status_read_that_fails_after_a_start_still_gives_the_run_id(monkeypatch, tmp_path, error) -> None:
    loop, _ = _setup(monkeypatch, tmp_path, [CLICK_SAVE])

    async def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(frontdoor, "run_status", broken)
    async with client(pair_device()) as c:
        response = await c.post("/api/runs", json={"intent": "Save the form"})
    assert response.status_code == 202, response.text
    assert list(response.json()) == ["run_id"]
    assert await loop.run_store.get_run(response.json()["run_id"])


async def test_a_start_that_fails_before_there_is_a_task_keeps_its_words(monkeypatch, tmp_path) -> None:
    _setup(monkeypatch, tmp_path, [CLICK_SAVE])

    async def broken(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(frontdoor, "begin_run", broken)
    async with client(pair_device()) as c:
        response = await c.post("/api/runs", json={"intent": "Save the form"})
    assert response.status_code == 500
    assert response.json()["detail"] == "Operon could not start that task. Look at the PC."
