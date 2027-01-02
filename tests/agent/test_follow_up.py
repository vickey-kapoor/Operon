"""KAN-554: a follow-up task after one ends. A real AgentLoop and model backends with scripted model clients."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.follow_up import MAX_ACCOUNT_CHARS, build_account, earlier_task_note
from operon.agent.policy.thin import OwnDoneVerifier
from operon.api import frontdoor
from operon.api.runtime import loops as _loops
from operon.core.paths import prompts_dir
from operon.core.secret_text import register_typed_secret
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.plan import RunningPlan
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.state import AgentState
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store.run_store import FileBackedRunStore
from tests.fixtures.frontdoor import build_loop

FIRST = "Find the price of the blue lamp"
NEXT = "Now also do this: find the red lamp"
PASSWORD = "hunter2-sekret"
CARD = "4111 1111 1111 1111"
RECORD = "Record of an earlier task"


def _click() -> dict:
    call = {"name": "click_at", "args": {"x": 500, "y": 500}}
    return {
        "perception": {"summary": "s", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
        "function_call": call,
        "function_calls": [call],
        "rationale": "open the lamp listing",
        "confidence": 0.9,
        "model_content": {"parts": [{"function_call": call}]},
    }


def _done(text: str) -> dict:
    return {
        "action": {"action_type": "wait"},
        "perception": {"summary": text, "page_hint": "unknown", "visible_elements": [], "confidence": 0.9},
        "rationale": text,
        "confidence": 0.9,
        "model_content": {"parts": [{"text": text}]},
    }


class ScriptedClient:
    def __init__(self, replies: list[dict]) -> None:
        self.replies = list(replies)
        self.requests: list[str] = []

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.requests.append(json.dumps([p.get("text", "") for c in contents for p in c.get("parts", [])]))
        return self.replies.pop(0)

    def build_function_response_content(self, *, function_name, screenshot_path, current_url, error=None) -> dict:
        return {"role": "user", "parts": [{"function_response": {"name": function_name, "response": {}}}, {"inline_data": {"data": ""}}]}


def _loop(monkeypatch, tmp_path: Path, replies: list[dict]):
    """The real loop with the real Gemini computer-use backend as perception and policy."""
    loop, executor = build_loop(monkeypatch, tmp_path, [])
    client = ScriptedClient(replies)
    backend = BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")
    frame = CaptureFrame(artifact_path=str(tmp_path / "f.png"), width=1000, height=1000, mime_type="image/png")
    (tmp_path / "f.png").write_bytes(b"png")
    loop.capture_service = SimpleNamespace(capture=AsyncMock(return_value=frame))
    loop.perception_service = backend
    loop.policy_service = backend
    loop.verifier_service = OwnDoneVerifier()
    loop.run_store = FileBackedRunStore(tmp_path, environment="browser")
    monkeypatch.setattr(_loops, "get_agent_loop", lambda: loop)
    return loop, executor, client


async def _run(loop, request: RunTaskRequest, steps: int = 5) -> AgentState:
    run_id = (await loop.start_run(request)).run_id
    for _ in range(steps):
        response = await loop.step_run(StepRequest(run_id=run_id))
        if response.status in {RunStatus.SUCCEEDED, RunStatus.FAILED}:
            break
    return await loop.run_store.get_run(run_id)


@pytest.mark.asyncio
async def test_the_follow_ups_model_request_holds_the_earlier_history(monkeypatch, tmp_path) -> None:
    loop, executor, client = _loop(monkeypatch, tmp_path, [_click(), _done("The blue lamp costs 40."), _done("ok")])
    first = await _run(loop, RunTaskRequest(intent=FIRST, start_url="https://shop.example/lamps"))
    assert first.status is RunStatus.SUCCEEDED
    saved = (tmp_path / first.run_id / "state.json").read_text(encoding="utf-8")
    opened = len(executor.executed)

    # As after a restart: nothing of the earlier run is left in memory.
    loop.run_store = FileBackedRunStore(tmp_path, environment="browser")
    second = await _run(loop, RunTaskRequest(intent=NEXT, follow_up_of=first.run_id), steps=1)

    request = client.requests[-1]
    for expected in (NEXT, RECORD, FIRST, "clicked (", "open the lamp listing", "The blue lamp costs 40.", "succeeded"):
        assert expected in request
    assert second.run_id != first.run_id and second.intent == NEXT and second.follow_up_of == first.run_id
    assert (tmp_path / first.run_id / "state.json").read_text(encoding="utf-8") == saved  # only read
    assert executor.executed[opened].url == "https://shop.example/lamps"  # the earlier start page
    assert RECORD not in client.requests[0]


@pytest.mark.asyncio
async def test_a_step_limit_run_can_be_followed_and_chains_keep_the_older_task(monkeypatch, tmp_path) -> None:
    loop, _executor, client = _loop(monkeypatch, tmp_path, [_click(), _done("done"), _done("done")])
    first = await _run(loop, RunTaskRequest(intent=FIRST, max_steps=1))
    assert first.status is RunStatus.FAILED

    second = await _run(loop, RunTaskRequest(intent=NEXT, follow_up_of=first.run_id))
    third = await _run(loop, RunTaskRequest(intent="And the green one", follow_up_of=second.run_id), steps=1)

    assert "max_step_limit_reached" in second.earlier_task
    assert FIRST in third.earlier_task and NEXT in third.earlier_task
    assert third.earlier_requests == [FIRST, NEXT]
    assert "The task before that one" in client.requests[-1]


@pytest.mark.asyncio
async def test_the_account_holds_no_typed_password_or_card_number(monkeypatch, tmp_path) -> None:
    loop, _executor, client = _loop(
        monkeypatch, tmp_path, [_click(), _done(f"Signed in with {PASSWORD} and paid with {CARD}."), _done("ok")]
    )
    first = await _run(loop, RunTaskRequest(intent=f"Sign in with {PASSWORD}"))
    register_typed_secret(PASSWORD)

    second = await _run(loop, RunTaskRequest(intent=NEXT, follow_up_of=first.run_id), steps=1)

    for text in (second.earlier_task, client.requests[-1], (tmp_path / second.run_id / "state.json").read_text("utf-8")):
        assert PASSWORD not in text and CARD not in text
    assert "[secret]" in second.earlier_task


@pytest.mark.asyncio
async def test_a_long_history_is_bounded_and_keeps_the_newest_actions(monkeypatch, tmp_path) -> None:
    clicks = [dict(_click(), rationale=f"reason number {n:03d} " + "x" * 300) for n in range(60)]
    loop, _executor, _client = _loop(monkeypatch, tmp_path, [*clicks, _done("done"), _done("ok")])
    first = await _run(loop, RunTaskRequest(intent=FIRST, max_steps=100), steps=61)
    second = await _run(loop, RunTaskRequest(intent=NEXT, follow_up_of=first.run_id), steps=1)

    account = second.earlier_task
    assert len(account) <= MAX_ACCOUNT_CHARS
    assert "reason number 059" in account and "reason number 000" not in account
    assert "earlier actions left out" in account


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "environment", "code", "words"),
    [
        (RunStatus.RUNNING, "browser", 409, "has not ended"),
        (RunStatus.WAITING_FOR_USER, "browser", 409, "has not ended"),
        (RunStatus.SUCCEEDED, "desktop", 409, "must be a desktop run"),
        (None, "browser", 404, "no run"),
    ],
)
async def test_a_run_that_cannot_be_followed_is_refused_before_anything_starts(
    monkeypatch, tmp_path, status, environment, code, words
) -> None:
    loop, executor, client = _loop(monkeypatch, tmp_path, [])
    run_id = "no-such-run"
    if status is not None:
        record = loop.run_store.create_run(intent=FIRST)
        record.environment = environment
        record.status = status
        await loop.run_store.save_state(record)
        run_id = record.run_id
    before = sorted(p.name for p in tmp_path.iterdir())
    request = RunTaskRequest(intent=NEXT, follow_up_of=run_id, start_url="https://shop.example")

    with pytest.raises(frontdoor.FrontDoorError, match=words) as refused:
        await frontdoor.begin_run(request, "browser", auto_run=False, loop_factory=lambda: loop)
    with pytest.raises(ValueError, match=words):
        await loop.start_run(request)

    assert refused.value.status == code
    assert sorted(p.name for p in tmp_path.iterdir()) == before and not executor.executed and not client.requests


def test_a_run_id_that_is_not_a_plain_name_is_refused() -> None:
    with pytest.raises(ValueError, match="follow_up_of"):
        RunTaskRequest(intent=NEXT, follow_up_of="../x")


@pytest.mark.asyncio
async def test_a_start_page_that_was_masked_is_not_opened(monkeypatch, tmp_path) -> None:
    loop, executor, _client = _loop(monkeypatch, tmp_path, [])
    record = loop.run_store.create_run(intent=FIRST, start_url="https://shop.example/?q=[secret]")
    record.status = RunStatus.CANCELLED
    await loop.run_store.save_state(record)

    await loop.start_run(RunTaskRequest(intent=NEXT, follow_up_of=record.run_id))

    assert not executor.executed


@pytest.mark.asyncio
async def test_the_planner_and_the_checkers_are_told_about_the_earlier_task() -> None:
    from operon.agent.task_files import task_as_read

    state = AgentState(run_id="r", intent=NEXT, status=RunStatus.RUNNING)
    assert task_as_read(state) == NEXT and earlier_task_note(state) == ""
    state.earlier_requests = [FIRST]
    state.earlier_task = "Actions: clicked"
    assert task_as_read(state).startswith(NEXT) and FIRST in task_as_read(state)
    assert "clicked" not in task_as_read(state)  # the safety checks get the person's words only


@pytest.mark.asyncio
async def test_every_backend_sends_the_record_and_nothing_for_a_normal_run(tmp_path: Path) -> None:
    from operon.agent.backends.model_adapter.images import prepare_image
    from tests.agent.backends.model_adapter.test_openai_native import (
        _backend as openai_backend,
    )

    plain = AgentState(run_id="r", intent=NEXT, status=RunStatus.RUNNING)
    follow = plain.model_copy(update={"earlier_task": "Instruction: the blue lamp"})
    gemini = BrowserComputerUseBackend(client=None, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")
    claude = BrowserClaudeComputerUseBackend(client=None, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")

    async def claude_prompt(state: AgentState) -> str:
        from operon.agent.backends.browser_claude_computer_use import _ConversationState

        message = await claude._next_user_message(_ConversationState(), state=state, image="", media_type="image/png")
        return message["content"][0]["text"]

    path = tmp_path / "s.png"
    from PIL import Image

    Image.new("RGB", (64, 64), "white").save(path)
    openai = openai_backend(tmp_path)

    async def openai_prompt(state: AgentState) -> str:
        from operon.agent.backends.model_adapter.openai_native import _Conversation

        image = prepare_image(path, openai.profile.image)
        items, _advice = await openai._input(_Conversation(), state, image, "")
        return items[0]["content"][0]["text"]

    for prompt in (gemini._render_prompt(follow), await claude_prompt(follow), await openai_prompt(follow)):
        assert "Instruction: the blue lamp" in prompt and RECORD in prompt
    note = earlier_task_note(follow)
    assert gemini._render_prompt(follow) == gemini._render_prompt(plain) + note
    assert await claude_prompt(follow) == await claude_prompt(plain) + note
    assert await openai_prompt(follow) == await openai_prompt(plain) + note


@pytest.mark.asyncio
async def test_a_follow_up_of_a_run_with_files_keeps_the_download_warning(monkeypatch, tmp_path) -> None:
    from operon.api.run_export import manifest_bytes

    loop, _executor, _client = _loop(monkeypatch, tmp_path, [])
    first = loop.run_store.create_run(intent=FIRST)
    first.work_folder, first.status = str(tmp_path), RunStatus.SUCCEEDED
    await loop.run_store.save_state(first)
    run_id = first.run_id
    for _ in range(2):  # the follow-up, and the follow-up of that one
        run_id = (await loop.start_run(RunTaskRequest(intent=NEXT, follow_up_of=run_id))).run_id
        note = json.loads(manifest_bytes([], tmp_path / run_id))["note"]
        assert "files or a folder" in note
        record = await loop.run_store.get_run(run_id)
        record.status = RunStatus.CANCELLED
        await loop.run_store.save_state(record)


@pytest.mark.parametrize("logged", [True, False])
def test_the_account_keeps_the_answer_the_plan_held(logged: bool) -> None:
    stop = AgentAction(action_type=ActionType.STOP)
    executed = ExecutedAction(action=stop, success=True, detail="stopped")
    answer = f"The lamp costs 40, sold with {PASSWORD}."
    register_typed_secret(PASSWORD)
    earlier = AgentState(run_id="r", intent=FIRST, status=RunStatus.SUCCEEDED, action_history=[executed])
    rows = []
    if logged:
        decision = PolicyDecision(action=stop, rationale="Done. " + "x" * 2000, confidence=0.9, active_subgoal="s")
        rows = [SimpleNamespace(executed_action=executed, policy_decision=decision, plan_answer=answer,
                                verification_result=None)]
    else:
        earlier.running_plan = RunningPlan(steps=[], answer=answer)

    account = build_account(earlier, rows)

    final = next(line for line in account.splitlines() if line.startswith("Final message: "))
    assert "The lamp costs 40, sold with [secret]." in final and PASSWORD not in account
    assert final.count("The lamp costs 40") == 1


@pytest.mark.parametrize("logged", [True, False])
@pytest.mark.parametrize("accepted", [True, False])
def test_the_account_has_no_final_message_from_a_done_sent_back(logged: bool, accepted: bool) -> None:
    stop = AgentAction(action_type=ActionType.STOP, text="The lamp costs 40.")
    executed = ExecutedAction(action=stop, success=True, detail="stopped")
    check = VerificationResult(status=VerificationStatus.SUCCESS if accepted else VerificationStatus.UNCERTAIN,
                               expected_outcome_met=accepted,
                               stop_condition_met=accepted, reason="checked")
    earlier = AgentState(run_id="r", intent=FIRST, status=RunStatus.FAILED, action_history=[executed],
                         verification_history=[check])
    rows = []
    if logged:
        decision = PolicyDecision(action=stop, rationale="Done.", confidence=0.9, active_subgoal="s")
        rows = [SimpleNamespace(executed_action=executed, policy_decision=decision, plan_answer="40",
                                verification_result=check)]

    assert ("Final message: " in build_account(earlier, rows)) is accepted
