"""KAN-574: OPERON_STUCK_MODEL asks a stronger model for the one step after a run goes wrong. A real AgentLoop,
BrowserComputerUseBackend and HTTP client over a fake transport: no server, no screen, no paid call."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from operon.agent import control as run_control
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
from operon.api.runtime_config import validate_modes
from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient
from operon.core.paths import prompts_dir
from operon.core.settings import get_settings
from operon.executor.browser_adapter import BrowserExecutor
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.usage import estimate_usage_cost
from operon.store.background_writer import bg_writer
from tests.fixtures.frontdoor import build_loop

NORMAL = "gemini-3.5-flash-lite"
STRONG = "gemini-3.8-flash"


class FakeGemini:
    """Answers every request with one click and records which model it went to."""

    def __init__(self, *, same_spot: bool = False) -> None:
        self.same_spot = same_spot
        self.models: list[str] = []
        self.payloads: list[dict] = []
        self.refuse = lambda model, body: False
        self.refuse_status = 400
        self.times_out = lambda model, body: False
        # The next requests get these replies, in order; later ones are answered as usual.
        self.replies: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        model = request.url.path.rsplit("/", 1)[-1].split(":")[0]
        body = request.content.decode()
        self.models.append(model)
        self.payloads.append(json.loads(body))
        if self.times_out(model, body):
            raise httpx.ReadTimeout("slow", request=request)
        reply = self.replies.pop(0) if self.replies else "ok"
        if reply in ("unreadable", "blocked"):  # billed, but not an answer
            feedback = {"promptFeedback": {"blockReason": "OTHER"}} if reply == "blocked" else {}
            usage = {"promptTokenCount": 1000, "candidatesTokenCount": 100}
            return httpx.Response(200, json={"usageMetadata": usage, **feedback})
        if reply == "http_error" or self.refuse(model, body):
            return httpx.Response(self.refuse_status, json={"error": {"message": "refused"}})
        x = 100 if self.same_spot else 100 + 50 * len(self.models)
        call = {"name": "click_at", "args": {"x": x, "y": x}}
        if reply == "confirm":
            call["args"]["safety_decision"] = {"decision": "require_confirmation", "explanation": "Saves."}
        part = {"functionCall": call, "thoughtSignature": f"signed-by-{model}"}
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                **({} if reply == "no_usage" else {
                    "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100},
                }),
            },
        )


class Executor:
    """Fails the actions of the steps named in ``fail`` (counted from 1)."""

    def __init__(self, fail: set[int]) -> None:
        self.fail = fail
        self.executed = []
        self.viewport_size = (100, 100)

    async def execute(self, action):
        self.executed.append(action)
        ok = len(self.executed) not in self.fail
        return ExecutedAction(action=action, success=ok, detail="ok" if ok else "did not run")


def _build(monkeypatch, tmp_path: Path, *, stuck: str = STRONG, fail: set[int] = frozenset(), same_spot: bool = False):
    monkeypatch.setenv("OPERON_STUCK_MODEL", stuck)
    fake = FakeGemini(same_spot=same_spot)
    client = GeminiComputerUseHttpClient(
        model=NORMAL, api_key="fake-test-key", max_retries=0, transport=httpx.MockTransport(fake)
    )
    backend = BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")
    loop, _ = build_loop(monkeypatch, tmp_path, [])
    executor = Executor(set(fail))

    async def capture(record) -> CaptureFrame:
        path = loop._before_artifact_path(record.run_id, record.step_count + 1)
        Image.new("RGB", (100, 100), "white").save(path)
        return CaptureFrame(artifact_path=path, width=100, height=100)

    loop.capture_service.capture = capture
    loop.perception_service = backend
    loop.policy_service = ThinPolicy(backend)
    loop.executor = executor
    loop.executor_adapter = BrowserExecutor(executor)
    loop.verifier_service = OwnDoneVerifier()
    loop.recovery_manager = ThinRecovery()
    return loop, fake, executor, backend


async def _drive(loop, run_id: str, steps: int):
    for _ in range(steps):
        await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()
    state = await loop.run_store.get_run(run_id)
    assert state.status is RunStatus.RUNNING, state.stop_reason
    return state


def _usage(loop, run_id: str, step: int) -> dict:
    path = loop._run_dir(run_id) / f"step_{step}" / "computer_use_usage.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _cost(model: str) -> float:
    return estimate_usage_cost(provider="gemini", model=model, input_tokens=1000, output_tokens=100)[2]


def _source(loop, run_id: str, step: int) -> str:
    rows = [json.loads(line) for line in Path(loop._run_log_path(run_id)).read_text(encoding="utf-8").splitlines()]
    return [row["decision_source"] for row in rows if row.get("step_index") == step][-1]


@pytest.mark.parametrize(("third", "answered"), [
    (["no_usage"], STRONG),
    (["unreadable", "no_usage"], NORMAL),  # the only usage of the step is the failed stronger call's
])
async def test_a_stuck_step_without_usage_names_the_model_that_answered(monkeypatch, tmp_path, third, answered) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, fail={1, 2})
    fake.replies = ["ok", "ok", *third]
    run_id = loop.run_store.create_run("Save the form", model=NORMAL).run_id
    await _drive(loop, run_id, 4)

    assert fake.models[2] == STRONG and fake.models[1 + len(third)] == answered
    assert _source(loop, run_id, 3) == f"[LLM] gemini:{answered}"  # the unreported call still leaves a record
    assert _source(loop, run_id, 4) == f"[LLM] gemini:{NORMAL}"


async def test_approved_calls_of_the_stronger_turn_are_labelled_with_it(monkeypatch, tmp_path) -> None:
    loop, fake, executor, _ = _build(monkeypatch, tmp_path, fail={1, 2})
    fake.replies = ["ok", "ok", "confirm"]
    run_id = loop.run_store.create_run("Save the form", model=NORMAL).run_id
    await _drive(loop, run_id, 2)
    await loop.step_run(StepRequest(run_id=run_id))  # pauses for the person's yes
    await loop.resume_run(run_id)
    await _drive(loop, run_id, 1)

    assert fake.models == [NORMAL, NORMAL, STRONG] and len(executor.executed) == 3
    state = await loop.run_store.get_run(run_id)
    assert _source(loop, run_id, state.step_count) == f"[LLM] {STRONG}"


async def test_two_failed_checks_send_only_the_next_step_to_the_stronger_model(monkeypatch, tmp_path) -> None:
    loop, fake, executor, _ = _build(monkeypatch, tmp_path, fail={1, 2, 3})
    run_id = loop.run_store.create_run("Save the form").run_id
    state = await _drive(loop, run_id, 5)

    # Step 3 also failed, but the stronger step's own result is not counted.
    assert fake.models == [NORMAL, NORMAL, STRONG, NORMAL, NORMAL]
    assert len(executor.executed) == 5  # every action ran as the model gave it
    assert state.stuck_model_steps == [{"step": 3, "model": STRONG, "reason": "failed_checks", "fell_back": False}]
    assert _usage(loop, run_id, 3)["model"] == STRONG
    assert _usage(loop, run_id, 3)["estimated_cost_usd"] == pytest.approx(_cost(STRONG))
    assert _usage(loop, run_id, 4)["model"] == NORMAL
    assert _cost(STRONG) != _cost(NORMAL)


async def test_one_failed_check_between_passes_changes_nothing(monkeypatch, tmp_path) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, fail={1, 3})
    run_id = loop.run_store.create_run("Save the form").run_id
    state = await _drive(loop, run_id, 5)
    assert fake.models == [NORMAL] * 5 and state.stuck_model_steps is None


@pytest.mark.parametrize("kind", ["correction", "message"])
async def test_the_persons_words_start_the_failed_check_count_over(monkeypatch, tmp_path, kind) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, fail={1, 2})
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 2)  # a stronger step is now due
    if kind == "correction":
        run_control.set_override_hint(run_id, "use the other button")
    else:
        run_control.queue_note(run_id, "use the other button")
    state = await _drive(loop, run_id, 1)
    assert fake.models == [NORMAL] * 3 and state.stuck_model_steps is None


async def test_a_resume_starts_the_failed_check_count_over(monkeypatch, tmp_path) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, fail={1, 2})
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 2)
    await loop.run_store.set_status(run_id, RunStatus.WAITING_FOR_USER)
    await loop.resume_run(run_id)
    state = await _drive(loop, run_id, 1)
    assert fake.models == [NORMAL] * 3 and state.stuck_model_steps is None


async def test_off_by_default(monkeypatch, tmp_path) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, stuck="", fail={1, 2, 3, 4})
    run_id = loop.run_store.create_run("Save the form").run_id
    state = await _drive(loop, run_id, 5)
    assert fake.models == [NORMAL] * 5 and state.stuck_model_steps is None


async def test_a_new_loop_sends_one_step_to_the_stronger_model(monkeypatch, tmp_path) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, same_spot=True)
    run_id = loop.run_store.create_run("Save the form").run_id
    state = await _drive(loop, run_id, 8)
    assert fake.models.count(STRONG) == 1 and fake.models[0] == NORMAL
    [entry] = state.stuck_model_steps
    assert entry["reason"] == "loop" and fake.models[entry["step"] - 1] == STRONG
    assert state.loop_flag is None  # no OPERON_LOOP_FLAG needed


async def test_a_failing_stronger_model_leaves_the_step_to_the_normal_one(monkeypatch, tmp_path) -> None:
    loop, fake, executor, _ = _build(monkeypatch, tmp_path, fail={1, 2})
    fake.refuse = lambda model, body: model == STRONG
    run_id = loop.run_store.create_run("Save the form").run_id
    state = await _drive(loop, run_id, 4)

    assert fake.models == [NORMAL, NORMAL, STRONG, NORMAL, NORMAL]
    assert len(executor.executed) == 4
    assert state.stuck_model_steps == [{"step": 3, "model": STRONG, "reason": "failed_checks", "fell_back": True}]
    assert _usage(loop, run_id, 3)["model"] == NORMAL


async def test_a_refused_signature_is_replaced_once_and_kept_only_if_that_works(monkeypatch, tmp_path) -> None:
    loop, fake, _, backend = _build(monkeypatch, tmp_path, fail={1, 2})
    fake.refuse = lambda model, body: model == NORMAL and f"signed-by-{STRONG}" in body
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 5)

    assert fake.models == [NORMAL, NORMAL, STRONG, NORMAL, NORMAL, NORMAL]
    retried = json.dumps(fake.payloads[4])
    assert "skip_thought_signature_validator" in retried and f"signed-by-{STRONG}" not in retried
    assert f"signed-by-{NORMAL}" in retried  # only the stronger model's turn is rewritten
    kept = json.dumps(backend._conversations[run_id].contents)
    assert "skip_thought_signature_validator" in kept and f"signed-by-{STRONG}" not in kept


async def test_a_retry_that_also_fails_keeps_the_signature(monkeypatch, tmp_path) -> None:
    loop, fake, _, backend = _build(monkeypatch, tmp_path, fail={1, 2})
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 3)
    conversation = backend._conversations[run_id]  # the failed step ends the run, which drops it from the backend
    fake.refuse = lambda model, body: True
    await loop.step_run(StepRequest(run_id=run_id))

    assert fake.models[3:] == [NORMAL, NORMAL]  # one try, one retry
    assert f"signed-by-{STRONG}" in json.dumps(conversation.contents)


async def test_a_timed_out_stronger_call_asks_no_other_model(monkeypatch, tmp_path) -> None:
    loop, fake, executor, _ = _build(monkeypatch, tmp_path, fail={1, 2})
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 2)
    fake.times_out = lambda model, body: model == STRONG
    await loop.step_run(StepRequest(run_id=run_id))

    assert fake.models[2:] == [STRONG]  # no call to the normal model
    assert len(executor.executed) == 2


@pytest.mark.parametrize("failure", ["timeout", 403])
async def test_only_a_400_retries_without_the_signatures(monkeypatch, tmp_path, failure) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, fail={1, 2})
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 3)  # history now holds the stronger model's signature
    if failure == "timeout":
        fake.times_out = lambda model, body: True
    else:
        fake.refuse, fake.refuse_status = lambda model, body: True, failure
    await loop.step_run(StepRequest(run_id=run_id))

    assert fake.models[3:] == [NORMAL]  # one try, no retry


async def test_a_billed_call_that_failed_is_counted_under_the_model_that_answered(monkeypatch, tmp_path) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, fail={1, 2})
    answer = fake.__call__

    def unreadable_from_strong(request: httpx.Request) -> httpx.Response:
        response = answer(request)
        if fake.models[-1] != STRONG:
            return response
        return httpx.Response(200, json={"usageMetadata": json.loads(response.content)["usageMetadata"]})

    loop.perception_service.client._transport = httpx.MockTransport(unreadable_from_strong)
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 3)

    usage = _usage(loop, run_id, 3)
    assert usage["model"] == NORMAL and usage["request_count"] == 2
    assert usage["estimated_cost_usd"] == pytest.approx(_cost(STRONG) + _cost(NORMAL))


@pytest.mark.parametrize(("retry", "billed"), [("unreadable", 2), ("http_error", 1), ("blocked", 2)])
async def test_a_blocked_requests_cost_is_kept_when_its_retry_fails(monkeypatch, tmp_path, retry, billed) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, fail={4, 5})
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 5)  # enough screenshots that the retry has some to drop
    fake.replies = ["blocked", retry]
    if retry == "blocked":  # blocked twice ends the step: no fallback
        await loop.step_run(StepRequest(run_id=run_id))
        await bg_writer.flush()
        answered = 0
    else:
        await _drive(loop, run_id, 1)
        answered = 1

    assert fake.models[5:] == [STRONG, STRONG] + [NORMAL] * answered
    usage = _usage(loop, run_id, 6)
    assert usage["request_count"] == billed + answered
    assert usage["estimated_cost_usd"] == pytest.approx(billed * _cost(STRONG) + answered * _cost(NORMAL))


async def test_the_signature_retry_that_fails_keeps_every_billed_call(monkeypatch, tmp_path) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, fail={4, 5})
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 6)  # step 6 is the stronger model's, so history holds its signature
    fake.replies = ["http_error", "blocked", "unreadable"]
    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    assert fake.models[6:] == [NORMAL] * 3
    usage = _usage(loop, run_id, 7)
    assert usage["request_count"] == 2
    assert usage["estimated_cost_usd"] == pytest.approx(2 * _cost(NORMAL))


async def test_a_step_where_both_models_fail_still_records_what_was_billed(monkeypatch, tmp_path) -> None:
    loop, fake, _, _ = _build(monkeypatch, tmp_path, fail={1, 2})
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 2)
    fake.replies = ["unreadable", "unreadable"]
    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    assert fake.models[2:4] == [STRONG, NORMAL]
    usage = _usage(loop, run_id, 3)
    assert usage["request_count"] == len(fake.models) - 2
    assert usage["estimated_cost_usd"] == pytest.approx(_cost(STRONG) + _cost(NORMAL))


async def test_runs_that_share_a_client_do_not_see_each_others_model() -> None:
    from operon.clients.gemini_computer_use import use_model

    client = GeminiComputerUseHttpClient(model=NORMAL, api_key="fake-test-key")
    inside, checked = asyncio.Event(), asyncio.Event()

    async def strong() -> str:
        with use_model(STRONG):
            inside.set()
            await checked.wait()
            return client.model

    async def other() -> str:
        await inside.wait()
        seen = client.model
        checked.set()
        return seen

    assert await asyncio.gather(strong(), other()) == [STRONG, NORMAL]
    assert client.model == NORMAL


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "gemini-9.9-nope"])
def test_a_model_that_is_not_a_priced_gemini_model_is_refused_at_startup(monkeypatch, model) -> None:
    monkeypatch.setenv("OPERON_STUCK_MODEL", model)
    assert any("OPERON_STUCK_MODEL" in error for error in validate_modes(get_settings()))


@pytest.mark.parametrize("model", ["", STRONG])
def test_a_priced_model_or_none_starts(monkeypatch, model) -> None:
    monkeypatch.setenv("OPERON_STUCK_MODEL", model)
    assert not any("OPERON_STUCK_MODEL" in error for error in validate_modes(get_settings()))
