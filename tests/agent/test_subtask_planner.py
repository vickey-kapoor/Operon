"""KAN-396: a planner model gives the screen model one subtask at a time (OPERON_SUBTASK_PLANNER)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from operon.agent import control
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.policy.thin import OwnDoneVerifier, ThinRecovery
from operon.agent.policy.trust_gate import TrustGate
from operon.agent.subtask_planner import (
    MAX_PLANNER_CALLS,
    PlannerConfigError,
    check_planner_config,
    done_note,
    impossible_note,
    parse_reply,
    subtask_note,
)
from operon.api.run_usage import summarize_run_usage
from operon.clients.anthropic import AnthropicHttpClient
from operon.core import secret_text, vault
from operon.core.running_plan_switch import running_plan_on
from operon.core.settings import Settings
from operon.models.common import RunStatus, RunTaskRequest, StepRequest, StopReason
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.usage import ModelUsage, run_spend_usd
from operon.models.verification import VerificationStatus
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

DONE = AgentAction(action_type=ActionType.STOP)


def reply(status: str = "continue", *, now: str = "Click Save", later: str = "Check the page", answer: str = "",
          reason: str = "r") -> str:
    subtasks = [{"text": now, "status": "now"}, {"text": later, "status": "todo"}] if status == "continue" else []
    return json.dumps({"status": status, "subtasks": subtasks, "answer": answer, "reason": reason})


class Planner:
    """A scripted planner model: replies in order, then the last one again."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies) or [reply()]
        self.prompts: list[str] = []
        self.before = None
        self._usage: ModelUsage | None = None

    async def generate_judgement(self, prompt: str, **_kwargs) -> str:
        self.prompts.append(prompt)
        if self.before is not None:
            await self.before()
        answer = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(answer, BaseException):
            raise answer
        self._usage = ModelUsage(provider="anthropic", model="claude-opus-5-5", request_kind="judgement",
                                 input_tokens=100, output_tokens=10, estimated_cost_usd=0.25)
        return answer

    def latest_usage(self) -> ModelUsage | None:
        return self._usage


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_SUBTASK_PLANNER", "on")
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    control.reset()


def build(monkeypatch, tmp_path: Path, actions, planner: Planner, *, gate=None):
    loop, executor = build_loop(monkeypatch, tmp_path, actions, gate=gate or TrustGate(enabled=False))
    (tmp_path / "f.png").write_bytes(b"\x89PNG\r\n")
    loop.verifier_service = OwnDoneVerifier()
    loop.recovery_manager = ThinRecovery()
    loop.subtask_planner_client = planner
    notes: list[tuple[str, str]] = []
    loop.perception_service.add_advisory_hints = lambda hints, source="", run_id="": notes.extend(
        (source, hint) for hint in hints
    )
    return loop, executor, notes


def says(loop, *words: str) -> None:
    """Decision ``n`` carries ``words[n]`` as the model's words (the last one repeats)."""
    choose = loop.policy_service.choose_action
    left = list(words)

    async def choose_action(*args, **kwargs):
        decision = await choose(*args, **kwargs)
        return decision.model_copy(update={"rationale": left.pop(0) if len(left) > 1 else left[0]})

    loop.policy_service.choose_action = choose_action


async def start(loop, max_steps: int = 20, **body) -> str:
    run = await loop.start_run(RunTaskRequest(intent="Save the form", max_steps=max_steps, **body))
    return run.run_id


async def step(loop, run_id: str):
    await loop.step_run(StepRequest(run_id=run_id))
    return await loop.run_store.get_run(run_id)


def rows(tmp_path: Path, run_id: str) -> list[dict]:
    lines = (tmp_path / run_id / "run.jsonl").read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, lines) if "executed_action" in row]


# ── parser and config ─────────────────────────────────────────────────────────


def test_the_reply_is_parsed_and_an_unusable_one_is_refused() -> None:
    verdict, plan, reason = parse_reply("```json\n" + reply(now="Open the menu") + "\n```")
    assert verdict == "continue" and reason == "r" and plan.answer is None
    assert [(s.text, s.status) for s in plan.steps] == [("Open the menu", "now"), ("Check the page", "todo")]
    for bad in ("", "done", "[]", '{"status": "later"}', '{"status": "continue", "subtasks": []}',
                '{"status": "continue", "subtasks": [{"text": 1, "status": "now"}]}'):
        assert parse_reply(bad) is None, bad


@pytest.mark.parametrize("field", [{"now": "Click \ud800"}, {"reason": "\ud800"},
                                   {"status": "done", "answer": "\ud800"}], ids=["subtask", "reason", "answer"])
def test_a_reply_with_a_lone_surrogate_is_unusable(field) -> None:
    raw = reply(**field)  # json.dumps writes it as the escape, as a model would
    assert "\\ud800" in raw and parse_reply(raw) is None
    assert parse_reply(reply(now="Type \U0001f600")) is not None  # a whole pair is a normal character


@pytest.mark.parametrize("env, part", [
    ({"OPERON_SUBTASK_PLANNER_MODEL": "gemini-3.5-flash", "ANTHROPIC_API_KEY": "k"}, "not a Claude model"),
    ({}, "ANTHROPIC_API_KEY"),
])
def test_a_planner_that_cannot_be_used_is_refused(env, part) -> None:
    with pytest.raises(PlannerConfigError, match=part):
        check_planner_config(Settings.from_env(env))


def test_the_default_model_and_fable_pass() -> None:
    assert Settings.from_env({}).subtask_planner is False
    for model in ("claude-opus-5-5", "claude-fable-5-2"):
        check_planner_config(Settings.from_env({"ANTHROPIC_API_KEY": "k", "OPERON_SUBTASK_PLANNER_MODEL": model}))


async def test_start_run_refuses_before_any_run_is_created(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], Planner())
    loop.subtask_planner_client = None
    with pytest.raises(PlannerConfigError):
        await start(loop)
    assert not list(tmp_path.glob("*/state.json"))


# ── subtasks and reports ──────────────────────────────────────────────────────


def test_the_notes_ask_for_the_done_action_before_words_alone() -> None:
    # A format with a done action reads a words-only reply as no action, so such a report would never end the run.
    for note in (subtask_note("Click Save"), done_note()):
        assert "your done action if you have one, otherwise by replying in words" in note
    for note in (subtask_note("Click Save"), impossible_note("no such page")):
        assert "your fail or give-up action if you have one, otherwise with your done action, or in words only" in note


@pytest.mark.parametrize("acted", [True, False], ids=["after-acting", "before-acting"])
@pytest.mark.parametrize("model", ["claude", "gpt", "ui_tars"])
async def test_a_model_with_no_fail_action_that_follows_the_note_is_read_as_giving_up(
        tmp_path: Path, monkeypatch, model: str, acted: bool) -> None:
    # Claude and GPT have no fail action, and any other words from them after an action are a done.
    # UI-TARS is told of no fail action either, and must answer with an action.
    from tests.agent.backends import test_browser_claude_computer_use as claude
    from tests.agent.backends.model_adapter import conftest as adapter
    from tests.agent.backends.model_adapter import test_backend as adapter_tests
    from tests.agent.backends.model_adapter import test_openai_native as gpt

    # The planner's notes name the opening, so it counts with the give-up line's own flag off (KAN-524).
    monkeypatch.delenv("OPERON_GIVE_UP_LINE", raising=False)
    for note in (subtask_note("Click Save"), impossible_note("no such page")):
        opening = note.split('your text starting with "')[1].split('"')[0]
        words = f"{opening}the page is gone."
        state = claude._state(*([(ActionType.CLICK, True)] if acted else []))
        if model == "claude":
            backend = claude._backend(claude.ScriptedClient([
                claude._reply({"type": "text", "text": words}, stop_reason="end_turn")]))
        elif model == "gpt":
            backend = gpt._backend(gpt.ScriptedResponses([gpt._response("r1", gpt._message(words))]))
        else:
            backend = adapter_tests._backend(
                adapter.ScriptedChat([adapter.chat_reply(f"Thought: Give up.\nAction: finished(content='{words}')")]),
                profile=ModelProfile(name="ui-tars", adapter="openai_compat", parser="ui_tars", model="ui-tars"))
        decision = await backend.choose_action(state, await backend.perceive(claude._frame(tmp_path), state))
        assert decision.action.action_type is ActionType.STOP
        verdict = await OwnDoneVerifier().verify(
            state, decision, ExecutedAction(action=decision.action, success=True, detail="stop"))
        assert verdict.status is VerificationStatus.FAILURE
        assert verdict.stop_reason is StopReason.COMPLETION_UNVERIFIED


async def test_the_planner_is_told_about_given_files(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    planner = Planner()
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    await step(loop, await start(loop, files=[{"name": "form.csv", "data": "eA=="}]))
    assert "The person gave this task these files:" in planner.prompts[0] and "form.csv" in planner.prompts[0]
    assert "read what the person gave it directly" in planner.prompts[0]


async def test_a_task_without_files_has_no_line_about_them(monkeypatch, tmp_path: Path) -> None:
    planner = Planner()
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    await step(loop, await start(loop))
    assert "read what the person gave it directly" not in planner.prompts[0]


async def test_a_secret_with_a_line_break_is_masked_before_it_is_put_on_one_line(
        monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    parts = ("line1abcdef", "line2ghijkl")
    vault.set_secret("pw", "\n".join(parts))
    echo = f"it says {parts[0]}\n{parts[1]}"
    planner = Planner(reply(now=f"Type what {echo}", reason=echo), reply())
    loop, _, _ = build(monkeypatch, tmp_path, [DONE, CLICK_SAVE], planner)
    says(loop, echo)
    run_id = await start(loop)
    await step(loop, run_id)
    await step(loop, run_id)
    assert len(planner.prompts) == 2
    saved = [f for f in (tmp_path / run_id).rglob("*") if f.suffix in (".json", ".jsonl", ".txt")]
    assert not [f.name for f in saved if parts[0] in f.read_text(encoding="utf-8")]
    assert parts[0] not in planner.prompts[1]


async def test_one_call_per_subtask_and_the_note_on_every_step(monkeypatch, tmp_path: Path) -> None:
    planner = Planner()
    loop, executor, notes = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    run_id = await start(loop)
    for _ in range(3):
        record = await step(loop, run_id)

    assert len(planner.prompts) == 1 and record.subtask_planner.calls == 1
    assert [source for source, _ in notes] == ["subtask"] * 3
    assert all("Click Save" in note for _, note in notes)
    assert executor.executed == [CLICK_SAVE] * 3  # the model's action is passed through untouched
    assert [s.text for s in record.running_plan.steps] == ["Click Save", "Check the page"]
    assert [row.get("running_plan", {}).get("steps", [{}])[0].get("text") for row in rows(tmp_path, run_id)] == [
        "Click Save"] * 3


async def test_a_report_brings_the_next_subtask_and_done_ends_the_run_with_the_answer(
        monkeypatch, tmp_path: Path) -> None:
    planner = Planner(reply(), reply(now="Read the total"), reply("done", answer="The total is 42"))
    loop, _, notes = build(monkeypatch, tmp_path, [DONE], planner)
    says(loop, "Saved it.", "The page shows the total.")
    run_id = await start(loop)

    record = await step(loop, run_id)
    assert record.status is RunStatus.RUNNING
    first = rows(tmp_path, run_id)[0]
    assert first["verification_result"]["status"] == "uncertain"
    assert first["verification_result"]["reason"] == "Subtask reported; the planner gave the next one."
    assert "Saved it." in planner.prompts[1] and record.subtask_planner.subtask == "Read the total"

    record = await step(loop, run_id)
    assert record.status is RunStatus.SUCCEEDED
    assert "Read the total" in notes[-1][1]
    last = rows(tmp_path, run_id)[-1]
    assert last["plan_answer"] == "The total is 42"
    assert last["verification_result"]["reason"].endswith("The planner agrees the task is done.")
    assert last["verification_result"]["unchecked"] is True
    assert record.running_plan.answer == "The total is 42"
    assert len(planner.prompts) == 3


async def test_the_screen_model_is_not_asked_for_its_own_plan(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    seen: list[bool] = []
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], Planner())
    choose = loop.policy_service.choose_action

    async def choose_action(*args, **kwargs):
        seen.append(running_plan_on())
        return await choose(*args, **kwargs)

    loop.policy_service.choose_action = choose_action
    await step(loop, await start(loop))
    assert seen == [False]


async def test_a_words_only_reply_is_the_report(monkeypatch, tmp_path: Path) -> None:
    planner = Planner(reply(), reply(now="Try the menu"))
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    choose = loop.policy_service.choose_action

    async def choose_action(*args, **kwargs):
        decision = await choose(*args, **kwargs)
        return decision.model_copy(update={"words_only": "The button is greyed out."})

    loop.policy_service.choose_action = choose_action
    run_id = await start(loop)
    await step(loop, run_id)
    record = await step(loop, run_id)
    assert "greyed out" in planner.prompts[1] and record.subtask_planner.subtask == "Try the menu"


async def test_a_give_up_is_recovered_and_its_call_is_answered_as_not_run(monkeypatch, tmp_path: Path) -> None:
    planner = Planner(reply(), reply(now="Use the File menu"))
    loop, _, _ = build(monkeypatch, tmp_path, [DONE], planner)
    refused: list[str] = []
    loop.policy_service.refuse_last_call = lambda run_id, reason: refused.append(reason)
    says(loop, "Model gave up: no Save button")
    run_id = await start(loop)
    record = await step(loop, run_id)

    assert record.status is RunStatus.RUNNING and record.failure_cause is None
    assert refused and "did not end the run" in refused[0]
    assert record.subtask_planner.subtask == "Use the File menu"


async def test_a_give_up_stands_when_the_planner_agrees_it_is_impossible(monkeypatch, tmp_path: Path) -> None:
    planner = Planner(reply(), reply("impossible", reason="the file is gone"))
    loop, _, _ = build(monkeypatch, tmp_path, [DONE], planner)
    says(loop, "Model gave up: no file")
    record = await step(loop, await start(loop))
    assert record.status is RunStatus.FAILED and record.stop_reason is StopReason.COMPLETION_UNVERIFIED


async def test_impossible_on_a_done_report_goes_on_and_is_told_to_the_model(monkeypatch, tmp_path: Path) -> None:
    planner = Planner(reply(), reply("impossible", reason="the file is gone"))
    loop, _, notes = build(monkeypatch, tmp_path, [DONE, CLICK_SAVE], planner)
    run_id = await start(loop)
    assert (await step(loop, run_id)).status is RunStatus.RUNNING
    await step(loop, run_id)
    assert "cannot be done: the file is gone" in notes[-1][1]


async def test_a_done_on_the_last_step_is_not_a_success_when_the_task_goes_on(monkeypatch, tmp_path: Path) -> None:
    loop, _, _ = build(monkeypatch, tmp_path, [DONE], Planner(reply(), reply(now="More")))
    run_id = await start(loop, max_steps=1)
    await step(loop, run_id)
    record = await step(loop, run_id)
    assert record.status is RunStatus.FAILED and record.stop_reason is StopReason.MAX_STEP_LIMIT_REACHED


# ── failures, limits and other triggers ───────────────────────────────────────


async def test_three_failures_drop_the_planner_and_the_next_done_ends_the_run(
        monkeypatch, tmp_path: Path) -> None:
    planner = Planner(RuntimeError("HTTP 529"))
    loop, _, notes = build(monkeypatch, tmp_path, [CLICK_SAVE, CLICK_SAVE, CLICK_SAVE, DONE], planner)
    run_id = await start(loop)
    for _ in range(3):
        record = await step(loop, run_id)
    assert record.subtask_planner.solo is True and len(planner.prompts) == 3
    assert [source for source, _ in notes] == ["subtask_solo"]
    assert "finish the WHOLE remaining task" in notes[0][1]

    record = await step(loop, run_id)
    assert record.status is RunStatus.SUCCEEDED and len(planner.prompts) == 3


async def test_the_call_limit_drops_the_planner(monkeypatch, tmp_path: Path) -> None:
    planner = Planner()
    loop, _, notes = build(monkeypatch, tmp_path, [DONE], planner)
    run_id = await start(loop, max_steps=100)
    record = await step(loop, run_id)
    record.subtask_planner.calls = MAX_PLANNER_CALLS
    record = await step(loop, run_id)  # a report with no call left: not a success, the planner is dropped
    assert record.status is RunStatus.RUNNING and record.subtask_planner.solo is True
    assert notes[-1][0] == "subtask_solo" and len(planner.prompts) == 2
    record = await step(loop, run_id)
    assert record.status is RunStatus.SUCCEEDED


async def test_a_dropped_planner_leaves_no_stale_plan(monkeypatch, tmp_path: Path) -> None:
    loop, _, notes = build(monkeypatch, tmp_path, [CLICK_SAVE, DONE], Planner())
    run_id = await start(loop, max_steps=100)
    record = await step(loop, run_id)
    assert record.running_plan is not None
    record.subtask_planner.calls = MAX_PLANNER_CALLS
    record = await step(loop, run_id)
    assert record.subtask_planner.solo is True and record.running_plan is None
    assert "[now] Click Save" in notes[-1][1]  # the model still gets the plan, in the one note
    assert (await loop.run_store.get_run(run_id)).running_plan is None
    assert rows(tmp_path, run_id)[-1]["running_plan"] is None


async def test_a_subtask_that_takes_too_long_asks_again(monkeypatch, tmp_path: Path) -> None:
    planner = Planner()
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    run_id = await start(loop)
    for _ in range(10):
        await step(loop, run_id)
    assert len(planner.prompts) == 1
    await step(loop, run_id)
    assert len(planner.prompts) == 2 and "10 steps on this subtask" in planner.prompts[1]


async def test_two_failed_actions_ask_once(monkeypatch, tmp_path: Path) -> None:
    planner = Planner()
    loop, executor, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)

    async def fail(action):
        return ExecutedAction(action=action, success=False, detail="nothing there")

    executor.execute = fail
    run_id = await start(loop)
    for _ in range(5):
        await step(loop, run_id)
    assert len(planner.prompts) == 2 and "last two actions failed" in planner.prompts[1]


async def test_a_persons_message_and_a_decline_reach_the_planner(monkeypatch, tmp_path: Path) -> None:
    planner = Planner()
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    run_id = await start(loop)
    await step(loop, run_id)
    control.queue_note(run_id, "Save it as draft.txt")
    control.queue_decision(run_id, "The person declined: click Delete.")
    await step(loop, run_id)
    assert len(planner.prompts) == 2
    assert "Save it as draft.txt" in planner.prompts[1] and "declined: click Delete" in planner.prompts[1]


async def test_a_restart_asks_again(monkeypatch, tmp_path: Path) -> None:
    planner = Planner()
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    run_id = await start(loop)
    await step(loop, run_id)
    loop2, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    await step(loop2, run_id)
    assert len(planner.prompts) == 2 and "restarted" in planner.prompts[1]


async def test_a_restart_keeps_the_subtasks_words_though_its_saved_copy_is_masked(monkeypatch, tmp_path: Path) -> None:
    from operon.store.background_writer import bg_writer

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    value = "Zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
    vault.set_secret("pw", value)
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], Planner(reply(now=f"Type {value}", reason=f"use {value}")))
    run_id = await start(loop)
    await step(loop, run_id)
    await bg_writer.flush()
    saved = json.loads((tmp_path / run_id / "state.json").read_text(encoding="utf-8"))["subtask_planner"]
    assert value not in json.dumps(saved) and saved["verdict"] == "continue"
    # The planner does not answer after the restart: the screen model still gets the subtask as it was given.
    loop2, _, notes = build(monkeypatch, tmp_path, [CLICK_SAVE], Planner(RuntimeError("down")))
    await step(loop2, run_id)
    assert any(value in note for _, note in notes)


async def test_held_actions_run_before_a_new_plan(monkeypatch, tmp_path: Path) -> None:
    planner = Planner()
    loop, _, notes = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    run_id = await start(loop)
    await step(loop, run_id)
    control.queue_note(run_id, "Hurry")
    loop._has_held_actions = lambda _: True
    await step(loop, run_id)
    assert len(planner.prompts) == 1 and [source for source, _ in notes].count("subtask") == 2
    loop._has_held_actions = lambda _: False
    await step(loop, run_id)
    assert len(planner.prompts) == 2 and "Hurry" in planner.prompts[1]


async def test_the_plan_review_shows_the_planners_plan_and_an_edit_reaches_the_planner(
        monkeypatch, tmp_path: Path) -> None:
    planner = Planner(reply(), reply(now="Click Save as"))
    loop, executor, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    run_id = await start(loop, review_plan=True)
    record = await step(loop, run_id)
    assert record.status is RunStatus.WAITING_FOR_USER and record.plan_review == "waiting"
    assert [s.text for s in record.running_plan.steps] == ["Click Save", "Check the page"]
    assert executor.executed == []

    control.queue_note(run_id, "Use Save as instead")
    record.status = RunStatus.RUNNING
    record.plan_review = None
    record = await step(loop, run_id)
    assert "Use Save as instead" in planner.prompts[1]
    assert record.subtask_planner.subtask == "Click Save as"


# ── gates, files, cost, stop ──────────────────────────────────────────────────


async def test_the_gate_reads_the_subtask_but_not_a_later_one(monkeypatch, tmp_path: Path) -> None:
    gate = TrustGate(enabled=True, confirm=("place order",))
    loop, executor, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], Planner(reply(now="Click Place order")), gate=gate)
    record = await step(loop, await start(loop))
    assert record.status is RunStatus.WAITING_FOR_USER and executor.executed == []

    later = Planner(reply(later="Place order"))
    loop, executor, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], later, gate=gate)
    await step(loop, await start(loop))
    assert executor.executed == [CLICK_SAVE]


async def test_every_saved_file_masks_a_secret(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_SECRETS_DIR", str(tmp_path / "vault"))
    secret = "hunter2-very-secret"
    planner = Planner(reply(now=f"Type {secret}", reason=secret))
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    from operon.core.secret_text import default_masker

    needles = default_masker().needles
    monkeypatch.setattr(default_masker(), "needles", lambda *a, **k: needles(*a, **k).__class__([secret]))
    run_id = await start(loop)
    await step(loop, run_id)
    files = sorted((tmp_path / run_id / "step_1").glob("subtask_planner_*"))
    assert [f.name for f in files] == [
        "subtask_planner_1.json", "subtask_planner_1_prompt.txt", "subtask_planner_1_raw.txt",
        "subtask_planner_1_usage.json"]
    assert not [f.name for f in files if secret in f.read_text(encoding="utf-8")]


async def test_a_stop_during_a_call_wins(monkeypatch, tmp_path: Path) -> None:
    planner = Planner()
    loop, executor, notes = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    run_id = await start(loop)

    async def stop() -> None:
        await loop.run_store.set_status(run_id, RunStatus.CANCELLED)

    planner.before = stop
    record = await step(loop, run_id)
    assert record.status is RunStatus.CANCELLED and executor.executed == [] and notes == []
    assert record.running_plan is None
    assert (tmp_path / run_id / "step_1" / "subtask_planner_1_usage.json").exists()


async def test_a_cancelled_call_is_a_gap_in_the_cost(monkeypatch, tmp_path: Path) -> None:
    # The Run room's Stop cancels the step's task while the planner call is open: it may still be billed.
    planner = Planner(asyncio.CancelledError())
    loop, executor, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    run_id = await start(loop)
    with pytest.raises(asyncio.CancelledError):
        await step(loop, run_id)
    raw = (tmp_path / run_id / "step_1" / "subtask_planner_1_raw.txt").read_text(encoding="utf-8")
    assert raw == "(no answer: the run was stopped during the call)" and executor.executed == []
    assert summarize_run_usage(run_id).steps_without_usage == 1


async def test_a_stopped_claude_call_keeps_what_it_may_have_cost(monkeypatch, tmp_path: Path) -> None:
    sent = asyncio.Event()

    async def hang(request: httpx.Request) -> httpx.Response:
        sent.set()
        await asyncio.sleep(60)

    client = AnthropicHttpClient(api_key="fake", model="claude-opus-5-5", transport=httpx.MockTransport(hang))
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], client)
    run_id = await start(loop)
    task = asyncio.create_task(step(loop, run_id))
    await sent.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    saved = (tmp_path / run_id / "step_1" / "subtask_planner_1_usage.json").read_text(encoding="utf-8")
    assert ModelUsage.model_validate_json(saved).lost_calls == 1
    usage = summarize_run_usage(run_id)
    assert usage.lost_calls == 1 and run_spend_usd(tmp_path / run_id) > 0


async def test_a_stop_while_the_planner_reviews_a_done_starts_no_done_check(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_DONE_CHECK", "on")
    planner = Planner(reply(), reply("done"))
    loop, _, _ = build(monkeypatch, tmp_path, [DONE], planner)
    loop.done_check_client = object()  # a call to it would be counted in done_checks
    run_id = await start(loop)

    async def stop() -> None:
        if len(planner.prompts) == 2:
            await loop.run_store.set_status(run_id, RunStatus.CANCELLED)

    planner.before = stop
    record = await step(loop, run_id)
    assert record.status is RunStatus.CANCELLED and len(planner.prompts) == 2
    assert record.done_checks == {}


async def test_the_cost_is_counted_once_and_a_call_with_no_answer_is_a_gap(monkeypatch, tmp_path: Path) -> None:
    planner = Planner(reply(), TimeoutError())
    loop, _, _ = build(monkeypatch, tmp_path, [DONE, CLICK_SAVE], planner)
    run_id = await start(loop)
    record = await step(loop, run_id)
    assert record.status is RunStatus.RUNNING
    assert rows(tmp_path, run_id)[0]["verification_result"]["reason"] == (
        "Subtask reported; the planner gave no answer.")
    usage = summarize_run_usage(run_id)
    assert usage.request_count == 1 and usage.estimated_cost_usd == 0.25
    assert usage.steps_without_usage == 1


@pytest.mark.parametrize("answer", ["not json \ud800", RuntimeError("bad \ud800")], ids=["reply", "error"])
async def test_a_surrogate_in_the_reply_or_the_error_does_not_fail_the_step(
        monkeypatch, tmp_path: Path, answer) -> None:
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], Planner(answer))
    run_id = await start(loop)
    record = await step(loop, run_id)
    assert record.status is RunStatus.RUNNING and record.subtask_planner.failures == 1
    raw = (tmp_path / run_id / "step_1" / "subtask_planner_1_raw.txt").read_text(encoding="utf-8")
    assert "\\ud800" in raw


async def test_a_surrogate_in_the_task_does_not_fail_the_prompt_file(monkeypatch, tmp_path: Path) -> None:
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], Planner())
    monkeypatch.setattr("operon.agent.loop.earlier_task_note", lambda state: " \ud800")
    run_id = await start(loop)
    await step(loop, run_id)
    prompt = (tmp_path / run_id / "step_1" / "subtask_planner_1_prompt.txt").read_text(encoding="utf-8")
    assert "\\ud800" in prompt


async def test_an_error_after_the_request_is_saved_as_sent_with_its_cost(monkeypatch, tmp_path: Path) -> None:
    async def broken(client, prompt, screenshot):
        await client.generate_judgement(prompt)
        raise RuntimeError("after the reply")

    monkeypatch.setattr("operon.agent.loop.ask_planner", broken)
    loop, _, _ = build(monkeypatch, tmp_path, [CLICK_SAVE], Planner())
    run_id = await start(loop)
    await step(loop, run_id)
    step_dir = tmp_path / run_id / "step_1"
    assert (step_dir / "subtask_planner_1_raw.txt").read_text(encoding="utf-8") == (
        "(no answer: RuntimeError: after the reply)")
    assert (step_dir / "subtask_planner_1_usage.json").exists()
    assert summarize_run_usage(run_id).estimated_cost_usd == 0.25


async def test_with_the_setting_off_nothing_changes(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_SUBTASK_PLANNER", "off")
    planner = Planner()
    loop, executor, notes = build(monkeypatch, tmp_path, [CLICK_SAVE], planner)
    run_id = await start(loop)
    record = await step(loop, run_id)
    assert planner.prompts == [] and notes == [] and executor.executed == [CLICK_SAVE]
    assert record.subtask_planner is None and record.running_plan is None
    assert not list((tmp_path / run_id).rglob("subtask_planner*"))


# ── backends ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", ["gemini", "claude", "gpt", "model"])
def test_a_new_subtask_note_replaces_the_queued_one(path) -> None:
    from operon.agent.backends.browser_claude_computer_use import (
        BrowserClaudeComputerUseBackend,
    )
    from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
    from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
    from operon.agent.backends.model_adapter.openai_native import (
        OpenAIComputerUseBackend,
    )

    cls = {"gemini": BrowserComputerUseBackend, "claude": BrowserClaudeComputerUseBackend,
           "gpt": OpenAIComputerUseBackend, "model": ModelAdapterBackend}[path]
    backend = SimpleNamespace(_advisory_hints={}, _hints={})
    cls.add_advisory_hints(backend, ["first"], source="subtask", run_id="r")
    cls.add_advisory_hints(backend, ["other"], source="change_note", run_id="r")
    cls.add_advisory_hints(backend, ["second"], source="subtask", run_id="r")
    queued = backend._advisory_hints.get("r") or backend._hints["r"]
    assert [hint if isinstance(hint, str) else hint[0] for hint in queued] == ["other", "second"]


async def test_gemini_give_up_call_is_answered_as_not_run_and_not_replayed(monkeypatch, tmp_path: Path) -> None:
    from operon.agent.backends.browser_computer_use import GIVE_UP
    from tests.agent.backends.test_gemini_give_up import (
        _browser,
        _click,
        _give_up,
        _loop,
        _reply,
        _run,
    )

    # The planner's "Sign in first" step is a login phrase, so with the risk categories (on by default since
    # KAN-551) the gate asks before the next click; this test is about the give_up answer, not the pause.
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "off")
    backend, client = _browser([_reply(_click()), _reply(_give_up()), _reply(_click())])
    errors: list[tuple[str, str | None]] = []
    build_response = client.build_function_response_content

    def build_function_response_content(*, function_name, screenshot_path, current_url, error=None):
        errors.append((function_name, error))
        return build_response(function_name=function_name, screenshot_path=screenshot_path, current_url=current_url)

    client.build_function_response_content = build_function_response_content
    loop, run_store, executor = _loop(tmp_path, backend)
    loop.subtask_planner_client = Planner(reply(), reply(now="Sign in first"))
    run_id, status = await _run(loop, 3)

    assert status is RunStatus.RUNNING and client.turns == 3
    answered = dict(errors)[GIVE_UP]
    assert answered is not None and "did not end the run" in answered
    kinds = [call.args[0].action_type for call in executor.execute.await_args_list]
    assert kinds.count(ActionType.CLICK) == 2  # the model was asked again; no give_up replayed


async def test_model_adapter_fail_is_answered_as_not_run(tmp_path: Path) -> None:
    from PIL import Image

    from operon.models.capture import CaptureFrame
    from tests.agent.backends.model_adapter.conftest import (
        ScriptedChat,
        chat_reply,
        state,
        tool_call,
    )
    from tests.agent.backends.model_adapter.test_backend import _backend

    client = ScriptedChat([
        chat_reply(tool_calls=[tool_call("fail", "c1", reason="CAPTCHA")]),
        chat_reply(tool_calls=[tool_call("click", "c2", x=1, y=1)]),
    ])
    backend = _backend(client)
    path = tmp_path / "s.png"
    Image.new("RGB", (1280, 800), "white").save(path)
    shot = CaptureFrame(artifact_path=str(path), width=1280, height=800)
    for number in (1, 2):
        perception = await backend.perceive(shot, state())
        await backend.choose_action(state(), perception)
        if number == 1:
            backend.refuse_last_call("run-1", "the run goes on")
    answered = client.requests[1]["messages"][4]["content"]
    assert answered.startswith("Not executed: the run goes on")
    assert "paused for a human" not in answered


# ── views and routes ──────────────────────────────────────────────────────────


async def test_a_subtask_report_is_never_shown_as_the_final_answer(monkeypatch, tmp_path: Path) -> None:
    from operon.api import frontdoor, step_feed

    loop, _, _ = build(monkeypatch, tmp_path, [DONE], Planner(reply(), reply(now="More")))
    says(loop, "Saved it.")
    run_id = await start(loop)
    record = await step(loop, run_id)

    steps = frontdoor._steps(loop, run_id)
    context = step_feed.feed_context(run_id, tmp_path, None)
    assert frontdoor._final_message(steps, record) is None
    assert steps[0]["label"] == "Reported back" and steps[0]["answer"] == ""
    assert context is not None and steps[0]["thought"] == "Saved it."


def test_the_browser_route_answers_400_for_a_planner_that_cannot_be_used(monkeypatch) -> None:
    from unittest.mock import AsyncMock, patch

    from fastapi.testclient import TestClient

    from operon.api.runtime import loops
    from operon.api.server import app

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with patch.object(loops, "get_agent_loop") as browser, patch.object(loops, "get_desktop_agent_loop") as desktop:
        for loop in (browser, desktop):
            loop.return_value.start_run = AsyncMock(side_effect=PlannerConfigError("no key"))
        client = TestClient(app, base_url="http://127.0.0.1")
        response = client.post("/run-task", json={"intent": "x"})
    assert response.status_code == 400, response.text


async def test_a_desktop_run_is_refused_before_any_machine_starts(monkeypatch) -> None:
    from unittest.mock import AsyncMock

    from operon.api import frontdoor
    from operon.api.runtime import loops

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    started = AsyncMock()
    monkeypatch.setattr(loops, "ensure_desktop_provider", started)
    with pytest.raises(PlannerConfigError):
        await frontdoor.begin_run(RunTaskRequest(intent="x"), "desktop")
    started.assert_not_awaited()
