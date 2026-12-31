"""KAN-394, KAN-583: what the server gives the Run room about a run that ended, or that nothing runs
any more: the summary card, the fields "Run again" reads, and the past-run list with steps and cost. Offline: a real front door over a scripted loop, no model."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zipfile import ZipFile

import httpx
import pytest

from operon.agent.policy.thin import OwnDoneVerifier
from operon.api import frontdoor, run_export, step_feed, ws_stream
from operon.api.runtime import loops, tasks
from operon.api.server import app
from operon.core import vault
from operon.core.runtime import current_runtime
from operon.core.secret_text import build_needles
from operon.models.common import StepRequest, StopReason
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.usage import ModelUsage
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store.background_writer import bg_writer
from tests.fixtures.batches import batch, failed_batch, untyped
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

SECRET = "hunter2-vault-value-XYZ"


@pytest.fixture
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


def _use(monkeypatch: pytest.MonkeyPatch, loop) -> None:
    monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def _start(client: httpx.AsyncClient, **body) -> dict:
    response = await client.post("/app/api/runs", json={"intent": "Save the form", **body})
    assert response.status_code == 202, response.text
    return response.json()


def _step(n: int, action_type: str, label: str, *, ok: bool = True, text: str | None = None, detail: str = "ok") -> dict:
    return {"step": n, "action_type": action_type, "label": label, "ok": ok, "text": text, "detail": detail, "checked_by": "none"}


def _ctx(secret_steps: set[int] | None, needles: list[str] | None = None) -> step_feed.FeedContext:
    return step_feed.FeedContext("run-x", Path("."), "browser", needles if needles is not None else [], set(), secret_steps)


def _card(steps: list[dict], *, ctx: step_feed.FeedContext | None = None, **kw) -> dict:
    args = {"succeeded": True, "done_checked": True, "final_message": "Done.", "failure_detail": None, **kw}
    return step_feed.finished_summary(ctx or _ctx(set()), steps, **args)


def test_the_card_lists_what_was_done_the_values_and_how_it_was_checked() -> None:
    steps = [
        _step(1, "navigate", "Visited example.com"),
        _step(2, "type", "Typed text", text="Bright Smile"),
        _step(3, "click", "Clicked (1, 2)", ok=False, detail="no element there"),
        _step(4, "stop", "Gave the answer", text="All booked."),
    ]
    card = _card(steps, final_message="All booked.")
    assert card["done"] == ["Visited example.com", "Typed text"]  # a stop and a failed action are not "done"
    assert card["values"] == [{"step": 2, "value": "Bright Smile"}]
    assert card["could_not"] == ["Step 3: Clicked (1, 2) (no element there)"]
    assert card["checked"][0] == "A separate check agreed the task was done."
    assert "3 of 4 steps" in card["checked"][1]
    assert card["final_answer"] == "All booked."
    assert _card(steps, done_checked=False)["checked"][0].startswith("Nothing checked it")
    assert _card(steps, succeeded=False, done_checked=None)["checked"][0].startswith("Not checked")


def test_a_stored_secret_is_masked_in_the_answer_the_values_and_the_reason(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    needles = list(step_feed.default_masker().needles())
    steps = [_step(1, "type", "Typed text", text=f"pin {SECRET}"), _step(2, "click", "Clicked", ok=False, detail=f"bad {SECRET}")]
    card = _card(steps, ctx=_ctx(set(), needles), final_message=f"The code is {SECRET}", failure_detail=f"stuck on {SECRET}")
    assert SECRET not in repr(card)
    assert "[secret]" in card["final_answer"] and "[secret]" in card["values"][0]["value"] and "[secret]" in card["why"]


def test_a_type_that_stopped_before_typing_is_not_shown_as_a_value() -> None:
    steps = [_step(1, "type", "Typed text", text="hello", detail="Stopped before typing: the page asked a question")]
    assert _card(steps)["values"] == []
    steps[0]["detail"] = "ok"
    assert _card(steps)["values"] == [{"step": 1, "value": "hello"}]


def test_a_stopped_type_is_not_listed_as_typed_text() -> None:
    steps = []
    for n, action in enumerate(
        [
            AgentAction(action_type=ActionType.TYPE, text="hello", x=10, y=20),
            AgentAction(action_type=ActionType.TYPE, text="hello"),
        ],
        1,
    ):
        executed = untyped(action)
        label = step_feed.step_label(action, {}, executed)
        steps.append(_step(n, "type", label, text="hello", detail=executed.detail))
    assert _card(steps)["done"] == ["Clicked (10, 20); stopped before typing"]


def test_a_secret_step_shows_no_value_and_unknown_secret_steps_show_none() -> None:
    steps = [_step(1, "type", "Typed text", text="visible"), _step(2, "type", "Typed text", text="hidden")]
    assert [v["step"] for v in _card(steps, ctx=_ctx({2}))["values"]] == [1]
    assert _card(steps, ctx=_ctx(None))["values"] == []  # cannot tell which steps are secret: show no value
    unreadable = step_feed.FeedContext("r", Path("."), "browser", None, set(), set())
    assert _card(steps, ctx=unreadable)["final_answer"] == ""  # an unreadable secret: every text is withheld


def test_a_batch_shows_the_text_its_type_children_sent() -> None:
    two = AgentAction(
        action_type=ActionType.BATCH,
        actions=[
            AgentAction(action_type=ActionType.CLICK, x=1, y=2),
            AgentAction(action_type=ActionType.TYPE, text="Bright Smile"),
        ],
    )
    executed = ExecutedAction(action=two, success=True, detail="ok")
    step = _step(1, "batch", "Clicked, then typed", text=None)
    ctx = _ctx(set())
    ctx.batch_typed[1] = step_feed.batch_typed_values(ctx, executed)
    assert _card([step], ctx=ctx)["values"] == [{"step": 1, "value": "Bright Smile"}]

    stopped = ExecutedAction(
        action=two, success=True, detail="Stopped after type: Stopped before typing: the page asked a question",
        batch_failed_index=1, stopped_before_typing=True,
    )
    ctx.batch_typed[1] = step_feed.batch_typed_values(ctx, stopped)
    assert _card([step], ctx=ctx)["values"] == []

    failed = ExecutedAction(
        action=two, success=False, detail="Batch failed on click: miss", batch_failed_index=0,
    )
    # The click failed first, so the type after it never ran.
    assert step_feed.batch_typed_values(ctx, failed) == []
    ran = AgentAction(
        action_type=ActionType.BATCH,
        actions=[
            AgentAction(action_type=ActionType.TYPE, text="Ada"),
            AgentAction(action_type=ActionType.CLICK, x=1, y=2),
        ],
    )
    kept = ExecutedAction(action=ran, success=False, detail="Batch failed on click: miss", batch_failed_index=1)
    step["ok"] = False
    ctx.batch_typed[1] = step_feed.batch_typed_values(ctx, kept)
    assert _card([step], ctx=ctx)["values"] == [{"step": 1, "value": "Ada"}]
    secret = _ctx({1})
    secret.batch_typed[1] = ctx.batch_typed[1]
    assert _card([step], ctx=secret)["values"] == []


@pytest.mark.parametrize(
    ("text", "sent", "shown"),
    [
        (f"pin {SECRET}", 11, ["pin"]),  # stopped in the middle of the secret
        (f"{SECRET} ok", 7, []),
        (f"pin {SECRET}", 2, ["pi"]),  # stopped before the secret began
        ("Bright Smile", 6, ["Bright"]),
    ],
)
@pytest.mark.parametrize("shape", ["flat", "nested", "count_in_detail_only", "no_needles"])
def test_a_part_typed_batch_text_is_masked_before_it_is_cut(shape: str, text: str, sent: int, shown: list[str]) -> None:
    click = AgentAction(action_type=ActionType.CLICK, x=1, y=2)
    typed = AgentAction(action_type=ActionType.TYPE, text=text)
    child = ExecutedAction(
        action=typed, success=False, detail=f"Type failed after typing at least {sent} of {len(text)} characters",
        typed_prefix_chars=None if shape == "count_in_detail_only" else sent,
    )
    action = batch(click, typed)
    executed = failed_batch(action, 1, child)
    if shape == "nested":
        action = batch(click, action)
        executed = failed_batch(action, 1, executed)
    ctx = step_feed.FeedContext("r", Path("."), "browser", None if shape == "no_needles" else build_needles([SECRET]), set(), set())
    ctx.batch_typed[1] = step_feed.batch_typed_values(ctx, executed)
    step = _step(1, "batch", "Clicked, then typed", ok=False, detail=executed.detail)
    values = _card([step], ctx=ctx, succeeded=False, done_checked=None)["values"]
    assert [v["value"] for v in values] == ([] if shape == "no_needles" else shown)


async def test_the_report_hides_a_part_typed_secret_stored_after_its_step(monkeypatch, tmp_path, scheduled) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    action = batch(AgentAction(action_type=ActionType.CLICK, x=4, y=5), AgentAction(action_type=ActionType.TYPE, text=f"pin {SECRET}"))
    loop, executor = build_loop(monkeypatch, tmp_path, [action])
    child = ExecutedAction(action=action.actions[1], success=False, detail="Type failed", typed_prefix_chars=11)
    executor.execute = AsyncMock(return_value=failed_batch(action, 1, child))
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        await client.post(f"/app/api/runs/{run_id}/stop")
        await bg_writer.flush()
        vault.set_secret("bank", SECRET)
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()
    assert report["summary_card"]["values"] == [{"step": 1, "value": "pin"}]


def test_the_card_caps_its_lists_and_says_how_many_more() -> None:
    steps = [_step(n, "click", f"Clicked ({n}, 0)") for n in range(1, 13)]
    card = _card(steps)
    assert len(card["done"]) == step_feed.SUMMARY_ITEMS and card["done_more"] == 12 - step_feed.SUMMARY_ITEMS


async def test_the_report_lists_a_value_typed_inside_a_batch(monkeypatch, tmp_path, scheduled) -> None:
    batch = AgentAction(
        action_type=ActionType.BATCH,
        actions=[
            AgentAction(action_type=ActionType.CLICK, x=4, y=5),
            AgentAction(action_type=ActionType.TYPE, text="Bright Smile"),
        ],
    )
    loop, _ = build_loop(monkeypatch, tmp_path, [batch, AgentAction(action_type=ActionType.STOP, text="Saved.")])
    loop.verifier_service = OwnDoneVerifier()
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        await loop.step_run(StepRequest(run_id=run_id))
        await bg_writer.flush()
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()
        status = (await client.get(f"/app/api/runs/{run_id}")).json()
    assert report["summary_card"]["values"] == [{"step": 1, "value": "Bright Smile"}]
    # The raw batch text stays off the step feed. The summary is the only place that shows it.
    assert all("typed_values" not in step for step in report["timeline"])
    assert all("typed_values" not in step for step in status["recent_steps"])
    assert "Bright Smile" not in repr(report["timeline"])
    assert "Bright Smile" not in repr(status["recent_steps"])


async def test_the_report_of_a_checked_run_carries_the_banner_and_the_card(monkeypatch, tmp_path, scheduled) -> None:
    checked = VerificationResult(
        status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=True,
        reason="agrees", stop_reason=StopReason.TASK_COMPLETED, critic_model_used=True,
    )
    loop, _ = build_loop(monkeypatch, tmp_path, [AgentAction(action_type=ActionType.STOP, text="Saved the form.")])
    loop.verifier_service = SimpleNamespace(verify=AsyncMock(return_value=checked))
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
        mid = (await client.get(f"/app/api/runs/{run_id}/report")).json()
        await loop.step_run(StepRequest(run_id=run_id))
        await bg_writer.flush()
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()

    assert mid["summary_card"] is None  # a run that has not ended has no summary yet
    assert report["outcome"] == "Done" and report["banner"] == {"text": "Task completed", "tone": "ok"}
    card = report["summary_card"]
    assert card["final_answer"] == "Saved the form."
    assert card["done"] == [] and card["could_not"] == []  # the stop is the answer, not a thing it did
    assert card["checked"][0] == "A separate check agreed the task was done."


async def test_banner_words_follow_outcome_label_and_a_failed_run_says_why(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await client.post(f"/app/api/runs/{run_id}/stop")
        await bg_writer.flush()
        stopped = (await client.get(f"/app/api/runs/{run_id}/report")).json()
    assert stopped["banner"] == {"text": "Stopped", "tone": "stopped"}  # the words are outcome_label's

    record = SimpleNamespace(status=frontdoor.RunStatus.FAILED, verification_history=[])
    assert frontdoor.outcome_banner(record) == {"text": "Task failed", "tone": "bad"}
    unchecked = SimpleNamespace(status=frontdoor.RunStatus.SUCCEEDED, verification_history=[SimpleNamespace(unchecked=True)])
    assert frontdoor.outcome_banner(unchecked) == {"text": "Model says done", "tone": "ok"}


async def test_the_run_list_carries_steps_and_cost_and_a_gap_is_not_zero(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        await bg_writer.flush()
        listed = (await client.get("/app/api/runs?limit=1")).json()["runs"][0]
        assert listed["step_count"] == 1 and "cost_usd" in listed

        from operon.models.usage import UsageAggregate

        monkeypatch.setattr("operon.api.run_usage.summarize_run_usage", lambda rid: UsageAggregate(steps_without_usage=1, estimated_cost_usd=0.5))
        gap = (await client.get("/app/api/runs?limit=1")).json()["runs"][0]
        monkeypatch.setattr("operon.api.run_usage.summarize_run_usage", lambda rid: UsageAggregate(estimated_cost_usd=0.5))
        known = (await client.get("/app/api/runs?limit=1")).json()["runs"][0]
    assert gap["cost_usd"] is None  # a step without usage: the cost is unknown, not $0 (KAN-177)
    assert known["cost_usd"] == 0.5


async def test_the_report_has_time_cost_and_model_per_step(monkeypatch, tmp_path, scheduled) -> None:
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, AgentAction(action_type=ActionType.STOP, text="Saved.")])
    loop.verifier_service = OwnDoneVerifier()
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        await loop.step_run(StepRequest(run_id=run_id))
        await bg_writer.flush()
        for path, model, cost in (("planner_usage.json", "model-p", 0.004), ("step_1/intent_check_usage.json", "model-c", 0.001)):
            usage = ModelUsage(provider="gemini", model=model, request_kind="x", estimated_cost_usd=cost)
            (tmp_path / run_id / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / run_id / path).write_text(usage.model_dump_json(), encoding="utf-8")
        from operon.api import run_usage

        reads: list[str] = []
        real_replay = run_usage.load_run_replay
        monkeypatch.setattr(run_usage, "load_run_replay", lambda rid, **kw: (reads.append(rid), real_replay(rid, **kw))[1])
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()
        assert reads == [run_id]  # cost and table share one reading of run.jsonl

        def broken(*args, **kwargs):
            raise RuntimeError("no table")

        monkeypatch.setattr("operon.api.run_usage.step_timing", broken)
        without = (await client.get(f"/app/api/runs/{run_id}/report")).json()

    table = report["step_table"]
    rows, other, total = table["rows"], table["other"], table["total"]
    assert [row["step"] for row in rows] == [1, 2]
    assert [row["label"] for row in rows] == [step["label"] for step in report["timeline"]]
    assert rows[0]["cost_usd"] == 0.001 and rows[0]["models"] == ["model-c"] and rows[0]["seconds"] is not None
    assert other["cost_usd"] == 0.004 and other["models"] == ["model-p"]
    assert total["cost_usd"] == report["cost_usd"] == 0.005
    assert total["seconds"] == report["duration_s"]
    assert total["calls"] == 2 and total["models"] == ["model-c", "model-p"]
    assert without["step_table"] is None and without["cost_usd"] == 0.005  # the table never breaks the report


def test_the_step_table_puts_the_time_outside_any_step_under_other() -> None:
    row = {"cost_usd": 0.0, "models": [], "calls": 0}
    timing = {1: {**row, "seconds": 2.0}, 2: {**row, "seconds": 3.0}}
    steps = [{"step": 1, "label": "Clicked"}, {"step": 2, "label": "Ended the task"}]
    table = frontdoor._step_table(timing, steps, 9.0, 0.0)
    assert table["other"] == {**row, "seconds": 4.0}
    assert sum(r["seconds"] for r in table["rows"]) + table["other"]["seconds"] == table["total"]["seconds"]
    assert frontdoor._step_table(timing, steps, None, None)["other"] is None
    assert frontdoor._step_table({**timing, 2: {**row, "seconds": None}}, steps, 9.0, 0.0)["other"] is None


def test_a_step_row_with_no_timing_entry_has_no_cost() -> None:
    table = frontdoor._step_table({}, [{"step": 1, "label": "Clicked"}], 2.0, None)
    assert table["rows"][0]["cost_usd"] is None  # nothing was read for it: not $0 (KAN-177)
    timed = {1: {"seconds": 1.0, "cost_usd": 0.0, "models": [], "calls": 0}}
    assert frontdoor._step_table(timed, [{"step": 1, "label": "Clicked"}], 3.0, 0.0)["other"]["cost_usd"] == 0.0


def test_format_report_says_cost_not_recorded_when_usage_has_a_gap() -> None:
    base = {
        "outcome": "Done", "intent": "x", "summary": "Done after 1 step.", "permission_mode": "risky",
        "run_dir": "/x", "timeline": [], "cost_usd": None,
    }
    assert "cost not recorded" in frontdoor.format_report(base)
    assert "about $0.0123" in frontdoor.format_report({**base, "cost_usd": 0.0123})
    assert "cost not recorded" not in frontdoor.format_report({k: v for k, v in base.items() if k != "cost_usd"})


async def test_status_carries_what_run_again_needs_with_the_start_url_masked(monkeypatch, tmp_path, scheduled) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        plain = (await client.get(f"/app/api/runs/{(await _start(client))['run_id']}")).json()
        again = await _start(client, start_url=f"https://example.com/?pin={SECRET}", review_plan=True,
                             follow_up_of=None)
        status = (await client.get(f"/app/api/runs/{again['run_id']}")).json()

    assert (plain["start_url"], plain["review_plan"], plain["follow_up"]) == (None, False, False)
    assert status["review_plan"] is True and status["follow_up"] is False
    assert status["start_url"] == "https://example.com/?pin=[secret]"


async def test_a_run_nothing_runs_any_more_still_has_a_report(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    run_id = loop.run_store.create_run("Save the form").run_id  # never started, and no process holds it
    (tmp_path / run_id / "owner.json").unlink(missing_ok=True)
    then = time.time() - 10_000
    os.utime(tmp_path / run_id / "state.json", (then, then))
    current_runtime().started_at = time.time() - 100
    async with _client() as client:
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()

    assert report["over"] is True and report["status"] not in ("succeeded", "failed", "cancelled")
    assert report["summary_card"]["checked"] == ["Not checked: the run did not finish the task."]


def test_the_cleaned_bundle_holds_the_whole_of_an_answer_the_page_cuts(monkeypatch, tmp_path) -> None:
    # KAN-583: the page tells the person to download the report for the rest of a cut answer.
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    answer = "word " * 1500 + "THE END OF IT"
    run_dir = tmp_path / "run-long"
    run_dir.mkdir()
    row = {"step_index": 1, "executed_action": {"action": {"action_type": "stop", "text": answer}}}
    (run_dir / "run.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "bundle.zip"
    run_export.write_clean_zip(run_dir, out)

    with ZipFile(out) as bundle:
        name = next(n for n in bundle.namelist() if n.endswith("run.jsonl"))
        saved = json.loads(bundle.read(name).decode("utf-8"))
    assert saved["executed_action"]["action"]["text"] == answer


@pytest.mark.parametrize(("text", "detail", "chars", "secret", "shown"), [
    ("Bright Smile", "type ran but Enter failed: boom", None, set(), "Bright Smile"),
    ("Bright Smile", "Type failed after typing at least 6 of 12 characters", 6, set(), "Bright"),
    ("Bright Smile", "Type failed: it broke off part-way", None, set(), None),
    ("Bright Smile", "type ran but Enter failed: boom", None, {2}, None),
    ("pin [secret] x", "Type failed after typing at least 12 of 14 characters", 12, set(), "pin"),
])
def test_a_failed_type_shows_the_text_that_went_in(text, detail, chars, secret, shown) -> None:
    action = AgentAction(action_type=ActionType.TYPE, text=text, x=1, y=2, press_enter=True)
    executed = ExecutedAction(action=action, success=False, detail=detail, typed_prefix_chars=chars)
    ctx = _ctx(secret)
    ctx.acted[2] = (executed, {})
    label = step_feed.step_label(action, executed=executed)
    card = _card([_step(2, "type", label, ok=False, text=text, detail=detail)], ctx=ctx)

    assert card["values"] == ([] if shown is None else [{"step": 2, "value": shown}])
    assert card["could_not"] == [f"Step 2: {label} ({detail})"]
    if detail.startswith("type ran"):
        assert "Enter" in card["could_not"][0]
