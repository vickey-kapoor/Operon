"""KAN-537: OPERON_FRESH_LOOK=watch takes the stale-click look, records it, and lets the action run."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from evals.bench_runner import run_fresh_look
from evals.harness import (
    Element,
    Scenario,
    Screen,
    Transition,
    clicks,
    cu_call,
    cu_text,
    run_scenario,
)
from operon.agent import abilities
from operon.agent.fresh_look_report import (
    PICTURE_NAMES,
    RECORD_NAME,
    fresh_look_summary,
)
from operon.api import frontdoor
from operon.api.run_export import write_clean_zip
from operon.core.settings import Settings, get_settings, task_settings_scope
from operon.models.policy import ActionType, AgentAction
from operon.store.background_writer import bg_writer
from operon.store.private_screens import delete_private_screens
from tests.agent.test_loop_fresh_look import CLICK, _frame, _run, _save, _setup

# -- the real loop, a scripted model (no screen, no key) ------------------------------------------

GO = Element("go", "Go", 200, 150)


def _popup(draw) -> None:
    draw.rectangle((180, 130, 340, 210), fill=(30, 30, 90))


def _caret(draw) -> None:
    x, y = GO.center
    draw.rectangle((x, y - 8, x + 1, y + 7), fill=(0, 0, 0))  # 2x16


def _scenario(gap, mode: str = "watch") -> Scenario:
    x, y = GO.center
    return Scenario(
        name="fresh_look_gap", intent="Click Go", backend="computer_use",
        screens=[Screen("start", "A page with a Go button", (GO,)), Screen("done", "Done", goal=True)],
        transitions=[Transition("start", clicks(GO), "done")],
        model={"start": cu_call("click_at", x=x, y=y), "done": cu_text("Done.")},
        gap=gap, env={"OPERON_FRESH_LOOK": mode},
    )


async def _watched(tmp_path: Path, gap, mode: str = "watch"):
    result = await run_scenario(_scenario(gap, mode), root=tmp_path)
    run_dir = next((tmp_path / "runs").iterdir())
    return result, run_dir


@pytest.mark.parametrize("gap, would_skip", [(_popup, 1), (None, 0), (_caret, 0)], ids=["popup", "still", "caret"])
async def test_watch_counts_and_the_click_still_runs(tmp_path, gap, would_skip) -> None:
    result, run_dir = await _watched(tmp_path, gap)

    assert result.outcome == "success", result.summary()
    summary = fresh_look_summary(run_dir)
    assert summary is not None
    assert (summary["checked"], summary["would_skip"], summary["no_answer"]) == (1, would_skip, 0)
    assert 0 <= summary["typical_ms"] == summary["slowest_ms"]
    assert run_fresh_look(run_dir.name, run_dir.parent) == summary
    record = json.loads((run_dir / "step_1" / RECORD_NAME).read_text(encoding="utf-8"))
    assert set(record) == {"mode", "action", "x", "y", "changed", "would_skip", "look_ms", "other_monitor"}
    assert (record["action"], record["would_skip"]) == ("click", bool(would_skip))
    pictures = [run_dir / "step_1" / name for name in PICTURE_NAMES]
    assert [p.exists() for p in pictures] == [bool(would_skip)] * 2
    if would_skip:
        before, now = (Image.open(p).convert("RGB") for p in pictures)
        assert before.size == now.size == (80, 80)
        assert before.tobytes() != now.tobytes()


async def test_off_takes_no_look_and_has_no_summary(tmp_path) -> None:
    result, run_dir = await _watched(tmp_path, _popup, mode="off")
    assert result.outcome == "success"
    assert not list(run_dir.rglob("fresh_look*")) and fresh_look_summary(run_dir) is None
    assert run_fresh_look(run_dir.name, run_dir.parent) is None


def test_a_watch_run_with_no_checked_action_reports_zeros_and_bad_files_are_left_out(tmp_path) -> None:
    (tmp_path / "settings.json").write_text(json.dumps({"OPERON_FRESH_LOOK": "watch"}), encoding="utf-8")
    for step, text in ((1, "not json"), (2, "[1]")):
        (tmp_path / f"step_{step}").mkdir()
        (tmp_path / f"step_{step}" / RECORD_NAME).write_text(text, encoding="utf-8")
    zeros = {"mode": "watch", "checked": 0, "would_skip": 0, "no_answer": 0, "typical_ms": None, "slowest_ms": None}
    assert fresh_look_summary(tmp_path) == zeros
    assert run_fresh_look(tmp_path.name, tmp_path.parent) == zeros


def test_the_report_says_the_counts_in_one_line(tmp_path) -> None:
    for step, (changed, skip, ms) in enumerate([(0.0, False, 210.0), (0.5, True, 640.0), (None, False, 100.0)], 1):
        (tmp_path / "r1" / f"step_{step}").mkdir(parents=True)
        record = {"mode": "watch", "changed": changed, "would_skip": skip, "look_ms": ms}
        (tmp_path / "r1" / f"step_{step}" / RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path))
    field = frontdoor._fresh_look_field(loop, "r1")
    assert frontdoor._fresh_look_field(loop, "another") == {}

    report = {"outcome": "Done", "intent": "x", "summary": "s", "permission_mode": "auto", "run_dir": "d", **field}
    assert ("Look again before clicking (watch only): 2 actions checked, 1 would have been skipped, "
            "1 look gave no answer; added time typically 0.21 s, slowest 0.64 s") in frontdoor.format_report(report)


# -- the gate stage ---------------------------------------------------------------------------------


def _watch(tmp_path, monkeypatch, *, peek, action: AgentAction = CLICK, left: int = 0):
    loop, ctx, execute, hints = _setup(tmp_path, monkeypatch, flag=False, action=action, peek=peek, left=left)
    monkeypatch.setenv("OPERON_FRESH_LOOK", "watch")
    return loop, ctx, execute, hints


async def _record(tmp_path: Path) -> dict | None:
    await bg_writer.flush()
    path = tmp_path / RECORD_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _popup_peek(tmp_path, *, left: int = 0):
    path = _save(tmp_path / "peek.png", popup=True)
    return AsyncMock(return_value=_frame(path, left)), path


async def test_watch_never_skips_hints_or_fails_the_step(tmp_path, monkeypatch) -> None:
    peek, path = _popup_peek(tmp_path)
    loop, ctx, execute, hints = _watch(tmp_path, monkeypatch, peek=peek)
    await _run(loop, ctx)
    execute.assert_awaited_once()
    hints.assert_not_called()
    assert ctx.fresh_look_stale is None and ctx.executed_action.success
    assert ctx.executed_action.failure_category is None
    assert not Path(path).exists()
    record = await _record(tmp_path)
    assert record["would_skip"] is True and record["changed"] > 0.1 and record["other_monitor"] is False


async def _hang():
    await asyncio.sleep(3600)


def _unreadable(tmp_path):
    (tmp_path / "junk.png").write_bytes(b"junk")
    return AsyncMock(return_value=_frame(str(tmp_path / "junk.png")))


@pytest.mark.parametrize("case", ["none", "error", "timeout", "unreadable"])
async def test_a_look_with_no_answer_is_recorded_as_unanswered(tmp_path, monkeypatch, case) -> None:
    monkeypatch.setattr("operon.agent.loop.PEEK_TIMEOUT_S", 0.05)
    peek = {"none": AsyncMock(return_value=None), "error": AsyncMock(side_effect=RuntimeError("boom")),
            "timeout": _hang, "unreadable": _unreadable(tmp_path)}[case]
    loop, ctx, execute, _ = _watch(tmp_path, monkeypatch, peek=peek)
    await _run(loop, ctx)
    execute.assert_awaited_once()
    record = await _record(tmp_path)
    assert (record["changed"], record["would_skip"]) == (None, False)
    assert record["look_ms"] >= (40 if case == "timeout" else 0)
    for task in loop._late_peeks:
        task.cancel()


async def test_a_stuck_earlier_look_is_recorded_with_no_time(tmp_path, monkeypatch) -> None:
    loop, ctx, execute, _ = _watch(tmp_path, monkeypatch, peek=_hang)
    stuck = asyncio.ensure_future(_hang())
    loop._late_peeks.add(stuck)
    try:
        await _run(loop, ctx)
    finally:
        stuck.cancel()
    execute.assert_awaited_once()
    record = await _record(tmp_path)
    assert (record["changed"], record["would_skip"], record["look_ms"]) == (None, False, None)


async def test_an_approved_action_is_not_checked_or_recorded(tmp_path, monkeypatch) -> None:
    peek, _ = _popup_peek(tmp_path)
    loop, ctx, execute, _ = _watch(tmp_path, monkeypatch, peek=peek)
    loop._scratch("r1").approved_gate_action = (loop._approval_key("r1", CLICK), frozenset({"coordinate_thrash"}))
    await _run(loop, ctx)
    peek.assert_not_awaited()
    execute.assert_awaited_once()
    assert await _record(tmp_path) is None


async def test_a_stop_during_the_look_writes_nothing(tmp_path, monkeypatch) -> None:
    loop, ctx, execute, _ = _watch(tmp_path, monkeypatch, peek=None)
    state = {"stopped": False}

    async def peek_then_stop():
        state["stopped"] = True
        return _frame(_save(tmp_path / "peek.png", popup=True))

    async def stopped(run_id):
        return state["stopped"]

    loop.executor.peek_frame = peek_then_stop
    loop._run_cancelled = stopped
    loop._cancelled_response = lambda record: "cancelled"
    assert await _run(loop, ctx) == "cancelled"
    execute.assert_not_awaited()
    await bg_writer.flush()
    assert not list(tmp_path.glob("fresh_look*"))


@pytest.mark.parametrize("action", [
    AgentAction(action_type=ActionType.TYPE, x=200, y=150, text="hello"),
    AgentAction(action_type=ActionType.DRAG, x=200, y=150, x_end=10, y_end=10),
    AgentAction(action_type=ActionType.HOVER, x=200, y=150),
    AgentAction(action_type=ActionType.BATCH, actions=[
        CLICK, AgentAction(action_type=ActionType.CLICK, x=10, y=10)]),
], ids=["type", "drag", "hover", "batch"])
async def test_every_pointer_action_is_recorded_without_its_text(tmp_path, monkeypatch, action) -> None:
    peek, _ = _popup_peek(tmp_path)
    loop, ctx, execute, _ = _watch(tmp_path, monkeypatch, peek=peek, action=action)
    await _run(loop, ctx)
    execute.assert_awaited_once()
    record = await _record(tmp_path)
    assert (record["action"], record["x"], record["y"], record["would_skip"]) == (action.action_type.value, 200, 150, True)
    assert "hello" not in (tmp_path / RECORD_NAME).read_text(encoding="utf-8")


async def test_the_pictures_come_from_each_monitors_own_origin(tmp_path, monkeypatch) -> None:
    peek, _ = _popup_peek(tmp_path, left=1920)
    action = AgentAction(action_type=ActionType.CLICK, x=1925, y=5)  # near the corner: padded, not clamped
    loop, ctx, _, _ = _watch(tmp_path, monkeypatch, peek=peek, action=action, left=1920 - 1800)
    await _run(loop, ctx)
    record = await _record(tmp_path)
    assert (record["changed"], record["would_skip"], record["other_monitor"]) == (1.0, True, True)
    assert [Image.open(tmp_path / name).size for name in PICTURE_NAMES] == [(80, 80)] * 2
    assert Image.open(tmp_path / PICTURE_NAMES[1]).convert("RGB").getpixel((0, 0)) == (0, 0, 0)


async def test_pictures_that_cannot_be_made_keep_the_record_and_the_action(tmp_path, monkeypatch) -> None:
    def broken(*_args):
        raise OSError("no picture")

    monkeypatch.setattr("operon.agent.loop.spot_picture", broken)
    peek, _ = _popup_peek(tmp_path)
    loop, ctx, execute, _ = _watch(tmp_path, monkeypatch, peek=peek)
    await _run(loop, ctx)
    execute.assert_awaited_once()
    assert (await _record(tmp_path))["would_skip"] is True
    assert loop._recovered_errors["r1"]


async def test_an_earlier_attempts_pictures_do_not_stay_beside_a_new_record(tmp_path, monkeypatch) -> None:
    for name in PICTURE_NAMES:
        (tmp_path / name).write_bytes(b"old")
    loop, ctx, _, _ = _watch(tmp_path, monkeypatch, peek=AsyncMock(return_value=None))
    await _run(loop, ctx)
    assert (await _record(tmp_path))["would_skip"] is False
    assert not any((tmp_path / name).exists() for name in PICTURE_NAMES)


async def test_on_writes_no_record_and_no_pictures(tmp_path, monkeypatch) -> None:
    peek, _ = _popup_peek(tmp_path)
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    await _run(loop, ctx)
    execute.assert_not_awaited()
    await bg_writer.flush()
    assert not list(tmp_path.glob("fresh_look*")) and ctx.fresh_look_note is None


# -- a secret step hides and deletes the pictures, like before.png ----------------------------------


def _run_with_pictures(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "run-pictures"
    for step in (1, 2, 3):
        (run_dir / f"step_{step}").mkdir(parents=True)
        for name in PICTURE_NAMES:
            (run_dir / f"step_{step}" / name).write_bytes(b"png")
    secret = {"action_type": "type", "text": "{{secret:bank}}"}
    rows = [{"step_index": i, "policy_decision": {"action": secret if i == 2 else {"action_type": "click"}},
             "executed_action": {"action": secret if i == 2 else {"action_type": "click"}}} for i in (1, 2, 3)]
    (run_dir / "run.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    return run_dir


def test_the_export_drops_the_pictures_of_a_secret_step_and_the_one_after(tmp_path, monkeypatch) -> None:
    import zipfile

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    run_dir = _run_with_pictures(tmp_path)
    write_clean_zip(run_dir, tmp_path / "out.zip")
    names = zipfile.ZipFile(tmp_path / "out.zip").namelist()
    kept = {step for step in (1, 2, 3) for name in PICTURE_NAMES if any(n.endswith(f"step_{step}/{name}") for n in names)}
    assert kept == {1}


def test_private_screens_deletes_the_pictures(tmp_path) -> None:
    run_dir = _run_with_pictures(tmp_path)
    delete_private_screens(run_dir, tmp_path / "browser", tmp_path / "desktop")
    left = {step for step in (1, 2, 3) for name in PICTURE_NAMES if (run_dir / f"step_{step}" / name).exists()}
    assert left == {1}


# -- the setting and the ability --------------------------------------------------------------------


@pytest.mark.parametrize("value, mode", [
    ("on", "on"), ("1", "on"), ("TRUE", "on"), ("yes", "on"), (" Watch ", "watch"), ("watch", "watch"),
    ("off", "off"), ("0", "off"), ("false", "off"), ("no", "off"), ("", "off"), ("sometimes", "off"),
])
def test_each_value_of_the_setting(value, mode) -> None:
    settings = Settings.from_env({"OPERON_FRESH_LOOK": value})
    assert settings.fresh_look == mode
    assert any("OPERON_FRESH_LOOK" in w for w in settings.warnings) == (value == "sometimes")


def test_watch_is_not_the_ability_and_old_boolean_settings_still_read(monkeypatch) -> None:
    for saved, on in (({"OPERON_FRESH_LOOK": True}, True), ({"OPERON_FRESH_LOOK": False}, False),
                      ({"OPERON_FRESH_LOOK": "on"}, True), ({"OPERON_FRESH_LOOK": "watch"}, False)):
        assert abilities.current(abilities._as_saved(saved, get_settings()))["fresh_look"] is on, saved

    monkeypatch.setenv("OPERON_FRESH_LOOK", "watch")
    server = get_settings()
    assert abilities.changes({"fresh_look": False}, server, "auto") == {}  # keeps watching
    assert abilities.changes({}, server, "auto") == {}
    chosen = abilities.changes({"fresh_look": True}, server, "auto")
    assert chosen == {"fresh_look": "on"}
    with task_settings_scope(chosen):
        assert get_settings().fresh_look == "on"
