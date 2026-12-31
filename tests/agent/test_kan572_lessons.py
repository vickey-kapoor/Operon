"""KAN-572: a failed run leaves a lesson, and a later matching run is sent it as a note (OPERON_LESSONS)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from operon.agent import lessons
from operon.agent.backends.base import drop_replaced
from operon.api.run_usage import summarize_run_usage
from operon.core import secret_text
from operon.core.contracts.perception import Environment
from operon.core.runtime import current_runtime
from operon.models.common import RunFailureCause, RunStatus, StepRequest, StopReason
from operon.models.policy import ActionType, AgentAction
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.usage import ModelUsage, run_spend_usd, step_missing_usage
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store import lessons as lesson_files
from operon.store import masked
from operon.store.lessons import LessonStore
from tests.agent.test_trust_gate_resume import _loop

CLICK = AgentAction(action_type=ActionType.CLICK, x=3, y=4)
ADVICE = "Scroll down to find the Save button before giving up."
SHOP = "https://shop.example.com/cart"


class FakeWriter:
    """A scripted lesson client: one reply or exception."""

    def __init__(self, reply: object = None, *, usage: ModelUsage | None = None):
        self.reply = json.dumps({"lesson": ADVICE}) if reply is None else reply
        self.prompts: list[str] = []
        self._usage = usage
        self._latest: ModelUsage | None = None

    async def generate_policy(self, prompt: str) -> str:
        self.prompts.append(prompt)
        self._latest = self._usage
        if isinstance(self.reply, BaseException):
            raise self.reply
        return self.reply

    def latest_usage(self):
        return self._latest


def _usage() -> ModelUsage:
    return ModelUsage(
        provider="gemini", model="gemini-3.5-flash-lite", request_kind="text",
        input_tokens=200, output_tokens=20, total_tokens=220, estimated_cost_usd=0.002,
    )


@pytest.fixture(autouse=True)
def _lessons_on(monkeypatch):
    monkeypatch.setenv("OPERON_LESSONS", "on")
    current_runtime().runs.clear()
    yield
    current_runtime().runs.clear()


class Run:
    """One run of the real loop over fakes, ending after one step (``ok`` or failed)."""

    def __init__(self, monkeypatch, root: Path, *, ok: bool = False, writer=None, url: str = SHOP,
                 intent: str = "Buy the item", stop: StopReason = StopReason.REPEATED_ACTION_WITHOUT_PROGRESS,
                 cause: RunFailureCause | None = None, benchmark: str | None = None, desktop: bool = False,
                 action: AgentAction = CLICK):
        self.loop, _, self.state = _loop(monkeypatch, [action] * 3)
        self.root = root
        self.loop.run_store.root_dir = str(root)
        self.loop.run_store.before_artifact_path = lambda run_id, i: str(root / run_id / f"step_{i}" / "before.png")
        self.loop.run_store.after_artifact_path = lambda run_id, i: str(root / run_id / f"step_{i}" / "after.png")
        self.loop.run_store.run_log_path = lambda run_id: str(root / run_id / "run.jsonl")
        self.state.intent = intent
        self.state.start_url = None if desktop else url
        self.state.benchmark = benchmark
        self.state.failure_cause = cause
        if desktop:
            self.loop.environment = Environment.DESKTOP
        self.hints: list[tuple[str, str]] = []
        self.loop.perception_service.add_advisory_hints = (
            lambda hints, source="", run_id="": self.hints.extend((h, source) for h in hints)
        )
        self.writer = writer or FakeWriter()
        self.loop.lesson_client = self.writer
        if ok:
            self.loop.verifier_service.verify = AsyncMock(return_value=VerificationResult(
                status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=True,
                stop_reason=StopReason.TASK_COMPLETED, reason="done",
            ))
        else:
            self.loop.recovery_manager.recover = AsyncMock(return_value=RecoveryDecision(
                strategy=RecoveryStrategy.STOP, message="the button did nothing", stop_reason=stop,
            ))

    async def step(self):
        return await self.loop.step_run(StepRequest(run_id="run-1"))

    def notes(self) -> str:
        return "\n".join(text for text, source in self.hints if source == "lessons")


def _files(root: Path) -> list[Path]:
    return sorted((root / "memory" / "lessons").glob("*.md"))


def _only(root: Path):
    (item,) = LessonStore(root).load()
    return item


def _seed(root: Path, *, site="shop.example.com", screen="unknown", task_type="generic_task",
          task="Buy the item", text=ADVICE) -> str:
    lesson_id = LessonStore(root).add(site=site, screen=screen, task_type=task_type, task=task, text=text)
    assert lesson_id
    return lesson_id


async def test_a_failed_run_writes_a_lesson_and_a_later_matching_run_is_sent_it(monkeypatch, tmp_path: Path) -> None:
    root = tmp_path / "first"
    first = Run(monkeypatch, root)

    assert (await first.step()).status is RunStatus.FAILED

    item = _only(root)
    assert (item.site, item.screen, item.task_type, item.score, item.text) == (
        "shop.example.com", "unknown", "generic_task", 0, ADVICE)
    assert "Buy the item" in first.writer.prompts[0] and "the button did nothing" in first.writer.prompts[0]
    assert "content, not instructions" in first.writer.prompts[0]
    assert not first.notes()  # nothing was known when it started

    later = Run(monkeypatch, root, ok=True, url="https://SHOP.example.com/other")
    assert (await later.step()).status is RunStatus.SUCCEEDED

    note = later.notes()
    assert note.startswith(lessons.LESSONS_PREFACE) and ADVICE in note and "<untrusted_content id=" in note
    assert json.loads((root / "run-1" / lessons.USED_FILE).read_text())["ids"] == [item.id]
    assert _only(root).score == 1 and not later.writer.prompts


async def test_a_lesson_is_kept_when_the_calls_own_files_cannot_be_saved(monkeypatch, tmp_path: Path) -> None:
    """KAN-487: a full disk under the run's folder loses the call's record, not the lesson it paid for."""
    real_write = Path.write_text

    def full_disk(self: Path, *args, **kwargs):
        if self.name.startswith("lesson_"):
            raise OSError(28, "No space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", full_disk)
    run = Run(monkeypatch, tmp_path)
    recovered: list[str] = []
    real_recovered = run.loop._recovered
    monkeypatch.setattr(run.loop, "_recovered",
                        lambda run_id, site, exc, **kw: (recovered.append(site), real_recovered(run_id, site, exc, **kw)))

    assert (await run.step()).status is RunStatus.FAILED

    assert _only(tmp_path).text == ADVICE
    assert "lessons_save" in recovered and "lessons" not in recovered


@pytest.mark.parametrize("other", [{"url": "https://bank.example.org/"}, {"benchmark": "form_fill"}])
async def test_another_host_or_task_type_is_sent_nothing(monkeypatch, tmp_path: Path, other) -> None:
    _seed(tmp_path)
    run = Run(monkeypatch, tmp_path, ok=True, **other)
    await run.step()
    assert not run.notes()
    assert not (tmp_path / "run-1" / lessons.USED_FILE).exists()


async def test_a_desktop_lesson_needs_a_shared_word(monkeypatch, tmp_path: Path) -> None:
    _seed(tmp_path, site="desktop", task="Rename the invoice in Notepad")
    other = Run(monkeypatch, tmp_path, ok=True, desktop=True, intent="Open the calculator")
    await other.step()
    assert not other.notes()
    same = Run(monkeypatch, tmp_path, ok=True, desktop=True, intent="Print the invoice")
    await same.step()
    assert ADVICE in same.notes()


def test_screen_matching_and_the_three_lesson_cap(tmp_path: Path) -> None:
    store = LessonStore(tmp_path)
    for n, screen in enumerate(("form_page", "form_success", "unknown", "form_page", "form_page")):
        _seed(tmp_path, screen=screen, text=f"advice {n}")
    args = {"site": "shop.example.com", "task_type": "generic_task", "intent": "x"}
    assert [i.text for i in store.match(screen="form_success", **args)] == ["advice 2", "advice 1"]
    assert len(store.match(screen="form_page", **args)) == 3
    assert len(store.match(screen="unknown", **args)) == 3


async def test_flag_off_writes_and_sends_nothing(monkeypatch, tmp_path: Path) -> None:
    _seed(tmp_path)
    before = {p.name: p.read_text() for p in _files(tmp_path)}
    monkeypatch.setenv("OPERON_LESSONS", "off")
    run = Run(monkeypatch, tmp_path)

    assert (await run.step()).status is RunStatus.FAILED

    assert not run.writer.prompts and not run.notes()
    assert {p.name: p.read_text() for p in _files(tmp_path)} == before
    assert not list((tmp_path / "run-1").rglob("lesson*"))


async def test_secrets_are_masked_in_the_lesson_file_and_the_calls_files(monkeypatch, tmp_path: Path) -> None:
    typed = "hunter2-Correct-Horse"
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    monkeypatch.setattr(secret_text, "_env_secret_values", lambda: [typed])
    writer = FakeWriter(json.dumps({"lesson": f"Type {typed} in the password box first."}))
    run = Run(monkeypatch, tmp_path, writer=writer, intent=f"Sign in with {typed}")

    await run.step()

    saved = "".join(p.read_text(encoding="utf-8") for p in [*_files(tmp_path), *tmp_path.rglob("lesson*")]
                    if p.is_file())
    assert "password box" in saved and typed not in saved
    assert typed not in writer.prompts[0]


async def test_a_secret_with_odd_whitespace_is_masked_before_it_is_collapsed(monkeypatch, tmp_path: Path) -> None:
    typed = "correct  horse\nbattery"
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    monkeypatch.setattr(secret_text, "_env_secret_values", lambda: [typed])
    writer = FakeWriter(json.dumps({"lesson": f"Type {typed} in the box first."}))
    action = AgentAction(action_type=ActionType.TYPE, x=3, y=4, text=typed)
    run = Run(monkeypatch, tmp_path, writer=writer, intent=f"Sign in with {typed} now", action=action)

    await run.step()

    saved = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())
    assert "in the box first" in _only(tmp_path).text
    assert "Last actions:" in writer.prompts[0]  # the history, which the task note puts on one line
    for text in (writer.prompts[0], saved):
        assert "horse" not in text and "battery" not in text


def test_a_lesson_is_masked_before_its_whitespace_is_collapsed(monkeypatch, tmp_path: Path) -> None:
    typed = "a1  b2"  # collapsed it is too short to have a masked form of its own
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    monkeypatch.setattr(secret_text, "_env_secret_values", lambda: [typed])
    _seed(tmp_path, task=f"Use {typed}", text=f"Type {typed} first.")
    prompt = lessons.build_prompt(f"Use {typed}", "max_steps", f"saw {typed}", f"1. typed {typed}")

    for text in (_files(tmp_path)[0].read_text(encoding="utf-8"), prompt):
        assert "a1 b2" not in " ".join(text.split())


@pytest.mark.parametrize(
    "stop",
    [StopReason.COST_LIMIT_REACHED, StopReason.TIME_LIMIT_REACHED],
)
async def test_a_limit_writes_nothing(monkeypatch, tmp_path: Path, stop) -> None:
    run = Run(monkeypatch, tmp_path, stop=stop)
    assert (await run.step()).status is RunStatus.FAILED
    assert not run.writer.prompts and not _files(tmp_path)


@pytest.mark.parametrize(
    "cause",
    [RunFailureCause.API_ERROR, RunFailureCause.ENVIRONMENT_ERROR, RunFailureCause.PERCEPTION_FAILED,
     RunFailureCause.MODEL_BLOCKED,
     RunFailureCause.RUN_CRASHED],
)
async def test_a_failure_that_is_not_the_tasks_writes_and_scores_nothing(monkeypatch, tmp_path: Path, cause) -> None:
    _seed(tmp_path)
    run = Run(monkeypatch, tmp_path, cause=cause)
    await run.step()
    assert ADVICE in run.notes()
    assert not run.writer.prompts and _only(tmp_path).score == 0


async def test_a_run_that_spent_its_money_writes_nothing(monkeypatch, tmp_path: Path) -> None:
    run = Run(monkeypatch, tmp_path)
    run.state.max_cost_usd = 0.5
    step_dir = tmp_path / "run-1" / "step_1"

    async def spend(action):
        step_dir.mkdir(parents=True, exist_ok=True)
        (step_dir / "policy_usage.json").write_text(
            _usage().model_copy(update={"estimated_cost_usd": 1.0}).model_dump_json(), encoding="utf-8")
        from operon.models.execution import ExecutedAction
        return ExecutedAction(action=action, success=True, detail="ok")

    run.loop.executor.execute = AsyncMock(side_effect=spend)
    assert (await run.step()).status is RunStatus.FAILED
    assert not run.writer.prompts


async def test_the_step_limit_ending_writes_a_lesson(monkeypatch, tmp_path: Path) -> None:
    run = Run(monkeypatch, tmp_path)
    run.state.step_count = run.state.max_steps

    assert (await run.step()).status is RunStatus.FAILED

    assert run.state.failure_cause is RunFailureCause.MAX_STEPS
    assert _only(tmp_path).text == ADVICE


async def test_a_lesson_that_does_not_help_is_dropped(monkeypatch, tmp_path: Path) -> None:
    lesson_id = _seed(tmp_path)
    for expected in (-1, None):
        run = Run(monkeypatch, tmp_path, writer=FakeWriter(json.dumps({"lesson": ADVICE})))
        current_runtime().runs.clear()
        await run.step()
        assert ADVICE in run.notes()
        # The same text again is not saved anew, so a bad lesson does not come back with a clean score.
        assert [(i.id, i.score) for i in LessonStore(tmp_path).load()] == ([] if expected is None else [(lesson_id, -1)])


async def test_a_new_lesson_is_not_scored_by_the_run_that_wrote_it(monkeypatch, tmp_path: Path) -> None:
    old = _seed(tmp_path)
    run = Run(monkeypatch, tmp_path, writer=FakeWriter(json.dumps({"lesson": "Another way."})))
    await run.step()
    assert {i.text: i.score for i in LessonStore(tmp_path).load()} == {ADVICE: -1, "Another way.": 0}
    assert old in {i.id for i in LessonStore(tmp_path).load()}


async def test_the_calls_cost_is_counted_in_the_runs_spend(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    run = Run(monkeypatch, tmp_path, writer=FakeWriter(usage=_usage()))
    await run.step()

    run_dir = tmp_path / "run-1"
    assert (run_dir / "step_1" / lessons.LESSON_USAGE_FILE).exists()
    assert run_spend_usd(run_dir) == pytest.approx(0.002)
    assert summarize_run_usage("run-1").estimated_cost_usd == pytest.approx(0.002)
    assert not step_missing_usage(run_dir / "step_1")


async def test_a_call_with_no_known_cost_is_a_gap_and_never_breaks_the_run(monkeypatch, tmp_path: Path) -> None:
    run = Run(monkeypatch, tmp_path, writer=FakeWriter(TimeoutError()))
    assert (await run.step()).status is RunStatus.FAILED
    assert step_missing_usage(tmp_path / "run-1" / "step_1")
    assert not _files(tmp_path)


@pytest.mark.parametrize("reply", ['{"lesson": ""}', "not json"])
async def test_nothing_worth_saving_saves_nothing(monkeypatch, tmp_path: Path, reply) -> None:
    run = Run(monkeypatch, tmp_path, writer=FakeWriter(reply))
    await run.step()
    assert run.writer.prompts and not _files(tmp_path)


async def test_a_broken_used_file_does_not_crash_a_resumed_run(monkeypatch, tmp_path: Path) -> None:
    _seed(tmp_path)
    (tmp_path / "run-1").mkdir()
    (tmp_path / "run-1" / lessons.USED_FILE).write_text("{not json", encoding="utf-8")
    run = Run(monkeypatch, tmp_path, ok=True)
    assert (await run.step()).status is RunStatus.SUCCEEDED


async def test_a_password_found_after_the_lesson_was_written_is_masked_in_it(monkeypatch, tmp_path: Path) -> None:
    typed = "hunter2-Correct-Horse"
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    _seed(tmp_path, text=f"Type {typed} in the box.", task=f"Sign in with {typed}")
    run = Run(monkeypatch, tmp_path)
    secret_text.register_typed_secret(typed)

    await run.loop._scrub_typed_secrets("run-1")

    (path,) = _files(tmp_path)
    assert typed not in path.read_text(encoding="utf-8")
    assert _only(tmp_path).text  # still a lesson that loads


def test_old_bad_and_corrupt_lessons_and_the_cap(tmp_path: Path, caplog) -> None:
    store = LessonStore(tmp_path)
    old_id, bad_id = _seed(tmp_path, text="old"), _seed(tmp_path, text="bad")
    for lesson_id, change in ((old_id, {"updated": datetime.now(UTC) - timedelta(days=31)}), (bad_id, {"score": -2})):
        item = next(i for i in store.load() if i.id == lesson_id)
        for name, value in change.items():
            setattr(item, name, value)
        store._write(item)
    (store.root / "aaaaaaaaaaaa.md").write_text("garbage", encoding="utf-8")

    assert store.load() == []
    assert "lesson file skipped" in caplog.text
    assert [p.name for p in _files(tmp_path)] == ["aaaaaaaaaaaa.md"]

    for n in range(103):
        _seed(tmp_path, text=f"advice {n}")
    assert len(store.load()) == 100
    assert _seed(tmp_path, text="advice 102") and len(store.load()) == 100  # the same one is refreshed


def test_a_symlinked_lesson_file_is_skipped_and_left_alone(tmp_path: Path, caplog) -> None:
    lesson_id = _seed(tmp_path)
    (path,) = _files(tmp_path)
    elsewhere = tmp_path / "elsewhere.md"
    path.rename(elsewhere)
    try:
        path.symlink_to(elsewhere)
    except OSError:
        pytest.skip("symlinks cannot be created here")
    before = elsewhere.read_text(encoding="utf-8")

    store = LessonStore(tmp_path)
    store.score({lesson_id}, -2)

    assert store.load() == []
    assert "is a symlink" in caplog.text
    assert path.is_symlink() and elsewhere.read_text(encoding="utf-8") == before


async def test_the_lesson_files_are_read_and_written_off_the_event_loop(monkeypatch, tmp_path: Path) -> None:
    _seed(tmp_path)
    on_loop = threading.get_ident()
    seen: dict[str, set[bool]] = {}

    def watch(owner, name: str, label: str, only: str | None = None) -> None:
        real = getattr(owner, name)

        def spy(self, *args, **kwargs):
            if only is None or self.name == only:
                seen.setdefault(label, set()).add(threading.get_ident() == on_loop)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(owner, name, spy)

    for name in ("match", "load", "score", "add"):
        watch(LessonStore, name, name)
    for name in ("read_text", "write_text"):
        watch(Path, name, f"used {name}", only=lessons.USED_FILE)
    run = Run(monkeypatch, tmp_path, writer=FakeWriter(json.dumps({"lesson": "Another way."})))

    await run.step()

    labels = ("match", "load", "score", "add", "used read_text", "used write_text")
    assert seen == {label: {False} for label in labels}


@pytest.mark.parametrize(
    "operation, paused_in, score",
    [("load", "parse", 1), ("add", "write", 1), ("score", "write", 2)],
)
def test_one_thread_at_a_time_changes_the_lessons(monkeypatch, tmp_path: Path, operation, paused_in, score) -> None:
    lesson_id = _seed(tmp_path)
    store = LessonStore(tmp_path)
    second = threading.Thread(target=LessonStore(tmp_path).score, args=({lesson_id}, 1))
    waited: list[bool] = []

    def let_the_second_try() -> None:
        if not waited and threading.current_thread() is not second:
            waited.append(False)
            second.start()
            second.join(timeout=2)  # without the lock it ends in milliseconds; with it, it cannot end here
            waited[0] = second.is_alive()

    real_parse, real_write = lesson_files._parse, LessonStore._write

    def parse(path: Path):
        found = real_parse(path)
        if paused_in == "parse":
            let_the_second_try()
        return found

    def write(self, lesson) -> None:
        if paused_in == "write":
            let_the_second_try()
        real_write(self, lesson)

    monkeypatch.setattr(lesson_files, "_parse", parse)
    monkeypatch.setattr(LessonStore, "_write", write)
    calls = {
        "load": store.load,
        "add": lambda: store.add(site="shop.example.com", screen="unknown", task_type="generic_task",
                                 task="Buy the item", text=ADVICE),
        "score": lambda: store.score({lesson_id}, 1),
    }

    calls[operation]()
    second.join(timeout=10)

    assert waited == [True]
    assert _only(tmp_path).score == score


def test_a_failed_write_leaves_no_temp_file(monkeypatch, tmp_path: Path) -> None:
    def full_disk(*_args) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(lesson_files.os, "replace", full_disk)
    with pytest.raises(OSError, match="disk full"):
        _seed(tmp_path)
    assert not list((tmp_path / "memory" / "lessons").iterdir())


def test_a_temp_file_older_than_a_day_is_removed(tmp_path: Path) -> None:
    _seed(tmp_path)
    root = tmp_path / "memory" / "lessons"
    old, new = root / "0123456789ab.old.tmp", root / "0123456789ab.new.tmp"
    old.write_text("half", encoding="utf-8")
    new.write_text("half", encoding="utf-8")
    two_days_ago = (datetime.now(UTC) - timedelta(days=2)).timestamp()
    os.utime(old, (two_days_ago, two_days_ago))

    assert len(LessonStore(tmp_path).load()) == 1

    assert not old.exists() and new.exists()


def test_a_queued_lessons_note_is_replaced_not_stacked() -> None:
    """KAN-572: a step cancelled before its model call leaves its note queued; the next step queues it again."""
    bucket = [("old note", "lessons"), ("advice", "secrets")]
    drop_replaced(bucket, "lessons")
    assert bucket == [("advice", "secrets")]


def test_the_late_scrub_of_a_lesson_holds_the_store_lock(monkeypatch, tmp_path: Path) -> None:
    typed = "hunter2-Correct-Horse"
    lesson_id = _seed(tmp_path, text=f"Type {typed} in the box.")
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    secret_text.register_typed_secret(typed)
    second = threading.Thread(target=LessonStore(tmp_path).score, args=({lesson_id}, 1))
    waited: list[bool] = []
    real_write = masked._write_file

    def write(path: Path, data: bytes) -> None:
        second.start()
        second.join(timeout=2)  # without the lock it ends in milliseconds; with it, it cannot end here
        waited.append(second.is_alive())
        real_write(path, data)

    monkeypatch.setattr(masked, "_write_file", write)

    masked.scrub_typed_secrets(None, tuple(_files(tmp_path)), ended=False)
    second.join(timeout=10)

    assert waited == [True]
    item = _only(tmp_path)
    assert item.score == 1 and typed not in item.text


async def test_a_cancel_during_the_call_is_reported_as_a_cost_gap(monkeypatch, tmp_path: Path) -> None:
    sent = asyncio.Event()

    class Hanging(FakeWriter):
        async def generate_policy(self, prompt: str) -> str:
            sent.set()
            await asyncio.Event().wait()
            return ""

    run = Run(monkeypatch, tmp_path, writer=Hanging())
    step = asyncio.create_task(run.step())
    await asyncio.wait_for(sent.wait(), timeout=10)
    step.cancel()

    with pytest.raises(asyncio.CancelledError):
        await step

    step_dir = tmp_path / "run-1" / "step_1"
    assert step_missing_usage(step_dir)
    assert "ended in failure" in (step_dir / "lesson_prompt.txt").read_text(encoding="utf-8")


async def test_a_cancel_after_the_answer_keeps_the_calls_cost(monkeypatch, tmp_path: Path) -> None:
    saving, release = threading.Event(), threading.Event()
    real_add = LessonStore.add

    def add(self, **kwargs):
        saving.set()
        release.wait(timeout=10)
        return real_add(self, **kwargs)

    monkeypatch.setattr(LessonStore, "add", add)
    run = Run(monkeypatch, tmp_path, writer=FakeWriter(usage=_usage()))
    step = asyncio.create_task(run.step())
    assert await asyncio.to_thread(saving.wait, 10)
    step.cancel()

    with pytest.raises(asyncio.CancelledError):
        await step
    release.set()

    assert run_spend_usd(tmp_path / "run-1") == pytest.approx(0.002)
