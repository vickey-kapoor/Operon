"""A yes is tied to the screen it was given on (KAN-538)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent import control
from operon.agent.loop import AgentLoop
from operon.agent.policy.trust_gate import TrustGate
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.store.background_writer import bg_writer
from tests.agent.backends.test_gemini_give_up import _click, _loop, _reply
from tests.agent.test_ask_user import _ran, _recording, _start, _step
from tests.fixtures.frontdoor import build_loop
from tests.fixtures.screens import png, screen

BUY = AgentAction(action_type=ActionType.TYPE, x=600, y=420, text="purchase now")
URL = "https://shop.test/pay?token=sEcReT-t0ken"
WINDOW = ("42:7", (0, 0, 800, 500))


@pytest.fixture(autouse=True)
def _quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.agent import hitl

    monkeypatch.setattr(hitl, "notify_desktop", lambda *a, **k: None)
    monkeypatch.setattr(hitl, "post_hitl_webhook", AsyncMock())
    monkeypatch.setattr(hitl, "start_escalation_timer", AsyncMock())


class Scene:
    """What the screen, the address and the window are now; ``peeks``, when set, are the next extra frames."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.image = screen()
        self.url = URL
        self.window = WINDOW
        self.peeks: list = []
        self.count = 0
        root.mkdir(parents=True, exist_ok=True)

    def frame(self, image=None) -> CaptureFrame:
        self.count += 1
        path = self.root / f"shot_{self.count}.png"
        path.write_bytes(png(image or self.image))
        return CaptureFrame(artifact_path=str(path), width=800, height=500)

    def attach(self, loop: AgentLoop) -> None:
        async def capture(_record) -> CaptureFrame:
            return self.frame()

        async def peek() -> CaptureFrame:
            return self.frame(self.peeks.pop(0) if self.peeks else None)

        async def url(_run_id: str) -> str:
            return self.url

        async def window() -> tuple:
            return self.window

        loop.capture_service = SimpleNamespace(capture=capture)
        loop.executor.peek_frame = peek
        loop.executor.current_url_for_run = url
        loop.executor.window_in_front = window


def _build(monkeypatch, tmp_path: Path, actions=(BUY,), gate: TrustGate | None = None):
    loop, executor = build_loop(monkeypatch, tmp_path / "runs", list(actions), gate=gate)
    scene = Scene(tmp_path / "shots")
    scene.attach(loop)
    run_id = loop.run_store.create_run("Buy the item").run_id
    return loop, executor, scene, run_id


async def _go(loop: AgentLoop, run_id: str):
    await loop.step_run(StepRequest(run_id=run_id))
    return await loop.run_store.get_run(run_id)


async def _asked(loop: AgentLoop, run_id: str):
    record = await _go(loop, run_id)
    assert record.status is RunStatus.WAITING_FOR_USER
    return record


async def _yes_then_step(loop: AgentLoop, run_id: str):
    await loop.resume_run(run_id)
    return await _go(loop, run_id)


async def test_a_still_screen_runs_the_approved_action_once(monkeypatch, tmp_path) -> None:
    loop, executor, _scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == [BUY] and record.status is RunStatus.RUNNING
    assert (await _go(loop, run_id)).status is RunStatus.WAITING_FOR_USER  # a later repeat is asked again
    assert executor.executed == [BUY]


@pytest.mark.parametrize(
    "change, said",
    [
        (lambda s: setattr(s, "url", "https://shop.test/pay?token=other"), "The page address changed."),
        (lambda s: setattr(s, "window", ("43:7", WINDOW[1])), "The window in front changed."),
        (lambda s: setattr(s, "window", None), "I could not compare the screen."),
        (lambda s: setattr(s, "image", screen(button="red")), "Something on the screen changed."),
        (lambda s: setattr(s, "image", screen(total="449.00")), "Something on the screen changed."),
        (lambda s: setattr(s, "image", screen().resize((400, 250))), "I could not compare the screen."),
    ],
    ids=["address", "window", "window-gone", "around-the-button", "total-far-away", "other-size"],
)
async def test_a_changed_screen_asks_again(monkeypatch, tmp_path, change, said) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)
    change(scene)

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == [] and record.status is RunStatus.WAITING_FOR_USER
    assert record.pause_reason.startswith("The page changed since you said yes, so I did not run it: approve ")
    assert said in record.pause_reason and "purchase now" in record.pause_reason


@pytest.mark.parametrize(
    "before, after",
    [
        (screen(clock="10:41"), screen(clock="10:42")),
        (screen(), screen(caret=(200, 200))),
    ],
    ids=["clock", "caret"],
)
async def test_a_clock_or_a_caret_does_not_ask(monkeypatch, tmp_path, before, after) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    scene.image = before
    await _asked(loop, run_id)
    scene.image = after

    await _yes_then_step(loop, run_id)

    assert executor.executed == [BUY]


async def test_a_small_animation_does_not_ask(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    scene.image = screen(dot=0)
    await _asked(loop, run_id)
    scene.peeks = [screen(dot=2), screen(dot=0), screen(dot=1)]

    await _yes_then_step(loop, run_id)

    assert executor.executed == [BUY] and scene.peeks == []


@pytest.mark.parametrize("answer", [None, OSError("no screen"), TimeoutError], ids=["none", "fails", "late"])
async def test_no_extra_look_asks_again(monkeypatch, tmp_path, answer) -> None:
    loop, executor, _scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)
    if answer is TimeoutError:
        monkeypatch.setattr("operon.agent.loop.PEEK_TIMEOUT_S", 0.01)

        async def peek():
            await asyncio.sleep(0.2)

        loop.executor.peek_frame = peek
    else:
        loop.executor.peek_frame = AsyncMock(side_effect=[answer])

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == [] and "I could not compare the screen." in record.pause_reason


async def test_another_monitor_asks_again(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)

    async def peek():
        return scene.frame().model_copy(update={"monitor_left": 800})

    loop.executor.peek_frame = peek

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == [] and "I could not compare the screen." in record.pause_reason


async def test_without_a_peek_the_steps_own_screenshot_is_compared(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    loop.executor.peek_frame = None
    await _asked(loop, run_id)
    scene.image = screen(total="449.00")
    record = await _yes_then_step(loop, run_id)
    assert executor.executed == [] and record.status is RunStatus.WAITING_FOR_USER

    await _yes_then_step(loop, run_id)  # the new screen, unchanged since

    assert executor.executed == [BUY]


async def test_the_third_change_stops_asking_and_a_resume_takes_a_new_model_turn(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)
    for total in ("50.00", "51.00"):
        scene.image = screen(total=total)
        record = await _yes_then_step(loop, run_id)
        assert "Resume to approve" in record.pause_reason and loop.pending_gate(run_id) == "trust"
    scene.image = screen(total="52.00")

    record = await _yes_then_step(loop, run_id)

    assert record.pause_reason.startswith("The screen keeps changing, so I stopped asking and did not run ")
    assert loop.pending_gate(run_id) is None and record.pending_approval is None
    assert executor.executed == []
    turns = loop.policy_service.calls
    record = await _yes_then_step(loop, run_id)
    assert loop.policy_service.calls == turns + 1
    assert executor.executed == [] and record.status is RunStatus.WAITING_FOR_USER  # asked as new, never run


async def test_a_no_after_a_repeat_question_drops_the_older_yes(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(control, "queue_decision", lambda *a, **k: None)
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)
    scene.image = screen(total="449.00")
    await _yes_then_step(loop, run_id)

    await loop.resume_run(run_id, approve_gated_action=False)
    record = await _go(loop, run_id)

    assert executor.executed == [] and record.status is RunStatus.WAITING_FOR_USER
    assert record.pause_reason.startswith("High-risk action needs approval")


async def test_a_no_drops_an_approval_not_yet_used(monkeypatch, tmp_path) -> None:
    loop, executor, _scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)
    await loop.resume_run(run_id)
    await loop.pause_run(run_id)

    await loop.resume_run(run_id, approve_gated_action=False)
    record = await _go(loop, run_id)

    assert executor.executed == [] and record.status is RunStatus.WAITING_FOR_USER


async def test_a_restart_keeps_the_screen_that_was_shown(monkeypatch, tmp_path) -> None:
    loop, _executor, scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)
    again, executor = build_loop(monkeypatch, tmp_path / "runs", [BUY])
    scene.attach(again)
    scene.image = screen(total="449.00")

    record = await _yes_then_step(again, run_id)

    assert executor.executed == [] and "Something on the screen changed." in record.pause_reason
    record = await _yes_then_step(again, run_id)
    assert executor.executed == [BUY]


async def test_a_deny_stays_a_deny_when_asked_again(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path, gate=TrustGate(enabled=True, deny=("purchase",)))
    await _asked(loop, run_id)
    scene.image = screen(total="449.00")

    await _yes_then_step(loop, run_id)

    assert loop.pending_gate_verdict(run_id) == "deny" and executor.executed == []
    await _yes_then_step(loop, run_id)
    assert executor.executed == [BUY]


async def test_gates_approved_before_a_repeat_question_stay_approved(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    monkeypatch.setattr(control, "get_confidence_threshold", lambda: 0.95)
    await _asked(loop, run_id)
    assert loop.pending_gate(run_id) == "confidence"
    await _yes_then_step(loop, run_id)
    assert loop.pending_gate(run_id) == "trust"
    scene.image = screen(total="449.00")
    await _yes_then_step(loop, run_id)
    assert loop.pending_gate(run_id) == "trust" and executor.executed == []

    await _yes_then_step(loop, run_id)

    assert executor.executed == [BUY]


async def test_the_new_picture_is_the_one_in_the_step_log(monkeypatch, tmp_path) -> None:
    loop, _executor, scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)
    scene.image = screen(total="449.00")
    record = await _yes_then_step(loop, run_id)
    await bg_writer.flush()

    rows = [json.loads(line) for line in Path(loop.run_store.run_log_path(run_id)).read_text().splitlines()]
    shown = Path([row for row in rows if "before_artifact_path" in row][-1]["before_artifact_path"])

    assert shown.name == "approval_screen.png" and shown.read_bytes() == png(scene.image)
    assert record.pending_approval.screen.picture == str(shown)


async def test_a_stop_during_the_look_runs_nothing(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)

    async def peek():
        await loop.run_store.set_status(run_id, RunStatus.CANCELLED)
        return scene.frame()

    loop.executor.peek_frame = peek

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == [] and record.status is RunStatus.CANCELLED


async def test_state_json_holds_no_address_and_no_typed_secret(monkeypatch, tmp_path) -> None:
    from operon.core import vault

    value = "zq7" + "Xk9pw" + "Lm2"
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", value)
    typed = BUY.model_copy(update={"text": f"purchase now {value}"})
    loop, _executor, scene, run_id = _build(monkeypatch, tmp_path, actions=[typed])
    await _asked(loop, run_id)
    scene.image = screen(total="449.00")
    await _yes_then_step(loop, run_id)
    await bg_writer.flush()

    saved = (tmp_path / "runs" / run_id / "state.json").read_text(encoding="utf-8")

    assert '"screen"' in saved and "sEcReT-t0ken" not in saved and "shop.test/pay" not in saved
    assert value not in saved


@pytest.mark.parametrize("changes", [True, False], ids=["changed", "still"])
async def test_the_models_own_confirmation_is_tied_to_the_screen(monkeypatch, tmp_path, changes) -> None:
    click = {"name": "click_at", "args": {"x": 500, "y": 500, "safety_decision": {"decision": "require_confirmation"}}}
    backend, client = _recording([_reply(click), _reply(_click())])
    loop, _, executor = _loop(tmp_path, backend)
    scene = Scene(tmp_path / "shots")
    loop.capture_service = SimpleNamespace(capture=AsyncMock(side_effect=lambda _record: scene.frame()))
    run_id = await _start(loop)
    record = await _step(loop, run_id)
    assert record.status is RunStatus.WAITING_FOR_USER and record.pending_approval.screen is not None
    if changes:
        scene.image = screen(total="449.00")

    await loop.resume_run(run_id)
    record = await _step(loop, run_id)

    if changes:
        assert _ran(executor) == [] and record.pause_reason.startswith("The page changed since you said yes")
        assert backend.has_held_actions(run_id) and loop.pending_gate(run_id) == "trust"
        await loop.resume_run(run_id)
        await _step(loop, run_id)
    assert [action.action_type.value for action in _ran(executor)] == ["click"] and client.turns == 1


@pytest.mark.parametrize("changes", [True, False], ids=["changed", "still"])
async def test_a_confirmation_whose_held_calls_are_not_named_is_tied_to_the_screen(
    monkeypatch, tmp_path, changes
) -> None:
    """A backend that holds the calls but names none (GPT's safety check): the next action is the held one."""
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="OpenAI safety check: confirm?")
    click = AgentAction(action_type=ActionType.CLICK, x=610, y=420)
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path, actions=[ask, click], gate=TrustGate(enabled=False))
    loop.perception_service.has_held_actions = lambda _run_id: loop.policy_service.calls == 1
    await _asked(loop, run_id)
    if changes:
        scene.image = screen(total="449.00")

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == ([] if changes else [click])
    assert (record.status is RunStatus.WAITING_FOR_USER) is changes


async def test_a_takeover_drops_the_yes(monkeypatch, tmp_path) -> None:
    loop, _executor, _scene, run_id = _build(monkeypatch, tmp_path)
    await _asked(loop, run_id)
    await loop.resume_run(run_id)

    await loop.take_over(run_id)

    scratch = loop._peek(run_id)
    assert scratch.approved_screen is None and scratch.approved_gate_action is None


class DialogExecutor:
    """Its click raises a confirm dialog unless armed for it; every action leaves an after screenshot."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene
        self.executed: list[AgentAction] = []
        self.armed: tuple[str, str] | None = None
        self.accepted = 0
        self.pending: tuple[str, str, None] | None = None

    def attach(self, executor) -> "DialogExecutor":
        """Onto the loop's own executor, which its adapter already holds."""
        for name in (
            "execute", "set_dialog_policy", "arm_accept_next_dialog", "disarm_accept_next_dialog", "pop_pending_dialog"
        ):
            setattr(executor, name, getattr(self, name))
        return self

    async def execute(self, action: AgentAction) -> ExecutedAction:
        self.executed.append(action)
        if action.action_type is ActionType.CLICK:
            if self.armed == ("confirm", "Delete?"):
                self.armed, self.accepted = None, self.accepted + 1
            else:
                self.pending = ("confirm", "Delete?", None)
        return ExecutedAction(action=action, success=True, detail="ok", artifact_path=self.scene.frame().artifact_path)

    def set_dialog_policy(self, run_id: str, *, accept: bool) -> None:
        pass

    def arm_accept_next_dialog(self, run_id: str, kind: str, message: str) -> None:
        self.armed = (kind, message)

    def disarm_accept_next_dialog(self, run_id: str) -> None:
        self.armed = None

    def pop_pending_dialog(self, run_id: str):
        pending, self.pending = self.pending, None
        return pending


async def _dialog_run(monkeypatch, tmp_path, held: bool):
    """A run paused on the dialog its click raised: the backend holds the call (Gemini), or the model repeats it."""
    click = AgentAction(action_type=ActionType.CLICK, x=610, y=420)
    if held:
        backend, _ = _recording([_reply(_click())])  # one model turn: the yes replays the held call
        loop, _, _ = _loop(tmp_path, backend)
        loop._trust_gate = TrustGate(enabled=True)
        scene = Scene(tmp_path / "shots")
        loop.capture_service = SimpleNamespace(capture=AsyncMock(side_effect=lambda _record: scene.frame()))
        run_id = await _start(loop)
    else:
        loop, _, scene, run_id = _build(monkeypatch, tmp_path, actions=[click])
    executor = DialogExecutor(scene).attach(loop.executor)
    record = await _asked(loop, run_id)
    assert record.pause_reason.startswith('The page asked: "Delete?"') and len(executor.executed) == 1
    return loop, executor, scene, run_id


@pytest.mark.parametrize("held", [True, False], ids=["replayed", "repeated-by-the-model"])
async def test_a_yes_to_a_dialog_on_a_still_screen_runs_once(monkeypatch, tmp_path, held) -> None:
    loop, executor, _scene, run_id = await _dialog_run(monkeypatch, tmp_path, held)

    record = await _yes_then_step(loop, run_id)

    assert record.status is RunStatus.RUNNING
    assert len(executor.executed) == 2 and executor.accepted == 1


@pytest.mark.parametrize("held", [True, False], ids=["replayed", "repeated-by-the-model"])
async def test_a_changed_total_after_a_dialog_yes_asks_again(monkeypatch, tmp_path, held) -> None:
    loop, executor, scene, run_id = await _dialog_run(monkeypatch, tmp_path, held)
    scene.image = screen(total="449.00")

    record = await _yes_then_step(loop, run_id)

    assert record.status is RunStatus.WAITING_FOR_USER and len(executor.executed) == 1 and executor.armed is None
    assert record.pause_reason.startswith("The page changed since you said yes")
    assert record.pause_reason.endswith("A yes also accepts the page's dialog.")

    record = await _yes_then_step(loop, run_id)

    assert len(executor.executed) == 2 and executor.accepted == 1


@pytest.mark.parametrize("held", [True, False], ids=["replayed", "repeated-by-the-model"])
async def test_a_no_after_the_repeat_question_arms_nothing(monkeypatch, tmp_path, held) -> None:
    monkeypatch.setattr(control, "queue_decision", lambda *a, **k: None)
    loop, executor, scene, run_id = await _dialog_run(monkeypatch, tmp_path, held)
    scene.image = screen(total="449.00")
    await _yes_then_step(loop, run_id)

    await loop.resume_run(run_id, approve_gated_action=False)

    scratch = loop._peek(run_id)
    assert scratch.dialog_approved is None and scratch.approved_screen is None and executor.armed is None
    assert len(executor.executed) == 1


async def test_the_last_repeat_after_a_dialog_yes_drops_the_dialog_approval(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = await _dialog_run(monkeypatch, tmp_path, held=True)
    for total in ("50.00", "51.00", "52.00"):
        scene.image = screen(total=total)
        record = await _yes_then_step(loop, run_id)

    assert record.pause_reason.startswith("The screen keeps changing")
    assert loop._peek(run_id).dialog_approved is None and len(executor.executed) == 1


async def test_a_dialog_yes_survives_a_restart_with_its_screen(monkeypatch, tmp_path) -> None:
    loop, _executor, scene, run_id = await _dialog_run(monkeypatch, tmp_path, held=False)
    again, _ = build_loop(monkeypatch, tmp_path / "runs", [AgentAction(action_type=ActionType.CLICK, x=610, y=420)])
    scene.attach(again)
    executor = DialogExecutor(scene).attach(again.executor)
    scene.image = screen(total="449.00")

    record = await _yes_then_step(again, run_id)

    assert executor.executed == [] and record.pause_reason.startswith("The page changed since you said yes")


@pytest.mark.parametrize(
    "before, after",
    [
        (screen(label="Book 10:30", button="#eeeeee"), screen(label="Book 14:30", button="#eeeeee")),
        (screen(label="Book 10:30", button="#eeeeee"), screen(label="Book 10:45", button="#eeeeee")),
        (screen(clock="10:30"), screen(clock="14:30")),
        (screen(clock="10:30"), screen(clock="10:45")),
    ],
    ids=["at-the-button-hours", "at-the-button-minutes", "elsewhere-hours", "elsewhere-minutes"],
)
async def test_a_booked_time_that_changed_asks_again(monkeypatch, tmp_path, before, after) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    scene.image = before
    await _asked(loop, run_id)
    scene.image = after

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == [] and "Something on the screen changed." in record.pause_reason


async def test_an_amount_still_counting_up_asks_again(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    scene.image = screen(total="149.00")
    await _asked(loop, run_id)
    scene.image = screen(total="187.20")
    scene.peeks = [screen(total=t) for t in ("187.20", "301.55", "449.00")]

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == [] and "Something on the screen changed." in record.pause_reason


async def test_a_clock_moved_on_by_a_long_wait_does_not_ask(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    scene.image = screen(clock="10:41")
    await _asked(loop, run_id)
    loop._peek(run_id).shown_screen[1].at -= 12 * 60
    scene.image = screen(clock="10:53")

    await _yes_then_step(loop, run_id)

    assert executor.executed == [BUY]


async def test_a_clock_that_jumped_asks_again(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    scene.image = screen(clock="10:41")
    await _asked(loop, run_id)
    scene.image = screen(clock="10:53")

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == [] and "Something on the screen changed." in record.pause_reason


async def test_an_arc_spinner_does_not_ask(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    scene.image = screen(spinner=0)
    await _asked(loop, run_id)
    scene.image = screen(spinner=90)
    scene.peeks = [screen(spinner=start) for start in (90, 190, 290)]

    await _yes_then_step(loop, run_id)

    assert executor.executed == [BUY] and scene.peeks == []


async def test_a_question_saved_with_no_screen_asks_once_more(monkeypatch, tmp_path) -> None:
    """A run paused by a version that kept no screen: its yes cannot be compared."""
    loop, _executor, scene, run_id = _build(monkeypatch, tmp_path)
    record = await _asked(loop, run_id)
    record.pending_approval.screen = record.pending_approval.screen_fingerprint = None
    await loop.run_store.save_state(record)
    again, executor = build_loop(monkeypatch, tmp_path / "runs", [BUY])
    scene.attach(again)

    record = await _yes_then_step(again, run_id)

    assert executor.executed == [] and "I could not compare the screen." in record.pause_reason
    assert record.pending_approval.screen.asks == 1

    await _yes_then_step(again, run_id)

    assert executor.executed == [BUY]


@pytest.mark.parametrize("known", ["when-asked", "after-the-yes"])
@pytest.mark.parametrize("what", ["url", "window"])
async def test_what_is_known_on_one_side_only_asks_again(monkeypatch, tmp_path, what, known) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    value = getattr(scene, what)
    if known == "after-the-yes":
        setattr(scene, what, None)
    await _asked(loop, run_id)
    setattr(scene, what, value if known == "after-the-yes" else None)

    record = await _yes_then_step(loop, run_id)

    assert executor.executed == [] and "I could not compare the screen." in record.pause_reason


async def test_an_executor_with_no_address_and_no_window_is_fine(monkeypatch, tmp_path) -> None:
    loop, executor, scene, run_id = _build(monkeypatch, tmp_path)
    scene.url = scene.window = None
    await _asked(loop, run_id)

    await _yes_then_step(loop, run_id)

    assert executor.executed == [BUY]
