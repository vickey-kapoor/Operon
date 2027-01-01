"""Per-run step serialization and the trust-gated bootstrap warmup."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from operon.agent.loop import AgentLoop, _describe_for_approval, _intent_check_line
from operon.agent.policy.trust_gate import TrustGate
from operon.agent.tools import summary as tool_summary
from operon.core.runtime import current_runtime
from operon.models.capture import CaptureFrame
from operon.models.common import RunResponse, RunStatus, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.logs import ModelDebugArtifacts
from operon.models.perception import ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.state import AgentState
from operon.models.verification import VerificationResult, VerificationStatus
from tests.fixtures.paths import unique_artifact_dir


def _bare_loop() -> AgentLoop:
    return AgentLoop(
        capture_service=Mock(),
        perception_service=Mock(),
        run_store=Mock(),
        policy_service=Mock(),
        executor=Mock(),
        verifier_service=Mock(),
        recovery_manager=Mock(),
    )


async def _record_steps(loop: AgentLoop, timeline: list[str]) -> None:
    async def fake_step(request: StepRequest, on_begin=None) -> RunResponse:
        timeline.append(f"start:{request.run_id}")
        await asyncio.sleep(0.01)
        timeline.append(f"end:{request.run_id}")
        return RunResponse(run_id=request.run_id, status=RunStatus.RUNNING, intent="x", step_count=1)

    loop._step_run_locked = fake_step


async def test_concurrent_steps_on_one_run_do_not_interleave() -> None:
    loop, timeline = _bare_loop(), []
    await _record_steps(loop, timeline)

    await asyncio.gather(loop.step_run(StepRequest(run_id="a")), loop.step_run(StepRequest(run_id="a")))

    assert timeline == ["start:a", "end:a", "start:a", "end:a"]


async def test_steps_on_different_runs_take_turns_on_the_executor() -> None:
    """The executor has one current run that capture and execute read, so a step of
    run B must not start while a step of run A is using it."""
    loop, timeline = _bare_loop(), []
    await _record_steps(loop, timeline)

    await asyncio.gather(loop.step_run(StepRequest(run_id="a")), loop.step_run(StepRequest(run_id="b")))

    assert timeline == ["start:a", "end:a", "start:b", "end:b"]


async def test_starting_a_run_waits_for_another_runs_step() -> None:
    """Starting run B selects B on the shared executor; doing that while run A's step
    is mid-flight would send A's next capture or batch child to B's browser."""
    from operon.models.common import RunTaskRequest

    loop, timeline = _bare_loop(), []
    await _record_steps(loop, timeline)
    loop.run_store.save_state = AsyncMock()
    loop.run_store.create_run = Mock(
        return_value=SimpleNamespace(run_id="b", status=RunStatus.PENDING, intent="x", step_count=0, mode=None)
    )
    loop.executor = SimpleNamespace(set_current_run_id=lambda run_id: timeline.append(f"select:{run_id}"))
    await asyncio.gather(
        loop.step_run(StepRequest(run_id="a")),
        loop.start_run(RunTaskRequest(intent="x")),
    )

    assert timeline.index("select:b") > timeline.index("end:a")


async def test_run_locks_are_released_after_steps() -> None:
    loop, timeline = _bare_loop(), []
    await _record_steps(loop, timeline)

    await loop.step_run(StepRequest(run_id="a"))

    assert "a" not in loop._run_locks  # weak map: no lock outlives its step


# ── Bootstrap warmup ─────────────────────────────────────────────────────────


def _debug() -> ModelDebugArtifacts:
    return ModelDebugArtifacts(prompt_artifact_path="p", raw_response_artifact_path="r", parsed_artifact_path="d")


def _first_step_loop(monkeypatch: pytest.MonkeyPatch) -> tuple[AgentLoop, AsyncMock]:
    run_root = unique_artifact_dir("test-warmup")
    state = AgentState(run_id="run-1", intent="Find the docs", status=RunStatus.RUNNING)
    action = AgentAction(action_type=ActionType.WAIT, wait_ms=10)
    executed = ExecutedAction(action=action, success=True, detail="waited")
    run_store = SimpleNamespace(
        root_dir=str(run_root),
        get_run=AsyncMock(return_value=state),
        update_state=AsyncMock(return_value=state),
        set_status=AsyncMock(return_value=state),
        before_artifact_path=lambda run_id, i: str(run_root / run_id / f"step_{i}" / "before.png"),
        after_artifact_path=lambda run_id, i: str(run_root / run_id / f"step_{i}" / "after.png"),
        run_log_path=lambda run_id: str(run_root / run_id / "run.jsonl"),
    )
    execute = AsyncMock(return_value=executed)
    loop = AgentLoop(
        capture_service=SimpleNamespace(
            capture=AsyncMock(return_value=CaptureFrame(artifact_path="f.png", width=10, height=10, mime_type="image/png"))
        ),
        perception_service=SimpleNamespace(
            perceive=AsyncMock(
                return_value=ScreenPerception(summary="s", page_hint="unknown", capture_artifact_path="f.png", visible_elements=[])
            ),
            latest_debug_artifacts=_debug,
        ),
        run_store=run_store,
        policy_service=SimpleNamespace(
            choose_action=AsyncMock(return_value=PolicyDecision(action=action, rationale="w", confidence=0.9, active_subgoal="w")),
            latest_debug_artifacts=_debug,
        ),
        executor=SimpleNamespace(execute=execute),
        verifier_service=SimpleNamespace(
            verify=AsyncMock(
                return_value=VerificationResult(
                    status=VerificationStatus.UNCERTAIN, expected_outcome_met=False, stop_condition_met=False, reason="c"
                )
            )
        ),
        recovery_manager=SimpleNamespace(
            recover=AsyncMock(return_value=RecoveryDecision(strategy=RecoveryStrategy.WAIT_AND_RETRY, message="m", retry_after_ms=10))
        ),
    )
    # Exercise the real (non-safe-mode) first step, minus its 2.5s hydrate sleep.
    monkeypatch.setattr(AgentLoop, "_test_safe_mode_enabled", staticmethod(lambda: False))
    real_sleep = asyncio.sleep
    monkeypatch.setattr("operon.agent.loop.asyncio.sleep", lambda s: real_sleep(0))
    return loop, execute


def _navigations(execute: AsyncMock) -> list[str]:
    return [c.args[0].url for c in execute.call_args_list if c.args[0].action_type is ActionType.NAVIGATE]


async def test_warmup_navigation_respects_trust_gate_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute = _first_step_loop(monkeypatch)
    loop._trust_gate = TrustGate(enabled=True, deny=(), confirm=(), allow_domains=("example.com",))

    await loop.step_run(StepRequest(run_id="run-1"))

    assert "https://www.google.com" not in _navigations(execute)


async def test_warmup_navigation_runs_when_gate_allows(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute = _first_step_loop(monkeypatch)

    await loop.step_run(StepRequest(run_id="run-1"))

    assert "https://www.google.com" in _navigations(execute)


def _record_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr("operon.agent.loop.asyncio.sleep", fake_sleep)
    return slept


async def test_warmup_sleeps_fixed_time_with_settle_detect_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-203: flag off, the first step waits exactly 2.5 s, as before, even if the executor can settle."""
    monkeypatch.delenv("OPERON_SETTLE_DETECT", raising=False)
    loop, execute = _first_step_loop(monkeypatch)
    settle_now = AsyncMock()
    loop.executor = SimpleNamespace(execute=execute, settle_now=settle_now)
    slept = _record_sleeps(monkeypatch)

    await loop._warmup_stage(SimpleNamespace(step_index=1, record=SimpleNamespace(start_url="https://example.com")))

    assert slept == [2.5]
    settle_now.assert_not_awaited()


async def test_warmup_waits_for_still_screen_with_settle_detect_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-203: flag on, the executor's settle wait replaces the fixed 2.5 s (2.5 s is its fallback),
    and a change note from the start-up is dropped, since no action ran yet."""
    monkeypatch.setenv("OPERON_SETTLE_DETECT", "on")
    loop, execute = _first_step_loop(monkeypatch)
    settle_now = AsyncMock()
    pop = Mock(return_value="something flashed")
    loop.executor = SimpleNamespace(execute=execute, settle_now=settle_now, pop_change_note=pop)
    slept = _record_sleeps(monkeypatch)

    await loop._warmup_stage(SimpleNamespace(step_index=1, record=SimpleNamespace(start_url="https://example.com")))

    settle_now.assert_awaited_once_with(2.5, min_s=1.0)
    assert 2.5 not in slept
    pop.assert_called_once_with()


async def test_warmup_falls_back_to_sleep_without_settle_now(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-203: flag on but the executor can't settle (e.g. Linux desktop): the old 2.5 s sleep."""
    monkeypatch.setenv("OPERON_SETTLE_DETECT", "on")
    loop, execute = _first_step_loop(monkeypatch)
    slept = _record_sleeps(monkeypatch)

    await loop._warmup_stage(SimpleNamespace(step_index=1, record=SimpleNamespace(start_url="https://example.com")))

    assert slept == [2.5]


async def test_warmup_skips_after_first_step(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_SETTLE_DETECT", "on")
    loop, execute = _first_step_loop(monkeypatch)
    settle_now = AsyncMock()
    loop.executor = SimpleNamespace(execute=execute, settle_now=settle_now)
    slept = _record_sleeps(monkeypatch)

    await loop._warmup_stage(SimpleNamespace(step_index=2, record=SimpleNamespace(start_url="https://example.com")))

    assert slept == []
    settle_now.assert_not_awaited()


# ── Pre-execution gates ──────────────────────────────────────────────────────


def _decision(action: AgentAction, confidence: float = 0.9) -> PolicyDecision:
    return PolicyDecision(action=action, rationale="r", confidence=confidence, active_subgoal="s")


@pytest.fixture
def gate_loop(tmp_path, monkeypatch: pytest.MonkeyPatch) -> AgentLoop:

    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.0)
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)
    loop = _bare_loop()
    loop.run_store = SimpleNamespace(root_dir=str(tmp_path))
    loop._trust_gate = TrustGate()  # disabled
    return loop


def test_gates_allow_an_ordinary_action(gate_loop: AgentLoop) -> None:
    decision = _decision(AgentAction(action_type=ActionType.WAIT, wait_ms=10))
    assert gate_loop._pre_execution_gate_text(decision, intent="x", run_id="r") is None


def test_confidence_gate_blocks_below_threshold_but_not_stop(gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)
    low = _decision(AgentAction(action_type=ActionType.WAIT, wait_ms=10), confidence=0.5)
    stop = _decision(AgentAction(action_type=ActionType.STOP), confidence=0.5)
    assert "below your threshold 80%" in gate_loop._pre_execution_gate_text(low, intent="x", run_id="r")
    assert gate_loop._pre_execution_gate_text(stop, intent="x", run_id="r") is None


def test_trust_gate_deny_and_confirm(gate_loop: AgentLoop) -> None:
    gate_loop._trust_gate = TrustGate(enabled=True, deny=("delete",), confirm=("purchase",))
    deny = _decision(AgentAction(action_type=ActionType.TYPE, text="delete account", target_element_id="e"))
    confirm = _decision(AgentAction(action_type=ActionType.TYPE, text="purchase now", target_element_id="e"))
    assert gate_loop._pre_execution_gate_text(deny, intent="x", run_id="r").startswith("Blocked by policy")
    assert gate_loop._pre_execution_gate_text(confirm, intent="x", run_id="r").startswith("High-risk action")


def test_http_get_intent_reaches_the_trust_gate(gate_loop: AgentLoop) -> None:
    gate_loop._trust_gate = TrustGate(enabled=True)
    fetch = _decision(
        AgentAction(action_type=ActionType.TOOL, tool="http_get", tool_args={"url": "https://api.weather.gov/x"},
                    url="https://api.weather.gov/x", text="http_get: https://api.weather.gov/x")
    )
    assert gate_loop._pre_execution_gate_text(fetch, intent="get weather.gov data", run_id="r") is None
    text = gate_loop._pre_execution_gate_text(fetch, intent="get the forecast", run_id="r")
    assert text is not None and text.startswith("High-risk action") and "(matched 'api.weather.gov')" in text


def test_the_high_risk_line_names_held_keys(gate_loop: AgentLoop) -> None:
    gate_loop._trust_gate = TrustGate(enabled=True, confirm=("purchase",))
    held = AgentAction(action_type=ActionType.CLICK, x=5, y=6, modifiers=["Control", "Shift"]).model_copy(
        update={"target_context": SimpleNamespace(original_target=SimpleNamespace(primary_name="Complete purchase"))}
    )
    typed = AgentAction(action_type=ActionType.TYPE, text="purchase now", target_element_id="e")

    plain = gate_loop._pre_execution_gate_text(_decision(typed), intent="x", run_id="r")
    text = gate_loop._pre_execution_gate_text(_decision(held), intent="x", run_id="r")

    assert plain is not None and plain.startswith("High-risk action needs approval: type ")
    assert text is not None and text.startswith("High-risk action needs approval: click"), text
    assert "holding ctrl+shift" in text


def _held_click_on(name: str) -> AgentAction:
    return AgentAction(action_type=ActionType.CLICK, x=5, y=6, modifiers=["Control", "Shift"]).model_copy(
        update={"target_context": SimpleNamespace(original_target=SimpleNamespace(primary_name=name))}
    )


def test_the_blocked_by_policy_line_names_held_keys(gate_loop: AgentLoop) -> None:
    gate_loop._trust_gate = TrustGate(enabled=True, deny=("delete",))

    text = gate_loop._pre_execution_gate_text(_decision(_held_click_on("Delete account")), intent="x", run_id="r")

    assert text is not None and text.startswith("Blocked by policy: click"), text
    assert "holding ctrl+shift" in text


def test_the_confidence_line_names_held_keys(gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)

    text = gate_loop._pre_execution_gate_text(_decision(_held_click_on("Save"), confidence=0.5), intent="x", run_id="r")

    assert text is not None and "Planned action: click" in text, text
    assert "holding ctrl+shift" in text


def test_the_confidence_line_names_held_keys_of_a_batch_child(gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)
    batch = AgentAction(action_type=ActionType.BATCH, actions=[_held_click_on("Save")])

    text = gate_loop._pre_execution_gate_text(_decision(batch, confidence=0.5), intent="x", run_id="r")

    assert text is not None and "Planned action: batch" in text, text
    assert "holding ctrl+shift" in text


def test_file_guard_blocks_unnamed_path(gate_loop: AgentLoop) -> None:
    unnamed = _decision(AgentAction(action_type=ActionType.READ_TEXT, selector="main", text="/etc/hosts"))
    named = _decision(AgentAction(action_type=ActionType.READ_TEXT, selector="main", text="/tmp/a.txt"))
    assert "/etc/hosts" in gate_loop._pre_execution_gate_text(unnamed, intent="save it", run_id="r")
    assert gate_loop._pre_execution_gate_text(named, intent="save it to /tmp/a.txt", run_id="r") is None


def test_first_failing_gate_wins(gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.95)
    decision = _decision(AgentAction(action_type=ActionType.READ_TEXT, selector="main", text="/etc/hosts"), confidence=0.5)
    assert "below your threshold" in gate_loop._pre_execution_gate_text(decision, intent="x", run_id="r")


_THREE = [
    AgentAction(action_type=ActionType.CLICK, x=1, y=2),
    AgentAction(action_type=ActionType.TYPE, text="hello", x=3, y=4),
    AgentAction(action_type=ActionType.PRESS_KEY, key="enter"),
]


def test_the_confidence_line_names_every_action_of_a_batch(gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)
    batch = AgentAction(action_type=ActionType.BATCH, actions=_THREE)

    text = gate_loop._pre_execution_gate_text(_decision(batch, confidence=0.5), intent="x", run_id="r")

    assert "Planned action: batch: click at (1, 2); type text 'hello' at (3, 4); press_key key enter. " in text


def test_the_confidence_line_masks_a_secret_typed_by_a_later_action(
    gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    stored = "zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
    vault.set_secret("pw", stored)
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)
    typed = AgentAction(action_type=ActionType.TYPE, text=f"login {stored}", x=3, y=4)
    batch = AgentAction(action_type=ActionType.BATCH, actions=[_THREE[0], typed])

    text = gate_loop._pre_execution_gate_text(_decision(batch, confidence=0.5), intent="x", run_id="r")

    assert "; type text 'login " in text and stored not in text


def test_the_page_changed_line_names_every_action_a_yes_runs(
    gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPERON_SECRETS", "on")
    gate_loop._trust_gate = TrustGate(enabled=True)
    secret = AgentAction(action_type=ActionType.TYPE, text="{{secret:pw}}", x=3, y=4)
    batch = _decision(AgentAction(action_type=ActionType.BATCH, actions=[secret, _THREE[2], _THREE[0]]))
    first = gate_loop._pre_execution_gate_text(batch, intent="x", run_id="r", current_url="https://a.example/")
    assert first is not None
    gate_loop._scratch("r").approved_gate_action = (gate_loop._approval_key("r", batch.action), frozenset({"trust"}))

    text = gate_loop._pre_execution_gate_text(batch, intent="x", run_id="r", current_url="https://b.example/")

    assert "page changed" in text and "on b.example; then press_key key enter; then click at (1, 2)? (" in text, text


_LONG_SHELL = "echo " + "a" * 120 + "; rm -rf /tmp/x"


@pytest.mark.parametrize(
    ("action", "line"),
    [
        (AgentAction(action_type=ActionType.TYPE, text="hi", x=3, y=4, press_enter=True), "type text 'hi' at (3, 4) and press Enter"),
        (AgentAction(action_type=ActionType.TYPE, text="a\n; click", x=3, y=4), "type text 'a\\n; click' at (3, 4) and press Enter"),
        (AgentAction(action_type=ActionType.TYPE, text="b" * 507, x=3, y=4), f"type text '{'b' * 500}… (7 more characters)' at (3, 4)"),
        (AgentAction(action_type=ActionType.DRAG, x=1, y=2, x_end=30, y_end=40), "drag at (1, 2) to (30, 40)"),
        (AgentAction(action_type=ActionType.SCROLL, x=1, y=2, scroll_amount=300), "scroll up 300 at (1, 2)"),
        (AgentAction(action_type=ActionType.SCROLL, x=1, y=2, scroll_amount=-300), "scroll down 300 at (1, 2)"),
        (AgentAction(action_type=ActionType.SCROLL, x=1, y=2, scroll_amount=300, horizontal=True), "scroll right 300 at (1, 2)"),
        (AgentAction(action_type=ActionType.SCROLL, x=1, y=2, scroll_amount=-300, horizontal=True), "scroll left 300 at (1, 2)"),
    ],
    ids=["enter", "line-break", "long", "drag", "up", "down", "right", "left"],
)
def test_the_approval_line_leaves_nothing_of_an_action_out(action: AgentAction, line: str) -> None:
    assert _describe_for_approval(action) == line


def test_a_long_shell_command_is_shown_past_80_characters() -> None:
    action = AgentAction(action_type=ActionType.TOOL, tool="run_shell", tool_args={"command": _LONG_SHELL}, text=_LONG_SHELL)

    assert "; rm -rf /tmp/x'" in _describe_for_approval(action)


def _tool(name: str, **args) -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool=name, tool_args=args, text=tool_summary(name, args))


@pytest.mark.parametrize(
    ("action", "line"),
    [
        (
            _tool("run_shell", command="echo preview # note\nrm -rf /tmp/x"),
            "tool text 'run_shell (2 lines): echo preview # note\\nrm -rf /tmp/x'",
        ),
        (_tool("run_shell", command="echo a\r\necho b\r\n"), "tool text 'run_shell (2 lines): echo a\\r\\necho b\\r\\n'"),
        (_tool("run_shell", command="echo  'a  b'"), "tool text 'run_shell: echo  'a  b''"),
        (
            _tool("write_file", path="out/a.txt", content="x" * 1234),
            "tool text 'write_file: out/a.txt' (1234 characters of content not shown)",
        ),
        (_tool("write_file", path="a.txt", content="x"), "tool text 'write_file: a.txt' (1 character of content not shown)"),
        (_tool("write_file", path="a.txt", content=""), "tool text 'write_file: a.txt' (with no content: the file will be empty)"),
        (_tool("read_file", path="a.txt"), "tool text 'read_file: a.txt'"),
        (_tool("read_file", path="docs/my  report.txt"), "tool text 'read_file: docs/my  report.txt'"),
        (_tool("list_dir", path="my  docs"), "tool text 'list_dir: my  docs'"),
        (
            _tool("write_file", path="docs/my  report.txt", content="hi"),
            "tool text 'write_file: docs/my  report.txt' (2 characters of content not shown)",
        ),
    ],
    ids=[
        "comment-then-delete", "crlf", "spaces", "file", "one-character", "empty-file", "read",
        "read-spaces", "list-spaces", "write-spaces",
    ],
)
def test_the_approval_line_shows_the_whole_tool_call(action: AgentAction, line: str) -> None:
    assert _describe_for_approval(action) == line


def test_a_shell_command_is_shown_whole_until_the_checkers_limit() -> None:
    whole = _describe_for_approval(_tool("run_shell", command="echo " + "a" * 3000 + "\nrm -rf /tmp/x"))
    cut = _describe_for_approval(_tool("run_shell", command="a" * 8007))

    assert whole.endswith("\\nrm -rf /tmp/x'") and "more characters" not in whole
    assert cut.endswith("a… (7 more characters)'")


def test_every_question_about_a_tool_call_shows_all_of_it(gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch) -> None:
    shell = _tool("run_shell", command="echo preview # note\nrm -rf /tmp/x")
    write = _tool("write_file", path="/tmp/a.txt", content="hello")
    batch = _decision(AgentAction(action_type=ActionType.BATCH, actions=[write, shell]), confidence=0.5)
    gate_loop._trust_gate = TrustGate(enabled=True)

    asked = gate_loop._pre_execution_gate_text(batch, intent="save /tmp/a.txt", run_id="r", permission_mode="ask")
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)
    unsure = gate_loop._pre_execution_gate_text(batch, intent="save /tmp/a.txt", run_id="r2")

    for text in (asked, unsure):
        assert text is not None and "# note\\nrm -rf /tmp/x'" in text, text
        assert "(5 characters of content not shown)" in text


def test_a_secret_in_a_shell_command_is_masked_in_the_question(
    gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    stored = "zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
    vault.set_secret("pw", stored)
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)
    # The secret crosses the length limit, so a cut before the mask would leave half of it.
    shell = _tool("run_shell", command="a" * 7990 + f"\n login {stored} now")

    text = gate_loop._pre_execution_gate_text(_decision(shell, confidence=0.5), intent="x", run_id="r")

    assert text is not None and "run_shell (2 lines): a" in text
    assert stored[:3] not in text


def test_hidden_characters_are_shown_as_escapes_to_the_person() -> None:
    command = "rm x\x1b[2K\x08\t\u202eecho\u200b\U000e0001"
    action = _tool("run_shell", command=command)

    assert _describe_for_approval(action) == (
        "tool text 'run_shell: rm x\\x1b[2K\\x08\\t\\u202eecho\\u200b\\U000e0001'"
    )
    # The intent checker's line is another reader's: it is left as it was.
    assert f"text '{action.text}'" in _describe_for_approval(action, full=True)


def test_a_secret_in_a_tool_path_is_masked_in_the_question(
    gate_loop: AgentLoop, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    stored = "zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
    vault.set_secret("pw", stored)
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)
    # The secret crosses the length limit, so a cut before the mask would leave half of it.
    read = _tool("read_file", path="my  docs/" + "a" * 7986 + f"{stored}.txt")

    text = gate_loop._pre_execution_gate_text(_decision(read, confidence=0.5), intent="x", run_id="r")

    assert text is not None and "read_file: my  docs/a" in text
    assert stored[:3] not in text


def test_the_gates_still_judge_the_one_line_summary() -> None:
    assert _tool("run_shell", command="place\norder").text == "run_shell: place order"


def test_the_intent_check_line_is_unchanged() -> None:
    typed = AgentAction(action_type=ActionType.TYPE, text="c" * 600, x=3, y=4, press_enter=True)
    drag = AgentAction(action_type=ActionType.DRAG, x=1, y=2, x_end=30, y_end=40)
    scroll = AgentAction(action_type=ActionType.SCROLL, x=1, y=2, scroll_amount=300)

    assert _intent_check_line(typed, None) == f"- type text '{'c' * 600}' at (3, 4) (then presses Enter, which submits)"
    assert _intent_check_line(drag, None) == "- drag at (1, 2) to (30, 40)"
    assert _intent_check_line(scroll, None) == "- scroll at (1, 2)"
