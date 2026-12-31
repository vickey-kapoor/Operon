"""KAN-235, KAN-551: click-label reading and risk categories each follow a real-PC default, never on a benchmark run.
Categories ship on; click-label reading ships off."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from operon.agent.loop import AgentLoop
from operon.agent.policy import click_text as click_text_mod
from operon.core import settings as settings_mod
from operon.core.settings import Settings, get_settings, startup_problems
from operon.models.capture import CaptureFrame
from operon.models.policy import ActionType, AgentAction, PolicyDecision

_VARS = ("OPERON_CLICK_TEXT", "OPERON_TRUST_CATEGORIES", "OPERON_BENCHMARK", "OPERON_ENVIRONMENT", "OPERON_TRUST_GATE")


@pytest.fixture
def real_pc_default(monkeypatch: pytest.MonkeyPatch):
    """Force both real-PC defaults to True, with every related variable unset."""
    for name in _VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(settings_mod, "REAL_PC_CLICK_TEXT_DEFAULT", True)
    monkeypatch.setattr(settings_mod, "REAL_PC_TRUST_CATEGORIES_DEFAULT", True)
    monkeypatch.setattr(settings_mod, "_cached", None)  # the cache keys on the environment only
    yield monkeypatch
    monkeypatch.setattr(settings_mod, "_cached", None)


class _Reader:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.calls = 0

    def __call__(self, image: Image.Image) -> list[str]:
        self.calls += 1
        return self.texts


def _loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, texts: list[str]) -> tuple[AgentLoop, _Reader]:
    reader = _Reader(texts)
    monkeypatch.setattr(click_text_mod, "RapidOcrReader", lambda: reader)
    loop = AgentLoop(
        capture_service=Mock(),
        perception_service=Mock(),
        run_store=Mock(root_dir=str(tmp_path)),
        policy_service=Mock(),
        executor=Mock(),
        verifier_service=Mock(),
        recovery_manager=Mock(),
    )
    return loop, reader


def _frame(tmp_path: Path) -> CaptureFrame:
    path = tmp_path / "s.png"
    Image.new("RGB", (1280, 720), "white").save(path)
    return CaptureFrame(artifact_path=str(path), width=1280, height=720)


def _gate(loop: AgentLoop, frame: CaptureFrame, action: AgentAction):
    record = SimpleNamespace(run_id="r")
    state = SimpleNamespace(intent="x", permission_mode=None)
    decision = PolicyDecision(action=action, rationale="click it", confidence=0.9, active_subgoal="s")
    patcher = pytest.MonkeyPatch()
    patcher.setattr(loop, "_coordinate_thrash_detected", lambda state, action: False)
    try:
        return asyncio.run(loop._gate_pause_decision(record, state, decision, frame=frame))
    finally:
        patcher.undo()


def test_the_shipped_default_is_categories_on_and_click_text_off() -> None:
    assert settings_mod.REAL_PC_CLICK_TEXT_DEFAULT is False
    assert settings_mod.REAL_PC_TRUST_CATEGORIES_DEFAULT is True
    parsed = Settings.from_env({})
    assert parsed.click_text is False and parsed.trust_categories is True


@pytest.mark.parametrize(
    "env",
    [{"OPERON_BENCHMARK": "on"}, {"OPERON_ENVIRONMENT": "osworld"}, {"OPERON_ENVIRONMENT": "waa"}],
    ids=["benchmark flag", "osworld", "waa"],
)
def test_the_shipped_default_is_off_on_a_benchmark_run_and_an_explicit_value_wins(env: dict[str, str]) -> None:
    parsed = Settings.from_env(env)
    assert parsed.click_text is False and parsed.trust_categories is False
    assert Settings.from_env({**env, "OPERON_TRUST_CATEGORIES": "on"}).trust_categories is True
    assert Settings.from_env({"OPERON_TRUST_CATEGORIES": "off"}).trust_categories is False


@pytest.mark.parametrize("label", ["Delete", "Send", "Pay"])
def test_a_coordinate_click_on_a_risky_button_pauses_with_the_real_pc_default_on(
    real_pc_default, tmp_path: Path, label: str
) -> None:
    settings = get_settings()
    assert settings.click_text and settings.trust_categories and not settings.is_benchmark_run
    loop, reader = _loop(real_pc_default, tmp_path, [label])
    click = AgentAction(action_type=ActionType.CLICK, x=600, y=355)
    paused = _gate(loop, _frame(tmp_path), click)
    assert reader.calls == 1
    assert paused is not None and paused.action.action_type is ActionType.WAIT_FOR_USER


@pytest.mark.parametrize(
    "env",
    [{"OPERON_BENCHMARK": "on"}, {"OPERON_ENVIRONMENT": "osworld"}],
    ids=["benchmark flag", "osworld environment"],
)
def test_a_benchmark_run_resolves_both_off_and_never_runs_ocr(real_pc_default, tmp_path: Path, env: dict[str, str]) -> None:
    for name, value in env.items():
        real_pc_default.setenv(name, value)
    settings = get_settings()
    assert settings.is_benchmark_run
    assert not settings.click_text and not settings.trust_categories
    loop, reader = _loop(real_pc_default, tmp_path, ["Delete"])
    assert loop._click_reader is None
    assert loop._trust_gate.categories == ()
    click = AgentAction(action_type=ActionType.CLICK, x=600, y=355)
    assert _gate(loop, _frame(tmp_path), click) is None
    assert reader.calls == 0


def test_an_explicit_off_wins_over_the_default(real_pc_default, tmp_path: Path) -> None:
    real_pc_default.setenv("OPERON_CLICK_TEXT", "off")
    real_pc_default.setenv("OPERON_TRUST_CATEGORIES", "off")
    settings = get_settings()
    assert not settings.click_text and not settings.trust_categories
    loop, reader = _loop(real_pc_default, tmp_path, ["Delete"])
    assert loop._click_reader is None
    assert _gate(loop, _frame(tmp_path), AgentAction(action_type=ActionType.CLICK, x=600, y=355)) is None
    assert reader.calls == 0


def test_an_explicit_on_wins_on_a_benchmark_run_and_without_the_default(real_pc_default) -> None:
    real_pc_default.setattr(settings_mod, "REAL_PC_CLICK_TEXT_DEFAULT", False)
    real_pc_default.setattr(settings_mod, "REAL_PC_TRUST_CATEGORIES_DEFAULT", False)
    on = Settings.from_env({"OPERON_CLICK_TEXT": "on", "OPERON_TRUST_CATEGORIES": "on"})
    assert on.click_text and on.trust_categories
    bench = Settings.from_env({"OPERON_CLICK_TEXT": "on", "OPERON_BENCHMARK": "on"})
    assert bench.click_text


def test_ocr_runs_for_every_pointer_action_the_trust_gate_judges(real_pc_default, tmp_path: Path) -> None:
    loop, reader = _loop(real_pc_default, tmp_path, ["Delete"])
    frame = _frame(tmp_path)
    for action_type in (ActionType.TYPE, ActionType.SCROLL, ActionType.HOVER):
        action = AgentAction.model_construct(action_type=action_type, x=600, y=355)
        assert asyncio.run(loop._click_text_for_gate(action, frame)) is None
    assert reader.calls == 0
    click = AgentAction(action_type=ActionType.CLICK, x=600, y=355)
    assert asyncio.run(loop._click_text_for_gate(click, frame)) == "delete"
    assert reader.calls == 1
    drag = AgentAction(action_type=ActionType.DRAG, x=600, y=355, x_end=700, y_end=400)
    assert asyncio.run(loop._click_text_for_gate(drag, frame)) == "delete"
    assert reader.calls == 2
    for action_type in (ActionType.PRESS_KEY, ActionType.HOTKEY):
        keyed = AgentAction.model_construct(action_type=action_type, x=600, y=355)
        assert asyncio.run(loop._click_text_for_gate(keyed, frame)) == "delete"
    assert reader.calls == 4


def test_startup_says_so_when_click_text_is_on_without_the_ocr_extra(real_pc_default) -> None:
    real_pc_default.setattr(settings_mod, "ocr_available", lambda: False)
    _errors, warnings = startup_problems()
    message = next(w for w in warnings if "OPERON_CLICK_TEXT" in w)
    assert "[ocr]" in message and "NOT being read" in message
    # explicit off: nothing to say
    real_pc_default.setenv("OPERON_CLICK_TEXT", "off")
    real_pc_default.setattr(settings_mod, "_cached", None)
    assert not any("OPERON_CLICK_TEXT" in w for w in startup_problems()[1])


def test_startup_is_quiet_when_the_ocr_extra_is_installed(real_pc_default) -> None:
    real_pc_default.setattr(settings_mod, "ocr_available", lambda: True)
    assert not any("OPERON_CLICK_TEXT" in w for w in startup_problems()[1])


def test_the_ocr_warning_is_logged_as_a_warning_not_as_an_ignored_setting(real_pc_default, caplog) -> None:
    real_pc_default.setattr(settings_mod, "ocr_available", lambda: False)
    with caplog.at_level("WARNING"):
        settings_mod.check_startup_settings()
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "setting warning:" in text and "NOT being read" in text
    assert "setting ignored" not in text
