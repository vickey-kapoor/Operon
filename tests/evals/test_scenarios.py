"""Run every offline eval scenario through the real agent loop and grade it."""

from __future__ import annotations

import dataclasses

import pytest

from evals import harness
from evals.harness import grade, run_scenario
from evals.scenarios import SCENARIOS, cu_click_then_done, cu_typed_into_a_window_behind
from operon.core.settings import get_settings


def _params():
    for factory in SCENARIOS:
        scenario = factory()
        marks = [pytest.mark.xfail(strict=True, reason=scenario.known_issue)] if scenario.known_issue else []
        yield pytest.param(factory, id=scenario.name, marks=marks)


@pytest.mark.parametrize("factory", list(_params()))
async def test_scenario_outcome(factory) -> None:
    scenario = factory()

    result = await run_scenario(scenario)

    assert scenario.accepts(result.outcome), result.summary()


async def test_typing_into_a_window_behind_fails_without_the_unchanged_note() -> None:
    """KAN-613: the scenario guards the note only if it fails with the flag off."""
    scenario = dataclasses.replace(cu_typed_into_a_window_behind(), env={"OPERON_UNCHANGED_NOTE": "off"})

    result = await run_scenario(scenario)

    assert result.outcome == "false_success", result.summary()


def test_scenario_names_are_unique() -> None:
    names = [factory().name for factory in SCENARIOS]
    assert len(names) == len(set(names))


@pytest.mark.parametrize(
    ("claimed", "reached", "ended", "outcome"),
    [
        (True, True, True, "success"),
        (True, False, True, "false_success"),
        (False, True, True, "missed"),
        (False, False, True, "failure"),
        (False, False, False, "incomplete"),
    ],
)
def test_grade_compares_the_claim_with_ground_truth(claimed, reached, ended, outcome) -> None:
    assert grade(claimed_success=claimed, reached_goal=reached, ended=ended) == outcome


async def test_computer_use_click_costs_one_model_turn_per_step() -> None:
    """The Computer Use backend reports no element list, which must not read as a
    page still loading: that re-perceives (a full model turn each) mid-verify."""
    result = await run_scenario(cu_click_then_done())

    assert result.outcome == "success", result.summary()
    assert result.model_calls == result.steps, result.summary()


def _flagged_steps(root) -> int:
    import json

    traces = [json.loads(p.read_text(encoding="utf-8")) for p in root.glob("runs/*/step_*/progress_trace.json")]
    return sum(1 for t in traces if t.get("final_failure_category"))


async def test_the_thin_harness_flags_a_runaway_loop_but_never_stops_it(tmp_path) -> None:
    """The model's action is never replaced or reset: the runaway runs to the step budget, and the progress
    trace still records the loop when the screen does not change."""
    from evals.scenarios import cu_relaunch_runaway

    stuck = dataclasses.replace(cu_relaunch_runaway(), transitions=[])  # every launch leaves the screen as it was

    result = await run_scenario(stuck, root=tmp_path)

    assert result.outcome == "incomplete" and result.steps == 12
    assert _flagged_steps(tmp_path) > 0


async def test_an_offline_scenario_never_inherits_the_done_check(monkeypatch) -> None:
    """It calls a real model, so only the scenario itself may turn it on."""

    def boom(*_args, **_kwargs):
        raise RuntimeError("a real Gemini client was built in an offline eval")

    seen: list[bool] = []
    original = harness._build_loop

    def build(*args):
        seen.append(get_settings().done_check)
        return original(*args)

    monkeypatch.setenv("OPERON_DONE_CHECK", "on")
    monkeypatch.setattr("operon.clients.gemini.GeminiHttpClient", boom)
    monkeypatch.setattr(harness, "_build_loop", build)

    await run_scenario(cu_click_then_done())
    await run_scenario(dataclasses.replace(cu_click_then_done(), env={"OPERON_DONE_CHECK": "on"}))

    assert seen == [False, True]


async def test_an_offline_scenario_does_not_take_the_shells_stronger_model(monkeypatch) -> None:
    """KAN-574: OPERON_STUCK_MODEL in the shell must not change which model a scripted scenario asks."""
    seen: list[str] = []
    original = harness._build_loop

    def build(*args):
        seen.append(get_settings().stuck_model)
        return original(*args)

    monkeypatch.setenv("OPERON_STUCK_MODEL", "gemini-3.8-flash")
    monkeypatch.setattr(harness, "_build_loop", build)

    await run_scenario(cu_click_then_done())

    assert seen == [""]


async def test_an_offline_scenario_with_no_scripted_checker_never_builds_a_real_intent_checker(monkeypatch) -> None:
    """The intent check switch and real credentials must not reach a scenario with no scripted answer (KAN-407)."""
    from evals.scenarios import trust_gate_approved

    built: list[int] = []

    def boom(*_args, **_kwargs):
        built.append(1)
        raise RuntimeError("a real Gemini client was built in an offline eval")

    monkeypatch.setenv("OPERON_INTENT_CHECK", "on")
    monkeypatch.setenv("OPERON_PERMISSION_MODE", "auto")
    monkeypatch.setattr("operon.clients.gemini.GeminiHttpClient", boom)
    scenario = trust_gate_approved()
    assert scenario.intent_check is None

    result = await run_scenario(scenario)

    assert built == []
    assert scenario.accepts(result.outcome), result.summary()


async def test_an_offline_scenario_has_no_task_limits(monkeypatch) -> None:
    """KAN-550: the offline evals relied on having no dollar or time limit, so they ask for none."""
    from operon.agent.loop import AgentLoop

    seen = []
    start = AgentLoop.start_run

    async def spy(self, request):
        seen.append((request.max_cost_usd, request.max_minutes, request.max_step_seconds))
        return await start(self, request)

    monkeypatch.setattr(AgentLoop, "start_run", spy)
    await run_scenario(cu_click_then_done())

    assert seen == [(0, 0, 0)]
