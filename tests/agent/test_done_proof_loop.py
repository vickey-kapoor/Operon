"""Proof-backed done (KAN-332, KAN-333): offline, scripted model, the real loop."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import evals.harness as harness
from evals.harness import Element, Scenario, Screen, cu_call, cu_text, run_scenario
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.done_proof import (
    DoneFinding,
    check_steps,
    cited_steps,
    proof_instruction,
    read_log,
    unproven_note,
)
from operon.core.settings import get_settings

SUBMIT = Element("submit", "Submit", 40, 80, width=160)
UNCITED = "I clicked Submit. The task is complete."
CITED = "I clicked Submit (step 1). The task is complete."


def _scenario(closings: list[str], *, proof: bool = True, max_steps: int = 8) -> Scenario:
    return Scenario(
        name="done_proof",
        description="The model clicks once, then says done.",
        intent="Submit the form",
        backend="computer_use",
        screens=[Screen("form", "A form", (SUBMIT,), goal=True)],
        transitions=[],
        model={"form": [cu_call("click_at", x=SUBMIT.center[0], y=SUBMIT.center[1])] + [cu_text(c) for c in closings]},
        max_steps=max_steps,
        env={"OPERON_DONE_PROOF": "on" if proof else "off"},
    )


def _run(monkeypatch, tmp_path: Path, scenario: Scenario):
    hints: list[tuple[str, str]] = []
    original = harness._build_loop

    def build(scn, world, root):
        loop, executor, client = original(scn, world, root)
        add = loop.perception_service.add_advisory_hints

        def spy(items, source="", run_id=""):
            hints.extend((h, source) for h in items)
            add(items, source=source, run_id=run_id)

        loop.perception_service.add_advisory_hints = spy
        return loop, executor, client

    monkeypatch.setattr(harness, "_build_loop", build)
    result = asyncio.run(run_scenario(scenario, root=tmp_path))
    state = json.loads(next((tmp_path / "runs").glob("*/state.json")).read_text(encoding="utf-8"))
    return result, state, hints


def _proof_files(tmp_path: Path) -> list[dict]:
    paths = sorted((tmp_path / "runs").glob("*/step_*/done_proof.json"), key=lambda p: int(p.parent.name.split("_")[1]))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


# ── the free check ───────────────────────────────────────────────────────


def test_cited_steps_reads_lists_and_ranges() -> None:
    assert cited_steps("opened (step 2); typed (steps 4, 5 and 7); saved (steps 9-11)") == [2, 4, 5, 7, 9, 10, 11]
    assert cited_steps("I did it, no numbers") == []


def test_check_steps_wants_an_earlier_successful_step() -> None:
    steps = {1: True, 2: False}
    assert check_steps("done (step 1)", steps, 3) == ()
    assert [f.kind for f in check_steps("done", steps, 3)] == ["no_step_cited"]
    assert [f.kind for f in check_steps("done (step 2)", steps, 3)] == ["step_failed"]
    assert [f.kind for f in check_steps("done (step 9)", steps, 3)] == ["step_not_in_run"]
    # The done's own step shows nothing.
    assert [f.kind for f in check_steps("done (step 3)", {**steps, 3: True}, 3)] == ["step_not_in_run"]


def test_the_note_names_each_finding() -> None:
    note = unproven_note([DoneFinding("step_failed", "step 2 did not succeed, so it does not show anything")])
    assert note.startswith("Unproven done:") and "step 2 did not succeed" in note


def test_read_log_is_empty_before_the_first_step(tmp_path: Path) -> None:
    assert read_log(tmp_path / "run.jsonl") == ([], {})


# ── KAN-333: the model's instructions ────────────────────────────────────


def test_instruction_is_empty_when_the_flag_is_off(monkeypatch) -> None:
    monkeypatch.delenv("OPERON_DONE_PROOF", raising=False)
    assert get_settings().done_proof is False
    assert proof_instruction() == ""
    monkeypatch.setenv("OPERON_DONE_PROOF", "on")
    assert "step number" in proof_instruction()


@pytest.mark.parametrize("flag,expected", [("off", False), ("on", True)])
def test_the_gemini_prompt_asks_for_proof_only_when_on(monkeypatch, tmp_path: Path, flag: str, expected: bool) -> None:
    monkeypatch.setenv("OPERON_DONE_PROOF", flag)
    prompt_path = Path("src/operon/prompts/browser_computer_use_prompt.txt")
    backend = BrowserComputerUseBackend.__new__(BrowserComputerUseBackend)
    backend._prompt_template = prompt_path.read_text(encoding="utf-8")
    backend._skill_text = ""
    state = SimpleNamespace(
        intent="Submit the form", current_subgoal=None, step_count=1, observation_history=[], retry_counts={}
    )
    text = backend._render_prompt(state, None)
    assert ("step number" in text) is expected
    if not expected:
        assert text == backend._prompt_template.format(
            intent=state.intent, current_subgoal="not set", step_count=1,
            previous_summary="none", retry_counts="{}", advisory_hints="none",
        )


# ── KAN-332: the real loop, scripted ─────────────────────────────────────


def test_flag_off_an_uncited_done_ends_the_run_unchanged(monkeypatch, tmp_path: Path) -> None:
    result, state, hints = _run(monkeypatch, tmp_path, _scenario([UNCITED], proof=False))
    assert (result.status, result.steps) == ("succeeded", 2)
    assert state["done_checks"] == {}
    assert not [h for h in hints if h[1] == "done_proof"]
    assert not list((tmp_path / "runs").glob("*/step_*/done_proof.json"))


def test_flag_on_an_unproven_done_gets_a_note_and_the_run_goes_on(monkeypatch, tmp_path: Path) -> None:
    result, state, hints = _run(monkeypatch, tmp_path, _scenario([UNCITED, CITED]))
    assert (result.status, result.steps) == ("succeeded", 3)
    notes = [h for h, source in hints if source == "done_proof"]
    assert len(notes) == 1 and notes[0].startswith("Unproven done:") and "which step shows" in notes[0]
    assert state["done_checks"] == {"proof_notes": 1}
    first, second = _proof_files(tmp_path)
    assert first["proven"] is False and first["note_number"] == 1
    assert first["findings"][0]["kind"] == "no_step_cited" and first["note"] == notes[0]
    assert second["proven"] is True and second["findings"] == []


def test_at_most_two_notes_then_the_run_ends(monkeypatch, tmp_path: Path) -> None:
    result, state, hints = _run(monkeypatch, tmp_path, _scenario([UNCITED] * 5))
    assert (result.status, result.steps) == ("succeeded", 4)
    assert len([h for h in hints if h[1] == "done_proof"]) == 2
    assert state["done_checks"] == {"proof_notes": 2}
    assert len(_proof_files(tmp_path)) == 2


def test_a_proven_done_with_cited_steps_ends_normally(monkeypatch, tmp_path: Path) -> None:
    result, state, hints = _run(monkeypatch, tmp_path, _scenario([CITED]))
    assert (result.status, result.steps) == ("succeeded", 2)
    assert not [h for h in hints if h[1] == "done_proof"]
    (saved,) = _proof_files(tmp_path)
    assert saved["proven"] is True and saved["note"] is None


def test_a_cited_step_that_does_not_exist_is_sent_back(monkeypatch, tmp_path: Path) -> None:
    result, _, hints = _run(monkeypatch, tmp_path, _scenario(["I clicked Submit (step 7). Done.", CITED]))
    assert result.steps == 3
    assert any("step 7 is not an earlier step" in h for h, source in hints if source == "done_proof")
