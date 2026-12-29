"""Proof-backed done (KAN-332, KAN-333): offline, scripted model, the real loop."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import evals.harness as harness
import operon
from evals.harness import Element, Scenario, Screen, cu_call, cu_text, run_scenario
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.done_proof import (
    DoneFinding,
    check_steps,
    cited_steps,
    proof_instruction,
    read_log,
    read_rows,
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
    assert cited_steps("opened (steps 1 through 3); saved (steps 5 to 6)") == [1, 2, 3, 5, 6]
    assert cited_steps("Steps: 1, 2") == [1, 2]
    assert cited_steps("step 0 and step 2") == [2]
    assert cited_steps("Step 2 of 5 in the wizard") == [2]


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
    assert "step_count" not in proof_instruction()


def test_every_backend_is_told_to_count_its_own_turns(monkeypatch) -> None:
    """Codex on #496: Gemini's tool-response turns do not re-send step_count, so no backend derives the step
    number from it; all count their own turns from 1."""
    monkeypatch.setenv("OPERON_DONE_PROOF", "on")
    text = proof_instruction()
    assert "count each turn you take" in text
    assert "step_count" not in text
    prompt_path = Path(operon.__file__).parent / "prompts" / "browser_computer_use_prompt.txt"
    backend = BrowserComputerUseBackend.__new__(BrowserComputerUseBackend)
    backend._prompt_template = prompt_path.read_text(encoding="utf-8")
    backend._skill_text = ""
    state = SimpleNamespace(
        intent="Submit the form", current_subgoal=None, step_count=3, observation_history=[], retry_counts={}
    )
    rendered = backend._render_prompt(state, None)
    assert "count each turn you take" in rendered
    assert "step_count shown" not in rendered and "plus 1" not in rendered


@pytest.mark.parametrize("flag,expected", [("off", False), ("on", True)])
def test_the_gemini_prompt_asks_for_proof_only_when_on(monkeypatch, tmp_path: Path, flag: str, expected: bool) -> None:
    monkeypatch.setenv("OPERON_DONE_PROOF", flag)
    prompt_path = Path(operon.__file__).parent / "prompts" / "browser_computer_use_prompt.txt"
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
    first, second, third = _proof_files(tmp_path)
    assert (first["stands"], second["stands"], third["stands"]) == (False, False, True)
    assert third["proven"] is False and third["note"] is None and third["note_number"] is None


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


def test_a_run_log_the_writer_has_not_flushed_does_not_hide_a_cited_step(monkeypatch, tmp_path: Path) -> None:
    # The background writer may lag: here it never writes at all, so only memory holds the steps.
    import operon.agent.loop as loop_module

    monkeypatch.setattr(loop_module, "append_step_log", lambda path, entry: None)
    result, _, hints = _run(monkeypatch, tmp_path, _scenario([CITED]))
    assert (result.status, result.steps) == ("succeeded", 2)
    assert not [h for h, source in hints if source == "done_proof"]


def test_an_earlier_rejected_done_is_not_proof_for_the_next_one(monkeypatch, tmp_path: Path) -> None:
    # Step 2 is a done the check sent back; its row says success, but it did nothing.
    result, state, hints = _run(monkeypatch, tmp_path, _scenario([UNCITED, "The task is complete (step 2).", CITED]))
    notes = [h for h, source in hints if source == "done_proof"]
    assert len(notes) == 2 and "step 2 did not succeed" in notes[1]
    assert (result.status, result.steps) == ("succeeded", 4)
    assert state["done_checks"] == {"proof_notes": 2}


def test_the_note_names_this_step_and_the_steps_that_can_be_cited(monkeypatch, tmp_path: Path) -> None:
    _, _, hints = _run(monkeypatch, tmp_path, _scenario([UNCITED, CITED]))
    (note,) = [h for h, source in hints if source == "done_proof"]
    assert "This done is step 2. Steps that worked and can be cited: 1." in note


def test_the_step_that_was_step_count_plus_one_on_the_acting_turn_is_accepted(monkeypatch, tmp_path: Path) -> None:
    counts: list[int] = []
    original = BrowserComputerUseBackend._render_prompt

    def spy(self, state, hints=None):
        counts.append(state.step_count)
        return original(self, state, hints)

    monkeypatch.setattr(BrowserComputerUseBackend, "_render_prompt", spy)
    # The click is taken on the turn that shows step_count 0, so the model cites step 0 + 1.
    result, _, hints = _run(monkeypatch, tmp_path, _scenario(["I clicked Submit (step 1). Done."]))
    assert counts[:2] == [0, 1]
    assert (result.status, result.steps) == ("succeeded", 2)
    assert not [h for h, source in hints if source == "done_proof"]


class _Checker:
    def __init__(self) -> None:
        self.calls = 0

    async def generate_perception(self, prompt: str, screenshot_path: str) -> str:
        self.calls += 1
        return json.dumps({"done": True, "reason": "ok"})

    def latest_usage(self):
        return None


def test_a_done_the_proof_check_sent_back_is_not_given_to_the_model_check(monkeypatch, tmp_path: Path) -> None:
    checker = _Checker()
    original = harness._build_loop

    def build(scn, world, root):
        loop, executor, client = original(scn, world, root)
        loop.done_check_client = checker
        return loop, executor, client

    monkeypatch.setattr(harness, "_build_loop", build)
    scenario = _scenario([UNCITED, CITED])
    scenario.env["OPERON_DONE_CHECK"] = "on"
    result, state, _ = _run(monkeypatch, tmp_path, scenario)
    assert (result.status, result.steps) == ("succeeded", 3)
    # Only the proven done (step 3) reached the model check.
    assert checker.calls == 1
    assert state["done_checks"] == {"proof_notes": 1, "checked": 1, "accepted": 1}


def _row(index: int, action: dict, *, success: bool = True, status: str = "success", **executed) -> dict:
    return {
        "step_index": index,
        "policy_decision": {"action": action, "rationale": ""},
        "executed_action": {"action": action, "success": success, "detail": "ok", **executed},
        "verification_result": {"status": status},
    }


def test_steps_that_show_nothing_are_not_proof() -> None:
    click = {"action_type": "click"}
    rows = [
        _row(1, click),
        _row(2, {"action_type": "stop", "text": "done"}),
        _row(3, click, status="uncertain"),  # e.g. a done the independent check rejected, or a failed action
        _row(4, {"action_type": "wait"}),
        _row(5, {"action_type": "wait_for_user"}),
        _row(6, {"action_type": "tool", "tool": "read_controls"}),
        _row(7, click, failure_category="stale_target_before_action"),
        _row(8, {"action_type": "tool", "tool": "act_on_controls"}),
        _row(9, click, success=False),
    ]
    _, steps = read_rows(rows)
    assert steps == {1: True, 2: False, 3: False, 4: False, 5: False, 6: False, 7: False, 8: True, 9: False}


def test_cited_steps_never_raises_and_reads_odd_numbers() -> None:
    assert cited_steps("step " + "9" * 5000) == []
    assert cited_steps("step 1,000 rows were checked") == [1000]
    assert cited_steps("steps 4-2") == [2, 3, 4]
    assert cited_steps("steps 1-500") == [1, 500]
    assert cited_steps("steps 1, 2") == [1, 2]


def test_a_done_on_the_last_allowed_step_stands_and_is_recorded(monkeypatch, tmp_path: Path) -> None:
    result, state, hints = _run(monkeypatch, tmp_path, _scenario([UNCITED], max_steps=2))
    assert (result.status, result.steps) == ("succeeded", 2)
    assert not [h for h, source in hints if source == "done_proof"]
    assert state["done_checks"] == {}
    (saved,) = _proof_files(tmp_path)
    assert saved["proven"] is False and saved["stands"] is True and saved["note"] is None


# ── KAN-364: a typed proof_steps on the done reaches the check ───────────


def _with_proof_steps(monkeypatch, steps: list[int]) -> None:
    """The scripted Gemini done is text; give its STOP the typed field a model adapter done would carry."""
    original = BrowserComputerUseBackend.choose_action

    async def choose(self, state, perception):
        decision = await original(self, state, perception)
        if decision.action.action_type.value == "stop":
            decision = decision.model_copy(update={"action": decision.action.model_copy(update={"proof_steps": steps})})
        return decision

    monkeypatch.setattr(BrowserComputerUseBackend, "choose_action", choose)


def test_a_typed_proof_steps_proves_a_done_whose_text_cites_nothing(monkeypatch, tmp_path: Path) -> None:
    _with_proof_steps(monkeypatch, [1])
    result, _, hints = _run(monkeypatch, tmp_path, _scenario([UNCITED]))
    assert (result.status, result.steps) == ("succeeded", 2)
    assert not [h for h, source in hints if source == "done_proof"]
    (saved,) = _proof_files(tmp_path)
    assert saved["proven"] is True and saved["cited_by"] == "field"


@pytest.mark.parametrize("steps", [[7], [2]])  # step 7 does not exist; step 2 is the done itself
def test_a_typed_proof_steps_naming_a_bad_step_is_not_proven(monkeypatch, tmp_path: Path, steps: list[int]) -> None:
    _with_proof_steps(monkeypatch, steps)
    _, _, hints = _run(monkeypatch, tmp_path, _scenario([CITED]))  # the text cites step 1, but the field wins
    first = _proof_files(tmp_path)[0]
    assert first["proven"] is False and first["cited_by"] == "field"
    assert first["findings"][0]["kind"] == "step_not_in_run"
    assert [h for h, source in hints if source == "done_proof"]


# ── KAN-442: a done that was sent back is not the run's final answer ─────


def _views(tmp_path: Path) -> tuple[list[dict], str | None]:
    """The steps the Run room shows and the run's last word, read from the saved run."""
    from operon.api import frontdoor

    run_dir = next((tmp_path / "runs").iterdir())
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path / "runs"))
    steps = frontdoor._steps(loop, run_dir.name)
    return steps, frontdoor._final_message(steps, SimpleNamespace(pause_reason=None, hitl_message=None))


def test_a_sent_back_done_is_not_shown_as_the_final_answer(monkeypatch, tmp_path: Path) -> None:
    result, _, _ = _run(monkeypatch, tmp_path, _scenario([UNCITED, CITED]))
    assert (result.status, result.steps) == ("succeeded", 3)
    steps, final = _views(tmp_path)
    assert (steps[1]["answer"], steps[1]["label"]) == ("", "Done not accepted")
    assert steps[1]["thought"] == UNCITED
    assert (steps[2]["answer"], steps[2]["label"]) == (CITED, "Gave the answer")
    assert final == CITED


def test_a_run_whose_only_done_was_sent_back_has_no_done_words(monkeypatch, tmp_path: Path) -> None:
    scenario = _scenario([UNCITED], max_steps=3)
    scenario.model["form"].append(cu_call("click_at", x=SUBMIT.center[0], y=SUBMIT.center[1]))
    result, _, _ = _run(monkeypatch, tmp_path, scenario)
    assert result.status != "succeeded" and result.steps == 3
    steps, final = _views(tmp_path)
    assert [s["action_type"] for s in steps] == ["click", "stop", "click"]
    assert UNCITED not in (final or "")
