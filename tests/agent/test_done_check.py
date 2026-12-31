"""Independent check of the model's "done" (KAN-208): offline, scripted model and scripted checker."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import evals.harness as harness
from evals.harness import Element, Scenario, Screen, cu_call, cu_text, run_scenario
from operon.agent import done_check
from operon.agent.done_check import (
    MAX_DONE_CHECKS,
    check_done,
    parse_verdict,
    rejection_note,
)
from operon.api.run_usage import summarize_run_usage
from operon.models.common import RunTaskRequest, StopReason
from operon.models.usage import ModelUsage

ACCEPT = json.dumps({"done": True, "reason": "The page shows the result."})
REJECT = json.dumps({"done": False, "reason": "The form was never submitted."})


def _usage() -> ModelUsage:
    return ModelUsage(
        provider="gemini",
        model="gemini-3.5-flash",
        request_kind="image",
        input_tokens=100,
        output_tokens=10,
        total_tokens=110,
        estimated_cost_usd=0.001,
    )


class FakeChecker:
    """A scripted checker client: one reply (or exception) per call, the last one repeats."""

    def __init__(self, *replies, usage: ModelUsage | None = None):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []
        self._usage = usage

    async def generate_perception(self, prompt: str, screenshot_path: str) -> str:
        self.calls.append((prompt, screenshot_path))
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def latest_usage(self):
        return self._usage


# ── parse_verdict ─────────────────────────────────────────────────────────


def test_parse_verdict_reads_the_fixed_json() -> None:
    assert parse_verdict('{"done": true, "reason": "  all   good "}') == (True, "all good")
    assert parse_verdict('{"done": false, "reason": "x"}') == (False, "x")
    assert parse_verdict('```json\n{"done": false, "reason": "no"}\n```') == (False, "no")
    assert parse_verdict('{"done": true}') == (True, "")
    long = parse_verdict(json.dumps({"done": False, "reason": "y" * 900}))
    assert long is not None and len(long[1]) == 200


@pytest.mark.parametrize(
    "raw", ["", "not json", "[1]", '{"done": "yes"}', '{"done": 1}', '{"reason": "x"}', "null"]
)
def test_parse_verdict_rejects_unusable_answers(raw) -> None:
    assert parse_verdict(raw) is None


def test_rejection_note_carries_the_reason() -> None:
    note = rejection_note("The form was never submitted.")
    assert "The form was never submitted." in note and "not done yet" in note


# ── check_done ────────────────────────────────────────────────────────────


def test_check_done_accepts_and_rejects(tmp_path: Path) -> None:
    shot = tmp_path / "s.png"
    ok = asyncio.run(check_done(FakeChecker(ACCEPT, usage=_usage()), "Open Products", "Done.", str(shot)))
    assert (ok.verdict, ok.reason) == ("accepted", "The page shows the result.")
    assert ok.usage is not None and ok.raw == ACCEPT
    client = FakeChecker(REJECT)
    no = asyncio.run(check_done(client, "Open Products", "All done", str(shot)))
    assert (no.verdict, no.reason) == ("rejected", "The form was never submitted.")
    prompt, path = client.calls[0]
    assert "Open Products" in prompt and "All done" in prompt and path == str(shot)


def test_check_done_failures_are_errors_never_raises() -> None:
    bad = asyncio.run(check_done(FakeChecker("nonsense"), "t", "d", "s.png"))
    assert bad.verdict == "error" and bad.error and bad.raw == "nonsense"
    boom = asyncio.run(check_done(FakeChecker(RuntimeError("boom")), "t", "d", "s.png"))
    assert boom.verdict == "error" and "boom" in (boom.error or "") and boom.raw is None


def test_check_done_times_out(monkeypatch) -> None:
    class Slow(FakeChecker):
        async def generate_perception(self, prompt, screenshot_path):
            await asyncio.sleep(5)
            return ACCEPT

    monkeypatch.setattr(done_check, "DONE_CHECK_DEADLINE_S", 0.05)
    result = asyncio.run(check_done(Slow(), "t", "d", "s.png"))
    assert result.verdict == "error" and "TimeoutError" in (result.error or "")


# ── The real loop, scripted ───────────────────────────────────────────────


SUBMIT = Element("submit", "Submit", 40, 80, width=160)


def _scenario(*, done_check_on: bool = True, max_steps: int = 8, says: int = 5) -> Scenario:
    return Scenario(
        name="done_check",
        description="The model says it is done again and again on a screen that never changes.",
        intent="Submit the form",
        backend="computer_use",
        screens=[Screen("form", "A form", (SUBMIT,), goal=True)],
        transitions=[],
        # A text-only reply is "done" only after the model has acted: one click, then it says done.
        model={
            "form": [cu_call("click_at", x=SUBMIT.center[0], y=SUBMIT.center[1])]
            + [cu_text(f"I submitted the form ({i}). The task is complete.") for i in range(1, says + 1)]
        },
        max_steps=max_steps,
        env={"OPERON_DONE_CHECK": "on" if done_check_on else "off"},
    )


def _run(monkeypatch, tmp_path: Path, scenario: Scenario, checker: FakeChecker | None):
    """Run the scenario through the real loop with ``checker`` as the done-check client."""
    hints: list[tuple[str, str]] = []
    original = harness._build_loop

    def build(scn, world, root):
        loop, executor, client = original(scn, world, root)
        loop.done_check_client = checker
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


def _check_files(tmp_path: Path, name: str = "done_check.json") -> list[Path]:
    return sorted((tmp_path / "runs").glob(f"*/step_*/{name}"), key=lambda p: int(p.parent.name.split("_")[1]))


def test_flag_off_never_calls_the_checker(monkeypatch, tmp_path: Path) -> None:
    checker = FakeChecker(REJECT)
    result, state, hints = _run(monkeypatch, tmp_path, _scenario(done_check_on=False), checker)
    assert result.status == "succeeded" and result.steps == 2
    assert checker.calls == []
    assert state["done_checks"] == {}
    assert not [h for h in hints if h[1] == "done_check"]
    assert not list((tmp_path / "runs").glob("*/step_*/done_check*"))
    timing = json.loads(next((tmp_path / "runs").glob("*/step_1/step_timing.json")).read_text(encoding="utf-8"))
    assert "done_check" not in json.dumps(timing)


def test_a_checked_done_is_labelled_done_and_an_unchecked_one_model_says_done(
    monkeypatch, tmp_path: Path
) -> None:
    """KAN-238: through the real loop, an accepted independent check gives the label "Done";
    with the check off the same run says "Model says done"."""
    from operon.api.frontdoor import done_checked, outcome_label
    from operon.models.state import AgentState

    def label(on: bool, checker: FakeChecker | None, sub: str) -> tuple[str, bool | None]:
        root = tmp_path / sub
        root.mkdir()
        _run(monkeypatch, root, _scenario(done_check_on=on), checker)
        state_file = next((root / "runs").glob("*/state.json"))
        state = AgentState.model_validate_json(state_file.read_text(encoding="utf-8"))
        return outcome_label(state), done_checked(state)

    assert label(True, FakeChecker(ACCEPT, usage=_usage()), "on") == ("Done", True)
    assert label(False, None, "off") == ("Model says done", False)


def test_accepted_done_ends_the_run_as_checked(monkeypatch, tmp_path: Path) -> None:
    checker = FakeChecker(ACCEPT, usage=_usage())
    result, state, hints = _run(monkeypatch, tmp_path, _scenario(), checker)
    assert (result.status, result.steps, len(checker.calls)) == ("succeeded", 2, 1)
    assert result.stop_reason == "task_completed"
    assert state["done_checks"] == {"checked": 1, "accepted": 1}
    assert state["verification_history"][-1]["unchecked"] is False
    assert state["verification_history"][-1]["critic_model_used"] is True
    assert not [h for h in hints if h[1] == "done_check"]
    (path,) = _check_files(tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["verdict"] == "accepted" and saved["done"] is True and saved["check_number"] == 1
    assert saved["usage"]["model"] == "gemini-3.5-flash" and saved["screenshot"]
    step = path.parent
    assert (step / "done_check_usage.json").exists() and (step / "done_check_raw.txt").exists()
    assert (step / "done_check_prompt.txt").exists()
    # The check's cost is part of the run's cost.
    from operon.api import run_usage

    monkeypatch.setattr(run_usage, "_runs_root", lambda: tmp_path / "runs")
    assert summarize_run_usage(path.parents[1].name).request_count >= 1


def test_rejected_done_goes_back_to_the_model_as_a_hint(monkeypatch, tmp_path: Path) -> None:
    checker = FakeChecker(REJECT, ACCEPT)
    result, state, hints = _run(monkeypatch, tmp_path, _scenario(), checker)
    assert (result.status, result.steps, len(checker.calls)) == ("succeeded", 3, 2)
    assert state["done_checks"] == {"checked": 2, "rejected": 1, "accepted": 1}
    sent = [h for h, source in hints if source == "done_check"]
    assert len(sent) == 1 and "The form was never submitted." in sent[0]
    # The model saw the note on its next step.
    assert "The form was never submitted." in json.dumps(result.model_requests[2])
    first = state["verification_history"][1]
    assert first["status"] == "uncertain" and first["stop_condition_met"] is False
    assert first["failure_category"] is None and first["stop_reason"] is None
    assert state["failure_cause"] is None
    saved = json.loads(_check_files(tmp_path)[0].read_text(encoding="utf-8"))
    assert saved["verdict"] == "rejected" and saved["done"] is False


def test_a_done_the_checker_sent_back_is_not_shown_as_the_final_answer(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from operon.api import frontdoor

    _run(monkeypatch, tmp_path, _scenario(), FakeChecker(REJECT, ACCEPT))
    run_dir = next((tmp_path / "runs").iterdir())
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path / "runs"))
    steps = frontdoor._steps(loop, run_dir.name)
    assert (steps[1]["answer"], steps[1]["label"]) == ("", "Done not accepted")
    assert "I submitted the form (1)" in steps[1]["thought"]
    assert "I submitted the form (2)" in steps[2]["answer"] and steps[2]["label"] == "Gave the answer"


def test_a_verdict_that_cannot_be_saved_still_counts(monkeypatch, tmp_path: Path) -> None:
    """KAN-487: a full disk loses the record of the check, not its answer."""
    real_write = Path.write_text

    def full_disk(self: Path, *args, **kwargs):
        if self.name == "done_check.json":
            raise OSError(28, "No space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", full_disk)
    checker = FakeChecker(REJECT, ACCEPT)
    result, state, hints = _run(monkeypatch, tmp_path, _scenario(), checker)

    # The "not done" sends the run on, with its reason as the hint; the later "done" is a checked one.
    assert (result.status, result.steps, len(checker.calls)) == ("succeeded", 3, 2)
    assert state["done_checks"] == {"checked": 2, "rejected": 1, "accepted": 1}
    sent = [h for h, source in hints if source == "done_check"]
    assert len(sent) == 1 and "The form was never submitted." in sent[0]
    assert state["verification_history"][1]["stop_condition_met"] is False
    assert state["verification_history"][-1]["unchecked"] is False
    # The lost record is counted, once per failed save, and nothing else went wrong.
    assert state["recovered_errors"] == {"done_check_save": 2}
    assert not _check_files(tmp_path)


def test_the_second_rejection_still_leaves_the_third_done_standing(monkeypatch, tmp_path: Path) -> None:
    checker = FakeChecker(REJECT)  # rejects every time it is asked
    result, state, hints = _run(monkeypatch, tmp_path, _scenario(), checker)
    assert MAX_DONE_CHECKS == 2
    assert (result.status, result.steps, len(checker.calls)) == ("succeeded", 4, 2)
    assert state["done_checks"] == {"checked": 2, "rejected": 2}
    assert len([h for h in hints if h[1] == "done_check"]) == 2
    last = state["verification_history"][-1]
    assert last["unchecked"] is True and last["critic_model_used"] is False
    assert len(_check_files(tmp_path)) == 2


def test_a_checker_failure_leaves_the_done_standing_and_unverified(monkeypatch, tmp_path: Path) -> None:
    checker = FakeChecker(RuntimeError("quota"))
    result, state, hints = _run(monkeypatch, tmp_path, _scenario(), checker)
    assert (result.status, result.steps, len(checker.calls)) == ("succeeded", 2, 1)
    assert state["done_checks"] == {"checked": 1, "error": 1}
    last = state["verification_history"][-1]
    assert last["unchecked"] is True and last["critic_model_used"] is False
    assert not [h for h in hints if h[1] == "done_check"]
    (path,) = _check_files(tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["verdict"] == "error" and saved["done"] is None and "quota" in saved["error"]
    # The call went out and nothing says what it cost: a gap, not a $0 step (KAN-443).
    assert (path.parent / "done_check_raw.txt").read_text(encoding="utf-8").startswith("(no answer: RuntimeError")
    assert (path.parent / "done_check_prompt.txt").exists()
    assert not (path.parent / "done_check_usage.json").exists()
    _assert_cost_unknown(monkeypatch, tmp_path, path.parents[1].name)


def _assert_cost_unknown(monkeypatch, tmp_path: Path, run_id: str) -> None:
    from operon.api import run_usage

    for raw in (tmp_path / "runs" / run_id).glob("step_*/*_raw.*"):
        if not raw.name.startswith("done_check"):
            raw.unlink()  # the scripted model reports no usage either: leave only the check's own gap
    monkeypatch.setattr(run_usage, "_runs_root", lambda: tmp_path / "runs")
    total = summarize_run_usage(run_id)
    assert total.steps_without_usage == 1 and run_usage.known_cost(total, 8) is None


def test_a_billed_call_with_no_usable_text_keeps_its_cost(monkeypatch, tmp_path: Path) -> None:
    class Billed(FakeChecker):
        async def generate_perception(self, prompt, screenshot_path):
            self._usage = _usage()  # the client records usage, then raises on the empty reply
            raise RuntimeError("no text")

    _run(monkeypatch, tmp_path, _scenario(), Billed())
    (path,) = _check_files(tmp_path)
    saved = ModelUsage.model_validate_json((path.parent / "done_check_usage.json").read_text(encoding="utf-8"))
    assert saved == _usage()
    step_log = (path.parents[1] / "run.jsonl").read_text(encoding="utf-8")
    assert "done_check_usage.json" in step_log


def test_a_failed_call_does_not_reuse_an_earlier_calls_usage() -> None:
    result = asyncio.run(check_done(FakeChecker(RuntimeError("boom"), usage=_usage()), "t", "d", "s.png"))
    assert result.usage is None and result.prompt


def test_a_stop_during_the_check_is_saved_as_a_cost_gap(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from operon.agent.loop import AgentLoop
    from operon.api import run_usage
    from operon.models.policy import ActionType, AgentAction, PolicyDecision
    from operon.models.verification import VerificationStatus

    monkeypatch.setenv("OPERON_DONE_CHECK", "on")
    shot = tmp_path / "shot.png"
    shot.write_bytes(b"png")
    step = tmp_path / "runs" / "r1" / "step_2"
    loop = AgentLoop.__new__(AgentLoop)
    loop.done_check_client = FakeChecker(asyncio.CancelledError())
    loop._artifacts = SimpleNamespace(before_path=lambda run_id, index: str(step / "before.png"))
    ctx = SimpleNamespace(
        run_id="r1",
        step_index=2,
        decision=PolicyDecision(
            action=AgentAction(action_type=ActionType.STOP), rationale="Done.", confidence=1, active_subgoal="stop"
        ),
        verification=SimpleNamespace(
            status=VerificationStatus.SUCCESS, stop_condition_met=True, stop_reason=StopReason.TASK_COMPLETED
        ),
        state=SimpleNamespace(done_checks={}, max_steps=8, intent="Submit the form", task_files=[], work_folder=None),
        plan_answer=None,
        last_attempt=SimpleNamespace(artifact_path=str(shot)),
        frame=SimpleNamespace(artifact_path=str(shot)),
        before_artifact_path=str(shot),
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(loop._check_done_claim(ctx))
    assert "stopped during the call" in (step / "done_check_raw.txt").read_text(encoding="utf-8")
    assert "Submit the form" in (step / "done_check_prompt.txt").read_text(encoding="utf-8")
    monkeypatch.setattr(run_usage, "load_run_replay", lambda run_id, root_dir: [])
    _assert_cost_unknown(monkeypatch, tmp_path, "r1")


def test_an_unusable_answer_is_a_recorded_error(monkeypatch, tmp_path: Path) -> None:
    result, state, _ = _run(monkeypatch, tmp_path, _scenario(), FakeChecker("I think so", usage=_usage()))
    assert result.status == "succeeded"
    assert state["done_checks"] == {"checked": 1, "error": 1}
    assert state["verification_history"][-1]["unchecked"] is True


def test_a_done_on_the_last_step_is_not_checked(monkeypatch, tmp_path: Path) -> None:
    # A rejection there could only turn a finished run into a max-steps failure.
    checker = FakeChecker(REJECT)
    result, state, _ = _run(monkeypatch, tmp_path, _scenario(max_steps=2), checker)
    assert (result.status, checker.calls) == ("succeeded", [])
    assert state["done_checks"] == {}


def test_a_model_that_gave_up_is_not_checked(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from operon.agent.loop import AgentLoop
    from operon.agent.policy.thin import OwnDoneVerifier
    from operon.models.policy import ActionType, AgentAction, PolicyDecision

    monkeypatch.setenv("OPERON_DONE_CHECK", "on")
    checker = FakeChecker(ACCEPT)
    loop = AgentLoop.__new__(AgentLoop)
    loop.done_check_client = checker
    loop.perception_service = MagicMock()
    decision = PolicyDecision(
        action=AgentAction(action_type=ActionType.STOP), rationale="Model gave up: cannot do it", confidence=0.5, active_subgoal="stop"
    )
    verification = asyncio.run(OwnDoneVerifier().verify(None, decision, SimpleNamespace()))
    ctx = SimpleNamespace(decision=decision, verification=verification, state=SimpleNamespace(done_checks={}))
    asyncio.run(loop._check_done_claim(ctx))
    assert checker.calls == [] and ctx.state.done_checks == {} and ctx.verification is verification


def test_a_missing_screenshot_is_a_recorded_error(monkeypatch, tmp_path: Path) -> None:
    from operon.agent.loop import AgentLoop

    checker = FakeChecker(ACCEPT)
    original = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: False if self.suffix == ".png" else original(self))
    _, state, _ = _run(monkeypatch, tmp_path, _scenario(), checker)
    assert AgentLoop is not None
    assert checker.calls == []
    assert state["done_checks"] == {"checked": 1, "error": 1}


def test_old_state_files_load_without_done_checks() -> None:
    from operon.models.state import AgentState

    state = AgentState(run_id="r", intent="i", status="running")
    assert state.done_checks == {}
    dumped = state.model_dump(mode="json")
    dumped.pop("done_checks")
    assert AgentState.model_validate(dumped).done_checks == {}


def test_a_checker_that_cannot_be_built_is_a_recorded_error(monkeypatch, tmp_path: Path) -> None:
    """Building the default client can fail (e.g. Vertex on without a project): the done stands, as an error."""
    import operon.clients.gemini as gemini

    def cannot_build(*args, **kwargs):
        raise ValueError("no project")

    monkeypatch.setattr(gemini, "GeminiHttpClient", cannot_build)
    result, state, _ = _run(monkeypatch, tmp_path, _scenario(), None)
    assert result.status == "succeeded"
    assert state["done_checks"] == {"checked": 1, "error": 1}
    assert state["verification_history"][-1]["unchecked"] is True
    (path,) = _check_files(tmp_path)
    assert "no project" in json.loads(path.read_text(encoding="utf-8"))["error"]
    assert not (path.parent / "done_check_raw.txt").exists()  # no call was made: no cost gap


def test_the_checker_is_told_about_given_files(monkeypatch, tmp_path: Path) -> None:
    original = harness._build_loop

    def build(scn, world, root):
        loop, executor, client = original(scn, world, root)
        start = loop.start_run
        given = [{"name": "form.csv", "data": "eA=="}]
        loop.start_run = lambda request: start(RunTaskRequest(**{**request.model_dump(), "files": given}))
        return loop, executor, client

    monkeypatch.setattr(harness, "_build_loop", build)
    scenario = _scenario()
    scenario.env["OPERON_TASK_FILES"] = "on"
    checker = FakeChecker(ACCEPT, usage=_usage())
    _run(monkeypatch, tmp_path, scenario, checker)
    assert 'Submit the form The person gave this task these files: "form.csv".' in checker.calls[0][0]
