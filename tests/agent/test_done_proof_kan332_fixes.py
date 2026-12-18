"""KAN-332 review fixes: a resumed run keeps its earlier steps, batches are read by what ran, step lists are exact."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import evals.harness as harness
from evals.harness import Element, Scenario, Screen, cu_call, cu_text, run_scenario
from operon.agent.done_proof import check_steps, cited_steps, read_rows

SUBMIT = Element("submit", "Submit", 40, 80, width=160)


def _row(index: int, action: dict, *, success: bool = True, detail: str = "ok", **executed_extra) -> dict:
    return {
        "step_index": index,
        "executed_action": {"action": action, "success": success, "detail": detail, **executed_extra},
        "verification_result": {"status": "success"},
    }


CLICK = {"action_type": "click", "x": 1, "y": 2}
WAIT = {"action_type": "wait", "wait_ms": 100}


def _steps(*rows: dict) -> dict[int, bool]:
    return read_rows(list(rows))[1]


# 1. resumed run


def test_a_restart_mid_run_keeps_the_earlier_steps_citable(tmp_path: Path, monkeypatch) -> None:
    scenario = Scenario(
        name="resume",
        description="click twice, then done",
        intent="Submit the form",
        backend="computer_use",
        screens=[Screen("form", "A form", (SUBMIT,), goal=True)],
        transitions=[],
        model={
            "form": [cu_call("click_at", x=SUBMIT.center[0], y=SUBMIT.center[1])] * 2
            + [cu_text("I clicked Submit (step 1) and again (step 2). Done.")]
        },
        max_steps=8,
        env={"OPERON_DONE_PROOF": "on"},
    )
    notes: list[str] = []
    original = harness._build_loop

    def build(scn, world, root):
        loop, executor, client = original(scn, world, root)
        check = loop._check_done_proof

        async def restarted(ctx):
            # The process restarted after step 1: memory holds only the rows written since.
            for scratch in loop._runs.values():
                del scratch.proof_rows[:1]
            await check(ctx)

        loop._check_done_proof = restarted
        add = loop.perception_service.add_advisory_hints
        loop.perception_service.add_advisory_hints = lambda items, source="", run_id="": (
            notes.extend(items) if source == "done_proof" else None,
            add(items, source=source, run_id=run_id),
        )[1]
        return loop, executor, client

    monkeypatch.setattr(harness, "_build_loop", build)
    asyncio.run(run_scenario(scenario, root=tmp_path))
    proofs = [json.loads(p.read_text()) for p in (tmp_path / "runs").glob("*/step_*/done_proof.json")]
    assert proofs and all(p["proven"] for p in proofs), proofs
    assert notes == []


def test_merge_rows_prefers_memory_and_sorts_by_step() -> None:
    from operon.agent.done_proof import merge_rows

    old = _row(1, CLICK, detail="file")
    new = _row(2, CLICK)
    mem1 = _row(1, CLICK, detail="memory")
    merged = merge_rows([new, mem1], [old, {"record_type": "run_end"}])
    assert [r["step_index"] for r in merged] == [1, 2]
    assert merged[0]["executed_action"]["detail"] == "memory"


# 2. batches


def _batch(children: list[dict], **extra) -> dict:
    return _row(1, {"action_type": "batch", "actions": children}, **extra)


def test_a_batch_of_only_waits_and_looks_is_not_citable() -> None:
    assert _steps(_batch([WAIT, WAIT])) == {1: False}
    looks = [{"action_type": "hover"}, {"action_type": "tool", "tool": "read_controls"}, {"action_type": "screenshot_region"}]
    assert _steps(_batch(looks)) == {1: False}
    nested = {"action_type": "batch", "actions": [WAIT, WAIT]}
    assert _steps(_batch([nested, WAIT])) == {1: False}


def test_a_batch_with_a_click_is_citable_even_nested() -> None:
    assert _steps(_batch([WAIT, CLICK])) == {1: True}
    assert _steps(_batch([{"action_type": "batch", "actions": [WAIT, CLICK]}])) == {1: True}


def test_a_batch_counts_only_children_that_ran() -> None:
    # The click is after the child the batch failed on.
    row = _batch([WAIT, WAIT, CLICK], success=False, batch_failed_index=1)
    assert _steps(row) == {1: False}
    # A nested batch the dialog stopped before its click ran.
    nested = {"action_type": "batch", "actions": [WAIT, CLICK]}
    row = _batch([nested], success=True, batch_failed_index=0, detail="stopped; inner batch stopped at 0")
    assert _steps(row) == {1: False}


# 3. looks and hand-over rows


def test_hover_and_screenshot_region_show_nothing_but_a_read_file_does() -> None:
    assert _steps(_row(1, {"action_type": "hover"})) == {1: False}
    assert _steps(_row(1, {"action_type": "screenshot_region"})) == {1: False}
    assert _steps(_row(1, {"action_type": "tool", "tool": "read_file"})) == {1: True}


def test_a_hand_over_row_is_not_proof_and_reads_as_failed() -> None:
    held = _row(1, CLICK, detail="Paused for user: approve the click")
    actions, steps = read_rows([held])
    assert steps == {1: False}
    assert actions == []
    findings = check_steps("I clicked (step 1).", steps, 2)
    assert [f.kind for f in findings] == ["step_failed"]


# 4 and 5. step lists


def test_comma_lists_of_steps_are_lists_and_thousands_stay_whole() -> None:
    assert cited_steps("steps 101,102,103") == [101, 102, 103]
    assert cited_steps("steps 5,100") == [5, 100]
    assert cited_steps("step 1,000 rows") == [1000]
    assert cited_steps("steps 1,000") != [1, 0]


def test_prose_numbers_after_a_step_are_not_steps() -> None:
    assert cited_steps("In step 3, 5 files were saved") == [3]
    assert cited_steps("step 2 and 3 buttons") == [2]
    assert cited_steps("at step 3 to 4 items") == [3]
    assert cited_steps("steps 4 and 5 worked") == [4, 5]
