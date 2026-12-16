"""The nightly free scorecard and its better-or-worse line (KAN-246, KAN-247). Offline, standard library only."""

from __future__ import annotations

import base64
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from evals import scorecard as sc

ROOT = Path(__file__).resolve().parents[2]


def _row(name="a", ok=True, outcome="success", steps=4, wasted=1, calls=4, sps=0.04, prompt=1000.0, image=5000.0) -> dict:
    return {"name": name, "outcome": outcome, "ok": ok, "steps": steps, "wasted_steps": wasted, "model_calls": calls,
            "seconds_per_step": sps, "prompt_chars_per_call": prompt, "image_bytes_per_call": image, "images_per_call": 1.0}


def _replay(task="r", ok=True, matched=8, total=8, view="same") -> dict:
    return {"task": task, "ok": ok, "matched_steps": matched, "total_steps": total, "model_view": view}


def _night(scenarios=None, replays=None, run_id=1) -> dict:
    meta = {"git_sha": "abc", "run_id": run_id, "run_url": "https://x/1", "event": "schedule",
            "created_at": "2026-12-15T02:30:00Z", "tools_chars": 4120, "screenshot_px": [640, 400]}
    return sc.build(scenarios if scenarios is not None else [_row("a"), _row("b")],
                    replays if replays is not None else [_replay("r1"), _replay("r2")], meta)


def _tweak(card: dict, name: str, **fields) -> dict:
    card = copy.deepcopy(card)
    for row in card["per_scenario"]:
        if row["name"] == name:
            row.update(fields)
    return card


def test_build_totals_and_load_round_trip(tmp_path) -> None:
    card = _night([_row("a", wasted=2), _row("b", ok=False, outcome="failure", wasted=3)])
    assert card["scenarios"]["total"] == 2 and card["scenarios"]["passed"] == 1
    assert card["scenarios"]["wasted_steps"] == 5 and card["scenarios"]["tools_chars"] == 4120
    assert card["scenarios"]["screenshot_px"] == [640, 400]
    assert card["replays"] == {"total": 2, "same": 2, "matched_steps": 16, "total_steps": 16,
                               "model_view_changed": 0, "model_view_unknown": 0}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(card), encoding="utf-8")
    assert sc.load(path) == card


def test_load_is_strict(tmp_path) -> None:
    good = _night()
    cases = {
        "wrong schema": {**good, "schema": "other"},
        "wrong version": {**good, "version": 2},
        "text for a count": {**good, "scenarios": {**good["scenarios"], "steps": "4"}},
        "bool for a count": {**good, "scenarios": {**good["scenarios"], "steps": True}},
        "row without a name": {**good, "per_scenario": [{"outcome": "success"}]},
        "not an object": [],
    }
    for label, bad in cases.items():
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(sc.ScorecardError):
            sc.load(path)
        assert label
    big = tmp_path / "big.json"
    big.write_text(json.dumps({**good, "pad": "x" * sc.MAX_BYTES}), encoding="utf-8")
    with pytest.raises(sc.ScorecardError, match="limit"):
        sc.load(big)
    with pytest.raises(sc.ScorecardError):
        sc.load(tmp_path / "missing.json")


def test_request_sizes_count_text_tool_answers_and_decoded_image_bytes() -> None:
    image = base64.b64encode(b"x" * 100).decode()
    request = [{"role": "user", "parts": [{"text": "hello"}, {"function_response": {"name": "f", "response": {"a": 1}}},
                                           {"inline_data": {"mime_type": "image/png", "data": image}}]}]
    out = sc.request_sizes([request, request])
    assert out["image_bytes_per_call"] == 100 and out["images_per_call"] == 1
    assert out["prompt_chars_per_call"] == 5 + len(json.dumps({"name": "f", "response": {"a": 1}}, sort_keys=True))
    assert sc.request_sizes([])["prompt_chars_per_call"] == 0


def test_ci_meta_reads_the_github_variables() -> None:
    meta = sc.ci_meta({"GITHUB_SHA": "s", "GITHUB_RUN_ID": "77", "GITHUB_EVENT_NAME": "schedule",
                       "GITHUB_SERVER_URL": "https://github.com", "GITHUB_REPOSITORY": "o/r"})
    assert meta["run_id"] == 77 and meta["run_url"] == "https://github.com/o/r/actions/runs/77" and meta["event"] == "schedule"
    assert sc.ci_meta({})["run_id"] is None


def test_model_view_label() -> None:
    assert sc.model_view_label(None) == "not recorded" and sc.model_view_label([]) == "same"
    assert sc.model_view_label(["the model would now see a different prompt (x changed); only a paid run can judge this"]).startswith("changed: the model")


# ---------- compare ----------


def test_worse_names_the_change_and_the_prs() -> None:
    last = _night()
    tonight = _tweak(_night(), "a", wasted_steps=3)
    out = sc.compare(last, tonight, [380])
    assert out["verdict"] == "worse"
    assert out["line"] == "Free score: worse, wasted steps up from 2 to 4 since PR 380"


def test_several_prs_are_listed() -> None:
    out = sc.compare(_night(), _tweak(_night(), "a", wasted_steps=3), [380, 381])
    assert out["line"].endswith("since PRs 380, 381")


def test_better_when_a_scenario_starts_passing() -> None:
    last = _night([_row("a", ok=False, outcome="failure"), _row("b")])
    out = sc.compare(last, _night([_row("a"), _row("b")]), [])
    assert out["verdict"] == "better" and out["line"] == "Free score: better, scenarios passed up from 1 to 2"


def test_mixed_when_one_thing_improves_and_another_regresses() -> None:
    last = _night()
    tonight = _tweak(_tweak(_night(), "a", wasted_steps=3), "b", steps=2)
    out = sc.compare(last, tonight, [5])
    assert out["verdict"] == "mixed"
    assert "wasted steps up" in out["line"] and "steps down" in out["line"]


def test_a_false_success_is_worse() -> None:
    out = sc.compare(_night(), _tweak(_night(), "a", outcome="false_success"), [])
    assert out["verdict"] == "worse" and "false successes up from 0 to 1" in out["line"]


def test_a_time_only_change_is_the_same_but_noted() -> None:
    out = sc.compare(_night(), _tweak(_tweak(_night(), "a", seconds_per_step=0.2), "b", seconds_per_step=0.2), [9])
    assert out["verdict"] == "same" and out["changes"] == []
    assert out["line"].startswith("Free score: same as last night") and "time per step up" in out["line"]


def test_a_size_change_under_five_percent_is_the_same_and_over_is_not() -> None:
    last = _night()
    assert sc.compare(last, _tweak(_night(), "a", prompt_chars_per_call=1040.0), [])["verdict"] == "same"
    bigger = sc.compare(last, _tweak(_tweak(_night(), "a", prompt_chars_per_call=1200.0), "b", prompt_chars_per_call=1200.0), [1])
    assert bigger["verdict"] == "worse" and "prompt size per call up" in bigger["line"]
    smaller = sc.compare(last, _tweak(_tweak(_night(), "a", image_bytes_per_call=2000.0), "b", image_bytes_per_call=2000.0), [])
    assert smaller["verdict"] == "better"


def test_only_scenarios_on_both_nights_are_compared_and_the_set_change_is_said() -> None:
    last = _night([_row("a"), _row("b")])
    tonight = _night([_row("a"), _row("c", wasted=9), _row("d", wasted=9)])
    out = sc.compare(last, tonight, [])
    assert out["verdict"] == "same" and "scenario set changed (+2/-1)" in out["line"]


def test_replays_matching_fewer_steps_is_worse() -> None:
    tonight = _night(replays=[_replay("r1"), _replay("r2", ok=False, matched=5)])
    out = sc.compare(_night(), tonight, [])
    assert out["verdict"] == "worse" and "replays matching down from 2 to 1" in out["line"]


def test_no_baseline_and_not_measured() -> None:
    assert sc.compare(None, _night())["line"] == "Free score: no earlier score to compare"
    out = sc.compare(_night(), None, [], reason="Scripted evals failed")
    assert out["verdict"] == "not_measured" and out["line"] == "Free score: not measured tonight (Scripted evals failed)"


def test_parse_merges_reads_pull_request_numbers_once_in_order() -> None:
    assert sc.parse_merges("Fix: a (#380)\nFeat: b (#381)\nChore: c\nFix: again (#380)\n") == [380, 381]


def test_the_command_line_prints_the_line_and_writes_the_verdict(tmp_path) -> None:
    last, tonight = tmp_path / "last.json", tmp_path / "tonight.json"
    last.write_text(json.dumps(_night(run_id=1)), encoding="utf-8")
    tonight.write_text(json.dumps(_tweak(_night(run_id=2), "a", wasted_steps=3)), encoding="utf-8")
    merges = tmp_path / "merges.txt"
    merges.write_text("Fix: thing (#380)\n", encoding="utf-8")
    out = tmp_path / "free-score.json"
    done = subprocess.run([sys.executable, "-m", "evals.scorecard", "compare", "--tonight", str(tonight), "--last", str(last),
                           "--merges", str(merges), "--out", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "Free score: worse, wasted steps up from 2 to 4 since PR 380"
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["verdict"] == "worse" and saved["merges"] == [380] and saved["run_id"] == 2


def test_a_missing_tonight_file_is_not_measured_and_a_missing_last_is_no_baseline(tmp_path) -> None:
    out = tmp_path / "o.json"
    assert sc.main(["compare", "--tonight", str(tmp_path / "none.json"), "--out", str(out), "--reason", "Scripted evals failed"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "not_measured"


def test_the_module_is_standard_library_only_and_never_loads_the_harness() -> None:
    code = ("import sys, evals.scorecard; "
            "bad = [m for m in sys.modules if m in ('operon', 'evals.harness', 'PIL') or m.startswith('operon.')]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, timeout=120).returncode == 0


def test_compare_size_averages_are_weighted_by_model_calls() -> None:
    """KAN-245 (Codex): 100 calls at 1,000 -> 5,000 chars and 1 call at 100,000 -> 1,000 chars is worse, not better."""
    last = _night([_row("a", calls=100, prompt=1000.0), _row("b", calls=1, prompt=100000.0)], [])
    tonight = _night([_row("a", calls=100, prompt=5000.0), _row("b", calls=1, prompt=1000.0)], [])
    result = sc.compare(last, tonight)
    change = next(c for c in result["changes"] if c["metric"] == "prompt_chars_per_call")
    assert change["direction"] == "worse"
    assert (change["before"], change["after"]) == (1980.2, 4960.4)


def test_compare_time_per_step_is_weighted_by_steps() -> None:
    """KAN-247 (verifier): 100 steps 0.1 -> 0.5 s and 1 step 10 -> 0.01 s is slower overall, not faster."""
    last = _night([_row("a", steps=100, sps=0.1), _row("b", steps=1, sps=10.0)], [])
    tonight = _night([_row("a", steps=100, sps=0.5), _row("b", steps=1, sps=0.01)], [])
    result = sc.compare(last, tonight)
    assert "time per step up from 0.198 s to 0.495 s" in result["line"]
