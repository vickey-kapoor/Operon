"""KAN-543: a lost model call reaches the task row, the summary, the dashboard and the spending caps. All data is made
up and nothing calls a model."""

from __future__ import annotations

import asyncio
import json
import subprocess
import types
from pathlib import Path

import httpx
import pytest
from PIL import Image

from evals import bench_runner as br
from evals import grounding, live_bench, osworld, osworld_full, sanity
from evals.dashboard import (
    _report_gaps,
    add_usage,
    check_alerts,
    plain_budget_stop,
    prepare,
)
from operon.models.capture import CaptureFrame
from tests.agent.backends.model_adapter.test_openai_lost_calls import (
    ANSWER,
    TIMEOUT,
    _backend,
    _client,
)
from tests.evals.test_dashboard_pages import _run, needs_node


def _row(run_id: str | None = None, **more) -> dict:
    return {"domain": "d", "id": "i", "score": 1.0, "passed": True, "status": "passed", "cost_usd": 0.1,
            "seconds": 1, "run_id": run_id, "failure_cause": None, **more}


def _suite(tmp_path: Path, rows: list[dict], cap: float) -> dict:
    spec = types.SimpleNamespace(prog="osworld", benchmark=osworld.SPEC.benchmark, title="t", hybrid=False, client_password="",
                                 planning=False, exact_task=False)
    args = types.SimpleNamespace(out=str(tmp_path / "out"), done_check="off", model="openai-computer-use",
                                 gemini_model="", max_cost_usd=cap)
    br.run_suite(spec, args, [{"domain": "d", "id": str(i)} for i in range(len(rows))], suite_size=len(rows),
                 model_id=None, env_factory=object, run_task=lambda env, task, **_: rows[int(task["id"])])
    (path,) = (tmp_path / "out").glob("osworld-*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _lost_task(tmp_path: Path, monkeypatch) -> dict:
    """One task whose only model call timed out once and then answered, through the real backend and ``run_one``."""
    client, _ = _client(monkeypatch, TIMEOUT, ANSWER)
    runs = tmp_path / "runs"

    def operon(cmd, **_):
        step = runs / "abc12345" / "step_1"
        step.mkdir(parents=True)
        Image.new("RGB", (64, 64), "white").save(step / "before.png")
        from tests.agent.backends.model_adapter.conftest import state

        async def one() -> None:
            await _backend(client).perceive(
                CaptureFrame(artifact_path=str(step / "before.png"), width=64, height=64), state())

        asyncio.run(one())
        return subprocess.CompletedProcess(cmd, 0, "Run abc12345 started", "")

    monkeypatch.setattr(br, "wait_for_desktop", lambda *a, **k: True)
    monkeypatch.setattr(br, "find_run_since", lambda *a, **k: "abc12345")
    env = types.SimpleNamespace(reset=lambda task_config: {}, evaluate=lambda: 1.0)
    return br.run_one(osworld.SPEC, env, {"domain": "d", "id": "i", "instruction": "x"}, {}, url=lambda: "u",
                      task_env=lambda url: {}, max_steps=1, timeout_s=5, python=None, runs_root=str(runs), settle_s=0,
                      logs_dir=None, run=operon, needs_state=False)


def test_a_lost_call_reaches_the_row_the_report_and_the_dashboard(tmp_path, monkeypatch) -> None:
    row = _lost_task(tmp_path, monkeypatch)
    assert (row["lost_calls"], row["usage"]["lost_calls"], row["usage"]["calls"]) == (1, 1, 2)
    assert row["cost_usd"] == pytest.approx(0.0028) and row["lost_call_max_usd"] > 0.2
    (retry,) = row["model_retries"]
    assert (retry["step"], retry["outcome"], retry["reason"]) == (1, "lost", "ReadTimeout")

    report = _suite(tmp_path, [row], cap=0)
    assert report["summary"]["lost_calls"] == 1 and report["summary"]["cost_usd"] == pytest.approx(0.0028)
    stored = prepare(report, {})
    assert stored["summary"]["lost_calls"] == 1 and stored["results"][0]["model_retries"] == row["model_retries"]
    assert "lost_calls" in _report_gaps("osworld", stored["summary"])
    assert not stored["config"].get("flagged", "").startswith("lost")  # the score stays comparable


@needs_node
def test_the_page_shows_a_lost_call_as_a_cost_that_is_too_low() -> None:
    found = _run("""
    state.runCosts = new Map();
    const r = (model, extra) => run("a", "20261215T000000Z", 5, 10, { model }, { cost_usd: 1, ...extra });
    const of = (x) => { const c = runCost(x); return [c.notes.model, c.missing.includes("model")]; };
    process.stdout.write(JSON.stringify([of(r("gpt-6.1-sol", { lost_calls: 1 })), of(r("gemini-x", { lost_calls: 2 })),
      of(r("gpt-6.1-sol", { lost_calls: 0 })), of(r("gpt-6.1-sol", {}))]));""")
    one, two, none, old = found
    assert one == ["1 call with no usage reported, cost not logged", True]
    assert two == ["2 calls with no usage reported, cost not logged", True]
    assert none == ["", False]
    assert "OpenAI's page" in old[0] and old[1] is True


def test_a_lost_call_makes_the_run_cap_stop_earlier(tmp_path) -> None:
    report = _suite(tmp_path, [_row(lost_calls=1, lost_call_max_usd=2.0), _row()], cap=1.0)
    assert len(report["results"]) == 1
    stop = report["budget_stop"]  # the known spend stays apart from what the lost call may have cost
    assert (stop["spent_usd"], stop["lost_call_max_usd"], stop["lost_calls"]) == (0.1, 2.0, 1)
    assert report["summary"]["cost_usd"] == 0.1  # what is known, never the guess


def test_the_other_runners_count_a_lost_call_against_their_caps(tmp_path) -> None:
    row = _row(lost_calls=1, lost_call_max_usd=2.0)
    assert sanity.counted_spend([row]) == pytest.approx(2.1)
    (tmp_path / "gemini").mkdir()
    (tmp_path / "gemini" / "sanity-1.json").write_text(json.dumps(
        {"complete": True, "summary": {"cost_usd": 0.1}, "results": [row]}), encoding="utf-8")
    assert sanity.spent_before(tmp_path) == pytest.approx(2.1)
    task = types.SimpleNamespace(cost_usd=0.1, judge_cost_usd=0.0, lost_call_max_usd=2.0, lost_calls=1)
    assert live_bench.spent_usd([task]) == pytest.approx(0.1)
    stop = live_bench.budget_stop([task], 2, 1.0)
    assert (stop["spent_usd"], stop["lost_call_max_usd"], stop["lost_calls"]) == (0.1, 2.0, 1)


async def test_a_grounding_cap_counts_a_lost_call(tmp_path, monkeypatch) -> None:
    client, _ = _client(monkeypatch, httpx.ReadTimeout("t"))
    image = tmp_path / "i.png"
    Image.new("RGB", (64, 64), "white").save(image)
    samples = [grounding.Sample(id=str(i), set="s", data_type="t", source="x", instruction="i", bbox=(0, 0, 1, 1),
                                image="i") for i in range(2)]
    dataset = types.SimpleNamespace(image=lambda sample: image.read_bytes())
    results, stopped = await grounding.run_samples(samples, dataset, lambda sample: _backend(client), tmp_path,
                                                   concurrency=1, max_cost_usd=0.5)
    assert len(results) == 1 and (stopped["spent_usd"], stopped["lost_calls"]) == (0, 3)
    assert stopped["lost_call_max_usd"] == pytest.approx(results[0].lost_call_max_usd)
    assert results[0].usage["lost_calls"] == 3 and results[0].cost_usd == 0


def test_an_old_report_imports_unchanged_and_a_hostile_one_is_cleaned() -> None:
    old = {"benchmark": osworld.SPEC.benchmark, "harness": "thin", "started_at": "20261215T000000Z", "model": "",
           "summary": {"tasks": 1, "passed": 1, "cost_usd": 0.1}, "results": [_row()], "tasks_planned": 1,
           "suite_size": 1, "complete": True}
    stored = prepare(old, {})
    assert "lost_calls" not in stored["summary"] and not {"lost_calls", "model_retries"} & set(stored["results"][0])
    bad = {"step": "1", "at": "rm -rf", "waited_s": float("nan"), "reason": "key <sk-1>", "outcome": "lost",
           "prompt": "secret"}
    hostile = {**old, "summary": {**old["summary"], "lost_calls": "many"}, "results": [_row(
        lost_calls=-1, lost_call_max_usd="x", model_retries=[bad, "text", {"outcome": "nonsense"}] + [bad] * 60)]}
    stored = prepare(hostile, {})
    result = stored["results"][0]
    assert "lost_calls" not in stored["summary"] and result["lost_call_max_usd"] is None
    assert len(result["model_retries"]) == 50 and "secret" not in json.dumps(result)
    assert result["model_retries"][0] == {"step": None, "at": None, "waited_s": None, "reason": None, "outcome": "lost"}


def test_a_cap_stop_and_its_alert_keep_the_known_spend_apart(capsys) -> None:
    report = {"benchmark": osworld.SPEC.benchmark, "harness": "thin", "started_at": "20261215T000000Z", "model": "",
              "summary": {"tasks": 1, "passed": 1, "cost_usd": 0.1}, "results": [_row()], "tasks_planned": 2,
              "suite_size": 2, "complete": True, "budget_stop": {
                  "limit_usd": 1, "spent_usd": 0.1, "tasks_run": 1, "tasks_planned": 2,
                  "lost_call_max_usd": 2.0, "lost_calls": 1}}
    sent: list[str] = []
    check_alerts(None, prepare(report, {}), sent.append)
    assert "(spent $0.10 plus up to $2.00 counted for 1 lost call)" in sent[0]
    assert br.lost_words({"lost_call_max_usd": "rm -rf", "lost_calls": "x"}) == ""
    # Mind2Web, WebArena and WebGames record a plain flag: the rows say what the lost calls may have cost.
    run = {"budget_stop": True}
    plain_budget_stop(run, {"cost_cap_usd": 1, "summary": {"cost_usd": 0.1}},
                      [_row(lost_calls=1, lost_call_max_usd=2.0)])
    assert (run["budget_stop"]["spent_usd"], run["budget_stop"]["lost_call_max_usd"]) == (0.1, 2.0)


def test_an_invalid_lost_field_of_a_row_is_dropped() -> None:
    report = {"benchmark": osworld.SPEC.benchmark, "harness": "thin", "started_at": "20261215T000000Z", "model": "",
              "summary": {"tasks": 1, "passed": 1, "cost_usd": 0.1}, "tasks_planned": 1, "suite_size": 1,
              "complete": True, "results": [_row(lost_calls="<b>", lost_call_max_usd=-1, model_retries="x")]}
    row = prepare(report, {})["results"][0]
    assert "lost_calls" not in row and row["lost_call_max_usd"] is None and row["model_retries"] == []


@pytest.mark.parametrize("cut", [{"status": "timed_out", "failure_cause": "timeout", "run_status": "running"},
                                 {"status": "error", "run_status": "pending"}])
def test_kan_535_the_suite_charges_a_task_cut_off_mid_call(tmp_path, cut: dict) -> None:
    report = _suite(tmp_path, [_row(**cut), _row()], cap=0.3)
    [row] = report["results"]
    assert (row["cost_usd"], row["lost_calls"], row["lost_call_max_usd"]) == (0.1, 1, 0.25)
    stop = report["budget_stop"]
    assert (stop["spent_usd"], stop["lost_call_max_usd"], stop["lost_calls"]) == (0.1, 0.25, 1)
    assert report["summary"]["lost_calls"] == 1 and report["summary"]["cost_usd"] == 0.1


@pytest.mark.parametrize(("had", "max_usd", "want"), [(2, 1.0, (3, 1.25)), (1, None, (2, 0.25))])
def test_kan_535_the_reserve_is_added_to_the_lost_calls_a_task_recorded(tmp_path, had, max_usd, want) -> None:
    row = _row(status="timed_out", lost_calls=had, lost_call_max_usd=max_usd)
    [saved] = _suite(tmp_path, [row], cap=0)["results"]
    assert (saved["lost_calls"], saved["lost_call_max_usd"]) == want


def _usage_report(rows_lost: list, summary: dict, bucket_lost: int | None = 0) -> dict:
    bucket = {"calls": 1, "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.1,
              **({} if bucket_lost is None else {"lost_calls": bucket_lost})}
    results = [{"usage": {**bucket, "by_model": {}, "by_kind": {}}, **({} if lost is None else {"lost_calls": lost})}
               for lost in rows_lost]
    return {"results": results, "summary": summary}


@pytest.mark.parametrize(("rows_lost", "bucket_lost", "want"),
                         [([1], 0, 1), ([1, 2], None, 3), ([None], 2, 2), ([None], None, None)])
def test_kan_535_the_dashboard_counts_from_the_usage_files_and_rows(rows_lost, bucket_lost, want) -> None:
    """A row also counts the call lost to a kill, which no usage file holds. The report's own total is not trusted."""
    report = _usage_report(rows_lost, {"lost_calls": 9}, bucket_lost)
    add_usage(report, None)
    assert report["summary"].get("lost_calls") == want


@pytest.mark.parametrize("hostile", ["many", [1], {"a": 1}, True, -3, float("nan")])
def test_kan_535_a_hostile_lost_count_does_not_fail_the_import(hostile) -> None:
    report = _usage_report([hostile, 3], {"lost_calls": hostile}, 1)
    add_usage(report, None)
    assert report["summary"]["lost_calls"] == 3


@pytest.mark.parametrize("ended", ["succeeded", "failed"])
def test_kan_535_a_run_that_had_ended_before_the_process_hung_is_not_charged(tmp_path, ended: str) -> None:
    [row] = _suite(tmp_path, [_row(status="timed_out", run_status=ended)], cap=0)["results"]
    assert "lost_calls" not in row and "lost_call_max_usd" not in row
    assert br.call_cut_off(row)  # sanity's own reserve keeps its rule


def test_the_full_list_totals_carry_lost_calls(tmp_path) -> None:
    listed = json.loads(osworld_full.LIST_FILE.read_text(encoding="utf-8"))
    task = listed["tasks"][0]
    identity = {"benchmark": osworld_full.SPEC.benchmark, "task_list_sha256": osworld_full.list_hash(listed["tasks"])}
    part = tmp_path / "part.json"
    part.write_text(json.dumps({**identity, "results": [{**_row("r1", lost_calls=2), "id": task["id"]}]}), "utf-8")
    assert osworld_full.merge([str(part)])["totals"]["lost_calls"] == 2


def test_the_sanity_reserve_is_named_apart_from_the_known_spend() -> None:
    stop = {"spent_usd": 0.06, "lost_call_max_usd": 2.0, "lost_calls": 1, **sanity.reserved(3)}
    assert br.lost_words(stop) == " plus up to $2.75 counted for 1 lost call and 3 cut-off tasks or runs"
    assert br.lost_words(sanity.reserved(1)) == " plus up to $0.25 counted for 1 cut-off task or run"
    assert sanity.reserved(0) == {}
