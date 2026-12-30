"""One-shot planner (KAN-112): offline, scripted client."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from operon.agent.loop import AgentLoop
from operon.agent.planner import make_plan, parse_plan, plan_hint


class FakeClient:
    def __init__(self, raw=None, error=None):
        self.raw, self.error, self.prompts = raw, error, []

    async def generate_policy(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.raw

    def latest_usage(self):
        return None


def test_parse_plan_cleans_and_caps():
    raw = json.dumps({"steps": ["  Open   the app ", "", 7, "x" * 500] + ["s"] * 20})
    steps = parse_plan(raw)
    assert steps[0] == "Open the app"
    assert len(steps) == 8
    assert all(len(s) <= 160 for s in steps)


def test_parse_plan_rejects_garbage():
    assert parse_plan("not json") == []
    assert parse_plan('{"steps": "go"}') == []
    assert parse_plan("[1,2]") == []


def test_plan_hint_numbers_steps():
    hint = plan_hint(["Open it", "Type hello"])
    assert "1. Open it; 2. Type hello" in hint and "guide, not an order" in hint


def test_make_plan_happy_path_and_prompt_has_only_the_task():
    client = FakeClient(json.dumps({"steps": ["Open editor", "Type hello", "Check it shows hello"]}))
    steps, _ = asyncio.run(make_plan(client, "type hello in a text editor"))
    assert len(steps) == 3
    assert "type hello in a text editor" in client.prompts[0]


def test_make_plan_failures_give_no_plan():
    assert asyncio.run(make_plan(FakeClient(error=RuntimeError("boom")), "task"))[0] == []
    assert asyncio.run(make_plan(FakeClient('{"steps": ["only one"]}'), "task"))[0] == []
    assert asyncio.run(make_plan(None, "task"))[0] == []
    assert asyncio.run(make_plan(FakeClient("{}"), "  "))[0] == []


def _loop(tmp_path, client):
    loop = AgentLoop.__new__(AgentLoop)
    loop.planner_client = client
    loop.perception_service = MagicMock()
    loop.run_store = SimpleNamespace(root_dir=tmp_path)
    loop._recovered = MagicMock()
    loop._runs = {}
    return loop


def _flag(monkeypatch, on):
    monkeypatch.setattr("operon.agent.loop.get_settings", lambda: SimpleNamespace(planner=on, planner_model="m", subtask_planner=False))


def test_write_plan_off_does_nothing(monkeypatch, tmp_path):
    _flag(monkeypatch, False)
    client = FakeClient("{}")
    loop = _loop(tmp_path, client)
    asyncio.run(loop._write_plan(SimpleNamespace(run_id="r1", intent="t")))
    assert not client.prompts
    loop.perception_service.add_advisory_hints.assert_not_called()


def test_write_plan_on_adds_hint_and_saves_file(monkeypatch, tmp_path):
    _flag(monkeypatch, True)
    loop = _loop(tmp_path, FakeClient(json.dumps({"steps": ["Open it", "Type hello"]})))
    asyncio.run(loop._write_plan(SimpleNamespace(run_id="r1", intent="t")))
    args, kwargs = loop.perception_service.add_advisory_hints.call_args
    assert "1. Open it" in args[0][0] and kwargs == {"source": "planner", "run_id": "r1"}
    saved = json.loads((tmp_path / "r1" / "plan.json").read_text())
    assert saved["steps"] == ["Open it", "Type hello"] and saved["model"] == "m"


def test_write_plan_failure_never_raises(monkeypatch, tmp_path):
    _flag(monkeypatch, True)
    loop = _loop(tmp_path, FakeClient(error=RuntimeError("down")))
    asyncio.run(loop._write_plan(SimpleNamespace(run_id="r1", intent="t")))
    loop.perception_service.add_advisory_hints.assert_not_called()


def test_flash_lite_default_is_priced():
    from operon.models.usage import estimate_usage_cost

    _, _, total = estimate_usage_cost(
        provider="gemini", model="gemini-3.5-flash-lite", input_tokens=1000, output_tokens=200
    )
    assert total is not None and total > 0


def test_write_plan_slow_model_times_out_without_failing(monkeypatch, tmp_path):
    import operon.agent.loop as loop_mod

    _flag(monkeypatch, True)
    monkeypatch.setattr(loop_mod, "PLANNER_DEADLINE_S", 0.05)

    class Slow(FakeClient):
        async def generate_policy(self, prompt):
            await asyncio.sleep(5)

    loop = _loop(tmp_path, Slow("{}"))
    asyncio.run(loop._write_plan(SimpleNamespace(run_id="r1", intent="t")))
    loop.perception_service.add_advisory_hints.assert_not_called()
    loop._recovered.assert_not_called()


def test_planner_usage_is_counted_in_run_cost(monkeypatch, tmp_path):
    from operon.models.usage import ModelUsage

    class Priced(FakeClient):
        def latest_usage(self):
            return ModelUsage(provider="gemini", model="gemini-3.5-flash-lite", request_kind="text", input_tokens=100,
                              output_tokens=20, estimated_cost_usd=0.001)

    _flag(monkeypatch, True)
    loop = _loop(tmp_path, Priced(json.dumps({"steps": ["a", "b"]})))
    asyncio.run(loop._write_plan(SimpleNamespace(run_id="r1", intent="t")))
    assert (tmp_path / "r1" / "planner_usage.json").exists()

    import evals.live_bench as lb

    monkeypatch.setattr(lb, "_run_dir", lambda run_id: tmp_path / run_id)
    usage = lb.run_usage("r1")
    assert usage["input_tokens"] == 100 and usage["cost_usd"] == 0.001


def test_the_planner_is_told_about_given_files(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    _flag(monkeypatch, True)
    client = FakeClient("{}")
    record = SimpleNamespace(run_id="r1", intent="sum it", task_files=["/r/files/sales.csv"], work_folder=None)
    asyncio.run(_loop(tmp_path, client)._write_plan(record))
    assert 'sum it The person gave this task these files: "sales.csv".' in client.prompts[0]
    assert record.intent == "sum it"


def _priced():
    from operon.models.usage import ModelUsage

    return ModelUsage(provider="gemini", model="gemini-3.5-flash-lite", request_kind="text", input_tokens=100,
                      output_tokens=20, estimated_cost_usd=0.001)


def _run_total(monkeypatch, tmp_path, run_id="r1"):
    from operon.api import run_usage

    monkeypatch.setattr(run_usage, "_runs_root", lambda: tmp_path)
    monkeypatch.setattr(run_usage, "load_run_replay", lambda run_id, root_dir: [])
    total = run_usage.summarize_run_usage(run_id)
    return total.steps_without_usage, run_usage.known_cost(total, 8)


class _Hangs(FakeClient):
    async def generate_policy(self, prompt):
        await asyncio.sleep(5)


@pytest.mark.parametrize("client", [
    _Hangs(),
    FakeClient(error=RuntimeError("down")),
    FakeClient(json.dumps({"steps": ["a", "b"]})),  # a reply without usage
])
def test_a_plan_call_with_no_usage_reads_as_unknown_cost(monkeypatch, tmp_path, client):
    import operon.agent.loop as loop_mod

    _flag(monkeypatch, True)
    monkeypatch.setattr(loop_mod, "PLANNER_DEADLINE_S", 0.05)
    asyncio.run(_loop(tmp_path, client)._write_plan(SimpleNamespace(run_id="r1", intent="t")))
    assert (tmp_path / "r1" / "planner_raw.txt").read_text(encoding="utf-8").startswith("(no answer: ")
    assert not (tmp_path / "r1" / "planner_usage.json").exists()
    assert _run_total(monkeypatch, tmp_path) == (1, None)


def test_a_stop_during_the_plan_call_is_saved_as_a_cost_gap(monkeypatch, tmp_path):
    _flag(monkeypatch, True)
    loop = _loop(tmp_path, FakeClient(error=asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(loop._write_plan(SimpleNamespace(run_id="r1", intent="t")))
    assert _run_total(monkeypatch, tmp_path) == (1, None)


def test_a_billed_plan_call_that_raised_keeps_its_cost(monkeypatch, tmp_path):
    class Billed(FakeClient):
        usage = None

        async def generate_policy(self, prompt):
            self.usage = _priced()
            raise RuntimeError("no text")

        def latest_usage(self):
            return self.usage

    _flag(monkeypatch, True)
    asyncio.run(_loop(tmp_path, Billed())._write_plan(SimpleNamespace(run_id="r1", intent="t")))
    assert not (tmp_path / "r1" / "planner_raw.txt").exists()
    assert _run_total(monkeypatch, tmp_path) == (0, 0.001)


def test_no_plan_call_leaves_no_cost_gap(monkeypatch, tmp_path):
    _flag(monkeypatch, True)
    client = FakeClient("{}")
    asyncio.run(_loop(tmp_path, client)._write_plan(SimpleNamespace(run_id="r1", intent="  ")))
    assert not client.prompts and not (tmp_path / "r1").exists()
