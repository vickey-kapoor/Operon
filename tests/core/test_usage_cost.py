"""Cost estimates from provider-reported token usage."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest
import yaml

from evals import bench_runner, live_bench
from evals.bench_runner import GEMINI_MODELS
from operon.api import run_usage
from operon.models import usage
from operon.models.catalog import catalog
from operon.models.usage import estimate_usage_cost


def test_gemini_cost_discounts_cached_prompt_tokens_and_bills_thinking_as_output() -> None:
    # Gemini's prompt count includes the cached tokens; thinking is billed as output.
    input_cost, output_cost, _ = estimate_usage_cost(
        provider="gemini",
        model="gemini-3.5-flash",
        input_tokens=10_000,
        output_tokens=100,
        cache_read_input_tokens=4_000,
        thoughts_tokens=400,
        on=date(2027, 1, 1),
    )
    assert input_cost == pytest.approx((6_000 * 1.5 + 4_000 * 0.15) / 1_000_000)
    assert output_cost == pytest.approx(500 * 7.5 / 1_000_000)


@pytest.mark.parametrize("model", ["gemini-3.5-flash", "gemini-3-flash-preview", "gemini-2.5-flash"])
def test_current_gemini_models_are_priced(model) -> None:
    assert estimate_usage_cost(provider="gemini", model=model, input_tokens=1, output_tokens=1)[2] is not None


def test_an_unknown_model_has_no_estimate() -> None:
    assert estimate_usage_cost(provider="gemini", model="gemini-x", input_tokens=1, output_tokens=1) == (None, None, None)
    # Usage files from older runs of other providers stay readable but are not priced.
    assert estimate_usage_cost(provider="anthropic", model="gemini-3.5-flash", input_tokens=1, output_tokens=1) == (None, None, None)


def test_kan_361_newest_models_are_priced(monkeypatch) -> None:
    monkeypatch.setattr(usage, "price_date", lambda: date(2026, 12, 31))
    # Anthropic: $8 in, $40 out, $0.20 cache read, 5-minute cache write at 1.25x input (checked 2026-12-16).
    fable = estimate_usage_cost(provider="anthropic", model="claude-fable-5-2", input_tokens=1_000_000,
                                output_tokens=1_000_000, cache_read_input_tokens=1_000_000, cache_creation_input_tokens=1_000_000)
    assert fable[2] == pytest.approx(8 + 40 + 0.20 + 8 * 1.25)
    flash = estimate_usage_cost(provider="gemini", model="gemini-3.8-flash", input_tokens=1_000_000, output_tokens=1_000_000)
    assert flash[2] == pytest.approx(0.75 + 3.75)  # intro price, through 2026-12-31
    carbon = estimate_usage_cost(provider="gemini", model="gemini-4-carbon", input_tokens=1_000_000, output_tokens=1_000_000)
    assert carbon[2] == pytest.approx(4 + 20)


def test_sonnet_5_5_cache_reads_bill_at_ten_cents() -> None:
    """KAN-651: $0.10 per million since 2026-10-07; the other Sonnet 5.5 rates and Sonnet 5 did not change."""
    def cost(model: str, **tokens: int) -> float | None:
        counts = {"input_tokens": 0, "output_tokens": 0, **tokens}
        return estimate_usage_cost(provider="anthropic", model=model, **counts)[2]

    assert cost("claude-sonnet-5-5", cache_read_input_tokens=1_000_000) == pytest.approx(0.10)
    assert cost("claude-sonnet-5-5", input_tokens=1_000_000) == pytest.approx(2)
    assert cost("claude-sonnet-5-5", cache_creation_input_tokens=1_000_000) == pytest.approx(2.5)
    assert cost("claude-sonnet-5-5", output_tokens=1_000_000) == pytest.approx(10)
    assert cost("claude-sonnet-5", cache_read_input_tokens=1_000_000) == pytest.approx(0.20)


def test_every_gemini_model_the_osworld_runner_or_workflow_accepts_is_priced() -> None:
    """KAN-361: an allowed Gemini model with no price would report $0 and never trip the cost cap."""
    workflow = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "osworld-bench.yml"
    text = workflow.read_text(encoding="utf-8")
    options = yaml.safe_load(text)[True]["workflow_dispatch"]["inputs"]["gemini_model"]["options"]
    case_lists = re.findall(r'case "\$OSWORLD_GEMINI_MODEL" in \(([^)]*)\)', text)
    assert len(case_lists) == 1, f"the check job's allow-list must be found, got {len(case_lists)}"
    accepted = set(GEMINI_MODELS) | set(options)
    for allowed in case_lists:
        accepted |= {m.strip() for m in allowed.split("|") if m.strip() not in ("", '""')}
    assert {"gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.8-flash", "gemini-4-carbon"} <= accepted
    for name in ("osworld-v2-bench.yml", "waa-bench.yml", "osworld-full-bench.yml"):  # KAN-511, KAN-524
        split = (workflow.parent / name).read_text(encoding="utf-8")
        accepted |= set(yaml.safe_load(split)[True]["workflow_dispatch"]["inputs"]["gemini_model"]["options"])
        split_lists = re.findall(r'case "\$OSWORLD_GEMINI_MODEL" in \(([^)]*)\)', split)
        assert split_lists, f"{name}'s Gemini allow-list must be found"
        for allowed in split_lists:
            accepted |= {m.strip() for m in allowed.split("|") if m.strip() not in ("", '""')}
    mind2web = (workflow.parent / "mind2web.yml").read_text(encoding="utf-8")
    m2w_lists = re.findall(r'case "\$MIND2WEB_GEMINI_MODEL" in \(([^)]*)\)', mind2web)
    assert m2w_lists, "mind2web.yml's Gemini allow-list must be found"
    for allowed in m2w_lists:
        accepted |= {m.strip() for m in allowed.split("|") if m.strip() not in ("", '""')}
    webarena = (workflow.parent / "webarena.yml").read_text(encoding="utf-8")
    wa_lists = re.findall(r'case "\$GEMINI_MODEL_ID" in \(([^)]*)\)', webarena)
    assert wa_lists, "webarena.yml's Gemini allow-list must be found"
    for allowed in wa_lists:
        accepted |= {m.strip() for m in allowed.split("|") if m.strip() not in ("", '""')}
    for other in ("webgames.yml", "vpi-bench.yml"):
        lists = re.findall(r'case "\$GEMINI_MODEL_ID" in \(([^)]*)\)', (workflow.parent / other).read_text(encoding="utf-8"))
        assert lists, f"{other}'s Gemini allow-list must be found"
        for allowed in lists:
            accepted |= {m.strip() for m in allowed.split("|") if m.strip() not in ("", '""')}
    for model in sorted(accepted):
        cost = estimate_usage_cost(provider="gemini", model=model, input_tokens=1, output_tokens=1)[2]
        assert cost is not None, f"{model} is accepted by a benchmark runner but has no price in models.yaml (add the model there)"


def _dec_15_bill(model: str, **kw) -> float:
    # Token counts from Google's bill for the Dec 15 run (KAN-510). The prompt count includes the cached tokens.
    total = estimate_usage_cost(provider="gemini", model=model, input_tokens=2_102_147 + 8_353_036,
                                cache_read_input_tokens=8_353_036, output_tokens=111_258, **kw)[2]
    assert total is not None
    return total


@pytest.mark.parametrize("model", ["gemini-3.6-flash", "gemini-3.5-flash"])
def test_kan_510_the_dec_15_bill_at_the_2026_and_2027_prices(model: str) -> None:
    at_2026 = _dec_15_bill(model, on=date(2026, 12, 15))
    assert at_2026 == pytest.approx((2_102_147 * 0.75 + 8_353_036 * 0.075 + 111_258 * 3.75) / 1_000_000)
    assert round(at_2026, 2) == 2.62
    assert _dec_15_bill(model, on=date(2027, 1, 1)) == pytest.approx(
        (2_102_147 * 1.50 + 8_353_036 * 0.15 + 111_258 * 7.50) / 1_000_000)


@pytest.mark.parametrize("model", ["gemini-3.6-flash", "gemini-3.8-flash"])
def test_kan_510_the_price_changes_on_new_year_in_a_running_process(monkeypatch, model) -> None:
    catalog()  # built and cached before the clock moves
    def cost() -> float | None:
        # The prompt count includes the cached tokens: 1M fresh and 1M cached.
        return estimate_usage_cost(provider="gemini", model=model, input_tokens=2_000_000,
                                   output_tokens=1_000_000, cache_read_input_tokens=1_000_000)[2]

    monkeypatch.setattr(usage, "price_date", lambda: date(2026, 12, 31))
    assert cost() == pytest.approx(0.75 + 3.75 + 0.075)
    monkeypatch.setattr(usage, "price_date", lambda: date(2027, 1, 1))
    assert cost() == pytest.approx(1.50 + 7.50 + 0.15)


def test_kan_510_the_price_date_is_the_utc_date(monkeypatch) -> None:
    from datetime import datetime, timezone

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            # 2026-12-31 20:00 in Chicago is already 2027 in UTC.
            moment = datetime(2027, 1, 1, 2, 0, tzinfo=timezone.utc)
            return moment if tz is timezone.utc else datetime(2026, 12, 31, 20, 0)

    monkeypatch.setattr(usage, "datetime", Clock)
    assert usage.price_date() == date(2027, 1, 1)


def test_kan_510_a_run_over_new_year_keeps_each_call_at_its_own_days_price(tmp_path, monkeypatch) -> None:
    """The totals the benchmark cost caps read are sums of the saved costs: nothing is priced again when read."""
    step_costs = []
    for index, day in enumerate((date(2026, 12, 31), date(2027, 1, 1)), start=1):
        monkeypatch.setattr(usage, "price_date", lambda day=day: day)
        input_cost, output_cost, total = estimate_usage_cost(provider="gemini", model="gemini-3.6-flash",
                                                             input_tokens=1_000_000, output_tokens=1_000_000)
        step = tmp_path / "run-1" / f"step_{index}"
        step.mkdir(parents=True)
        # A file every total below counts in every step folder, logged or not.
        (step / "intent_check_usage.json").write_text(usage.ModelUsage(
            provider="gemini", model="gemini-3.6-flash", request_kind="intent_check", input_tokens=1_000_000,
            output_tokens=1_000_000, input_cost_usd=input_cost, output_cost_usd=output_cost,
            estimated_cost_usd=total).model_dump_json(), encoding="utf-8")
        step_costs.append(total)
    assert step_costs == [pytest.approx(0.75 + 3.75), pytest.approx(1.50 + 7.50)]

    # Read on a later day, at the 2027 price: the 2026 call keeps its 2026 cost.
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(run_usage, "runs_dir", lambda: tmp_path)
    assert bench_runner.run_cost("run-1", tmp_path) == pytest.approx(13.5)  # OSWorld, WAA, Mind2Web, WebArena
    assert live_bench.run_usage("run-1")["cost_usd"] == pytest.approx(13.5)
    assert run_usage.summarize_run_usage("run-1").estimated_cost_usd == pytest.approx(13.5)
