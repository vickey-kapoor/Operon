"""KAN-546: Operon runs each lab's newest cheap model by default, and prices their long-context tiers. Offline."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
import yaml

from evals import bench_runner, grounding, live_bench, sanity
from operon.agent.backends.model_adapter.registry import (
    ModelRegistryError,
    load_registry,
)
from operon.agent.backends.model_adapter.transports import OpenAIResponsesClient
from operon.api import runtime_config
from operon.clients.anthropic import thinking_off_fields
from operon.clients.anthropic_computer_use import AnthropicComputerUseHttpClient
from operon.core.settings import Settings
from operon.models.catalog import catalog
from operon.models.usage import estimate_usage_cost

REPO = Path(__file__).resolve().parents[2]
LITE, HAIKU, LUNA = "gemini-3.5-flash-lite", "claude-haiku-5-5", "gpt-6-luna"
ACTING = ("gemini_model", "desktop_model", "browser_model", "done_check_model", "intent_check_model", "lesson_model")


def test_every_acting_default_is_the_new_cheap_model(monkeypatch) -> None:
    for name in ("GEMINI_MODEL", *(f"OPERON_{field.upper()}" for field in (*ACTING[1:], "subtask_planner_model"))):
        monkeypatch.delenv(name, raising=False)
    for settings in (Settings(), Settings.from_env({})):
        assert {field: getattr(settings, field) for field in ACTING} == dict.fromkeys(ACTING, LITE)
        assert settings.subtask_planner_model == HAIKU
    assert runtime_config._DEFAULT_MODEL == LITE
    assert (bench_runner.DONE_CHECK_MODEL, bench_runner.INTENT_CHECK_MODEL,
            bench_runner.LESSON_MODEL) == (LITE,) * 3
    assert bench_runner.SUBTASK_PLANNER_MODEL == HAIKU and bench_runner.DEFAULT_GEMINI_MODEL == LITE
    monkeypatch.delenv("OPERON_BROWSER_MODEL", raising=False)
    assert grounding._default_model() == LITE


def test_the_graders_keep_their_models() -> None:
    from evals import mind2web

    assert live_bench.DEFAULT_MODEL == LITE
    assert live_bench.DEFAULT_JUDGE_MODEL == "gemini-3.6-flash"
    assert mind2web.GRADER_MODEL == LUNA
    assert '"gemini-3.6-flash"' in (REPO / "evals" / "judge_check.py").read_text(encoding="utf-8")


def test_the_three_models_are_offered_and_priced() -> None:
    cat = catalog()
    assert cat.default_gemini == LITE
    assert cat.osworld_gemini[LITE] == "Gemini 3.5 Flash-Lite" and "gemini-3.6-flash" in cat.osworld_gemini
    assert cat.osworld_profiles[HAIKU] == "Claude Haiku 5.5" and cat.osworld_profiles[LUNA] == "GPT-6 Luna"
    profiles = load_registry()
    assert (profiles[HAIKU].adapter, profiles[HAIKU].effort) == ("claude_native", "low")
    assert (profiles[LUNA].adapter, profiles[LUNA].model) == ("openai_native", LUNA)
    assert profiles[LUNA].image == profiles["gpt-6.2-sol"].image
    assert set(bench_runner.PLANNER_MODELS) >= {HAIKU}
    # Mind2Web prices its grader from the generated file.
    row = json.loads(bench_runner.PRICES_FILE.read_text(encoding="utf-8"))["models"][LUNA]
    assert row == {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125}
    # The dashboard: a run of the old default stays plain "Gemini", every other Gemini model has its own name.
    names = re.search(r"const GEMINI_NAMES = (\{.*?\n\});", (REPO / "dashboard" / "models.js").read_text(encoding="utf-8"),
                      re.S).group(1)
    assert LITE in names and "gemini-3.6-flash" not in names


@pytest.mark.parametrize(("tokens", "rates"), [
    (100_000, (0.10, 0.01, 0.125, 0.50)),
    (100_001, (0.50, 0.05, 0.625, 2.50)),
])
def test_haiku_prices_the_whole_request_by_its_total_prompt(tokens: int, rates: tuple[float, ...]) -> None:
    rate_in, rate_read, rate_write, rate_out = rates
    fresh, written = tokens - 60_000 - 30_000, 30_000  # the tier counts cache reads and writes too
    input_cost, output_cost, total = estimate_usage_cost(
        provider="anthropic", model=HAIKU, input_tokens=fresh, output_tokens=1000,
        cache_read_input_tokens=60_000, cache_creation_input_tokens=written,
    )
    assert input_cost == pytest.approx((fresh * rate_in + 60_000 * rate_read + written * rate_write) / 1e6)
    assert output_cost == pytest.approx(1000 * rate_out / 1e6)
    assert total == pytest.approx(input_cost + output_cost)


def _luna(**replies) -> OpenAIResponsesClient:
    return OpenAIResponsesClient(load_registry()[LUNA], retry_backoff_seconds=0.0, **replies)


@pytest.mark.parametrize(("tokens", "rates"), [
    (272_000, (0.10, 0.01, 0.125, 0.50)),
    (272_001, (0.20, 0.02, 0.25, 0.75)),
])
def test_luna_prices_the_whole_request_by_its_input_count(tokens: int, rates: tuple[float, ...]) -> None:
    rate_in, rate_read, rate_write, rate_out = rates
    usage = _luna()._usage({"input_tokens": tokens, "output_tokens": 1000, "input_tokens_details": {
        "cached_tokens": 200_000, "cache_write_tokens": 1000}})
    fresh = tokens - 201_000
    assert usage.input_cost_usd == pytest.approx((fresh * rate_in + 200_000 * rate_read + 1000 * rate_write) / 1e6)
    assert usage.output_cost_usd == pytest.approx(1000 * rate_out / 1e6)


@pytest.mark.parametrize(("estimate", "rate_in", "rate_out"), [(272_000, 0.125, 0.50), (272_001, 0.25, 0.75)])
def test_a_lost_luna_call_is_reserved_at_its_estimated_tier(estimate: int, rate_in: float, rate_out: float) -> None:
    client = _luna()
    client._attempts, client._sent_input_estimate = [{"outcome": "lost"}], estimate
    spent = client._spent([])
    assert spent is not None
    assert spent.lost_call_max_usd == pytest.approx((25_000 * rate_out + estimate * rate_in) / 1e6)


async def test_the_luna_request_body(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "r1", "usage": {"input_tokens": 1, "output_tokens": 1}, "output": []})

    client = _luna(transport=httpx.MockTransport(handler))
    await client.create(input_items=[], tools=[{"type": "computer"}], previous_response_id=None)
    assert seen[0] == {"model": LUNA, "tools": [{"type": "computer"}], "input": [], "max_output_tokens": 25_000}


def test_the_haiku_request_bodies() -> None:
    profile = load_registry()[HAIKU]
    client = AnthropicComputerUseHttpClient(model=profile.model, effort=profile.effort, zoom=False)
    payload = client.build_payload(system="s", messages=[])
    assert payload["model"] == HAIKU and payload["output_config"] == {"effort": "low"}
    assert payload["tools"][0]["type"] == "computer_toolset_20260801" and payload["fallbacks"] == "default"
    assert "thinking" not in payload
    assert thinking_off_fields(HAIKU) == {"thinking": {"type": "disabled"}}


@pytest.mark.parametrize("entry", [
    {"adapter": "openai_compat", "model": "m", "pricing": {"long_context": {
        "above_input_tokens": 1, "input_per_mtok": 1, "cached_input_per_mtok": 1, "output_per_mtok": 1}}},
    # An OpenAI profile whose base rates charge for cache writes must price them in the long tier too.
    {"adapter": "openai_native", "model": "m", "pricing": {
        "input_per_mtok": 1, "output_per_mtok": 1, "cached_input_per_mtok": 1, "cache_write_per_mtok": 1,
        "long_context": {"above_input_tokens": 1, "input_per_mtok": 1, "cached_input_per_mtok": 1,
                         "output_per_mtok": 1}}},
])
def test_a_long_context_tier_nothing_would_read_right_is_refused(tmp_path: Path, entry: dict) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"p": entry}), encoding="utf-8")
    with pytest.raises(ModelRegistryError, match="invalid"):
        load_registry(path)


def test_the_sanity_test_runs_the_new_models() -> None:
    assert sanity.MODELS == {"gemini": "", "claude": HAIKU, "gpt": LUNA}
    text = (REPO / ".github" / "workflows" / "sanity.yml").read_text(encoding="utf-8")
    assert f"--model {HAIKU} " in text and f"--model {LUNA} " in text


MODEL_WORKFLOWS = ("osworld-bench", "osworld-full-bench", "osworld-v2-bench", "mind2web", "webarena", "webgames",
                   "vpi-bench", "waa-bench")


@pytest.mark.parametrize("name", MODEL_WORKFLOWS)
def test_each_benchmark_workflow_offers_the_three(name: str) -> None:
    text = (REPO / ".github" / "workflows" / f"{name}.yml").read_text(encoding="utf-8")
    model = "MIND2WEB_MODEL" if name == "mind2web" else "MODEL"  # KAN-408: Mind2Web's own name
    allowed = [line for line in text.splitlines() if f'case "${model}" in' in line]
    assert allowed and all(HAIKU in line and LUNA in line for line in allowed)
    gemini = [line for line in text.splitlines() if re.search(r'case "\$\w*GEMINI_MODEL\w*" in', line)]
    assert gemini and all(f"| {LITE} " in line or f"({LITE} " in line or f'"" | {LITE}' in line for line in gemini)
    assert f"default: {LITE}" in text or f'default: "{LITE}"' in text
    assert "|| 'gemini-3.6-flash'" not in text and '!= gemini-3.6-flash' not in text


def test_the_other_workflows_default_to_the_lite_model() -> None:
    for name in ("benchmark", "grounding"):
        text = (REPO / ".github" / "workflows" / f"{name}.yml").read_text(encoding="utf-8")
        assert LITE in text and "|| 'gemini-3.6-flash'" not in text


def test_a_run_of_the_new_default_is_named_in_chat_and_on_the_page() -> None:
    from evals import mind2web
    from tests.evals.test_dashboard_brief import _run

    assert mind2web.model_label("", "") == "Gemini 3.5 Flash-Lite"
    family = "familyName({ config: { backend: 'computer_use', model: '%s' } })"
    assert _run(family % LITE) == "Gemini 3.5 Flash-Lite"
    assert _run(family % "gemini-3.6-flash") == _run(family % "gemini-3.5-flash") == "Gemini"
    assert _run("familyName({ config: {} })") == "Gemini"
