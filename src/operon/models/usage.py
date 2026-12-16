"""Schemas and helpers for model usage and cost estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from operon.models.common import StrictModel

ModelProvider = Literal["gemini", "anthropic", "openai", "openai_compat"]


class ModelUsage(StrictModel):
    """Captured provider-reported usage for one model request."""

    provider: ModelProvider
    model: str = Field(min_length=1)
    request_kind: str = Field(min_length=1)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cache_creation_input_tokens: int | None = Field(default=None, ge=0)
    cache_read_input_tokens: int | None = Field(default=None, ge=0)
    thoughts_tokens: int | None = Field(default=None, ge=0)
    input_cost_usd: float | None = Field(default=None, ge=0)
    output_cost_usd: float | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)


class UsageAggregate(StrictModel):
    """Aggregated usage across one run or many runs."""

    request_count: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cache_creation_input_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0)
    # Calls the cost above could not count (KAN-177): a step with a saved model response but no usage
    # file, and a usage file that could not be read.
    steps_without_usage: int = Field(default=0, ge=0)
    unreadable_usage_files: int = Field(default=0, ge=0)
    by_model: dict[str, "UsageAggregate"] = Field(default_factory=dict)


# The first words of a step's prompt file when the backend made no model call (it ran calls the
# person approved): that step's saved answer rightly has no usage file.
NO_MODEL_CALL = "No model call"


def step_missing_usage(step: Path) -> bool:
    """A step folder with a saved model response (``<name>_raw.*``) but no ``<name>_usage.json``,
    so its cost is missing from a run's total (KAN-177). Steps that made no model call do not count."""
    for name in {raw.name.split("_raw.", 1)[0] for raw in step.glob("*_raw.*")}:
        if (step / f"{name}_usage.json").exists():
            continue
        try:
            with (step / f"{name}_prompt.txt").open(encoding="utf-8") as handle:
                if handle.read(len(NO_MODEL_CALL)) == NO_MODEL_CALL:
                    continue
        except OSError:
            pass
        return True
    return False


# List prices in USD per million tokens: (input, output, cache read). Anthropic
# cache writes (5-minute TTL) bill at 1.25x input; Gemini bills thinking tokens as
# output. Checked 2026-12-16; update when providers change their prices.
# OpenAI has no table here: its cost comes from the pricing line of the profile in models.yaml.
_ANTHROPIC_PRICES: dict[str, tuple[float, float, float]] = {
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-fable-5-1": (10.0, 50.0, 0.25),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.20),
    "claude-sonnet-5": (2.0, 10.0, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
_ANTHROPIC_CACHE_WRITE_MULTIPLIER = 1.25
_GEMINI_PRICES: dict[str, tuple[float, float, float]] = {
    "gemini-4-carbon": (4.00, 20.00, 0.20),
    # Google's INTRO price, through 2026-12-31 (checked 2026-12-16). From 2027-01-01 it is 1.50 / 7.50 / 0.15:
    # recheck before merge and after that date.
    "gemini-3.8-flash": (0.75, 3.75, 0.075),
    "gemini-3.5-flash": (1.50, 9.00, 0.15),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03),
    "gemini-3-flash-preview": (0.50, 3.00, 0.05),
    "gemini-2.5-flash": (0.30, 2.50, 0.03),
    "gemini-2.5-computer-use-preview-10-2025": (1.25, 10.00, 0.125),
}


def estimate_usage_cost(
    *,
    provider: ModelProvider,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_creation_input_tokens: int | None = None,
    cache_read_input_tokens: int | None = None,
    thoughts_tokens: int | None = None,
) -> tuple[float | None, float | None, float | None]:
    """Estimate (input, output, total) cost in USD from list prices.

    Token fields are as each provider reports them. Anthropic's ``input_tokens``
    excludes cache reads and writes, which bill at their own rates. Gemini's
    prompt count includes cached tokens, and its candidate count excludes the
    thinking tokens, which bill as output.
    """
    prices = (_ANTHROPIC_PRICES if provider == "anthropic" else _GEMINI_PRICES).get(model.strip().lower())
    if prices is None:
        return None, None, None
    input_rate, output_rate, cache_read_rate = prices
    cached = cache_read_input_tokens or 0
    if input_tokens is None and not cached and not cache_creation_input_tokens:
        input_cost = None
    elif provider == "anthropic":
        input_cost = (
            (input_tokens or 0) * input_rate
            + (cache_creation_input_tokens or 0) * input_rate * _ANTHROPIC_CACHE_WRITE_MULTIPLIER
            + cached * cache_read_rate
        ) / 1_000_000
    else:
        uncached = max(0, (input_tokens or 0) - cached)
        input_cost = (uncached * input_rate + cached * cache_read_rate) / 1_000_000
    if output_tokens is None and not thoughts_tokens:
        output_cost = None
    else:
        billed_output = (output_tokens or 0) + (thoughts_tokens or 0 if provider == "gemini" else 0)
        output_cost = billed_output * output_rate / 1_000_000
    if input_cost is None and output_cost is None:
        return None, None, None
    total_cost = round((input_cost or 0.0) + (output_cost or 0.0), 8)
    return (
        None if input_cost is None else round(input_cost, 8),
        None if output_cost is None else round(output_cost, 8),
        total_cost,
    )
