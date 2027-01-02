"""Schemas and helpers for model usage and cost estimation."""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field

from operon.models.common import StrictModel

logger = logging.getLogger(__name__)

ModelProvider = Literal["gemini", "anthropic", "openai", "openai_compat"]


class ModelUsage(StrictModel):
    """Captured provider-reported usage for one model request, or the sum of several (``request_count``)."""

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
    # The billed requests summed into this record (zoom turns, retries). Whatever merges records adds it (KAN-521).
    request_count: int = Field(default=1, ge=1)
    # KAN-543: requests that may have reached the provider and returned no usage, and the most they can have cost.
    # None: this client does not track them, which is not the same as 0. OpenAI's Responses, Anthropic, both Gemini
    # clients (computer use and text-only) and the open-weight (OpenAI-compatible) client do.
    # ``request_count`` counts them too; ``lost_call_max_usd`` is for spending caps only, never part of the cost.
    lost_calls: int | None = Field(default=None, ge=0)
    lost_call_max_usd: float | None = Field(default=None, ge=0)
    # KAN-708: billed requests a model other than ``model`` answered (a provider's fallback), by that model's id.
    answered_by: dict[str, int] | None = Field(default=None, exclude_if=lambda v: v is None)


class UsageAggregate(StrictModel):
    """Aggregated usage across one run or many runs."""

    request_count: int = Field(default=0, ge=0)
    lost_calls: int | None = Field(default=None, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    cache_creation_input_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0)
    # Calls the cost above could not count (KAN-177): a step with a saved model response but no usage
    # file, a usage file that could not be read, and a call with no known price (KAN-597).
    steps_without_usage: int = Field(default=0, ge=0)
    unreadable_usage_files: int = Field(default=0, ge=0)
    unpriced_calls: int = Field(default=0, ge=0)
    by_model: dict[str, "UsageAggregate"] = Field(default_factory=dict)


_SUMMED_FIELDS = (
    "input_tokens", "output_tokens", "total_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
    "thoughts_tokens", "input_cost_usd", "output_cost_usd", "estimated_cost_usd", "request_count", "lost_calls",
    "lost_call_max_usd",
)


def merge_usage(first: ModelUsage | None, second: ModelUsage | None) -> ModelUsage | None:
    """Two records' tokens, cost, requests and lost calls as one, so a step's cost counts every request."""
    if first is None or second is None:
        return first or second

    def add(a, b):
        return None if a is None and b is None else (a or 0) + (b or 0)

    update = {f: add(getattr(first, f), getattr(second, f)) for f in _SUMMED_FIELDS}
    if first.answered_by or second.answered_by:
        both = (first.answered_by or {}, second.answered_by or {})
        update["answered_by"] = {m: sum(b.get(m, 0) for b in both) for m in {**both[0], **both[1]}}
    return first.model_copy(update=update)


def run_spend_usd(run_dir: Path) -> float:
    """What the run's saved usage files add up to, for its spending cap (KAN-550): each call's estimated cost,
    plus the most a lost call can have cost. An unpriced model counts as nothing, and so does a file that cannot be
    read, which is logged."""
    total = 0.0
    for path in (run_dir / "planner_usage.json", *run_dir.glob("step_*/*_usage.json")):
        try:
            usage = ModelUsage.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue  # most runs have no planner call
        except (OSError, ValueError) as exc:
            logger.warning("usage file not counted in the run's spend: %s (%s)", path, type(exc).__name__)
            continue
        total += (usage.estimated_cost_usd or 0.0) + (usage.lost_call_max_usd or 0.0)
    return total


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


# List prices (USD per million tokens: input, output, cache read) live in models.yaml, the one catalog of model ids,
# prices and labels (KAN-377); operon.models.catalog reads the packaged file, so a custom OPERON_MODEL_REGISTRY cannot
# move the cost cap. Add or change a price there. Anthropic cache writes (5-minute TTL) bill at 1.25x input, a billing
# rule that stays here; Gemini bills thinking tokens as output. OpenAI's cost comes from the profile's pricing line, cache writes
# included.
_ANTHROPIC_CACHE_WRITE_MULTIPLIER = 1.25


def price_date() -> date:
    """The day a call is priced on: the UTC date, so a dated price change applies a few hours early in the US and the
    cost cap never counts too little. Tests patch this."""
    return datetime.now(timezone.utc).date()


def estimate_usage_cost(
    *,
    provider: ModelProvider,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_creation_input_tokens: int | None = None,
    cache_read_input_tokens: int | None = None,
    thoughts_tokens: int | None = None,
    on: date | None = None,
) -> tuple[float | None, float | None, float | None]:
    """Estimate (input, output, total) cost in USD from the list prices of the day ``on`` (default: today).

    The token counts are one request's: a model with a long-context tier prices the whole request by its size.

    Token fields are as each provider reports them. Anthropic's ``input_tokens``
    excludes cache reads and writes, which bill at their own rates. Gemini's
    prompt count includes cached tokens, and its candidate count excludes the
    thinking tokens, which bill as output.
    """
    # Imported here, not at module load: this module is imported very early (operon.models.logs), and the catalog is
    # only needed once a price is looked up.
    from operon.models.catalog import catalog

    # One request's whole prompt picks a long-context tier: Anthropic reports the cached and stored tokens apart.
    prompt_tokens = input_tokens or 0
    if provider == "anthropic":
        prompt_tokens += (cache_read_input_tokens or 0) + (cache_creation_input_tokens or 0)
    prices = catalog().price("anthropic" if provider == "anthropic" else "gemini", model.strip().lower(),
                             on or price_date(), prompt_tokens)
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
