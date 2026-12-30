"""The one catalog of model ids, prices and labels (KAN-377).

``src/operon/agent/backends/model_adapter/models.yaml`` holds every model Operon prices or names: the registry
profiles and the ``catalog:`` entries (Gemini, and older Claude ids). This module reads the PACKAGED file, never
``$OPERON_MODEL_REGISTRY``, so the Anthropic and Gemini prices the run cost cap uses do not move with a custom
registry. OpenAI and open-weight cost still comes from the pricing line of the resolved profile, which a custom
registry can change.

Three files are generated from it, for code that must not import Operon or PyYAML:

* ``evals/osworld_models.json``: the OSWorld runner's allow-lists and labels.
* ``evals/model_prices.json``: the list prices the benchmark reports save with their token counts (KAN-521).
* ``dashboard/models.js``: the eval dashboard's display names (Vercel's root is ``dashboard/``).

``python -m operon.models.catalog --write`` writes them; ``--check`` fails when they are stale.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from operon.agent.backends.model_adapter.registry import Pricing

# (input, output, cache read) in USD per million tokens, as ``estimate_usage_cost`` reads them.
Prices = tuple[float, float, float]

PACKAGED_REGISTRY = Path(__file__).resolve().parents[1] / "agent" / "backends" / "model_adapter" / "models.yaml"
REPO_ROOT = Path(__file__).resolve().parents[3]
OSWORLD_JSON = REPO_ROOT / "evals" / "osworld_models.json"
DASHBOARD_JS = REPO_ROOT / "dashboard" / "models.js"
# The dashboard calls a run of this model, and an old run with no model named, plain "Gemini": it was the default until
# KAN-546. It must not follow the default, or runs saved before would change their name and new ones join them.
PLAIN_GEMINI = "gemini-3.6-flash"
FIX_IT = "run python -m operon.models.catalog --write"


@dataclass(frozen=True)
class RunRoomModel:
    """A model a person may pick for a task (KAN-625, KAN-626)."""

    provider: str  # "gemini", "anthropic" or "openai"
    label: str
    profile: str | None = None  # the registry profile that runs it; None for Gemini
    pricing: Pricing | None = None  # that profile's price line


@dataclass(frozen=True)
class Catalog:
    # Read-only views: the catalog is cached and shared, so nothing may change it.
    # The price tables hold the list price before any dated change; ``price`` gives the price on a day.
    anthropic_prices: Mapping[str, Prices]
    gemini_prices: Mapping[str, Prices]
    later_prices: Mapping[tuple[str, str], tuple[date, Prices]]  # (provider, id) -> (first day, price)
    osworld_profiles: Mapping[str, str]  # profile name -> label, in models.yaml order
    dashboard_profiles: Mapping[str, str]  # the same profiles -> the dashboard's name
    osworld_gemini: Mapping[str, str]  # gemini id -> label, default first
    default_gemini: str
    run_room: Mapping[str, RunRoomModel]  # model id -> what a person may pick for a task: Gemini, then profiles
    gemini_aliases: Mapping[str, str]  # an old gemini id -> the model Google serves for it
    # OpenAI and open-weight model ids priced per token by their profile: (input, output, cache read or None).
    profile_prices: Mapping[str, tuple[float, float, float | None]]
    profile_write_prices: Mapping[str, float]  # cache-write prices of the profiles that set one
    anthropic_long_context: Mapping[str, Pricing]  # the Claude ids whose profile has a long_context tier
    anthropic_fallbacks: Mapping[str, tuple[str, ...]]  # a Claude id -> the models a pass-on may hand it to

    def price(self, provider: str, model: str, on: date, prompt_tokens: int = 0) -> Prices | None:
        """The list price of ``model`` (lower case) on the day ``on``; None for an unknown model. Chosen per call,
        not when the catalog is built, so a process that runs over a price change is right. ``prompt_tokens`` is one
        request's whole prompt, which picks its long-context tier."""
        if provider == "anthropic" and (tiered := self.anthropic_long_context.get(model)) is not None:
            rates = tiered.for_request(prompt_tokens)
            assert rates.input_per_mtok is not None and rates.output_per_mtok is not None
            assert rates.cached_input_per_mtok is not None  # build_catalog requires all three of claude_native
            return rates.input_per_mtok, rates.output_per_mtok, rates.cached_input_per_mtok
        later = self.later_prices.get((provider, model))
        if later is not None and on >= later[0]:
            return later[1]
        return (self.anthropic_prices if provider == "anthropic" else self.gemini_prices).get(model)

    @property
    def model_ids(self) -> list[str]:
        """Every id and name the catalog knows, for the guard that finds a second copy of the list."""
        return sorted({*self.anthropic_prices, *self.gemini_prices, *self.osworld_profiles, *self.osworld_gemini})


@lru_cache(maxsize=1)
def catalog() -> Catalog:
    """The catalog of the packaged models.yaml."""
    return build_catalog(PACKAGED_REGISTRY)


def build_catalog(path: Path) -> Catalog:
    # Imported here: the registry's package pulls in operon.models.usage, which imports this module.
    from operon.agent.backends.model_adapter.registry import (
        ModelRegistryError,
        load_catalog,
        load_registry,
    )

    profiles = load_registry(path)
    entries = load_catalog(path)
    anthropic: dict[str, Prices] = {}
    gemini: dict[str, Prices] = {}
    others: dict[str, tuple[float, float, float | None]] = {}
    writes: dict[str, float | None] = {}
    long_context: dict[str, Pricing] = {}
    for name, profile in profiles.items():
        p = profile.pricing
        if profile.adapter != "claude_native":
            if p.input_per_mtok is not None and p.output_per_mtok is not None:
                other = (p.input_per_mtok, p.output_per_mtok, p.cached_input_per_mtok)
                key, write = profile.model.lower(), p.cache_write_per_mtok
                if others.setdefault(key, other) != other or writes.setdefault(key, write) != write:
                    raise ModelRegistryError(f"profile {name}: model {profile.model!r} is also priced differently by another profile")
            continue
        if p.input_per_mtok is None or p.output_per_mtok is None or p.cached_input_per_mtok is None:
            raise ModelRegistryError(f"profile {name}: a claude_native profile needs input, output and cached input prices")
        key = profile.model.lower()
        prices = (p.input_per_mtok, p.output_per_mtok, p.cached_input_per_mtok)
        if anthropic.get(key, prices) != prices:
            raise ModelRegistryError(f"profile {name}: model {profile.model!r} is also priced differently by another profile")
        anthropic[key] = prices
        if p.long_context is not None:
            long_context[key] = p
    later: dict[tuple[str, str], tuple[date, Prices]] = {}
    aliases: dict[str, str] = {}
    by_id = {model_id.lower(): entry for model_id, entry in entries.items()}
    for model_id, entry in entries.items():
        priced = by_id[entry.alias_of.lower()] if entry.alias_of else entry
        if entry.alias_of and entry.provider == "gemini":
            aliases[model_id.lower()] = entry.alias_of.lower()
        price = priced.pricing
        assert price is not None  # the registry refuses an entry without pricing that is not an alias
        if entry.provider == "openai":  # priced like the OpenAI profiles, in the same table (KAN-543)
            other = (price.input_per_mtok, price.output_per_mtok, price.cached_input_per_mtok)
            key, write = model_id.lower(), price.cache_write_per_mtok
            if priced.price_change is not None or others.setdefault(key, other) != other or writes.setdefault(key, write) != write:
                raise ModelRegistryError(f"catalog entry {model_id!r}: an openai entry has one price, the same as any profile's")
            continue
        (anthropic if entry.provider == "anthropic" else gemini)[model_id.lower()] = (
            price.input_per_mtok, price.output_per_mtok, price.cached_input_per_mtok)
        if priced.price_change is not None:
            new = priced.price_change.pricing
            later[(entry.provider, model_id.lower())] = (
                priced.price_change.from_date, (new.input_per_mtok, new.output_per_mtok, new.cached_input_per_mtok))
    run_room = {model_id: RunRoomModel("gemini", entry.label or model_id) for model_id, entry in entries.items() if entry.run_room}
    for name, profile in profiles.items():
        if not profile.run_room:
            continue
        if profile.model in run_room:
            raise ModelRegistryError(f"profile {name}: model {profile.model!r} is offered for a task twice")
        provider = "anthropic" if profile.adapter == "claude_native" else "openai"
        label = profile.run_room_label or profile.label or name
        run_room[profile.model] = RunRoomModel(provider, label, name, profile.pricing)
    osworld = {name: p for name, p in profiles.items() if p.osworld}
    default = next((model_id for model_id, entry in entries.items() if entry.osworld_default), None)
    if default is None:
        raise ModelRegistryError(f"{path}: the catalog needs one entry with osworld_default: true")
    # Default first, then models.yaml order.
    gemini_labels = {default: entries[default].label or default}
    for model_id, entry in entries.items():
        if entry.osworld and entry.provider == "gemini" and model_id != default:
            gemini_labels[model_id] = entry.label or model_id
    fallbacks: dict[str, tuple[str, ...]] = {
        p.model.lower(): p.permitted_fallbacks for p in profiles.values() if p.permitted_fallbacks is not None
    }
    fallbacks.update(
        (model_id.lower(), e.permitted_fallbacks) for model_id, e in entries.items() if e.permitted_fallbacks is not None
    )
    return Catalog(
        anthropic_prices=MappingProxyType(anthropic),
        gemini_prices=MappingProxyType(gemini),
        later_prices=MappingProxyType(later),
        gemini_aliases=MappingProxyType(aliases),
        osworld_profiles=MappingProxyType({name: p.label or name for name, p in osworld.items()}),
        dashboard_profiles=MappingProxyType({name: p.dashboard_label or p.label or name for name, p in osworld.items()}),
        osworld_gemini=MappingProxyType(gemini_labels),
        default_gemini=default,
        run_room=MappingProxyType(run_room),
        profile_prices=MappingProxyType(others),
        profile_write_prices=MappingProxyType({model: price for model, price in writes.items() if price is not None}),
        anthropic_long_context=MappingProxyType(long_context),
        anthropic_fallbacks=MappingProxyType(fallbacks),
    )


def model_prices_json_text(cat: Catalog | None = None) -> str:
    """Every priced model id with its list price and dated change (KAN-521), for reports to save with their tokens."""
    cat = cat or catalog()

    # Imported here: operon.models.usage imports this module.
    from operon.models.usage import _ANTHROPIC_CACHE_WRITE_MULTIPLIER

    def row(prices: tuple[float, float, float | None], provider: str, model_id: str) -> dict[str, float | None]:
        # None where cache writes have no price of their own: Gemini, and profiles without cache_write_per_mtok.
        write = round(prices[0] * _ANTHROPIC_CACHE_WRITE_MULTIPLIER, 6) if provider == "anthropic" else None
        if not provider:
            write = cat.profile_write_prices.get(model_id)
        return {"input": prices[0], "output": prices[1], "cache_read": prices[2], "cache_write": write}

    models: dict[str, dict[str, object]] = {}
    for provider, table in (("", cat.profile_prices), ("anthropic", cat.anthropic_prices), ("gemini", cat.gemini_prices)):
        for model_id, prices in table.items():
            entry: dict[str, object] = dict(row(prices, provider, model_id))
            if (later := cat.later_prices.get((provider, model_id))) is not None:
                entry["later"] = {"from": later[0].isoformat(), **row(later[1], provider, model_id)}
            models[model_id] = entry
    body = {
        "_generated": "Generated from src/operon/agent/backends/model_adapter/models.yaml by "
                      "python -m operon.models.catalog --write; do not edit.",
        "models": dict(sorted(models.items())),
    }
    return json.dumps(body, indent=2) + "\n"


def osworld_json_text(cat: Catalog | None = None) -> str:
    cat = cat or catalog()
    body = {
        "_generated": "Generated from src/operon/agent/backends/model_adapter/models.yaml by "
                      "python -m operon.models.catalog --write; do not edit.",
        "profiles": dict(cat.osworld_profiles),
        "gemini": dict(cat.osworld_gemini),
        "default_gemini": cat.default_gemini,
        "gemini_aliases": dict(cat.gemini_aliases),
    }
    return json.dumps(body, indent=2, ensure_ascii=False) + "\n"


def _js_object(name: str, mapping: Mapping[str, str]) -> str:
    rows = "".join(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},\n" for k, v in mapping.items())
    return f"const {name} = {{\n{rows}}};\n"


def dashboard_js_text(cat: Catalog | None = None) -> str:
    cat = cat or catalog()
    named = {k: v for k, v in cat.osworld_gemini.items() if k != PLAIN_GEMINI}
    return (
        "// Generated from src/operon/agent/backends/model_adapter/models.yaml by\n"
        "// python -m operon.models.catalog --write; do not edit.\n"
        '"use strict";\n\n'
        + _js_object("PROFILE_NAMES", cat.dashboard_profiles)
        + _js_object("GEMINI_NAMES", named)
    )


def generated_files() -> dict[Path, str]:
    return {OSWORLD_JSON: osworld_json_text(), OSWORLD_JSON.with_name("model_prices.json"): model_prices_json_text(),
            DASHBOARD_JS: dashboard_js_text()}


def stale_files() -> list[Path]:
    """Generated files that are missing or differ from what models.yaml produces."""
    stale = []
    for path, text in generated_files().items():
        try:
            current = path.read_bytes()
        except OSError:
            current = None
        if current != text.encode("utf-8"):
            stale.append(path)
    return stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="write the generated files")
    group.add_argument("--check", action="store_true", help="exit 1 when a generated file is stale")
    args = parser.parse_args(argv)
    if not (OSWORLD_JSON.parent.is_dir() and DASHBOARD_JS.parent.is_dir()):
        print("run from an Operon repo checkout: evals/ and dashboard/ were not found", file=sys.stderr)
        return 2
    if args.write:
        for path, text in generated_files().items():
            path.write_bytes(text.encode("utf-8"))
            print(f"wrote {path.relative_to(REPO_ROOT).as_posix()}")
        return 0
    stale = stale_files()
    for path in stale:
        print(f"stale: {path.relative_to(REPO_ROOT).as_posix()}", file=sys.stderr)
    if stale:
        print(FIX_IT, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
