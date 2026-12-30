"""Which model a task may run on (KAN-625, KAN-626). The one place for the default, the offered models, their
companies and keys, and the words that refuse one. Ids are exact: nothing is stripped or lower-cased, so an
unknown spelling is refused. Only a yes or no about a key ever leaves this module."""

from __future__ import annotations

from typing import Any

from operon.core import keystore
from operon.core.secret_text import mask_for_api
from operon.core.settings import get_settings
from operon.models.catalog import RunRoomModel, catalog
from operon.models.usage import price_date

# provider -> (company, the name of its models, the key it needs)
_COMPANIES = {
    "gemini": ("Google", "Gemini", "GEMINI_API_KEY"),
    "anthropic": ("Anthropic", "Claude", "ANTHROPIC_API_KEY"),
    "openai": ("OpenAI", "GPT", "OPENAI_API_KEY"),
}


class ModelNotOfferedError(ValueError):
    """A saved run's model cannot be used here any more."""


def default_model(environment: str) -> str | None:
    """The model a task runs on when none is chosen; None when the environment has no choice (another backend)."""
    settings = get_settings()
    if environment == "desktop":
        backend, model = settings.desktop_backend, settings.desktop_model
    else:
        backend, model = settings.browser_backend, settings.browser_model
    return model if backend == "computer_use" else None


def _entry(environment: str, model: str) -> RunRoomModel | None:
    """The offered model's entry; None for the configured default, which is always Gemini's, and for others."""
    if model == default_model(environment):
        return None
    return catalog().run_room.get(model)


def provider_of(environment: str, model: str) -> str:
    entry = _entry(environment, model)
    return entry.provider if entry else "gemini"


def company_of(record: Any) -> str | None:
    """The company whose model a run was started on, also once it is offered no more: told from the list, else from
    how the company names its models. None for a run that recorded no model, or one whose company cannot be told."""
    model = getattr(record, "model", None) or ""
    entry = catalog().run_room.get(model)
    if entry:
        return _COMPANIES[entry.provider][0]
    for prefix, provider in (("claude-", "anthropic"), ("gpt-", "openai"), ("gemini-", "gemini")):
        if model.startswith(prefix):
            return _COMPANIES[provider][0]
    return None


def screen_only(environment: str, model: str) -> bool:
    """Claude and GPT work from the screen only: no files, folders or other tools."""
    return provider_of(environment, model) != "gemini"


def screen_only_words(model: str) -> str:
    return (f"{name_of(model)} works from the screen only, so it cannot use attached files or a folder. "
            "Remove them or pick a Gemini model.")


def key_present(provider: str) -> bool:
    settings = get_settings()
    value = {
        "gemini": settings.gemini_api_key,
        "anthropic": settings.anthropic_api_key,
        "openai": settings.openai_api_key,
    }[provider]
    return bool((value or "").strip())


def _how_to_add(providers: list[str]) -> str:
    names = " or ".join(_COMPANIES[p][1] for p in providers)
    keys = [_COMPANIES[p][2] for p in providers]
    if keystore.enabled() and keystore.available():
        how = "run " + " or ".join(f"operon keys set {key}" for key in keys)
    else:  # no credential store here (Linux by default), where `operon keys set` refuses
        how = f"add {' or '.join(keys)} to your .env file"
    return f"To use {names}, {how}, then restart Operon."


def prices(environment: str, model: str) -> tuple[float, float] | None:
    """Today's list price per million tokens, in and out."""
    provider = provider_of(environment, model)
    if provider == "openai":
        found: tuple[float, float, float | None] | None = catalog().profile_prices.get(model.lower())
    else:
        found = catalog().price(provider, model.lower(), price_date())
    return (found[0], found[1]) if found else None


def _long_prices(environment: str, model: str) -> dict[str, float] | None:
    """The higher price of a long request, where the model has one."""
    entry = _entry(environment, model)
    tier = entry.pricing.long_context if entry and entry.pricing else None
    if tier is None:
        return None
    return {"above": tier.above_input_tokens, "input_usd": tier.input_per_mtok, "output_usd": tier.output_per_mtok}


def name_of(model: str) -> str:
    entry = catalog().run_room.get(model)
    return entry.label if entry else catalog().osworld_gemini.get(model) or model


def _listed(environment: str, model: str) -> bool:
    """Offered with a known price today, or the environment's current default, whatever keys are saved."""
    default = default_model(environment)
    if default is None:
        return False
    return model == default or (model in catalog().run_room and prices(environment, model) is not None)


def usable(environment: str, model: str) -> bool:
    """Listed, and its company's key is saved."""
    return _listed(environment, model) and key_present(provider_of(environment, model))


def options(environment: str) -> dict[str, Any] | None:
    """The default and the choices: the default first (even when it is not offered), then the offered models.
    A row's ``add_key`` says how to add its missing key; the choice's says it for every company that has none."""
    default = default_model(environment)
    if default is None:
        return None
    offered = [m for m in catalog().run_room if m != default and prices(environment, m) is not None]
    rows = []
    missing: list[str] = []
    for model in (default, *offered):
        provider = provider_of(environment, model)
        price = prices(environment, model)
        available = key_present(provider)
        if not available and provider not in missing:
            missing.append(provider)
        rows.append({
            "id": model,
            "name": name_of(model),
            "input_usd": price[0] if price else None,
            "output_usd": price[1] if price else None,
            "long": _long_prices(environment, model),
            "default": model == default,
            "company": _COMPANIES[provider][0],
            "available": available,
            "screen_only": screen_only(environment, model),
            "add_key": None if available else _how_to_add([provider]),
        })
    return {"default": default, "options": rows, "add_key": _how_to_add(missing) if missing else None}


def view(environment: str, model: str | None) -> dict[str, Any] | None:
    """A run's saved model for its status and report; None when none was recorded. ``add_key`` is there only
    when the model cannot be used because its key is missing."""
    if not model:
        return None
    seen: dict[str, Any] = {"id": model, "name": name_of(model), "offered": usable(environment, model)}
    if not seen["offered"] and _listed(environment, model):
        seen["add_key"] = _how_to_add([provider_of(environment, model)])
    return seen


def refusal(environment: str, model: str) -> str | None:
    """Why a task that names ``model`` must not start, or None."""
    if default_model(environment) is None:
        return (f"This Operon uses another model service for {environment} tasks, so a task cannot name a model. "
                "Start it without one.")
    if not _listed(environment, model):
        return f"Operon does not offer the model {mask_for_api(name_of(model))} here. Choose another model."
    provider = provider_of(environment, model)
    if not key_present(provider):
        return _how_to_add([provider])
    return None


def check_saved_model(environment: str, model: str | None) -> None:
    """Refuse to go on with a saved run whose model cannot be used here now."""
    if not model or usable(environment, model):
        return
    if _listed(environment, model):
        raise ModelNotOfferedError(
            f"This task used {name_of(model)}. {_how_to_add([provider_of(environment, model)])}"
        )
    raise ModelNotOfferedError(
        f"This task used {mask_for_api(name_of(model))}, which Operon no longer offers here. "
        "Start it again with another model."
    )
