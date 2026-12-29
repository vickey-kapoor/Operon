"""Which Gemini model a task may run on (KAN-625). The one place for the default, the offered models and the
words that refuse one. Ids are exact: nothing is stripped or lower-cased, so an unknown spelling is refused."""

from __future__ import annotations

from typing import Any

from operon.core.secret_text import mask_for_api
from operon.core.settings import get_settings
from operon.models.catalog import catalog
from operon.models.usage import price_date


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


def _prices(model: str) -> tuple[float, float, float] | None:
    return catalog().price("gemini", model.lower(), price_date())


def name_of(model: str) -> str:
    return catalog().run_room.get(model) or catalog().osworld_gemini.get(model) or model


def usable(environment: str, model: str) -> bool:
    """Offered with a known price today, or the environment's current default."""
    default = default_model(environment)
    if default is None:
        return False
    return model == default or (model in catalog().run_room and _prices(model) is not None)


def options(environment: str) -> dict[str, Any] | None:
    """The default and the choices: the default first (even when it is not offered), then the offered models."""
    default = default_model(environment)
    if default is None:
        return None
    offered = [model for model in catalog().run_room if model != default and _prices(model) is not None]
    rows = []
    for model in (default, *offered):
        prices = _prices(model)
        rows.append({
            "id": model,
            "name": name_of(model),
            "input_usd": prices[0] if prices else None,
            "output_usd": prices[1] if prices else None,
            "default": model == default,
        })
    return {"default": default, "options": rows}


def view(environment: str, model: str | None) -> dict[str, Any] | None:
    """A run's saved model for its status and report; None when none was recorded."""
    if not model:
        return None
    return {"id": model, "name": name_of(model), "offered": usable(environment, model)}


def refusal(environment: str, model: str) -> str | None:
    """Why a task that names ``model`` must not start, or None."""
    if default_model(environment) is None:
        return (f"This Operon uses another model service for {environment} tasks, so a task cannot name a model. "
                "Start it without one.")
    if not usable(environment, model):
        return f"Operon does not offer the model {mask_for_api(name_of(model))} here. Choose another model."
    return None


def check_saved_model(environment: str, model: str | None) -> None:
    """Refuse to go on with a saved run whose model cannot be used here now."""
    if model and not usable(environment, model):
        raise ModelNotOfferedError(
            f"This task used {mask_for_api(name_of(model))}, which Operon no longer offers here. "
            "Start it again with another model."
        )
