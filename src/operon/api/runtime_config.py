from __future__ import annotations

import sys
from dataclasses import asdict, dataclass

from operon.core.settings import Settings, get_settings, stuck_model_problem

# computer_use (Gemini computer use, the default), or "model": the registry profile named
# by OPERON_MODEL_PROFILE (Claude, GPT; src/operon/agent/backends/model_adapter/models.yaml),
# used for side-by-side runs with Gemini (KAN-168). Off unless the backend is "model".
# The json backend was removed with the Full harness (KAN-183).
_VALID_DESKTOP_BACKENDS = frozenset({"computer_use", "model"})
_VALID_BROWSER_BACKENDS = frozenset({"computer_use", "model"})
_JSON_REMOVED = "the json backend was removed with the Full harness (KAN-183); use computer_use or model"
_DEFAULT_MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class RuntimeModeConfig:
    backend: str
    primary_model: str
    # Gemini thinking settings: a level ("low") on Gemini 3, a token budget ("0") on 2.5.
    thinking: str | None = None


def desktop_mode_config(settings: Settings | None = None) -> RuntimeModeConfig:
    s = settings or get_settings()
    return RuntimeModeConfig(
        backend=s.desktop_backend,
        primary_model=s.desktop_model,
        thinking=s.desktop_thinking,
    )


def browser_mode_config(settings: Settings | None = None) -> RuntimeModeConfig:
    s = settings or get_settings()
    return RuntimeModeConfig(
        backend=s.browser_backend,
        primary_model=s.browser_model,
        thinking=s.browser_thinking,
    )


def validate_modes(settings: Settings | None = None) -> list[str]:
    """Validate mode configs at startup. Returns a list of human-readable errors
    (empty when configuration is valid). Caller decides whether to raise."""
    errors: list[str] = []
    settings = settings or get_settings()
    desktop = desktop_mode_config(settings)
    browser = browser_mode_config(settings)

    from operon.environments import provider_names

    if settings.environment not in provider_names():
        errors.append(
            f"OPERON_ENVIRONMENT={settings.environment!r} is not one of {provider_names()}"
        )
    for mode, cfg, valid in (
        ("DESKTOP", desktop, _VALID_DESKTOP_BACKENDS),
        ("BROWSER", browser, _VALID_BROWSER_BACKENDS),
    ):
        if cfg.backend == "json":
            errors.append(f"OPERON_{mode}_BACKEND='json': {_JSON_REMOVED}")
        elif cfg.backend not in valid:
            errors.append(f"OPERON_{mode}_BACKEND={cfg.backend!r} is not one of {sorted(valid)}")
    # The configured model is the default, which is always Gemini's: a Claude or GPT name here would fail on every
    # call, so refuse it at startup instead. A person picks those for one task (KAN-626).
    for mode, cfg in (("DESKTOP", desktop), ("BROWSER", browser)):
        if cfg.backend == "model":
            errors.extend(f"{mode.lower()} backend=model: {problem}" for problem in _model_profile_problems(mode.lower(), settings))
            continue  # the acting model comes from the profile, not OPERON_*_MODEL
        model = cfg.primary_model
        if model and not model.strip().lower().startswith("gemini-"):
            errors.append(
                f"OPERON_{mode}_MODEL={model!r} is not a Gemini model, and the default must be one "
                f"(remove it from .env to use {_DEFAULT_MODEL}; pick a Claude or GPT model for a task instead)"
            )
    if problem := stuck_model_problem(settings.stuck_model):
        errors.append(problem)
    return errors


def history_edit_problem(model: str, settings: Settings) -> str | None:
    """Why the server's default ``model`` cannot run with these settings, or None: said at the start, not with a 400
    mid-run, when a setting would change turns already sent (KAN-539)."""
    from operon.clients.anthropic import history_is_append_only

    if not history_is_append_only(model):
        return None
    on = [
        name for name, is_on in (
            ("OPERON_KEEP_SCREENSHOTS", settings.keep_screenshots > 0),
            ("OPERON_SHORT_CONTEXT", settings.short_context),
            ("OPERON_SMART_CAPTURE", settings.smart_capture),
        ) if is_on
    ]
    if not on:
        return None
    return (
        f"{model} refuses a request whose earlier turns were changed, and these settings change them: "
        f"{', '.join(on)}. Turn them off, or use another model."
    )


def _model_profile_problems(environment: str, settings: Settings) -> list[str]:
    import os

    from operon.agent.backends.model_adapter.registry import (
        ModelRegistryError,
        resolve_profile,
    )

    try:
        profile = resolve_profile()
    except ModelRegistryError as exc:
        return [str(exc)]
    problems = []
    if environment not in profile.environments:
        problems.append(f"profile {profile.name} does not support {environment}")
    required_key = {
        "claude_native": "ANTHROPIC_API_KEY",
        "gemini_native": "GEMINI_API_KEY",
        "openai_native": "OPENAI_API_KEY",
    }.get(profile.adapter)
    if required_key and not os.getenv(required_key):
        problems.append(f"profile {profile.name} needs {required_key}")
    if profile.adapter == "openai_native" and (
        profile.pricing.input_per_mtok is None or profile.pricing.output_per_mtok is None
    ):
        # Without prices every step costs $0 and the run cost cap never stops a paid run.
        problems.append(f"profile {profile.name} needs pricing (input_per_mtok and output_per_mtok)")
    if profile.adapter == "claude_native" and (problem := history_edit_problem(profile.model, settings)):
        problems.append(problem)
    if profile.adapter == "openai_compat":
        try:
            profile.resolved_base_url()
        except ModelRegistryError as exc:
            problems.append(str(exc))
    return problems


def main() -> int:
    """Diagnostic CLI: print effective mode config and validation status.

    Usage: python -m operon.api.runtime_config
    """
    desktop = desktop_mode_config()
    browser = browser_mode_config()
    print("Operon runtime configuration")
    print("-" * 40)
    print("Desktop:")
    for k, v in asdict(desktop).items():
        print(f"  {k:24s} = {v}")
    print("Browser:")
    for k, v in asdict(browser).items():
        print(f"  {k:24s} = {v}")
    from operon.core.settings import startup_problems

    errors, warnings = startup_problems()
    for warning in warnings:
        print(f"  ? setting warning: {warning}")
    if errors:
        print("-" * 40)
        print("VALIDATION ERRORS:")
        for err in errors:
            print(f"  ! {err}")
        return 1
    print("-" * 40)
    print("Configuration valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
