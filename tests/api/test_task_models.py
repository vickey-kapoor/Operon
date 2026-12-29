"""KAN-584: ``/app/api/defaults`` names the model a new task really runs on."""

from __future__ import annotations

import pytest

from operon.agent.backends.model_adapter.registry import load_registry
from operon.api.routes.frontdoor import defaults


async def test_the_gemini_models_are_the_configured_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "computer_use")
    monkeypatch.setenv("OPERON_DESKTOP_BACKEND", "computer_use")
    monkeypatch.setenv("OPERON_BROWSER_MODEL", "browser-one")
    monkeypatch.setenv("OPERON_DESKTOP_MODEL", "desktop-one")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert (await defaults())["models"] == {"browser": "browser-one", "desktop": "desktop-one"}


async def test_a_registry_backend_names_its_profiles_model(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = next(p for p in load_registry().values() if "browser" in p.environments)
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "model")
    monkeypatch.setenv("OPERON_DESKTOP_BACKEND", "computer_use")
    monkeypatch.setenv("OPERON_DESKTOP_MODEL", "desktop-one")
    monkeypatch.setenv("OPERON_MODEL_PROFILE", profile.name)
    assert (await defaults())["models"] == {"browser": profile.model, "desktop": "desktop-one"}
    monkeypatch.setenv("OPERON_MODEL_PROFILE", "no-such-profile")
    assert (await defaults())["models"] == {"desktop": "desktop-one"}
