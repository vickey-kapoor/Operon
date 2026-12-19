"""KAN-375: each environment declares its own start budget; registry.py lists none."""

from __future__ import annotations

import pytest

from operon.core.settings import get_settings
from operon.environments import registry
from operon.environments.registry import _PROVIDERS, get_provider


def test_every_booting_provider_declares_a_start_budget():
    for name in _PROVIDERS:
        provider = get_provider(name)
        boots = provider.billed or (not provider.runs_on_host and not provider.external_machine)
        if boots:
            assert provider.start_budget_s > 0, f"{name}: set start_budget_s on the provider, not in registry.py"


def test_the_budgets_are_the_ones_the_registry_used_to_list(monkeypatch):
    s = get_settings()
    expected = {
        "azure-vm": s.azure_start_timeout + s.azure_guest_timeout,
        "windows365": s.w365_start_timeout,
        "dockur-windows": s.dockur_boot_timeout,
        "windows-sandbox": s.sandbox_start_timeout,
        "linux-container": s.container_start_timeout,
        "live": 0,
        "osworld": 0,  # the VM is managed outside Operon: start() boots nothing
        "waa": 0,  # the same (KAN-184)
    }
    assert set(expected) == set(_PROVIDERS)
    for name, seconds in expected.items():
        assert get_provider(name).start_budget_s == float(seconds), name
        monkeypatch.setenv("OPERON_ENVIRONMENT", name)
        assert registry.start_budget_s() == float(seconds), name
    assert registry.longest_start_budget_s() == float(max(expected.values()))


def test_an_unknown_environment_boots_nothing(monkeypatch):
    monkeypatch.setattr(registry, "environment_name", lambda: "nope")
    assert registry.start_budget_s() == 0.0


@pytest.mark.parametrize("name", sorted(_PROVIDERS))
def test_a_budget_is_a_plain_non_negative_number(name):
    assert get_provider(name).start_budget_s >= 0


def test_health_budget_never_raises_when_the_provider_cannot_be_built(monkeypatch):
    def broken():
        raise PermissionError("cannot read the image files")

    monkeypatch.setitem(_PROVIDERS, "live", broken)
    monkeypatch.setattr(registry, "environment_name", lambda: "live")
    assert registry.start_budget_s() == 0.0
    assert registry.longest_start_budget_s() > 0  # the other providers still count
