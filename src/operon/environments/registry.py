"""Provider lookup by name (``OPERON_ENVIRONMENT``)."""

from __future__ import annotations

import logging
from collections.abc import Callable

from operon.core.settings import get_settings
from operon.environments.base import EnvironmentProvider

logger = logging.getLogger(__name__)

DEFAULT_ENVIRONMENT = "live"


def _live() -> EnvironmentProvider:
    from operon.environments.live import LiveDesktopProvider

    return LiveDesktopProvider()


def _windows_sandbox() -> EnvironmentProvider:
    from operon.environments.windows_sandbox import WindowsSandboxProvider

    return WindowsSandboxProvider()


def _linux_container() -> EnvironmentProvider:
    from operon.environments.linux_container import LinuxContainerProvider

    return LinuxContainerProvider()


def _dockur_windows() -> EnvironmentProvider:
    from operon.environments.dockur_windows import DockurWindowsProvider

    return DockurWindowsProvider()


def _azure_vm() -> EnvironmentProvider:
    from operon.environments.azure_vm import AzureVmProvider

    return AzureVmProvider()


def _windows365() -> EnvironmentProvider:
    from operon.environments.windows365 import Windows365Provider

    return Windows365Provider()


def _osworld() -> EnvironmentProvider:
    from operon.environments.osworld import OSWorldProvider

    return OSWorldProvider()


def _waa() -> EnvironmentProvider:
    from operon.environments.waa import WAAProvider

    return WAAProvider()


# Name -> factory. Factories import lazily so an unused provider's dependencies
# (pyautogui, docker, az) are never loaded.
_PROVIDERS: dict[str, Callable[[], EnvironmentProvider]] = {
    "live": _live,
    "windows-sandbox": _windows_sandbox,
    "linux-container": _linux_container,
    "dockur-windows": _dockur_windows,
    "windows365": _windows365,
    "osworld": _osworld,
    "waa": _waa,
    "azure-vm": _azure_vm,
}


def provider_names() -> list[str]:
    return sorted(_PROVIDERS)


def environment_name() -> str:
    """``OPERON_ENVIRONMENT``, lower-cased; ``live`` when unset or blank."""
    return get_settings().environment


def is_throwaway(name: str) -> bool:
    """Whether the environment called ``name`` is a throwaway machine (``EnvironmentProvider.throwaway``).
    A name that cannot be built here falls back to "anything but live", the rule before the attribute."""
    try:
        return bool(get_provider(name).throwaway)
    except ValueError:  # an unknown name keeps the old rule
        return name.strip().lower() != DEFAULT_ENVIRONMENT


def get_provider(name: str | None = None) -> EnvironmentProvider:
    """The provider called ``name`` (default: ``OPERON_ENVIRONMENT``)."""
    key = (name or environment_name()).strip().lower()
    factory = _PROVIDERS.get(key)
    if factory is None:
        raise ValueError(
            f"OPERON_ENVIRONMENT={key!r} is not a known environment; use one of {provider_names()}"
        )
    return factory()


def _budget_of(name: str) -> float:
    try:
        return float(get_provider(name).start_budget_s)
    except Exception:
        logger.debug("start_budget_s: could not build %r", name, exc_info=True)
        return 0.0


def longest_start_budget_s() -> float:
    """The longest time any provider may spend in ``start()``, from this process's settings (seconds).
    The API reports it on ``/health`` so a remote client can outwait a billed machine's boot.
    ``osworld`` counts too and adds 0: its VM is managed outside Operon, so ``start()`` boots nothing.
    Building a provider only reads settings and imports its small module (no docker, pyautogui or
    browser is loaded), and one that cannot be built here counts 0 instead of failing ``/health``."""
    return max(_budget_of(name) for name in _PROVIDERS)


def start_budget_s() -> float:
    """The longest this process's own run environment may spend in ``start()`` (seconds); 0 for the
    live desktop and any environment that boots nothing. ``/health`` reports it so a remote client waits
    only as long as this server's provider needs. Each provider declares its own (``start_budget_s``)."""
    try:
        return float(get_provider().start_budget_s)
    except Exception:  # /health is unauthenticated and must not fail: an unknown name or a provider that
        logger.debug("start_budget_s: could not build %r", environment_name(), exc_info=True)
        return 0.0  # cannot be built here boots nothing
