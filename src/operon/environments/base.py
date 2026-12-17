"""The environment-provider interface (KAN-80)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class EnvironmentUnavailableError(RuntimeError):
    """The environment's own server (a VM or guest agent) failed or did not answer (KAN-369).

    Raised ``from`` the underlying httpx error, so a run that ends on it is labelled
    ``environment_error`` and not ``api_error`` (a model API failure)."""


@dataclass(frozen=True)
class ProviderCheck:
    """Whether a provider can run here, and if not, what is missing (plain sentences)."""

    ok: bool
    problems: tuple[str, ...] = field(default_factory=tuple)


class EnvironmentProvider(ABC):
    """One place a desktop run can happen.

    Lifecycle, as the API drives it: ``check()`` (cheap, no side effects), then
    ``start()`` once before the desktop loop is built, then ``build_executor()``,
    and ``stop()`` once at shutdown. ``start`` and ``stop`` must be safe to call
    twice; ``stop`` must not raise for a provider that never started.
    """

    #: Short name used in ``OPERON_ENVIRONMENT`` and in run reports.
    name: str = ""
    #: One plain sentence for listings (``operon envs``).
    summary: str = ""
    #: True for a provider built on a preview or unverified service; ``operon envs`` says so.
    experimental: bool = False
    #: True when the executor acts on the machine Operon itself runs on. False for a
    #: machine reached through the guest agent: then Operon's tools (files, web) must
    #: run inside it too, never on the host (``guest_tools_setting``).
    runs_on_host: bool = True
    #: True for a machine made for the run and wiped after (sandbox, container, benchmark VM):
    #: a run there hides open windows first, since there is nothing of yours to keep. False for
    #: the live desktop and for a lasting machine such as a cloud VM or Cloud PC.
    throwaway: bool = False

    @property
    def billed(self) -> bool:
        """True when ``start()`` starts a machine that bills while it runs (a cloud VM). Such a
        provider is never started at API boot (only on the first desktop run) and ``operon envs
        --try`` asks first. A subclass sets ``billed = True``, or overrides this when it depends
        on a setting."""
        return False

    @abstractmethod
    def platform(self) -> str:
        """``windows`` or ``linux``: picks the app catalog, prompt and executor."""

    def check(self) -> ProviderCheck:
        """Whether this provider can run on this machine right now."""
        return ProviderCheck(ok=True)

    def start(self) -> None:
        """Get the machine ready (boot a sandbox, start a container). No-op by default."""

    @abstractmethod
    def build_executor(self):
        """The desktop executor that drives this machine."""

    def stop(self) -> None:
        """Release the machine (close the sandbox, stop the container). No-op by default."""


def guest_tools_setting() -> str:
    """The ``OPERON_TOOLS`` value a guest machine should run with, so the tools the
    model is offered (declared on the host) are the ones the guest executes.
    Only the Gemini computer-use backend declares tools; any other backend: ``off``."""
    from operon.api.runtime_config import desktop_mode_config
    from operon.core.settings import get_settings

    if desktop_mode_config().backend != "computer_use":
        return "off"
    return (get_settings().tools or "").strip()
