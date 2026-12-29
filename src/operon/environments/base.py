"""The environment-provider interface (KAN-80)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

# Errors that mean an action's request may already have run on the machine: no answer in time, the reply
# dropped or unreadable, or a server error status (a machine's server answers 500 on its own exceptions;
# OSWorld's does on its command timeout). A 4xx (say, no /execute endpoint) means the command never ran.
# A write that broke off counts too: part of the request, or all of it, may have arrived (KAN-439).
_REACHED_MACHINE_ERRORS = (httpx.ReadTimeout, httpx.WriteTimeout, httpx.RemoteProtocolError, httpx.ReadError,
                           httpx.WriteError, httpx.CloseError, httpx.DecodingError)


def request_may_have_run(exc: BaseException) -> bool:
    """False only when the request surely never ran on the machine (KAN-429)."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    # A reply that is not JSON came back after the command ran. This holds only when nothing before
    # the send can raise ValueError: OSWorld's script is built from repr() of the text and int coordinates,
    # so encoding the request never fails. A caller that cannot promise that must pass only httpx errors.
    return isinstance(exc, (*_REACHED_MACHINE_ERRORS, ValueError))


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
    #: True when the machine is managed outside Operon (the OSWorld VM at a URL): ``start()`` boots
    #: nothing and there is no guest agent to start, so ``GuestProvider`` and ``start_budget_s`` do not apply.
    external_machine: bool = False

    @property
    def start_budget_s(self) -> float:
        """The longest ``start()`` may take, in seconds, from this provider's own settings (KAN-375).
        0 for a provider that boots nothing. The API reports it on ``/health`` and the CLI sizes its
        wait from it, so a provider that boots a machine sets it here, never in ``registry.py``."""
        return 0.0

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

    def alive(self) -> bool:
        """Whether a started machine still answers, asked before a new task (KAN-607). False means
        it is stopped and replaced. May block. True for a provider that cannot lose its machine this way."""
        return True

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


class GuestProvider(EnvironmentProvider):
    """A provider whose desktop runs on a guest machine, driven through the guest agent (KAN-374).

    It owns what every such provider repeated by hand: the guest token and endpoint, the wait for the
    guest (with the guest's last log lines in the error, and the machine stopped, when it never
    answers), the "start() must finish before build_executor()" guard, and the settings every guest
    needs (``guest_env``). A subclass supplies only boot, ``guest_logs`` and teardown (``stop``).
    """

    runs_on_host = False
    #: True when the guest can read screen structure (the Linux guest's AT-SPI, KAN-272), so the host's
    #: ``OPERON_STRUCTURE`` and ``OPERON_STRUCTURE_READ`` opt-ins are passed to it. Windows guests have no structure backend yet (KAN-275).
    guest_structure: bool = False
    #: The heading of the guest's log lines in a start error.
    guest_log_title: str = "Guest log"

    _token: str | None = None
    _endpoint: str | None = None

    def guest_env(self) -> dict[str, str]:
        """The settings every guest machine runs with (name -> value): the tools the model is offered,
        and, for a guest that supports it, the structure opt-in."""
        env: dict[str, str] = {}
        tools = guest_tools_setting()
        if tools:
            env["OPERON_TOOLS"] = tools
        if self.guest_structure:
            from operon.core.settings import get_settings

            if get_settings().structure:
                env["OPERON_STRUCTURE"] = "on"
            if get_settings().structure_read:
                env["OPERON_STRUCTURE_READ"] = "on"
        return env

    def guest_logs(self) -> str:
        """The guest's last log lines, for a start error. Empty when the machine has none to show."""
        return ""

    def guest_trusted_host(self) -> str | None:
        """The guest's own address when a secret may be sent to it though it is not loopback."""
        return None

    def await_guest(self, find_endpoint: Callable[[], str], token: str, timeout_s: float) -> None:
        """Find the guest's endpoint, wait until it answers, and keep it in ``_endpoint``. On any
        failure, including a cancel or Ctrl+C, take the last log lines, ``stop()`` the machine so it is
        never left running, and raise (an ``Exception`` is re-raised with the log lines added)."""
        try:
            self._endpoint = find_endpoint()
            from operon.environments.remote import wait_for_guest

            wait_for_guest(self._endpoint, token, timeout_s=timeout_s)
        except BaseException as exc:
            logs = ""
            try:
                # A cancel or Ctrl+C goes straight to stop(): no slow log read first. Only a failure
                # that will be reported takes the log, and stop() runs even if that read is interrupted.
                if isinstance(exc, Exception):
                    try:
                        logs = self.guest_logs()
                    except Exception:  # the log is a courtesy; the start failure is the error to show
                        logs = ""
            finally:
                self.stop()
            if isinstance(exc, Exception):
                raise RuntimeError(f"{exc}\n{self.guest_log_title}:\n{logs.strip()}") from exc
            raise

    def build_executor(self):
        if self._endpoint is None or self._token is None:
            raise RuntimeError(f"{self.name}: start() must finish before build_executor()")
        from operon.environments.remote import RemoteDesktopExecutor

        return RemoteDesktopExecutor(self._endpoint, self._token, trusted_host=self.guest_trusted_host())

    def alive(self) -> bool:
        if self._endpoint is None or self._token is None:
            return True  # never started: nothing to replace
        from operon.environments import remote

        return remote.probe_guest(self._endpoint, self._token)

    def reconnect(self, executor) -> None:
        """Point an executor built on an earlier machine at this started one (KAN-607)."""
        if self._endpoint is None or self._token is None:
            raise RuntimeError(f"{self.name}: start() must finish before reconnect()")
        executor.reconnect(self._endpoint, self._token, trusted_host=self.guest_trusted_host())
