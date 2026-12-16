"""Windows 365 Cloud PC provider (KAN-80 part 3). EXPERIMENTAL.

A Cloud PC has no inbound port, so Operon never opens the guest agent on a public address.
The user runs ``operon guest`` on the Cloud PC and brings its port to THIS machine's loopback
with a tunnel they control (for example ``ssh -R`` from the Cloud PC to a host of theirs, then
``ssh -L`` here, or any other forward). Operon only accepts the guest at
``http://127.0.0.1:<port>``: ``check()`` and ``start()`` refuse any other address, so a secret
typed into the Cloud PC is never sent over a network (``secret_endpoint_ok`` is not loosened).

Microsoft Graph is used only through ``GraphCloudPc``: read the Cloud PC (proves the id and the
token), and, only when ``OPERON_W365_POWER`` is on, power it on and off. The endpoints are
assumptions that must be checked before a real run (``docs/environments.md``). Both tokens come
from the credential store (``operon keys set``) and are sent only in a header, never logged.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from urllib.parse import quote, urlparse

import httpx

from operon.core.settings import get_settings
from operon.core.urls import transport_host
from operon.core.vault import redact, secret_endpoint_ok
from operon.environments.base import EnvironmentProvider, ProviderCheck

logger = logging.getLogger(__name__)

GRAPH_BASE_URL = "https://graph.microsoft.com/beta"
# ASSUMED, unverified against a live tenant: see docs/environments.md.
CLOUD_PC_PATH = "/deviceManagement/virtualEndpoint/cloudPCs/{id}"
POWER_ON_PATH = CLOUD_PC_PATH + "/powerOn"
POWER_OFF_PATH = CLOUD_PC_PATH + "/powerOff"
_GRAPH_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

TOKEN_HELP = "run `operon keys set {name}` (the credential store; OPERON_KEYRING=on on Linux)"


class GraphError(RuntimeError):
    """A Graph call failed. The message never holds the token."""


def loopback_guest_url_problem(url: str) -> str | None:
    """Why ``url`` may not be the guest (None when it is fine): http, loopback, a port, no path."""
    if not url:
        return "OPERON_W365_GUEST_URL is not set; it must be http://127.0.0.1:<port>, the forward to the guest on the Cloud PC."
    try:
        parts = urlparse(url)
        port = parts.port
    except ValueError:
        return f"OPERON_W365_GUEST_URL={url!r} is not a valid URL."
    if parts.scheme != "http" or (transport_host(url) or "") not in _LOOPBACK_HOSTS or not secret_endpoint_ok(url):
        return (
            "OPERON_W365_GUEST_URL must be http://127.0.0.1:<port> (a forward on this machine); "
            "the guest is never reached on a public address."
        )
    if port is None or parts.username or parts.password or parts.path not in ("", "/") or parts.query:
        return "OPERON_W365_GUEST_URL must be exactly http://127.0.0.1:<port>, with a port and nothing else."
    return None


class GraphCloudPc:
    """The few Graph calls the provider makes, behind one small class (swap the transport in tests)."""

    def __init__(self, token: str, *, base_url: str = GRAPH_BASE_URL,
                 transport: httpx.BaseTransport | None = None, timeout: httpx.Timeout = _GRAPH_TIMEOUT) -> None:
        self._token = token
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._timeout = timeout

    def _request(self, method: str, path_template: str, cloud_pc_id: str) -> httpx.Response:
        path = path_template.format(id=quote(cloud_pc_id, safe=""))
        try:
            with httpx.Client(
                base_url=self._base_url, timeout=self._timeout, transport=self._transport,
                trust_env=False, follow_redirects=False,
            ) as client:
                response = client.request(method, path, headers={"Authorization": f"Bearer {self._token}"})
        except httpx.HTTPError as exc:
            raise GraphError(f"Graph {method} {path_template} failed: {type(exc).__name__}") from None
        if response.status_code >= 300:
            detail = _graph_error_text(response, self._token)
            raise GraphError(f"Graph {method} {path_template} answered HTTP {response.status_code}{detail}")
        return response

    def get(self, cloud_pc_id: str) -> dict:
        data = self._request("GET", CLOUD_PC_PATH, cloud_pc_id).json()
        return data if isinstance(data, dict) else {}

    def power_on(self, cloud_pc_id: str) -> None:
        self._request("POST", POWER_ON_PATH, cloud_pc_id)

    def power_off(self, cloud_pc_id: str) -> None:
        self._request("POST", POWER_OFF_PATH, cloud_pc_id)


def _graph_error_text(response: httpx.Response, token: str) -> str:
    try:
        err = response.json().get("error") or {}
        text = f"{err.get('code', '')}: {err.get('message', '')}".strip(": ")
    except (ValueError, AttributeError):  # a non-JSON or non-object error body is simply not shown
        return ""
    return f" ({redact(text, [token])[:200]})" if text else ""


class Windows365Provider(EnvironmentProvider):
    name = "windows365"
    summary = (
        "A Windows 365 Cloud PC reached through a loopback forward to its guest agent "
        "(the Graph cloud PC APIs are in preview and unverified)."
    )
    experimental = True
    runs_on_host = False

    @property
    def billed(self) -> bool:
        """Billed only when Operon powers the Cloud PC on itself (``OPERON_W365_POWER``)."""
        return bool(self._settings.w365_power)

    def __init__(
        self,
        *,
        graph: GraphCloudPc | None = None,
        wait: Callable[..., object] | None = None,
        start_timeout_s: float | None = None,
    ) -> None:
        settings = get_settings()
        self._settings = settings
        self._graph = graph
        self._wait = wait
        self.start_timeout_s = float(settings.w365_start_timeout) if start_timeout_s is None else start_timeout_s
        self._started = False
        self._ready = False  # start() finished: the guest answered
        self._powered_on = False

    def platform(self) -> str:
        return "windows"

    def _problems(self) -> list[str]:
        s = self._settings
        problems: list[str] = []
        if self._graph is None and not s.w365_graph_token:
            problems.append("No Microsoft Graph token: " + TOKEN_HELP.format(name="W365_GRAPH_TOKEN") + ".")
        if not s.w365_guest_token:
            problems.append("No guest token: " + TOKEN_HELP.format(name="W365_GUEST_TOKEN")
                            + ", and start `operon guest` on the Cloud PC with the same token.")
        if not s.w365_cloud_pc_id:
            problems.append("OPERON_W365_CLOUD_PC_ID is not set (the Cloud PC's id).")
        url_problem = loopback_guest_url_problem(s.w365_guest_url)
        if url_problem:
            problems.append(url_problem)
        return problems

    def check(self) -> ProviderCheck:
        problems = self._problems()
        return ProviderCheck(ok=not problems, problems=tuple(problems))

    def _graph_client(self) -> GraphCloudPc:
        if self._graph is None:
            self._graph = GraphCloudPc(self._settings.w365_graph_token or "")
        return self._graph

    def start(self) -> None:
        if self._ready:
            return
        if self._started:
            self.stop()  # an earlier start failed and its power-off did not go through: retry it first
        problems = self._problems()
        if problems:
            raise RuntimeError("windows365: " + " ".join(problems))
        s = self._settings
        graph = self._graph_client()
        info = graph.get(s.w365_cloud_pc_id)  # proves the id and the token before anything is powered
        # A Cloud PC somebody else already has on is theirs: leave it on at stop (azure-vm's rule).
        # The preview API's power field is unverified, so only a clear "running" counts.
        reported = str(info.get("powerState") or info.get("power_state") or "").strip().lower()
        already_on = reported in {"running", "poweredon", "on"}
        if s.w365_power and already_on:
            logger.info("windows365: Cloud PC %s was already on; Operon will not power it off", s.w365_cloud_pc_id)
        # Set before anything can power the machine: a power-on that reaches Graph but then times
        # out or is interrupted still bills, so stop() must try a power-off.
        self._started = True
        self._powered_on = bool(s.w365_power) and not already_on
        try:
            if self._powered_on:
                graph.power_on(s.w365_cloud_pc_id)
            from operon.environments.remote import wait_for_guest

            wait = self._wait or wait_for_guest
            wait(s.w365_guest_url, s.w365_guest_token or "", timeout_s=self.start_timeout_s)
            self._ready = True
        except BaseException as exc:  # includes cancel and Ctrl+C: never leave a powered-on Cloud PC
            try:
                self.stop()
            except RuntimeError:  # the start failure is the error to show; stop() already warned
                pass
            if isinstance(exc, Exception):
                raise RuntimeError(f"windows365: {exc}") from exc
            raise
        logger.info("windows365: guest ready at %s", s.w365_guest_url)

    def build_executor(self):
        if not self._ready:
            raise RuntimeError("windows365: start() must finish before build_executor()")
        from operon.environments.remote import RemoteDesktopExecutor

        # No trusted_host: a secret goes only to loopback, which the URL check guarantees.
        return RemoteDesktopExecutor(self._settings.w365_guest_url, self._settings.w365_guest_token or "")

    def stop(self) -> None:
        if not self._started:
            return
        self._ready = False
        if self._powered_on:
            # The flags stay set until the power-off went through, so a failure here is retried by the
            # next stop() (a later start, a shutdown) instead of looking like a clean stop.
            try:
                self._graph_client().power_off(self._settings.w365_cloud_pc_id)
            except GraphError as exc:
                message = (f"windows365: could NOT power off Cloud PC {self._settings.w365_cloud_pc_id}: {exc}. "
                           "It may still be running and billing; power it off in the Windows 365 portal.")
                logger.error(message)
                print(message, file=sys.stderr, flush=True)
                raise RuntimeError(message) from exc
            self._powered_on = False
        self._started = False
