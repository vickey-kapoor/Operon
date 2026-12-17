"""Azure VM provider (KAN-80, part 2): an existing Windows VM in Azure, started on demand.

COST: ``start()`` starts a billed VM. ``stop()`` deallocates it (``az vm deallocate``,
not just a guest shutdown), which is what ends compute billing. A failed start also
deallocates, and a failed deallocate raises loudly: the VM may still be billing.

How it works, in order:

1. ``az vm start`` (no wait), then poll ``az vm show -d`` until the VM is running and has
   a public address. Bounded by ``OPERON_AZURE_START_TIMEOUT``.
2. Write the one-time guest token to the VM over ssh, through the ssh command's stdin,
   and run the VM's ``OperonGuest`` scheduled task (set up once, see docs/environments.md).
   The task runs ``operon guest --host 127.0.0.1`` in the signed-in desktop session, so
   the guest listens on the VM's own loopback only. Why ssh and not ``az vm run-command``:
   run-command takes the script as an argument (the token would sit in this machine's
   process list and in the script Azure stores on the VM and the command output Azure
   keeps), and it runs outside the interactive desktop session. ssh stdin carries the
   token and nothing logs it.
3. Open ``ssh -N -L 127.0.0.1:<local>:127.0.0.1:<guest port>``. Operon talks to
   ``http://127.0.0.1:<local>``, so the guest link is never plain HTTP across a network
   and ``secret_endpoint_ok`` keeps its loopback-only rule unchanged.

The host key is always checked (``StrictHostKeyChecking=yes`` against the configured
known_hosts file, keyed by the VM name so a changed public address does not matter).
Every subprocess gets an argv list (no shell) and ``env=launch_env()``. No secret is
a setting: ``az`` uses its own login and ``ssh`` the user's key file.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from operon.core.launch_env import launch_env
from operon.core.settings import get_settings
from operon.environments.base import EnvironmentProvider, ProviderCheck
from operon.environments.guest import new_token

logger = logging.getLogger(__name__)

#: The scheduled task on the VM that runs ``operon guest`` in the desktop session.
GUEST_TASK = "OperonGuest"
#: Where the task's guest reads its token (on the VM).
GUEST_TOKEN_PATH = r"C:\operon-guest\token.txt"
# Fixed remote command. It has no ``$`` and takes the token from stdin, never from argv.
REMOTE_START_COMMAND = (
    'powershell -NoProfile -NonInteractive -Command "'
    "[Console]::In.ReadToEnd().Trim() | Set-Content -NoNewline -Path " + GUEST_TOKEN_PATH + "; "
    # The guest reads its token only at startup, and Task Scheduler does not start a second instance of a
    # running task: end any running guest first, so a VM that was already up picks up the new token.
    "schtasks /end /tn " + GUEST_TASK + "; "
    "schtasks /run /tn " + GUEST_TASK + '"'
)

#: Power states from which Operon starts the VM itself. Anything else, an unreadable state included, is
#: not Operon's to start or deallocate: it fails closed.
_START_STATES = frozenset({"VM deallocated", "VM stopped"})

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,89}$")
_USER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$")
_AZ_TIMEOUT_S = 60.0
_SSH_TIMEOUT_S = 60.0
_DEALLOCATE_TIMEOUT_S = 900.0
_POLL_S = 5.0

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class AzureVmError(RuntimeError):
    """The Azure VM could not be started, reached or released."""


def ssh_option_path(path: str) -> str:
    """A file path as an ssh ``-o`` value. OpenSSH splits the value on whitespace, so a path such as
    ``C:\\Users\\First Last\\kh`` is wrapped in double quotes, with a backslash or a double quote escaped."""
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def free_local_port() -> int:
    """A port nothing listens on right now (bound on loopback, then released)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class AzureVmProvider(EnvironmentProvider):
    name = "azure-vm"
    summary = (
        "An existing Windows VM in Azure, started on demand and deallocated after "
        "(starting it starts a billed VM)."
    )
    runs_on_host = False
    billed = True  # start() starts a billed VM

    def __init__(
        self,
        *,
        runner: Runner | None = None,
        popen: Callable[..., subprocess.Popen] | None = None,
        wait_guest: Callable[..., dict] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        which: Callable[[str], str | None] = shutil.which,
        port_picker: Callable[[], int] = free_local_port,
    ) -> None:
        settings = get_settings()
        self.vm = settings.azure_vm_name
        self.group = settings.azure_resource_group
        self.user = settings.azure_ssh_user
        self.known_hosts = settings.azure_ssh_known_hosts
        self.key = settings.azure_ssh_key
        self.guest_port = settings.azure_guest_port
        self.local_port = settings.azure_local_port
        self.start_timeout_s = float(settings.azure_start_timeout)
        self.guest_timeout_s = float(settings.azure_guest_timeout)
        self._run: Runner = runner or subprocess.run
        self._popen = popen or subprocess.Popen
        self._wait_guest = wait_guest
        self._sleep = sleep
        self._which = which
        self._pick_port = port_picker
        self._token: str | None = None
        self._endpoint: str | None = None
        self._tunnel: subprocess.Popen | None = None
        # True from the moment ``az vm start`` is sent until a deallocate succeeds.
        self._billing = False

    def platform(self) -> str:
        return "windows"

    # ── subprocesses ─────────────────────────────────────────────

    def _exec(self, argv: Sequence[str], *, timeout: float, input_text: str | None = None):
        return self._run(
            list(argv), capture_output=True, text=True, timeout=timeout, check=False,
            env=launch_env(), input=input_text,
        )

    def _exe(self, name: str) -> str:
        """The program's full path as ``which`` finds it. On Windows ``az`` is ``az.cmd`` and
        CreateProcess adds only ``.exe``, so a bare ``az`` fails without a shell."""
        return self._which(name) or name

    def _az(self, *args: str, timeout: float = _AZ_TIMEOUT_S):
        return self._exec([self._exe("az"), *args], timeout=timeout)

    def _power_state(self) -> str:
        """The VM's power state as Azure reports it ("" when it cannot be read)."""
        show = self._az("vm", "show", "-d", *self._vm_args(), "--query", "powerState", "--output", "tsv")
        return (show.stdout or "").strip() if show.returncode == 0 else ""

    def _vm_args(self) -> list[str]:
        return ["-g", self.group, "-n", self.vm]

    def _ssh_options(self) -> list[str]:
        options = [
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={ssh_option_path(self.known_hosts)}",
            "-o", f"HostKeyAlias={self.vm}",
            "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=15",
        ]
        if self.key:
            options += ["-o", "IdentitiesOnly=yes", "-i", self.key]
        return options

    # ── check ────────────────────────────────────────────────────

    def config_problems(self) -> list[str]:
        problems: list[str] = []
        if not self.vm or not _NAME_RE.match(self.vm):
            problems.append("Set OPERON_AZURE_VM_NAME to the VM's name (letters, digits, . _ -).")
        if not self.group or not _NAME_RE.match(self.group):
            problems.append("Set OPERON_AZURE_RESOURCE_GROUP to the VM's resource group.")
        if not self.user or not _USER_RE.match(self.user):
            problems.append("Set OPERON_AZURE_SSH_USER to the VM's ssh user name.")
        if not self.known_hosts:
            problems.append(
                "Set OPERON_AZURE_SSH_KNOWN_HOSTS to a known_hosts file with the VM's host key "
                f"under the name {self.vm or '<vm name>'} (check the fingerprint against the VM before trusting it)."
            )
        elif not Path(self.known_hosts).is_file():
            problems.append(f"The known_hosts file {self.known_hosts} does not exist.")
        if self.key and not Path(self.key).is_file():
            problems.append(f"The ssh key file {self.key} does not exist.")
        return problems

    def check(self) -> ProviderCheck:
        problems = self.config_problems()
        if self._which("az") is None:
            problems.append("The Azure CLI (az) is not installed.")
        else:
            try:
                login = self._az("account", "show", "--output", "none", timeout=30)
                if login.returncode != 0:
                    problems.append("The Azure CLI is not signed in. Run `az login`.")
            except (OSError, subprocess.TimeoutExpired) as exc:
                problems.append(f"The Azure CLI did not answer ({exc}).")
        if self._which("ssh") is None:
            problems.append("ssh is not installed (OpenSSH client).")
        return ProviderCheck(ok=not problems, problems=tuple(problems))

    # ── lifecycle ────────────────────────────────────────────────

    def _wait_running(self) -> str:
        """Poll until the VM is running with a public IP; returns that IP."""
        deadline = time.monotonic() + self.start_timeout_s
        last = "no answer yet"
        while True:
            show = self._az(
                "vm", "show", "-d", *self._vm_args(), "--query",
                "{power:powerState,ip:publicIps}", "--output", "json",
            )
            if show.returncode == 0:
                try:
                    info = json.loads(show.stdout or "{}")
                except ValueError:
                    info = {}
                power, ip = str(info.get("power") or ""), str(info.get("ip") or "").strip()
                last = f"power state {power or 'unknown'}, address {ip or 'none'}"
                if power == "VM running" and ip:
                    try:
                        ipaddress.ip_address(ip)
                    except ValueError as exc:
                        raise AzureVmError(f"azure-vm: the VM reported an address that is not an IP: {ip!r}") from exc
                    return ip
            else:
                last = f"az vm show failed (exit {show.returncode})"
            if time.monotonic() >= deadline:
                raise AzureVmError(
                    f"azure-vm: the VM was not running within {self.start_timeout_s:.0f}s ({last})."
                )
            self._sleep(_POLL_S)

    def _start_guest(self, ip: str) -> None:
        assert self._token is not None
        result = self._exec(
            [self._exe("ssh"), *self._ssh_options(), f"{self.user}@{ip}", REMOTE_START_COMMAND],
            timeout=_SSH_TIMEOUT_S, input_text=self._token,
        )
        if result.returncode != 0:
            # The token is only ever on stdin, but scrub it from what is shown anyway.
            detail = ((result.stderr or result.stdout or "").replace(self._token, "***").strip())[-400:]
            raise AzureVmError(f"azure-vm: could not start the guest over ssh (exit {result.returncode}): {detail}")

    def tunnel_argv(self, ip: str, local_port: int) -> list[str]:
        return [
            self._exe("ssh"), *self._ssh_options(),
            "-o", "ExitOnForwardFailure=yes",
            "-N", "-L", f"127.0.0.1:{local_port}:127.0.0.1:{self.guest_port}",
            f"{self.user}@{ip}",
        ]

    def _open_tunnel(self, ip: str) -> str:
        port = self.local_port or self._pick_port()
        self._tunnel = self._popen(
            self.tunnel_argv(ip, port), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env=launch_env(),
        )
        return f"http://127.0.0.1:{port}"

    def _wait_ready(self, endpoint: str) -> dict:
        from operon.environments.remote import GuestUnavailableError, wait_for_guest

        wait = self._wait_guest or wait_for_guest
        deadline = time.monotonic() + self.guest_timeout_s
        while True:
            if self._tunnel is not None and self._tunnel.poll() is not None:
                raise AzureVmError(
                    f"azure-vm: the ssh tunnel closed (exit {self._tunnel.returncode}) before the guest answered."
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AzureVmError(f"azure-vm: the guest did not answer within {self.guest_timeout_s:.0f}s.")
            try:
                return wait(endpoint, self._token or "", timeout_s=min(5.0, remaining), interval_s=1.0)
            except GuestUnavailableError:
                self._sleep(1.0)

    def start(self) -> None:
        if self._endpoint is not None:
            return
        problems = self.config_problems()
        if problems:
            raise AzureVmError("azure-vm: " + " ".join(problems))
        if self._billing:
            # An earlier start failed and its deallocate did not go through: that is still owed. Retry it
            # before reading the power state, which would now show our own running VM as someone else's.
            self.stop()
        self._token = new_token()
        try:
            state = self._power_state()
            if not state:
                raise AzureVmError(
                    f"azure-vm: could not read the power state of {self.vm}, so Operon cannot tell whether it is "
                    "someone else's running machine. It starts and deallocates nothing; check `az vm show` and try again."
                )
            if state not in _START_STATES and state != "VM running":
                # VM starting, stopping or deallocating: another session's change is in flight. Taking it
                # over would make Operon deallocate a machine it did not start, so do not touch it.
                raise AzureVmError(
                    f"azure-vm: {self.vm} is in a transitional state ({state!r}), so it is not Operon's to start "
                    "or deallocate. Wait until it is running or deallocated, then try again."
                )
            if state == "VM running":
                # Someone else's session (or a bench runner) may be using it: leave it as found.
                logger.info("azure-vm: %s was already running; Operon will not deallocate it", self.vm)
                self._billing = False
            else:
                logger.info("azure-vm: starting %s in %s (billed until deallocated)", self.vm, self.group)
                self._billing = True  # set before the call: a half-finished start still bills
                started = self._az("vm", "start", *self._vm_args(), "--no-wait")
                if started.returncode != 0:
                    raise AzureVmError(
                        f"azure-vm: az vm start failed (exit {started.returncode}): "
                        f"{(started.stderr or '').strip()[-400:]}"
                    )
            ip = self._wait_running()
            self._start_guest(ip)
            endpoint = self._open_tunnel(ip)
            self._wait_ready(endpoint)
            self._endpoint = endpoint
        except BaseException as exc:  # includes cancel and Ctrl+C: never leave the VM running
            try:
                self.stop()
            except (AzureVmError, OSError, subprocess.SubprocessError) as stop_exc:  # keep the original error, add the money warning
                logger.error("azure-vm: stop after a failed start also failed: %s", stop_exc)
                if isinstance(exc, Exception):
                    raise AzureVmError(f"{exc} | {stop_exc}") from exc
            raise
        logger.info("azure-vm: guest ready at %s", self._endpoint)

    def build_executor(self):
        if self._endpoint is None or self._token is None:
            raise RuntimeError("azure-vm: start() must finish before build_executor()")
        from operon.environments.remote import RemoteDesktopExecutor

        # A loopback address (the tunnel's end), so a typed secret is allowed to go to it
        # without any trusted_host: the guest itself is only reachable through the ssh tunnel.
        return RemoteDesktopExecutor(self._endpoint, self._token)

    def _close_tunnel(self) -> None:
        tunnel, self._tunnel = self._tunnel, None
        if tunnel is None:
            return
        try:
            if tunnel.poll() is None:
                tunnel.terminate()
                try:
                    tunnel.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    tunnel.kill()
                    tunnel.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            logger.warning("azure-vm: could not close the ssh tunnel cleanly", exc_info=True)

    @staticmethod
    def _deallocate_failed(message: str) -> AzureVmError:
        """Log the failure at error level and print it to stderr: it is about money, so it must
        reach the person even when nothing reads the log."""
        logger.error(message)
        print(message, file=sys.stderr, flush=True)
        return AzureVmError(message)

    def stop(self) -> None:
        """Close the tunnel, then deallocate (only a VM Operon started itself). Safe to call twice; raises when the deallocate fails."""
        self._endpoint = None
        self._close_tunnel()
        if not self._billing:
            return
        try:
            result = self._az("vm", "deallocate", *self._vm_args(), timeout=_DEALLOCATE_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise self._deallocate_failed(
                f"azure-vm: DEALLOCATE FAILED for {self.vm} ({exc}); the VM may still be billing. "
                f"Run: az vm deallocate -g {self.group} -n {self.vm}"
            ) from exc
        if result.returncode != 0:
            raise self._deallocate_failed(
                f"azure-vm: DEALLOCATE FAILED for {self.vm} (exit {result.returncode}); the VM may still be "
                f"billing. Run: az vm deallocate -g {self.group} -n {self.vm}. {(result.stderr or '').strip()[-300:]}"
            )
        self._billing = False
        self._token = None
        logger.info("azure-vm: %s deallocated", self.vm)

