"""What the Docker-backed guest providers share (KAN-374): ``linux-container`` and ``dockur-windows``."""

from __future__ import annotations

import ipaddress
import json
import logging
import subprocess
import time
from collections.abc import Callable, Sequence

from operon.core.launch_env import launch_env
from operon.environments.guest import DEFAULT_GUEST_PORT

logger = logging.getLogger(__name__)

#: The only address a guest port may be published on, and the only one Operon accepts from ``docker port``:
#: any other would expose the guest agent beyond this machine.
LOOPBACK = "127.0.0.1"

#: Seconds before the one retry of a ``docker network rm`` that failed.
NETWORK_RM_PAUSE_S = 1.0


class DockerGuestMixin:
    """``docker`` calls, the endpoint rules and the stop sequence. Mix in before ``GuestProvider``."""

    name: str
    _run: Callable[..., subprocess.CompletedProcess]
    container: str | None
    _endpoint: str | None
    #: Seconds ``docker stop`` waits for the guest to shut down before the force-remove; None skips the
    #: graceful stop (a throwaway container with nothing to flush).
    graceful_stop_s: int | None = None
    #: The container's own internal Docker network, when it has one; ``stop()`` removes it after the container.
    network: str | None = None
    #: That network's address on this machine, which the container can reach; set by ``internal_endpoint``.
    _gateway: str | None = None

    def _docker(self, args: Sequence[str], *, timeout: float = 60, env: dict | None = None,
                capture: bool = True) -> subprocess.CompletedProcess:
        return self._run(
            ["docker", *args],
            capture_output=capture,
            text=True,
            timeout=timeout,
            env=launch_env() if env is None else env,
            check=False,
        )

    def published_endpoint(self) -> str:
        """The guest's URL from ``docker port``. Only a loopback publish counts: ``run_args`` binds 127.0.0.1,
        and a port docker reports on any other address would expose the guest agent beyond this machine."""
        out = self._docker(["port", self.container or "", f"{DEFAULT_GUEST_PORT}/tcp"]).stdout or ""
        for line in out.splitlines():
            host, _, port = line.strip().rpartition(":")
            if port.isdigit() and host == LOOPBACK:
                return f"http://{LOOPBACK}:{port}"
        raise RuntimeError(
            f"{self.name}: no guest port published on {LOOPBACK} ({out.strip() or 'docker port said nothing'})"
        )

    def create_internal_network(self, name: str) -> None:
        """A Docker network with no route out. The name is kept first, so ``stop()`` removes a network
        that an interrupted call may have left."""
        self.network = name
        result = self._docker(["network", "create", "--internal", name])
        if result.returncode != 0:
            raise RuntimeError(
                f"{self.name}: docker network create failed: {(result.stderr or result.stdout).strip()}"
            )

    def internal_endpoint(self) -> str:
        """The guest's URL on its internal network, for a container with no published port. Only the
        container's own address counts: on that network alone, inside its subnet, not the gateway."""
        network = self.network or ""
        try:
            info = json.loads(self._docker(["network", "inspect", network]).stdout)[0]
            if info["Internal"] is not True:
                raise ValueError(f"network {network} is not internal")
            for config in info["IPAM"]["Config"]:
                subnet = ipaddress.ip_network(config["Subnet"])
                if subnet.version == 4:
                    break
            else:
                raise ValueError(f"network {network} has no IPv4 subnet")
            if not config.get("Gateway"):
                raise ValueError(f"docker lists no gateway for network {network}")
            gateway = ipaddress.ip_interface(config["Gateway"]).ip
            out = self._docker(["inspect", "--format", "{{json .NetworkSettings.Networks}}",
                                self.container or ""]).stdout
            attached = json.loads(out)
            if list(attached) != [network]:
                raise ValueError(f"the container is on {', '.join(attached) or 'no network'}, not only {network}")
            address = ipaddress.ip_address(attached[network]["IPAddress"])
            if address not in subnet or address == gateway:
                raise ValueError(f"the container's address {address} is not a guest address in {subnet}")
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise RuntimeError(f"{self.name}: no usable address on the internal network ({exc})") from exc
        self._gateway = str(gateway)
        return f"http://{address}:{DEFAULT_GUEST_PORT}"

    def _remove_network(self) -> None:
        if self.network is None:
            return
        network, self.network = self.network, None
        error = ""
        for attempt in range(2):
            if attempt:
                time.sleep(NETWORK_RM_PAUSE_S)
            try:
                result = self._docker(["network", "rm", network])
            except (OSError, subprocess.TimeoutExpired) as exc:
                error = str(exc)
                continue
            error = (result.stderr or result.stdout or "").strip()
            if result.returncode == 0 or "not found" in error:  # not found: it was never created
                return
        logger.warning("%s: could not remove the network %s (%s)", self.name, network, error)

    def guest_logs(self) -> str:
        try:
            return self._docker(["logs", "--tail", "30", self.container or ""]).stdout or ""
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def stop(self) -> None:
        if self.container is None:
            return
        name, self.container, self._endpoint, self._gateway = self.container, None, None, None
        try:
            self._remove_container(name)
        finally:  # a network can only go once its container has
            self._remove_network()

    def _remove_container(self, name: str) -> None:
        graceful = False
        if self.graceful_stop_s is not None:
            # A graceful stop first when the container keeps a disk between starts: `rm -f` is a SIGKILL
            # that can lose buffered writes. Force-remove only when the graceful stop fails.
            try:
                stopped = self._docker(["stop", "-t", str(self.graceful_stop_s), name],
                                       timeout=self.graceful_stop_s + 30)
                graceful = stopped.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                logger.warning("%s: graceful stop of %s failed; forcing removal", self.name, name, exc_info=True)
        try:
            self._docker(["rm", name] if graceful else ["rm", "-f", name], timeout=180 if self.graceful_stop_s else 60)
        except (OSError, subprocess.TimeoutExpired):
            logger.warning("%s: could not remove %s", self.name, name, exc_info=True)
