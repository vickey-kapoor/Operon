"""What the Docker-backed guest providers share (KAN-374): ``linux-container`` and ``dockur-windows``."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable, Sequence

from operon.core.launch_env import launch_env
from operon.environments.guest import DEFAULT_GUEST_PORT

logger = logging.getLogger(__name__)

#: The only address a guest port may be published on, and the only one Operon accepts from ``docker port``:
#: any other would expose the guest agent beyond this machine.
LOOPBACK = "127.0.0.1"


class DockerGuestMixin:
    """``docker`` calls, the published-endpoint rule and the stop sequence. Mix in before ``GuestProvider``."""

    name: str
    _run: Callable[..., subprocess.CompletedProcess]
    container: str | None
    _endpoint: str | None
    #: Seconds ``docker stop`` waits for the guest to shut down before the force-remove; None skips the
    #: graceful stop (a throwaway container with nothing to flush).
    graceful_stop_s: int | None = None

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

    def guest_logs(self) -> str:
        try:
            return self._docker(["logs", "--tail", "30", self.container or ""]).stdout or ""
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def stop(self) -> None:
        if self.container is None:
            return
        name, self.container, self._endpoint = self.container, None, None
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
