"""Serve the phone's port beside the main API (KAN-557): 127.0.0.1 only, from the main app's lifespan."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import sys
from collections.abc import Iterator

import uvicorn

from operon.core.runtime import current_runtime
from operon.core.secret_text import error_for_api
from operon.core.settings import Settings

logger = logging.getLogger(__name__)


def no_limit_reason(settings: Settings) -> str | None:
    """Why no dollar limit would stop a browser task, or None: the scheduler's rule for unattended runs."""
    from operon.agent.backends.model_adapter.registry import ModelRegistryError
    from operon.api.scheduler import unpriced_model

    if not settings.max_task_usd:
        return "there is no dollar limit (set OPERON_MAX_TASK_USD above 0)"
    try:
        unpriced = unpriced_model("browser")
    except ModelRegistryError as exc:
        return error_for_api(exc)
    if unpriced is not None:
        return f"Operon has no price for the model {unpriced!r}, so a dollar limit could not stop a run"
    return None


def blocked_reason(settings: Settings) -> str | None:
    """Why remote tasks, though on, cannot keep their promises, or None."""
    if not settings.remote_user:
        return "OPERON_REMOTE_USER is empty (set it to your Tailscale login)"
    if not settings.trust_gate:
        return "OPERON_TRUST_GATE is off, so risky steps and saved secrets would not wait for a yes"
    if settings.allow_unauthenticated and not settings.api_keys:
        return (
            "OPERON_ALLOW_UNAUTHENTICATED is on, so a phone task's own browser could drive the main API "
            "without a key"
        )
    return no_limit_reason(settings)


class _Server(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield  # Ctrl+C and shutdown stay with the main server


class RemoteServer:
    def __init__(self, server: uvicorn.Server, task: asyncio.Task[None], sock: socket.socket) -> None:
        self._server, self._task, self._sock = server, task, sock

    async def stop(self) -> None:
        self._server.should_exit = True
        try:
            await asyncio.wait_for(self._task, timeout=10)
        except TimeoutError:
            logger.warning("remote: the phone port did not close in time")
        finally:
            self._sock.close()


def _bind(port: int) -> socket.socket:
    """Bound here, not by uvicorn, which ends the whole process when a port is busy."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)  # nobody else may share the port
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(100)
    except OSError:
        sock.close()
        raise
    return sock


async def _serve(server: uvicorn.Server, sock: socket.socket) -> None:
    try:
        await server.serve(sockets=[sock])
    except (Exception, SystemExit):
        logger.exception("remote: the phone port stopped")


async def start_remote_server(settings: Settings) -> RemoteServer | None:
    """Open the phone's port when remote tasks are on and safe to offer; else None, saying why in the log."""
    if not settings.remote:
        return None
    reason = blocked_reason(settings)
    if reason is None and settings.remote_port == current_runtime().api_port:
        # This runs before the main server binds, so taking the port here would stop the main API.
        reason = f"OPERON_REMOTE_PORT ({settings.remote_port}) is the main API's port; set another one"
    if reason is not None:
        logger.error("remote: the phone port is not opened: %s", reason)
        return None
    try:
        from operon.api.remote.app import create_remote_app

        sock = _bind(settings.remote_port)
        server = _Server(uvicorn.Config(
            create_remote_app(), lifespan="off", log_config=None, access_log=False, proxy_headers=False,
            server_header=False, ws="none", timeout_graceful_shutdown=5,
        ))
    except Exception as exc:
        logger.error("remote: the phone port %s is not opened: %s", settings.remote_port, exc)
        return None
    task = asyncio.create_task(_serve(server, sock))
    while not server.started and not task.done():
        await asyncio.sleep(0.01)
    if not server.started:
        sock.close()
        logger.error("remote: the phone port %s is not opened: its server ended while starting", settings.remote_port)
        return None
    logger.info("remote: listening for a paired phone on 127.0.0.1:%s", settings.remote_port)
    return RemoteServer(server, task, sock)
