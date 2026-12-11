"""API-key authentication for the Operon HTTP surface.

On by default. Every request except a small allowlist (health probes) must
present a matching ``X-API-Key`` header, or it is rejected with 401. The
accepted keys are ``API_KEYS`` (comma-separated) when it is set; otherwise the
server generates one random key on first start and keeps it in
``<runtime dir>/api-key`` (``.var/api-key``), where local clients (the benchmark
harness) read it. With ``API_KEYS`` unset,
``OPERON_ALLOW_UNAUTHENTICATED=true`` turns authentication off, for a throwaway
machine only.

Why this matters: the Operon API can drive a real browser/desktop. An
unauthenticated server is reachable by any local process, and a web page could
reach it through DNS rebinding if the Host check were ever bypassed.

Keys are compared in constant time to avoid leaking length/prefix via timing.
"""

from __future__ import annotations

import logging
import os
import secrets
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Header, HTTPException, Request, WebSocket, status

from operon.core.paths import runtime_dir
from operon.core.settings import get_settings

logger = logging.getLogger(__name__)

# Paths that must stay reachable without a key (liveness/readiness probes).
_OPEN_PATHS: frozenset[str] = frozenset({"/health"})


def auth_disabled() -> bool:
    """Whether ``OPERON_ALLOW_UNAUTHENTICATED`` explicitly turns authentication off."""
    return get_settings().allow_unauthenticated


def _env_api_keys() -> set[str]:
    return set(get_settings().api_keys)


def api_key_file() -> Path:
    """Where the generated local key lives when ``API_KEYS`` is unset."""
    return runtime_dir() / "api-key"


def _read_key_file(path: Path) -> str | None:
    try:
        key = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return key or None


def _key_cache() -> dict[Any, str]:
    """Generated keys by file path, on the runtime so a reset drops them (KAN-194).

    A request never re-reads the file, and a key file deleted while the server runs
    never turns authentication off.
    """
    from operon.core.runtime import current_runtime

    return current_runtime().local_api_keys


def __getattr__(name: str) -> dict[Any, str]:
    # Tests and older callers still say ``auth._local_keys``.
    if name == "_local_keys":
        return _key_cache()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def local_api_key() -> str:
    """The generated local key: read from ``api_key_file()``, created on first use."""
    path = api_key_file()
    cached = _key_cache().get(path)
    if cached is not None:
        return cached
    key = _read_key_file(path)
    if key is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            # another process created it first
            key = _read_key_file(path)
        else:
            key = secrets.token_urlsafe(32)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(key + "\n")
            logger.info("generated a local API key in %s", path)
        if key is None:
            raise RuntimeError(f"API key file {path} exists but is empty or unreadable")
    _key_cache()[path] = key
    return key


def configured_api_keys() -> set[str]:
    """The accepted API keys: ``API_KEYS``, else the generated local key. Empty ⇒ auth off,
    which happens only when ``API_KEYS`` is unset and ``OPERON_ALLOW_UNAUTHENTICATED`` is on."""
    env_keys = _env_api_keys()
    if env_keys:
        return env_keys
    return set() if auth_disabled() else {local_api_key()}


def client_api_key() -> str | None:
    """The key a local client should send: the first of ``API_KEYS``, else the generated
    key file if the server has written one. Never creates the file."""
    env_keys = list(get_settings().api_keys)
    if env_keys:
        return env_keys[0]
    return _read_key_file(api_key_file())


def configured_cors_origins() -> set[str]:
    """The browser origins allowed by ``CORS_ORIGINS`` (comma-separated). Empty ⇒ none."""
    return set(get_settings().cors_origins)


def _key_matches(presented: str, accepted: set[str]) -> bool:
    # constant-time compare against each configured key
    return any(secrets.compare_digest(presented, key) for key in accepted)


async def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """FastAPI dependency enforcing ``X-API-Key`` unless authentication is turned off."""
    accepted = configured_api_keys()
    if not accepted:
        return  # OPERON_ALLOW_UNAUTHENTICATED
    if request.url.path in _OPEN_PATHS:
        return  # health probes stay open
    if x_api_key is None or not _key_matches(x_api_key, accepted):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "X-API-Key"},
        )


def _offered_subprotocols(websocket: WebSocket) -> list[str]:
    return [
        p.strip()
        for p in websocket.headers.get("sec-websocket-protocol", "").split(",")
        if p.strip()
    ]


_CREDENTIAL_SUBPROTOCOLS = ("x-api-key", "x-stream-token")


def websocket_subprotocol(websocket: WebSocket) -> str | None:
    """The subprotocol to echo on accept: ``x-api-key`` or ``x-stream-token`` when the
    client offered it first.

    A browser that offers subprotocols drops the connection unless the server
    selects one, so the credential-carrying offer must be echoed back
    (whether or not auth is enabled) — never the credential itself.
    """
    protocols = _offered_subprotocols(websocket)
    return protocols[0] if protocols[:1] and protocols[0] in _CREDENTIAL_SUBPROTOCOLS else None


def websocket_api_key_ok(websocket: WebSocket) -> bool:
    """Whether a WebSocket handshake is authorized.

    No-op (returns True) when authentication is turned off. Browsers cannot set custom
    headers on a WebSocket, so the key comes as an ``x-api-key`` subprotocol value
    (client connects with subprotocols ``["x-api-key", "<key>"]``). A query-string
    key is not accepted: it would be written to access logs.
    """
    accepted = configured_api_keys()
    if not accepted:
        return True
    protocols = _offered_subprotocols(websocket)
    presented = protocols[1] if len(protocols) >= 2 and protocols[0] == "x-api-key" else None
    return presented is not None and _key_matches(presented, accepted)


def websocket_stream_scope(websocket: WebSocket) -> str | None:
    """What a WebSocket handshake may do on the stream: ``control``, ``view``, or None
    (refuse).

    The API key (``["x-api-key", key]``) gives control, as does a server with
    authentication turned off. A short-lived stream token (``["x-stream-token",
    token]``, see ``operon.api.stream_tokens``) gives the scope it was minted with.
    """
    from operon.api import stream_tokens

    protocols = _offered_subprotocols(websocket)
    if len(protocols) >= 2 and protocols[0] == "x-stream-token":
        scope = stream_tokens.check(protocols[1])
        if scope is not None:
            return scope
        # An expired or unknown token is refused even when auth is off: the client
        # asked to be judged by its token.
        return None
    return "control" if websocket_api_key_ok(websocket) else None


_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


def configured_allowed_hosts() -> set[str]:
    """Host names accepted in the ``Host`` header: loopback plus ``OPERON_ALLOWED_HOSTS``."""
    return set(_LOOPBACK_HOSTS) | set(get_settings().allowed_hosts)


def _host_name(host_header: str) -> str:
    """The name part of a ``Host`` header value, without port or IPv6 brackets."""
    host = host_header.strip().lower()
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


class TrustedHostMiddleware:
    """Refuse HTTP and WebSocket requests whose ``Host`` is not an allowed name.

    Always on. A web page that re-points its own domain at 127.0.0.1 (DNS
    rebinding) makes the browser treat this API as same-origin, which bypasses
    CORS; its requests still carry the page's domain in ``Host``, so they stop
    here. Extra names (a LAN host, a reverse proxy) go in ``OPERON_ALLOWED_HOSTS``.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        host = ""
        for name, value in scope.get("headers", []):
            if name == b"host":
                host = value.decode("latin-1")
                break
        if _host_name(host) in configured_allowed_hosts():
            await self.app(scope, receive, send)
            return
        logger.warning("refused request with untrusted Host header %r", host)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await send({
            "type": "http.response.start",
            "status": 400,
            "headers": [(b"content-type", b"text/plain; charset=utf-8")],
        })
        await send({"type": "http.response.body", "body": b"Invalid host header"})


def websocket_origin_ok(websocket: WebSocket) -> bool:
    """Whether a WebSocket handshake comes from an allowed browser origin.

    CORS does not apply to WebSockets, so without this check any page open in
    any browser on the host could connect to the stream and inject input. Unlike
    the API-key gate this is always on:

    - no ``Origin`` header ⇒ allowed (a non-browser client; browsers always send it)
    - an origin listed in ``CORS_ORIGINS`` ⇒ allowed
    - a same-origin page served by this server on a loopback host ⇒ allowed;
      loopback-only so a DNS-rebound name (whose Host matches its Origin)
      does not pass
    - anything else, including ``null`` ⇒ rejected
    """
    origin = websocket.headers.get("origin")
    if origin is None:
        return True
    if origin in configured_cors_origins():
        return True
    parts = urlsplit(origin)
    host_header = websocket.headers.get("host", "").lower()
    if parts.hostname not in _LOOPBACK_HOSTS:
        return False
    return parts.netloc.lower() == host_header
