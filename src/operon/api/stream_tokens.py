"""Short-lived tokens for ``/ws/stream`` (KAN-89).

The stream shows the live screen and accepts control messages (resume, override,
input), so whoever holds a stream URL holds the run. Rather than putting the
long-lived API key on every stream connection, a client that already has the key
asks ``POST /app/api/stream-token`` for a token that:

- expires after ``OPERON_STREAM_TOKEN_TTL_S`` seconds (default 600) — it is checked
  only at the WebSocket handshake, so an open stream is not cut off;
- has a scope: ``control`` may send control messages, ``view`` may only watch,
  so a watch link can be handed out without handing out control.

Tokens live in this process's memory only; a server restart invalidates them all.
The client presents one as the subprotocol pair ``["x-stream-token", "<token>"]``.
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from typing import Any

from operon.core.settings import get_settings

SCOPES = ("view", "control")
_DEFAULT_TTL_S = 600
_MAX_TOKENS = 256


@dataclass(frozen=True)
class StreamToken:
    token: str
    scope: str
    expires_at: float


def _token_store() -> dict[str, Any]:
    """The process's tokens, on the runtime so a reset drops them (KAN-194)."""
    from operon.core.runtime import current_runtime

    return current_runtime().stream_tokens


def __getattr__(name: str) -> dict[str, Any]:
    # Tests and older callers still say ``stream_tokens._tokens``.
    if name == "_tokens":
        return _token_store()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def token_ttl_s() -> int:
    """``OPERON_STREAM_TOKEN_TTL_S``, clamped to 10 s .. 1 day; default 600."""
    return get_settings().stream_token_ttl_s


def _prune(now: float) -> None:
    tokens = _token_store()
    for key in [k for k, t in tokens.items() if t.expires_at <= now]:
        del tokens[key]
    if len(tokens) > _MAX_TOKENS:
        # Oldest first: a client that keeps minting cannot grow the table without bound.
        for key, _ in sorted(tokens.items(), key=lambda kv: kv[1].expires_at)[: len(tokens) - _MAX_TOKENS]:
            del tokens[key]


def mint(scope: str = "control", *, now: float | None = None) -> StreamToken:
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    now = time.time() if now is None else now
    _prune(now)
    token = StreamToken(secrets.token_urlsafe(24), scope, now + token_ttl_s())
    _token_store()[token.token] = token
    return token


def check(presented: str | None, *, now: float | None = None) -> str | None:
    """The token's scope when ``presented`` is a live token, else None."""
    if not presented:
        return None
    now = time.time() if now is None else now
    tokens = _token_store()
    for key, token in list(tokens.items()):
        # Constant-time compare so a guess learns nothing from timing.
        if secrets.compare_digest(key, presented):
            if token.expires_at <= now:
                tokens.pop(key, None)
                return None
            return token.scope
    return None


def revoke_all() -> None:
    _token_store().clear()
