"""Paired phones (KAN-557): pairing codes, device keys and the daily start count.

``operon remote`` and the server are separate processes, so everything lives in one owner-only file under the
runtime folder, changed only while holding a lock file. Only hashes of codes and keys are stored. A file that
cannot be read or understood raises ``PairingError``, and every caller refuses on it."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import Field

from operon.core.paths import remote_access_file
from operon.models.common import StrictModel

CODE_TTL_S = 10 * 60
CODE_TRIES = 5
DEVICE_TTL_S = 30 * 24 * 60 * 60
STARTS_PER_DAY = 10
_DAY_S = 24 * 60 * 60
_USED_EVERY_S = 60  # how stale "last used" may get, so a polling phone does not rewrite the file each time
_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I/L
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,39}")


class PairingError(RuntimeError):
    """The pairing state cannot be read or written, or a name cannot be used."""


class _Code(StrictModel):
    salt: str = Field(pattern=r"^[0-9a-f]{32}$")
    digest: str
    expires: float
    tries: int = 0
    name: str


class _Device(StrictModel):
    digest: str
    created: float
    expires: float
    last_used: float | None = None


class _State(StrictModel):
    code: _Code | None = None
    devices: dict[str, _Device] = Field(default_factory=dict)
    starts: list[float] = Field(default_factory=list)


class Code(NamedTuple):
    code: str
    name: str


class Device(NamedTuple):
    token: str
    name: str
    expires: float


def state_file() -> Path:
    return remote_access_file()


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


def _code_digest(salt: str, code: str) -> str:
    """A short code is keyed with its own random salt, so no table made in advance finds it from the file."""
    return hmac.new(bytes.fromhex(salt), code.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()


@contextmanager
def _locked() -> Iterator[None]:
    """One process at a time, so the server cannot write back a device the CLI just removed."""
    path = state_file().with_suffix(".lock")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        raise PairingError(f"cannot open the pairing lock: {type(exc).__name__}") from exc
    try:
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as exc:
            raise PairingError(f"cannot lock the pairing state: {type(exc).__name__}") from exc
        yield
    finally:
        os.close(fd)  # closing the file releases the lock


def _read() -> _State:
    try:
        text = state_file().read_text(encoding="utf-8")
    except FileNotFoundError:
        return _State()
    except (OSError, UnicodeError) as exc:
        raise PairingError(f"cannot read {state_file().name}: {type(exc).__name__}") from exc
    try:
        return _State.model_validate_json(text)
    except ValueError:
        # No ``from``: the parse error quotes the file.
        raise PairingError(f"{state_file().name} is damaged; `operon remote remove --all` starts it again") from None


def _write(state: _State) -> None:
    path = state_file()
    temporary = path.with_name(f"{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state.model_dump(mode="json"), handle, indent=2)  # hashes and times, no typed text
        os.replace(temporary, path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise PairingError(f"cannot write {path.name}: {type(exc).__name__}") from exc


def _free_name(devices: dict[str, _Device]) -> str:
    name, number = "phone", 1
    while name in devices:
        number += 1
        name = f"phone-{number}"
    return name


def create_code(name: str | None) -> Code:
    """A new one-time code, replacing any waiting one. A device with the same ``name`` is replaced on use."""
    if name is not None and not _NAME_RE.fullmatch(name):
        raise PairingError("a device name is 1 to 40 letters, digits, spaces, '.', '_' or '-'")
    raw = "".join(secrets.choice(_ALPHABET) for _ in range(8))
    with _locked():
        state = _read()
        name = name or _free_name(state.devices)
        salt = secrets.token_hex(16)
        state.code = _Code(salt=salt, digest=_code_digest(salt, raw), expires=time.time() + CODE_TTL_S, name=name)
        _write(state)
    return Code(f"{raw[:4]}-{raw[4:]}", name)


def claim(code: str) -> Device | None:
    """Trade the code for a device key, once. None for a wrong, used, old or cancelled code."""
    typed = "".join(ch for ch in code.upper() if ch.isalnum())
    with _locked():
        state = _read()
        waiting = state.code
        if waiting is None:
            return None
        now = time.time()
        if now >= waiting.expires:
            state.code = None
            _write(state)
            return None
        if not hmac.compare_digest(_code_digest(waiting.salt, typed), waiting.digest):
            waiting.tries += 1
            if waiting.tries >= CODE_TRIES:
                state.code = None
            _write(state)
            return None
        token = secrets.token_urlsafe(32)
        state.code = None
        state.devices[waiting.name] = _Device(digest=_digest(token), created=now, expires=now + DEVICE_TTL_S)
        _write(state)
    return Device(token, waiting.name, now + DEVICE_TTL_S)


def check_device(token: str) -> str | None:
    """The name of the unexpired device holding ``token``, else None. Records when it was used."""
    digest = _digest(token)
    with _locked():
        state = _read()
        now = time.time()
        found = None
        for name, device in state.devices.items():  # every entry, so the time does not say which matched
            if hmac.compare_digest(digest, device.digest) and now < device.expires:
                found = name
        if found is not None:
            device = state.devices[found]
            if device.last_used is None or now - device.last_used >= _USED_EVERY_S:
                device.last_used = now
                _write(state)
    return found


def list_devices() -> list[dict[str, Any]]:
    with _locked():
        state = _read()
    return [
        {"name": name, "created": d.created, "expires": d.expires, "last_used": d.last_used}
        for name, d in state.devices.items()
    ]


def remove(name: str | None) -> list[str]:
    """Remove one device, or all of them and any waiting code (``name`` None). Returns the names removed.
    Removing all also replaces a damaged file."""
    with _locked():
        try:
            state = _read()
        except PairingError:
            if name is not None:
                raise
            state = _State()
        if name is None:
            removed, state.devices, state.code = list(state.devices), {}, None
        else:
            removed = [name] if state.devices.pop(name, None) is not None else []
        _write(state)
    return removed


def reserve_start() -> bool:
    """Count one start from a phone. False, counting nothing, when the last 24 hours already hold the limit."""
    with _locked():
        state = _read()
        now = time.time()
        state.starts = [at for at in state.starts if at > now - _DAY_S]
        if len(state.starts) >= STARTS_PER_DAY:
            return False
        state.starts.append(now)
        _write(state)
    return True
