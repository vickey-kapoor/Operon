"""The secrets vault (KAN-103, ``OPERON_SECRETS``, default off).

The person stores a secret once with ``operon secrets set NAME``. The model never sees
the value: it writes ``{{secret:NAME}}`` as the text of a TYPE action, and the executor
swaps in the value at the last moment, in a local variable inside its type call. The
:class:`~operon.models.policy.AgentAction` is never changed, so every record of the action
(run files, logs, the model's conversation, the live view, reports) holds the placeholder.

Storage is one file per secret under ``<config dir>/secrets/``. On Windows each value is
encrypted with DPAPI (current-user scope, no new dependency). Elsewhere the file has mode
0600 in a 0700 folder and is NOT encrypted at rest: see docs/secrets.md.
"""

from __future__ import annotations

import contextvars
import ipaddress
import os
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from operon.core.paths import user_config_dir
from operon.core.settings import get_settings
from operon.core.urls import transport_host

NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
_PLACEHOLDER = re.compile(r"\{\{\s*secret:([^{}]*?)\s*\}\}")
_SUFFIX = ".secret"
REDACTED = "[secret]"


# Set by the guest agent around a request the host already filled in (KAN-103): the text is
# the secret itself, so the executor must not look for placeholders in it, must not use the
# clipboard for it, and must mask it in everything it returns.
HOST_FILLED: contextvars.ContextVar[bool] = contextvars.ContextVar("operon_secret_host_filled", default=False)


class SecretError(Exception):
    """A secret could not be stored or used. The message never contains a value."""


def valid_name(name: str) -> bool:
    return NAME_PATTERN.fullmatch(name) is not None


def vault_dir() -> Path:
    return user_config_dir() / "secrets"


def secrets_enabled() -> bool:
    return get_settings().secrets


def _path(name: str) -> Path:
    if not valid_name(name):
        raise SecretError(f"invalid secret name {name!r}: use 1-64 letters, digits, '_' or '-'")
    return vault_dir() / f"{name}{_SUFFIX}"


# -- storage ------------------------------------------------------------------------------


def _use_dpapi() -> bool:
    return sys.platform == "win32"


def _blob_call(function_name: str, data: bytes) -> bytes:
    """Run ``CryptProtectData`` / ``CryptUnprotectData`` over ``data`` (current user, no UI)."""
    if sys.platform != "win32":
        raise OSError("DPAPI is only available on Windows")
    import ctypes
    from ctypes import wintypes

    class DataBlob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    crypt32: Any = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    function = getattr(crypt32, function_name)
    function.restype = wintypes.BOOL
    # (data in, description, entropy, reserved, prompt, flags, data out): the description
    # slot is a pointer out for Unprotect and unused for Protect, so a plain pointer fits both.
    function.argtypes = [
        ctypes.POINTER(DataBlob), ctypes.c_void_p, ctypes.POINTER(DataBlob),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DataBlob),
    ]
    ui_forbidden = 0x1  # CRYPTPROTECT_UI_FORBIDDEN
    source = ctypes.create_string_buffer(data, len(data))
    blob_in = DataBlob(len(data), ctypes.cast(source, ctypes.POINTER(ctypes.c_char)))
    blob_out = DataBlob()
    ok = function(ctypes.byref(blob_in), None, None, None, None, ui_forbidden, ctypes.byref(blob_out))
    if not ok:
        raise SecretError(f"Windows could not {'encrypt' if function_name == 'CryptProtectData' else 'decrypt'} the secret")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(blob_out.pbData, ctypes.c_void_p))


def _encode(value: str) -> bytes:
    raw = value.encode("utf-8")
    return _blob_call("CryptProtectData", raw) if _use_dpapi() else raw


def _decode(blob: bytes) -> str:
    raw = _blob_call("CryptUnprotectData", blob) if _use_dpapi() else blob
    return raw.decode("utf-8")


def set_secret(name: str, value: str) -> None:
    """Store ``value`` under ``name`` (replacing any earlier one)."""
    path = _path(name)
    if not value:
        raise SecretError("a secret cannot be empty")
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True)
    if not _use_dpapi():
        os.chmod(folder, 0o700)
    data = _encode(value)
    tmp = path.with_suffix(".tmp")
    if _use_dpapi():
        # Whole or not at all: write beside it, then swap in.
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return
    # POSIX: create the file private from the first byte.
    descriptor = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def get_secret(name: str) -> str | None:
    """The stored value, or ``None`` when ``name`` is not in the vault."""
    path = _path(name)
    try:
        blob = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SecretError(f"could not read secret {name}: {exc.strerror or 'read error'}") from None
    return _decode(blob)


def list_secrets(*, strict: bool = False) -> list[str]:
    """The stored names, sorted. Never values.

    ``Path.glob`` drops a listing error silently, so with ``strict`` the folder is listed with ``os.scandir`` and a
    listing that fails (other than a missing folder) raises ``SecretError``: a masking caller then fails closed instead
    of masking a partial list (KAN-376)."""
    folder = vault_dir()
    if not strict:
        if not folder.is_dir():
            return []
        return sorted(p.name[: -len(_SUFFIX)] for p in folder.glob(f"*{_SUFFIX}") if valid_name(p.name[: -len(_SUFFIX)]))
    try:
        with os.scandir(folder) as scan:
            names = [e.name[: -len(_SUFFIX)] for e in scan if e.name.endswith(_SUFFIX)]
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise SecretError(f"could not list the secret vault: {exc.strerror or 'read error'}") from None
    return sorted(name for name in names if valid_name(name))


def delete_secret(name: str) -> bool:
    path = _path(name)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


# -- placeholders -------------------------------------------------------------------------


def has_placeholder(text: str | None) -> bool:
    return bool(text) and _PLACEHOLDER.search(text or "") is not None


def placeholders(text: str) -> list[str]:
    return [match.group() for match in _PLACEHOLDER.finditer(text)]


def mask_outside_placeholders(text: str, mask: Callable[[str], str]) -> str:
    """``mask`` applied to the text between placeholders and to each placeholder's name, never to its
    ``{{secret:`` and ``}}``: a saved copy still says which step typed a secret (``action_uses_secret``) even when
    a stored value equals "secret" (KAN-433), and a value written where the name goes is masked (KAN-441)."""

    def piece(part: str) -> str:
        return mask(part) if part else part

    parts: list[str] = []
    at = 0
    for match in _PLACEHOLDER.finditer(text):
        parts.append(piece(text[at : match.start()]))
        parts.append(text[match.start() : match.start(1)])
        parts.append(piece(match.group(1)))
        parts.append(text[match.end(1) : match.end()])
        at = match.end()
    parts.append(piece(text[at:]))
    return "".join(parts)


def _field(action: object, name: str) -> object:
    """``name`` of an action object or of an action as saved in run.jsonl (a dict)."""
    if isinstance(action, dict):
        return action.get(name)
    return getattr(action, name, None)


def action_uses_secret(action: object) -> bool:
    """True when ``action``, or any child of a batch, types a ``{{secret:NAME}}`` placeholder.

    ``action`` is an ``AgentAction`` or the same action as a dict from run.jsonl (the one
    walk both the loop and the cleaned run export use, KAN-103).
    """
    kind = _field(action, "action_type")
    kind = getattr(kind, "value", kind)
    text = _field(action, "text")
    if kind == "type" and isinstance(text, str) and has_placeholder(text):
        return True
    children = _field(action, "actions")
    if not isinstance(children, (list, tuple)):
        return False
    return any(action_uses_secret(child) for child in children)


def resolve_text(text: str) -> tuple[str, tuple[str, ...]]:
    """``(text with every placeholder replaced, the values used)``.

    Text without a placeholder comes back unchanged. Raises :class:`SecretError` when
    ``OPERON_SECRETS`` is off or a name is not in the vault, so the caller types nothing.
    """
    resolved, values, _spans = resolve_text_spans(text)
    return resolved, values


def resolve_text_spans(text: str) -> tuple[str, tuple[str, ...], tuple[tuple[int, int], ...]]:
    """Like :func:`resolve_text`, plus the exact ``(start, end)`` of each inserted value in the
    resolved text, in order (one per value). The spans come from where the placeholders sat, not
    from searching the text, so a value that also occurs next to plain text is located correctly."""
    if not has_placeholder(text):
        return text, (), ()
    if not secrets_enabled():
        raise SecretError("secrets are off: set OPERON_SECRETS=on to type {{secret:NAME}} placeholders")
    if not get_settings().trust_gate:
        raise SecretError("secrets need the trust gate on (OPERON_TRUST_GATE)")
    values: list[str] = []
    spans: list[tuple[int, int]] = []
    parts: list[str] = []
    at = 0  # next unread offset in text
    length = 0  # length of the resolved text so far
    for match in _PLACEHOLDER.finditer(text):
        name = match.group(1)
        if not valid_name(name):
            raise SecretError(f"invalid secret name {name!r}")
        value = get_secret(name)
        if value is None:
            raise SecretError(f"unknown secret {name}")
        before = text[at:match.start()]
        parts.append(before)
        length += len(before)
        spans.append((length, length + len(value)))
        parts.append(value)
        length += len(value)
        values.append(value)
        at = match.end()
    parts.append(text[at:])
    return "".join(parts), tuple(values), tuple(spans)


def resolve_for_type(text: str) -> tuple[str, tuple[str, ...]]:
    """``resolve_text``, except on a guest for a request the host already filled in: then the
    whole text is the secret and is not searched for placeholders again."""
    if HOST_FILLED.get():
        return text, ((text,) if text else ())
    return resolve_text(text)


def private_ip_literal(host: str) -> bool:
    """True for a loopback, private or link-local IP literal (never a name)."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private or address.is_link_local


def secret_endpoint_ok(url: str, trusted_host: str | None = None) -> bool:
    """May a secret be sent to ``url``? Only to loopback, or to exactly ``trusted_host``
    (the address a provider reported). Never to another address, private ranges included."""
    host = transport_host(url) or ""
    if host == "localhost" or (trusted_host is not None and host == trusted_host):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def redact(value: Any, secret_values: Iterable[str]) -> Any:
    """``value`` (a string, or a nested dict or list of them) with each of these known secrets masked.

    A thin call into ``operon.core.secret_text`` (KAN-376), so the JSON, URL, HTML, repr and base64 forms of each value
    are masked too. For callers that know the values they themselves filled in; to hide any stored secret, use the
    ``secret_text`` masker."""
    from operon.core import secret_text

    return secret_text.mask_values(value, secret_values)


def available_names() -> list[str]:
    """The names the model may use: empty when the flag is off."""
    return list_secrets() if secrets_enabled() else []


def secrets_hint(names: list[str]) -> str:
    """The advisory hint that tells the model what it may type. Names only, never values."""
    return (
        "Secrets are available by name: "
        + ", ".join(names)
        + ". To enter one, use it inside the text of a type action as {{secret:NAME}} (for example "
        "{{secret:" + names[0] + "}}); it is filled in for you and you will never see the value. "
        "Never ask the user to reveal a secret."
    )


def stored_secret_values(*, strict: bool = False) -> list[str]:
    """Every stored secret value, for masking a file that leaves this PC (KAN-103).

    Read whether or not ``OPERON_SECRETS`` is on, since values may have been stored earlier.
    Empty when there is no vault. A value that cannot be read is skipped, or with ``strict`` raises
    ``SecretError`` so the caller can fail closed. Nothing is logged: the values go to the caller only.
    """
    values: list[str] = []
    for name in list_secrets(strict=strict):
        try:
            value = get_secret(name)
        except (SecretError, UnicodeDecodeError, OSError):
            if strict:
                raise SecretError(f"could not read secret {name}") from None
            continue
        if value:
            values.append(value)
    return values


def signature() -> tuple[tuple[str, int, int, object], ...]:
    """``(file name, size, mtime_ns, digest)`` of each stored secret: changes when one is added, replaced or removed.

    The digest is a SHA-256 of the name and the file's raw bytes (encrypted on Windows, plaintext on POSIX), read without
    decrypting, so a replacement of the same size in the same mtime tick is seen on every OS (Windows reports no inode and
    keeps the creation time across a replace). The digest lives only in the caller's cache key, beside the needles.

    A file that cannot be read gets a fresh ``object()`` in place of its digest, which equals nothing: any read error
    counts as a change, so a cached needle set is never served past it, and so does a listing that fails part-way. A
    missing folder is an empty tuple."""
    import hashlib

    folder = vault_dir()
    entries: list[tuple[str, int, int, object]] = []
    try:
        with os.scandir(folder) as scan:
            for entry in scan:
                if not (entry.name.endswith(_SUFFIX) and valid_name(entry.name[: -len(_SUFFIX)])):
                    continue
                try:
                    stat = entry.stat()
                    digest = hashlib.sha256(entry.name.encode("utf-8") + b"\0" + (folder / entry.name).read_bytes())
                    entries.append((entry.name, stat.st_size, stat.st_mtime_ns, digest.hexdigest()))
                except OSError:
                    entries.append((entry.name, 0, 0, object()))
    except FileNotFoundError:  # no vault folder
        pass
    except OSError:  # the listing failed part-way: a change, never a stale hit
        entries.append(("", 0, 0, object()))
    return tuple(sorted(entries, key=lambda e: e[0]))
