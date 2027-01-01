"""Runs the tools of the tool action channel (RFC 0002)."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

from operon.agent.tools import (
    HTTP_GET,
    LIST_DIR,
    READ_FILE,
    RUN_SHELL,
    TOOL_NAMES,
    WRITE_FILE,
    enabled_tools,
    pdf_text,
    tool_path,
)
from operon.core.addresses import PUBLIC, classify_address, is_metadata_name
from operon.core.launch_env import launch_env
from operon.core.secret_text import deferred_cut, masked_head
from operon.core.settings import get_settings, in_task_settings
from operon.core.untrusted import defuse, wrap
from operon.core.urls import parse_web_url
from operon.models.execution import ToolOutput

TEXT_LIMIT = 20_000
STREAM_LIMIT = 8_000
SHELL_TIMEOUT = 30
SHELL_TIMEOUT_MAX = 120
HTTP_TIMEOUT = 20.0
# KAN-690: with more than one address, each first gets this long to connect, so a dead one costs little.
HTTP_FIRST_CONNECT_S = 2.0
# How far past the limit ``_cut`` masks, at least (a longer encoded secret widens it): masking a whole huge file would
# stall the event loop.
_MASK_MARGIN = 100_000
PDF_TIMEOUT = 30
# Run by path, not imported: a child process that can be killed (KAN-397).
PDF_SCRIPT = Path(pdf_text.__file__)
_PDF_PROBLEMS = {
    pdf_text.EXIT_PASSWORD: "the PDF is password-protected",
    pdf_text.EXIT_NO_TEXT: "the PDF has no text (likely a scan): open it and read it on the screen",
    pdf_text.EXIT_UNREADABLE: "the PDF could not be read",
}


class ToolError(Exception):
    """The tool could not run; the message goes back to the model."""


def _cut(text: str, limit: int, total: int | None = None) -> str:
    """``text`` cut to ``limit`` for the model, a stored secret masked before the cut so none is left half
    (KAN-440). Text that fits stays as it is, and so does the cut when the secrets cannot be read. ``total`` is the
    true length when ``text`` is only the start of a longer one (KAN-449)."""
    total = len(text) if total is None else total
    marker = deferred_cut("text", text, limit, total, limit + _MASK_MARGIN)  # on a guest, Operon cuts (KAN-464)
    if marker is not None:
        return marker
    if total <= limit:
        return text
    return masked_head(text, limit, _MASK_MARGIN, total=total) + f"\n[cut: {total - limit} more characters]"


def _decode(data: bytes) -> str:
    """A file's text: UTF-16 when it starts with that byte-order mark (PowerShell's
    default on Windows), else UTF-8, with any bad bytes replaced."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8-sig", errors="replace")


def _is_pdf(path: Path) -> bool:
    with path.open("rb") as handle:
        head = handle.read(5)
    return head == b"%PDF-" or path.suffix.lower() == ".pdf"


def _string_arg(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"needs a non-empty '{key}'")
    return value


async def _kill_tree(process: asyncio.subprocess.Process) -> None:
    """Kill the process and everything it started, then reap it."""
    if process.returncode is None:
        try:
            # sys.platform, not os.name: mypy on Windows still type-checks the other
            # branch of an os.name check, and os.killpg is not there (KAN-194).
            if sys.platform == "win32":
                killer = await asyncio.create_subprocess_exec(
                    "taskkill", "/F", "/T", "/PID", str(process.pid),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await killer.wait()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        except OSError:
            pass
        try:
            process.kill()
        except ProcessLookupError:
            pass
    await process.wait()


async def _resolve(host: str, port: int) -> list[str]:
    """The addresses a host name resolves to (patched in tests)."""
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ToolError(f"failed: could not resolve {host}: {exc}") from None
    return [str(info[4][0]).split("%")[0] for info in infos]


async def _public_addresses(host: str, port: int) -> list[str]:
    """The addresses to try for a host; refuse if any resolved address is local,
    private or a cloud-metadata address (SSRF)."""
    if is_metadata_name(host):
        raise ToolError(f"refused: {host} resolves to a local, private or cloud-metadata address")
    if host.isdigit() and int(host) < 2**32:
        # A bare decimal IPv4 address (http://2130706433/ is 127.0.0.1): read it here, since
        # not every OS resolver does (Windows does not).
        addresses = [str(ipaddress.IPv4Address(int(host)))]
    else:
        try:
            async with asyncio.timeout(HTTP_TIMEOUT):  # KAN-690: a lookup that hangs fails closed
                addresses = await _resolve(host, port)
        except TimeoutError:
            raise ToolError(f"failed: could not resolve {host}: the lookup took too long") from None
    if not addresses:
        raise ToolError(f"failed: could not resolve {host}")
    for address in addresses:
        if classify_address(ipaddress.ip_address(address)) != PUBLIC:
            raise ToolError(f"refused: {host} resolves to a local, private or cloud-metadata address ({address})")
    return addresses


class ToolRunner:
    """Runs one tool call and returns its output. Tools the run did not turn on are refused."""

    def __init__(self, tools: tuple[str, ...]) -> None:
        self._tools = tools
        self._shells: dict[asyncio.subprocess.Process, str | None] = {}
        self._stopped: set[asyncio.subprocess.Process] = set()

    @property
    def tools(self) -> tuple[str, ...]:
        """The tools this call may use: as built, or a task's own inside its settings (KAN-639)."""
        return enabled_tools() if in_task_settings() else self._tools

    async def kill_running(self, run_id: str | None = None) -> int:
        """Kill the shell commands still running (of one run, or all when run_id is None)
        because the run was stopped; returns how many."""
        live = [p for p, owner in list(self._shells.items()) if p.returncode is None and run_id in (None, owner)]
        self._stopped.update(live)
        for process in live:
            await _kill_tree(process)
        return len(live)

    async def run(self, name: str, args: dict[str, Any] | None, run_id: str | None = None) -> ToolOutput:
        args = args or {}
        if name not in TOOL_NAMES:
            return ToolOutput(tool=name, ok=False, output=f"There is no tool named {name}.")
        if name not in self.tools:
            return ToolOutput(tool=name, ok=False, output=f"The {name} tool is not turned on for this run.")
        handler = {
            READ_FILE: lambda a: self._read_file(a, run_id),
            LIST_DIR: self._list_dir,
            WRITE_FILE: self._write_file,
            RUN_SHELL: lambda a: self._run_shell(a, run_id),
            HTTP_GET: self._http_get,
        }[name]
        try:
            return ToolOutput(tool=name, ok=True, output=await handler(args))
        except ToolError as exc:
            return ToolOutput(tool=name, ok=False, output=f"{name} {exc}")
        except OSError as exc:
            return ToolOutput(tool=name, ok=False, output=f"{name} failed: {exc}")

    async def _read_file(self, args: dict[str, Any], run_id: str | None = None) -> str:
        path = tool_path(_string_arg(args, "path"))
        if not path.is_file():
            raise ToolError(f"failed: {path} is not a file")
        settings = get_settings()
        if (settings.task_files or settings.file_limit_folder) and _is_pdf(path):
            text = await self._pdf_text(path, run_id)
            # A text at the reader's own cap is only the start of a longer one: a secret may be cut at its end (KAN-449).
            return _cut(text, TEXT_LIMIT, len(text) + (len(text) >= pdf_text.MAX_CHARS))
        return _cut(_decode(path.read_bytes()), TEXT_LIMIT)

    async def _pdf_text(self, path: Path, run_id: str | None) -> str:
        argv = [sys.executable, "-E", "-P", str(PDF_SCRIPT), str(path)]
        with tempfile.TemporaryFile() as out_file:
            try:
                code, stopped = await self._run_child(
                    argv, run_id, PDF_TIMEOUT, out_file, asyncio.subprocess.DEVNULL, cwd=None, no_window=True
                )
            except TimeoutError:
                raise ToolError(f"failed: reading the PDF took over {PDF_TIMEOUT} seconds and was stopped") from None
            if stopped:
                raise ToolError("was stopped (the run was stopped)")
            if code != 0:
                raise ToolError(f"failed: {_PDF_PROBLEMS.get(code or 0, _PDF_PROBLEMS[pdf_text.EXIT_UNREADABLE])}")
            out_file.seek(0)
            return out_file.read().decode("utf-8", errors="replace")

    async def _run_child(
        self, argv: list[str], run_id: str | None, timeout: float, stdout: Any, stderr: Any,
        *, cwd: str | None, no_window: bool = False,
    ) -> tuple[int | None, bool]:
        """Run one child process that a stop, a cancel or ``timeout`` kills with everything it started.
        Returns ``(exit code, whether a run stop killed it)``; raises ``TimeoutError``."""
        # Own process group / session, so a stop or timeout can kill the whole tree.
        group: dict[str, Any]
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP
            if no_window:
                flags |= subprocess.CREATE_NO_WINDOW
            group = {"creationflags": flags}
        else:
            group = {"start_new_session": True}
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            env=launch_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            **group,
        )
        self._shells[process] = run_id
        try:
            await asyncio.wait_for(process.wait(), timeout)
        except TimeoutError:
            await _kill_tree(process)
            raise
        except BaseException:
            await asyncio.shield(_kill_tree(process))
            raise
        finally:
            self._shells.pop(process, None)
            stopped = process in self._stopped
            self._stopped.discard(process)
        return process.returncode, stopped

    async def _list_dir(self, args: dict[str, Any]) -> str:
        path = tool_path(_string_arg(args, "path"))
        if not path.is_dir():
            raise ToolError(f"failed: {path} is not a folder")
        lines = []
        for entry in sorted(path.iterdir(), key=lambda p: p.name.casefold()):
            lines.append(f"{entry.name}\t{'dir' if entry.is_dir() else entry.stat().st_size}")
        return _cut("\n".join(lines) or "(empty folder)", TEXT_LIMIT)

    async def _write_file(self, args: dict[str, Any]) -> str:
        path = tool_path(_string_arg(args, "path"))
        content = args.get("content")
        if not isinstance(content, str):
            raise ToolError("needs 'content' as text")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        path.write_bytes(data)
        return f"Wrote {len(data)} bytes to {path}"

    async def _run_shell(self, args: dict[str, Any], run_id: str | None = None) -> str:
        command = _string_arg(args, "command")
        try:
            timeout = int(args.get("timeout_seconds") or SHELL_TIMEOUT)
        except (TypeError, ValueError):
            timeout = SHELL_TIMEOUT
        timeout = max(1, min(timeout, SHELL_TIMEOUT_MAX))
        if sys.platform == "win32":
            argv = [
                "powershell", "-NoProfile", "-NonInteractive", "-Command",
                "[Console]::OutputEncoding = [Text.Encoding]::UTF8; " + command,
            ]
        else:
            argv = ["bash", "-c", command]
        # Output goes to temporary files, not pipes: a program the command leaves running
        # (``start file.svg`` opens a viewer) inherits the shell's output handles, and
        # reading a pipe would then wait for that program to close, not for the shell.
        with tempfile.TemporaryFile() as out_file, tempfile.TemporaryFile() as err_file:
            try:
                code, stopped = await self._run_child(
                    argv, run_id, timeout, out_file, err_file, cwd=str(Path.home())
                )
            except TimeoutError:
                raise ToolError(f"timed out after {timeout} seconds and was stopped") from None
            if stopped:
                raise ToolError("was stopped (the run was stopped)")
            out_file.seek(0)
            err_file.seek(0)
            out = _cut(out_file.read().decode("utf-8", errors="replace"), STREAM_LIMIT)
            err = _cut(err_file.read().decode("utf-8", errors="replace"), STREAM_LIMIT)
        return f"exit code: {code}\nstdout:\n{out}\nstderr:\n{err}"

    async def _http_get(self, args: dict[str, Any]) -> str:
        url = _string_arg(args, "url").strip()
        # The host Chrome would open, not the one urllib/httpx read (a backslash is a slash).
        web = parse_web_url(url)
        if web.host is None or web.href is None:
            if web.scheme in ("http", "https") or url.lower().startswith(("http://", "https://")):
                raise ToolError("needs a valid URL")
            raise ToolError("only fetches http and https URLs")
        host = web.network_host or web.host
        href = web.href
        try:
            # Redirects are not followed: a redirect could leave the trust gate's domain
            # allowlist, so the model sees where it points and may fetch that URL next.
            try:
                parsed = httpx.URL(href)
            except (ValueError, UnicodeError, httpx.InvalidURL):
                raise ToolError("needs a valid URL") from None
            if not host:
                raise ToolError("needs a URL with a host")
            https = parsed.scheme == "https"
            port = parsed.port or (443 if https else 80)
            addresses = await _public_addresses(host, port)
            # Connect to an address that was checked, not to a second DNS answer
            # (rebinding); Host and the TLS name stay the real hostname.
            shown = f"[{host}]" if ":" in host else host
            host_header = shown if parsed.port is None else f"{shown}:{parsed.port}"
            extensions = {"sni_hostname": host} if https else {}
            # trust_env=False: an HTTPS_PROXY would tunnel to the pinned IP (httpcore then
            # ignores sni_hostname and fails certificate checks), and no environment proxy
            # may be a way around the address check, so the client always connects directly.
            async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=False, trust_env=False) as client:
                full = httpx.Timeout(HTTP_TIMEOUT)
                quick = httpx.Timeout(HTTP_TIMEOUT, connect=HTTP_FIRST_CONNECT_S)
                tries = [(ip, quick if len(addresses) > 1 else full) for ip in addresses]
                for index, (ip, timeout) in enumerate(tries):
                    try:
                        response = await client.get(
                            parsed.copy_with(host=ip), headers={"Host": host_header}, extensions=extensions,
                            timeout=timeout,
                        )
                        break
                    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                        # KAN-690: one that was only too slow gets the full time after the others.
                        if timeout is quick and isinstance(exc, httpx.ConnectTimeout):
                            tries.append((ip, full))
                        if index == len(tries) - 1:
                            raise
        except httpx.RemoteProtocolError as exc:
            # Its message can quote the server's raw bytes, which must not reach the model unmarked (KAN-564).
            raise ToolError(f"failed: {exc.__class__.__name__}: the server's reply was malformed") from None
        except httpx.HTTPError as exc:
            raise ToolError(f"failed: {exc.__class__.__name__}: {exc}") from None
        head = f"content-type: {response.headers.get('content-type', '')}"
        location = response.headers.get("location")
        if location:
            head += f"\nlocation: {location}"
        # Everything the server wrote goes inside the mark (KAN-564). Defused before the cut: on a guest the host fills
        # in the cut text later (KAN-464). Wrapped after it, so the closing mark is never cut off.
        body = _cut(defuse(response.text), TEXT_LIMIT)
        return f"status: {response.status_code}\n" + wrap(f"{defuse(head)}\n\n{body}")
