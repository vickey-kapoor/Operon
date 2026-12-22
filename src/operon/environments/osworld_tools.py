"""File and shell tools that run ON the OSWorld VM (KAN-273).

``ToolRunner`` acts on the machine running Operon. For an OSWorld task the files and shell
that matter are the VM's, so this runner does the same four tools there: each call is one
``python3 -c`` command sent through the VM server's ``/execute`` (``shell`` false, see
``OSWorldExecutor._shell``). Arguments travel base64-encoded inside the script, never
interpolated as text, so no quote or newline in a path or file's content can change the
script. ``http_get`` is a pure network fetch with its own address guard, so it stays on the
host's ``ToolRunner``.

Limits and wording match ``ToolRunner``. One difference: a command must finish well inside
OSWorld's 120 s /execute limit (KAN-301), so a shell command's timeout is capped at
``SHELL_TIMEOUT_VM_MAX`` seconds, not 120.
"""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from operon.agent.tools import (
    HTTP_GET,
    LIST_DIR,
    READ_FILE,
    TOOL_NAMES,
    WRITE_FILE,
)
from operon.agent.tools import runner as tool_runner
from operon.agent.tools.runner import (
    SHELL_TIMEOUT,
    STREAM_LIMIT,
    TEXT_LIMIT,
    ToolError,
    ToolRunner,
    _string_arg,
)
from operon.core.secret_text import cut_without_fragment
from operon.environments.base import request_may_have_run
from operon.models.execution import ToolOutput

# KAN-301: the VM server stops a command after 120 s and the request limit is 120 s too, and the
# python start-up and the answer need room. Same budget as one TYPE command (osworld.py).
SHELL_TIMEOUT_VM_MAX = 60
WRITE_CHUNK_BYTES = 36_000  # raw bytes per /execute: base64 twice is about 64 KB, far under Linux's 128 KB limit
WRITE_SINGLE_MAX_JSON = 48_000  # a write whose JSON arguments fit this goes in one command
KILL_TIMEOUT = 5.0  # bound on the kill sent after a cancel

Shell = Callable[[list[str]], Awaitable[dict[str, Any]]]

_PRELUDE = '''\
import base64, json, os, stat, sys
a = json.loads(base64.b64decode("{b64}").decode("utf-8"))
class Refused(Exception):
    pass
def home_path(raw):
    # The lexical absolute path must equal its real path: a path through a symlink on the VM (a
    # symlinked folder or file; for a write, the nearest existing part) is refused, so the host's
    # OPERON_ALLOWED_FILE_ROOTS check cannot be sidestepped by a link only the VM can see.
    home = os.path.realpath(os.path.expanduser("~"))
    raw = raw.strip()
    p = home + raw[1:] if raw == "~" or raw.startswith("~/") else os.path.expanduser(raw)
    if not os.path.isabs(p):
        p = os.path.join(home, p)
    p = os.path.abspath(p)
    q = p
    while not os.path.lexists(q):
        q = os.path.dirname(q)
    if os.path.realpath(q) != q:
        raise Refused(p)
    return p
def out(**kw):
    sys.stdout.write("\\n" + json.dumps(kw) + "\\n")
try:
'''

_FOOT = '''
except Refused as exc:
    out(error="refused: %s goes through a symlink on the VM" % exc)
except OSError as exc:
    out(error="failed: %s" % exc)
'''

_READ = '''\
    p = home_path(a["path"])
    if not os.path.isfile(p):
        out(error="failed: %s is not a file" % p)
    else:
        with open(p, "rb") as f:
            data = f.read()
        if data[:2] in (b"\\xff\\xfe", b"\\xfe\\xff"):
            text = data.decode("utf-16", errors="replace")
        else:
            text = data.decode("utf-8-sig", errors="replace")
        out(text=text[:{limit}], total=len(text))
'''

_LIST = '''\
    p = home_path(a["path"])
    if not os.path.isdir(p):
        out(error="failed: %s is not a folder" % p)
    else:
        lines = []
        for name in sorted(os.listdir(p), key=str.casefold):
            full = os.path.join(p, name)
            if os.path.isdir(full):
                lines.append(name + "\\tdir")
            else:
                try:
                    size = os.stat(full).st_size
                except OSError:
                    size = 0
                lines.append("%s\\t%d" % (name, size))
        text = "\\n".join(lines) or "(empty folder)"
        out(text=text[:{limit}], total=len(text))
'''

_WRITE = '''\
    p = home_path(a["path"])
    data = a["content"].encode("utf-8")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)
    out(text="Wrote %d bytes to %s" % (len(data), p))
'''

# Large content (KAN-273): one /execute argument is limited to about 128 KB by Linux, so the bytes go in
# bounded chunks appended to a temp file next to the target, then one command checks the size and renames.
_WRITE_CHUNK = '''\
    p = home_path(a["path"])
    tmp = p + a["suffix"]
    if a["first"]:
        os.makedirs(os.path.dirname(p), exist_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if a["first"] else os.O_APPEND), 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(base64.b64decode(a["chunk"]))
    out(text="ok")
'''

_WRITE_FINISH = '''\
    p = home_path(a["path"])
    tmp = p + a["suffix"]
    if os.path.getsize(tmp) != a["size"]:
        raise OSError("the chunks did not add up to %d bytes" % a["size"])
    try:
        os.chmod(tmp, stat.S_IMODE(os.stat(p).st_mode))
    except OSError:
        pass
    os.replace(tmp, p)
    out(text="Wrote %d bytes to %s" % (a["size"], p))
'''

_WRITE_CLEAN = '''\
    p = home_path(a["path"])
    os.remove(p + a["suffix"])
'''

# The command runs in its own session with output in temporary files (a program it leaves running
# keeps the pipe open), as ToolRunner does. SIGTERM to this script (a stop) kills that session.
_SHELL = '''\
    import signal, subprocess, tempfile
    # run token: {token}
    with tempfile.TemporaryFile() as o, tempfile.TemporaryFile() as e:
        proc = subprocess.Popen(["bash", "-c", a["command"]], cwd=os.path.expanduser("~"),
                                stdin=subprocess.DEVNULL, stdout=o, stderr=e, start_new_session=True)
        def _kill(*_):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
        def _term(*_):
            _kill()
            out(stopped=True)
            sys.stdout.flush()
            os._exit(0)
        signal.signal(signal.SIGTERM, _term)
        timed_out = False
        try:
            proc.wait(timeout=a["timeout"])
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill()
            proc.wait()
        o.seek(0)
        e.seek(0)
        so = o.read().decode("utf-8", errors="replace")
        se = e.read().decode("utf-8", errors="replace")
        out(rc=proc.returncode, timed_out=timed_out, out=so[:{limit}], out_total=len(so),
            err=se[:{limit}], err_total=len(se))
'''

# Finds the run's script by its token (never itself) and sends it SIGTERM.
_KILL = '''\
import os, signal
token = "{token}"
for pid in os.listdir("/proc"):
    if not pid.isdigit() or int(pid) == os.getpid():
        continue
    try:
        with open("/proc/%s/cmdline" % pid, "rb") as f:
            if token.encode() in f.read():
                os.kill(int(pid), signal.SIGTERM)
    except OSError:
        pass
'''


def _script(body: str, args: dict[str, Any], *, limit: int = TEXT_LIMIT, token: str = "") -> str:
    b64 = base64.b64encode(json.dumps(args).encode("utf-8")).decode("ascii")
    return _PRELUDE.replace("{b64}", b64) + body.replace("{limit}", str(limit)).replace("{token}", token) + _FOOT


def _window(limit: int) -> int:
    """How many characters of a text the VM sends back: stored secrets are never sent to it, so Operon masks and
    cuts here (KAN-449). OSWorld's /execute returns all of stdout (a shell reply: two of 108,000 at most).
    The margin is the fixed one, so the VM learns nothing about the secrets, not even a length: ``_cut`` drops more."""
    return limit + tool_runner._MASK_MARGIN


class OSWorldToolRunner:
    """``ToolRunner``'s interface (``run``, ``kill_running``, ``tools``) over an OSWorld VM."""

    def __init__(self, tools: tuple[str, ...], shell: Shell) -> None:
        self.tools = tools
        self._shell = shell
        self._host = ToolRunner(tools)  # http_get only
        self._running: dict[str, str | None] = {}  # run token -> run id
        self._stopped: set[str] = set()

    async def kill_running(self, run_id: str | None = None) -> int:
        """Stop the VM shell commands still running (of one run, or all) because the run was stopped."""
        live = [t for t, owner in list(self._running.items()) if run_id in (None, owner)]
        for token in live:
            self._stopped.add(token)
            try:
                await self._shell(["python3", "-c", _KILL.replace("{token}", token)])
            except (httpx.HTTPError, ValueError):
                pass
        return len(live)

    async def _kill_token(self, token: str) -> None:
        """Send the VM the kill for one run token, bounded and never raising (cleanup after a cancel)."""
        try:
            await asyncio.wait_for(self._shell(["python3", "-c", _KILL.replace("{token}", token)]), KILL_TIMEOUT)
        except Exception:  # cleanup must not mask the cancellation
            pass

    async def run(self, name: str, args: dict[str, Any] | None, run_id: str | None = None) -> ToolOutput:
        args = args or {}
        if name not in TOOL_NAMES:
            return ToolOutput(tool=name, ok=False, output=f"There is no tool named {name}.")
        if name not in self.tools:
            return ToolOutput(tool=name, ok=False, output=f"The {name} tool is not turned on for this run.")
        try:
            if name == HTTP_GET:
                text = await self._host._http_get(args)
            elif name == READ_FILE:
                text = await self._file_call(_READ, {"path": _string_arg(args, "path")})
            elif name == LIST_DIR:
                text = await self._file_call(_LIST, {"path": _string_arg(args, "path")})
            elif name == WRITE_FILE:
                path = _string_arg(args, "path")
                content = args.get("content")
                if not isinstance(content, str):
                    raise ToolError("needs 'content' as text")
                text = await self._write_file(path, content)
            else:
                text = await self._run_shell(args, run_id)
            return ToolOutput(tool=name, ok=True, output=text)
        except ToolError as exc:
            return ToolOutput(tool=name, ok=False, output=f"{name} {exc}")
        except (httpx.HTTPError, ValueError) as exc:
            # ``_call`` classifies every VM request, so this failed before anything was sent (text that
            # cannot be encoded), or is http_get's own fetch on the host: say nothing about the VM.
            return ToolOutput(tool=name, ok=False, output=f"{name} failed: {exc}")

    async def _call(self, script: str) -> dict[str, Any]:
        """One command on the VM; its answer is the JSON line the script printed last."""
        try:
            reply = await self._shell(["python3", "-c", script])
        except (httpx.HTTPError, ValueError) as exc:
            # KAN-435: "unreachable" means nothing ran; a lost or failed reply does not.
            if request_may_have_run(exc):
                raise ToolError(f"failed: OSWorld VM gave no good answer, the call may have partly run: {exc}") from exc
            raise ToolError(f"failed: OSWorld VM unreachable: {exc}") from exc
        if reply.get("status") == "error" or reply.get("returncode", 0) not in (0, None):
            # The script may have crashed or been killed half way.
            raise ToolError(f"failed: the VM reported an error, the call may have partly run: {cut_without_fragment(json.dumps(reply), 300)}")
        lines = [ln for ln in str(reply.get("output") or "").splitlines() if ln.strip()]
        try:
            parsed = json.loads(lines[-1])
        except (IndexError, ValueError):
            raise ToolError(
                f"failed: the VM's answer was unreadable, the call may have partly run: {cut_without_fragment(json.dumps(reply), 300)}"
            ) from None
        if not isinstance(parsed, dict):
            raise ToolError("failed: the VM's answer was unreadable, the call may have partly run")
        if "error" in parsed:
            raise ToolError(str(parsed["error"]))
        return parsed

    async def _file_call(self, body: str, args: dict[str, Any]) -> str:
        parsed = await self._call(_script(body, args, limit=_window(TEXT_LIMIT)))
        if "total" in parsed:
            return tool_runner._cut(str(parsed["text"]), TEXT_LIMIT, int(parsed["total"]))
        return str(parsed["text"])

    async def _write_file(self, path: str, content: str) -> str:
        data = content.encode("utf-8")
        whole = {"path": path, "content": content}
        if len(json.dumps(whole)) <= WRITE_SINGLE_MAX_JSON:  # escaped size, which is what travels (twice base64-sized)
            return await self._file_call(_WRITE, whole)
        suffix = f".operon-{uuid.uuid4().hex}.tmp"
        base = {"path": path, "suffix": suffix}
        try:
            for i in range(0, len(data), WRITE_CHUNK_BYTES):
                chunk = base64.b64encode(data[i:i + WRITE_CHUNK_BYTES]).decode("ascii")
                await self._file_call(_WRITE_CHUNK, {**base, "chunk": chunk, "first": i == 0})
            return await self._file_call(_WRITE_FINISH, {**base, "size": len(data)})
        except BaseException:
            await asyncio.shield(self._clean_temp(path, suffix))
            raise

    async def _clean_temp(self, path: str, suffix: str) -> None:
        """Remove the temp file of a failed chunked write, bounded and never raising."""
        # The path reaches the script as a base64 argument, never as text in the script.
        script = _script(_WRITE_CLEAN, {"path": path, "suffix": suffix})
        try:
            await asyncio.wait_for(self._call(script), KILL_TIMEOUT)
        except Exception:  # cleanup must not mask the failure
            pass

    async def _run_shell(self, args: dict[str, Any], run_id: str | None) -> str:
        command = _string_arg(args, "command")
        try:
            timeout = int(args.get("timeout_seconds") or SHELL_TIMEOUT)
        except (TypeError, ValueError):
            timeout = SHELL_TIMEOUT
        timeout = max(1, min(timeout, SHELL_TIMEOUT_VM_MAX))
        token = f"operon-run-{uuid.uuid4().hex}"
        script = _script(_SHELL, {"command": command, "timeout": timeout}, limit=_window(STREAM_LIMIT), token=token)
        self._running[token] = run_id
        try:
            parsed = await self._call(script)
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError):  # cancelled: stop the VM command too, never leave it running
                await asyncio.shield(self._kill_token(token))
            raise
        finally:
            self._running.pop(token, None)
            stopped = token in self._stopped
            self._stopped.discard(token)
        if stopped or parsed.get("stopped"):
            raise ToolError("was stopped (the run was stopped)")
        if parsed.get("timed_out"):
            raise ToolError(f"timed out after {timeout} seconds and was stopped")
        out = tool_runner._cut(str(parsed["out"]), STREAM_LIMIT, int(parsed["out_total"]))
        err = tool_runner._cut(str(parsed["err"]), STREAM_LIMIT, int(parsed["err_total"]))
        return f"exit code: {parsed['rc']}\nstdout:\n{out}\nstderr:\n{err}"
