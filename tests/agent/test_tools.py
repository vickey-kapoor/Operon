"""The tool action channel (RFC 0002, KAN-79): the flag, translation, the runner, the
executor wrapper, the gates, and how the model gets each tool's output back."""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from operon.agent import tools
from operon.agent.actions.translation import (
    build_policy_decision,
    normalize_computer_use_actions,
    normalize_computer_use_function_call,
)
from operon.agent.backends.desktop_computer_use import DesktopComputerUseBackend
from operon.agent.policy.file_guard import blocked_file_path
from operon.agent.policy.trust_gate import (
    TrustGate,
    TrustVerdict,
    apply_permission_mode,
)
from operon.agent.tools.runner import ToolRunner
from operon.core.paths import prompts_dir
from operon.executor.tools import ToolExecutor
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from tests.fixtures.screens import png, screen


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)
    return home


def _tool(name: str, **args) -> AgentAction:
    payload = normalize_computer_use_function_call({"name": name, "args": args}, screen_width=1000, screen_height=1000)
    return build_policy_decision({"action": payload}).action


# --- the flag --------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ("read_file", "list_dir", "write_file", "http_get")),
        ("off", ()),
        ("on", ("read_file", "list_dir", "write_file", "http_get")),
        ("all", ("read_file", "list_dir", "write_file", "run_shell", "http_get")),
        ("list_dir, read_file, nope", ("read_file", "list_dir")),
    ],
)
def test_operon_tools_turns_on_the_named_tools_and_is_on_without_the_shell_by_default(monkeypatch, value, expected) -> None:
    if value is None:
        monkeypatch.delenv("OPERON_TOOLS", raising=False)
    else:
        monkeypatch.setenv("OPERON_TOOLS", value)
    assert tools.enabled_tools() == expected


def test_every_tool_has_a_declaration_and_a_skill_note() -> None:
    declared = tools.function_declarations(tools.TOOL_NAMES)
    assert [d["name"] for d in declared] == list(tools.TOOL_NAMES)
    text = tools.skill_text(tools.TOOL_NAMES)
    for name in tools.TOOL_NAMES:
        assert (prompts_dir() / "tools" / f"{name}.md").is_file()
        assert f"{name}(" in text
    assert tools.skill_text(()) == ""


# --- translation and the action model ---------------------------------------------------

def test_a_tool_call_becomes_a_tool_action_the_gates_can_judge() -> None:
    action = _tool("run_shell", command="Get-ChildItem   Documents", safety_decision={"decision": "allow"})
    assert action.action_type is ActionType.TOOL
    assert action.tool == "run_shell" and action.tool_args == {"command": "Get-ChildItem   Documents"}
    assert action.text == "run_shell: Get-ChildItem Documents" and action.url is None
    fetch = _tool("http_get", url="https://example.com/a")
    assert fetch.url == "https://example.com/a" and fetch.text == "http_get: https://example.com/a"
    write = _tool("write_file", path="notes.txt", content="place order now")
    assert write.text == "write_file: notes.txt"  # the content never reaches the gates' text


def test_tool_calls_and_clicks_in_one_turn_make_one_batch() -> None:
    payload = normalize_computer_use_actions(
        [{"name": "click_at", "args": {"x": 500, "y": 500}}, {"name": "read_file", "args": {"path": "a.txt"}}],
        screen_width=1000,
        screen_height=1000,
    )
    action = build_policy_decision({"action": payload}).action
    assert action.action_type is ActionType.BATCH
    assert [child.action_type for child in action.actions] == [ActionType.CLICK, ActionType.TOOL]


def test_tool_fields_belong_to_tool_actions_only() -> None:
    with pytest.raises(ValueError):
        AgentAction(action_type=ActionType.TOOL)
    with pytest.raises(ValueError):
        AgentAction(action_type=ActionType.TOOL, tool="read_file", x=3, y=4)
    with pytest.raises(ValueError):
        AgentAction(action_type=ActionType.CLICK, x=1, y=1, tool="read_file")


# --- the runner -------------------------------------------------------------------------

async def test_file_tools_read_list_and_write_relative_to_home(home: Path) -> None:
    runner = ToolRunner(tools.DEFAULT_TOOLS)
    written = await runner.run("write_file", {"path": "Documents/out/a.csv", "content": "a,b\n1,2\n"})
    assert written.ok and (home / "Documents" / "out" / "a.csv").read_text() == "a,b\n1,2\n"
    read = await runner.run("read_file", {"path": "Documents/out/a.csv"})
    assert read == ToolOutput(tool="read_file", ok=True, output="a,b\n1,2\n")
    (home / "Documents" / "out" / "sub").mkdir()
    listing = await runner.run("list_dir", {"path": str(home / "Documents" / "out")})
    assert listing.output == "a.csv\t8\nsub\tdir"


async def test_read_file_reads_utf16_and_cuts_long_files(home: Path) -> None:
    (home / "ps.txt").write_bytes("héllo".encode("utf-16"))
    runner = ToolRunner(("read_file",))
    assert (await runner.run("read_file", {"path": "ps.txt"})).output == "héllo"
    (home / "big.txt").write_text("x" * 25_000)
    big = (await runner.run("read_file", {"path": "big.txt"})).output
    assert big.startswith("x" * 20_000) and big.endswith("[cut: 5000 more characters]")


async def test_a_tool_that_cannot_run_says_why(home: Path) -> None:
    runner = ToolRunner(("read_file",))
    missing = await runner.run("read_file", {"path": "nope.txt"})
    assert not missing.ok and "is not a file" in missing.output
    assert not (await runner.run("read_file", {})).ok
    off = await runner.run("run_shell", {"command": "echo hi"})
    assert not off.ok and "not turned on" in off.output
    assert not (await runner.run("format_disk", {})).ok


@pytest.mark.skipif(sys.platform == "win32", reason="the test command is bash")
async def test_run_shell_returns_exit_code_and_output_and_stops_at_the_timeout(home: Path) -> None:
    runner = ToolRunner(("run_shell",))
    result = await runner.run("run_shell", {"command": "pwd; echo oops >&2; exit 3"})
    assert result.ok
    assert result.output == f"exit code: 3\nstdout:\n{home}\n\nstderr:\noops\n"
    slow = await runner.run("run_shell", {"command": "sleep 5", "timeout_seconds": 1})
    assert not slow.ok and "timed out after 1 seconds" in slow.output



@pytest.mark.skipif(sys.platform == "win32", reason="the test command is bash")
async def test_run_shell_returns_when_the_command_leaves_a_program_running(home: Path) -> None:
    # "start file.svg" on Windows leaves the viewer running with the shell's output
    # handles; the call must return once the shell itself exits, not when the viewer does.
    runner = ToolRunner(("run_shell",))
    result = await asyncio.wait_for(
        runner.run("run_shell", {"command": "sleep 20 & echo started", "timeout_seconds": 10}), 5
    )
    assert result.ok and result.output.startswith("exit code: 0\nstdout:\nstarted\n")

def _resolve_to(monkeypatch, *addresses: str) -> None:
    async def resolve(host: str, port: int) -> list[str]:
        return list(addresses)

    monkeypatch.setattr("operon.agent.tools.runner._resolve", resolve)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://2130706433/",
        "http://100.100.100.200/",
        "http://[::127.0.0.1]/",
        "http://[64:ff9b::7f00:1]/",
        "http://[::ffff:0:7f00:1]/",
        "http://[64:ff9b::a9fe:a9fe]/",
        "http://[fec0::1]/",
    ],
)
async def test_http_get_refuses_local_private_and_metadata_addresses(monkeypatch, url) -> None:
    def no_client(**kwargs):
        raise AssertionError("a connection was opened")

    monkeypatch.setattr("operon.agent.tools.runner.httpx.AsyncClient", no_client)
    result = await ToolRunner(("http_get",)).run("http_get", {"url": url})
    assert not result.ok and "refused" in result.output and "private" in result.output


async def test_http_get_refuses_a_name_that_resolves_to_a_private_address(monkeypatch) -> None:
    def no_client(**kwargs):
        raise AssertionError("a connection was opened")

    monkeypatch.setattr("operon.agent.tools.runner.httpx.AsyncClient", no_client)
    runner = ToolRunner(("http_get",))
    _resolve_to(monkeypatch, "192.168.1.1")
    one = await runner.run("http_get", {"url": "https://intranet.example/"})
    assert not one.ok and "192.168.1.1" in one.output
    _resolve_to(monkeypatch, "93.184.216.34", "10.1.2.3")
    mixed = await runner.run("http_get", {"url": "https://mixed.example/"})
    assert not mixed.ok and "10.1.2.3" in mixed.output


async def test_http_get_connects_to_the_checked_address_with_host_and_sni(monkeypatch) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text="hi", headers={"content-type": "text/plain"})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        "operon.agent.tools.runner.httpx.AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs),
    )
    _resolve_to(monkeypatch, "93.184.216.34")
    result = await ToolRunner(("http_get",)).run("http_get", {"url": "https://api.example:8443/a?x=1"})
    assert result.ok
    request = seen[0]
    assert request.url.host == "93.184.216.34" and request.url.port == 8443
    assert request.url.path == "/a" and request.url.query == b"x=1"
    assert request.headers["host"] == "api.example:8443"
    assert request.extensions["sni_hostname"] == "api.example"


async def test_http_get_returns_status_and_body_and_does_not_follow_redirects(monkeypatch, home) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/moved":
            return httpx.Response(302, headers={"location": "https://elsewhere.example/"})
        return httpx.Response(200, text="hello", headers={"content-type": "text/plain"})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        "operon.agent.tools.runner.httpx.AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs),
    )
    _resolve_to(monkeypatch, "93.184.216.34")
    runner = ToolRunner(("http_get",))
    ok = await runner.run("http_get", {"url": "https://api.example/a"})
    mark = re.search(r'id="([0-9a-f]{16})"', ok.output)
    assert mark
    assert ok.output == (
        f'status: 200\n<untrusted_web_content id="{mark[1]}">\ncontent-type: text/plain\n\nhello\n'
        f'</untrusted_web_content id="{mark[1]}">'
    )
    moved = await runner.run("http_get", {"url": "https://api.example/moved"})
    assert "status: 302" in moved.output and "location: https://elsewhere.example/" in moved.output
    assert not (await runner.run("http_get", {"url": "file:///etc/passwd"})).ok


@pytest.mark.skipif(sys.platform == "win32", reason="the test command is bash")
async def test_run_shell_does_not_inherit_secret_environment_variables(monkeypatch, home: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("OPERON_X_TOKEN", "tok-should-not-leak")
    odd_pat = "odd-pat"
    monkeypatch.setenv("GH_PAT", odd_pat)
    result = await ToolRunner(("run_shell",)).run("run_shell", {"command": "env"})
    assert result.ok
    blocked = ("GEMINI_API_KEY", "OPERON_X_TOKEN", "GH_PAT", "sk-should-not-leak", "tok-should-not-leak", odd_pat)
    leaked = [name for name in blocked if name in result.output]
    assert leaked == []
    assert "PATH=" in result.output


def _pid_file_command(pid_file: Path) -> str:
    return f"bash -c 'sleep 30 & echo $! > {pid_file}; wait' & wait"


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    # A zombie still answers signal 0 until its parent reaps it.
    if sys.platform != "linux":  # no /proc: ps prints nothing for a process that is gone
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return not state or state.startswith("Z")
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] == "Z"
    except OSError:
        return True


async def _wait_for_file(path: Path) -> int:
    for _ in range(100):
        if path.exists() and path.read_text().strip():
            return int(path.read_text())
        await asyncio.sleep(0.02)
    raise AssertionError("the command did not start")


@pytest.mark.skipif(sys.platform == "win32", reason="the test command is bash")
async def test_cancelling_a_run_kills_the_shell_command_and_its_children(home: Path, tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    runner = ToolRunner(("run_shell",))
    task = asyncio.create_task(runner.run("run_shell", {"command": _pid_file_command(pid_file)}))
    grandchild = await _wait_for_file(pid_file)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    for _ in range(50):
        if _gone(grandchild):
            break
        await asyncio.sleep(0.02)
    assert _gone(grandchild)
    assert not runner._shells


@pytest.mark.skipif(sys.platform == "win32", reason="the test command is bash")
async def test_aclose_run_stops_a_running_command_and_forwards_to_the_wrapped_executor(
    home: Path, tmp_path: Path
) -> None:
    class Inner(FakeExecutor):
        closed: list[str] = []

        async def aclose_run(self, run_id: str) -> None:
            self.closed.append(run_id)

    executor = ToolExecutor(Inner(), ("run_shell",))
    pid_file = tmp_path / "pid"
    task = asyncio.create_task(executor.runner.run("run_shell", {"command": _pid_file_command(pid_file)}, run_id="r1"))
    grandchild = await _wait_for_file(pid_file)
    started = time.monotonic()
    await executor.aclose_run("r1")
    result = await task
    assert time.monotonic() - started < 5
    assert not result.ok and "was stopped" in result.output
    assert Inner.closed == ["r1"]
    assert await executor.runner.kill_running() == 0
    for _ in range(50):
        if _gone(grandchild):
            break
        await asyncio.sleep(0.02)
    assert _gone(grandchild)


async def test_aclose_run_without_a_wrapped_aclose_run_is_harmless() -> None:
    executor = ToolExecutor(FakeExecutor(), ("run_shell",))
    await executor.aclose_run("r1")


async def test_http_get_ignores_proxy_environment_and_idn_hosts_do_not_crash(monkeypatch) -> None:
    built: list[dict] = []
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text="hi")

    real = httpx.AsyncClient

    def factory(**kwargs):
        built.append(kwargs)
        return real(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("operon.agent.tools.runner.httpx.AsyncClient", factory)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    _resolve_to(monkeypatch, "93.184.216.34")
    runner = ToolRunner(("http_get",))
    assert (await runner.run("http_get", {"url": "https://api.example/"})).ok
    assert built[0]["trust_env"] is False
    result = await runner.run("http_get", {"url": "https://b\u00fccher.example/"})
    assert result.ok
    assert seen[-1].headers["host"] == "xn--bcher-kva.example"
    assert seen[-1].extensions["sni_hostname"] == "xn--bcher-kva.example"
    await runner.run("http_get", {"url": "http://exa mple.com:99999999/"})  # may fail, must not raise


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
async def test_http_get_tries_the_next_checked_address_when_one_does_not_connect(monkeypatch, error) -> None:
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "93.184.216.34":
            raise error("down")
        return httpx.Response(200, text="ok")

    real = httpx.AsyncClient
    monkeypatch.setattr(
        "operon.agent.tools.runner.httpx.AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs),
    )
    _resolve_to(monkeypatch, "93.184.216.34", "93.184.216.35")
    assert (await ToolRunner(("http_get",)).run("http_get", {"url": "http://two.example/"})).ok
    assert hosts == ["93.184.216.34", "93.184.216.35"]


def _http_answers(monkeypatch, answer) -> list[tuple[str, float]]:
    """``answer(ip, connect_limit)`` is the server; returns every try with its connect limit."""
    tries: list[tuple[str, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        tries.append((request.url.host, request.extensions["timeout"]["connect"]))
        assert request.extensions["timeout"]["read"] == 20.0
        return answer(*tries[-1])

    real = httpx.AsyncClient
    monkeypatch.setattr(
        "operon.agent.tools.runner.httpx.AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(handler), **kwargs),
    )
    return tries


_FIRST, _SECOND = "93.184.216.34", "93.184.216.35"


@pytest.mark.parametrize(("addresses", "limit"), [((_FIRST, _SECOND), 2.0), ((_FIRST,), 20.0)])
async def test_http_get_gives_a_dead_address_little_time_when_there_is_another(monkeypatch, addresses, limit) -> None:
    def answer(ip: str, connect: float) -> httpx.Response:
        if ip == _FIRST and len(addresses) > 1:
            raise httpx.ConnectTimeout("no answer")
        return httpx.Response(200, text="ok")

    tries = _http_answers(monkeypatch, answer)
    _resolve_to(monkeypatch, *addresses)
    assert (await ToolRunner(("http_get",)).run("http_get", {"url": "http://two.example/"})).ok
    assert tries == [(ip, limit) for ip in addresses]


async def test_http_get_gives_a_slow_address_the_full_time_after_the_others(monkeypatch) -> None:
    def answer(ip: str, connect: float) -> httpx.Response:
        if ip == _SECOND:
            raise httpx.ConnectError("refused")
        if connect < 20.0:
            raise httpx.ConnectTimeout("slow")
        return httpx.Response(200, text="ok")

    tries = _http_answers(monkeypatch, answer)
    _resolve_to(monkeypatch, _FIRST, _SECOND)
    assert (await ToolRunner(("http_get",)).run("http_get", {"url": "http://two.example/"})).ok
    assert tries == [(_FIRST, 2.0), (_SECOND, 2.0), (_FIRST, 20.0)]  # the one that refused is not tried again


async def test_http_get_fails_when_no_address_connects(monkeypatch) -> None:
    def answer(ip: str, connect: float) -> httpx.Response:
        raise httpx.ConnectTimeout("no answer")

    tries = _http_answers(monkeypatch, answer)
    _resolve_to(monkeypatch, _FIRST, _SECOND)
    result = await ToolRunner(("http_get",)).run("http_get", {"url": "http://two.example/"})
    assert not result.ok and "ConnectTimeout" in result.output
    assert tries == [(_FIRST, 2.0), (_SECOND, 2.0), (_FIRST, 20.0), (_SECOND, 20.0)]


async def test_http_get_fails_when_the_lookup_hangs(monkeypatch) -> None:
    async def never(host: str, port: int) -> list[str]:
        await asyncio.Event().wait()
        raise AssertionError

    def no_client(**kwargs):
        raise AssertionError("no connection without an address")

    monkeypatch.setattr("operon.agent.tools.runner._resolve", never)
    monkeypatch.setattr("operon.agent.tools.runner.httpx.AsyncClient", no_client)
    monkeypatch.setattr("operon.agent.tools.runner.HTTP_TIMEOUT", 0.05)
    async with asyncio.timeout(5):
        result = await ToolRunner(("http_get",)).run("http_get", {"url": "http://slow.example/"})
    assert not result.ok and "failed: could not resolve slow.example" in result.output


@pytest.mark.skipif(sys.platform == "win32", reason="the test command is bash")
async def test_aclose_run_stops_only_that_runs_commands(home: Path) -> None:
    executor = ToolExecutor(FakeExecutor(), ("run_shell",))
    one = asyncio.create_task(executor.runner.run("run_shell", {"command": "sleep 30"}, run_id="r1"))
    two = asyncio.create_task(executor.runner.run("run_shell", {"command": "sleep 30"}, run_id="r2"))
    async with asyncio.timeout(5):  # until both shells are registered, which is what a stop reads
        while set(executor.runner._shells.values()) != {"r1", "r2"}:
            await asyncio.sleep(0.02)
    assert await executor.aclose_run("r1") == 0
    first = await asyncio.wait_for(one, 5)
    assert not first.ok and "was stopped" in first.output
    assert not two.done()
    assert await executor.runner.kill_running("r2") == 1
    assert not (await asyncio.wait_for(two, 5)).ok


# --- the executor wrapper ---------------------------------------------------------------

class FakeExecutor:
    def __init__(self, fail_on: ActionType | None = None) -> None:
        self.ran: list[ActionType] = []
        self.fail_on = fail_on
        self.batch_child_check = None
        self.marker = "inner"

    async def execute(self, action: AgentAction) -> ExecutedAction:
        self.ran.append(action.action_type)
        ok = action.action_type is not self.fail_on
        return ExecutedAction(action=action, success=ok, detail="done" if ok else "missed", artifact_path="after.png")


async def test_tool_executor_runs_tools_itself_and_hands_the_rest_on(home: Path) -> None:
    inner = FakeExecutor()
    executor = ToolExecutor(inner, ("read_file",))
    (home / "a.txt").write_text("data")
    click = AgentAction(action_type=ActionType.CLICK, x=1, y=1)
    assert (await executor.execute(click)).success and inner.ran == [ActionType.CLICK]
    result = await executor.execute(_tool("read_file", path="a.txt"))
    assert result.success and result.tool_outputs == [ToolOutput(tool="read_file", ok=True, output="data")]
    assert inner.ran == [ActionType.CLICK]
    assert executor.marker == "inner"  # everything else reaches the wrapped executor
    executor.batch_child_check = "check"
    assert inner.batch_child_check == "check" and executor.batch_child_check == "check"


async def test_a_mixed_batch_runs_in_order_and_stops_at_the_first_failure(home: Path) -> None:
    inner = FakeExecutor(fail_on=ActionType.HOTKEY)
    executor = ToolExecutor(inner, ("read_file",))
    (home / "a.txt").write_text("data")
    batch = AgentAction(
        action_type=ActionType.BATCH,
        actions=[
            AgentAction(action_type=ActionType.CLICK, x=1, y=1),
            _tool("read_file", path="a.txt"),
            AgentAction(action_type=ActionType.HOTKEY, key="ctrl+s"),
            _tool("read_file", path="a.txt"),
        ],
    )
    result = await executor.execute(batch)
    assert not result.success and result.batch_failed_index == 2
    assert inner.ran == [ActionType.CLICK, ActionType.HOTKEY]
    assert [o.output for o in result.tool_outputs] == ["data"]

    async def stop_tools(child: AgentAction) -> str | None:
        return "blocked by the gate" if child.action_type is ActionType.TOOL else None

    executor.batch_child_check = stop_tools
    inner.ran.clear()
    stopped = await executor.execute(batch)
    assert stopped.batch_failed_index == 1 and "blocked by the gate" in stopped.detail and inner.ran == [ActionType.CLICK]


# --- the gates --------------------------------------------------------------------------

def test_the_trust_gate_asks_before_any_shell_command() -> None:
    gate = TrustGate(enabled=True, allow_domains=("example.com",))
    shell = _tool("run_shell", command="dir")
    verdict = gate.evaluate(shell, current_url="https://other.org/")
    assert verdict.verdict is TrustVerdict.CONFIRM
    assert apply_permission_mode(verdict, shell, "auto").verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_tool("read_file", path="a.txt"), current_url="https://other.org/").verdict is TrustVerdict.ALLOW
    assert gate.evaluate(_tool("http_get", url="https://evil.org/x")).verdict is TrustVerdict.DENY
    assert TrustGate(enabled=True, deny=("remove-item",)).evaluate(_tool("run_shell", command="Remove-Item x")).verdict is TrustVerdict.DENY
    assert TrustGate(enabled=False).evaluate(shell).verdict is TrustVerdict.ALLOW
    assert apply_permission_mode(TrustGate(enabled=False).evaluate(shell), shell, "ask").verdict is TrustVerdict.CONFIRM


def test_the_file_guard_checks_file_tools_paths_from_home(home: Path, tmp_path: Path, monkeypatch) -> None:
    run_dir = tmp_path / "run"
    read = _tool("read_file", path="Documents/secret.txt")
    assert blocked_file_path(read, intent="Total the orders", run_dir=run_dir) == "Documents/secret.txt"
    monkeypatch.setenv("OPERON_ALLOWED_FILE_ROOTS", str(home / "Documents"))
    assert blocked_file_path(read, intent="Total the orders", run_dir=run_dir) is None
    assert blocked_file_path(_tool("write_file", path="../escape.txt", content=""), intent="x", run_dir=run_dir) is not None
    assert blocked_file_path(_tool("run_shell", command="cat /etc/passwd"), intent="x", run_dir=run_dir) is None


# --- the model's answers ----------------------------------------------------------------

class ScriptedClient:
    def __init__(self, calls: list[dict]) -> None:
        self.calls = calls
        self.turns: list[list[dict]] = []

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.turns.append(list(contents))
        return {
            "perception": {"summary": "s", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
            "function_call": self.calls[0],
            "function_calls": self.calls,
            "rationale": "r",
            "confidence": 0.7,
            "model_content": {"parts": [{"function_call": call} for call in self.calls]},
        }

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict:
        return await self.generate_turn(contents=[])

    def build_function_response_content(self, *, function_name, screenshot_path, current_url, error=None) -> dict:
        response = {"name": function_name, "response": {"error": error} if error else {}}
        return {"role": "user", "parts": [{"function_response": response}, {"inline_data": {"data": ""}}]}


def _frame(tmp_path: Path, name: str) -> CaptureFrame:
    path = tmp_path / name
    path.write_bytes(png(screen()))  # readable: an approved action is compared with it (KAN-538)
    return CaptureFrame(artifact_path=str(path), width=1000, height=1000)


async def _answers(tmp_path: Path, executed: ExecutedAction) -> tuple[DesktopComputerUseBackend, list[dict]]:
    calls = [
        {"name": "read_file", "args": {"path": "a.txt"}},
        {"name": "click_at", "args": {"x": 1, "y": 1}},
        {"name": "list_dir", "args": {"path": "."}},
    ]
    client = ScriptedClient(calls)
    backend = DesktopComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "desktop_computer_use_prompt.txt", tools=("read_file", "list_dir")
    )
    state = AgentState(run_id="r", intent="Total the orders", status=RunStatus.RUNNING)
    await backend.perceive(_frame(tmp_path, "1.png"), state)
    await backend.perceive(_frame(tmp_path, "2.png"), state.model_copy(update={"action_history": [executed]}))
    responses = [part["function_response"] for part in client.turns[1][-1]["parts"] if "function_response" in part]
    return backend, [client.turns[0], responses]


def _ran(*outputs: str) -> ExecutedAction:
    return ExecutedAction(
        action=AgentAction(action_type=ActionType.WAIT, wait_ms=1),
        success=True,
        detail="ok",
        tool_outputs=[ToolOutput(tool="read_file", ok=True, output=out) for out in outputs] or None,
    )


async def _dialog_turn(tmp_path: Path, names: list[str]):
    """A turn whose click (call 1) raised a page dialog after call 0 ran."""
    args = {"read_file": {"path": "a.txt"}, "click_at": {"x": 1, "y": 1}}
    client = ScriptedClient([{"name": name, "args": args[name]} for name in names])
    backend = DesktopComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "desktop_computer_use_prompt.txt", tools=("read_file",)
    )
    state = AgentState(run_id="r", intent="Read a.txt", status=RunStatus.RUNNING)
    await backend.perceive(_frame(tmp_path, "1.png"), state)
    backend.note_not_executed("r", "the page's confirm dialog was cancelled", ran=1)
    return backend, client, state


class _Marked:
    """Equals exactly ``text`` between the two marks of one untrusted id (KAN-570)."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __eq__(self, other: object) -> bool:
        pattern = rf'<untrusted_content id="([0-9a-f]{{16}})">\n{re.escape(self.text)}\n</untrusted_content id="\1">'
        return isinstance(other, str) and re.fullmatch(pattern, other) is not None

    def __repr__(self) -> str:
        return f"marked {self.text!r}"


def _responses(client: ScriptedClient) -> list[dict]:
    return [p["function_response"]["response"] for p in client.turns[-1][-1]["parts"] if "function_response" in p]


@pytest.mark.parametrize(
    "names",
    [["read_file", "click_at", "read_file"], ["read_file", "click_at"]],
    ids=["tool-after", "click-last"],
)
async def test_tools_run_before_a_page_dialog_keep_their_results(tmp_path: Path, names: list[str]) -> None:
    backend, client, state = await _dialog_turn(tmp_path, names)
    history = [_ran("A")]
    assert backend.drop_held_calls_before("r", 1, len(names)) is True
    await backend.perceive(_frame(tmp_path, "2.png"), state.model_copy(update={"action_history": history}))  # replay
    history = [*history, _ran(*["B"] * names[1:].count("read_file"))]

    await backend.perceive(_frame(tmp_path, "3.png"), state.model_copy(update={"action_history": history}))

    expected = [{"output": _Marked("A")}, {}, {"output": _Marked("B")}]
    assert _responses(client) == expected[: len(names)]


async def test_a_declined_dialog_keeps_the_result_of_the_tool_that_ran(tmp_path: Path) -> None:
    backend, client, state = await _dialog_turn(tmp_path, ["read_file", "click_at", "read_file"])
    backend.discard_held_actions("r", "the person declined")

    await backend.perceive(_frame(tmp_path, "2.png"), state.model_copy(update={"action_history": [_ran("A")]}))

    assert _responses(client) == [
        {"output": _Marked("A")}, {"error": "the person declined"}, {"error": "Not run: the person declined"}
    ]


async def test_actions_from_before_the_conversation_do_not_answer_its_calls(tmp_path: Path) -> None:
    client = ScriptedClient([{"name": "read_file", "args": {"path": "a.txt"}}])
    backend = DesktopComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "desktop_computer_use_prompt.txt", tools=("read_file",)
    )
    state = AgentState(run_id="r", intent="Read a.txt", status=RunStatus.RUNNING, action_history=[_ran("old")])
    await backend.perceive(_frame(tmp_path, "1.png"), state)  # e.g. the first turn after a restart

    await backend.perceive(_frame(tmp_path, "2.png"), state.model_copy(update={"action_history": [_ran("old"), _ran("new")]}))

    assert _responses(client) == [{"output": _Marked("new")}]


async def test_each_tool_call_is_answered_with_its_own_output(tmp_path: Path) -> None:
    executed = ExecutedAction(
        action=AgentAction(action_type=ActionType.WAIT, wait_ms=1),
        success=True,
        detail="ok",
        tool_outputs=[ToolOutput(tool="read_file", ok=True, output="a,b"), ToolOutput(tool="list_dir", ok=False, output="list_dir failed")],
    )
    _, (first_turn, responses) = await _answers(tmp_path, executed)
    assert "read_file(path)" in first_turn[0]["parts"][0]["text"]  # the skill notes are in the prompt
    assert "run_shell(" not in first_turn[0]["parts"][0]["text"]
    assert [r["name"] for r in responses] == ["read_file", "click_at", "list_dir"]
    assert responses[0]["response"] == {"output": _Marked("a,b")}
    assert responses[1]["response"] == {}
    assert responses[2]["response"] == {"error": _Marked("list_dir failed")}


async def test_a_tool_call_after_a_failed_click_is_answered_as_not_run(tmp_path: Path) -> None:
    executed = ExecutedAction(
        action=AgentAction(action_type=ActionType.WAIT, wait_ms=1),
        success=False,
        detail="Batch failed on click: missed",
        batch_failed_index=1,
        tool_outputs=[ToolOutput(tool="read_file", ok=True, output="a,b")],
    )
    _, (_, responses) = await _answers(tmp_path, executed)
    assert responses[0]["response"] == {"output": _Marked("a,b")}
    assert responses[2]["response"] == {
        "error": "Not run: Partly executed: the first 1 action(s) of the turn DID run and must not be repeated. "
        "Batch failed on click: missed"
    }


def test_services_declare_the_tools_and_the_loop_wraps_the_executor(monkeypatch) -> None:
    from operon.api.runtime import loops, services

    monkeypatch.setenv("OPERON_TOOLS", "all")
    monkeypatch.setenv("OPERON_DESKTOP_BACKEND", "computer_use")
    backend = services.build_desktop_services().policy_delegate
    declared = [d["name"] for d in backend.client.function_declarations]
    assert declared == ["launch_app", *tools.TOOL_NAMES, "give_up"] and backend.tools == tools.TOOL_NAMES

    class Config:
        backend = "computer_use"

    inner = FakeExecutor()
    assert isinstance(loops._with_tools(inner, Config()), ToolExecutor)
    monkeypatch.setenv("OPERON_TOOLS", "off")
    off = loops._with_tools(inner, Config())  # wrapped all the same, since a task may have its own tools (KAN-639)
    assert isinstance(off, ToolExecutor) and off.runner.tools == ()


async def test_the_thin_policy_passes_a_tool_call_through(tmp_path: Path) -> None:
    from operon.agent.policy.service import PolicyService
    from operon.agent.policy.thin import ThinPolicy
    from operon.models.perception import ScreenPerception
    from operon.models.policy import PolicyDecision

    decision = PolicyDecision(
        action=_tool("read_file", path="a.txt"), rationale="read it", confidence=0.8, active_subgoal="read"
    )

    class Delegate(PolicyService):
        async def choose_action(self, state, perception):
            return decision

    state = AgentState(run_id="r", intent="Total the orders in a.txt", status=RunStatus.RUNNING, step_count=1)
    perception = ScreenPerception(
        summary="A desktop.", page_hint="unknown", visible_elements=[], confidence=0.5, capture_artifact_path="s.png"
    )
    chosen = await ThinPolicy(Delegate()).choose_action(state, perception)
    assert chosen.action.action_type is ActionType.TOOL and chosen.action.tool_args == {"path": "a.txt"}


def test_action_ends_counts_a_merged_click_and_type_as_two_calls() -> None:
    click = {"name": "click_at", "args": {"x": 1, "y": 1}}
    typing = {"name": "type", "args": {"text": "hello"}}
    ends: list[int] = []
    normalize_computer_use_actions([click, typing, click], screen_width=100, screen_height=100, action_ends=ends)
    assert ends == [1, 1, 2]


def test_action_ends_stops_before_a_call_that_is_not_run() -> None:
    click = {"name": "click_at", "args": {"x": 1, "y": 1}}
    ends: list[int] = []
    normalize_computer_use_actions(
        [click, {"name": "middle_click", "args": {}}, click], screen_width=100, screen_height=100, action_ends=ends
    )
    assert ends == [1]
