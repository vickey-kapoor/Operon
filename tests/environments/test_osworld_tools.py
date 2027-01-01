"""KAN-273: file and shell tools run on the OSWorld VM, not on this host. No VM, no network, no model.

The fake VM answers /execute by running the sent ``python3 -c`` script in a scratch HOME, so the
scripts themselves are exercised; the host's own tool code is made to blow up if it is touched."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import stat
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from operon.agent.tools import DEFAULT_TOOLS, TOOL_NAMES
from operon.agent.tools.runner import STREAM_LIMIT, TEXT_LIMIT, ToolRunner
from operon.core import vault
from operon.environments import osworld_tools
from operon.environments.osworld import OSWorldExecutor, OSWorldProvider
from operon.environments.osworld_tools import OSWorldToolRunner
from operon.executor.tools import ToolExecutor
from operon.models.policy import ActionType, AgentAction

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake VM runs the VM's bash and python3")


ARG_MAX = 100_000  # a bit under Linux's 128 KB per-argument limit


class FakeVM:
    def __init__(self, home: Path) -> None:
        self.home = home
        self.commands: list[list[str]] = []

    async def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/screenshot":
            return httpx.Response(200, content=b"")
        body = json.loads(request.content)
        assert body["shell"] is False
        self.commands.append(body["command"])
        if "pyautogui" in body["command"][-1]:  # GUI input: nothing to run here
            return httpx.Response(200, json={"status": "success", "returncode": 0})
        if any(len(a.encode()) > ARG_MAX for a in body["command"]):  # Linux's per-argument limit (E2BIG)
            return httpx.Response(200, json={"status": "error", "error": "Argument list too long", "returncode": 7})
        argv = [sys.executable if body["command"][0] == "python3" else body["command"][0], *body["command"][1:]]
        env = {**os.environ, "HOME": str(self.home)}
        done = await asyncio.to_thread(subprocess.run, argv, capture_output=True, text=True, env=env, timeout=30)
        return httpx.Response(200, json={"status": "success" if done.returncode == 0 else "error",
                                         "output": done.stdout, "error": done.stderr, "returncode": done.returncode})


@pytest.fixture
def vm(tmp_path, monkeypatch):
    home = tmp_path / "vmhome"
    home.mkdir()
    fake = FakeVM(home)

    async def boom(*a, **k):
        raise AssertionError("the host ToolRunner / a host process was used")

    for name in ("_read_file", "_list_dir", "_write_file", "_run_shell"):
        monkeypatch.setattr(ToolRunner, name, boom)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", boom)
    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path / "art",
                               transport=httpx.MockTransport(fake.handler), post_action_wait_s=0)
    fake.executor = executor
    fake.runner = OSWorldToolRunner(TOOL_NAMES, executor._shell)
    return fake


def run(vm, name, args, run_id=None):
    return asyncio.run(vm.runner.run(name, args, run_id))


def test_write_then_read_and_list_go_through_execute(vm):
    out = run(vm, "write_file", {"path": "docs/a b.txt", "content": "quote ' \" $x \\n é\nend"})
    assert out.ok and out.output == f"Wrote 22 bytes to {(vm.home / 'docs' / 'a b.txt').resolve()}"
    assert (vm.home / "docs" / "a b.txt").read_text(encoding="utf-8") == "quote ' \" $x \\n é\nend"
    assert run(vm, "read_file", {"path": "docs/a b.txt"}).output == "quote ' \" $x \\n é\nend"
    listing = run(vm, "list_dir", {"path": "docs"})
    assert listing.ok and listing.output == "a b.txt\t22"
    assert run(vm, "list_dir", {"path": "."}).output == "docs\tdir"
    assert all(c[:2] == ["python3", "-c"] for c in vm.commands) and len(vm.commands) == 4


def test_content_is_never_interpolated_into_the_script(vm):
    marker = "'''; import os; os.remove('x') #"
    run(vm, "write_file", {"path": "m.txt", "content": marker})
    assert marker not in vm.commands[0][2] and (vm.home / "m.txt").read_text() == marker


def test_file_errors_are_tool_failures(vm):
    out = run(vm, "read_file", {"path": "nope.txt"})
    assert not out.ok and out.output.startswith("read_file failed: ") and "is not a file" in out.output
    assert "is not a folder" in run(vm, "list_dir", {"path": "nope"}).output
    assert run(vm, "read_file", {}).output == "read_file needs a non-empty 'path'"
    assert run(vm, "write_file", {"path": "x"}).output == "write_file needs 'content' as text"
    (vm.home / "d").mkdir()
    assert not run(vm, "write_file", {"path": "d", "content": "x"}).ok  # a folder: OSError on the VM


def test_long_file_is_cut_like_the_host_runner(vm):
    (vm.home / "big.txt").write_text("x" * 20_050)
    out = run(vm, "read_file", {"path": "big.txt"})
    assert out.ok and out.output == "x" * 20_000 + "\n[cut: 50 more characters]"


def test_run_shell_output_exit_code_and_home(vm):
    out = run(vm, "run_shell", {"command": "pwd; echo hi; echo oops >&2; exit 3"})
    assert out.ok and out.output == f"exit code: 3\nstdout:\n{vm.home.resolve()}\nhi\n\nstderr:\noops\n"
    long = run(vm, "run_shell", {"command": "head -c 9000 /dev/zero | tr '\\0' a"})
    assert "[cut: 1000 more characters]" in long.output


def test_run_shell_timeout_is_clamped_and_reported(vm, monkeypatch):
    run(vm, "run_shell", {"command": "true", "timeout_seconds": 999})
    sent = json.loads(__import__("base64").b64decode(vm.commands[0][2].split('b64decode("')[1].split('"')[0]))
    assert sent["timeout"] == osworld_tools.SHELL_TIMEOUT_VM_MAX < 120
    run(vm, "run_shell", {"command": "true", "timeout_seconds": "junk"})
    sent = json.loads(__import__("base64").b64decode(vm.commands[1][2].split('b64decode("')[1].split('"')[0]))
    assert sent["timeout"] == 30
    slow = run(vm, "run_shell", {"command": "sleep 20", "timeout_seconds": 1})
    assert not slow.ok and slow.output == "run_shell timed out after 1 seconds and was stopped"


def test_vm_failures_become_tool_output_not_exceptions(tmp_path):
    def down(request):
        raise httpx.ConnectError("no route")

    runner = OSWorldToolRunner(TOOL_NAMES, OSWorldExecutor(
        "http://vm", artifact_dir=tmp_path, transport=httpx.MockTransport(down))._shell)
    out = asyncio.run(runner.run("read_file", {"path": "a"}))
    assert not out.ok and out.output.startswith("read_file failed: OSWorld VM unreachable: ")

    for reply in ({"status": "error", "returncode": 1}, {"status": "success", "returncode": 0, "output": "junk"}):
        runner = OSWorldToolRunner(TOOL_NAMES, OSWorldExecutor(
            "http://vm", artifact_dir=tmp_path, transport=httpx.MockTransport(lambda r, reply=reply: httpx.Response(200, json=reply)))._shell)
        out = asyncio.run(runner.run("list_dir", {"path": "a"}))
        assert not out.ok and out.output.startswith("list_dir failed:")


def test_refused_unknown_and_off_tools(vm):
    assert run(vm, "nope", {}).output == "There is no tool named nope."
    off = OSWorldToolRunner(("read_file",), vm.executor._shell)
    assert asyncio.run(off.run("run_shell", {"command": "ls"})).output == "The run_shell tool is not turned on for this run."
    assert vm.commands == []


def test_http_get_uses_the_hosts_guarded_fetch(vm, monkeypatch):
    seen = []

    async def fake(self, args):
        seen.append(args)
        return "status: 200"

    monkeypatch.setattr(ToolRunner, "_http_get", fake)
    out = run(vm, "http_get", {"url": "http://example.com"})
    assert out.ok and seen == [{"url": "http://example.com"}] and vm.commands == []


# The command names its parent (the VM script) in a file, then waits to be stopped.
_WAITING = "echo $PPID > started.tmp && mv started.tmp started; sleep 20"


async def _wait_until_running(vm) -> None:
    """Until the command was sent and, on Linux, the VM script can take a SIGTERM (it registers after bash starts)."""
    async with asyncio.timeout(10):
        while not vm.commands:
            await asyncio.sleep(0.02)
        if sys.platform == "linux":
            started = vm.home / "started"
            while not started.exists():
                await asyncio.sleep(0.02)
            status = Path(f"/proc/{int(started.read_text())}/status")
            while not int(status.read_text().split("SigCgt:")[1].split()[0], 16) & (1 << (signal.SIGTERM - 1)):
                await asyncio.sleep(0.02)


@pytest.mark.skipif(sys.platform != "linux", reason="the kill script reads /proc; it only runs inside the Linux VM")
def test_stop_kills_the_vm_command(vm):
    async def scenario():
        task = asyncio.create_task(vm.runner.run("run_shell", {"command": _WAITING, "timeout_seconds": 30}, "r1"))
        await _wait_until_running(vm)
        killed = await vm.runner.kill_running("r1")
        return killed, await asyncio.wait_for(task, 10)

    killed, out = asyncio.run(scenario())
    assert killed == 1 and not out.ok and out.output == "run_shell was stopped (the run was stopped)"
    assert asyncio.run(vm.runner.kill_running("r1")) == 0


def test_check_passes_with_tools_on(monkeypatch):
    monkeypatch.setenv("OPERON_TOOLS", "all")
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(200))
    assert OSWorldProvider(url="http://vm:5000").check().ok


@pytest.mark.parametrize(("setting", "expected"), [("on", DEFAULT_TOOLS), ("all", TOOL_NAMES), ("read_file", ("read_file",))])
def test_build_executor_wraps_with_the_vm_runner(monkeypatch, tmp_path, setting, expected):
    monkeypatch.setenv("OPERON_TOOLS", setting)
    monkeypatch.setenv("OPERON_DESKTOP_ARTIFACTS_ROOT", str(tmp_path))
    executor = OSWorldProvider(url="http://vm:5000").build_executor()
    assert isinstance(executor, ToolExecutor)
    assert isinstance(executor.runner, OSWorldToolRunner) and executor.runner.tools == expected


def test_build_executor_is_bare_with_tools_off(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_TOOLS", "off")
    monkeypatch.setenv("OPERON_DESKTOP_ARTIFACTS_ROOT", str(tmp_path))
    assert isinstance(OSWorldProvider(url="http://vm:5000").build_executor(), OSWorldExecutor)


def test_tool_executor_default_runner_is_unchanged():
    assert type(ToolExecutor(object(), ("read_file",)).runner) is ToolRunner


def test_batch_with_a_tool_and_a_click_runs_both_on_the_vm(vm):
    executor = ToolExecutor(vm.executor, TOOL_NAMES, runner=vm.runner)
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.TOOL, tool="write_file", tool_args={"path": "n.txt", "content": "hi"}),
        AgentAction(action_type=ActionType.CLICK, x=5, y=6)])
    result = asyncio.run(executor.execute(batch))
    assert result.success, result.detail
    assert (vm.home / "n.txt").read_text() == "hi"
    assert result.tool_outputs and result.tool_outputs[0].ok
    assert "pyautogui.click(5, 6)" in vm.commands[-1][2]
    failing = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.TOOL, tool="read_file", tool_args={"path": "missing"}),
        AgentAction(action_type=ActionType.CLICK, x=5, y=6)])
    bad = asyncio.run(executor.execute(failing))
    assert not bad.success and bad.batch_failed_index == 0


def test_cancelled_run_shell_sends_the_vm_a_kill(vm):
    async def scenario():
        task = asyncio.create_task(vm.runner.run("run_shell", {"command": _WAITING, "timeout_seconds": 30}, "r1"))
        await _wait_until_running(vm)
        before = len(vm.commands)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return before

    before = asyncio.run(scenario())
    kills = [c for c in vm.commands[before:] if "SIGTERM" in c[-1]]
    assert len(kills) == 1 and vm.runner._running == {}


def test_a_vm_symlink_is_refused_for_read_list_and_write(vm, tmp_path):
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    (vm.home / "link").symlink_to(outside, target_is_directory=True)
    (vm.home / "flink.txt").symlink_to(outside / "secret.txt")
    (vm.home / "plain").mkdir()
    (vm.home / "plain" / "a.txt").write_text("ok")
    for name, args in (("read_file", {"path": "link/secret.txt"}), ("read_file", {"path": "flink.txt"}),
                       ("list_dir", {"path": "link"}), ("write_file", {"path": "link/new.txt", "content": "x"}),
                       ("write_file", {"path": "link/deep/new.txt", "content": "x"}),
                       ("write_file", {"path": "flink.txt", "content": "x"}),
                       ("write_file", {"path": "link/big.txt", "content": "y" * 200_000})):
        out = run(vm, name, args)
        assert not out.ok and "goes through a symlink on the VM" in out.output and "refused:" in out.output, (name, args, out)
    assert sorted(p.name for p in outside.iterdir()) == ["secret.txt"]
    assert (outside / "secret.txt").read_text() == "secret"
    assert run(vm, "read_file", {"path": "plain/a.txt"}).output == "ok"
    assert run(vm, "list_dir", {"path": "plain"}).ok
    assert run(vm, "write_file", {"path": "plain/b/c.txt", "content": "fine"}).ok


@pytest.mark.parametrize("content", ["a" * 200_000, "\u4e2d" * 40_000, "\U0001f600" * 20_000])
def test_large_writes_arrive_intact_in_bounded_commands(vm, content):
    out = run(vm, "write_file", {"path": "docs/big.txt", "content": content})
    assert out.ok and out.output.startswith(f"Wrote {len(content.encode())} bytes to ")
    assert (vm.home / "docs" / "big.txt").read_bytes() == content.encode()
    assert len(vm.commands) > 2 and all(len(a.encode()) <= ARG_MAX for c in vm.commands for a in c)
    assert [p.name for p in (vm.home / "docs").iterdir()] == ["big.txt"]  # no temp file left


def test_a_failing_middle_chunk_leaves_no_temp_file(vm):
    real = vm.executor._shell
    calls = []

    async def flaky(command):
        calls.append(command)
        if len(calls) == 3:
            return {"status": "error", "returncode": 1}
        return await real(command)

    runner = OSWorldToolRunner(TOOL_NAMES, flaky)
    out = asyncio.run(runner.run("write_file", {"path": "d/big.txt", "content": "z" * 200_000}))
    assert not out.ok and out.output.startswith("write_file failed:")
    assert list((vm.home / "d").iterdir()) == []


def test_a_large_overwrite_keeps_the_files_mode(vm):
    target = vm.home / "docs" / "private.txt"
    target.parent.mkdir()
    target.write_text("old")
    target.chmod(0o700)
    out = run(vm, "write_file", {"path": "docs/private.txt", "content": "q" * 50_000})
    assert out.ok and target.read_bytes() == b"q" * 50_000
    assert stat.S_IMODE(target.stat().st_mode) == 0o700


def test_a_new_large_file_is_written_and_the_temp_file_is_private(vm):
    real = vm.executor._shell
    modes = []

    async def watch(command):
        result = await real(command)
        folder = vm.home / "n"
        modes.extend(stat.S_IMODE(p.stat().st_mode) for p in folder.iterdir() if p.name != "new.txt")
        return result

    runner = OSWorldToolRunner(TOOL_NAMES, watch)
    out = asyncio.run(runner.run("write_file", {"path": "n/new.txt", "content": "w" * 200_000}))
    assert out.ok and (vm.home / "n" / "new.txt").read_bytes() == b"w" * 200_000
    assert modes and set(modes[:-1] or modes) == {0o600}  # the temp file was never readable by others


# --- KAN-435: a lost reply is not "unreachable" --------------------------------------------------------------------


def _replying_runner(tmp_path, handler):
    executor = OSWorldExecutor("http://vm", artifact_dir=tmp_path, transport=httpx.MockTransport(handler))
    return OSWorldToolRunner(TOOL_NAMES, executor._shell)


def _raising(error):
    def handler(request):
        raise error("simulated", request=request)

    return handler


_CALLS = [("write_file", {"path": "a", "content": "x"}), ("run_shell", {"command": "true"})]


@pytest.mark.parametrize(("name", "args"), _CALLS)
@pytest.mark.parametrize(
    ("handler", "may_have_run"),
    [
        (_raising(httpx.ReadTimeout), True),
        (lambda request: httpx.Response(500), True),
        (lambda request: httpx.Response(200, json=["not", "an", "object"]), True),
        (_raising(httpx.ConnectError), False),
        (lambda request: httpx.Response(403), False),
    ],
    ids=["read_timeout", "5xx", "a_list", "connect_error", "4xx"],
)
def test_a_lost_reply_is_not_called_unreachable(tmp_path, name, args, handler, may_have_run):
    out = asyncio.run(_replying_runner(tmp_path, handler).run(name, args))
    expected = (f"{name} failed: OSWorld VM gave no good answer, the call may have partly run: " if may_have_run
                else f"{name} failed: OSWorld VM unreachable: ")
    assert not out.ok and out.output.startswith(expected)


@pytest.mark.parametrize(
    "reply",
    [
        {"status": "error", "returncode": 1},
        {"status": "success", "returncode": -9},
        {"status": "success", "returncode": 0, "output": "junk"},
        {"status": "success", "returncode": 0, "output": "[1]"},
    ],
    ids=["status_error", "killed", "junk", "not_an_object"],
)
def test_an_answer_that_cannot_be_trusted_may_have_partly_run(tmp_path, reply):
    runner = _replying_runner(tmp_path, lambda request: httpx.Response(200, json=reply))
    out = asyncio.run(runner.run("run_shell", {"command": "true"}))
    assert not out.ok and "the call may have partly run" in out.output


def test_a_scripts_own_error_is_a_definite_answer(tmp_path):
    reply = {"status": "success", "returncode": 0, "output": json.dumps({"error": "failed: no such file"})}
    runner = _replying_runner(tmp_path, lambda request: httpx.Response(200, json=reply))
    out = asyncio.run(runner.run("read_file", {"path": "a"}))
    assert out.output == "read_file failed: no such file"


def test_a_write_that_cannot_be_encoded_says_nothing_about_the_vm(tmp_path):
    sent = []
    runner = _replying_runner(tmp_path, lambda request: sent.append(request) or httpx.Response(200, json={}))
    out = asyncio.run(runner.run("write_file", {"path": "a", "content": "bad \ud800"}))
    assert not out.ok and out.output.startswith("write_file failed: ")
    assert "OSWorld" not in out.output and "VM" not in out.output
    assert sent == []


def test_a_failed_http_get_says_nothing_about_the_vm(vm, monkeypatch):
    async def fake(self, args):
        raise httpx.ReadTimeout("slow site")

    monkeypatch.setattr(ToolRunner, "_http_get", fake)
    out = run(vm, "http_get", {"url": "http://example.com"})
    assert not out.ok and out.output == "http_get failed: slow site"


@pytest.mark.parametrize("status", ["error", "success"], ids=["an_error", "unreadable"])
def test_a_stored_secret_across_the_cut_of_a_vm_reply_leaves_no_fragment(monkeypatch, tmp_path, status):
    """KAN-433: the reply is cut to 300 characters; the masker no longer knows a value the cut has split."""
    stored = "Zq7-" + "hunter-gather-" * 4
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", stored)
    reply = {"status": status, "returncode": 0, "output": "x" * 245 + stored}
    runner = _replying_runner(tmp_path, lambda request: httpx.Response(200, json=reply))
    out = asyncio.run(runner.run("run_shell", {"command": "true"}))
    assert not out.ok and "the call may have partly run" in out.output
    assert "Zq7-" not in out.output and "xxx" in out.output


# --- KAN-449: a stored secret is masked on Operon's side before the VM's output is cut -----------------------------


VALUE = "Zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
FRAGMENT = VALUE[:4]


@pytest.fixture
def secret(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", VALUE)


def _across(limit: int) -> str:
    """A text whose stored secret starts 6 characters before ``limit``."""
    return "a" * (limit - 6) + VALUE + "b" * 100


def _never_sent(vm) -> None:
    for command in vm.commands:
        script = command[-1]
        sent = __import__("base64").b64decode(script.split('b64decode("')[1].split('"')[0]).decode()
        assert VALUE not in script and VALUE not in sent


def test_read_file_cut_leaves_no_secret_fragment(vm, secret):
    (vm.home / "notes.txt").write_text(_across(TEXT_LIMIT))
    out = run(vm, "read_file", {"path": "notes.txt"})
    assert out.ok and FRAGMENT not in out.output
    assert out.output.endswith(f"\n[cut: {len(_across(TEXT_LIMIT)) - TEXT_LIMIT} more characters]")
    _never_sent(vm)


def test_list_dir_cut_leaves_no_secret_fragment(vm, secret):
    folder = vm.home / "many"
    folder.mkdir()
    for i in range(194):  # each line is 103 characters with its newline
        (folder / f"a{i:03d}{'x' * 96}").touch()
    (folder / f"z{'x' * 11}{VALUE}").touch()  # the value starts at TEXT_LIMIT - 6
    (folder / "zz").touch()
    out = run(vm, "list_dir", {"path": "many"})
    total = sum(len(p.name) + 3 for p in folder.iterdir()) - 1
    assert out.ok and FRAGMENT not in out.output
    assert out.output.endswith(f"\n[cut: {total - TEXT_LIMIT} more characters]")
    _never_sent(vm)


@pytest.mark.parametrize("redirect", ["", " >&2"], ids=["stdout", "stderr"])
def test_shell_cut_leaves_no_secret_fragment(vm, secret, redirect):
    (vm.home / "out.txt").write_text(_across(STREAM_LIMIT))
    out = run(vm, "run_shell", {"command": "cat out.txt" + redirect})
    assert out.ok and FRAGMENT not in out.output
    assert f"\n[cut: {len(_across(STREAM_LIMIT)) - STREAM_LIMIT} more characters]" in out.output
    _never_sent(vm)


def test_the_cut_note_counts_past_the_window_the_vm_sends(vm):
    (vm.home / "huge.txt").write_text("x" * 200_000)
    note = f"\n[cut: {200_000 - TEXT_LIMIT} more characters]"
    assert run(vm, "read_file", {"path": "huge.txt"}).output == "x" * TEXT_LIMIT + note
    shell = run(vm, "run_shell", {"command": "cat huge.txt"}).output
    assert f"\n[cut: {200_000 - STREAM_LIMIT} more characters]\nstderr:" in shell


def test_a_secret_across_the_vm_window_end_is_never_shown(vm, secret, monkeypatch):
    margin = 1000
    monkeypatch.setattr("operon.agent.tools.runner._MASK_MARGIN", margin)
    long_value = "Jm4" + "n" * 197
    vault.set_secret("long", long_value)
    head = long_value * 10  # masked, this is 1920 characters shorter: more than the margin
    (vm.home / "notes.txt").write_text(head + "a" * (TEXT_LIMIT + margin - 6 - len(head)) + VALUE + "b" * 100)
    out = run(vm, "read_file", {"path": "notes.txt"})
    assert out.ok and FRAGMENT not in out.output and long_value[:4] not in out.output
    assert "a" * 100 in out.output


def test_a_secret_longer_than_the_vm_window_margin_is_never_shown(vm, secret, monkeypatch):
    monkeypatch.setattr("operon.agent.tools.runner._MASK_MARGIN", 1000)  # the VM sends this much past the limit
    long_value = "Jm4" + "".join(f"{i:04d}" for i in range(1250))  # 5,003 characters, five times the margin
    vault.set_secret("long", long_value)
    (vm.home / "notes.txt").write_text("a" * (TEXT_LIMIT - 6) + long_value + "b" * 10_000)
    out = run(vm, "read_file", {"path": "notes.txt"})
    assert out.ok and "[cut:" in out.output and long_value[:4] not in out.output
    assert "a" * 100 in out.output


def test_vm_text_that_fits_stays_raw(vm, secret):
    text = f"login {VALUE}"
    (vm.home / "notes.txt").write_text(text)
    assert run(vm, "read_file", {"path": "notes.txt"}).output == text
