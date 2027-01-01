"""`operon run` (in process and --request) and `operon serve` (KAN-89), offline."""

from __future__ import annotations

import asyncio
import io
import json
import os
import queue
import random
import select
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from operon import cli
from operon.api import ws_stream
from operon.api.runtime import loops
from operon.api.server import app
from operon.models.common import RunStatus
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop


def _use(monkeypatch: pytest.MonkeyPatch, loop) -> None:
    monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)


def _answers(*replies: str):
    queue = list(replies)
    asked: list[str] = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return queue.pop(0)

    return ask, asked


def test_parser_builds_the_task_payload() -> None:
    args = cli.build_parser().parse_args(
        ["run", "Order lunch", "--desktop", "--mode", "ask", "--max-steps", "9", "--url", "https://x.test"]
    )
    assert cli._payload(args) == {
        "intent": "Order lunch",
        "environment": "desktop",
        "max_steps": 9,
        "start_url": "https://x.test",
        "permission_mode": "ask",
    }
    assert args.request is False


def test_after_names_the_run_to_follow_up() -> None:
    args = cli.build_parser().parse_args(["run", "now also do this", "--after", "run-1"])
    assert cli._payload(args)["follow_up_of"] == "run-1"


async def test_a_follow_up_runs_where_the_earlier_run_did(monkeypatch) -> None:
    sent: list[dict] = []

    class Client:
        async def status(self, run_id: str) -> dict:
            return {"environment": "desktop"}

        async def close(self) -> None:
            pass

    async def drive(client, payload, **kwargs):
        sent.append(payload)
        return 0, None

    monkeypatch.setattr(cli, "RemoteClient", lambda *a, **k: Client())
    monkeypatch.setattr(cli, "drive", drive)
    args = cli.build_parser().parse_args(["run", "also this", "--after", "run-1", "--request", "--api-key", "k"])

    assert await cli._run(args) == 0
    assert sent[0]["environment"] == "desktop" and sent[0]["follow_up_of"] == "run-1"


async def test_model_is_sent_only_when_given() -> None:
    bodies: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(202, json={"run_id": "r"})

    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.MockTransport(answer))
    try:
        for extra in (["--model", "gemini-4-carbon"], []):
            await client.start(cli._payload(cli.build_parser().parse_args(["run", "x", "--request", *extra])))
    finally:
        await client.close()

    assert bodies[0]["model"] == "gemini-4-carbon" and "model" not in bodies[1]


@pytest.mark.parametrize("where", ["here", "--request"])
async def test_a_named_model_wins_over_the_followed_runs_retired_one(monkeypatch, tmp_path, where) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    earlier = loop.run_store.create_run("Save the form", model="gemini-3-flash-preview").run_id  # not offered
    await loop.run_store.set_status(earlier, RunStatus.SUCCEEDED)
    client = (
        cli.LocalClient() if where == "here"
        else cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.ASGITransport(app=app))
    )

    def payload(*extra: str) -> dict:
        return cli._payload(cli.build_parser().parse_args(["run", "again", "--after", earlier, *extra]))

    try:
        with pytest.raises(Exception, match="Choose another model"):
            await client.start(payload())
        status = await client.start(payload("--model", "gemini-4-carbon"))
    finally:
        await client.close()

    assert status["model"]["id"] == "gemini-4-carbon"


def test_parser_rejects_an_unknown_mode() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "x", "--mode", "yolo"])


def test_parser_has_no_cloud_subcommand() -> None:
    # KAN-278: the Azure Linux VM it drove was deleted, so `operon cloud` is gone.
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["cloud", "open"])


async def test_local_run_asks_approves_and_reports(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    ask, asked = _answers("y", "s")
    lines: list[str] = []

    code, report = await cli.drive(
        cli.LocalClient(),
        {"intent": "Save the form", "permission_mode": "ask", "max_steps": 5},
        ask=ask,
        out=lines.append,
        poll_s=0.01,
    )

    assert code == 1  # stopped at the second approval
    assert len(asked) == 2
    assert report["status"] == "cancelled" and report["approvals"] == 1
    assert len(executor.executed) == 1
    assert any(line.startswith("Approval needed (ask mode)") for line in lines)
    assert "\nArtifacts: " in lines[-1]
    assert (await loop.run_store.get_run(report["run_id"])).mode == "batch"  # no page watches it


async def test_a_correction_typed_at_the_prompt_declines(monkeypatch, tmp_path) -> None:
    from operon.agent import control

    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    seen_hints: list[str | None] = []

    def ask(prompt: str) -> str:
        if seen_hints:
            return "s"
        seen_hints.append("asked")
        return "click Cancel instead"

    real_resume = loop.resume_run

    async def resume(run_id: str, *, approve_gated_action: bool = True, question: str | None = None):
        seen_hints.append(control.consume_override_hint(run_id))
        control.set_override_hint(run_id, seen_hints[-1])
        return await real_resume(run_id, approve_gated_action=approve_gated_action, question=question)

    loop.resume_run = resume
    code, _ = await cli.drive(
        cli.LocalClient(), {"intent": "x", "permission_mode": "ask"}, ask=ask, out=lambda _: None, poll_s=0.01
    )

    assert code == 1
    assert "click Cancel instead" in seen_hints[1]
    assert executor.executed == []


async def test_ctrl_c_takes_over_and_enter_hands_back(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    interrupts = cli._Interrupts()
    interrupts(2, None)  # one Ctrl+C before the first poll
    ask, asked = _answers("I logged in", "")

    async def finish_after_hand_back(run_id, note=None):
        response = await real_hand_back(run_id, note)
        from operon.models.common import RunStatus

        await loop.run_store.set_status(run_id, RunStatus.SUCCEEDED)
        return response

    real_hand_back = loop.hand_back
    loop.hand_back = finish_after_hand_back
    code, report = await cli.drive(
        cli.LocalClient(), {"intent": "x", "permission_mode": "ask"}, ask=ask, out=lambda _: None,
        poll_s=0.01, interrupts=interrupts,
    )

    assert code == 0
    assert asked[0].startswith("Press Enter to hand back")
    assert report["takeovers"] == 1 and report["outcome"] == "Done"


def test_a_second_ctrl_c_quits() -> None:
    interrupts = cli._Interrupts()
    interrupts(2, None)
    with pytest.raises(KeyboardInterrupt):
        interrupts(2, None)


async def test_without_a_terminal_a_local_run_stops_instead_of_hanging(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    code, report = await cli.drive(
        cli.LocalClient(), {"intent": "x", "permission_mode": "ask"}, ask=lambda _: pytest.fail("asked"),
        out=lambda _: None, interactive=False, poll_s=0.01,
    )
    assert code == 1 and report["status"] == "cancelled"
    assert executor.executed == []


async def test_request_mode_drives_a_running_api(monkeypatch, tmp_path) -> None:
    from operon.api.routes import frontdoor as routes

    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    monkeypatch.setattr(routes, "test_safe_mode_enabled", lambda: False)

    async def no_cdp(mode: str) -> None:
        return None

    monkeypatch.setattr("operon.api.dependencies.ensure_cdp_ready", no_cdp)
    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.ASGITransport(app=app))
    try:
        code, report = await cli.drive(
            client, {"intent": "Save the form", "permission_mode": "auto", "max_steps": 2},
            ask=lambda _: pytest.fail("asked"), out=lambda _: None, poll_s=0.01,
        )
    finally:
        await client.close()

    assert code == 1  # the scripted model never finishes, so the run hits max_steps
    assert report["steps"] == 2 and len(executor.executed) == 2


async def test_request_mode_leaves_a_paused_run(monkeypatch, tmp_path) -> None:
    from operon.api.routes import frontdoor as routes

    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    monkeypatch.setattr(routes, "test_safe_mode_enabled", lambda: False)

    async def no_cdp(mode: str) -> None:
        return None

    monkeypatch.setattr("operon.api.dependencies.ensure_cdp_ready", no_cdp)
    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.ASGITransport(app=app))
    lines: list[str] = []
    try:
        code, report = await cli.drive(
            client, {"intent": "x", "permission_mode": "ask"}, ask=lambda _: pytest.fail("asked"),
            out=lines.append, interactive=False, poll_s=0.01, leave_paused=True,
        )
    finally:
        await client.close()

    assert code == 2 and report is None
    assert any(line.startswith("Left paused") for line in lines)
    link = [line for line in lines if line.startswith("Run ") and " is on " in line]
    assert link and "is on http://" in link[0] and "/app" not in link[0]


async def test_remote_errors_carry_the_api_detail() -> None:
    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.ASGITransport(app=app))
    try:
        with pytest.raises(RuntimeError, match="404"):
            await client.status("missing-run")
    finally:
        await client.close()


def _serve_calls(monkeypatch) -> list:
    import uvicorn

    calls: list = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: calls.append((a, k)))
    return calls


def test_serve_prints_the_api_address_and_where_the_key_comes_from(monkeypatch, capsys) -> None:
    monkeypatch.setenv("API_KEYS", "k1,k2")
    calls = _serve_calls(monkeypatch)

    assert cli.main(["serve", "--port", "9000"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines() == ["API: http://127.0.0.1:9000", "API key: from API_KEYS"]
    assert "k1" not in out and len(calls) == 1


def test_serve_never_prints_a_generated_key(monkeypatch, capsys, tmp_path) -> None:
    from operon.api import auth

    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("OPERON_ALLOW_UNAUTHENTICATED", raising=False)
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(auth, "auth_disabled", lambda: False)
    _serve_calls(monkeypatch)

    assert cli.main(["serve"]) == 0
    out = capsys.readouterr().out
    key_file = auth.api_key_file()
    key = key_file.read_text(encoding="utf-8").strip()
    assert key and key not in out
    assert f"API key file: {key_file}" in out


def test_serve_says_when_authentication_is_off(monkeypatch, capsys) -> None:
    from operon.api import auth

    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.setattr(auth, "auth_disabled", lambda: True)
    _serve_calls(monkeypatch)

    assert cli.main(["serve"]) == 0
    assert "Authentication is off" in capsys.readouterr().out


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5", "example.com"])
def test_serve_refuses_a_non_loopback_host(monkeypatch, capsys, host) -> None:
    calls = _serve_calls(monkeypatch)

    assert cli.main(["serve", "--host", host]) == 2
    captured = capsys.readouterr()
    assert f"refusing to listen on {host}" in captured.err and "--allow-remote" in captured.err
    assert captured.out == "" and calls == []


def test_serve_allow_remote_warns_and_starts(monkeypatch, capsys) -> None:
    monkeypatch.setenv("API_KEYS", "k1")
    calls = _serve_calls(monkeypatch)

    assert cli.main(["serve", "--host", "0.0.0.0", "--allow-remote", "--port", "9001"]) == 0
    captured = capsys.readouterr()
    assert "warning" in captured.err and "0.0.0.0" in captured.err
    assert "API: http://127.0.0.1:9001" in captured.out
    assert calls and calls[0][1]["host"] == "0.0.0.0"


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "LocalHost"])
def test_serve_allows_loopback_hosts(monkeypatch, capsys, host) -> None:
    monkeypatch.setenv("API_KEYS", "k1")
    calls = _serve_calls(monkeypatch)

    assert cli.main(["serve", "--host", host]) == 0
    assert capsys.readouterr().err == "" and len(calls) == 1


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com"])
def test_serve_refuses_remote_when_authentication_is_off(monkeypatch, capsys, host) -> None:
    from operon.api import auth

    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.setattr(auth, "auth_disabled", lambda: True)
    calls = _serve_calls(monkeypatch)

    assert cli.main(["serve", "--host", host, "--allow-remote"]) == 2
    captured = capsys.readouterr()
    assert "authentication off" in captured.err and "OPERON_ALLOW_UNAUTHENTICATED" in captured.err
    assert captured.out == "" and calls == []


@pytest.mark.usefixtures("load_env_files")
def test_serve_remote_guard_sees_the_env_file_the_server_will_load(monkeypatch, capsys, tmp_path) -> None:
    # create_app() reloads .env with override=True, so an .env that turns auth off must be judged
    # before the remote bind is allowed, even when the environment says auth is on. (API_KEYS from the
    # real environment is put back by load_stored_keys, so that one cannot be cleared this way.)
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.setenv("OPERON_ALLOW_UNAUTHENTICATED", "false")  # so teardown restores whatever .env writes
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))
    (tmp_path / ".env").write_text("OPERON_ALLOW_UNAUTHENTICATED=true\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    calls = _serve_calls(monkeypatch)

    assert cli.main(["serve", "--host", "0.0.0.0", "--allow-remote"]) == 2
    assert "authentication off" in capsys.readouterr().err and calls == []


@pytest.mark.parametrize(
    ("host", "shown"),
    [
        ("0.0.0.0", "127.0.0.1"),
        ("::", "127.0.0.1"),
        ("", "127.0.0.1"),
        ("127.0.0.1", "127.0.0.1"),
        ("::1", "[::1]"),
        ("fe80::1", "[fe80::1]"),
        ("example.com", "example.com"),
    ],
)
def test_display_host(host, shown) -> None:
    assert cli._display_host(host) == shown


def _run_args(*extra: str):
    return cli.build_parser().parse_args(["run", "--request", *extra, "task"])


def test_api_key_file_is_read_and_stripped(tmp_path) -> None:
    key_file = tmp_path / "key"
    key_file.write_text("  filekey\n", encoding="utf-8")

    assert cli._resolve_api_key(_run_args("--api-key-file", str(key_file))) == "filekey"


def test_api_key_wins_over_api_key_file(tmp_path) -> None:
    key_file = tmp_path / "key"
    key_file.write_text("filekey", encoding="utf-8")

    assert cli._resolve_api_key(_run_args("--api-key", "flag", "--api-key-file", str(key_file))) == "flag"


def test_no_key_flags_resolve_to_none() -> None:
    assert cli._resolve_api_key(_run_args()) is None


@pytest.mark.parametrize("content", ["", "  \n"])
def test_run_with_an_empty_api_key_file_exits_2(tmp_path, capsys, content) -> None:
    key_file = tmp_path / "key"
    key_file.write_text(content, encoding="utf-8")

    assert cli.main(["run", "--request", "--api-key-file", str(key_file), "task"]) == 2
    assert "empty" in capsys.readouterr().err


def test_run_with_an_unreadable_api_key_file_exits_2(tmp_path, capsys) -> None:
    assert cli.main(["run", "--request", "--api-key-file", str(tmp_path / "missing"), "task"]) == 2
    assert "cannot read --api-key-file" in capsys.readouterr().err


def test_resume_with_an_unreadable_api_key_file_exits_2(tmp_path, capsys) -> None:
    assert cli.main(["resume", "r1", "--request", "--api-key-file", str(tmp_path / "missing")]) == 2
    assert "cannot read --api-key-file" in capsys.readouterr().err


def test_resume_and_runs_accept_api_key_file() -> None:
    parser = cli.build_parser()
    assert parser.parse_args(["runs", "--interrupted", "--api-key-file", "p"]).api_key_file == "p"
    assert parser.parse_args(["resume", "r1", "--api-key-file", "p"]).api_key_file == "p"


async def test_settle_subprocess_pipes_waits_only_on_windows(monkeypatch) -> None:
    slept: list[float] = []

    async def fake_sleep(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr(cli.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(cli.sys, "platform", "linux")
    await cli.settle_subprocess_pipes()
    assert slept == []
    monkeypatch.setattr(cli.sys, "platform", "win32")
    await cli.settle_subprocess_pipes()
    assert slept == [0.25]


def test_closed_pipe_noise_is_dropped_but_other_errors_still_print(monkeypatch) -> None:
    seen: list[BaseException] = []
    monkeypatch.setattr(cli.sys, "unraisablehook", lambda u: seen.append(u.exc_value))
    cli.quiet_closed_pipe_noise()

    class Unraisable:
        def __init__(self, exc: BaseException) -> None:
            self.exc_value = exc

    cli.sys.unraisablehook(Unraisable(ValueError("I/O operation on closed pipe")))
    other = ValueError("something else")
    cli.sys.unraisablehook(Unraisable(other))
    cli.sys.unraisablehook(Unraisable(OSError("closed pipe")))
    assert seen[0] is other and isinstance(seen[1], OSError) and len(seen) == 2


def test_run_output_keeps_library_warnings_out(monkeypatch) -> None:
    import logging

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", logging.WARNING)
    monkeypatch.setattr(logging.getLogger("operon"), "level", logging.NOTSET)  # "run" sets it; put it back
    cli._console_logging("run")
    try:
        assert root.level == logging.ERROR and root.handlers
        assert "%(run_tag)s" in root.handlers[0].formatter._fmt  # KAN-257: the run id shows, as in serve
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)

    cli._console_logging("serve")
    assert root.handlers == []


def test_run_keeps_operon_warnings_in_the_run_log_and_off_the_console(monkeypatch, tmp_path, capsys) -> None:
    """KAN-544: under `operon run` a retry warning was never created, so no run log held it."""
    import logging

    from operon.core.run_logging import run_log_scope

    root, operon = logging.getLogger(), logging.getLogger("operon")
    levels = root.level, operon.level
    monkeypatch.setattr(root, "handlers", [])
    try:
        operon.setLevel(logging.NOTSET)
        cli._console_logging("run")
        with run_log_scope("run-1", tmp_path):
            logging.getLogger("operon.clients.gemini").warning("Retrying the request")
            logging.getLogger("operon.clients.gemini").info("quiet detail")
            logging.getLogger("operon.clients.gemini").error("it failed")
        logging.getLogger("other.library").warning("library noise")
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
        root.setLevel(levels[0])
        operon.setLevel(levels[1])

    log = (tmp_path / "operon.log").read_text(encoding="utf-8")
    assert "Retrying the request" in log and "it failed" in log and "quiet detail" not in log
    console = capsys.readouterr().err
    assert "it failed" in console
    assert "Retrying" not in console and "library noise" not in console


def test_run_leaves_a_host_that_set_up_logging_alone(monkeypatch) -> None:
    import logging

    handler = logging.NullHandler()
    monkeypatch.setattr(logging.getLogger(), "handlers", [handler])
    operon = logging.getLogger("operon")
    monkeypatch.setattr(operon, "level", logging.NOTSET)
    cli._console_logging("run")
    assert operon.level == logging.NOTSET and handler.filters == []


class _FakeClient:
    """A run that pauses on the model's own confirmation (needs_you), then finishes."""

    def __init__(self, kind: str = "needs_you") -> None:
        self.kind, self.approved = kind, 0

    async def start(self, payload):
        return {"run_id": "r1", "environment": "desktop", "permission_mode": "auto", "recent_steps": [],
                "done": False, "in_takeover": False,
                "waiting": {"kind": self.kind, "gate": None, "reason": "Confirm the change"}}

    async def approve(self, run_id, plan=None, question=None):
        self.approved += 1
        return {"run_id": run_id, "recent_steps": [], "done": True, "in_takeover": False, "waiting": None}

    async def stop(self, run_id):
        return {"run_id": run_id, "recent_steps": [], "done": True, "in_takeover": False, "waiting": None}

    async def report(self, run_id):
        return {"status": "succeeded"}

    def format_report(self, report):
        return "report"


async def test_auto_confirm_answers_the_models_pause_when_on(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_AUTO_CONFIRM", "on")
    client, lines = _FakeClient(), []
    code, _ = await cli.drive(client, {"intent": "x"}, ask=lambda _: "n", out=lines.append,
                              interactive=False, poll_s=0.01)
    assert code == 0 and client.approved == 1
    assert any("Auto-confirming" in line for line in lines)


async def test_auto_confirm_is_off_by_default_and_never_answers_gates(monkeypatch) -> None:
    monkeypatch.delenv("OPERON_AUTO_CONFIRM", raising=False)
    off = _FakeClient()
    await cli.drive(off, {"intent": "x"}, ask=lambda _: "n", out=lambda _: None, interactive=False, poll_s=0.01)
    assert off.approved == 0  # no terminal: stopped, not approved
    monkeypatch.setenv("OPERON_AUTO_CONFIRM", "on")
    gate = _FakeClient(kind="approval")
    await cli.drive(gate, {"intent": "x"}, ask=lambda _: "n", out=lambda _: None, interactive=False, poll_s=0.01)
    assert gate.approved == 0


def test_cli_payload_defaults_max_steps_to_25() -> None:
    args = cli.build_parser().parse_args(["run", "do it"])
    assert args.max_steps is None and cli._payload(args)["max_steps"] == 25
    args = cli.build_parser().parse_args(["run", "do it", "--max-steps", "7"])
    assert cli._payload(args)["max_steps"] == 7


def test_run_without_a_task_is_a_usage_error(capsys) -> None:
    assert cli.main(["run"]) == 2
    assert "give a task" in capsys.readouterr().err


def test_version_flag(capsys) -> None:
    from operon import __version__

    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"operon {__version__}"


async def test_auto_confirm_never_answers_a_page_dialog_pause(monkeypatch) -> None:
    # A page confirm the executor cancelled waits as an approval (the "dialog" gate): auto-confirm
    # answers only the model's own confirmation pause, never an approval.
    monkeypatch.setenv("OPERON_AUTO_CONFIRM", "on")

    class _DialogClient(_FakeClient):
        async def start(self, payload):
            status = await super().start(payload)
            status["waiting"] = {"kind": "approval", "gate": "dialog", "reason": 'The page asked: "Delete?" Accept?'}
            return status

    client = _DialogClient()
    await cli.drive(client, {"intent": "x"}, ask=lambda _: "n", out=lambda _: None, interactive=False, poll_s=0.01)
    assert client.approved == 0


async def _start_timeout_seen(monkeypatch, health: dict | None = None, **env) -> float:
    import httpx

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json=health if health is not None else {"status": "ok"})
        seen.update(request.extensions["timeout"])
        return httpx.Response(202, json={"run_id": "r1"})

    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.MockTransport(handler))
    await client.start({"intent": "x"})
    return seen["read"]


async def test_the_remote_start_request_outwaits_the_start_budget_the_server_reports(monkeypatch) -> None:
    """The server boots a billed machine inside the start request. Its own budget (on /health) decides,
    not this machine's settings: a server with a longer budget than the client's defaults is outwaited."""
    monkeypatch.delenv("OPERON_ENVIRONMENT", raising=False)
    reported = await _start_timeout_seen(monkeypatch, health={"status": "ok", "start_budget_s": 3600})
    assert reported == 30.0 + 3600 + cli.START_MARGIN_S
    # the client's own (default) settings would have said less
    assert reported > await _start_timeout_seen(monkeypatch)


async def test_an_older_server_without_a_budget_falls_back_to_this_machines_longest_budget(monkeypatch) -> None:
    fallback = await _start_timeout_seen(monkeypatch, OPERON_DOCKUR_BOOT_TIMEOUT="1800")
    assert fallback == 30.0 + 1800 + cli.START_MARGIN_S
    odd = await _start_timeout_seen(monkeypatch, health={"status": "ok", "start_budget_s": "soon"})
    assert odd == fallback  # a malformed value is ignored


async def test_health_reports_this_servers_own_start_budget(monkeypatch) -> None:
    import httpx

    from operon.api.server import app

    monkeypatch.setenv("OPERON_AZURE_START_TIMEOUT", "3000")
    monkeypatch.setenv("OPERON_AZURE_GUEST_TIMEOUT", "600")
    monkeypatch.setenv("OPERON_DOCKUR_BOOT_TIMEOUT", "1800")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080") as client:
        monkeypatch.delenv("OPERON_ENVIRONMENT", raising=False)
        live = (await client.get("/health")).json()
        monkeypatch.setenv("OPERON_ENVIRONMENT", "azure-vm")
        azure = (await client.get("/health")).json()
    assert live["start_budget_s"] == 0.0  # a live server boots nothing: its clients keep the plain 30 s
    assert azure["status"] == "ok" and azure["start_budget_s"] == 3600.0  # its own provider, not the longest


async def test_other_remote_calls_keep_the_short_timeout(monkeypatch) -> None:
    import httpx

    monkeypatch.setenv("OPERON_ENVIRONMENT", "azure-vm")
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.extensions["timeout"])
        return httpx.Response(200, json={"status": "running"})

    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.MockTransport(handler))
    await client.status("r1")
    assert seen["read"] == 30.0


async def test_a_live_server_keeps_the_plain_30_second_start_timeout(monkeypatch) -> None:
    assert await _start_timeout_seen(monkeypatch, health={"status": "ok", "start_budget_s": 0}) == 30.0


async def test_a_budget_from_the_server_is_clamped_or_ignored(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_DOCKUR_BOOT_TIMEOUT", "1800")
    fallback = 30.0 + 1800 + cli.START_MARGIN_S
    huge = await _start_timeout_seen(monkeypatch, health={"status": "ok", "start_budget_s": 10**9})
    assert huge == 30.0 + cli.MAX_SERVER_BUDGET_S + cli.START_MARGIN_S  # clamped to two hours
    for bad in (-5, float("inf"), float("nan"), True, "9"):
        assert await _start_timeout_seen(monkeypatch, health={"status": "ok", "start_budget_s": bad}) == fallback, bad


async def test_the_health_lookup_uses_a_short_timeout_so_a_hung_server_costs_five_seconds(monkeypatch) -> None:
    import httpx

    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            seen["health"] = request.extensions["timeout"]["read"]
            raise httpx.ReadTimeout("hung", request=request)
        seen["start"] = request.extensions["timeout"]["read"]
        return httpx.Response(202, json={"run_id": "r1"})

    monkeypatch.setenv("OPERON_DOCKUR_BOOT_TIMEOUT", "1800")
    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.MockTransport(handler))
    await client.start({"intent": "x"})
    assert seen["health"] == cli.HEALTH_TIMEOUT_S == 5.0
    assert seen["start"] == 30.0 + 1800 + cli.START_MARGIN_S  # a hung /health falls back to the client's budget


async def _timeouts_by_path(monkeypatch, calls) -> dict[str, float]:
    import httpx

    seen: dict[str, float] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "start_budget_s": 900})
        seen[request.url.path.rsplit("/", 1)[-1]] = request.extensions["timeout"]["read"]
        return httpx.Response(200, json={"status": "running", "run_id": "r1"})

    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.MockTransport(handler))
    for call in calls:
        await call(client)
    return seen


async def test_every_remote_call_that_can_boot_the_provider_waits_for_the_server_budget(monkeypatch) -> None:
    """After an API restart these routes start the billed machine inside the request, so a 30 s limit
    would report failure while the server goes on and resumes the run unattended."""
    long = 30.0 + 900 + cli.START_MARGIN_S
    seen = await _timeouts_by_path(monkeypatch, [
        lambda c: c.resume_interrupted("r1"),
        lambda c: c.approve("r1"),
        lambda c: c.decline("r1", None),
        lambda c: c.take_over("r1"),
        lambda c: c.hand_back("r1", None),
    ])
    assert seen == {
        "resume-interrupted": long, "approve": long, "decline": long, "takeover": long, "handback": long,
    }


async def test_status_stop_and_report_keep_the_short_timeout(monkeypatch) -> None:
    seen = await _timeouts_by_path(monkeypatch, [
        lambda c: c.status("r1"),
        lambda c: c.stop("r1"),
        lambda c: c.report("r1"),
    ])
    assert seen == {"r1": 30.0, "stop": 30.0, "report": 30.0}


# -- `operon open` (KAN-389): the Run room in the browser, the key only in the URL fragment ----------


_OPEN_KEY = "open-test-key-0123456789abcdef"


def _open_setup(monkeypatch: pytest.MonkeyPatch, *, answers: bool = True) -> list[str]:
    import webbrowser

    opened: list[str] = []
    monkeypatch.setenv("API_KEYS", _OPEN_KEY)
    monkeypatch.delenv("OPERON_API_URL", raising=False)
    monkeypatch.setattr(cli, "_api_answers", lambda base: answers)
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    return opened


def test_open_puts_the_key_in_the_fragment_and_never_prints_it(monkeypatch, capsys) -> None:
    opened = _open_setup(monkeypatch)
    assert cli.main(["open"]) == 0
    assert opened == [f"http://127.0.0.1:8080/app#key={_OPEN_KEY}"]
    shown = capsys.readouterr()
    assert shown.out.strip() == "Opening the Run room at http://127.0.0.1:8080/app"
    assert _OPEN_KEY not in shown.out + shown.err
    assert "#key" not in shown.out + shown.err


def test_open_a_run_goes_to_its_page(monkeypatch, capsys) -> None:
    opened = _open_setup(monkeypatch)
    assert cli.main(["open", "--run", "run-1", "--url", "http://127.0.0.1:9000/"]) == 0
    assert opened == [f"http://127.0.0.1:9000/app/runs/run-1#key={_OPEN_KEY}"]
    assert _OPEN_KEY not in capsys.readouterr().out


def test_open_fails_cleanly_when_no_api_answers(monkeypatch, capsys) -> None:
    opened = _open_setup(monkeypatch, answers=False)
    assert cli.main(["open"]) == 1
    assert opened == []
    err = capsys.readouterr().err
    assert "operon serve" in err
    assert _OPEN_KEY not in err


@pytest.mark.parametrize("url", ["http://example.com:8080", "http://127.0.0.1.evil.test", "ftp://127.0.0.1",
                                 "http://localhost\\@evil.example/", "file:///etc/passwd"])
def test_open_refuses_an_address_that_is_not_loopback(monkeypatch, capsys, url) -> None:
    opened = _open_setup(monkeypatch)
    asked: list[str] = []
    monkeypatch.setattr(cli, "_api_answers", lambda base: asked.append(base) or True)
    assert cli.main(["open", "--url", url]) == 1
    assert opened == [] and asked == []
    err = capsys.readouterr().err
    assert "loopback" in err and _OPEN_KEY not in err


# ── KAN-393: the plan before the start ───────────────────────────────────────


class _PlanClient:
    """A run that waits on its plan until it is approved."""

    def __init__(self, *refusals: Exception) -> None:
        self.calls: list[tuple] = []
        self.refusals = list(refusals)
        self.done = False

    def _status(self) -> dict:
        return {
            "run_id": "r1", "environment": "browser", "permission_mode": "risky", "in_takeover": False,
            "done": self.done, "recent_steps": [], "status": "waiting_for_user",
            "plan": {"steps": [{"text": "Open the page", "status": "now"}, {"text": "Place the order", "status": "todo"}]},
            "waiting": None if self.done else {"kind": "plan", "reason": "Check the plan before Operon starts."},
        }

    async def start(self, payload):
        return self._status()

    async def status(self, run_id):
        return self._status()

    async def approve(self, run_id, plan=None, question=None):
        self.calls.append(("approve", plan))
        if self.refusals:
            raise self.refusals.pop(0)
        self.done = True
        return self._status()

    async def decline(self, run_id, note, question=None):
        self.calls.append(("decline", note))
        self.done = True
        return self._status()

    async def report(self, run_id):
        return {"status": "succeeded"}

    def format_report(self, report):
        return "report"


async def _drive_plan(client, *replies: str) -> list[str]:
    answers = iter(replies)
    lines: list[str] = []
    await cli.drive(client, {"intent": "x"}, ask=lambda _: next(answers), out=lines.append, poll_s=0.01)
    return lines


async def test_the_plan_is_printed_and_y_starts_it() -> None:
    client = _PlanClient()
    lines = await _drive_plan(client, "y")
    assert client.calls == [("approve", None)]
    assert "  1. Open the page" in lines and "  2. Place the order" in lines


async def test_editing_the_plan_sends_the_persons_lines() -> None:
    client = _PlanClient()
    await _drive_plan(client, "e", "", "-", "Add it to the cart", "")
    assert client.calls == [("approve", ["Open the page", "Add it to the cart"])]


async def test_a_refused_edit_asks_again() -> None:
    client = _PlanClient(cli.ApiRefused("POST /approve -> 422: Write at least one step", 422))
    lines = await _drive_plan(client, "e", "-", "-", "", "y")
    assert client.calls == [("approve", []), ("approve", None)]
    assert any("not accepted" in line for line in lines)


async def test_free_text_at_the_plan_asks_for_a_new_one() -> None:
    client = _PlanClient()
    await _drive_plan(client, "search first")
    assert client.calls == [("decline", "search first")]


def test_review_plan_is_sent_only_when_asked() -> None:
    parser = cli.build_parser()
    assert cli._payload(parser.parse_args(["run", "x", "--review-plan"]))["review_plan"] is True
    assert "review_plan" not in cli._payload(parser.parse_args(["run", "x"]))


def test_review_plan_without_a_terminal_is_refused_before_anything_starts(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(cli, "LocalClient", lambda: pytest.fail("a run was started"))
    args = cli.build_parser().parse_args(["run", "x", "--review-plan"])
    assert asyncio.run(cli._run(args)) == 2
    assert "--request" in capsys.readouterr().err


# ── KAN-439: a changing call with no good answer says it may have gone through ──

_BASE = "http://127.0.0.1:8080"


def _replying(reply, sent: list) -> cli.RemoteClient:
    """A client whose server answers every call but /health with ``reply`` (an error to raise, or a response)."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "start_budget_s": 0})
        sent.append((request.method, request.url.path))
        if isinstance(reply, type):
            raise reply("lost", request=request)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return cli.RemoteClient(_BASE, None, transport=httpx.MockTransport(handler))


async def _error_of(call) -> Exception:
    try:
        await call
    except (RuntimeError, httpx.HTTPError, ValueError, AttributeError) as exc:
        return exc
    pytest.fail("the call did not fail")


_NO_GOOD_ANSWERS = [
    httpx.ReadTimeout,
    httpx.WriteError,
    httpx.RemoteProtocolError,
    httpx.Response(500, text="Internal Server Error"),
    httpx.Response(500, json=["not", "an", "object"]),
    httpx.Response(502, json={"detail": None}),
    httpx.Response(202, text="<html>not json</html>"),
]


@pytest.mark.parametrize("reply", _NO_GOOD_ANSWERS)
async def test_a_start_with_no_good_answer_says_the_run_may_have_started(reply) -> None:
    sent: list = []
    client = _replying(reply, sent)
    error = await _error_of(client.start({"intent": "x"}))
    await client.close()
    assert str(error) == (
        "Operon gave no good answer; the run may have started. "
        f"Check the run list at {_BASE}/app before you start it again."
    )
    assert sent == [("POST", "/app/api/runs")]  # never sent again


@pytest.mark.parametrize("lost", [httpx.ReadTimeout, httpx.WriteError])
@pytest.mark.parametrize("call", [
    lambda c: c.approve("r1"),
    lambda c: c.decline("r1", None),
    lambda c: c.hand_back("r1", "done"),
])
async def test_an_answer_with_a_lost_reply_says_it_may_have_arrived(call, lost) -> None:
    sent: list = []
    client = _replying(lost, sent)
    error = await _error_of(call(client))
    await client.close()
    assert str(error) == (
        "Operon gave no good answer; what you sent may have arrived. "
        f"Check the run at {_BASE}/app/runs/r1 before you send it again."
    )
    assert len(sent) == 1


async def test_only_a_changing_call_or_a_run_check_gets_the_new_words() -> None:
    async def said(reply, method: str = "start") -> str:
        client = _replying(reply, [])
        call = client.start({"intent": "x"}) if method == "start" else client.status("r1")
        error = await _error_of(call)
        await client.close()
        return str(error)

    assert "may have started" in await said(httpx.ReadError)
    # surely never sent, or Operon said what happened: its own words
    assert await said(httpx.ConnectError) == "lost"
    cleaned_up = httpx.Response(500, json={"detail": "the start failed and was cleaned up"})
    assert await said(cleaned_up) == "POST /app/api/runs -> 500: the start failed and was cleaned up"
    assert await said(httpx.Response(409, json={"detail": "busy"})) == "POST /app/api/runs -> 409: busy"
    assert await said(httpx.Response(409, json=["busy"])) == 'POST /app/api/runs -> 409: ["busy"]'
    # a success that is not an object is no answer either
    assert "may have started" in await said(httpx.Response(202, json=None))
    # a lost status check says the run may still be going, however it was lost
    lost = (f"Lost contact with Operon; run r1 may still be going. Check it at {_BASE}/app/runs/r1 "
            "before you start it again.")
    for reply in (*_NO_GOOD_ANSWERS, httpx.ConnectError, httpx.Response(200, json=None)):
        assert await said(reply, "status") == lost
    assert await said(cleaned_up, "status") == "GET /app/api/runs/r1 -> 500: the start failed and was cleaned up"
    assert await said(httpx.Response(404, json={"detail": "no run"}), "status") == (
        "GET /app/api/runs/r1 -> 404: no run")


async def test_another_read_keeps_its_own_error() -> None:
    client = _replying(httpx.ReadTimeout, [])
    error = await _error_of(client.interrupted())
    await client.close()
    assert str(error) == "lost"


_ANSWERS = {
    "approve": lambda c: c.approve("r1"),
    "decline": lambda c: c.decline("r1", None),
    "takeover": lambda c: c.take_over("r1"),
    "handback": lambda c: c.hand_back("r1", None),
    "stop": lambda c: c.stop("r1"),
    "resume-interrupted": lambda c: c.resume_interrupted("r1"),
}


@pytest.mark.parametrize("call", _ANSWERS.values(), ids=list(_ANSWERS))
@pytest.mark.parametrize("never_sent", [httpx.ConnectTimeout(""), httpx.ConnectError("refused")])
async def test_what_was_sent_for_a_run_and_never_left_says_it_did_not_arrive(call, never_sent) -> None:
    sent: list = []
    client = _replying(never_sent, sent)
    error = await _error_of(call(client))
    await client.close()
    assert str(error) == ("Could not reach Operon; what you sent did not arrive. Run r1 may still be going. "
                          f"Check it at {_BASE}/app/runs/r1.")
    assert len(sent) == 1


@pytest.mark.parametrize("call", [lambda c: c.start({"intent": "x"}), lambda c: c.interrupted()],
                         ids=["start", "interrupted"])
async def test_a_blank_error_of_a_start_or_another_read_is_not_printed_as_nothing(call) -> None:
    client = _replying(httpx.ConnectTimeout(""), [])
    error = await _error_of(call(client))
    await client.close()
    assert str(error) == "Could not reach Operon (ConnectTimeout)."
    assert isinstance(error.__cause__, httpx.ConnectTimeout)


@pytest.mark.parametrize("action", ["stop", "takeover"])
async def test_a_stop_or_takeover_that_never_left_is_sent_once_and_says_so(action) -> None:
    sent: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "start_budget_s": 0})
        sent.append((request.method, request.url.path))
        if request.url.path == "/app/api/runs":
            return httpx.Response(202, json={
                "run_id": "r1", "environment": "browser", "permission_mode": "ask", "done": False,
                "in_takeover": False, "waiting": {"kind": "approval", "reason": "Approval needed"}})
        raise httpx.ConnectTimeout("", request=request)

    client = cli.RemoteClient(_BASE, None, transport=httpx.MockTransport(handler))
    interrupts = cli._Interrupts()
    interrupts.count = 1 if action == "takeover" else 0
    error = await _error_of(cli.drive(client, {"intent": "x"}, ask=lambda _: "s", out=lambda _: None,
                                      interrupts=interrupts))
    await client.close()
    assert str(error).startswith("Could not reach Operon; what you sent did not arrive. Run r1 ")
    assert sent == [("POST", "/app/api/runs"), ("POST", f"/app/api/runs/r1/{action}")]


@pytest.mark.parametrize("lost", ["status", "report"])
def test_run_says_the_run_may_still_be_going_when_a_check_is_lost(monkeypatch, capsys, lost) -> None:
    sent: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "start_budget_s": 0})
        sent.append(request.method)
        if request.method == "POST":
            return httpx.Response(202, json={"run_id": "r1", "environment": "browser", "permission_mode": "ask",
                                             "done": lost == "report", "in_takeover": False})
        raise httpx.ReadTimeout("", request=request)

    client = cli.RemoteClient(_BASE, None, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(cli, "RemoteClient", lambda *a, **k: client)
    args = cli.build_parser().parse_args(["run", "x", "--request"])
    assert asyncio.run(cli._run(args)) == 1
    words = {
        "status": (f"Lost contact with Operon; run r1 may still be going. Check it at {_BASE}/app/runs/r1 "
                   "before you start it again."),
        "report": f"Run r1 has finished, but its report did not arrive. See it at {_BASE}/app/runs/r1.",
    }
    assert f"operon run: {words[lost]}" in capsys.readouterr().err
    assert sent == ["POST", "GET"]


def test_run_prints_that_a_lost_start_may_have_started_and_exits_1(monkeypatch, capsys) -> None:
    sent: list = []
    client = _replying(httpx.ReadTimeout, sent)
    monkeypatch.setattr(cli, "RemoteClient", lambda *a, **k: client)
    args = cli.build_parser().parse_args(["run", "x", "--request"])
    assert asyncio.run(cli._run(args)) == 1
    assert "operon run: Operon gave no good answer; the run may have started." in capsys.readouterr().err
    assert len(sent) == 1


class _QuestionClient:
    """Asks one question, then another; a yes for the first is refused as KAN-473 does."""

    def __init__(self, first: str = "approval") -> None:
        self.first, self.calls, self.asked = first, [], 0

    def _status(self) -> dict:
        waiting = [
            {"kind": self.first, "gate": None, "reason": "First question", "question": "q1"},
            {"kind": "asking", "gate": None, "reason": "Operon is writing its question. One moment."},
            {"kind": "approval", "gate": "trust", "reason": "Second question", "question": "q2"},
            None,
        ][self.asked]
        return {"run_id": "r1", "status": "waiting_for_user" if waiting else "succeeded", "done": waiting is None,
                "environment": "browser", "permission_mode": "ask", "step_count": 1, "in_takeover": False,
                "recent_steps": [], "waiting": waiting}

    async def start(self, payload):
        return self._status()

    async def status(self, run_id):
        if self.asked == 1:  # asked about while writing: the question is saved by the next look
            self.asked = 2
        return self._status()

    async def approve(self, run_id, plan=None, question=None):
        self.calls.append(question)
        if question == "q1":
            self.asked = 1
            raise cli.ApiRefused("POST /approve -> 409: Operon is now asking something else", 409)
        self.asked = 3
        return self._status()

    async def report(self, run_id):
        return {"status": "succeeded"}

    def format_report(self, report):
        return "report"


@pytest.mark.parametrize(("first", "auto"), [("approval", False), ("needs_you", True)])
async def test_a_refused_yes_goes_on_to_the_new_question(monkeypatch, first, auto) -> None:
    monkeypatch.setenv("OPERON_AUTO_CONFIRM", "true" if auto else "false")
    client, lines, asked = _QuestionClient(first), [], []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return "y"

    code, _ = await cli.drive(client, {}, ask=ask, out=lines.append, poll_s=0)

    assert code == 0 and client.calls == ["q1", "q2"]
    assert any("asking something else" in line for line in lines)
    assert len(asked) == (1 if auto else 2)  # never asked while the question was being written


async def test_a_run_still_writing_its_question_is_not_stopped_without_a_terminal() -> None:
    client = _QuestionClient()
    client.asked, lines = 1, []
    code, _ = await cli.drive(client, {}, ask=input, out=lines.append, interactive=False,
                              leave_paused=True, poll_s=0)
    assert code == 2 and client.calls == []  # not stopped, not answered
    assert "Waiting for you: Second question" in lines  # left paused at the saved question


async def test_a_refused_yes_for_the_same_question_is_an_error() -> None:
    class Same(_QuestionClient):
        async def approve(self, run_id, plan=None, question=None):
            raise cli.ApiRefused("POST /approve -> 409: the run started elsewhere", 409)

    with pytest.raises(cli.ApiRefused, match="started elsewhere"):
        await cli.drive(Same(), {}, ask=lambda prompt: "y", out=lambda line: None, poll_s=0)


@pytest.mark.parametrize(
    ("plan", "question", "body"),
    [
        (None, None, b""),
        (None, "q1", {"question": "q1"}),
        (["a"], None, {"plan": ["a"]}),
        (["a"], "q1", {"plan": ["a"], "question": "q1"}),
    ],
)
async def test_the_remote_approve_sends_only_what_it_has(plan, question, body) -> None:
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"start_budget_s": 0})
        sent.append(request.content)
        return httpx.Response(200, json={})

    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.MockTransport(handler))
    try:
        await client.approve("r1", plan, question)
    finally:
        await client.close()
    assert (json.loads(sent[0]) if sent[0] else sent[0]) == body


@pytest.mark.parametrize(("kind", "first_reply"), [("approval", "savings, go ahead"), ("plan", "search first")])
async def test_words_refused_for_an_old_question_go_on_to_the_new_one(kind, first_reply) -> None:
    class Words(_QuestionClient):
        async def decline(self, run_id, note, question=None):
            self.calls.append((note, question))
            if question == "q1":
                self.asked = 1
                raise cli.ApiRefused("POST /decline -> 409: Operon is now asking something else", 409)
            self.asked = 3
            return self._status()

    client, lines = Words(kind), []
    replies = iter([first_reply, "take the other one"])
    code, _ = await cli.drive(client, {}, ask=lambda _: next(replies), out=lines.append, poll_s=0)

    assert code == 0 and client.calls == [(first_reply, "q1"), ("take the other one", "q2")]
    assert any("asking something else" in line for line in lines)


@pytest.mark.parametrize(
    ("note", "question", "body"),
    [
        (None, None, {"note": None}),
        (None, "q1", {"note": None}),
        ("no", None, {"note": "no"}),
        ("no", "q1", {"note": "no", "question": "q1"}),
    ],
)
async def test_the_remote_decline_names_the_question_only_with_words(note, question, body) -> None:
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"start_budget_s": 0})
        sent.append(request.content)
        return httpx.Response(200, json={})

    client = cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.MockTransport(handler))
    try:
        await client.decline("r1", note, question)
    finally:
        await client.close()
    assert json.loads(sent[0]) == body


class _CutOffClient:
    """Records what the terminal sends for a run a restart interrupted (KAN-558)."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def status(self, run_id: str) -> dict:
        self.sent.append("status")
        return {"run_id": run_id, "waiting": _CUT_OFF}

    async def resume_interrupted(self, run_id: str) -> dict:
        self.sent.append("resume")
        return {"run_id": run_id, "waiting": None}

    async def stop(self, run_id: str) -> dict:
        self.sent.append("stop")
        return {"run_id": run_id, "waiting": None}


_CUT_OFF = {"kind": "interrupted", "gate": None, "reason": "Interrupted: Operon restarted."}


@pytest.mark.parametrize(
    ("reply", "sent"),
    [("r", "resume"), ("resume", "resume"), ("s", "stop"), ("", "status"), ("y", "status"), ("n", "status"), ("go on", "status")],
)
async def test_an_interrupted_run_is_only_resumed_when_asked_for(reply: str, sent: str) -> None:
    client = _CutOffClient()  # it has no approve or decline to call
    ask, asked = _answers(reply)
    said: list[str] = []

    await cli._answer(client, "run-1", _CUT_OFF, ask, said.append)

    assert client.sent == [sent]
    assert said == [_CUT_OFF["reason"]]
    assert "[r] resume" in asked[0] and "approve" not in asked[0]


async def test_without_a_terminal_an_interrupted_run_is_left_to_resume() -> None:
    """KAN-558: approve is refused for such a run, so the advice must be to resume it."""

    class Client(_CutOffClient):
        base_url = "http://127.0.0.1:8080"

        async def start(self, payload: dict) -> dict:
            return {"run_id": "run-1", "environment": "browser", "permission_mode": "ask", "done": False,
                    "in_takeover": False, "waiting": _CUT_OFF}

    client, said = Client(), []

    code, report = await cli.drive(client, {}, ask=lambda _: pytest.fail("asked"), out=said.append,
                                   interactive=False, leave_paused=True)

    assert (code, report, client.sent) == (2, None, [])
    assert "Left paused: resume it with `operon resume run-1 --request`, or in the Run room." in said
    assert not any("approve" in line for line in said)


def test_a_local_run_sweeps_old_screens_first(monkeypatch) -> None:
    from operon.store import cleanup

    order: list[str] = []

    async def drive(*_args, **_kwargs):
        order.append("run")
        return 0, None

    monkeypatch.setattr(cleanup, "retention_sweep", lambda _settings, **_kwargs: order.append("sweep"))
    monkeypatch.setattr(cli, "drive", drive)
    monkeypatch.setattr(cli, "LocalClient", lambda: type("Client", (), {"close": lambda self: asyncio.sleep(0)})())

    assert asyncio.run(cli._run(cli.build_parser().parse_args(["run", "x"]))) == 0
    assert order == ["sweep", "run"]


def test_a_local_run_sweep_keeps_run_folders_and_unfinished_runs(monkeypatch, tmp_path) -> None:
    for name in ("RUNS", "BROWSER_ARTIFACTS", "DESKTOP_ARTIFACTS"):
        monkeypatch.setenv(f"OPERON_{name}_ROOT", str(tmp_path / name.lower()))
    old = time.time() - 30 * 86400

    def run(status: str) -> Path:
        run_dir = tmp_path / "runs" / str(uuid4())
        (run_dir / "step_1").mkdir(parents=True)
        (run_dir / "files").mkdir()
        (run_dir / "files" / "mine.txt").write_text("x")
        (run_dir / "step_1" / "private_screen").write_text("")
        (run_dir / "step_1" / "after.png").write_text("x")
        (run_dir / "state.json").write_text(json.dumps({"status": status}))
        os.utime(run_dir / "state.json", (old, old))
        return run_dir

    ended, paused, unowned = run("succeeded"), run("waiting_for_user"), run("running")

    async def drive(*_args, **_kwargs):
        return 0, None

    monkeypatch.setattr(cli, "drive", drive)
    monkeypatch.setattr(cli, "LocalClient", lambda: type("Client", (), {"close": lambda self: asyncio.sleep(0)})())

    assert asyncio.run(cli._run(cli.build_parser().parse_args(["run", "x"]))) == 0

    assert all((folder / "state.json").exists() and (folder / "files" / "mine.txt").exists() for folder in (ended, paused, unowned))
    assert not (ended / "step_1" / "after.png").exists()
    assert (paused / "step_1" / "after.png").exists() and (unowned / "step_1" / "after.png").exists()


async def test_the_live_step_line_shows_a_stops_answer_without_marks() -> None:
    """KAN-622: the marks come off before the cut; every other step's line is the step's own."""
    long = "**" + "word " * 20 + "end**"  # its closing marks are past the 80 characters
    steps = [
        {"step": 1, "action": 'type "**x**"', "action_type": "type", "text": "**x**", "ok": True},
        {"step": 2, "action": 'stop "The **title**"', "action_type": "stop", "text": "The **title**", "ok": True},
        {"step": 3, "action": f'stop "{long[:80]}"', "action_type": "stop", "text": long, "ok": True},
        {"step": 4, "action": "stop", "action_type": "stop", "text": None, "ok": False},
    ]

    class Client(_FakeClient):
        async def start(self, payload):
            status = await super().start(payload)
            return {**status, "recent_steps": steps, "done": True, "waiting": None}

    lines: list[str] = []
    await cli.drive(Client(), {"intent": "x"}, ask=lambda _: "n", out=lines.append, interactive=False, poll_s=0.01)
    assert [line for line in lines if line.startswith("  ")] == [
        '    1. type "**x**"',
        '    2. stop "The title"',
        f'    3. stop "{("word " * 20)[:80]}"',
        "    4. stop  (failed)",
    ]


BAD = "x\x1b[2J\u202e\r\ny"
JOINED = "\U0001f469\u200d\U0001f4bb \u0645\u06cc\u200c\u062e"


async def test_the_live_lines_of_a_run_hold_nothing_hidden() -> None:
    """KAN-635: the step line, the stop text, a pause and a plan step are model or page text."""
    waiting = {"kind": "plan", "gate": None, "reason": BAD}
    steps = [{"step": 1, "ok": True, "action": f"click '{BAD}' {JOINED}", "action_type": "click"},
             {"step": 2, "ok": True, "action": "stop", "action_type": "stop", "text": BAD}]

    class Client(_FakeClient):
        async def start(self, payload):
            return {"run_id": "r1", "environment": "browser", "permission_mode": "ask", "recent_steps": steps,
                    "done": False, "in_takeover": False, "waiting": waiting, "plan": {"steps": [{"text": BAD}]}}

        async def approve(self, run_id, plan=None, question=None):
            sent.append(plan)
            return await super().approve(run_id, plan, question)

    replies, lines, prompts, sent = iter(["e", "", ""]), [], [], []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return next(replies)

    await cli.drive(Client(), {"intent": "x"}, ask=ask, out=lines.append, poll_s=0.01)

    printed = "".join(lines + prompts)
    assert not {"\x1b", "\u202e", "\r"} & set(printed) and "\\x1b[2J\\u202e" in printed
    assert sent == [[BAD]]  # kept as it was written, not as it was shown
    step_lines = [line for line in lines if line.startswith(("    1.", "    2."))]
    assert len(step_lines) == 2 and not any("\n" in line for line in step_lines) and JOINED in step_lines[0]


def test_the_list_of_interrupted_runs_holds_nothing_hidden(monkeypatch, capsys) -> None:
    class Client:
        async def interrupted(self):
            return [{"run_id": "r1", "environment": "browser", "step_count": 1, "intent": f"{BAD} {JOINED}"}]

        async def close(self):
            pass

    monkeypatch.setattr(cli, "_checkpoint_client", lambda *a, **k: Client())

    assert cli.main(["runs", "--interrupted", "--request"]) == 0
    out = capsys.readouterr().out
    assert not {"\x1b", "\u202e", "\r"} & set(out) and f"x\\x1b[2J\\u202e y {JOINED}" in out


def test_an_error_is_printed_with_nothing_hidden(capsys) -> None:
    cli._print_error("operon run", RuntimeError(BAD))
    assert capsys.readouterr().err == "operon run: x\\x1b[2J\\u202e\ny\n"


@pytest.mark.parametrize("command", [["run", "x", "--request"], ["runs", "--interrupted", "--request"]])
def test_a_bad_key_file_error_holds_nothing_hidden(capsys, tmp_path, command) -> None:
    path = str(tmp_path / "no\u202esuch")

    assert cli.main([*command, "--api-key-file", path]) != 0
    err = capsys.readouterr().err
    assert "\u202e" not in err and "no\\u202esuch" in err


_GAVE_UP = {"kind": "gave_up", "gate": None, "reason": "a robot check", "question": "q1"}
_OK_WAIT = {"kind": "approval", "gate": "risky", "reason": "Approval needed", "question": "q2"}


def _view(waiting=None, *, done=False) -> dict:
    return {"run_id": "r1", "environment": "browser", "permission_mode": "risky", "recent_steps": [], "done": done,
            "in_takeover": False, "waiting": waiting}


class _WaitingClient(_FakeClient):
    """Gave up and waits; each later ``status`` is the next of ``then``, a function of the test."""

    def __init__(self, *then) -> None:
        super().__init__()
        self.then, self.declined = list(then), []

    async def start(self, payload):
        return _view(_GAVE_UP)

    async def status(self, run_id):
        return await self.then.pop(0)()

    async def decline(self, run_id, note, question=None):
        self.declined.append(note)
        return _view(done=True)

    async def report(self, run_id):
        return {"status": "failed"}


def _says(view: dict):
    async def status() -> dict:
        return view

    return status


async def test_a_wait_that_ends_closes_the_open_give_up_prompt() -> None:
    typed: queue.Queue[str] = queue.Queue()
    client, lines = _WaitingClient(_says(_view(_GAVE_UP)), _says(_view(done=True))), []

    code, report = await asyncio.wait_for(
        cli.drive(client, {"intent": "x"}, ask=lambda _: typed.get(), out=lines.append, poll_s=0.01), 10)

    assert (code, report) == (1, {"status": "failed"}) and lines[-1] == "report"
    assert "\nOperon no longer waits for this answer." in lines
    typed.put("")  # lets the reading thread go


@pytest.mark.parametrize(("early", "after"), [(True, 0.6), (False, 0.6), (False, 0.1)],
                         ids=["typed-too-early", "typed-after-the-question", "typed-0.1s-after-it"])
async def test_the_next_prompt_takes_over_the_read_left_open(monkeypatch, early, after) -> None:
    now = [0.0]
    monkeypatch.setattr(cli, "_clock", lambda: now[0])
    typed: queue.Queue[str] = queue.Queue()
    asked: list[str] = []
    lines: list[str] = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return typed.get()

    def out(line: str) -> None:
        lines.append(line)
        if line.startswith("[y] approve") and lines.count(line) == 1:  # the first time it is shown
            now[0] += after
            typed.put("n" if after >= 0.5 else "")
        elif line.startswith("Not used") and now[0] and after < 0.5:
            now[0] += 1
            typed.put("n")

    async def working_and_a_line_is_typed() -> dict:
        if early:
            typed.put("")  # Enter: at an approval prompt this would be a yes
            while not any(line.startswith("Not used") for line in lines):
                await asyncio.sleep(0.01)
        return _view()

    client = _WaitingClient(_says(_view()), working_and_a_line_is_typed, _says(_view(_OK_WAIT)))

    await asyncio.wait_for(cli.drive(client, {"intent": "x"}, ask=ask, out=out, poll_s=0.01), 10)

    assert client.approved == 0 and client.declined == [None]
    dropped = early or after < 0.5
    asked_again = sum(line.startswith("[y] approve") for line in lines)
    assert asked_again == (2 if not early and after < 0.5 else 1)  # shown again after a line dropped as too soon
    assert any(line.startswith("Not used") for line in lines) is dropped
    assert len(asked) == (2 if dropped else 1)  # one reader: a second read only after a line was dropped


def test_the_terminal_read_is_like_input(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("try this\n"))

    assert cli._terminal_input("Type: ") == "try this" and capsys.readouterr().out == "Type: "
    with pytest.raises(EOFError):
        cli._terminal_input("Type: ")


async def test_end_of_input_at_the_give_up_prompt_still_raises() -> None:
    def ask(prompt: str) -> str:
        raise EOFError

    with pytest.raises(EOFError):
        await cli.drive(_WaitingClient(), {"intent": "x"}, ask=ask, out=lambda _: None, poll_s=0.01)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo-terminal")
def test_operon_run_exits_by_itself_when_the_wait_ends_and_nobody_types(tmp_path) -> None:
    """A real process on a real terminal: the unanswered ``input()`` must not hold the exit."""
    import pty

    looks: list[str] = []
    report = {"status": "failed", "outcome": "Failed", "intent": "x", "summary": "Gave up.",
              "permission_mode": "risky", "run_dir": "d"}

    class Server(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                reply = {}
            elif self.path.endswith("/report"):
                reply = report
            else:
                looks.append(self.path)
                reply = _view(_GAVE_UP) if len(looks) < 2 else _view(done=True)
            self._send(reply)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self._send(_view(_GAVE_UP))

        def _send(self, reply):
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    master, slave = pty.openpty()
    src = str(Path(cli.__file__).resolve().parents[1])
    process = subprocess.Popen(
        [sys.executable, "-c", "import sys; from operon.cli import main; sys.exit(main(sys.argv[1:]))",
         "run", "x", "--request", "--api", f"http://127.0.0.1:{server.server_port}"],
        stdin=slave, stdout=slave, stderr=slave, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": src, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"},
    )
    os.close(slave)
    printed = b""
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if select.select([master], [], [], 0.1)[0]:
                try:
                    chunk = os.read(master, 4096)
                except OSError:  # Linux: the other end is closed
                    break
                if not chunk:
                    break
                printed += chunk
        assert process.wait(timeout=10) == 1, printed
    finally:
        process.kill()
        os.close(master)
        server.shutdown()
        server.server_close()
    text = printed.decode()
    assert "Type what to try / takeover / end:" in text and "Failed: x" in text and "Fatal Python error" not in text


async def test_a_line_the_reader_holds_when_the_wait_is_left_answers_no_later_prompt(monkeypatch) -> None:
    """The thread has the line, but its result is not at the loop yet when the run is seen to ask something else."""
    now = [0.0]
    monkeypatch.setattr(cli, "_clock", lambda: now[0])
    typed: queue.Queue[str] = queue.Queue()
    lines: list[str] = []

    def out(line: str) -> None:
        lines.append(line)
        if line.startswith("[y] approve"):
            now[0] += 1
            typed.put("n")

    def ask(prompt: str) -> str:
        if prompt.startswith("[y] approve"):
            out(prompt)  # as input() shows it
        return typed.get()

    async def enter_while_the_loop_is_busy() -> dict:
        typed.put("")  # at an approval prompt this would be a yes
        time.sleep(0.05)  # on purpose: the loop cannot run, the reading thread can
        return _view(_OK_WAIT)

    client = _WaitingClient(enter_while_the_loop_is_busy)
    await asyncio.wait_for(cli.drive(client, {"intent": "x"}, ask=ask, out=out, poll_s=0.01), 10)

    assert client.approved == 0 and client.declined == [None]
    assert any(line.startswith("Not used") for line in lines)


async def test_a_line_typed_before_a_prompt_never_answers_it_however_the_threads_fall(monkeypatch) -> None:
    now = [0.0]  # stands still until the early line was dropped, so the machine's speed does not matter
    monkeypatch.setattr(cli, "_clock", lambda: now[0])
    chance = random.Random(634)
    for round_number in range(300):
        typed: queue.Queue[str] = queue.Queue()
        lines: list[str] = []
        reader = cli._Reader(lambda _prompt: typed.get(), lines.append)
        reader.open("gave up: ")

        early = threading.Timer(chance.random() * 0.002, typed.put, [""])
        early.start()
        await asyncio.sleep(chance.random() * 0.002)
        if chance.random() < 0.5:
            time.sleep(chance.random() * 0.002)  # the loop is busy
        reader.leave()
        read = reader.open("approve? ")  # at once: the early line may not be read yet
        early.join()
        while not any(line.startswith("Not used") for line in lines):
            await asyncio.sleep(0.0005)
        now[0] += 1
        typed.put("n")

        assert await asyncio.wait_for(read, 5) == "n", round_number


def test_ctrl_c_at_a_prompt_takes_over_and_is_not_end_of_input(monkeypatch) -> None:
    """On Windows a console read is started again after Ctrl+C, on any thread (CPython 3.14, winconsoleio.c): the
    handler counts it and ``readline`` goes on to the next line. A faked console that does the same."""
    interrupts = cli._Interrupts()

    class Console(io.StringIO):
        def readline(self, *args):
            interrupts(None, None)  # Ctrl+C while the read is open
            return "n\n"

    monkeypatch.setattr(sys, "stdin", Console())
    client = _WaitingClient(_says(_view()))
    client.took_over = 0

    async def take_over(run_id):
        client.took_over += 1
        return _view(done=True)

    client.take_over = take_over

    async def declined_then_running(run_id, note, question=None):
        return _view()

    client.decline = declined_then_running
    client.start = lambda payload: _says(_view(_OK_WAIT))()

    asyncio.run(cli.drive(client, {"intent": "x"}, ask=cli._terminal_input, out=lambda _: None,
                          interrupts=interrupts, poll_s=0.01))

    assert client.took_over == 1


@pytest.mark.parametrize("resume_run_id", [None, "r1"])
async def test_the_note_that_a_limit_may_not_stop_the_task_is_printed(resume_run_id: str | None) -> None:
    """KAN-624."""
    view = _view(done=True) | {"step_count": 0, "limit_note": "No price, so the limit may not stop this task."}
    client, lines = _WaitingClient(), []
    client.start = lambda payload: _says(view)()
    client.resume_interrupted = lambda run_id: _says(view)()

    await cli.drive(client, {"intent": "x"}, ask=lambda _: "", out=lines.append, resume_run_id=resume_run_id)

    assert lines[1] == view["limit_note"]
