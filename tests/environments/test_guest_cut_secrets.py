"""KAN-464: a guest machine holds no stored secrets, so Operon masks and cuts its long texts on the host."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from operon.agent.structure.backend import RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.agent.tools.runner import STREAM_LIMIT, TEXT_LIMIT, ToolError, ToolRunner
from operon.core import secret_text, vault
from operon.environments.guest import create_guest_app
from operon.environments.remote import RemoteDesktopExecutor
from operon.executor.tools import ToolExecutor
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction

VALUE = "Zq7" + "Xk9pw" + "Lm2vB4"
FRAGMENT = VALUE[:4]


class _GuestDesktop:
    batch_child_check = None

    def __init__(self, backend=None) -> None:
        self.structure_backend = backend


@pytest.fixture(autouse=True)
def _host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    vault.set_secret("pw", VALUE)


def _guest_app(tool: str, backend=None, requests: list[bytes] | None = None):
    """The real guest app, whose secret reads find nothing (it has no vault)."""
    app = create_guest_app(ToolExecutor(_GuestDesktop(backend), (tool,), structure_tools=True), "t0ken")
    host_masker = secret_text._MASKER

    class Empty(secret_text.Masker):
        def needles(self, stored=None, *, strict=True):
            return secret_text.Needles()

    async def without_vault(scope, receive, send):
        async def seen():
            message = await receive()
            if requests is not None:
                requests.append(message.get("body", b""))
            return message

        secret_text._MASKER = Empty()
        try:
            await app(scope, seen, send)
        finally:
            secret_text._MASKER = host_masker

    return without_vault


def _execute(tmp_path: Path, app, tool: str, args: dict, known: tuple[str, ...] = ()) -> ExecutedAction:
    """One tool call through ``app``, as the host runs it."""
    transport = app if isinstance(app, httpx.AsyncBaseTransport) else httpx.ASGITransport(app=app)
    remote = RemoteDesktopExecutor("http://guest", "t0ken", artifact_dir=tmp_path / "host", transport=transport)
    if known:
        remote._secrets_used[""] = set(known)
    action = AgentAction(action_type=ActionType.TOOL, tool=tool, tool_args=args)
    result = asyncio.run(remote.execute(action))
    assert "[cut-" not in result.model_dump_json().replace("[cut-feed-", "")  # no marker is left
    return result


def _output(tmp_path: Path, tool: str, known: tuple[str, ...] = (), backend=None, **args) -> str:
    return _execute(tmp_path, _guest_app(tool, backend), tool, args, known).tool_outputs[0].output


def _across(limit: int, tail: int = 500) -> str:
    """A text whose stored secret starts 6 characters before ``limit``."""
    return "a" * (limit - 6) + VALUE + "b" * tail


def _file(tmp_path: Path, text: str) -> str:
    path = tmp_path / "notes.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_a_file_cut_on_a_guest_leaves_no_secret_fragment(tmp_path) -> None:
    text = _across(TEXT_LIMIT)

    output = _output(tmp_path, "read_file", path=_file(tmp_path, text))

    assert output.startswith("a" * 100) and output.endswith(f"\n[cut: {len(text) - TEXT_LIMIT} more characters]")
    assert FRAGMENT not in output


def test_a_folder_listing_cut_on_a_guest_leaves_no_secret_fragment(tmp_path) -> None:
    folder = tmp_path / "many"
    folder.mkdir()
    for i in range(194):  # each line is 103 characters with its newline
        (folder / f"a{i:03d}{'x' * 96}").touch()
    (folder / f"z{'x' * 11}{VALUE}").touch()  # the value starts at TEXT_LIMIT - 6
    (folder / "zz").touch()

    output = _output(tmp_path, "list_dir", path=str(folder))

    assert "[cut:" in output and FRAGMENT not in output


@pytest.mark.skipif(sys.platform == "win32", reason="needs bash")
@pytest.mark.parametrize("redirect", ["", " >&2"], ids=["stdout", "stderr"])
def test_shell_output_cut_on_a_guest_leaves_no_secret_fragment(tmp_path, redirect) -> None:
    path = _file(tmp_path, _across(STREAM_LIMIT))

    output = _output(tmp_path, "run_shell", command=f"cat '{path}'{redirect}")

    assert "[cut:" in output and FRAGMENT not in output


def test_a_web_page_cut_on_a_guest_leaves_no_secret_fragment(tmp_path, monkeypatch) -> None:
    real = httpx.AsyncClient
    handler = httpx.MockTransport(lambda request: httpx.Response(200, text=_across(TEXT_LIMIT)))

    def client(**kwargs):  # the tool's client only: the host's own client passes a transport
        return real(**kwargs) if "transport" in kwargs else real(transport=handler, **kwargs)

    async def resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr("operon.agent.tools.runner.httpx.AsyncClient", client)
    monkeypatch.setattr("operon.agent.tools.runner._resolve", resolve)

    output = _output(tmp_path, "http_get", url="https://example.com/a")

    assert "[cut:" in output and FRAGMENT not in output


def test_a_failed_calls_detail_cut_on_a_guest_leaves_no_secret_fragment(tmp_path, monkeypatch) -> None:
    async def fail(self, args, run_id=None):
        raise ToolError("e" * 460 + VALUE + "f" * 500)

    monkeypatch.setattr(ToolRunner, "_read_file", fail)

    result = _execute(tmp_path, _guest_app("read_file"), "read_file", {"path": "x"})

    assert not result.success and len(result.detail) <= 500 and "eeee" in result.detail
    assert FRAGMENT not in result.detail


def test_controls_cut_on_a_guest_leave_no_secret_fragment(tmp_path) -> None:
    across = "n" * 74 + VALUE  # the value starts just before the 80 characters shown
    long_value = "v" * 30_000 + VALUE
    padded = "w" * 19_994 + VALUE + "w" * 100  # across the end of what the guest sends
    backend = FakeStructureBackend([
        RawControl("h1", "button", across),
        RawControl("h2", "textbox", "Note", value=across),
        RawControl("h3", "textbox", "Long", value=long_value),
        RawControl("h4", "textbox", "Edge", value=padded),
    ])

    output = _output(tmp_path, "read_controls", backend=backend)

    assert 'a1 button "nnnn' in output and 'value="vvvv' in output and 'value="wwww' in output
    assert FRAGMENT not in output


def test_a_failed_control_read_is_cut_on_the_host_at_every_level(tmp_path) -> None:
    class Broken(FakeStructureBackend):
        async def read(self):
            raise RuntimeError("e" * 260 + VALUE + "f" * 500)  # cut at 300, then inside the detail at 500

    result = _execute(tmp_path, _guest_app("read_controls", Broken()), "read_controls", {})

    assert "failed: RuntimeError: eeee" in result.detail
    assert FRAGMENT not in result.detail + result.tool_outputs[0].output


def test_a_secret_across_the_end_of_the_text_the_guest_sends_is_not_shown(tmp_path, monkeypatch) -> None:
    margin = 1000
    monkeypatch.setattr("operon.agent.tools.runner._MASK_MARGIN", margin)
    long_value = "Jm4" + "n" * 197
    vault.set_secret("long", long_value)
    head = long_value * 10  # masked, this is 1920 characters shorter: more than the margin
    text = head + "a" * (TEXT_LIMIT + margin - 6 - len(head)) + VALUE + "b" * 100

    output = _output(tmp_path, "read_file", path=_file(tmp_path, text))

    assert "a" * 100 in output and FRAGMENT not in output and long_value[:4] not in output


def test_a_secret_longer_than_the_margin_the_guest_sends_is_not_shown(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("operon.agent.tools.runner._MASK_MARGIN", 1000)
    long_value = "Jm4" + "".join(f"{i:04d}" for i in range(1250))  # five times the margin
    vault.set_secret("long", long_value)

    output = _output(tmp_path, "read_file", path=_file(tmp_path, "a" * (TEXT_LIMIT - 6) + long_value + "b" * 10_000))

    assert "[cut:" in output and long_value[:4] not in output


def test_a_whole_text_that_masking_the_typed_value_shortens_is_not_treated_as_partial(tmp_path) -> None:
    typed = "Jm4" + "n" * 197
    vault.set_secret("typed", typed)
    text = typed * 5 + "a" * (TEXT_LIMIT - 500)  # just over the limit, under it once masked

    output = _output(tmp_path, "read_file", known=(typed,), path=_file(tmp_path, text))

    assert output == "[secret]" * 5 + "a" * (TEXT_LIMIT - 500)


def test_the_request_to_the_guest_holds_no_secret_and_no_length_of_one(tmp_path) -> None:
    requests: list[bytes] = []
    path = _file(tmp_path, _across(TEXT_LIMIT))

    _execute(tmp_path, _guest_app("read_file", requests=requests), "read_file", {"path": path})

    body = json.loads(b"".join(requests))
    assert set(body) == {"action", "cut_token"} and len(body["cut_token"]) == 32
    assert FRAGMENT not in json.dumps(body)


def test_text_on_the_guest_that_looks_like_a_marker_is_left_alone(tmp_path) -> None:
    text = "[cut-feed-0] " + "a" * TEXT_LIMIT

    output = _output(tmp_path, "read_file", path=_file(tmp_path, text))

    assert output.startswith("[cut-feed-0] aaaa") and "[cut: 13 more characters]" in output


def test_an_older_host_sends_no_token_and_the_guest_cuts_itself(tmp_path) -> None:
    action = AgentAction(
        action_type=ActionType.TOOL, tool="read_file", tool_args={"path": _file(tmp_path, "a" * (TEXT_LIMIT + 5))}
    )

    async def post() -> dict:
        transport = httpx.ASGITransport(app=_guest_app("read_file"))
        async with httpx.AsyncClient(transport=transport, base_url="http://guest") as client:
            response = await client.post(
                "/execute", json={"action": action.model_dump(mode="json")},
                headers={"Authorization": "Bearer t0ken"},
            )
        return response.json()

    reply = asyncio.run(post())

    assert "cuts" not in reply
    assert reply["result"]["tool_outputs"][0]["output"].endswith("a\n[cut: 5 more characters]")


def _guest_that_replies(output: str, **extra) -> httpx.MockTransport:
    def reply(request: httpx.Request) -> httpx.Response:
        token = json.loads(request.content)["cut_token"]
        result = {
            "action": json.loads(request.content)["action"], "success": True, "detail": "ran",
            "tool_outputs": [{"tool": "read_file", "ok": True, "output": output.replace("TOKEN", token)}],
        }
        return httpx.Response(200, json={"result": result, "files": {}, **extra})

    return httpx.MockTransport(reply)


def test_an_older_guest_sends_no_cuts(tmp_path) -> None:
    result = _execute(tmp_path, _guest_that_replies("plain text"), "read_file", {"path": "x"})

    assert result.success and result.tool_outputs[0].output == "plain text"


@pytest.mark.parametrize(
    ("output", "cuts"),
    [
        ("x", [{"kind": "other", "text": "t", "limit": 5, "total": 1}]),
        ("x", [{"kind": "text", "text": "t"}]),
        ("x", "nonsense"),
        ("x", None),
        ("[cut-TOKEN-1]", [{"kind": "text", "text": "t", "limit": 5, "total": 1}]),
    ],
    ids=["unknown kind", "fields missing", "not a list", "null", "unknown number"],
)
def test_a_cut_the_host_cannot_read_is_an_unreadable_reply(tmp_path, output, cuts) -> None:
    result = _execute(tmp_path, _guest_that_replies(output, cuts=cuts), "read_file", {"path": "x"})

    assert not result.success and "unreadable reply" in result.detail
