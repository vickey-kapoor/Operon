"""KAN-555: a phone notice when a task finishes, fails or needs the person, to a local fake ntfy server."""

from __future__ import annotations

import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals import harness
from evals.replay import loop_environment
from evals.scenarios import cu_click_then_done
from operon.agent import hitl
from operon.agent.policy.thin import OwnDoneVerifier, ThinRecovery
from operon.api.runtime.events import mark_run_failed
from operon.api.runtime.loops import close_built_runtime
from operon.core import secret_text, vault
from operon.core.runtime import current_runtime
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.policy import ActionType, AgentAction
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, build_loop

DONE = AgentAction(action_type=ActionType.STOP, text="all done")
VAULT_VALUE = "hunter2-vault-value-XYZ"
TOPIC = "/operon-topic-9f8e7d6c5b4a"


class _Ntfy(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
        self.server.received.append((self.path, self.headers["Title"], body))
        self.send_response(self.server.status)
        self.end_headers()

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def ntfy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Ntfy)
    server.received = []
    server.status = 200
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPERON_PHONE_NOTIFY_URL", f"http://127.0.0.1:{server.server_port}{TOPIC}")
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    yield server
    server.shutdown()
    server.server_close()


def _loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, actions):
    loop, _ = build_loop(monkeypatch, tmp_path / "runs", actions)
    loop.verifier_service = OwnDoneVerifier()
    loop.recovery_manager = ThinRecovery()
    return loop


async def _start(loop, intent: str = "Save the form", **kwargs) -> str:
    started = await loop.start_run(RunTaskRequest(intent=intent, **kwargs))
    return started.run_id


async def _sent(server) -> list[tuple[str, str, str]]:
    await hitl.wait_for_phone_notices()
    return server.received


async def test_a_finished_run_sends_one_notice(ntfy, monkeypatch, tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO)
    loop = _loop(monkeypatch, tmp_path, [DONE])
    run_id = await _start(loop)
    assert (await loop.step_run(StepRequest(run_id=run_id))).status is RunStatus.SUCCEEDED
    await loop.run_store.set_status(run_id, RunStatus.SUCCEEDED)  # already ended: no second notice

    assert await _sent(ntfy) == [(TOPIC, "Operon finished", "Save the form")]
    assert "phone notice delivered to 127.0.0.1" in caplog.text
    assert TOPIC not in caplog.text  # the address is the secret


@pytest.mark.parametrize("path", ["max_steps", "crash"])
async def test_a_failed_run_sends_one_notice(ntfy, monkeypatch, tmp_path, path: str) -> None:
    loop = _loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop)
    if path == "max_steps":
        await loop.fail_for_max_steps(await loop.run_store.get_run(run_id))
    else:
        await mark_run_failed(loop, run_id, RuntimeError("boom"))
    await mark_run_failed(loop, run_id, RuntimeError("boom again"))

    assert await _sent(ntfy) == [(TOPIC, "Operon couldn't finish", "Save the form")]


async def test_a_pause_sends_one_needs_you_notice(ntfy, monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path, [PURCHASE])
    run_id = await _start(loop, "Order the thing")
    assert (await loop.step_run(StepRequest(run_id=run_id))).status is RunStatus.WAITING_FOR_USER

    [(_, title, body)] = await _sent(ntfy)
    assert title == "Operon needs you"
    task, message = body.split("\n", 1)
    assert task == "Order the thing" and message


async def test_a_cancelled_run_sends_nothing(ntfy, monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path, [DONE])
    run_id = await _start(loop)
    await loop.run_store.set_status(run_id, RunStatus.CANCELLED)

    assert await _sent(ntfy) == []


async def test_nothing_is_sent_when_the_setting_is_empty(ntfy, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_PHONE_NOTIFY_URL", "")
    loop = _loop(monkeypatch, tmp_path, [DONE])
    await loop.step_run(StepRequest(run_id=await _start(loop)))

    assert await _sent(ntfy) == []


async def test_stored_secrets_are_masked_before_the_cut(ntfy) -> None:
    vault.set_secret("bank", VAULT_VALUE)
    hitl.send_phone_notice("Operon needs you", "t" * 110 + " " + VAULT_VALUE, "m" * 290 + " " + VAULT_VALUE)

    [(_, _, body)] = await _sent(ntfy)
    assert VAULT_VALUE[:4] not in body
    task, message = body.split("\n", 1)
    assert len(task) <= 120 and len(message) <= 300


async def test_an_unreadable_secret_withholds_the_text(ntfy) -> None:
    folder = vault.vault_dir()
    folder.mkdir(parents=True)
    (folder / "broken.secret").write_bytes(b"\xff\xfe\x80")
    hitl.send_phone_notice("Operon needs you", "visible-task", "visible-message")

    assert await _sent(ntfy) == [(TOPIC, "Operon needs you", hitl.WITHHELD_TEXT)]


async def test_a_refused_notice_is_logged_and_does_not_break_the_run(ntfy, monkeypatch, tmp_path, caplog) -> None:
    ntfy.status = 500
    loop = _loop(monkeypatch, tmp_path, [DONE])
    run_id = await _start(loop)
    assert (await loop.step_run(StepRequest(run_id=run_id))).status is RunStatus.SUCCEEDED

    await _sent(ntfy)
    assert "phone notice returned 500 from 127.0.0.1" in caplog.text
    assert TOPIC not in caplog.text


async def test_shutdown_waits_for_a_notice_being_sent(ntfy) -> None:
    """``operon run`` closes the built runtime just before its event loop ends (KAN-555)."""
    hitl.send_phone_notice("Operon finished", "Save the form")
    await close_built_runtime()

    assert [title for _, title, _ in ntfy.received] == ["Operon finished"]


async def test_the_webhook_address_is_not_logged(ntfy, monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("HITL_WEBHOOK_URL", f"http://127.0.0.1:{ntfy.server_port}/hook-token-1a2b3c")
    await hitl.post_hitl_webhook(run_id="r", intent="i", page_hint="p", message="m", url=None)

    assert [path for path, _, _ in ntfy.received] == ["/hook-token-1a2b3c"]
    assert "HITL webhook delivered to 127.0.0.1" in caplog.text
    assert "hook-token-1a2b3c" not in caplog.text


async def test_shutdown_waits_for_a_notice_started_while_closing(ntfy) -> None:
    async def aclose() -> None:
        hitl.send_phone_notice("Operon couldn't finish", "Save the form")

    current_runtime().browser_loop = SimpleNamespace(executor=SimpleNamespace(aclose=aclose))
    await close_built_runtime()

    assert [title for _, title, _ in ntfy.received] == ["Operon couldn't finish"]


async def test_a_replayed_run_sends_no_notice(ntfy) -> None:
    with loop_environment(real_time=True):
        hitl.send_phone_notice("Operon finished", "Save the form")
        assert not current_runtime().notice_tasks


async def test_a_scripted_scenario_sends_no_notice(ntfy) -> None:
    result = await harness.run_scenario(cu_click_then_done())

    assert result.status == RunStatus.SUCCEEDED.value
    assert await _sent(ntfy) == []
