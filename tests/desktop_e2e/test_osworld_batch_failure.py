"""A batch that fails part-way on an OSWorld machine says which action failed (KAN-291).

What went wrong in a real run (Nov 25, run 45c9e8a3): Claude sent a batch of calls, one failed, and the
OSWorld executor reported the failure without ``batch_failed_index``. The Claude adapter then answered the
first runnable call with the error and every other call "Not executed", even the ones that had already run,
so Claude repeated them (typing the same text twice).

This test uses the free Linux desktop container. A small Tk window with one Entry is started; every key
release writes the Entry's text to a file. The real ``OSWorldExecutor`` (HTTP swapped for ``docker exec``)
runs a batch: TYPE "abc" into the entry, a LAUNCH_APP of a name that is not in the catalog (it fails),
then TYPE "xyz". The failure must carry ``batch_failed_index == 1`` and the entry must hold only "abc".
The failed result is then fed to the real Claude adapter (scripted model): call 0 is answered OK, call 2
"Not executed".

Opt in: ``pytest tests/desktop_e2e -m desktop_container -o addopts=""``. Needs Docker.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time

import pytest
from PIL import Image

from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.core.paths import prompts_dir
from operon.environments.osworld import OSWorldExecutor
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState

from .helpers import WHEN_SHOWN_SOURCE, sh
from .test_dialog_ok_capture import DockerExecTransport, docker_exec

pytestmark = pytest.mark.desktop_container

READY_FILE = "/tmp/kan291_ready.json"
TYPED_FILE = "/tmp/kan291_typed.txt"
APP_PATTERN = "python3 /tmp/kan291_ap[p].py"  # the [p] keeps pkill from matching itself

APP_SOURCE = WHEN_SHOWN_SOURCE + '''\
import json
import os
import tkinter as tk

root = tk.Tk()
root.title("Operon KAN-291")
root.geometry("600x80+200+150")
root.attributes("-topmost", True)
entry = tk.Entry(root, font=("DejaVu Sans", 20))
entry.pack(fill="both", expand=True)


def write_typed(_event=None):
    with open("/tmp/kan291_typed.txt", "w", encoding="utf-8") as handle:
        handle.write(entry.get())


entry.bind("<KeyRelease>", write_typed)


def ready():
    root.update_idletasks()
    data = {"entry": [entry.winfo_rootx() + entry.winfo_width() // 2,
                      entry.winfo_rooty() + entry.winfo_height() // 2]}
    with open("/tmp/kan291_ready.json.tmp", "w") as handle:
        json.dump(data, handle)
    os.replace("/tmp/kan291_ready.json.tmp", "/tmp/kan291_ready.json")


root.update()
when_shown(root, ready, focus=entry)
root.mainloop()
'''


def _stop(container: str) -> None:
    docker_exec(container, ["pkill", "-f", APP_PATTERN], timeout=30)
    docker_exec(container, ["rm", "-f", READY_FILE, TYPED_FILE], timeout=30)


@pytest.fixture
def entry_point(desktop):
    """Start the Tk window and return the centre of its Entry."""
    container = desktop.container
    _stop(container)
    try:
        time.sleep(0.5)
        written = docker_exec(container, ["sh", "-c", "cat > /tmp/kan291_app.py"], stdin=APP_SOURCE, timeout=30)
        assert written.returncode == 0, written.stderr.decode(errors="replace")
        started = subprocess.run(
            ["docker", "exec", "-d", "-e", "DISPLAY=:1", container, "python3", "/tmp/kan291_app.py"],
            capture_output=True, timeout=30, check=False,
        )
        assert started.returncode == 0, started.stderr.decode(errors="replace")
        deadline = time.monotonic() + 15
        raw = b""
        while time.monotonic() < deadline:
            proc = docker_exec(container, ["cat", READY_FILE], timeout=30)
            if proc.returncode == 0 and proc.stdout.strip():
                raw = proc.stdout
                break
            time.sleep(0.3)
        assert raw, "the Tk window never wrote its ready file (is tkinter available in the image?)"
        x, y = json.loads(raw)["entry"]
        yield int(x), int(y)
    finally:
        _stop(container)


class _Client:
    """Scripted model: one reply of three calls, then a screenshot request."""

    def __init__(self) -> None:
        self.requests: list[list[dict]] = []
        usage = {"input_tokens": 1, "output_tokens": 1}

        def call(call_id: str, name: str, **tool_input) -> dict:
            return {"type": "tool_use", "id": call_id, "name": name, "toolset_name": "computer", "input": tool_input}

        self._replies = [
            {"content": [call("t1", "type", text="abc"), call("t2", "key", text="Tab"),
                         call("t3", "type", text="xyz")], "stop_reason": "tool_use", "usage": usage},
            {"content": [call("t4", "screenshot")], "stop_reason": "tool_use", "usage": usage},
        ]

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        self.requests.append([dict(m) for m in messages])
        return self._replies[min(len(self.requests), len(self._replies)) - 1]

    def latest_usage(self):
        return None


def test_a_failed_osworld_batch_says_where_it_stopped(desktop, entry_point, tmp_path):
    x, y = entry_point
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.TYPE, text="abc", x=x, y=y),
        AgentAction(action_type=ActionType.LAUNCH_APP, text="no such catalog application"),
        AgentAction(action_type=ActionType.TYPE, text="xyz", x=x, y=y),
    ])

    async def run_batch():
        executor = OSWorldExecutor("http://osworld.test", artifact_dir=tmp_path,
                                   transport=DockerExecTransport(desktop.container))
        try:
            return await executor.execute(batch)
        finally:
            await executor.aclose()

    result = asyncio.run(run_batch())
    assert not result.success
    assert result.batch_failed_index == 1, result.detail
    assert result.detail.startswith("Batch failed on launch_app"), result.detail

    deadline = time.monotonic() + 10
    typed = ""
    while time.monotonic() < deadline:
        proc = sh(desktop, f"cat {TYPED_FILE}")
        if proc.returncode == 0 and len(proc.stdout) >= 3:
            time.sleep(0.3)  # a wrongly typed "xyz" would still show
            typed = sh(desktop, f"cat {TYPED_FILE}").stdout
            break
        time.sleep(0.3)
    assert typed == "abc"  # "xyz" was never typed

    # The real Claude adapter turns that failure into one answer per call. The model's three calls
    # become the adapter's own batch; the machine's failure is attached to it.
    async def answer_calls():
        client = _Client()
        backend = BrowserClaudeComputerUseBackend(
            client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt")
        path = tmp_path / "frame.png"
        Image.new("RGB", (1280, 720), "white").save(path)
        frame = CaptureFrame(artifact_path=str(path), width=1280, height=720)
        state = AgentState(run_id="run-291", intent="type abc", status=RunStatus.RUNNING)
        decision = await backend.choose_action(state, await backend.perceive(frame, state))
        assert decision.action.action_type is ActionType.BATCH and len(decision.action.actions or []) == 3
        state.action_history.append(result.model_copy(update={"action": decision.action}))
        await backend.perceive(frame, state)
        return client

    client = asyncio.run(answer_calls())
    results = {r["tool_use_id"]: r for r in client.requests[-1][-1]["content"] if r["type"] == "tool_result"}
    assert results["t1"]["content"] == [{"type": "text", "text": "OK"}] and not results["t1"].get("is_error")
    assert results["t2"]["is_error"]
    assert results["t3"]["is_error"] and results["t3"]["content"].startswith("Not executed")
