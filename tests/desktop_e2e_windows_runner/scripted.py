"""Scripted model and loop wiring for the Windows runner end-to-end tests (KAN-285).

The real agent loop (thin harness) with a scripted stand-in for the model, so a run costs nothing.
Not a test module: ``test_windows_runner.py`` imports it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from operon.agent.backends.desktop_computer_use import (
    DESKTOP_ENVIRONMENT,
    DesktopComputerUseBackend,
    launch_app_function,
)
from operon.agent.perception.capture import ScreenCaptureService
from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
from operon.core.contracts.perception import Environment
from operon.core.paths import prompts_dir
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.store.background_writer import bg_writer
from operon.store.memory import FileBackedMemoryStore
from operon.store.run_store import FileBackedRunStore

MAX_STEPS = 14


def call(name: str, **args: Any) -> dict:
    return {"function_call": {"name": name, "args": args}}


def say(text: str) -> dict:
    return {"text": text}


class ScriptedClient:
    """Stands in for the Gemini computer-use HTTP client: replies with the next scripted
    turn (a function call, or text, which is how the model says it is done)."""

    environment = DESKTOP_ENVIRONMENT

    def __init__(self, script: list[dict]) -> None:
        self.function_declarations = [launch_app_function()]
        self._script = list(script)
        self.turns = 0

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.turns += 1
        reply = self._script.pop(0) if self._script else say("The task is complete.")
        if callable(reply):
            # KAN-285: a reply worked out when its turn is served (e.g. from where a window really is).
            reply = reply()
        return self._payload(reply)

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict:
        return await self.generate_turn(contents=[{"role": "user", "parts": [{"text": prompt}]}])

    def build_function_response_content(self, *, function_name, screenshot_path, current_url, error=None) -> dict:
        response = {"error": error} if error else {}
        return {
            "role": "user",
            "parts": [
                {"function_response": {"name": function_name, "response": response}},
                {"inline_data": {"mime_type": "image/png", "data": ""}},
            ],
        }

    @staticmethod
    def _payload(reply: dict) -> dict:
        perception = {"summary": "scripted", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5}
        if "text" in reply:
            text = reply["text"]
            return {
                "perception": perception,
                "action": {"action_type": "wait", "wait_ms": 1000},
                "rationale": text,
                "confidence": 0.4,
                "active_subgoal": "finish",
                "model_content": {"parts": [{"text": text}]},
            }
        fc = reply["function_call"]
        return {
            "perception": perception,
            "function_call": fc,
            "function_calls": [fc],
            "rationale": fc["name"],
            "confidence": 0.7,
            "active_subgoal": fc["name"],
            "model_content": {"parts": [{"function_call": fc}]},
        }


async def run_script(provider, tmp_path: Path, intent: str, script: list[dict]):
    """Run ``intent`` through the real thin-harness loop on the provider's desktop."""
    executor = provider.build_executor()
    client = ScriptedClient(script)
    backend = DesktopComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "desktop_computer_use_prompt.txt",
    )
    run_store = FileBackedRunStore(tmp_path / "runs")
    memory_store = FileBackedMemoryStore(tmp_path / "memory")
    from operon.agent.loop import AgentLoop

    loop = AgentLoop(
        capture_service=ScreenCaptureService(executor=executor, root_dir=run_store.root_dir),
        perception_service=backend,
        run_store=run_store,
        policy_service=ThinPolicy(backend),
        executor=executor,
        verifier_service=OwnDoneVerifier(),
        recovery_manager=ThinRecovery(),
        memory_store=memory_store,
        environment=Environment.DESKTOP,
    )
    try:
        run = await loop.start_run(RunTaskRequest(intent=intent, max_steps=MAX_STEPS))
        status, steps = run.status, 0
        while steps < MAX_STEPS and status not in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}:
            response = await loop.step_run(StepRequest(run_id=run.run_id))
            status, steps = response.status, response.step_count
        await bg_writer.flush()
        return status, steps, client
    finally:
        await executor.aclose()
