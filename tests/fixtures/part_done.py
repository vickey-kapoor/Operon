"""What a part-done turn says, built through the real runner, browser backend and short context (KAN-453)."""

from __future__ import annotations

import asyncio

from operon.agent.short_context import gemini_contents_for_model
from operon.agent.structure.backend import ActResult, RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.agent.structure.runner import StructureRunner
from operon.executor.browser_structure import BrowserStructureBackend
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction

_DONE = {"click": "clicked", "type": "typed", "select": "selected"}


class _Asked:
    """The executor of a browser backend whose action just raised a page dialog."""

    def _dialog_pending(self) -> bool:
        return True


class _AsksAt(FakeStructureBackend):
    """Item ``asks_at`` (from 1) is acted on and answered as the browser backend answers a page dialog."""

    def __init__(self, count: int, asks_at: int) -> None:
        super().__init__([RawControl(f"h{i}", "button", f"B{i}") for i in range(1, count + 1)])
        self.asks_at = asks_at

    async def act(self, control: RawControl, op: str, value: str | None) -> ActResult:
        if control.handle != f"h{self.asks_at}":
            return ActResult(True)
        return BrowserStructureBackend(_Asked())._after_dialog_check(_DONE[op])


def asked_controls_call(count: int, asks_at: int, op: str = "click", value: str | None = None) -> ExecutedAction:
    runner = StructureRunner(lambda: _AsksAt(count, asks_at))
    item = {"op": op} if value is None else {"op": op, "value": value}
    args = {"actions": [{"id": f"a{i}", **item} for i in range(1, count + 1)]}

    async def allow(_ref: object) -> None:
        return None

    async def go() -> ToolOutput:
        await runner.run("read_controls", {}, "r")
        return await runner.run("act_on_controls", args, "r", allow)

    out = asyncio.run(go())
    action = AgentAction(action_type=ActionType.TOOL, tool="act_on_controls", tool_args=args)
    return ExecutedAction(action=action, success=out.ok, detail=out.output[:500], tool_outputs=[out])


def record_line(error: str) -> str:
    """The line the short context keeps of a Gemini turn answered with ``error``, once it is condensed."""
    call = {"functionCall": {"name": "click_at", "args": {"x": 1}}}
    answer = {"function_response": {"name": "click_at", "response": {"error": error}}}
    contents = [
        {"role": "user", "parts": [{"text": "task"}]},
        {"role": "model", "parts": [call]},
        {"role": "user", "parts": [answer]},
        *[{"role": "model", "parts": []}] * 5,
    ]
    text = gemini_contents_for_model(contents, [])[0]["parts"][-1]["text"]
    return text.split("Earlier turns:\n")[1].splitlines()[0]
