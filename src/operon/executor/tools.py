"""``ToolExecutor``: the environment's executor plus Operon's tools (RFC 0002).

Tool actions run here; every other action goes to the wrapped executor unchanged, so
the browser and desktop executors know nothing about tools. Anything else the loop asks
of the executor (capture, run setup, the batch child check) reaches the wrapped one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from operon.agent import structure
from operon.agent.structure.registry import backend_of
from operon.agent.structure.runner import ControlRef, StructureRunner, control_action
from operon.agent.tools import summary
from operon.agent.tools.runner import ToolRunner
from operon.models.common import FailureCategory, LoopStage
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction


def _has_tool(action: AgentAction) -> bool:
    if action.action_type is ActionType.TOOL:
        return True
    return action.action_type is ActionType.BATCH and any(_has_tool(child) for child in action.actions or [])


class ToolExecutor:
    def __init__(
        self, inner: Any, tools: tuple[str, ...], structure_tools: bool = False, runner: Any = None
    ) -> None:
        # Set through __dict__: __setattr__ below forwards everything else to ``inner``.
        self.__dict__["inner"] = inner
        self.__dict__["runner"] = runner if runner is not None else ToolRunner(tools)
        # KAN-270: read_controls / act_on_controls, only when OPERON_STRUCTURE is on. The
        # backend is looked up on the wrapped executor at each call.
        self.__dict__["structure_runner"] = (
            StructureRunner(lambda: backend_of(self.__dict__["inner"])) if structure_tools else None
        )
        self.__dict__["_child_check"] = None
        self.__dict__["_run_id"] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["inner"], name)

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(getattr(type(self), name, None), property):
            object.__setattr__(self, name, value)
        else:
            setattr(self.inner, name, value)

    @property
    def batch_child_check(self):
        return self.__dict__["_child_check"]

    @batch_child_check.setter
    def batch_child_check(self, check) -> None:
        # Kept here for a batch holding tools (run below), and passed on for a batch
        # the wrapped executor runs. Not every executor has one.
        self.__dict__["_child_check"] = check
        if hasattr(self.inner, "batch_child_check"):
            self.inner.batch_child_check = check

    def set_current_run_id(self, run_id: str) -> None:
        """Remember which run is stepping (tools started now belong to it) and tell the wrapped executor."""
        self.__dict__["_run_id"] = run_id
        inner_set = getattr(self.inner, "set_current_run_id", None)
        if inner_set is not None:
            inner_set(run_id)

    async def aclose_run(self, run_id: str) -> int:
        """The run ended or was stopped: kill its shell commands, then let the wrapped executor clean up."""
        await self.runner.kill_running(run_id)
        if self.__dict__["structure_runner"] is not None:
            self.__dict__["structure_runner"].forget(run_id)
        inner_close = getattr(self.inner, "aclose_run", None)
        if inner_close is None:
            return 0
        return int(await inner_close(run_id) or 0)

    async def execute(self, action: AgentAction) -> ExecutedAction:
        if action.action_type is ActionType.TOOL:
            return await self._run_tool(action)
        if action.action_type is ActionType.BATCH and _has_tool(action):
            return await self._run_batch(action)
        return await self.inner.execute(action)

    def structure_control_actions(self, action: AgentAction, run_id: str) -> list[AgentAction]:
        """The controls an ``act_on_controls`` call names, as one synthetic action each, from the
        model's last view for ``run_id`` (nothing is read). The loop's gates judge these before the
        call runs. The run is passed in, not read from the shared ``_run_id`` (KAN-266)."""
        runner = self.__dict__["structure_runner"]
        if runner is None or action.action_type is not ActionType.TOOL or action.tool != structure.ACT_ON_CONTROLS:
            return []
        return [control_action(ref) for ref in runner.referenced(run_id, action.tool_args)]

    async def _control_gate(self, ref: ControlRef) -> str | None:
        """Ask the loop's check about one control just before it is acted on."""
        check = self.__dict__["_child_check"]
        if check is None:
            return "no gate available to check this control"  # fail closed: no check, no action
        return await check(control_action(ref))

    async def _run_tool(self, action: AgentAction) -> ExecutedAction:
        runner = self.__dict__["structure_runner"]
        if runner is not None and action.tool in structure.STRUCTURE_TOOL_NAMES:
            backend = backend_of(self.inner)
            if hasattr(backend, "last_artifact_path"):
                backend.last_artifact_path = None  # type: ignore[union-attr]
            result = await runner.run(
                action.tool or "", action.tool_args, run_id=self.__dict__["_run_id"], gate=self._control_gate
            )
            name = structure.summary(action.tool or "tool", action.tool_args or {})
            shot = getattr(backend, "last_artifact_path", None)
            artifact_path = shot if shot and Path(shot).is_file() else None
        else:
            result = await self.runner.run(action.tool or "", action.tool_args, run_id=self.__dict__["_run_id"])
            artifact_path = None
            name = summary(action.tool or "tool", action.tool_args or {})
        detail = f"{name}: " + ("ran" if result.ok else result.output)
        if result.ok:
            return ExecutedAction(
                action=action, success=True, detail=detail[:500], artifact_path=artifact_path, tool_outputs=[result]
            )
        return ExecutedAction(
            action=action,
            success=False,
            detail=detail[:500],
            artifact_path=artifact_path,
            failure_category=FailureCategory.EXECUTION_ERROR,
            failure_stage=LoopStage.EXECUTE,
            tool_outputs=[result],
        )

    async def _run_batch(self, action: AgentAction) -> ExecutedAction:
        """A turn's calls in order, tools here and the rest through the wrapped
        executor, stopping at the first failure (as the GUI batch does)."""
        outputs: list[ToolOutput] = []
        done: list[str] = []
        artifact_path: str | None = None
        check = self.__dict__["_child_check"]
        for index, child in enumerate(action.actions or []):
            if index > 0 and check is not None:
                blocked = await check(child)
                if blocked is not None:
                    return self._batch_failed(
                        action, index, f"Batch stopped before {child.action_type.value}: {blocked}", outputs, artifact_path
                    )
            result = await self.execute(child)
            outputs.extend(result.tool_outputs or [])
            artifact_path = result.artifact_path or artifact_path
            done.append(f"{child.action_type.value}:{'ok' if result.success else 'failed'}")
            if not result.success:
                return self._batch_failed(
                    action, index, (
                        f"Batch failed on {child.action_type.value}: {result.detail}"
                        + (
                            f"; inner batch failed at {result.batch_failed_index}"
                            if child.action_type.value == "batch" and result.batch_failed_index is not None
                            else ""
                        )
                    ), outputs, artifact_path,
                    result,
                )
        return ExecutedAction(
            action=action,
            success=True,
            detail=f"Executed batch: {', '.join(done)}",
            artifact_path=artifact_path,
            tool_outputs=outputs or None,
        )

    @staticmethod
    def _batch_failed(
        action: AgentAction,
        index: int,
        detail: str,
        outputs: list[ToolOutput],
        artifact_path: str | None,
        result: ExecutedAction | None = None,
    ) -> ExecutedAction:
        return ExecutedAction(
            action=action,
            success=False,
            detail=detail,
            artifact_path=artifact_path,
            failure_category=(result.failure_category if result else None) or FailureCategory.EXECUTION_ERROR,
            failure_stage=(result.failure_stage if result else None) or LoopStage.EXECUTE,
            batch_failed_index=index,
            tool_outputs=outputs or None,
        )
