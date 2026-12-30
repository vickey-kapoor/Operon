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
from operon.agent.tools import TOOL_NAMES, enabled_tools, summary
from operon.agent.tools.runner import ToolRunner
from operon.core.secret_text import (
    cut_without_fragment,
    note_step_frame,
)
from operon.core.settings import in_task_settings
from operon.executor.batch_detail import (
    batch_blocked_fields,
    batch_failure_fields,
    batch_stop_fields,
)
from operon.models.common import FailureCategory, LoopStage
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction


def _has_tool(action: AgentAction) -> bool:
    if action.action_type is ActionType.TOOL:
        return True
    return action.action_type is ActionType.BATCH and any(_has_tool(child) for child in action.actions or [])


def switched_off(action: AgentAction) -> ExecutedAction | None:
    """The refusal of a call, alone or in a batch, to a tool that the task's own settings have off (KAN-639);
    None when nothing is to be refused, always so outside them."""
    if not in_task_settings():
        return None
    if action.action_type is ActionType.BATCH:
        for child in action.actions or []:
            if switched_off(child) is not None:
                return _refused(action, child.tool or "tool")
        return None
    if action.action_type is not ActionType.TOOL:
        return None
    offered = {*enabled_tools(), *structure.offered_tool_names()}
    known = {*TOOL_NAMES, *structure.STRUCTURE_TOOL_NAMES}
    return _refused(action, action.tool) if action.tool in known - offered else None


def _refused(action: AgentAction, tool: str) -> ExecutedAction:
    result = ToolOutput(tool=tool, ok=False, output=f"The {tool} tool is not turned on for this run.")
    return ExecutedAction(
        action=action, success=False, detail=f"{tool}: {result.output}",
        failure_category=FailureCategory.EXECUTION_ERROR, failure_stage=LoopStage.EXECUTE, tool_outputs=[result],
    )


class ToolExecutor:
    def __init__(
        self, inner: Any, tools: tuple[str, ...], structure_tools: bool = False, runner: Any = None,
        read_only: bool = False,
    ) -> None:
        # Set through __dict__: __setattr__ below forwards everything else to ``inner``.
        self.__dict__["inner"] = inner
        self.__dict__["runner"] = runner if runner is not None else ToolRunner(tools)
        # KAN-562: reading only (OPERON_STRUCTURE_READ), so act_on_controls is refused.
        self.__dict__["structure_read_only"] = read_only
        # KAN-270: read_controls / act_on_controls, used only when a structure switch is on. The
        # backend is looked up on the wrapped executor at each call.
        self.__dict__["structure_tools"] = structure_tools
        # Built with no tool and no runner of its own: outside a task's own settings it is as if the executor were not wrapped.
        self.__dict__["offers"] = bool(tools) or structure_tools or runner is not None
        self.__dict__["structure_runner"] = StructureRunner(lambda: backend_of(self.__dict__["inner"]))
        self.__dict__["_child_check"] = None
        self.__dict__["_run_id"] = None

    def _structure(self) -> tuple[StructureRunner | None, bool]:
        """The structure runner (None: off) and whether it only reads: as built, or a task's own (KAN-639)."""
        scoped = in_task_settings()
        on = structure.structure_enabled() if scoped else self.__dict__["structure_tools"]
        read_only = structure.structure_read_only() if scoped else self.__dict__["structure_read_only"]
        return (self.__dict__["structure_runner"] if on else None), read_only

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
        self.__dict__["structure_runner"].forget(run_id)
        inner_close = getattr(self.inner, "aclose_run", None)
        if inner_close is None:
            return 0
        return int(await inner_close(run_id) or 0)

    async def execute(self, action: AgentAction) -> ExecutedAction:
        if not (self.__dict__["offers"] or in_task_settings()):
            return await self.inner.execute(action)
        if action.action_type is ActionType.TOOL:
            return await self._run_tool(action)
        if action.action_type is ActionType.BATCH and _has_tool(action):
            return await self._run_batch(action)
        return await self.inner.execute(action)

    def structure_control_actions(self, action: AgentAction, run_id: str) -> list[AgentAction]:
        """The controls an ``act_on_controls`` call names, as one synthetic action each, from the
        model's last view for ``run_id`` (nothing is read). The loop's gates judge these before the
        call runs. The run is passed in, not read from the shared ``_run_id`` (KAN-266)."""
        runner, read_only = self._structure()
        if runner is None or action.action_type is not ActionType.TOOL or action.tool != structure.ACT_ON_CONTROLS:
            return []
        if read_only:
            return []  # the call is refused, so there is no control to judge
        return [control_action(ref) for ref in runner.referenced(run_id, action.tool_args)]

    async def _control_gate(self, ref: ControlRef) -> str | None:
        """Ask the loop's check about one control just before it is acted on."""
        check = self.__dict__["_child_check"]
        if check is None:
            return "no gate available to check this control"  # fail closed: no check, no action
        return await check(control_action(ref))

    async def _run_tool(self, action: AgentAction) -> ExecutedAction:
        runner, read_only = self._structure()
        if read_only and action.tool == structure.ACT_ON_CONTROLS:
            # KAN-562: never reaches the backend, so nothing can act by name.
            result = ToolOutput(
                tool=action.tool, ok=False,
                output=f"{action.tool} refused: controls can only be read. Use the normal pixel actions.",
            )
            name = action.tool
            artifact_path = None
        elif (refused := switched_off(action)) is not None:
            return refused
        elif runner is not None and action.tool in structure.STRUCTURE_TOOL_NAMES:
            backend = backend_of(self.inner)
            if backend is not None:
                backend.last_artifact_path = None
            result = await runner.run(
                action.tool or "", action.tool_args, run_id=self.__dict__["_run_id"], gate=self._control_gate
            )
            name = structure.summary(action.tool or "tool", action.tool_args or {})
            shot = backend.last_artifact_path if backend is not None else None
            artifact_path = shot if shot and Path(shot).is_file() else None
        else:
            result = await self.runner.run(action.tool or "", action.tool_args, run_id=self.__dict__["_run_id"])
            artifact_path = None
            name = summary(action.tool or "tool", action.tool_args or {})
        detail = f"{name}: " + ("ran" if result.ok else result.output)
        if result.ok:
            return ExecutedAction(
                action=action, success=True, detail=cut_without_fragment(detail, 500), artifact_path=artifact_path, tool_outputs=[result]
            )
        return ExecutedAction(
            action=action,
            success=False,
            detail=cut_without_fragment(detail, 500),
            artifact_path=artifact_path,
            failure_category=FailureCategory.EXECUTION_ERROR,
            failure_stage=LoopStage.EXECUTE,
            tool_outputs=[result],
        )

    def _dialog_pending(self) -> bool:
        """Whether the wrapped executor cancelled a page dialog the loop has not taken yet."""
        pending = getattr(self.inner, "_dialog_pending", None)
        return callable(pending) and pending() is True

    def _mark_child(self, index: int | None) -> None:
        """Tell the wrapped executor which child runs, so a dialog records it (KAN-446)."""
        self.inner._executing_child = index

    async def _run_batch(self, action: AgentAction) -> ExecutedAction:
        """A turn's calls in order, tools here and the rest through the wrapped
        executor, stopping at the first failure or page dialog (as the GUI batch does)."""
        # A batch nested in the turn keeps the outer index.
        outermost = getattr(self.inner, "_executing_child", False) is None
        try:
            return await self._run_batch_children(action, outermost)
        finally:
            if outermost:
                self._mark_child(None)

    async def _run_batch_children(self, action: AgentAction, outermost: bool) -> ExecutedAction:
        outputs: list[ToolOutput] = []
        done: list[str] = []
        artifact_path: str | None = None
        check = self.__dict__["_child_check"]
        for index, child in enumerate(action.actions or []):
            if outermost:
                self._mark_child(index)
            if index > 0 and check is not None:
                blocked = await check(child)
                if blocked is not None:
                    return self._batch_failed(
                        action,
                        batch_blocked_fields(child, blocked, index),
                        outputs, artifact_path,
                    )
            result = await self.execute(child)
            if outermost:
                self._mark_child(None)
            note_step_frame(result.artifact_path)  # KAN-552
            outputs.extend(result.tool_outputs or [])
            artifact_path = result.artifact_path  # KAN-416: never an earlier child's older screen
            done.append(f"{child.action_type.value}:{'ok' if result.success else 'failed'}")
            if not result.success:
                return self._batch_failed(
                    action, batch_failure_fields(child, result, index), outputs, artifact_path,
                    result,
                )
            if self._dialog_pending():
                # The later calls must not run: the person's answer replays from this index.
                return ExecutedAction(
                    action=action,
                    success=True,
                    **batch_stop_fields(child, result, index, done),
                    artifact_path=artifact_path,
                    tool_outputs=outputs or None,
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
        fields: dict[str, Any],
        outputs: list[ToolOutput],
        artifact_path: str | None,
        result: ExecutedAction | None = None,
    ) -> ExecutedAction:
        return ExecutedAction(
            action=action,
            success=False,
            **fields,
            artifact_path=artifact_path,
            failure_category=(result.failure_category if result else None) or FailureCategory.EXECUTION_ERROR,
            failure_stage=(result.failure_stage if result else None) or LoopStage.EXECUTE,
            tool_outputs=outputs or None,
        )
