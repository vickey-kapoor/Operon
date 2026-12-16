"""A scripted in-memory structure backend for tests."""

from __future__ import annotations

from operon.agent.structure.backend import OPS, ActResult, RawControl, StructureSnapshot


class FakeStructureBackend:
    last_artifact_path: str | None = None

    def __init__(
        self,
        controls: list[RawControl] | tuple[RawControl, ...] = (),
        window: str = "fake-window",
        truncated: bool = False,
    ) -> None:
        self.controls: list[RawControl] = list(controls)
        self.window = window
        self.truncated = truncated
        self.fail_handles: set[str] = set()
        self.reads = 0
        self.acts: list[tuple[RawControl, str, str | None]] = []

    def fail(self, handle: str) -> None:
        """Make every act on ``handle`` return a failed result."""
        self.fail_handles.add(handle)

    async def read(self) -> StructureSnapshot:
        self.reads += 1
        return StructureSnapshot(self.window, tuple(self.controls), self.truncated)

    async def act(self, control: RawControl, op: str, value: str | None) -> ActResult:
        self.acts.append((control, op, value))
        if op not in OPS:
            return ActResult(False, f"unknown op {op}")
        if control.handle in self.fail_handles:
            return ActResult(False, f"{control.handle} failed")
        return ActResult(True, f"{op} {control.handle}")
