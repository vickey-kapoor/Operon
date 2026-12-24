"""Windows UIA structure backend (KAN-275), driven by a fake driver: no Windows needed."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Iterable
from unittest.mock import patch

import pytest

from operon.agent.structure.registry import backend_of
from operon.executor import windows_uia
from operon.executor.windows_uia import (
    MAX_CONTROLS,
    UiaNode,
    UiaPywinDriver,
    UiaUnavailable,
    WindowsUiaBackend,
)


class FakeUiaDriver:
    def __init__(self, nodes: list[UiaNode] | None = None) -> None:
        self.nodes = nodes or []
        self.window = (42, "Notepad", "notepad.exe")
        self.calls: list[tuple[str, str, str | None]] = []
        self.raises: Exception | None = None

    def foreground_window(self) -> tuple[int, str, str]:
        return self.window

    def walk(self, hwnd: int, max_nodes: int) -> Iterable[UiaNode]:
        return iter(self.nodes)

    def _do(self, kind: str, node: UiaNode, arg: str | None = None) -> None:
        if self.raises:
            raise self.raises
        self.calls.append((kind, node.name, arg))

    def invoke(self, node: UiaNode) -> None:
        self._do("invoke", node)

    def set_value(self, node: UiaNode, text: str) -> None:
        self._do("set_value", node, text)

    def select(self, node: UiaNode, option: str) -> None:
        self._do("select", node, option)


def _nodes() -> list[UiaNode]:
    b = (10, 20, 80, 30)
    return [
        UiaNode("Button", "OK", automation_id="ok", path="0.0", bounds=b),
        UiaNode("Edit", "Name", value="bob", path="0.1", bounds=b, focused=True),
        UiaNode("Edit", "Pass", value="hunter2", password=True, path="0.2", bounds=b),
        UiaNode("ComboBox", "Size", value="S", items=("S", "M"), path="0.3", bounds=b),
        UiaNode("Hyperlink", "Docs", path="0.4", bounds=b),
        UiaNode("CheckBox", "Agree", checked=True, path="0.5", bounds=b),
        UiaNode("MenuItem", "File", path="0.6", bounds=b),
        UiaNode("ListItem", "Row", path="0.7", bounds=b),
        UiaNode("TabItem", "Tab1", path="0.8", bounds=b),
        UiaNode("Pane", "", path="0.9", bounds=b),  # nameless, valueless: skipped
        UiaNode("Button", "Hidden", path="0.10", bounds=b, offscreen=True),
        UiaNode("Button", "Off", path="0.11", bounds=b, enabled=False),
    ]


def _read(backend: WindowsUiaBackend):
    return asyncio.run(backend.read())


def test_roles_states_bounds_and_skips() -> None:
    snap = _read(WindowsUiaBackend(FakeUiaDriver(_nodes())))
    assert snap.window == "42|Notepad|notepad.exe"
    by = {c.name: c for c in snap.controls}
    assert "Hidden" not in by and len(snap.controls) == 10
    assert [by[n].role for n in ("OK", "Name", "Size", "Docs", "Agree", "File", "Row", "Tab1")] == [
        "button", "textbox", "combobox", "link", "checkbox", "menuitem", "listitem", "tab",
    ]
    assert by["Name"].states == ("focused",) and by["Agree"].states == ("checked",)
    assert by["Off"].states == ("disabled",)
    assert by["OK"].bounds == (10, 20, 80, 30)
    assert by["Size"].options == ("S", "M")


def test_password_value_is_hidden() -> None:
    snap = _read(WindowsUiaBackend(FakeUiaDriver(_nodes())))
    pw = next(c for c in snap.controls if c.name == "Pass")
    assert pw.value is None and "password" in pw.states


def test_truncates_at_the_cap() -> None:
    nodes = [UiaNode("Button", f"b{i}", path=f"0.{i}") for i in range(MAX_CONTROLS + 5)]
    snap = _read(WindowsUiaBackend(FakeUiaDriver(nodes)))
    assert len(snap.controls) == MAX_CONTROLS and snap.truncated
    exact = _read(WindowsUiaBackend(FakeUiaDriver(nodes[:MAX_CONTROLS])))
    assert not exact.truncated


def test_handles_are_stable_and_ignore_runtime_ids() -> None:
    drv = FakeUiaDriver(_nodes())
    backend = WindowsUiaBackend(drv)
    first = [c.handle for c in _read(backend).controls]
    drv.nodes = [UiaNode(**{**n.__dict__, "ref": object()}) for n in drv.nodes]
    assert [c.handle for c in _read(backend).controls] == first
    assert len(set(first)) == len(first)


def test_act_click_type_select_ok() -> None:
    drv = FakeUiaDriver(_nodes())
    backend = WindowsUiaBackend(drv)
    by = {c.name: c for c in _read(backend).controls}
    assert asyncio.run(backend.act(by["OK"], "click", None)).ok
    assert asyncio.run(backend.act(by["Name"], "type", "amy")).ok
    assert asyncio.run(backend.act(by["Size"], "select", "M")).ok
    assert drv.calls == [("invoke", "OK", None), ("set_value", "Name", "amy"), ("select", "Size", "M")]


def test_act_failures_have_notes() -> None:
    drv = FakeUiaDriver(_nodes())
    backend = WindowsUiaBackend(drv)
    by = {c.name: c for c in _read(backend).controls}
    for control, op, value in [
        (by["Off"], "click", None),
        (by["OK"], "drag", None),
        (by["Name"], "type", None),
    ]:
        res = asyncio.run(backend.act(control, op, value))
        assert not res.ok and res.note
    assert drv.calls == []
    # a control never read
    from operon.agent.structure.backend import RawControl

    assert not asyncio.run(backend.act(RawControl("x", "button", "x"), "click", None)).ok


def test_driver_exception_becomes_failed_result() -> None:
    drv = FakeUiaDriver(_nodes())
    backend = WindowsUiaBackend(drv)
    by = {c.name: c for c in _read(backend).controls}
    drv.raises = RuntimeError("boom")
    click = asyncio.run(backend.act(by["OK"], "click", None))
    assert not click.ok and "pixels" in click.note
    typed = asyncio.run(backend.act(by["Name"], "type", "x"))
    assert not typed.ok and "boom" in typed.note


class _Ref:
    """A fake ``uiautomation`` control: ``fail`` names the call that raises."""

    def __init__(self, fail: str, name: str = "") -> None:
        self.fail, self.Name = fail, name

    def _call(self, what: str) -> None:
        if self.fail == what:
            raise OSError(f"{what} broke")

    def _pattern(self) -> _Ref:
        self._call("pattern")
        return self

    GetInvokePattern = GetValuePattern = GetSelectionItemPattern = _pattern

    def GetChildren(self) -> list[_Ref]:
        self._call("children")
        return [_Ref(self.fail, "M")]

    def Invoke(self) -> None:
        self._call("act")

    def SetValue(self, text: str) -> None:
        self._call("act")

    def Select(self) -> None:
        self._call("act")


_ACTS = [("click", "OK", None), ("type", "Name", "amy"), ("select", "Size", "M")]


def _driver_call(op: str, fail: str, value: str | None) -> None:
    node = UiaNode("Button", "x", ref=_Ref(fail))
    driver = UiaPywinDriver()
    if op == "click":
        driver.invoke(node)
    elif op == "type":
        driver.set_value(node, value or "")
    else:
        driver.select(node, value or "")


@pytest.mark.parametrize(("op", "_name", "value"), _ACTS)
def test_only_the_acting_call_may_have_acted(op: str, _name: str, value: str | None) -> None:
    with pytest.raises(windows_uia.MayHaveActed):
        _driver_call(op, "act", value)
    with pytest.raises(OSError, match="pattern broke"):
        _driver_call(op, "pattern", value)
    if op == "select":
        with pytest.raises(OSError, match="children broke"):
            _driver_call(op, "children", value)
        with pytest.raises(ValueError, match="no option"):
            _driver_call(op, "", "XL")


@pytest.mark.parametrize(("op", "name", "value"), _ACTS)
def test_a_failed_acting_call_is_answered_as_may_have_acted(op: str, name: str, value: str | None) -> None:
    class Real(FakeUiaDriver):
        """The fake window, acted on through the real driver's methods."""

        invoke = UiaPywinDriver.invoke
        set_value = UiaPywinDriver.set_value
        select = UiaPywinDriver.select
        _send = staticmethod(UiaPywinDriver._send)

    nodes = [UiaNode(**{**n.__dict__, "ref": _Ref("act")}) for n in _nodes()]
    backend = WindowsUiaBackend(Real(nodes))
    by = {c.name: c for c in _read(backend).controls}
    res = asyncio.run(backend.act(by[name], op, value))
    assert not res.ok and res.uncertain
    assert res.note == (
        "the control did not confirm the action and may have been acted on. "
        "Read the controls again and check the screenshot before trying again"
    )


def test_read_raises_uia_unavailable() -> None:
    class Gone(FakeUiaDriver):
        def foreground_window(self) -> tuple[int, str, str]:
            raise UiaUnavailable("no uia")

    with pytest.raises(UiaUnavailable):
        _read(WindowsUiaBackend(Gone()))


@pytest.mark.skipif(sys.platform == "win32", reason="checks the non-Windows refusal")
def test_default_driver_refuses_off_windows() -> None:
    with pytest.raises(UiaUnavailable):
        UiaPywinDriver().foreground_window()


def _executor():
    with patch("operon.executor.desktop._set_dpi_awareness"):
        from operon.executor.desktop import DesktopExecutor
        from tests.fixtures.paths import unique_artifact_dir

        return DesktopExecutor(artifact_dir=unique_artifact_dir("uia"))


def test_desktop_structure_backend_off_and_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    ex = _executor()
    assert ex.structure_backend is None and backend_of(ex) is None

    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    with patch("operon.executor.desktop.sys.platform", "linux"):
        assert ex.structure_backend is None
    with patch("operon.executor.desktop.sys.platform", "win32"):
        backend = ex.structure_backend
        assert isinstance(backend, WindowsUiaBackend)
        assert backend_of(ex) is backend and ex.structure_backend is backend


async def test_real_tool_runner_reads_ids_acts_and_refuses_after_window_change() -> None:
    """KAN-270's StructureRunner over the Windows backend: ids, act by id, re-lookup refusal."""
    from operon.agent.structure.runner import StructureRunner

    drv = FakeUiaDriver(_nodes())
    runner = StructureRunner(lambda: WindowsUiaBackend(drv))

    async def allow(_ref: object) -> None:
        return None  # the loop's gates (trust gate, permission mode) are tested with the runner itself

    read = await runner.run("read_controls", {}, "run1")
    assert read.ok and 'a1 button "OK"' in read.output
    assert "hunter2" not in read.output
    done = await runner.run("act_on_controls", {"actions": [{"id": "a1", "op": "click"}]}, "run1", allow)
    assert done.ok
    assert drv.calls == [("invoke", "OK", None)]
    drv.window = (43, "Other", "calc.exe")
    stale = await runner.run("act_on_controls", {"actions": [{"id": "a1", "op": "click"}]}, "run1", allow)
    assert not stale.ok
    assert drv.calls == [("invoke", "OK", None)]  # nothing was sent to the changed window


async def test_removed_row_does_not_hand_its_handle_to_the_next_row() -> None:
    """Codex P1: a tree position is reused after a removal; the element's runtime id is not."""
    rows = [
        UiaNode("Button", "Delete", path="0.1", runtime_id="7.1", bounds=(1, 1, 5, 5)),
        UiaNode("Button", "Delete", path="0.2", runtime_id="7.2", bounds=(1, 9, 5, 5)),
        UiaNode("Button", "Delete", path="0.3", runtime_id="7.3", bounds=(1, 17, 5, 5)),
    ]
    drv = FakeUiaDriver(rows)
    backend = WindowsUiaBackend(drv)
    first = await backend.read()
    third_before = first.controls[2].handle
    drv.nodes = [rows[0], UiaNode("Button", "Delete", path="0.2", runtime_id="7.3", bounds=(1, 9, 5, 5))]
    second = await backend.read()
    assert third_before not in {c.handle for c in second.controls}
    assert first.controls[1].handle not in {c.handle for c in second.controls}


async def test_uia_calls_run_off_the_event_loop_thread() -> None:
    """Codex P2: reads and acts must not block the API's event loop."""
    import threading

    seen: list[int] = []

    class Recording(FakeUiaDriver):
        def foreground_window(self) -> tuple[int, str, str]:
            seen.append(threading.get_ident())
            return super().foreground_window()

        def invoke(self, node: UiaNode) -> None:
            seen.append(threading.get_ident())
            super().invoke(node)

    drv = Recording(_nodes())
    backend = WindowsUiaBackend(drv)
    snap = await backend.read()
    await backend.act(snap.controls[0], "click", None)
    assert len(seen) == 2 and threading.get_ident() not in seen


async def test_reads_and_acts_share_one_worker_thread_with_com_started_once() -> None:
    """Codex P2 (round 2): a UIA control belongs to the thread that made it, and COM stays up between calls."""
    import threading

    events: list[tuple[str, int]] = []

    class Ctx:
        def __enter__(self) -> None:
            events.append(("com_in", threading.get_ident()))

        def __exit__(self, *exc: object) -> None:
            events.append(("com_out", threading.get_ident()))

    class OneThread(FakeUiaDriver):
        def thread_context(self) -> Ctx:
            return Ctx()

        def foreground_window(self) -> tuple[int, str, str]:
            events.append(("read", threading.get_ident()))
            return super().foreground_window()

        def invoke(self, node: UiaNode) -> None:
            events.append(("act", threading.get_ident()))
            super().invoke(node)

    backend = WindowsUiaBackend(OneThread(_nodes()))
    snap = await backend.read()
    await backend.act(snap.controls[0], "click", None)
    await backend.read()
    await backend.act(snap.controls[0], "click", None)
    assert [name for name, _ in events] == ["com_in", "read", "act", "read", "act"]  # COM never shut down between calls
    assert len({tid for _, tid in events}) == 1
    assert events[0][1] != threading.get_ident()


async def test_com_start_failure_reaches_the_caller_with_its_own_message_and_is_retried() -> None:
    """Codex P2 (round 3): a missing optional package must not be hidden by a broken worker pool."""
    attempts: list[int] = []

    class Ctx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: object) -> None:
            return None

    class Flaky(FakeUiaDriver):
        def thread_context(self) -> Ctx:
            attempts.append(1)
            if len(attempts) == 1:
                raise UiaUnavailable("install the optional package: pip install uiautomation")
            return Ctx()

    backend = WindowsUiaBackend(Flaky(_nodes()))
    with pytest.raises(UiaUnavailable, match="pip install uiautomation"):
        await backend.read()
    snap = await backend.read()  # the worker is not broken: the next call starts COM again
    assert snap.controls and len(attempts) == 2
