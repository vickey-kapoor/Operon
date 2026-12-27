"""Windows UI Automation structure backend (KAN-275).

Implements the KAN-270 ``StructureBackend`` for the foreground Windows window, so the
``read_controls`` / ``act_on_controls`` tools (``OPERON_STRUCTURE=on``) can list labelled
controls and act on them by id (``OPERON_STRUCTURE_READ=on``: list only). All real Windows calls sit behind the small ``UiaDriver``
protocol; tests use a fake driver. The default driver, ``UiaPywinDriver``, imports the
third-party ``uiautomation`` package only inside its methods. It is optional and is NOT in
``pyproject.toml`` or ``uv.lock``: ``pip install uiautomation`` on Windows to use it.
Without it, or off Windows, ``read()`` raises ``UiaUnavailable``.

The backend never falls back to a pixel click: a failed act returns ``ActResult(False, note)``
so the model uses pixels instead. Password fields never report their value.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from operon.agent.structure.backend import (
    OPS,
    UNCERTAIN_ACT_NOTE,
    ActResult,
    RawControl,
    StructureSnapshot,
)

MAX_CONTROLS = 200
MAX_WALK_NODES = 2000

ROLE_BY_CONTROL_TYPE: dict[str, str] = {
    "Button": "button",
    "SplitButton": "button",
    "Edit": "textbox",
    "Document": "textbox",
    "Hyperlink": "link",
    "CheckBox": "checkbox",
    "RadioButton": "radio",
    "ComboBox": "combobox",
    "List": "list",
    "ListItem": "listitem",
    "MenuItem": "menuitem",
    "Menu": "menu",
    "TabItem": "tab",
    "TreeItem": "treeitem",
    "Slider": "slider",
    "Text": "text",
}

# Control types that take typed text (the roles the read lists as ``textbox``).
TEXT_CONTROL_TYPES = frozenset(t for t, role in ROLE_BY_CONTROL_TYPE.items() if role == "textbox")


logger = logging.getLogger(__name__)


class UiaUnavailable(RuntimeError):
    """The UI Automation driver cannot run here (not Windows, or ``uiautomation`` missing)."""


class MayHaveActed(Exception):
    """The acting UI Automation call failed after it was sent, so the control may have been acted on."""


@dataclass(frozen=True)
class UiaNode:
    """One raw UI Automation element as a driver reports it."""

    control_type: str  # UIA name without the "Control" suffix, e.g. "Button"
    name: str = ""
    value: str | None = None
    enabled: bool = True
    focused: bool = False
    checked: bool | None = None
    expanded: bool | None = None
    offscreen: bool = False
    password: bool = False
    bounds: tuple[int, int, int, int] | None = None  # x, y, w, h, screen pixels
    automation_id: str = ""
    path: str = ""  # tree path such as "0.2.1"
    runtime_id: str = ""  # UIA RuntimeId: tied to the live element, so a row that moves keeps it
    items: tuple[str, ...] = ()
    ref: Any = None  # driver-private handle used by invoke/set_value/select


class UiaDriver(Protocol):
    def foreground_window(self) -> tuple[int, str, str]:
        """(hwnd, title, process name) of the foreground window."""
        ...

    def walk(self, hwnd: int, max_nodes: int) -> Iterable[UiaNode]: ...

    def invoke(self, node: UiaNode) -> None: ...

    def set_value(self, node: UiaNode, text: str) -> None: ...

    def select(self, node: UiaNode, option: str) -> None: ...


def _handle(node: UiaNode) -> str:
    # The tree path alone is reused when a row is removed and the next one takes its place, so the
    # element's own runtime id is part of the handle. A handle that no longer matches is refused.
    base = f"{node.control_type}|{node.automation_id or node.name}|{node.path}"
    return f"{base}|{node.runtime_id}" if node.runtime_id else base


def _states(node: UiaNode) -> tuple[str, ...]:
    out: list[str] = []
    if node.focused:
        out.append("focused")
    if not node.enabled:
        out.append("disabled")
    if node.checked:
        out.append("checked")
    if node.expanded:
        out.append("expanded")
    if node.password:
        out.append("password")
    return tuple(out)


class WindowsUiaBackend:
    last_artifact_path: str | None = None  # this backend takes no screenshot of its own

    def __init__(self, driver: UiaDriver | None = None) -> None:
        self._driver: UiaDriver = driver if driver is not None else UiaPywinDriver()
        self._nodes: dict[str, UiaNode] = {}
        self._com: Any = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="operon-uia")

    def _ensure_com(self) -> None:
        """Runs on the worker thread before each call; starts COM there once and keeps it up.

        A UIA control belongs to the thread that made it, so reads and actions all run on this one
        thread, and COM must not be shut down between them. A failure (for example the optional
        package is missing) is raised to the caller with its own message and tried again next call."""
        if self._com is not None:
            return
        make = getattr(self._driver, "thread_context", None)
        if callable(make):
            com = make()
            com.__enter__()
            self._com = com

    def _on_worker(self, fn: Any, *args: Any) -> Any:
        self._ensure_com()
        return fn(*args)

    def _run(self, fn: Any, *args: Any) -> Any:
        # UIA calls cross into other processes and can hang on a busy app: keep them off the event
        # loop, and on the single worker that owns the controls.
        return asyncio.get_running_loop().run_in_executor(self._pool, self._on_worker, fn, *args)

    async def read(self) -> StructureSnapshot:
        return await self._run(self._read_body)

    def _read_body(self) -> StructureSnapshot:
        hwnd, title, process = self._driver.foreground_window()
        controls: list[RawControl] = []
        nodes: dict[str, UiaNode] = {}
        truncated = False
        for node in self._driver.walk(hwnd, MAX_WALK_NODES):
            if node.offscreen or (node.bounds is not None and (node.bounds[2] <= 0 or node.bounds[3] <= 0)):
                continue
            if not node.name and not node.value:
                continue
            if len(controls) >= MAX_CONTROLS:
                truncated = True
                break
            handle = _handle(node)
            nodes[handle] = node
            controls.append(
                RawControl(
                    handle=handle,
                    role=ROLE_BY_CONTROL_TYPE.get(node.control_type, node.control_type.lower()),
                    name=node.name,
                    value=None if node.password else node.value,
                    states=_states(node),
                    bounds=node.bounds,
                    options=tuple(node.items),
                )
            )
        self._nodes = nodes
        return StructureSnapshot(f"{hwnd}|{title}|{process}", tuple(controls), truncated)

    async def act(self, control: RawControl, op: str, value: str | None) -> ActResult:
        return await self._run(self._act_body, control, op, value)

    def _act_body(self, control: RawControl, op: str, value: str | None) -> ActResult:
        if op not in OPS:
            return ActResult(False, f"unknown op {op}")
        node = self._nodes.get(control.handle)
        if node is None:
            return ActResult(False, "control not in the last read; read again")
        if not node.enabled:
            return ActResult(False, "control is disabled")
        try:
            if op == "click":
                self._driver.invoke(node)
                return ActResult(True, f"invoked {node.name or node.control_type}")
            if value is None:
                return ActResult(False, f"{op} needs a value")
            if op == "type":
                # Only an editable text control takes text: a ComboBox or a Slider also has a value
                # pattern, and setting it would change the control in a way the model never named.
                if node.control_type not in TEXT_CONTROL_TYPES:
                    return ActResult(False, "type works only on a text field; use click or select")
                self._driver.set_value(node, value)
                return ActResult(True, f"set {node.name or node.control_type}")
            self._driver.select(node, value)
            return ActResult(True, f"selected {value}")
        except MayHaveActed:
            # Not "click it by pixels": that would click a second time (KAN-435).
            return ActResult(False, UNCERTAIN_ACT_NOTE, uncertain=True)
        except Exception as exc:  # any driver error becomes a failed result, never raised
            if op == "click":
                return ActResult(False, f"cannot invoke ({exc}); click it by pixels")
            return ActResult(False, f"{op} failed: {exc}")


class UiaPywinDriver:
    """Default driver over the optional ``uiautomation`` package (Windows only)."""

    @staticmethod
    def _auto() -> Any:
        if sys.platform != "win32":
            raise UiaUnavailable("Windows UI Automation works only on Windows")
        try:
            import uiautomation
        except ImportError as exc:
            raise UiaUnavailable("install the optional package: pip install uiautomation") from exc
        return uiautomation

    def thread_context(self) -> Any:
        """COM must be started on each worker thread that talks to UI Automation."""
        return self._auto().UIAutomationInitializerInThread()

    def foreground_window(self) -> tuple[int, str, str]:
        auto = self._auto()
        ctrl = auto.GetForegroundControl()
        pid = int(ctrl.ProcessId)
        return int(ctrl.NativeWindowHandle), str(ctrl.Name or ""), _process_name(pid)

    def walk(self, hwnd: int, max_nodes: int) -> Iterable[UiaNode]:
        auto = self._auto()
        root = auto.ControlFromHandle(hwnd)
        stack: list[tuple[Any, str]] = [(root, "0")]
        count = 0
        while stack and count < max_nodes:
            ctrl, path = stack.pop()
            count += 1
            yield self._node(ctrl, path)
            children = list(ctrl.GetChildren())
            for i in range(len(children) - 1, -1, -1):
                stack.append((children[i], f"{path}.{i}"))

    @staticmethod
    def _node(ctrl: Any, path: str) -> UiaNode:
        def safe(fn: Any, default: Any = None) -> Any:
            try:
                return fn()
            except Exception:
                return default

        ctype = str(ctrl.ControlTypeName).removesuffix("Control")
        rect = ctrl.BoundingRectangle
        bounds = (int(rect.left), int(rect.top), int(rect.width()), int(rect.height()))
        value = safe(lambda: ctrl.GetValuePattern().Value)
        toggle = safe(lambda: ctrl.GetTogglePattern().ToggleState)
        expand = safe(lambda: ctrl.GetExpandCollapsePattern().ExpandCollapseState)
        items: tuple[str, ...] = ()
        if ctype in ("ComboBox", "List"):
            items = tuple(str(c.Name) for c in safe(ctrl.GetChildren, []) if c.Name)
        return UiaNode(
            control_type=ctype,
            name=str(ctrl.Name or ""),
            value=None if value is None else str(value),
            enabled=bool(ctrl.IsEnabled),
            focused=bool(ctrl.HasKeyboardFocus),
            checked=None if toggle is None else toggle == 1,
            expanded=None if expand is None else expand in (1, 2),
            offscreen=bool(ctrl.IsOffscreen),
            password=bool(safe(lambda: ctrl.IsPassword, False)),
            bounds=bounds,
            automation_id=str(ctrl.AutomationId or ""),
            path=path,
            runtime_id=str(safe(lambda: ".".join(str(i) for i in ctrl.GetRuntimeId()), "") or ""),
            items=items,
            ref=ctrl,
        )

    @staticmethod
    def _send(call: Any, *args: Any) -> None:
        """The one call that changes the app: an error from it does not say the app never got it."""
        try:
            call(*args)
        except Exception as exc:
            raise MayHaveActed from exc

    def invoke(self, node: UiaNode) -> None:
        self._send(node.ref.GetInvokePattern().Invoke)

    def set_value(self, node: UiaNode, text: str) -> None:
        self._send(node.ref.GetValuePattern().SetValue, text)

    def select(self, node: UiaNode, option: str) -> None:
        for child in node.ref.GetChildren():
            if child.Name == option:
                self._send(child.GetSelectionItemPattern().Select)
                return
        raise ValueError(f"no option {option!r}")


def focus_needs_masking() -> bool:
    """Whether the control with keyboard focus is a password field (KAN-553). Only used to mask records, so any
    failure (not Windows, no uiautomation package, a COM error) reads as no. Blocking: call it from a thread."""
    try:
        auto = UiaPywinDriver._auto()
        with auto.UIAutomationInitializerInThread():
            return bool(auto.GetFocusedControl().IsPassword)
    except Exception as exc:
        logger.debug("password field check did not finish: %s", type(exc).__name__)
        return False


def _process_name(pid: int) -> str:
    import ctypes
    from ctypes import wintypes

    if sys.platform != "win32":
        raise OSError("Windows only")
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return str(pid)
    try:
        buf = ctypes.create_unicode_buffer(520)
        size = wintypes.DWORD(520)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.replace("/", "\\").rsplit("\\", 1)[-1]
        return str(pid)
    finally:
        kernel32.CloseHandle(handle)
