"""One contract for every structure backend (KAN-342).

Reviews found the same bug kinds in the browser (#465), AT-SPI (#467) and OSWorld (#464) backends one at a
time: a type on a button clicked it, a hidden or covered control was listed, an old handle hit the wrong
control, a long type outlasted the act timeout, a dialog did not stop the sequence. The rules are written
down on ``StructureBackend`` (``operon.agent.structure.backend``); each test here is named for one rule and
runs against every backend through a small ``Harness`` that builds the same world in that backend's own
fake: a real headless page, a fake accessibility tree, a fake OSWorld VM. A rule that cannot apply to a
backend is an explicit skip with the reason in ``Harness.not_applicable``, never a silent pass.

Windows UIA (KAN-275) runs here too, over a fake driver (KAN-342).
"""

from __future__ import annotations

import io
import json
import os
from typing import Any, cast

import httpx
import pytest
from PIL import Image

from operon.agent.structure.backend import (
    ActResult,
    RawControl,
    StructureBackend,
    StructureSnapshot,
)
from operon.agent.structure.runner import StructureRunner
from operon.environments.osworld import OSWorldExecutor
from operon.environments.osworld_structure import OSWorldStructureBackend
from operon.executor import atspi_helper
from operon.executor.atspi_backend import LinuxAtspiBackend
from operon.executor.browser_structure import BrowserStructureBackend
from operon.executor.windows_uia import UiaNode, WindowsUiaBackend

# A text long enough that typing it takes well over the act timeout on any backend that types by slow commands.
LONG_TEXT = "x" * 5000

RULES = (
    "type_on_a_non_text_control_sends_nothing",
    "a_hidden_control_is_not_listed",
    "a_covered_control_is_not_listed",
    "a_stale_handle_is_refused",
    "text_too_long_for_the_act_timeout_is_refused",
    "a_dialog_stops_the_sequence",
)


class Harness:
    """Builds the contract world in one backend. The world has a visible button "Pay", a text field
    "Name", a hidden button "Ghost" and a button "Under" that another window covers."""

    backend: StructureBackend
    not_applicable: dict[str, str] = {}

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def effects(self) -> list[str]:
        """Everything a click or a keystroke did so far, as plain strings."""
        raise NotImplementedError

    async def change_world(self) -> None:
        """Replace the page or window so that every old handle is stale."""
        raise NotImplementedError

    async def raise_dialog(self) -> None:
        raise NotImplementedError

    def skip_if_not_applicable(self, rule: str) -> None:
        if rule in self.not_applicable:
            pytest.skip(f"{rule}: {self.not_applicable[rule]}")


# ── browser: real headless Chromium on set_content pages, as tests/executor/test_browser_structure.py ──

BROWSER_HTML = """<!doctype html><title>Contract</title><body>
<script>window.log = [];</script>
<button id=pay onclick="log.push('click Pay')">Pay</button>
<input id=nm type=text aria-label="Name" oninput="log.push('type Name')">
<button style="display:none" onclick="log.push('click Ghost')">Ghost</button>
<button style="position:absolute;left:10px;top:200px;width:80px;height:30px"
        onclick="log.push('click Under')">Under</button>
<div style="position:fixed;left:0;top:190px;width:300px;height:60px;background:#ccc"></div>
</body>"""


class BrowserHarness(Harness):
    not_applicable = {
        "text_too_long_for_the_act_timeout_is_refused": (
            "the browser types with one instant fill() call, so no text outlasts the act timeout"
        ),
    }

    async def start(self) -> None:
        try:
            import playwright.async_api as pw_mod
        except ImportError as exc:
            # CI's Chromium job sets this, so a missing Playwright there fails instead of hiding these tests.
            unavailable = pytest.fail if os.environ.get("OPERON_E2E_REQUIRE_BROWSER") else pytest.skip
            unavailable(f"Playwright unavailable: {exc}")
        self._cm = pw_mod.async_playwright()
        pw = await self._cm.__aenter__()
        try:
            self._browser = await pw.chromium.launch()
        except pw_mod.Error as exc:
            await self._cm.__aexit__(None, None, None)
            # CI's Chromium job sets this, so a missing browser there fails instead of hiding these tests.
            unavailable = pytest.fail if os.environ.get("OPERON_E2E_REQUIRE_BROWSER") else pytest.skip
            unavailable(f"Chromium unavailable: {exc}")
        self.page = await self._browser.new_page()
        await self.page.set_content(BROWSER_HTML)
        harness = self

        class _Ex:
            dialog = False

            async def _current_page(self):
                return harness.page

            async def settle_now(self, delay):
                return None

            def _dialog_pending(self):
                return self.dialog

        self.ex = _Ex()
        self.backend = BrowserStructureBackend(cast(Any, self.ex))

    async def stop(self) -> None:
        await self._browser.close()
        await self._cm.__aexit__(None, None, None)

    async def effects(self) -> list[str]:
        return list(await self.page.evaluate("window.log"))

    async def change_world(self) -> None:
        await self.page.set_content(BROWSER_HTML)  # a fresh document: same words, new identity

    async def raise_dialog(self) -> None:
        self.ex.dialog = True  # the executor cancelled a confirm() this click raised


# ── Linux AT-SPI: the real helper code over a fake accessibility tree, in this process ──

SHOWN = {"showing", "visible", "enabled"}


class _Node:
    """The node interface ``atspi_helper`` reads. ``type_text`` mirrors the real adapter: only an editable
    node takes text, any other returns False (``Atspi.EditableText`` is absent)."""

    def __init__(self, role: str, name: str, states: set[str] | None = None, kids: list[Any] | None = None, log=None):
        self._role, self._name = role, name
        self._states = set(SHOWN if states is None else states)
        self._kids = kids or []
        self._log = log if log is not None else []
        self._id = f":1.0/obj/{id(self)}"

    def ident(self): return self._id
    def raw_role(self): return self._role
    def name(self): return self._name
    def children(self): return self._kids
    def states(self): return self._states
    def bounds(self): return (1, 2, 30, 40)
    def value(self): return None
    def options(self): return []

    def click(self) -> bool:
        self._log.append(f"click {self._name}")
        return True

    def type_text(self, text: str) -> bool:
        if "editable" not in self._states:
            return False
        self._log.append(f"type {self._name}")
        return True

    def select(self, option: str) -> bool:
        return False


class _InProcessAtspi(LinuxAtspiBackend):
    """The real ``LinuxAtspiBackend`` parsing, with the helper's own ``read_snapshot`` and ``perform`` called
    directly on the fake tree instead of in a subprocess."""

    def __init__(self, harness: AtspiHarness) -> None:
        super().__init__(["unused"])
        self._harness = harness

    async def _run(self, *args: str, raise_timeout: bool = False) -> dict[str, Any] | None:
        root = self._harness.root
        if args[0] == "read":
            return atspi_helper.read_snapshot(root)
        return atspi_helper.perform(root, args[1], args[2], args[3] if len(args) > 3 else None)


class AtspiHarness(Harness):
    not_applicable = {
        "text_too_long_for_the_act_timeout_is_refused": (
            "text goes in with one set_text_contents call on the accessible, not by typed keys"
        ),
        "a_dialog_stops_the_sequence": (
            "the helper has no page-dialog event; a dialog is another window the next read_controls sees"
        ),
    }

    def _build(self) -> _Node:
        log = self.log
        win = _Node("frame", "Win", SHOWN | {"active"}, [
            _Node("push-button", "Pay", log=log),
            _Node("entry", "Name", SHOWN | {"editable"}, log=log),
            _Node("push-button", "Ghost", {"enabled"}, log=log),  # not showing, not visible
        ], log)
        back = _Node("frame", "Back", SHOWN, [_Node("push-button", "Under", log=log)], log)  # a window behind
        return _Node("", "", kids=[_Node("application", "App", kids=[win, back])])

    async def start(self) -> None:
        self.log: list[str] = []
        self.root = self._build()
        self.backend = _InProcessAtspi(self)

    async def stop(self) -> None:
        return None

    async def effects(self) -> list[str]:
        return list(self.log)

    async def change_world(self) -> None:
        self.root = self._build()  # the same words in new objects: a handle is the object's own id

    async def raise_dialog(self) -> None:
        raise NotImplementedError


# ── OSWorld: the real backend and executor over a fake VM ──

_ST = "uri:deskat:state.at-spi.gnome.org"
_CO = "uri:deskat:component.at-spi.gnome.org"
_VA = "uri:deskat:value.at-spi.gnome.org"


def _node(tag: str, name: str = "", at=(10, 10), size=(100, 40), text: str = "", children: str = "", **states: str) -> str:
    attrs = "".join(f' st:{k}="{v}"' for k, v in states.items())
    return (f'<{tag} name="{name}"{attrs} cp:screencoord="({at[0]}, {at[1]})" cp:size="({size[0]}, {size[1]})">'
            f"{text}{children}</{tag}>")


def _osworld_tree(row: str) -> str:
    """Two frames over the same pixels: "Front" is active, "Back" holds "Under" at "Pay"'s own place."""
    front = _node("frame", "Front", at=(0, 0), size=(800, 600), showing="true", active="true", children=_node(
        "panel", row, at=(0, 0), size=(800, 100), showing="true", children=(
            _node("push-button", "Pay", at=(20, 10), size=(60, 30), enabled="true", showing="true")
            + _node("entry", "Name", at=(20, 60), size=(300, 30), text="", enabled="true", showing="true")
            + _node("push-button", "Ghost", at=(20, 10), size=(60, 30), enabled="true")  # no showing: hidden
        )))
    back = _node("frame", "Back", at=(0, 0), size=(800, 600), showing="true", children=_node(
        "push-button", "Under", at=(20, 10), size=(60, 30), enabled="true", showing="true"))
    return (f'<desktop-frame xmlns:st="{_ST}" xmlns:cp="{_CO}" xmlns:va="{_VA}">'
            f'<application name="app">{front}{back}</application></desktop-frame>')


class OSWorldHarness(Harness):
    not_applicable = {
        "a_dialog_stops_the_sequence": (
            "a VM dialog is just another window in the next tree; the backend sees no dialog event"
        ),
    }

    async def start(self) -> None:
        self.row = "Row 1"
        self.commands: list[str] = []
        noise = io.BytesIO()
        # A busy screen under the click targets, so the visual servo lets a click through.
        Image.effect_noise((800, 600), 80).convert("RGB").save(noise, "PNG")
        shot = noise.getvalue()

        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/accessibility":
                return httpx.Response(200, json={"AT": _osworld_tree(self.row)})
            if request.url.path == "/screenshot":
                return httpx.Response(200, content=shot)
            self.commands.append(json.loads(request.content)["command"][-1])
            return httpx.Response(200, json={"status": "success", "returncode": 0})

        import tempfile
        from pathlib import Path

        self._tmp = tempfile.TemporaryDirectory()
        executor = OSWorldExecutor(
            "http://vm:5000", artifact_dir=Path(self._tmp.name), transport=httpx.MockTransport(handler),
            post_action_wait_s=0,
        )
        self.backend = OSWorldStructureBackend(executor)

    async def stop(self) -> None:
        self._tmp.cleanup()

    async def effects(self) -> list[str]:
        return list(self.commands)

    async def change_world(self) -> None:
        self.row = "Row 2"  # the same controls under another container: the window fingerprint changes

    async def raise_dialog(self) -> None:
        raise NotImplementedError


# ── Windows UIA: the real backend over a fake driver (no Windows needed) ──


class _FakeUiaDriver:
    """Logs what it is asked to do. ``set_value`` mirrors a real ValuePattern: it accepts any node, so the
    backend itself must refuse a ComboBox or a Button."""

    def __init__(self, harness: UiaHarness) -> None:
        self.h = harness

    def foreground_window(self) -> tuple[int, str, str]:
        return (42, "App", "app.exe")

    def walk(self, hwnd: int, max_nodes: int):
        return iter(self.h.nodes)

    def invoke(self, node: UiaNode) -> None:
        self.h.log.append(f"click {node.name}")

    def set_value(self, node: UiaNode, text: str) -> None:
        self.h.log.append(f"type {node.name}")

    def select(self, node: UiaNode, option: str) -> None:
        self.h.log.append(f"select {node.name}")


class UiaHarness(Harness):
    not_applicable = {
        "a_covered_control_is_not_listed": (
            "UIA reads only the foreground window's own tree, so a window behind it is never walked"
        ),
        "text_too_long_for_the_act_timeout_is_refused": (
            "text goes in with one SetValue call on the control, not by typed keys"
        ),
        "a_dialog_stops_the_sequence": "UIA has no page-dialog event; a dialog is another window in the next read",
    }

    def _build(self, gen: int) -> list[UiaNode]:
        b = (10, 20, 80, 30)
        return [
            UiaNode("Button", "Pay", path="0.0", bounds=b, runtime_id=f"{gen}.1"),
            UiaNode("Edit", "Name", value="", path="0.1", bounds=b, runtime_id=f"{gen}.2"),
            UiaNode("Button", "Ghost", path="0.2", bounds=b, offscreen=True, runtime_id=f"{gen}.3"),
            UiaNode("ComboBox", "Size", value="S", items=("S", "M"), path="0.3", bounds=b, runtime_id=f"{gen}.4"),
        ]

    async def start(self) -> None:
        self.log: list[str] = []
        self.gen = 1
        self.nodes = self._build(self.gen)
        self.backend = WindowsUiaBackend(_FakeUiaDriver(self))

    async def stop(self) -> None:
        return None

    async def effects(self) -> list[str]:
        return list(self.log)

    async def change_world(self) -> None:
        self.gen += 1
        self.nodes = self._build(self.gen)  # the same words in new elements: new runtime ids

    async def raise_dialog(self) -> None:
        raise NotImplementedError


HARNESSES = {"browser": BrowserHarness, "atspi": AtspiHarness, "osworld": OSWorldHarness, "uia": UiaHarness}


@pytest.fixture(params=sorted(HARNESSES))
async def harness(request):
    h = HARNESSES[request.param]()
    await h.start()
    try:
        yield h
    finally:
        await h.stop()


def _named(snapshot: StructureSnapshot, name: str) -> RawControl:
    return next(c for c in snapshot.controls if c.name == name)


# ── the world itself, so the rules below cannot pass on an empty or broken one ──


async def test_the_world_lists_the_visible_controls_and_acts_on_them(harness):
    snap = await harness.backend.read()
    pay, name = _named(snap, "Pay"), _named(snap, "Name")
    assert pay.role == "button" and name.role == "textbox"
    assert (await harness.backend.act(pay, "click", None)).ok
    assert (await harness.backend.act(name, "type", "hello")).ok
    assert len(await harness.effects()) == 2  # one click and one type reached the world


async def test_a_backend_carries_last_artifact_path_from_the_contract(harness):
    assert harness.backend.last_artifact_path is None  # the attribute the tool executor reads, set or None


# ── the rules ──


async def test_type_on_a_non_text_control_sends_nothing(harness):
    snap = await harness.backend.read()
    result = await harness.backend.act(_named(snap, "Pay"), "type", "hello")
    assert isinstance(result, ActResult) and result.ok is False
    assert await harness.effects() == []  # no click on the way, no keys


async def test_type_on_a_combobox_sends_nothing(harness):
    snap = await harness.backend.read()
    combo = [c for c in snap.controls if c.role == "combobox"]
    if not combo:
        pytest.skip("this world has no combobox")
    result = await harness.backend.act(combo[0], "type", "hello")
    assert result.ok is False
    assert await harness.effects() == []


async def test_a_hidden_control_is_not_listed(harness):
    snap = await harness.backend.read()
    assert "Ghost" not in [c.name for c in snap.controls]
    assert "Pay" in [c.name for c in snap.controls]


async def test_a_covered_control_is_not_listed(harness):
    harness.skip_if_not_applicable("a_covered_control_is_not_listed")
    snap = await harness.backend.read()
    names = [c.name for c in snap.controls]
    assert "Pay" in names
    assert "Under" not in names


async def test_a_stale_handle_is_refused(harness):
    runner = StructureRunner(lambda: harness.backend)
    listing = await runner.run("read_controls", {}, "run-contract")
    cid = next(line for line in listing.output.splitlines() if '"Pay"' in line).split()[0]
    old = await harness.backend.read()
    await harness.change_world()
    new = await harness.backend.read()
    if new.window != old.window:
        # The window fingerprint changed, so Operon refuses every old id before the backend is asked:
        # prove that through the runner against this backend, and that nothing was sent.
        async def allow(ref):
            return None

        out = await runner.run("act_on_controls", {"actions": [{"id": cid, "op": "click"}]}, "run-contract", allow)
        assert out.ok is False
        assert "window changed" in out.output and "nothing was sent" in out.output
    else:
        result = await harness.backend.act(_named(old, "Pay"), "click", None)
        assert result.ok is False
    assert await harness.effects() == []


async def test_text_too_long_for_the_act_timeout_is_refused(harness):
    harness.skip_if_not_applicable("text_too_long_for_the_act_timeout_is_refused")
    snap = await harness.backend.read()
    result = await harness.backend.act(_named(snap, "Name"), "type", LONG_TEXT)
    assert result.ok is False
    assert await harness.effects() == []


async def test_a_dialog_stops_the_sequence(harness):
    harness.skip_if_not_applicable("a_dialog_stops_the_sequence")
    snap = await harness.backend.read()
    await harness.raise_dialog()
    result = await harness.backend.act(_named(snap, "Pay"), "click", None)
    assert result.ok is False and "question" in result.note


def test_every_rule_is_run_or_explicitly_skipped_with_a_reason():
    for rule in RULES:
        assert f"test_{rule}" in globals(), rule
        for cls in HARNESSES.values():
            assert cls.not_applicable.get(rule, "x").strip(), (cls, rule)
    for cls in HARNESSES.values():
        assert set(cls.not_applicable) <= set(RULES)
