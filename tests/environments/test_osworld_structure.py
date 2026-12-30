"""KAN-273 part B: read_controls / act_on_controls on an OSWorld VM. A fake VM, no network, no model."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from operon.agent.structure.backend import RawControl
from operon.core import vault
from operon.environments.osworld import OSWorldExecutor, OSWorldProvider
from operon.environments.osworld_structure import (
    OSWorldStructureBackend,
    StructureUnavailable,
    parse_tree,
)
from operon.executor.tools import ToolExecutor
from operon.models.policy import ActionType, AgentAction

ST = "uri:deskat:state.at-spi.gnome.org"
CO = "uri:deskat:component.at-spi.gnome.org"
VA = "uri:deskat:value.at-spi.gnome.org"


def node(tag, name="", at=(10, 10), size=(100, 40), text="", children="", **states):
    attrs = "".join(f' st:{k}="{v}"' for k, v in states.items())
    return (f'<{tag} name="{name}"{attrs} cp:screencoord="({at[0]}, {at[1]})" cp:size="({size[0]}, {size[1]})">'
            f"{text}{children}</{tag}>")


def tree(*inner):
    return (f'<desktop-frame xmlns:st="{ST}" xmlns:cp="{CO}" xmlns:va="{VA}">'
            f'<application name="gedit">{"".join(inner)}</application></desktop-frame>')


SAMPLE = tree(node("frame", "Doc", at=(0, 0), size=(800, 600), showing="true", children=(
    node("push-button", "Save", at=(20, 10), size=(60, 30), enabled="true", focused="true", showing="true")
    + node("entry", "", at=(20, 60), size=(300, 30), text="hello", enabled="true", showing="true")
    + node("check-box", "Wrap", at=(20, 100), size=(80, 20), checked="true", enabled="true", showing="true")
    + node("push-button", "Hidden", at=(20, 140), size=(60, 30), showing="false")
    + node("push-button", "Flat", at=(20, 140), size=(0, 0), showing="true")
    + node("push-button", "Gone", at=(-500, -500), size=(60, 30), showing="true")
    + node("push-button", "Nope", at=(30, 200), size=(60, 30), enabled="false", showing="true")
    + node("label", "", at=(20, 300), size=(100, 20), text="Status line", enabled="true", showing="true")
    + node("label", "", at=(20, 330), size=(100, 20), showing="true")
    + node("password-text", "Pw", at=(20, 360), size=(100, 20), text="hunter2", enabled="true", showing="true")))
)


def png(w=800, h=600, color=(255, 255, 255)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


class FakeVM:
    def __init__(self, a11y=None, status=200, shot=None):
        self.a11y, self.status, self.shot = a11y, status, shot if shot is not None else png()
        self.commands: list[str] = []

    async def handler(self, request):
        if request.url.path == "/accessibility":
            if self.status != 200:
                return httpx.Response(self.status)
            return httpx.Response(200, json={"AT": self.a11y})
        if request.url.path == "/screenshot":
            return httpx.Response(200, content=self.shot)
        body = json.loads(request.content)
        self.commands.append(body["command"][-1])
        return httpx.Response(200, json={"status": "success", "returncode": 0})


@pytest.fixture
def structure_on(monkeypatch):
    monkeypatch.setenv("OPERON_STRUCTURE", "on")


def make(tmp_path, vm):
    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(vm.handler),
                               post_action_wait_s=0)
    tools = ToolExecutor(executor, (), structure_tools=True)

    async def allow(_action):
        return None  # the loop's per-control gate (KAN-270): nothing blocked

    tools.batch_child_check = allow
    return executor, tools


def call(executor, name, args):
    action = AgentAction(action_type=ActionType.TOOL, tool=name, tool_args=args)
    return asyncio.run(executor.execute(action))


def test_sample_tree_parses_to_expected_controls():
    snap = parse_tree(SAMPLE)
    by_name = {c.name or c.role: c for c in snap.controls}
    assert snap.window.startswith("gedit:Doc#") and not snap.truncated
    save = by_name["Save"]
    assert (save.role, save.bounds, save.states) == ("button", (20, 10, 60, 30), ("focused",))
    assert save.handle == "button|Save|desktop-frame/application[0]/frame[0]/push-button[0]|application:gedit|frame:Doc"
    assert by_name["textbox"].value == "hello"
    assert by_name["Wrap"].role == "checkbox" and by_name["Wrap"].states == ("checked",)
    assert by_name["Nope"].states == ("disabled",)
    assert by_name["Status line"].role == "label"
    assert by_name["Pw"].value is None  # a password's content is never read out
    for dropped in ("Hidden", "Flat", "Gone"):
        assert dropped not in by_name
    assert sum(c.role == "label" for c in snap.controls) == 1  # the unlabelled label is skipped
    assert [c.role for c in snap.controls][-1] == "label"  # interactive first, labelled after
    assert len({c.handle for c in snap.controls}) == len(snap.controls)


def test_absent_enabled_means_disabled_only_for_a_node_with_state_attributes():
    # The real OSWorld serializer writes only present states, all "true": a disabled control omits enabled.
    snap = parse_tree(tree(node("frame", "Doc", at=(0, 0), size=(800, 600), showing="true", children=(
        node("entry", "Locked", at=(10, 10), size=(100, 30), text="x", showing="true", visible="true", focusable="true")
        + node("entry", "Live", at=(10, 60), size=(100, 30), text="y", showing="true", enabled="true")
        + node("entry", "Sens", at=(10, 110), size=(100, 30), text="z", showing="true", sensitive="true")
        + node("push-button", "Off", at=(10, 160), size=(100, 30), showing="true", sensitive="false")))))
    by_name = {c.name: c for c in snap.controls}
    assert by_name["Locked"].states == ("disabled",)
    assert by_name["Live"].states == () and by_name["Sens"].states == ()
    assert by_name["Off"].states == ("disabled",)
    bare = parse_tree('<desktop-frame><application name="a"><push-button name="Plain" '
                      f'xmlns:cp="{CO}" cp:screencoord="(1, 1)" cp:size="(50, 20)"/></application></desktop-frame>')
    assert bare.controls[0].states == ()  # no state attributes at all: unknown, not disabled


def test_screen_size_drops_offscreen_and_cap_sets_truncated():
    wide = tree(*(node("push-button", f"b{i}", at=(i, 0), size=(5, 5), showing="true") for i in range(450)))
    snap = parse_tree(wide)
    assert len(snap.controls) == 400 and snap.truncated
    assert [c.name for c in parse_tree(wide, screen=(100, 100)).controls][-1] == "b97"


@pytest.mark.parametrize("bad", ['<!DOCTYPE x [<!ENTITY a "b">]><r/>', "<r><!ENTITY a 'b'></r>", "<r", "x" * 8_000_001])
def test_unsafe_or_broken_xml_is_refused(bad):
    with pytest.raises(StructureUnavailable):
        parse_tree(bad)


def test_read_controls_lines_through_tool_executor(structure_on, tmp_path):
    vm = FakeVM(SAMPLE)
    _, wrapped = make(tmp_path, vm)
    result = call(wrapped, "read_controls", {})
    assert result.success
    out = result.tool_outputs[0].output
    assert 'a1 button "Save" [focused] (20,10,60,30)' in out.splitlines()
    assert 'a2 textbox value="hello" (20,60,300,30)' in out.splitlines()


def test_act_click_and_type_send_pyautogui_commands(structure_on, tmp_path):
    vm = FakeVM(SAMPLE, shot=png(color=(255, 255, 255)))
    # A busy screen under the click targets, so the servo passes.
    img = Image.effect_noise((800, 600), 80).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    vm.shot = buf.getvalue()
    _, wrapped = make(tmp_path, vm)
    call(wrapped, "read_controls", {})
    result = call(wrapped, "act_on_controls", {"actions": [
        {"id": "a1", "op": "click"}, {"id": "a2", "op": "type", "value": "abc"}]})
    assert result.success, result.detail
    assert "pyautogui.click(50, 25)" in vm.commands[0]
    assert "pyautogui.click(170, 75)" in vm.commands[1] and "pyautogui.write('abc'" in vm.commands[1]


def test_blank_target_is_still_refused_by_the_servo(structure_on, tmp_path):
    vm = FakeVM(SAMPLE, shot=png())  # uniform screen
    executor, wrapped = make(tmp_path, vm)
    call(wrapped, "read_controls", {})
    executor._seen_png = png(color=(0, 0, 0))  # the model saw something else there
    result = call(wrapped, "act_on_controls", {"actions": [{"id": "a1", "op": "click"}]})
    assert not result.success and "visual servo" in result.tool_outputs[0].output
    assert vm.commands == []


def test_kan_469_a_refused_click_on_a_control_is_reported_uncertain(structure_on, tmp_path):
    from operon.agent.structure.backend import UNCERTAIN_ACT_NOTE

    shot = io.BytesIO()
    Image.effect_noise((800, 600), 80).convert("RGB").save(shot, "PNG")
    vm = FakeVM(SAMPLE, shot=shot.getvalue())

    async def handler(request):
        if request.url.path != "/execute":
            return await vm.handler(request)
        return httpx.Response(200, json={"status": "error", "returncode": 1})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    tools = ToolExecutor(executor, (), structure_tools=True)

    async def allow(_action):
        return None

    tools.batch_child_check = allow
    call(tools, "read_controls", {})
    result = call(tools, "act_on_controls", {"actions": [{"id": "a1", "op": "click"}]})

    assert not result.success
    out = result.tool_outputs[0].output
    assert f"a1 click: FAILED - {UNCERTAIN_ACT_NOTE}" in out


@pytest.mark.parametrize("status", [404, 501])
def test_missing_endpoint_is_a_clean_failed_tool_output(structure_on, tmp_path, status):
    _, wrapped = make(tmp_path, FakeVM(status=status))
    result = call(wrapped, "read_controls", {})
    assert not result.success
    assert "no /accessibility endpoint" in result.tool_outputs[0].output


def test_timeout_is_a_clean_failed_tool_output(structure_on, tmp_path):
    async def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(slow))
    result = call(ToolExecutor(executor, (), structure_tools=True), "read_controls", {})
    assert not result.success and "no accessibility tree" in result.tool_outputs[0].output


def test_read_uses_its_own_short_timeout(structure_on, tmp_path):
    seen = {}

    async def handler(request):
        seen["timeout"] = request.extensions["timeout"]
        return httpx.Response(200, json={"AT": ""})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler))
    snap = asyncio.run(OSWorldStructureBackend(executor).read())
    assert snap.controls == () and seen["timeout"]["read"] == 20.0


def test_structure_backend_only_when_enabled(monkeypatch, tmp_path):
    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path)
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    assert executor.structure_backend is None
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    assert isinstance(executor.structure_backend, OSWorldStructureBackend)
    assert executor.structure_backend is executor.structure_backend


def test_build_executor_wraps_for_structure_alone(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_DESKTOP_ARTIFACTS_ROOT", str(tmp_path))
    monkeypatch.setenv("OPERON_TOOLS", "off")
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    executor = OSWorldProvider(url="http://vm:5000").build_executor()
    assert isinstance(executor, ToolExecutor) and executor.structure_runner is not None
    assert executor.structure_backend is not None
    off = call(executor, "read_file", {"path": "x"})
    assert not off.success and "not turned on" in off.tool_outputs[0].output
    monkeypatch.setenv("OPERON_STRUCTURE", "off")
    assert isinstance(OSWorldProvider(url="http://vm:5000").build_executor(), OSWorldExecutor)


def test_build_executor_tools_and_structure_both(monkeypatch, tmp_path):
    from operon.environments.osworld_tools import OSWorldToolRunner

    monkeypatch.setenv("OPERON_DESKTOP_ARTIFACTS_ROOT", str(tmp_path))
    monkeypatch.setenv("OPERON_TOOLS", "on")
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    executor = OSWorldProvider(url="http://vm:5000").build_executor()
    assert isinstance(executor.runner, OSWorldToolRunner) and executor.structure_runner is not None


def test_act_without_bounds_fails(structure_on, tmp_path):
    executor, _ = make(tmp_path, FakeVM())
    result = asyncio.run(OSWorldStructureBackend(executor).act(RawControl("h", "button", "x"), "click", None))
    assert not result.ok


def test_structure_act_keeps_the_last_after_screenshot(structure_on, tmp_path):
    img = Image.effect_noise((800, 600), 80).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    vm = FakeVM(SAMPLE, shot=buf.getvalue())
    _, wrapped = make(tmp_path, vm)
    call(wrapped, "read_controls", {})
    before = set(tmp_path.glob("osworld_after_*.png"))
    result = call(wrapped, "act_on_controls", {"actions": [
        {"id": "a1", "op": "click"}, {"id": "a2", "op": "type", "value": "abc"}]})
    assert result.success, result.detail
    assert result.artifact_path and Path(result.artifact_path).is_file()
    after = set(tmp_path.glob("osworld_after_*.png")) - before
    assert after == {Path(result.artifact_path)}  # the first control's screenshot was removed


def test_a_locked_old_screenshot_does_not_fail_the_control(structure_on, tmp_path, monkeypatch, caplog):
    img = Image.effect_noise((800, 600), 80).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    _, wrapped = make(tmp_path, FakeVM(SAMPLE, shot=buf.getvalue()))
    call(wrapped, "read_controls", {})

    def locked(self, missing_ok=False):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", locked)
    result = call(wrapped, "act_on_controls", {"actions": [
        {"id": "a1", "op": "click"}, {"id": "a2", "op": "type", "value": "abc"}]})

    assert result.success, result.detail
    assert result.artifact_path and Path(result.artifact_path).is_file()
    assert "PermissionError" in caplog.text


def test_full_control_name_reaches_the_gate():
    from operon.agent.structure.runner import ControlRef, control_action

    name = "x" * 201 + "Delete account"
    snap = parse_tree(tree(node("frame", "Doc", at=(0, 0), size=(800, 600), showing="true", children=(
        node("push-button", name, at=(10, 10), size=(100, 30), enabled="true", showing="true")))))
    control = snap.controls[0]
    assert control.name == name
    action = control_action(ControlRef("a1", "click", control.role, control.name))
    assert "Delete account" in (action.text or "") and action.tool_args["name"] == name


def test_true_only_serializer_omits_showing_for_hidden_controls():
    # The real OSWorld serializer writes only present states, all "true": a hidden control has no showing/visible.
    snap = parse_tree(tree(node("frame", "Doc", at=(0, 0), size=(800, 600), showing="true", children=(
        node("push-button", "Gone", at=(10, 10), size=(100, 30), enabled="true", sensitive="true", children=(
            node("push-button", "Inner", at=(10, 10), size=(50, 20), enabled="true", showing="true")))
        + node("push-button", "Shown", at=(10, 60), size=(100, 30), enabled="true", sensitive="true", showing="true")
        + node("push-button", "Vis", at=(10, 110), size=(100, 30), enabled="true", visible="true")))))
    assert sorted(c.name for c in snap.controls) == ["Shown", "Vis"]


def _rows(names, values=None, focus=None):
    values = values or {}
    return tree(node("frame", "Records", at=(0, 0), size=(800, 600), showing="true", children="".join(
        node("panel", n, at=(0, 50 * i), size=(400, 40), showing="true", children=(
            node("entry", "Note", at=(0, 50 * i), size=(100, 30), text=values.get(n, ""), enabled="true",
                 showing="true", **({"focused": "true"} if focus == n else {}))
            + node("push-button", "Delete", at=(200, 50 * i), size=(60, 30), enabled="true", showing="true")))
        for i, n in enumerate(names))))


def test_a_structural_change_changes_the_window_and_the_old_handle_is_stale():
    old = parse_tree(_rows(["A", "B", "C"]))
    new = parse_tree(_rows(["A", "C"]))
    assert old.window != new.window  # the runner reports "window changed" and the model reads again
    deletes = lambda snap: [c.handle for c in snap.controls if c.name == "Delete"]  # noqa: E731
    b_old = deletes(old)[1]
    assert b_old != deletes(new)[1]  # the same position now holds C's button, under a different identity
    assert "panel:B" in b_old and "panel:C" in deletes(new)[1]
    assert parse_tree(_rows(["A", "B", "C"])).window == old.window
    assert parse_tree(_rows(["A", "C", "B"])).window != old.window  # reordered
    assert parse_tree(_rows(["A", "B", "Z"])).window != old.window  # renamed


def test_a_value_or_focus_change_keeps_the_window():
    base = parse_tree(_rows(["A", "B"])).window
    assert parse_tree(_rows(["A", "B"], values={"A": "typed"})).window == base
    assert parse_tree(_rows(["A", "B"], focus="B")).window == base


def _two_frames(active_first=True, popup=""):
    first = dict(active="true") if active_first else {}
    second = {} if active_first else dict(active="true")
    return tree(
        node("frame", "Front", at=(0, 0), size=(800, 600), showing="true", **first, children=(
            node("push-button", "Front OK", at=(100, 100), size=(60, 30), enabled="true", showing="true"))),
        node("frame", "Back", at=(0, 0), size=(800, 600), showing="true", **second, children=(
            node("push-button", "Back OK", at=(100, 100), size=(60, 30), enabled="true", showing="true"))),
        node("frame", "Side", at=(900, 0), size=(300, 300), showing="true", children=(
            node("push-button", "Side OK", at=(950, 50), size=(60, 30), enabled="true", showing="true"))),
        popup,
    )


def test_a_control_covered_by_the_active_window_is_not_listed():
    names = [c.name for c in parse_tree(_two_frames()).controls]
    assert "Front OK" in names and "Side OK" in names
    assert "Back OK" not in names  # same pixels as Front OK: a click there lands in the active window


def test_a_popup_window_over_the_active_window_is_still_listed():
    popup = node("window", "", at=(120, 120), size=(200, 100), showing="true", children=(
        node("menu-item", "Copy", at=(130, 130), size=(80, 20), enabled="true", showing="true")))
    assert "Copy" in [c.name for c in parse_tree(_two_frames(popup=popup)).controls]


def test_bringing_another_window_forward_makes_old_handles_stale():
    before, after = parse_tree(_two_frames(True)), parse_tree(_two_frames(False))
    assert before.window != after.window
    assert [c.name for c in after.controls if c.name.endswith("OK")] == ["Back OK", "Side OK"]


@pytest.mark.parametrize("role", ["button", "checkbox", "label", "menuitem", "combobox"])
def test_type_on_a_control_that_is_not_a_text_field_sends_nothing(structure_on, tmp_path, role):
    vm = FakeVM(SAMPLE)
    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(vm.handler))
    control = RawControl(handle="h", role=role, name="Send", value=None, states=(), bounds=(10, 10, 60, 30))
    result = asyncio.run(OSWorldStructureBackend(executor).act(control, "type", "hello"))
    assert not result.ok and "not an editable field" in result.note
    assert vm.commands == []


def test_an_editable_text_node_is_a_text_field_and_a_read_only_one_is_not():
    snapshot = parse_tree(tree(node("frame", "Doc", at=(0, 0), size=(800, 600), showing="true", children=(
        node("text", "Body", at=(20, 60), size=(300, 30), text="draft", editable="true", enabled="true", showing="true")
        + node("text", "Caption", at=(20, 120), size=(300, 30), text="fixed", enabled="true", showing="true")))))
    by_name = {c.name: c for c in snapshot.controls}
    assert by_name["Body"].role == "textbox" and by_name["Body"].value == "draft"
    assert "Caption" not in by_name


def test_type_text_longer_than_the_act_timeout_allows_sends_nothing(structure_on, tmp_path):
    vm = FakeVM(SAMPLE)
    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(vm.handler))
    control = RawControl(handle="h", role="textbox", name="Body", value=None, states=(), bounds=(10, 10, 60, 30))
    result = asyncio.run(OSWorldStructureBackend(executor).act(control, "type", "x" * 1000))
    assert not result.ok and "too long" in result.note
    assert vm.commands == []


def test_the_type_limit_fits_inside_the_act_timeout():
    from operon.agent.structure.runner import ACT_TIMEOUT_S
    from operon.environments.osworld import type_seconds
    from operon.environments.osworld_structure import TYPE_LIMIT_S

    assert TYPE_LIMIT_S < ACT_TIMEOUT_S
    assert type_seconds("x" * 1000) > ACT_TIMEOUT_S  # the case Codex found: ~1,000 characters outlast it
    assert type_seconds("hello world") < TYPE_LIMIT_S


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_typing_a_short_text_with_a_lost_reply_keeps_the_may_have_acted_warning(structure_on, tmp_path, monkeypatch):
    # KAN-439: the runner takes a short typed value out of the note, which dropped "may have partly run".
    from operon.agent.structure.backend import UNCERTAIN_ACT_NOTE

    shot = io.BytesIO()
    Image.effect_noise((800, 600), 80).convert("RGB").save(shot, "PNG")

    def typed(value: str, *replies) -> str:
        """The tool output of typing ``value``; each VM command takes the next reply."""
        vm = FakeVM(SAMPLE, shot=shot.getvalue())
        queue = list(replies)

        async def handler(request):
            if request.url.path != "/execute":
                return await vm.handler(request)
            reply = queue.pop(0)
            if reply is not None:
                raise reply("lost", request=request)
            return httpx.Response(200, json={"status": "success", "returncode": 0})

        executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                                   post_action_wait_s=0)
        tools = ToolExecutor(executor, (), structure_tools=True)

        async def allow(_action):
            return None

        tools.batch_child_check = allow
        call(tools, "read_controls", {})
        result = call(tools, "act_on_controls", {"actions": [{"id": "a2", "op": "type", "value": value}]})
        assert not result.success
        return result.tool_outputs[0].output

    assert f"a2 type: FAILED - {UNCERTAIN_ACT_NOTE}" in typed("ab", httpx.ReadTimeout)
    assert UNCERTAIN_ACT_NOTE not in typed("ab", httpx.ConnectError)  # never reached the VM
    # A text stopped after a confirmed prefix says how far it got instead. The act limit keeps a text to one
    # command today, so the budgets are changed here to make it two.
    monkeypatch.setattr("operon.environments.osworld._TYPE_BUDGET_S", 2.5)
    monkeypatch.setattr("operon.environments.osworld_structure.TYPE_LIMIT_S", 1000.0)
    stopped = typed("long text " * 30, None, httpx.ConnectError)
    assert "after typing at least" in stopped and UNCERTAIN_ACT_NOTE not in stopped


def test_a_long_or_padded_field_value_leaves_no_secret_fragment(tmp_path, structure_on, monkeypatch):
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    long_secret, short_secret = "Zq7" + "x" * 237, "Qm4" + "Rt8wk" * 3
    vault.set_secret("long", long_secret)
    vault.set_secret("short", short_secret)
    fields = (("Long", long_secret), ("Padded", " " * 190 + short_secret), ("Plain", "  hello   there "))
    xml = tree(node("frame", "Doc", at=(0, 0), size=(800, 600), showing="true", children="".join(
        node("entry", name, at=(20, 60 * i), size=(300, 30), text=text, enabled="true", showing="true")
        for i, (name, text) in enumerate(fields, start=1))))
    executor, tools = make(tmp_path, FakeVM(xml))

    shown = call(tools, "read_controls", {}).tool_outputs[0].output

    assert "Zq7" not in shown and "xxxx" not in shown and "Qm4" not in shown
    assert 'textbox "Plain" value="hello there"' in shown
