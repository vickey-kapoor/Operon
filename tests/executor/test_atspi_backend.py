"""Linux accessibility-tree backend (KAN-272): offline, no screen, no AT-SPI."""

from __future__ import annotations

import asyncio
import itertools
import json
import sys
import textwrap
from pathlib import Path

import pytest

from operon.agent.structure.backend import UNCERTAIN_ACT_NOTE, RawControl
from operon.executor import atspi_backend, atspi_helper
from operon.executor.atspi_backend import LinuxAtspiBackend
from operon.executor.linux_desktop import LinuxDesktopExecutor

SHOWN = {"showing", "visible", "enabled"}


_IDS = itertools.count(1)


class FakeNode:
    def __init__(self, role="", name="", states=None, kids=(), value=None, bounds=(1, 2, 3, 4), options=()):
        self._ident = f":1.0/obj/{next(_IDS)}"  # the object's own identity, like bus name + object path
        self._role, self._name = role, name
        self._states = set(SHOWN if states is None else states)
        self._kids = list(kids)
        self._value, self._bounds, self._options = value, bounds, options
        self.calls: list[tuple] = []

    def ident(self): return self._ident
    def raw_role(self): return self._role
    def name(self): return self._name
    def children(self): return self._kids
    def states(self): return self._states
    def bounds(self): return self._bounds
    def value(self): return self._value
    def options(self): return self._options

    def click(self):
        self.calls.append(("click",))
        return True

    def type_text(self, v):
        self.calls.append(("type", v))
        return True

    def select(self, v):
        self.calls.append(("select", v))
        return True


def _window(*kids):
    return FakeNode("frame", "Win", states=SHOWN | {"active"}, kids=kids)


def _root(*windows):
    return FakeNode("", "", kids=[FakeNode("application", "App", kids=list(windows))])


# ── pure helper functions ─────────────────────────────────────────


def test_collect_keeps_visible_controls_and_builds_handles():
    hidden = FakeNode("push-button", "Hidden", states={"enabled"})
    win = _window(
        FakeNode("push-button", "Save", states=SHOWN | {"focused"}),
        hidden,
        FakeNode("label", "Just text"),
        FakeNode("check-box", "Agree", states=SHOWN | {"checked"}),
        FakeNode("push-button", "Off", states={"showing", "visible"}),
    )
    controls, truncated = atspi_helper.collect_controls(win, [0, 0])
    assert not truncated
    assert [c["name"] for c in controls] == ["Save", "Agree", "Off"]
    assert controls[0]["handle"] == f"{win.children()[0].ident()}|button|Save"
    assert controls[0]["states"] == ["focused"]
    assert controls[1]["role"] == "checkbox" and "checked" in controls[1]["states"]
    assert "disabled" in controls[2]["states"]
    assert controls[0]["bounds"] == [1, 2, 3, 4]


def test_collect_caps_and_sets_truncated():
    win = _window(*[FakeNode("push-button", f"b{i}") for i in range(atspi_helper.MAX_CONTROLS + 5)])
    controls, truncated = atspi_helper.collect_controls(win, [0, 0])
    assert len(controls) == atspi_helper.MAX_CONTROLS and truncated
    small, trunc2 = atspi_helper.collect_controls(win, [0, 0], cap=3)
    assert len(small) == 3 and trunc2


def test_password_value_is_never_reported():
    win = _window(
        FakeNode("password-text", "Password", value="hunter2", states=SHOWN | {"editable"}),
        FakeNode("entry", "User", value="bob", states=SHOWN | {"editable"}),
    )
    controls, _ = atspi_helper.collect_controls(win, [0, 0])
    assert controls[0]["value"] is None and "hunter2" not in json.dumps(controls)
    assert controls[1]["value"] == "bob"


def test_unnamed_cell_dropped_named_kept_and_combo_options():
    win = _window(
        FakeNode("table-cell", ""), FakeNode("table-cell", "A1"),
        FakeNode("combo-box", "Size", options=("S", "M")),
    )
    controls, _ = atspi_helper.collect_controls(win, [0, 0])
    assert [c["name"] for c in controls] == ["A1", "Size"]
    assert controls[1]["options"] == ["S", "M"]


def test_handle_is_stable_across_two_reads():
    root = _root(_window(FakeNode("push-button", "Save"), FakeNode("link", "Docs")))
    a = atspi_helper.read_snapshot(root)
    b = atspi_helper.read_snapshot(root)
    assert a == b
    assert a["window"] == "App | Win | 0/0"


def test_read_with_no_window_is_the_no_tree_snapshot():
    snap = atspi_helper.read_snapshot(_root())
    assert snap["window"] == "no-accessibility-tree" and snap["controls"] == []


def test_active_window_preferred_then_first_showing():
    other = FakeNode("frame", "Other", kids=[FakeNode("push-button", "X")])
    active = _window(FakeNode("push-button", "Y"))
    snap = atspi_helper.read_snapshot(_root(other, active))
    assert snap["controls"][0]["name"] == "Y"
    snap = atspi_helper.read_snapshot(_root(other))
    assert snap["controls"][0]["name"] == "X"


def test_perform_acts_and_refuses_on_mismatch():
    btn = FakeNode("push-button", "Save")
    root = _root(_window(btn))
    h = btn.ident()
    assert atspi_helper.perform(root, f"{h}|button|Save", "click", None)["ok"]
    assert btn.calls == [("click",)]
    assert atspi_helper.perform(root, f"{h}|button|Save", "type", "hi")["ok"]
    assert atspi_helper.perform(root, f"{h}|button|Save", "select", "M")["ok"]
    assert btn.calls[-1] == ("select", "M")
    for bad in (f"{h}|button|Cancel", f"{h}|link|Save", ":1.0/obj/99999|button|Save", "junk", "|button|Save"):
        res = atspi_helper.perform(root, bad, "click", None)
        assert res["ok"] is False and res["note"]
    assert len(btn.calls) == 3  # refusals did nothing


def test_a_handle_follows_its_control_when_rows_move_or_go():
    # Codex on #467: position-based handles pointed at another identical "Delete" after a row went.
    first, second, third = (FakeNode("push-button", "Delete") for _ in range(3))
    win = _window(first, second, third)
    root = _root(win)
    handle_second = atspi_helper.read_snapshot(root)["controls"][1]["handle"]
    win._kids.remove(first)  # the first row is deleted: the others shift up one place
    assert atspi_helper.perform(root, handle_second, "click", None)["ok"]
    assert second.calls == [("click",)] and third.calls == [] and first.calls == []
    win._kids.remove(second)  # now the target itself is gone: refuse, never click a look-alike
    res = atspi_helper.perform(root, handle_second, "click", None)
    assert res["ok"] is False and res["note"] == "the control is gone"
    assert third.calls == []


# ── backend over a fake helper process ────────────────────────────


def _fake_helper(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "helper.py"
    script.write_text(textwrap.dedent(body))
    return [sys.executable, str(script)]


GOOD = """
    import json, sys
    if sys.argv[1] == "read":
        print(json.dumps({"window": "App | Win | 0/0", "truncated": True, "controls": [
            {"handle": "0/0/1|button|Save", "role": "button", "name": "Save", "value": None,
             "states": ["focused"], "bounds": [10, 20, 30, 40], "options": []},
            {"handle": "0/0/2|combobox|Size", "role": "combobox", "name": "Size", "value": "M",
             "states": [], "bounds": None, "options": ["S", "M"]}]}))
    else:
        print(json.dumps({"ok": sys.argv[3] == "click", "note": "did " + sys.argv[3]}))
"""


def test_read_parses_json_into_raw_controls(tmp_path):
    snap = asyncio.run(LinuxAtspiBackend(_fake_helper(tmp_path, GOOD)).read())
    assert snap.window == "App | Win | 0/0" and snap.truncated
    assert snap.controls[0] == RawControl(
        handle="0/0/1|button|Save", role="button", name="Save", value=None,
        states=("focused",), bounds=(10, 20, 30, 40), options=(),
    )
    assert snap.controls[1].options == ("S", "M") and snap.controls[1].bounds is None


@pytest.mark.parametrize(
    "body",
    [
        "import json; print(json.dumps({'window':'x','controls':[],'error':'no tree'}))",
        "import sys; sys.exit(3)",
        "print('not json at all')",
        "print('[1, 2]')",
        "import json; print(json.dumps({'window':'w','controls':[{'role':'button'}]}))",
    ],
)
def test_failures_give_the_empty_snapshot(tmp_path, body):
    snap = asyncio.run(LinuxAtspiBackend(_fake_helper(tmp_path, body)).read())
    assert snap.window == "no-accessibility-tree" and snap.controls == () and not snap.truncated


def test_missing_helper_gives_the_empty_snapshot():
    snap = asyncio.run(LinuxAtspiBackend(["/nonexistent/helper-xyz"]).read())
    assert snap.window == "no-accessibility-tree"


def test_timeout_kills_the_helper_and_gives_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(atspi_backend, "TIMEOUT_S", 0.5)
    cmd = _fake_helper(tmp_path, "import time; time.sleep(30)")
    snap = asyncio.run(LinuxAtspiBackend(cmd).read())
    assert snap.window == "no-accessibility-tree"


def test_act_result_and_failure_note(tmp_path):
    backend = LinuxAtspiBackend(_fake_helper(tmp_path, GOOD))
    ctl = RawControl("0/0/1|button|Save", "button", "Save")
    ok = asyncio.run(backend.act(ctl, "click", None))
    assert ok.ok and ok.note == "did click"
    bad = asyncio.run(backend.act(ctl, "type", "hi"))
    assert bad.ok is False and bad.note == "did type"
    crashed = asyncio.run(LinuxAtspiBackend(_fake_helper(tmp_path, "raise SystemExit(1)")).act(ctl, "click", None))
    assert crashed.ok is False and "may have been acted on" in crashed.note


def test_password_value_absent_end_to_end(tmp_path):
    """A helper that follows the contract never sends a password; the backend adds none."""
    win = _window(FakeNode("password-text", "Pw", value="secret-pw", states=SHOWN | {"editable"}))
    data = atspi_helper.read_snapshot(_root(win))
    body = f"import json; print(json.dumps({data!r}))"
    snap = asyncio.run(LinuxAtspiBackend(_fake_helper(tmp_path, body)).read())
    assert snap.controls[0].value is None


# ── executor wiring ───────────────────────────────────────────────


def test_executor_structure_backend_follows_the_setting(monkeypatch):
    from operon.core.settings import get_settings

    ex = LinuxDesktopExecutor.__new__(LinuxDesktopExecutor)
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    get_settings.cache_clear() if hasattr(get_settings, "cache_clear") else None
    assert ex.structure_backend is None
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    get_settings.cache_clear() if hasattr(get_settings, "cache_clear") else None
    backend = ex.structure_backend
    assert isinstance(backend, LinuxAtspiBackend)
    assert ex.structure_backend is backend
    get_settings.cache_clear() if hasattr(get_settings, "cache_clear") else None


def test_without_an_active_window_the_window_with_controls_wins_over_an_empty_one():
    # CI (KAN-272): no window was active, and the window manager's empty window came first.
    wm = FakeNode("frame", "", states=SHOWN, kids=[])
    app = FakeNode("frame", "Calc", states=SHOWN, kids=[FakeNode("push-button", "7")])
    root = FakeNode("", "", kids=[
        FakeNode("application", "xfwm4", kids=[wm]),
        FakeNode("application", "galculator", kids=[app]),
    ])
    snap = atspi_helper.read_snapshot(root)
    assert [c["name"] for c in snap["controls"]] == ["7"]


def test_a_window_manager_window_that_is_also_active_does_not_hide_the_app():
    # CI (KAN-272): xfwm4's own window was "active" and came first, galculator's was too.
    wm = FakeNode("frame", "", states=SHOWN | {"active"}, kids=[])
    app = _window(FakeNode("push-button", "7"))
    root = FakeNode("", "", kids=[
        FakeNode("application", "xfwm4", kids=[wm]),
        FakeNode("application", "galculator", kids=[app]),
    ])
    assert [c["name"] for c in atspi_helper.read_snapshot(root)["controls"]] == ["7"]


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_a_cancelled_call_kills_the_helper(tmp_path):
    # Codex on #467: a stop cancels the await; the helper (maybe mid-act) must not outlive it.
    pidfile = tmp_path / "pid"
    body = f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    cmd = _fake_helper(tmp_path, body)

    async def go() -> int:
        task = asyncio.ensure_future(LinuxAtspiBackend(cmd).act(RawControl("h|button|x", "button", "x"), "click", None))
        for _ in range(100):
            await asyncio.sleep(0.05)
            if pidfile.exists() and pidfile.read_text():
                break
        pid = int(pidfile.read_text())
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return pid

    pid = asyncio.run(go())

    def dead() -> bool:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            return True
        return state == "Z"

    import time
    for _ in range(40):
        if dead():
            break
        time.sleep(0.05)
    assert dead()


def test_the_helper_never_clicks_with_the_mouse():
    # A mouse click from the helper would skip the desktop click gate (visual servo): Codex on #467.
    assert "generate_mouse_event" not in Path(atspi_helper.__file__).read_text()


def test_a_timed_out_act_is_an_uncertain_outcome_not_a_plain_failure(tmp_path, monkeypatch):
    # Codex on #467: the runner says "outcome uncertain, check the screen" only for a TimeoutError.
    monkeypatch.setattr(atspi_backend, "TIMEOUT_S", 0.5)
    cmd = _fake_helper(tmp_path, "import time; time.sleep(30)")
    with pytest.raises(TimeoutError):
        asyncio.run(LinuxAtspiBackend(cmd).act(RawControl("h|button|x", "button", "x"), "click", None))


# ── KAN-435: did the act run? ─────────────────────────────────────

_NOT_RUN_WORDS = ("refused", "nothing was", "changed since", "no longer", "not available")
_CTL = RawControl("h|button|x", "button", "x")


def _may_have_acted(note: str) -> bool:
    return "may have been acted on" in note and not any(word in note.lower() for word in _NOT_RUN_WORDS)


def test_a_helper_that_never_started_sent_nothing():
    res = asyncio.run(LinuxAtspiBackend(["/nonexistent/helper-xyz"]).act(_CTL, "click", None))
    assert not res.ok and res.note == "the accessibility helper did not start; nothing was sent"


@pytest.mark.parametrize(
    "body",
    [
        "import sys; sys.exit(3)",
        "print('not json at all')",
        "print('[1, 2]')",
        "import json; print(json.dumps({'note': 'x'}))",
        "import os, signal; os.kill(os.getpid(), signal.SIGTERM)",
    ],
    ids=["exit", "garbage", "a_list", "no_ok", "killed"],
)
def test_a_helper_that_ran_and_gave_no_answer_may_have_acted(tmp_path, body):
    res = asyncio.run(LinuxAtspiBackend(_fake_helper(tmp_path, body)).act(_CTL, "click", None))
    assert not res.ok and res.uncertain and res.note == UNCERTAIN_ACT_NOTE and _may_have_acted(res.note)


def test_the_helpers_uncertain_answer_reaches_the_backend_result(tmp_path):
    body = "import json; print(json.dumps({'ok': False, 'uncertain': True, 'note': 'typed M'}))"
    res = asyncio.run(LinuxAtspiBackend(_fake_helper(tmp_path, body)).act(_CTL, "type", "M"))
    assert not res.ok and res.uncertain and res.note == UNCERTAIN_ACT_NOTE


def test_an_uncertain_act_is_not_read_as_refused(tmp_path):
    from operon.agent.channels import structure_problems
    from operon.models.execution import ExecutedAction, ToolOutput
    from operon.models.policy import ActionType, AgentAction

    res = asyncio.run(LinuxAtspiBackend(_fake_helper(tmp_path, "raise SystemExit(1)")).act(_CTL, "click", None))
    output = ToolOutput(tool="act_on_controls", ok=False, output=f"a1 click: FAILED - {res.note}")
    executed = ExecutedAction(
        action=AgentAction(action_type=ActionType.TOOL, tool="act_on_controls", tool_args={}),
        success=False, detail=output.output, tool_outputs=[output],
    )
    assert structure_problems(executed) == {"failed": 1}


class _RaisingNode(FakeNode):
    def click(self):
        raise atspi_helper.MayHaveActed

    def type_text(self, v):
        raise atspi_helper.MayHaveActed

    def select(self, v):
        raise atspi_helper.MayHaveActed


def _lossy_atspi():
    """A stand-in for gi's Atspi whose acting calls lose their reply."""
    from unittest.mock import MagicMock

    atspi = MagicMock()
    for call in (atspi.Action.do_action, atspi.EditableText.set_text_contents, atspi.Selection.select_child):
        call.side_effect = RuntimeError("D-Bus reply lost")
    return atspi


@pytest.mark.parametrize(("op", "value"), [("click", None), ("type", "hi"), ("select", "M")])
def test_an_acting_call_that_fails_may_have_acted(op, value):
    node = _RaisingNode("push-button", "Save")
    res = atspi_helper.perform(_root(_window(node)), f"{node.ident()}|button|Save", op, value)
    assert res["ok"] is False and res["uncertain"] is True and _may_have_acted(res["note"])


@pytest.mark.parametrize(("method", "args"), [("click", ()), ("type_text", ("hi",)), ("select", ("M",))])
@pytest.mark.parametrize("with_selection", [True, False])
def test_the_real_adapter_raises_only_after_the_acting_call(method, args, with_selection):
    from unittest.mock import MagicMock

    node_cls = atspi_helper._make_adapter(_lossy_atspi())
    option = MagicMock()
    option.get_role.return_value.value_nick = "menu-item"
    option.get_name.return_value = "M"
    option.get_child_count.return_value = 0
    option.get_action_iface.return_value.get_n_actions.return_value = 1
    if not with_selection:
        option.get_parent.return_value.get_selection_iface.return_value = None
    acc = MagicMock()
    acc.get_child_count.return_value = 1
    acc.get_child_at_index.return_value = option
    acc.get_action_iface.return_value.get_n_actions.return_value = 1
    with pytest.raises(atspi_helper.MayHaveActed):
        getattr(node_cls(acc), method)(*args)


@pytest.mark.parametrize(("method", "args"), [("click", ()), ("type_text", ("hi",)), ("select", ("M",))])
def test_an_error_before_the_acting_call_is_still_a_plain_no(method, args):
    from unittest.mock import MagicMock

    node_cls = atspi_helper._make_adapter(MagicMock())
    acc = MagicMock()
    acc.get_action_iface.side_effect = RuntimeError("gone")
    acc.get_editable_text_iface.side_effect = RuntimeError("gone")
    acc.get_child_count.side_effect = RuntimeError("gone")
    assert getattr(node_cls(acc), method)(*args) is False
