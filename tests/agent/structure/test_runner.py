"""StructureRunner (KAN-270): ids, formatting, re-lookup before every act, no typed text in results."""

from __future__ import annotations

from operon.agent.structure.backend import RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.agent.structure.runner import (
    ControlRef,
    StructureRunner,
    control_action,
    is_control_action,
)

SAVE = RawControl("h-save", "button", "Save", states=("focused",), bounds=(10, 20, 30, 40))
NAME = RawControl("h-name", "textbox", "Name", value="Ada")
OFF = RawControl("h-off", "button", "Greyed", states=("disabled",))
PICK = RawControl("h-pick", "combobox", "Colour", options=("red", "green"))


def _runner(backend: FakeStructureBackend | None) -> StructureRunner:
    return StructureRunner(lambda: backend)


def _act(*items: dict) -> dict:
    return {"actions": list(items)}


async def test_read_assigns_ids_in_order_and_formats_each_line() -> None:
    runner = _runner(FakeStructureBackend([SAVE, NAME, PICK]))
    out = await runner.run("read_controls", {})
    assert out.ok
    lines = out.output.splitlines()
    assert lines[0] == 'a1 button "Save" [focused] (10,20,30,40)'
    assert lines[1] == 'a2 textbox "Name" value="Ada"'
    assert lines[2] == 'a3 combobox "Colour" options: red | green'


async def test_password_values_are_not_shown() -> None:
    secret = RawControl("h-pw", "password textbox", "Password", value="hunter2")
    out = await _runner(FakeStructureBackend([secret])).run("read_controls", {})
    assert "hunter2" not in out.output


async def test_read_is_cut_at_max_controls_with_a_note() -> None:
    many = [RawControl(f"h{i}", "button", f"B{i}") for i in range(10)]
    out = await _runner(FakeStructureBackend(many)).run("read_controls", {"max_controls": 3})
    assert out.output.count("\n") == 3 and "a3 button" in out.output and "a4 " not in out.output
    assert "cut: 7 more" in out.output


async def test_read_bounds_max_controls() -> None:
    many = [RawControl(f"h{i}", "button", f"B{i}") for i in range(500)]
    out = await _runner(FakeStructureBackend(many)).run("read_controls", {"max_controls": 10_000})
    assert "a400 " in out.output and "a401 " not in out.output
    bad = await _runner(FakeStructureBackend(many)).run("read_controls", {"max_controls": 0})
    assert not bad.ok


async def test_an_empty_tree_is_an_ok_answer_that_points_at_the_pixels() -> None:
    out = await _runner(FakeStructureBackend([])).run("read_controls", {})
    assert out.ok and "No controls found" in out.output and "screenshot" in out.output


async def test_no_backend_means_not_available_for_both_tools() -> None:
    runner = _runner(None)
    for name, args in (("read_controls", {}), ("act_on_controls", _act({"id": "a1", "op": "click"}))):
        out = await runner.run(name, args)
        assert not out.ok and "not available on this screen" in out.output


async def test_act_needs_a_read_first_and_validates_the_list() -> None:
    backend = FakeStructureBackend([SAVE])
    runner = _runner(backend)
    first = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert not first.ok and "read_controls" in first.output
    await runner.run("read_controls", {})
    for args in (
        {},
        {"actions": []},
        {"actions": [{"id": "a1", "op": "click"}] * 21},
        _act({"id": 1, "op": "click"}),
        _act({"id": "a1", "op": "drag"}),
        _act({"id": "a1", "op": "type"}),
        _act({"id": "a1", "op": "type", "value": 5}),
        _act({"id": "a9", "op": "click"}),
    ):
        out = await runner.run("act_on_controls", args)
        assert not out.ok, args
    assert backend.acts == []


async def test_act_clicks_and_types_and_never_echoes_typed_text() -> None:
    backend = FakeStructureBackend([SAVE, NAME])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    typed = "my private text"
    out = await runner.run("act_on_controls", _act({"id": "a2", "op": "type", "value": typed}, {"id": "a1", "op": "click"}))
    assert out.ok
    assert [(c.handle, op, value) for c, op, value in backend.acts] == [("h-name", "type", typed), ("h-save", "click", None)]
    assert "a2 type: ok" in out.output and "a1 click: ok" in out.output
    assert typed not in out.output


async def test_a_note_that_contains_the_typed_text_is_scrubbed() -> None:
    class Echo(FakeStructureBackend):
        async def act(self, control, op, value):
            result = await super().act(control, op, value)
            return type(result)(True, f"typed {value}")

    backend = Echo([NAME])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "type", "value": "s3cr3t-value"}))
    assert "s3cr3t-value" not in out.output


async def test_a_secret_placeholder_is_refused_before_anything_is_sent() -> None:
    backend = FakeStructureBackend([NAME, SAVE])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    out = await runner.run(
        "act_on_controls", _act({"id": "a2", "op": "click"}, {"id": "a1", "op": "type", "value": "{{secret:BANK}}"})
    )
    assert not out.ok and "secret placeholder" in out.output
    assert backend.acts == []


async def test_a_changed_window_is_refused_with_nothing_sent() -> None:
    backend = FakeStructureBackend([SAVE])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    backend.window = "another-window"
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert not out.ok and "window changed" in out.output and "read_controls" in out.output
    assert backend.acts == []
    # the next call is refused too until the model reads again
    again = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert not again.ok and backend.acts == []
    await runner.run("read_controls", {})
    assert (await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))).ok


async def test_a_missing_or_ambiguous_handle_is_refused() -> None:
    backend = FakeStructureBackend([SAVE, NAME])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    backend.controls = [NAME]
    gone = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert not gone.ok and "no longer on the screen" in gone.output
    backend.controls = [SAVE, SAVE, NAME]
    twice = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert not twice.ok and "more than one" in twice.output
    assert backend.acts == []


async def test_a_disabled_control_is_refused() -> None:
    backend = FakeStructureBackend([OFF])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert not out.ok and "disabled" in out.output and backend.acts == []


async def test_it_stops_at_the_first_failure_and_says_what_ran() -> None:
    backend = FakeStructureBackend([SAVE, NAME, PICK])
    backend.fail("h-name")
    runner = _runner(backend)
    await runner.run("read_controls", {})
    out = await runner.run(
        "act_on_controls",
        _act({"id": "a1", "op": "click"}, {"id": "a2", "op": "type", "value": "x"}, {"id": "a3", "op": "select", "value": "red"}),
    )
    assert not out.ok
    assert "a1 click: ok" in out.output and "a2 type: FAILED" in out.output and "Not run: a3" in out.output
    assert [c.handle for c, _o, _v in backend.acts] == ["h-save", "h-name"]


async def test_ids_stay_valid_when_the_window_is_unchanged_and_go_stale_when_it_changes() -> None:
    backend = FakeStructureBackend([SAVE])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    first = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert "Window changed: no" in first.output
    assert (await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))).ok

    class Opens(FakeStructureBackend):
        async def act(self, control, op, value):
            self.window = "dialog"
            return await super().act(control, op, value)

    opener = Opens([SAVE])
    runner = _runner(opener)
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert out.ok and "Window changed: yes" in out.output and "read_controls again" in out.output
    stale = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert not stale.ok and "read_controls" in stale.output


async def test_the_gate_is_asked_for_every_control_with_its_label_and_can_stop_the_call() -> None:
    backend = FakeStructureBackend([SAVE, NAME])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    asked: list[ControlRef] = []

    async def gate(ref: ControlRef) -> str | None:
        asked.append(ref)
        return "blocked by test" if ref.name == "Name" else None

    out = await runner.run(
        "act_on_controls", _act({"id": "a1", "op": "click"}, {"id": "a2", "op": "type", "value": "v"}), gate=gate
    )
    assert [(r.id, r.op, r.role, r.name) for r in asked] == [("a1", "click", "button", "Save"), ("a2", "type", "textbox", "Name")]
    assert not out.ok and "blocked by test" in out.output and [c.handle for c, _o, _v in backend.acts] == ["h-save"]


async def test_the_gate_sees_the_label_as_the_backend_reports_it_now() -> None:
    backend = FakeStructureBackend([SAVE])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    backend.controls = [RawControl("h-save", "button", "Delete account")]
    seen: list[str] = []

    async def gate(ref: ControlRef) -> str | None:
        seen.append(ref.name)
        return None

    await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}), gate=gate)
    assert seen == ["Delete account"]


def test_control_action_names_the_control_but_never_the_typed_value() -> None:
    action = control_action(ControlRef("a12", "click", "button", "Delete account"))
    assert action.text == 'act_on_controls: click a12 button "Delete account"'
    assert is_control_action(action)
    assert not is_control_action(action.model_copy(update={"tool_args": {"actions": []}}))


async def test_an_exception_on_one_item_keeps_earlier_lines_and_hides_the_typed_value() -> None:
    class Boom(FakeStructureBackend):
        async def act(self, control, op, value):
            if op == "type":
                raise RuntimeError(f"driver choked on {value}")
            return await super().act(control, op, value)

    backend = Boom([SAVE, NAME, PICK])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    reads = backend.reads
    out = await runner.run(
        "act_on_controls",
        _act({"id": "a1", "op": "click"}, {"id": "a2", "op": "type", "value": "s3cr3t-value"}, {"id": "a3", "op": "select", "value": "red"}),
    )
    assert not out.ok
    assert "a1 click: ok" in out.output and "a2 type: FAILED" in out.output and "Not run: a3" in out.output
    assert "s3cr3t-value" not in out.output
    assert "Window changed" in out.output  # the refresh still ran
    assert backend.reads > reads


async def _scrubbed_outputs(value: str, note: str | None, raises: bool) -> str:
    class Echo(FakeStructureBackend):
        async def act(self, control, op, val):
            if raises:
                raise RuntimeError(f"backend choked on {val}")
            result = await super().act(control, op, val)
            return type(result)(True, f"typed {val}")

    runner = _runner(Echo([NAME]))
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "type", "value": value}))
    return out.output


async def test_a_multiline_or_long_typed_value_never_survives_scrubbing() -> None:
    multiline = "first-line\nsecond-line"
    long_value = "tok" + "".join(chr(97 + i % 26) for i in range(400))
    for value in (multiline, long_value):
        for raises in (False, True):
            output = await _scrubbed_outputs(value, None, raises)
            for piece in value.split("\n"):
                assert piece not in output
            assert value[:8] not in output
            assert " ".join(value.split()) not in output
            assert "[text]" in output


def test_control_action_keeps_the_full_label_for_the_gates() -> None:
    name = "x" * 100 + " Delete account"
    action = control_action(ControlRef("a1", "click", "button", name))
    assert action.tool_args is not None and action.tool_args["name"] == name
    assert "Delete account" in (action.text or "")
