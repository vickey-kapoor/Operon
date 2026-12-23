"""StructureRunner (KAN-270): ids, formatting, re-lookup before every act, no typed text in results."""

from __future__ import annotations

import asyncio
import random
import string

import pytest

from operon.agent.structure import runner as runner_mod
from operon.agent.structure.backend import UNCERTAIN_ACT_NOTE, ActResult, RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.agent.structure.runner import (
    ControlRef,
    StructureRunner,
    control_action,
    is_control_action,
)
from operon.core import vault
from operon.models.policy import ActionType, AgentAction

SAVE = RawControl("h-save", "button", "Save", states=("focused",), bounds=(10, 20, 30, 40))
NAME = RawControl("h-name", "textbox", "Name", value="Ada")
OFF = RawControl("h-off", "button", "Greyed", states=("disabled",))
PICK = RawControl("h-pick", "combobox", "Colour", options=("red", "green"))


async def _allow(_ref: ControlRef) -> str | None:
    return None


class _AllowRunner(StructureRunner):
    """A runner whose calls get an allow-all gate unless a test passes its own (a gate is required to act)."""

    async def run(self, name, args, run_id=None, gate=None):
        return await super().run(name, args, run_id, gate or _allow)


def _runner(backend: FakeStructureBackend | None) -> StructureRunner:
    return _AllowRunner(lambda: backend)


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
    backend.controls = [RawControl("h-save", "button", "Save", states=("expanded",))]
    seen: list[tuple[str, str]] = []

    async def gate(ref: ControlRef) -> str | None:
        seen.append((ref.name, ref.op))
        return None

    await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}), gate=gate)
    assert seen == [("Save", "click")]


def test_control_action_names_the_control_but_never_the_typed_value() -> None:
    action = control_action(ControlRef("a12", "click", "button", "Delete account"))
    assert action.text == 'act_on_controls: click a12 button "Delete account"'
    assert is_control_action(action)
    typed = control_action(ControlRef("a1", "type", "textbox", "Name", "hunter2"))
    assert "hunter2" not in (typed.text or "") and "hunter2" not in typed.model_dump_json() and "hunter2" not in repr(typed)


def test_a_models_own_call_with_a_control_key_is_not_a_control_action() -> None:
    forged = AgentAction(
        action_type=ActionType.TOOL, tool="act_on_controls", tool_args={"control": "a1", "op": "click", "role": "b", "name": "Save"}
    )
    assert not is_control_action(forged)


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


# ── review fixes ──


async def test_a_protected_or_secret_field_value_is_not_shown_whatever_its_role() -> None:
    for state in ("protected", "password", "secret"):
        field = RawControl("h-pw", "textbox", "Pin", value="hunter2", states=(state,))
        out = await _runner(FakeStructureBackend([field])).run("read_controls", {})
        assert "hunter2" not in out.output, state


async def test_a_control_whose_role_or_name_changed_under_the_same_handle_is_refused() -> None:
    for changed in (RawControl("h-save", "button", "Delete account"), RawControl("h-save", "link", "Save")):
        backend = FakeStructureBackend([SAVE])
        runner = _runner(backend)
        await runner.run("read_controls", {})
        backend.controls = [changed]
        out = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
        assert not out.ok and "changed since your last read_controls" in out.output and backend.acts == []


async def test_max_controls_accepts_an_integral_float() -> None:
    out = await _runner(FakeStructureBackend([SAVE])).run("read_controls", {"max_controls": 150.0})
    assert out.ok
    assert not (await _runner(FakeStructureBackend([SAVE])).run("read_controls", {"max_controls": 1.5})).ok


async def test_type_accepts_an_empty_value_but_select_does_not() -> None:
    backend = FakeStructureBackend([NAME, PICK])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    assert (await runner.run("act_on_controls", _act({"id": "a1", "op": "type", "value": ""}))).ok
    assert [(op, v) for _c, op, v in backend.acts] == [("type", "")]
    assert not (await runner.run("act_on_controls", _act({"id": "a2", "op": "select", "value": ""}))).ok


async def test_a_short_typed_value_replaces_the_whole_note() -> None:
    class Echo(FakeStructureBackend):
        async def act(self, control, op, value):
            return type(await super().act(control, op, value))(True, f"typed {value} into the field")

    runner = _runner(Echo([NAME]))
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "type", "value": "a"}))
    assert out.ok and "type h-s" not in out.output and "[text]" not in out.output and "typed" not in out.output
    assert "details left out" in out.output and "(the field)" not in out.output


@pytest.mark.parametrize("value", ["M", "amy", "a much longer typed value"])
@pytest.mark.parametrize("op", ["type", "select"])
async def test_an_uncertain_act_keeps_its_warning_and_never_shows_the_typed_value(op: str, value: str) -> None:
    class Unsure(FakeStructureBackend):
        async def act(self, control, op, value):
            return ActResult(False, f"typed {value} and lost the reply", uncertain=True)

    runner = _runner(Unsure([NAME if op == "type" else PICK]))
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": op, "value": value}))
    assert not out.ok
    assert f"a1 {op}: FAILED - {UNCERTAIN_ACT_NOTE}\n" in out.output
    assert f"typed {value}" not in out.output and "details left out" not in out.output


async def test_the_secret_refusal_does_not_tell_the_model_to_click_then_type() -> None:
    runner = _runner(FakeStructureBackend([NAME]))
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "type", "value": "{{secret:X}}"}))
    assert "normal type action on the field" in out.output and "Click the field" not in out.output


def test_the_prompt_note_does_not_tell_the_model_to_click_then_type() -> None:
    from operon.core.paths import prompts_dir

    text = (prompts_dir() / "tools" / "act_on_controls.md").read_text(encoding="utf-8")
    assert "click the field here" not in text.lower() and "normal type action on the field" in text


class _Hangs(FakeStructureBackend):
    hang_read = False
    hang_act = False

    async def read(self):
        if self.hang_read:
            await asyncio.sleep(30)
        return await super().read()

    async def act(self, control, op, value):
        if self.hang_act:
            await asyncio.sleep(30)
        return await super().act(control, op, value)


async def test_a_hanging_read_times_out_for_read_controls_and_for_the_act_lookup(monkeypatch) -> None:
    monkeypatch.setattr(runner_mod, "READ_TIMEOUT_S", 0.05)
    backend = _Hangs([SAVE])
    backend.hang_read = True
    runner = _runner(backend)
    out = await runner.run("read_controls", {})
    assert not out.ok and "timed out" in out.output
    backend.hang_read = False
    await runner.run("read_controls", {})
    backend.hang_read = True
    acted = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert not acted.ok and "a1 click: FAILED - timed out" in acted.output and backend.acts == []


async def test_a_hanging_act_times_out_and_the_outcome_is_called_uncertain(monkeypatch) -> None:
    monkeypatch.setattr(runner_mod, "ACT_TIMEOUT_S", 0.05)
    backend = _Hangs([SAVE, NAME])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    backend.hang_act = True
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}, {"id": "a2", "op": "click"}))
    assert not out.ok and "a1 click: FAILED - timed out" in out.output and "uncertain" in out.output
    assert "Not run: a2" in out.output


async def test_the_gate_gets_the_typed_value_and_the_option_in_the_ref() -> None:
    backend = FakeStructureBackend([NAME, PICK])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    refs: list[ControlRef] = []

    async def gate(ref: ControlRef) -> str | None:
        refs.append(ref)
        return None

    await runner.run(
        "act_on_controls", _act({"id": "a1", "op": "type", "value": "v"}, {"id": "a2", "op": "select", "value": "red"}), gate=gate
    )
    assert [r.value for r in refs] == ["v", "red"]
    assert 'option "red"' in control_action(refs[1]).text
    assert "v" not in repr(refs[0])


async def test_an_act_call_with_no_gate_sends_nothing() -> None:
    backend = FakeStructureBackend([SAVE])
    runner = StructureRunner(lambda: backend)
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "click"}))
    assert not out.ok and "no gate available" in out.output and backend.acts == []


async def test_a_click_carrying_a_value_is_refused_before_anything_is_sent() -> None:
    backend = FakeStructureBackend([SAVE])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "click", "value": "Delete everything"}))
    assert not out.ok and "must not carry a 'value'" in out.output and backend.acts == []


async def test_referenced_strips_ids_like_the_runner_does() -> None:
    runner = _runner(FakeStructureBackend([SAVE]))
    await runner.run("read_controls", {}, run_id="r")
    refs = runner.referenced("r", _act({"id": " a1 ", "op": "click"}))
    assert [r.id for r in refs] == ["a1"]


async def test_a_note_that_echoes_the_typed_text_in_another_case_is_scrubbed() -> None:
    class Echo(FakeStructureBackend):
        async def act(self, control, op, value):
            result = await super().act(control, op, value)
            return type(result)(True, "typed S3CR3T-Value and s3cr3t-VALUE")

    backend = Echo([NAME])
    runner = _runner(backend)
    await runner.run("read_controls", {})
    out = await runner.run("act_on_controls", _act({"id": "a1", "op": "type", "value": "s3cr3t-value"}))
    assert "s3cr3t" not in out.output.lower()


def test_clean_masks_a_bounded_window_and_never_shows_its_end(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    window = runner_mod._MASK_WINDOW
    long_secret = "Qm4" + "v" * (window // 2)  # its mask shrinks the head to less than half a window
    across = "Zq7" + "Xk9pw" + "Lm2"
    vault.set_secret("long", long_secret)
    vault.set_secret("across", across)
    seen: list[int] = []
    real = runner_mod.masked_for_model
    monkeypatch.setattr(runner_mod, "masked_for_model", lambda t: seen.append(len(t)) or real(t))
    end = window // 2 + runner_mod.longest_secret()  # the secret is over half a window, so the margin grew

    text = long_secret + "a" * (end - len(long_secret) - 6) + across + "b" * 1_000_000
    shown = runner_mod._clean(text, window)

    assert seen == [end] and end < len(text) // 10
    assert shown.endswith("…") and "Zq7" not in shown and "Qm4" not in shown


@pytest.mark.parametrize(
    ("prefix", "tail"), [("", ""), ("", "b" * 1_000_000), ("plain start ", "")], ids=["alone", "long_tail", "prefix"]
)
def test_clean_never_shows_part_of_a_secret_longer_than_the_window(monkeypatch, tmp_path, prefix, tail) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    value = "".join(random.Random(449).choices(string.ascii_letters + string.digits, k=25_000))
    vault.set_secret("huge", value)

    shown = runner_mod._clean(prefix + value + tail, 80)

    assert not any(value[i : i + 6] in shown for i in range(len(value) - 5))
    assert shown.startswith(prefix)


def _padded(char: str, zeros: int) -> list[str]:
    """``char`` as a decimal and as a hex entity, each with ``zeros`` zeros in front."""
    return [f"&#{'0' * zeros}{ord(char)};", f"&#x{'0' * zeros}{ord(char):x};"]


@pytest.mark.parametrize("form", [0, 1], ids=["decimal", "hex"])
def test_clean_never_shows_a_secret_with_a_zero_padded_entity(monkeypatch, tmp_path, form) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    value = "".join(random.Random(450).choices(string.ascii_letters + string.digits, k=12))
    vault.set_secret("pw", value)

    shown = runner_mod._clean(value[:-1] + _padded(value[-1], 25_000)[form], 80)

    assert not any(value[i : i + 6] in shown for i in range(len(value) - 5))


def test_clean_masks_a_secret_that_holds_a_padded_entity(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    tail = "".join(random.Random(452).choices(string.ascii_letters, k=8))
    value = "Qm4&#" + "0" * 12 + "65;" + tail
    vault.set_secret("pw", value)

    shown = runner_mod._clean(value + "b" * 200_000, 80)

    assert shown.startswith("[secret]") and tail not in shown


def test_clean_never_shows_an_all_entity_secret_across_the_window_end(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    # 1,000 characters: a longer value has no pattern for its encoded forms
    value = "".join(random.Random(451).choices(string.ascii_letters + string.digits, k=1_000))
    vault.set_secret("long", value)
    encoded = "".join(_padded(c, 25)[i % 2] for i, c in enumerate(value))

    shown = runner_mod._clean(encoded + "b" * 1_000_000, 80)

    assert "&#" not in shown
