"""KAN-553: what is typed into a password or payment card field is masked in every saved record."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.core import secret_text
from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.store.background_writer import bg_writer
from tests.executor.test_browser_native_more_actions import _executor, _page
from tests.fixtures.frontdoor import build_loop

# Built from pieces so no scan reads them as keys.
WORD = "plum" + "Harbor" + "-77x"
CARD = "4111 1111" + " 1111 1111"
CARD_DIGITS = CARD.replace(" ", "")


@pytest.fixture(autouse=True)
def _fresh_masker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())


def _focused_page(secret_field: bool):
    """A fake page whose focused element answers the field check with ``secret_field``."""
    page = _page()
    element = SimpleNamespace(
        content_frame=AsyncMock(return_value=None), evaluate=AsyncMock(return_value=secret_field)
    )
    handle = SimpleNamespace(as_element=lambda: element)
    page.main_frame = SimpleNamespace(evaluate_handle=AsyncMock(return_value=handle))
    return page


def _everything(*roots: Path) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for root in roots
        for path in root.rglob("*")
        if path.is_file() and path.suffix != ".png"
    )


@pytest.mark.asyncio
async def test_a_password_typed_through_the_loop_is_in_no_record(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    action = AgentAction(action_type=ActionType.TYPE, text=WORD, x=5, y=5)
    loop, _ = build_loop(monkeypatch, runs, [action])
    page = _focused_page(True)
    executor = _executor(tmp_path, page)
    loop.executor = executor
    loop.executor_adapter = executor
    run_id = loop.run_store.create_run("Fill in the form").run_id
    executor.set_current_run_id = lambda _run_id: None
    run_dir = runs / run_id
    # Written before the field was known to be sensitive, as a prompt, a model answer and a log line are.
    (run_dir / "step_1").mkdir(parents=True)
    (run_dir / "step_1" / "policy_raw.txt").write_text(f'{{"text": "{WORD}"}}', encoding="utf-8")
    (run_dir / "operon.log").write_text(f"typing {WORD} now\n", encoding="utf-8")

    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    page.keyboard.type.assert_awaited_once_with(WORD)  # typed as it is
    saved = _everything(runs)
    assert "[secret]" in saved
    assert WORD not in saved
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["action_history"][-1]["action"]["text"] == "[secret]"
    assert loop.run_store._runs[run_id].action_history[-1].action.text == WORD  # memory stays raw


@pytest.mark.asyncio
async def test_a_card_number_is_masked_with_no_field_known(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    action = AgentAction(action_type=ActionType.TYPE, text=CARD, x=5, y=5)
    loop, _ = build_loop(monkeypatch, runs, [action])
    run_id = loop.run_store.create_run("Fill in the form").run_id

    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    saved = _everything(runs)
    assert "[secret]" in saved
    assert CARD not in saved and CARD_DIGITS not in saved


@pytest.mark.asyncio
async def test_an_ended_run_keeps_no_typed_value_in_its_task_text(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    loop, _ = build_loop(monkeypatch, runs, [AgentAction(action_type=ActionType.CLICK, x=1, y=1)])
    record = loop.run_store.create_run(f"Sign in with {WORD}")
    secret_text.register_typed_secret(WORD)
    record.status = RunStatus.RUNNING

    await loop.run_store.set_status(record.run_id, RunStatus.CANCELLED)
    await bg_writer.flush()

    assert WORD not in (runs / record.run_id / "state.json").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_a_resumable_run_keeps_its_task_text(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    action = AgentAction(action_type=ActionType.TYPE, text=WORD, x=5, y=5)
    loop, _ = build_loop(monkeypatch, runs, [action])
    run_id = loop.run_store.create_run(f"Sign in with {WORD}").run_id
    secret_text.register_typed_secret(WORD)

    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    state = json.loads((runs / run_id / "state.json").read_text(encoding="utf-8"))
    assert state["intent"] == f"Sign in with {WORD}"  # a resumed run works from it
    assert state["action_history"][-1]["action"]["text"] == "[secret]"
    assert WORD not in (runs / run_id / "run.jsonl").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_an_ordinary_field_is_not_masked(tmp_path: Path) -> None:
    page = _focused_page(False)
    await _executor(tmp_path, page).execute(AgentAction(action_type=ActionType.TYPE, text=WORD))
    assert secret_text.default_masker().mask(WORD) == WORD


@pytest.mark.asyncio
async def test_a_check_that_fails_does_not_fail_the_type(tmp_path: Path) -> None:
    page = _page()
    page.main_frame = SimpleNamespace(evaluate_handle=AsyncMock(side_effect=RuntimeError("navigating")))

    result = await _executor(tmp_path, page).execute(AgentAction(action_type=ActionType.TYPE, text=WORD))

    assert result.success is True
    page.keyboard.type.assert_awaited_once_with(WORD)


@pytest.mark.parametrize(
    "text",
    [CARD, CARD_DIGITS, "card 4111-1111-1111-1111.", "3782 822463 10005", "5555555555554444", '{"n": "6011111111111117"}'],
)
def test_card_numbers_are_masked(text: str) -> None:
    cleaned = secret_text.clean_text(text, [])
    assert "[secret]" in cleaned and not any(part in cleaned for part in ("1111", "822463", "5555", "6011"))


@pytest.mark.parametrize(
    "text",
    [
        "4111 1111 1111 1112",  # fails Luhn
        "1790000000000006",  # no issuer starts with 1, though the sum checks out
        "1.4111111111111111",
        "4111111111111111.5",
        "id4111111111111111",
        "4111111111111111abc",
        "a1b2c3d4-4111111111111111",
        "41111111111111111111111111",
        "2026-12-27T10:11:12.4111111111111111",
    ],
)
def test_other_numbers_are_left_alone(text: str) -> None:
    assert secret_text.clean_text(text, []) == text


def test_a_card_as_a_json_number_is_masked() -> None:
    assert secret_text.default_masker().mask_json({"n": int(CARD_DIGITS), "t": 1790000000000}) == {
        "n": "[secret]",
        "t": 1790000000000,
    }


def test_a_short_value_is_masked_only_as_a_whole_value() -> None:
    secret_text.register_typed_secret("737")
    masker = secret_text.default_masker()
    assert masker.mask("737") == "[secret]"
    assert masker.mask('{"text": "737"} and {\\"text\\": \\"737\\"}') == '{"text": "[secret]"} and {\\"text\\": \\"[secret]\\"}'
    assert masker.mask("step_737 at x=737, 17370") == "step_737 at x=737, 17370"
    assert masker.mask_json({"737": "737", "x": 737}) == {"737": "[secret]", "x": 737}


def test_the_registry_is_never_shown_and_a_placeholder_is_not_added() -> None:
    masker = secret_text.default_masker()
    assert masker.mask(WORD) == WORD  # the needles are cached now
    secret_text.register_typed_secret(WORD)
    secret_text.register_typed_secret("{{secret:NAME}}")
    assert masker.mask(WORD) == "[secret]"
    assert masker.mask("{{secret:NAME}}") == "{{secret:NAME}}"
    assert WORD not in repr(masker) + repr(masker.needles())


def test_a_rewritten_file_still_loads(tmp_path: Path) -> None:
    from operon.store.masked import scrub_typed_secrets

    secret_text.register_typed_secret("type")  # also an action_type
    row = {"action_type": "type", "text": "type", "before_artifact_path": "/r/type/a.png"}
    log = tmp_path / "run.jsonl"
    log.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with log.open("a", encoding="utf-8") as held:  # an append handle keeps working
        scrub_typed_secrets(tmp_path, ended=True)
        held.write('{"after": 1}\n')

    first, second = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert first == {**row, "text": "[secret]"}
    assert second == {"after": 1}


@pytest.mark.asyncio
async def test_the_desktop_type_registers_a_password_field(monkeypatch, tmp_path: Path) -> None:
    from operon.executor import desktop

    executor = desktop.DesktopExecutor(artifact_dir=tmp_path)
    monkeypatch.setattr(executor, "_focus_needs_masking", AsyncMock(return_value=True))
    monkeypatch.setattr(executor, "_enter_text", AsyncMock())
    monkeypatch.setattr(executor, "settle_now", AsyncMock())
    monkeypatch.setattr(executor, "_capture_after", AsyncMock(return_value=str(tmp_path / "a.png")))

    result = await executor.execute(AgentAction(action_type=ActionType.TYPE, text=WORD))

    assert result.success is True
    assert secret_text.default_masker().mask(WORD) == "[secret]"


def test_the_accessibility_walk_finds_a_focused_password_field() -> None:
    from operon.executor.atspi_helper import focus_needs_masking

    def node(role: str, states: set[str], children: tuple = ()):
        return SimpleNamespace(states=lambda: states, raw_role=lambda: role, children=lambda: list(children))

    focused = node("password-text", {"focused"})
    assert focus_needs_masking(node("desktop", set(), (node("frame", set(), (focused,)),)))
    assert not focus_needs_masking(node("desktop", set(), (node("password-text", set()), node("text", {"focused"}))))


@pytest.mark.asyncio
async def test_a_typed_password_field_control_is_registered(tmp_path: Path) -> None:
    from operon.agent.structure.backend import RawControl
    from operon.agent.structure.fake import FakeStructureBackend
    from operon.agent.structure.runner import StructureRunner

    control = RawControl(handle="h", role="textbox", name="Password", value=None, states=("password",),
                         bounds=(0, 0, 10, 10), options=())
    backend = FakeStructureBackend([control])
    runner = StructureRunner(lambda: backend)
    await runner.run("read_controls", {}, "r1")

    async def allow(_ref) -> None:
        return None

    args = {"actions": [{"id": "a1", "op": "type", "value": WORD}]}
    assert (await runner.run("act_on_controls", args, "r1", allow)).ok

    assert secret_text.default_masker().mask(WORD) == "[secret]"


def test_a_cut_leaves_no_part_of_overlapping_typed_values() -> None:
    secret_text.register_typed_secret("abcde")
    secret_text.register_typed_secret("cdefg")
    assert secret_text.mask_then_cut("abcdefg", 6) == ""


@pytest.mark.parametrize("tail", [" 1", " 12", " 123"])
def test_a_card_with_other_digits_after_a_space_is_masked(tail: str) -> None:
    assert secret_text.mask_cards(CARD + tail) == "[secret]" + tail
    assert secret_text.safe_end(CARD + tail, 10) == 0


@pytest.mark.asyncio
async def test_a_value_typed_into_a_linux_password_control_is_registered(tmp_path: Path) -> None:
    from operon.agent.structure.backend import RawControl
    from operon.agent.structure.fake import FakeStructureBackend
    from operon.agent.structure.runner import StructureRunner
    from operon.executor import atspi_helper

    node = SimpleNamespace(
        states=lambda: {"showing", "visible", "enabled", "editable"}, raw_role=lambda: "password-text",
        ident=lambda: "i", value=lambda: "", options=lambda: (), bounds=lambda: (0, 0, 10, 10),
    )
    found = atspi_helper._control(node, [0], "textbox", "Password")
    control = RawControl(**{**found, "states": tuple(found["states"]), "options": ()})
    runner = StructureRunner(lambda: FakeStructureBackend([control]))
    await runner.run("read_controls", {}, "r1")

    async def allow(_ref) -> None:
        return None

    args = {"actions": [{"id": "a1", "op": "type", "value": WORD}]}
    assert (await runner.run("act_on_controls", args, "r1", allow)).ok
    assert secret_text.default_masker().mask(WORD) == "[secret]"
