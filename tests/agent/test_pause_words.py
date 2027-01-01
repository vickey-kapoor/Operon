"""KAN-584: the held action of a pause in plain words, for display only."""

from __future__ import annotations

from pathlib import Path

import pytest

from operon.agent import pause_words as words_module
from operon.agent.loop import _leaf_actions, _plain_line
from operon.agent.pause_words import pause_words
from operon.api import frontdoor
from operon.core import secret_text, vault
from operon.models.common import RunTaskRequest, StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from operon.store.checkpoints import _flag
from tests.fixtures.frontdoor import build_loop

SECRET = "hunter2-very-secret"
PLACEHOLDER = "{{secret:bank}}"


@pytest.fixture(autouse=True)
def _stored_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())


class _Context:
    def __init__(self, name: str) -> None:
        self.original_target = type("Target", (), {"primary_name": name})()


def _action(kind: ActionType, name: str | None = None, **fields) -> AgentAction:
    action = AgentAction(action_type=kind, **fields)
    return action if name is None else action.model_copy(update={"target_context": _Context(name)})


def _words(action: AgentAction, controls: list[AgentAction] | None = None):
    found = pause_words(_leaf_actions(action), controls or [], _plain_line)
    return None if found is None else (found.do, found.yes, found.named)


def _tool(tool: str, /, **args) -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool=tool, tool_args=args, text=tool)


def _control(op: str, name: str) -> AgentAction:
    return _tool("act_on_controls", control="c1", op=op, role="button", name=name)


def _call(*ops: str) -> AgentAction:
    return _tool("act_on_controls", actions=[{"id": f"c{i}", "op": op} for i, op in enumerate(ops)])


CLICK = ActionType.CLICK
TYPE = ActionType.TYPE
KEY = ActionType.PRESS_KEY


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (_action(CLICK, "Send message", x=1, y=2), ("press “Send message”", "press it", True)),
        (_action(ActionType.DOUBLE_CLICK, "a.txt", x=1, y=2), ("double-click “a.txt”", "double-click it", True)),
        (_action(ActionType.RIGHT_CLICK, x=1, y=2), ("right-click on the page", None, False)),
        (_action(CLICK, x=1, y=2, modifiers=["Shift"]), ("click on the page while holding Shift", None, False)),
        (_action(TYPE, "To", text="private words", x=1, y=2), ("type text into “To”", None, True)),
        (_action(TYPE, text="private words", press_enter=True, x=1, y=2),
         ("type text and press Enter", None, False)),
        (_action(TYPE, "PIN", text=PLACEHOLDER, x=1, y=2), ("type a saved secret into “PIN”", "type it", True)),
        (_action(KEY, key="Enter"), ("press Enter", None, False)),
        (_action(ActionType.HOTKEY, key="ctrl+a"), ("press ctrl+a", None, True)),
        (_action(KEY, key="KP_Enter"), ("press KP_Enter", None, False)),
        (_action(KEY, key="numpad_enter"), ("press numpad_enter", None, False)),
        (_action(ActionType.HOTKEY, key="ctrl+\n"), ("press ctrl+Enter", None, False)),
        (_action(KEY, key="\n"), ("press Enter", None, False)),
        (_action(TYPE, text="4\n", x=1, y=2), ("type text and press Enter", None, False)),
        (_action(KEY, key="Delete", x=1, y=2), ("click on the page and press Delete", None, False)),
        (_action(ActionType.NAVIGATE, url="https://example.com/a?b=c"), ("open example.com", "open it", True)),
        (_action(ActionType.NAVIGATE, url="about:blank"), ("open a page", "open it", True)),
        (_action(ActionType.DRAG, x=1, y=2, x_end=3, y_end=4), ("drag something on the page", None, False)),
        (_action(ActionType.SCROLL, x=1, y=2, scroll_amount=3), ("scroll the page", None, True)),
        (_action(ActionType.WAIT, wait_ms=5), ("wait", None, True)),
        (_action(ActionType.UPLOAD_FILE, text="/home/me/tax.pdf", x=1, y=2),
         ("upload the file “tax.pdf”", None, True)),
        (_tool("run_shell", command="rm -rf build"), ("run a command", None, True)),
        (_tool("http_get", url="https://api.example.com/x"), ("read a page from api.example.com", None, True)),
        (_tool("write_file", path="C:\\Users\\me\\notes.txt", content="x"),
         ("write the file “notes.txt”", None, True)),
        (_tool("read_file", path="/tmp/notes.txt"), ("read the file “notes.txt”", None, True)),
        (_tool("list_dir", path="/tmp"), ("use the list_dir tool", None, True)),
        (_call("click", "type"), ("use 2 controls on the page", None, False)),
        (_action(ActionType.BATCH, actions=[_action(CLICK, x=1, y=2), _action(KEY, key="Enter")]),
         ("run these 2 actions", None, True)),
        (_action(ActionType.BATCH, actions=[_action(CLICK, x=1, y=2), _action(TYPE, text=PLACEHOLDER, x=1, y=2)]),
         ("run these 2 actions, including typing a saved secret", None, True)),
        (_action(ActionType.BATCH, actions=[_action(KEY, key="Tab")]), ("press Tab", None, True)),
        (_action(ActionType.STOP), None),
        (_action(ActionType.WAIT_FOR_USER, text="?"), None),
        (_tool("ask_user", question="Which?"), None),
    ],
)
def test_the_words_for_a_held_action(action: AgentAction, expected: tuple | None) -> None:
    assert _words(action) == expected


@pytest.mark.parametrize(
    ("op", "name", "expected"),
    [
        ("click", "Pay", ("press “Pay”", "press it", True)),
        ("type", "Email", ("type into “Email”", None, True)),
        ("select", "Country", ("choose an option in “Country”", None, True)),
        ("click", "", ("use a control on the page", None, False)),
    ],
)
def test_the_words_for_one_control(op: str, name: str, expected: tuple) -> None:
    assert _words(_call(op), [_control(op, name)]) == expected


def test_a_secret_is_masked_before_the_cut_and_nothing_hidden_is_shown() -> None:
    do, _yes, _named_flag = _words(_action(CLICK, "x" * 50 + SECRET, x=1, y=2))
    assert SECRET[:6] not in do and len(do) <= len("press “”") + 60
    assert _words(_action(CLICK, "Send\u202egnp.exe\nnow", x=1, y=2))[0] == "press “Send\\u202egnp.exe\\nnow”"
    url = f"https://{SECRET}.example.com/"
    assert _words(_action(ActionType.NAVIGATE, url=url))[0] == "open a page"
    assert SECRET not in str(_words(_tool("write_file", path=f"/tmp/{SECRET}", content="")))


def test_a_long_host_keeps_its_end() -> None:
    do = _words(_action(ActionType.NAVIGATE, url="https://paypal.com." + "a" * 80 + ".evil.example/"))[0]
    assert do.endswith(".evil.example") and do.startswith("open …")


def test_unreadable_secrets_leave_the_name_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(words_module, "saved_text", lambda _text: secret_text.WITHHELD)
    found = pause_words([_action(CLICK, "Send", x=1, y=2)], [], lambda _text: secret_text.WITHHELD)
    assert found is not None and (found.do, found.named) == ("click on the page", False)


async def test_a_gate_pause_saves_the_action_and_the_next_pause_clears_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    buy = AgentAction(action_type=TYPE, text="purchase now", target_element_id="buy")
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Which account?")
    loop, _ = build_loop(monkeypatch, tmp_path, [buy, ask])
    run_id = (await loop.start_run(RunTaskRequest(intent="Buy"))).run_id
    await loop.step_run(StepRequest(run_id=run_id))

    saved = await loop.run_store.get_run(run_id)  # read back from state.json, as after a restart
    assert saved is not None and saved.pause_action is not None
    assert saved.pause_action.do == "type text"
    assert AgentState.model_validate_json(saved.model_dump_json()).pause_action == saved.pause_action
    assert frontdoor._waiting(loop, saved)["action"] == {"do": "type text", "yes": None, "named": True}

    # A restart while it waits keeps the action; one in the middle of a step has none to keep.
    interrupted = saved.model_copy(deep=True)
    _flag(interrupted)
    assert interrupted.pause_action == saved.pause_action
    assert "action" not in frontdoor._waiting(loop, interrupted)
    await loop._prepare_interrupted(run_id, interrupted)
    assert interrupted.pause_action == saved.pause_action

    await loop.resume_run(run_id)
    await loop.step_run(StepRequest(run_id=run_id))  # the approved action, then the model's question
    await loop.step_run(StepRequest(run_id=run_id))
    after = await loop.run_store.get_run(run_id)
    assert after is not None and after.pause_reason == "Which account?"
    assert after.pause_action is None
    assert "action" not in frontdoor._waiting(loop, after)


def test_an_old_state_file_still_loads() -> None:
    old = '{"run_id": "r", "intent": "x", "status": "waiting_for_user", "pause_reason": "Approve?"}'
    assert AgentState.model_validate_json(old).pause_action is None
