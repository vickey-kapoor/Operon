"""What a pause saves in ``state.json`` never holds a stored secret (KAN-425).

PR 554 masked the trust gate's own pause text. These cover every other pause, the approval saved next to
the text, and what the person's yes still covers after a restart.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from operon.agent import hitl
from operon.agent.policy.trust_gate import TrustGate
from operon.core.runtime import current_runtime
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from operon.store.background_writer import bg_writer
from tests.fixtures.frontdoor import build_loop

VALUE = "zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
OFF = TrustGate(enabled=False)


@pytest.fixture(autouse=True)
def _stored_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", VALUE)


def _unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.core import secret_text, vault

    def fail(self, *args, **kwargs):
        raise vault.SecretError("unreadable")

    monkeypatch.setattr(secret_text.Masker, "needles", fail)


async def _saved(root: Path, run_id: str) -> str:
    await bg_writer.flush()
    return (root / run_id / "state.json").read_text(encoding="utf-8")


async def _pause(monkeypatch, root: Path, action: AgentAction, *, gate: TrustGate = OFF, threshold: float = 0.0) -> str:
    """Step a new run until ``action`` pauses it; the text of its ``state.json``."""
    loop, executor = build_loop(monkeypatch, root, [action], gate=gate)
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", threshold)
    run_id = loop.run_store.create_run("Fill in the form").run_id
    response = await loop.step_run(StepRequest(run_id=run_id))
    assert response.status is RunStatus.WAITING_FOR_USER and executor.executed == []
    return await _saved(root, run_id)


def _type(text: str = f"login {VALUE}", **fields) -> AgentAction:
    return AgentAction(action_type=ActionType.TYPE, text=text, x=1, y=1, **fields)


CLICK = AgentAction(action_type=ActionType.CLICK, x=1, y=1)
# The 80-character cut falls inside the value here, so a mask after the cut would leave its first half.
ACROSS_THE_CUT = "a" * 72 + " " + VALUE
PAUSES = {
    "confidence": (_type(), OFF, 0.99),
    "confidence across the cut": (_type(ACROSS_THE_CUT), OFF, 0.99),
    "confidence url": (AgentAction(action_type=ActionType.NAVIGATE, url=f"https://a.test/?q={VALUE}"), OFF, 0.99),
    "confidence key": (AgentAction(action_type=ActionType.PRESS_KEY, key=VALUE), OFF, 0.99),
    "trust": (_type(), TrustGate(enabled=True, confirm=("login",)), 0.0),
    "trust batch": (
        AgentAction(action_type=ActionType.BATCH, actions=[CLICK, _type()]),
        TrustGate(enabled=True, confirm=("login",)),
        0.0,
    ),
    "deny": (_type(), TrustGate(enabled=True, deny=("login",)), 0.0),
    "host the allowlist blocks": (
        AgentAction(action_type=ActionType.NAVIGATE, url=f"https://{VALUE}.evil.test/"),
        TrustGate(enabled=True, allow_domains=("a.test",)),
        0.0,
    ),
    "file guard": (AgentAction(action_type=ActionType.READ_TEXT, text=f"/srv/{VALUE}/notes.txt"), OFF, 0.0),
    "the model's own question": (
        AgentAction(action_type=ActionType.WAIT_FOR_USER, text=f"Is {VALUE} the right password?"), OFF, 0.0,
    ),
}


@pytest.mark.parametrize("name", PAUSES)
async def test_a_pause_never_saves_a_stored_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str) -> None:
    action, gate, threshold = PAUSES[name]

    saved = await _pause(monkeypatch, tmp_path, action, gate=gate, threshold=threshold)

    assert VALUE[:5].lower() not in saved.lower()  # a host is saved in lower case
    assert AgentState.model_validate_json(saved).pause_reason


@pytest.mark.parametrize("name", PAUSES)
async def test_a_pause_withholds_the_text_when_the_secrets_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    _unreadable(monkeypatch)
    action, gate, threshold = PAUSES[name]

    saved = await _pause(monkeypatch, tmp_path, action, gate=gate, threshold=threshold)

    assert VALUE[:5] not in saved
    assert "withheld" in (AgentState.model_validate_json(saved).pause_reason or "")


async def test_the_person_still_sees_what_the_action_is(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    saved = await _pause(monkeypatch, tmp_path, _type(), threshold=0.99)

    reason = AgentState.model_validate_json(saved).pause_reason or ""
    assert "below your threshold" in reason and "type" in reason and "login [secret]" in reason


def test_a_controls_label_and_option_are_masked_before_the_cut() -> None:
    from operon.agent.loop import _approval_text
    from operon.agent.structure.runner import ControlRef, control_action

    ref = ControlRef(id="c1", op="select", role="combobox", name=ACROSS_THE_CUT, value=ACROSS_THE_CUT)
    control = control_action(ref)

    text = _approval_text(control, [control])

    assert VALUE[:5] not in text and text.count("[secre") == 2, text  # the mask itself may be cut


@pytest.mark.parametrize("mode", ["ask", None])
async def test_a_start_page_pause_masks_the_page_it_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str | None
) -> None:
    url = f"https://shop.example.com/checkout?token={VALUE}"
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK], gate=TrustGate(enabled=True, confirm=("checkout",)))
    response = await loop.start_run(RunTaskRequest(intent="Look", start_url=url, permission_mode=mode))
    assert response.status is RunStatus.WAITING_FOR_USER

    state = AgentState.model_validate_json(await _saved(tmp_path, response.run_id))
    assert state.pending_approval is not None
    for text in (state.pause_reason, state.hitl_message, state.pending_approval.reason, state.pending_approval.fingerprint):
        assert text and VALUE not in text
    masked = url.replace(VALUE, "[secret]")
    assert f"the start page {masked}" in (state.pause_reason or "")  # the person still sees which page

    await loop.resume_run(response.run_id)
    assert [a.url for a in executor.executed] == [url]  # the page itself still opens as asked


async def test_the_models_explanation_of_the_pause_is_masked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def explain(**_: object) -> str:
        return f"The page shows {VALUE}."

    monkeypatch.setattr(hitl, "generate_hitl_message", explain)

    saved = await _pause(monkeypatch, tmp_path, _type(), threshold=0.99)

    assert VALUE not in saved
    assert AgentState.model_validate_json(saved).hitl_message == "The page shows [secret]."


async def test_a_page_dialog_that_echoes_the_secret_is_masked_before_the_cut(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK], gate=TrustGate(enabled=True))
    asked = ("confirm", "b" * 292 + " " + VALUE + " ok?", None)
    executor.pop_pending_dialog = lambda _run_id: asked if executor.executed else None
    run_id = loop.run_store.create_run("Go").run_id

    response = await loop.step_run(StepRequest(run_id=run_id))

    assert response.status is RunStatus.WAITING_FOR_USER
    saved = await _saved(tmp_path, run_id)
    pending = AgentState.model_validate_json(saved).pending_approval
    assert pending is not None and pending.dialog_kind == "confirm"
    assert VALUE[:5] not in saved


def test_a_redirect_after_the_approval_asks_again_without_the_typed_secret(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK], gate=TrustGate(enabled=True))
    monkeypatch.setenv("OPERON_SECRETS", "on")
    executor.current_url_for_run = lambda _run_id: None
    action = _type(f"{{{{secret:pw}}}} {VALUE}")
    loop._scratch("r").secret_site_approved = "a.example"
    loop._scratch("r").approved_gate_action = (loop._approval_key("r", action), frozenset({"trust"}))

    text = loop._pre_execution_gate_text(
        SimpleNamespace(action=action, rationale="", confidence=0.9),
        intent="x", run_id="r", current_url="https://b.example/login",
    )

    assert text is not None and "page changed" in text and VALUE not in text


@pytest.mark.parametrize("action", [CLICK, _type("{{secret:pw}}")], ids=["page off the allowlist", "types a secret"])
def test_a_page_host_that_holds_the_secret_is_not_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, action: AgentAction
) -> None:
    allowed = ("a.test",) if action is CLICK else ()
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK], gate=TrustGate(enabled=True, allow_domains=allowed))
    monkeypatch.setenv("OPERON_SECRETS", "on")
    executor.current_url_for_run = lambda _run_id: None

    def pause(url: str) -> str:
        return loop._pre_execution_gate_text(
            SimpleNamespace(action=action, rationale="", confidence=0.9), intent="x", run_id="r", current_url=url,
        ) or ""

    text = pause(f"https://{VALUE}.evil.test/")
    assert "a site whose address holds a secret" in text and VALUE.lower() not in text.lower()
    assert "plain.evil.test" in pause("https://plain.evil.test/")  # an ordinary site is still named


@pytest.mark.parametrize("raw", [False, True], ids=["saved as a digest", "saved raw by an older version"])
async def test_after_a_restart_a_yes_covers_the_same_action_once_and_no_other(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raw: bool
) -> None:
    gate = TrustGate(enabled=True, confirm=("login",))
    loop, _ = build_loop(monkeypatch, tmp_path, [_type()], gate=gate)
    run_id = loop.run_store.create_run("Log in").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    state = AgentState.model_validate_json(await _saved(tmp_path, run_id))
    assert state.pending_approval is not None
    if raw:
        state.pending_approval.fingerprint = loop._gate_fingerprint(_type())
        (tmp_path / run_id / "state.json").write_text(state.model_dump_json(), encoding="utf-8")

    async def approve_then_step(action: AgentAction) -> list[AgentAction]:
        again, executor = build_loop(monkeypatch, tmp_path, [action], gate=gate)
        await again.resume_run(run_id)
        await again.step_run(StepRequest(run_id=run_id))
        return executor.executed

    before = (tmp_path / run_id / "state.json").read_text(encoding="utf-8")
    assert await approve_then_step(_type("login as someone else")) == []
    await bg_writer.flush()
    (tmp_path / run_id / "state.json").write_text(before, encoding="utf-8")
    # An older version did not save where the action was, so its yes is asked for once more (KAN-663).
    assert [a.text for a in await approve_then_step(_type())] == ([] if raw else [f"login {VALUE}"])
