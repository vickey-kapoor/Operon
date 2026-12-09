"""A waiting moment is one object: the question ends with the approval, and a refused resume puts the note back.

KAN-236 (#421): takeover cleared the in-memory approval and kept the question.
KAN-308 (#428): decline, correction and hand-back wrote the next note before the resume was accepted.
"""

from __future__ import annotations

import ast
import subprocess
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent import control
from operon.models.common import RunStatus
from operon.models.state import AgentState, PendingApproval

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src" / "operon"
# Parent of #421: takeover built a PendingApproval that kept the old reason, and never called cancel_ask.
_BEFORE_421 = "329e84f3e8e4aa629a8d752401b4dd3831ad2037"
# Parent of #428: decline called set_override_hint and then resumed, with no rollback.
_BEFORE_428 = "ccd22ba87e7399dd1bf3141a49b98be739f30603"
_APPROVAL_BUILDERS = frozenset({"_remember_pending_approval", "cancel_ask"})


# Copied from 329e84f src/operon/agent/loop.py. The takeover kept the question's reason.
_TAKEOVER_BEFORE_421 = """\
        if not getattr(record, "in_takeover", False):
            record.in_takeover = True
            record.takeover_count = getattr(record, "takeover_count", 0) + 1
            # A restart during a takeover must not turn a plain resume into an approval: keep
            # only the start page and reason (hand back then tells the model it was not
            # opened); the gate, dialog and audit request go.
            if record.pending_approval is not None:
                record.pending_approval = PendingApproval(
                    start_url=record.pending_approval.start_url, reason=record.pending_approval.reason
                )
            await self.run_store.save_state(record)
"""
# Copied from ccd22ba src/operon/api/frontdoor.py. Decline queued the note, then resumed.
_DECLINE_BEFORE_428 = """\
    run_control.set_override_hint(run_id, text)
    await _resume(loop, record, approve=False)
"""


def _has_commit(rev: str) -> bool:
    """False on a depth-1 CI checkout, which does not contain older commits."""
    completed = subprocess.run(
        ["git", "cat-file", "-e", f"{rev}^{{commit}}"],
        cwd=_REPO,
        capture_output=True,
    )
    return completed.returncode == 0


def _historical(rev: str, path: str, snippet: str, module: str) -> str:
    """``module`` is the old lines, wrapped so they parse without the rest of the file.

    A depth-1 checkout scans ``module``. A full clone scans the blob and requires ``snippet``
    to still be that blob's text.
    """
    if not _has_commit(rev):
        return module
    blob = subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=_REPO, text=True)
    assert snippet in blob, f"{rev}:{path} no longer contains the checked-in lines"
    return blob


def _wrapped(name: str, snippet: str) -> str:
    body = textwrap.indent(textwrap.dedent(snippet), "    ")
    return f"async def {name}(self, run_id):\n{body}"


def _called(node: ast.AST) -> str | None:
    func = node.func if isinstance(node, ast.Call) else None
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _calls(fn: ast.AST, name: str) -> bool:
    return any(isinstance(node, ast.Call) and _called(node) == name for node in ast.walk(fn))


def _sets_takeover(fn: ast.AST) -> bool:
    for node in ast.walk(fn):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Attribute)
                and target.attr == "in_takeover"
                and isinstance(node.value, ast.Constant)
                and node.value.value is True
            ):
                return True
    return False


def waiting_moment_violations(source: str, rel: str) -> list[str]:
    """Calls that leave a question or a note behind after the moment that owned it has ended."""
    out: list[str] = []
    tree = ast.parse(source)
    own_file = rel.replace("\\", "/") == "src/operon/agent/control.py"
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        awaits = any(isinstance(inner, ast.Await) for inner in ast.walk(node))
        if (
            not own_file
            and _calls(node, "set_override_hint")
            and awaits
            and not _calls(node, "attempt_while_waiting")
        ):
            out.append(
                f"{rel}:{node.lineno} calls set_override_hint and then awaits a resume. Queue the note with "
                "attempt_while_waiting(), which puts it back when the resume is refused (KAN-308)."
            )
        if node.name not in _APPROVAL_BUILDERS and _calls(node, "PendingApproval"):
            out.append(
                f"{rel}:{node.lineno} builds a PendingApproval in {node.name}. "
                "A cancelled approval goes through AgentState.cancel_ask(), which drops the question "
                "with it (KAN-236). _remember_pending_approval is the only other builder."
            )
        if _sets_takeover(node) and not _calls(node, "cancel_ask"):
            out.append(
                f"{rel}:{node.lineno} sets in_takeover and does not call cancel_ask(). "
                "The question would survive the takeover (KAN-236)."
            )
    return out


@pytest.fixture(autouse=True)
def _clean():
    control.reset()
    yield
    control.reset()


def test_cancel_ask_drops_the_question_a_takeover_used_to_keep() -> None:
    """The pre-#421 takeover kept pending_approval.reason, hitl_message and pause_reason."""
    state = AgentState(run_id="r", intent="open the page", status=RunStatus.WAITING_FOR_USER)
    question = "Approve opening the start page https://example.test?"
    state.pending_approval = PendingApproval(
        start_url="https://example.test", reason=question, gate="trust", fingerprint="abc",
    )
    state.hitl_message = question
    state.pause_reason = question
    state.cancel_ask()
    assert state.hitl_message is None
    assert state.pause_reason is None
    assert state.pending_approval is not None
    assert state.pending_approval.start_url == "https://example.test"
    assert state.pending_approval.reason is None
    assert state.pending_approval.gate is None
    assert state.pending_approval.fingerprint is None


async def test_a_refused_resume_puts_the_note_and_the_takeover_back() -> None:
    """The pre-#428 hand-back left 'handed back' and in_takeover False when resume raised."""
    control.set_override_hint("run", "earlier")
    record = SimpleNamespace(status=RunStatus.WAITING_FOR_USER, in_takeover=True, force_fresh_perception=False)
    store = SimpleNamespace(get_run=AsyncMock(return_value=record))
    driven: list[bool] = []

    with pytest.raises(RuntimeError, match="still opening"):
        async with control.attempt_while_waiting(
            store, "run", record, "handed back",
            on_abort=lambda: driven.append(True),
            in_takeover=False,
            force_fresh_perception=True,
        ):
            assert record.in_takeover is False
            assert control.peek_override_hint("run") == "handed back"
            raise RuntimeError("still opening")

    assert control.peek_override_hint("run") == "earlier"
    assert record.in_takeover is True
    assert record.force_fresh_perception is False
    assert driven == [True]


async def test_an_error_after_the_resume_was_accepted_keeps_the_note() -> None:
    record = SimpleNamespace(status=RunStatus.WAITING_FOR_USER, in_takeover=True, force_fresh_perception=False)
    store = SimpleNamespace(get_run=AsyncMock(return_value=record))
    with pytest.raises(RuntimeError, match="later"):
        async with control.attempt_while_waiting(
            store, "run", record, "handed back", in_takeover=False, force_fresh_perception=True,
        ):
            record.status = RunStatus.RUNNING
            raise RuntimeError("later")
    assert control.peek_override_hint("run") == "handed back"
    assert record.in_takeover is False
    assert record.force_fresh_perception is True


def test_taking_over_cancels_the_ask() -> None:
    violations: list[str] = []
    for path in sorted(_SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8-sig")
        violations += waiting_moment_violations(text, path.relative_to(_REPO).as_posix())
    assert not violations, "\n".join(violations)


def test_the_scan_flags_the_takeover_that_kept_the_question() -> None:
    module = _wrapped("take_over", _TAKEOVER_BEFORE_421)
    source = _historical(_BEFORE_421, "src/operon/agent/loop.py", _TAKEOVER_BEFORE_421, module)
    found = waiting_moment_violations(source, "src/operon/agent/loop.py")
    found += waiting_moment_violations(module, "src/operon/agent/loop.py")
    assert any("cancel_ask" in line and "in_takeover" in line for line in found)
    assert any("PendingApproval" in line and "take_over" in line for line in found)


def test_the_scan_flags_the_decline_that_left_its_note() -> None:
    module = _wrapped("decline", _DECLINE_BEFORE_428)
    source = _historical(_BEFORE_428, "src/operon/api/frontdoor.py", _DECLINE_BEFORE_428, module)
    found = waiting_moment_violations(source, "src/operon/api/frontdoor.py")
    found += waiting_moment_violations(module, "src/operon/api/frontdoor.py")
    assert any("set_override_hint" in line for line in found)
