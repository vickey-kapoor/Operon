"""The gate's path rules are one table. A hand-written tuple is how the list grew a line per patch.

#399 (KAN-300) pending "Who did what", #402 and #429 (KAN-319) free edits, #420 (KAN-279) infra,
#430 (KAN-320) dashboard status, #436 stale proof. merge_ready itself is unchanged: #388 rewrites it.
"""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("pr_gate_rules_under_test", _REPO / "scripts" / "pr_gate.py")
assert _spec and _spec.loader
gate = importlib.util.module_from_spec(_spec)
sys.modules["pr_gate_rules_under_test"] = gate
_spec.loader.exec_module(gate)

_LISTS = (
    "PAID_RUN_PATTERNS",
    "EVALS_FREE",
    "EVALS_REPORT_HELPERS",
    "WORKFLOWS_FREE",
    "DOCS_FREE_FOLDERS",
    "SCRIPTS_FREE",
    "PAID_RUN_EXEMPT",
)
# main before this table: every path list is still a hand-written tuple.
_HAND_WRITTEN = "25f9f15a7089ef361acc3fac76e0655ad4fb1048"


def _has_commit(rev: str) -> bool:
    """False on a depth-1 CI checkout, which does not contain older commits."""
    completed = subprocess.run(
        ["git", "cat-file", "-e", f"{rev}^{{commit}}"],
        cwd=_REPO,
        capture_output=True,
    )
    return completed.returncode == 0


def _historical(rev: str, path: str, fixture: str) -> str:
    """The checked-in copy of the old lists. A full clone also requires that copy to be the blob at ``rev``."""
    if not _has_commit(rev):
        return fixture
    blob = subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=_REPO, text=True)
    tree = ast.parse(fixture)
    lines = fixture.splitlines(keepends=True)
    for node in tree.body:
        assigned = _assigned(node)
        if assigned is None or assigned[0] not in {"PAID_RUN_PATTERNS", "EVALS_FREE", "WORKFLOWS_FREE"}:
            continue
        chunk = "".join(lines[node.lineno - 1 : node.end_lineno])
        assert chunk in blob, f"{rev}:{path} no longer contains the checked-in {assigned[0]}"
    return blob


def _assigned(node: ast.AST) -> tuple[str, ast.AST | None] | None:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id, node.value
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id, node.value
    return None


def handwritten_path_lists(source: str) -> list[str]:
    """Lists that are not ``_patterns(kind)``. The fix is a ClassRule row."""
    out: list[str] = []
    for node in ast.parse(source).body:
        assigned = _assigned(node)
        if assigned is None:
            continue
        name, value = assigned
        if name not in _LISTS:
            continue
        call = isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "_patterns"
        if not call:
            out.append(
                f"{name} is a hand-written tuple. Add a ClassRule row in scripts/pr_gate.py; "
                "the list is _patterns(kind), so the next patch cannot grow a second list "
                "(#402, #420, #429)."
            )
    return out


def test_path_lists_are_rows_not_hand_written_tuples() -> None:
    source = (_REPO / "scripts" / "pr_gate.py").read_text(encoding="utf-8")
    assert handwritten_path_lists(source) == []
    assert {rule.kind for rule in gate.CLASS_RULES} == {
        "paid", "evals-free", "report-helper", "workflows-free", "docs-folder", "scripts-free", "exempt",
    }
    for name in _LISTS:
        kind = {
            "PAID_RUN_PATTERNS": "paid",
            "EVALS_FREE": "evals-free",
            "EVALS_REPORT_HELPERS": "report-helper",
            "WORKFLOWS_FREE": "workflows-free",
            "DOCS_FREE_FOLDERS": "docs-folder",
            "SCRIPTS_FREE": "scripts-free",
            "PAID_RUN_EXEMPT": "exempt",
        }[name]
        assert getattr(gate, name) == tuple(rule.pattern for rule in gate.CLASS_RULES if rule.kind == kind)


def test_the_scan_flags_the_hand_written_lists_on_main_before_this_table() -> None:
    fixture = (_REPO / "tests" / "ci" / "fixtures" / "hand_written_path_lists.py").read_text(encoding="utf-8")
    # The fixture is what a depth-1 CI checkout scans. A full clone also scans the blob at the SHA.
    found = handwritten_path_lists(_historical(_HAND_WRITTEN, "scripts/pr_gate.py", fixture))
    found += handwritten_path_lists(fixture)
    assert any(line.startswith("PAID_RUN_PATTERNS") for line in found)
    assert any(line.startswith("EVALS_FREE") for line in found)
    assert any(line.startswith("WORKFLOWS_FREE") for line in found)


def _case_pending() -> bool:
    return gate.has_pending_step("Who did what: Plan: Opus (pending)")


def _case_dashboard() -> bool:
    return gate.touches_dashboard([gate.ChangedFile("src/operon/agent/loop.py")])


def _case_stale_proof() -> bool:
    sha = "c" * 40
    pr = {
        "body": f"Real check: https://github.com/o/r/commit/{sha}",
        "head": {"sha": "a" * 40, "repo": {"full_name": "o/r"}},
        "base": {"repo": {"full_name": "o/r"}},
    }
    return any("links a commit" in problem for problem in gate.proof_problems(pr, [], None))


@pytest.mark.parametrize(
    ("ticket", "files", "expected"),
    [
        ("KAN-279", [gate.ChangedFile("infra/gcp/main.tf")], "needs-vickey"),
        ("KAN-260", [gate.ChangedFile("docs/verifier-app.md")], "needs-vickey"),
        ("KAN-319", [gate.ChangedFile("evals/harness.py")], "risky"),
        ("KAN-319", [gate.ChangedFile(".github/workflows/ci.yml")], "risky"),
        ("KAN-227", [gate.ChangedFile(".github/workflows/benchmark.yml")], "needs-vickey"),
        ("KAN-227", [gate.ChangedFile("scripts/pr_gate.py")], "needs-vickey"),
        ("KAN-319", [gate.ChangedFile("scripts/red_test_check.py")], "risky"),
        ("KAN-319", [gate.ChangedFile("evals/replay.py")], "risky"),
    ],
)
def test_each_path_patch_is_one_class_rule(ticket: str, files: list, expected: str) -> None:
    risk, _reasons = gate.classify(files, is_fork=False)
    assert risk == expected
    assert any(rule.ticket == ticket for rule in gate.CLASS_RULES)


@pytest.mark.parametrize(
    ("ticket", "check", "expected"),
    [
        ("KAN-300", _case_pending, True),
        ("KAN-320", _case_dashboard, False),
        ("#436", _case_stale_proof, True),
    ],
)
def test_each_later_gate_patch_is_one_row(ticket: str, check, expected: bool) -> None:
    assert check() is expected
    assert ticket  # the row's name is the patch; the check is what that patch required
