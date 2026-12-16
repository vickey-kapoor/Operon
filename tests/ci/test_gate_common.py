"""The shared gate helpers (KAN-345): where the old copies differed, the stricter behaviour wins."""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from tests.ci.conftest import load_script

gc = load_script("gate_common")
HEAD = "a" * 40


def test_positive_id_is_a_real_positive_int_only() -> None:
    assert gc.positive_id(7) == 7
    for bad in (0, -1, True, False, "7", 7.0, None):
        assert gc.positive_id(bad) is None


def test_login_needs_a_dict_user_with_a_string_login() -> None:
    assert gc.login({"user": {"login": "x"}}) == "x"
    for bad in ({"user": "x"}, {"user": {"login": 1}}, {"user": None}, {}, "x", None):
        assert gc.login(bad) is None


def test_markers_unescape_and_read_every_object() -> None:
    body = 'hi <!-- m:v1 &#123;"a": 1&#125; --> and <!-- m:v1 {"a": 2} --> and m:v1 {bad} m:v1 [1]'
    assert gc.markers(body, "m:v1") == [{"a": 1}, {"a": 2}]
    assert gc.markers(None, "m:v1") == []


def test_comment_markers_only_from_the_named_bot() -> None:
    comment = {"user": {"login": "bot"}, "body": 'm:v1 {"a": 1}'}
    assert gc.comment_markers(comment, "m:v1", "bot") == [{"a": 1}]
    assert gc.comment_markers(comment, "m:v1", "other") == []
    assert gc.comment_markers(comment, "m:v1") == [{"a": 1}]
    assert gc.comment_markers("not a comment", "m:v1", "bot") == []


def _codex(status: str, sha: str) -> dict[str, Any]:
    body = 'codex-review-state {"code_review": {"status": "%s", "commit_sha": "%s"}}' % (status, sha)
    return {"user": {"login": gc.CODEX_BOT}, "body": body}


def test_completed_codex_review_ignores_in_progress_and_other_heads() -> None:
    assert gc.completed_codex_review([_codex("completed", HEAD.upper())], HEAD) is not None
    assert gc.completed_codex_review([_codex("completed", HEAD), _codex("in_progress", HEAD)], HEAD) is not None
    assert gc.completed_codex_review([_codex("in_progress", HEAD)], HEAD) is None
    assert gc.completed_codex_review([_codex("completed", "b" * 40)], HEAD) is None
    assert gc.completed_codex_review([_codex("completed", HEAD)], "") is None
    other = {"user": {"login": "someone"}, "body": _codex("completed", HEAD)["body"]}
    assert gc.completed_codex_review([other], HEAD) is None


def test_one_gh_runner_prepends_gh_and_fails_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=b'{"a": 1}', stderr=b"")

    monkeypatch.setattr(gc.subprocess, "run", fake)
    assert gc.gh_json(["api", "x"]) == {"a": 1}
    assert gc.gh_text(["api", "x"]) == '{"a": 1}'
    assert calls[0] == ["gh", "api", "x"]

    def boom(*a: Any, **k: Any) -> Any:
        raise subprocess.TimeoutExpired("gh", 1)

    monkeypatch.setattr(gc.subprocess, "run", boom)
    assert gc.run_gh(["api", "x"]) is None
    assert gc.gh_json(["api", "x"]) is None


def test_scripts_that_import_gate_common_share_one_copy() -> None:
    assert load_script("backup_review").gate_common is gc
    assert load_script("pr_gate").gate_common is gc
