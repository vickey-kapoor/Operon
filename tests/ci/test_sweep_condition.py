"""KAN-310: the sweep's start condition (pr-gate.yml, jobs.sweep.if) is evaluated, not only searched for text.

A small evaluator for the GitHub expression operators that condition uses (`&&`, `||`, `!`, `==`, `!=`, parentheses,
`contains`, `fromJSON`, dotted property paths), so a wrong `&&`/`||` or a lost parenthesis fails a test. Offline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WF = yaml.safe_load((Path(__file__).resolve().parents[2] / ".github" / "workflows" / "pr-gate.yml").read_text("utf-8"))
COND: str = WF["jobs"]["sweep"]["if"]
CODEX = "chatgpt-codex-connector[bot]"

_TOKEN = re.compile(r"\s*(?:(?P<str>'(?:[^']|'')*')|(?P<op>&&|\|\||==|!=|[()!,])|(?P<name>[A-Za-z_][\w.\-]*))")


def _tokens(expr: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    pos = 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        assert m, f"cannot read {expr[pos:pos + 20]!r}"
        kind = m.lastgroup or ""
        text = m.group(kind)
        out.append((kind, text[1:-1].replace("''", "'") if kind == "str" else text))
        pos = m.end()
    return out


def _truthy(v: Any) -> bool:
    return v not in (None, False, 0, "")


def _eq(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    return bool(a == b)


def evaluate(expr: str, ctx: dict[str, Any]) -> Any:
    toks = _tokens(expr)
    i = 0

    def peek() -> tuple[str, str]:
        return toks[i] if i < len(toks) else ("end", "")

    def take() -> tuple[str, str]:
        nonlocal i
        t = peek()
        i += 1
        return t

    def lookup(path: str) -> Any:
        cur: Any = ctx
        for part in path.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        return cur

    def primary() -> Any:
        kind, text = take()
        if kind == "str":
            return text
        if (kind, text) == ("op", "("):
            v = or_()
            assert take() == ("op", ")")
            return v
        if (kind, text) == ("op", "!"):
            return not _truthy(primary())
        assert kind == "name", (kind, text)
        if peek() == ("op", "("):
            take()
            args = []
            if peek() != ("op", ")"):
                args.append(or_())
                while peek() == ("op", ","):
                    take()
                    args.append(or_())
            assert take() == ("op", ")")
            if text == "contains":
                hay, needle = args
                if isinstance(hay, list):
                    return any(_eq(x, needle) for x in hay)
                return str(needle).lower() in str(hay or "").lower()
            if text == "fromJSON":
                return json.loads(args[0])
            raise AssertionError(f"function {text} is not modelled")
        return lookup(text)

    def eq() -> Any:
        v = primary()
        while peek() in (("op", "=="), ("op", "!=")):
            op = take()[1]
            r = primary()
            v = _eq(v, r) if op == "==" else not _eq(v, r)
        return v

    def and_() -> Any:
        v = eq()
        while peek() == ("op", "&&"):
            take()
            r = eq()
            v = r if _truthy(v) else v
        return v

    def or_() -> Any:
        v = and_()
        while peek() == ("op", "||"):
            take()
            r = and_()
            v = v if _truthy(v) else r
        return v

    result = or_()
    assert i == len(toks), "trailing tokens"
    return result


def _event(name: str, **kw: Any) -> dict[str, Any]:
    ctx: dict[str, Any] = {"github": {"ref": "refs/heads/main", "event_name": name, "event": kw}}
    return ctx


def _comment(body: str, assoc: str = "OWNER", login: str = "someone", pr: bool = True, action: str = "created") -> dict:
    return _event(
        "issue_comment",
        action=action,
        issue={"pull_request": {"url": "x"} if pr else None},
        comment={"body": body, "author_association": assoc, "user": {"login": login}},
    )


def _starts(ctx: dict[str, Any]) -> bool:
    return _truthy(evaluate(COND, ctx))


def test_the_evaluator_models_the_operators_it_is_used_for() -> None:
    assert evaluate("'a' == 'A' && !('b' != 'b')", {}) is True
    assert evaluate("'' || 'x'", {}) == "x"
    assert _truthy(evaluate("contains(fromJSON('[\"A\",\"B\"]'), x.y)", {"x": {"y": "b"}}))
    assert not _truthy(evaluate("contains(fromJSON('[\"A\"]'), x.y)", {"x": {"y": "C"}}))
    assert evaluate("true_ && 'x'", {"true_": None}) is None
    with pytest.raises(AssertionError):
        evaluate("'a' == ('b'", {})


@pytest.mark.parametrize("marker", ["operon-verifier: PASS", "operon-top-review: PASS", "Real check: https://x"])
@pytest.mark.parametrize("action", ["created", "edited"])
def test_a_trusted_marker_comment_starts_the_sweep_when_new_or_edited(marker: str, action: str) -> None:
    for assoc in ("OWNER", "MEMBER", "COLLABORATOR"):
        assert _starts(_comment(f"text {marker}", assoc=assoc, action=action))


@pytest.mark.parametrize("action", ["created", "edited"])
def test_an_untrusted_or_unrelated_comment_never_starts_the_sweep(action: str) -> None:
    for assoc in ("NONE", "CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR", "MANNEQUIN"):
        assert not _starts(_comment("operon-verifier: PASS Real check:", assoc=assoc, action=action))
    assert not _starts(_comment("looks good to me", action=action))
    assert not _starts(_comment("Real check: x", pr=False, action=action))  # a plain issue, not a PR
    # The bot arm is the Codex login only, and only with the receipt marker.
    assert not _starts(_comment("Real check: x", assoc="NONE", login=CODEX))
    assert not _starts(_comment("codex-review-receipt:v1", assoc="NONE", login="someone-else"))
    assert _starts(_comment("codex-review-receipt:v1", assoc="NONE", login=CODEX, action=action))


def test_comment_events_off_main_never_start_the_sweep() -> None:
    ctx = _comment("operon-verifier: PASS")
    ctx["github"]["ref"] = "refs/heads/feature"
    assert not _starts(ctx)


def test_the_other_arms_start_the_sweep_for_the_right_events_only() -> None:
    assert _starts(_event("workflow_dispatch"))
    assert _starts(_event("schedule", schedule="*/30 * * * *"))
    assert not _starts(_event("schedule", schedule="17 6 * * *"))
    assert _starts(_event("workflow_run", workflow_run={"event": "pull_request", "head_branch": "main"}))
    assert _starts(_event("workflow_run", workflow_run={"event": "workflow_dispatch", "head_branch": "topic"}))
    assert not _starts(_event("workflow_run", workflow_run={"event": "workflow_dispatch", "head_branch": "main"}))
    assert not _starts(_event("workflow_run", workflow_run={"event": "push", "head_branch": "topic"}))
    assert not _starts(_event("pull_request"))


def test_the_edited_trigger_is_declared() -> None:
    types = WF[True]["issue_comment"]["types"]
    assert "created" in types and "edited" in types
