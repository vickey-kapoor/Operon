"""KAN-403: the benchmark runners share one env builder (``evals/bench_runner.py``)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[2] / "evals"

# The model settings every runner passes to "operon run". One module sets them, so a runner cannot drift.
MODEL_SETTINGS = {"OPERON_DONE_CHECK_MODEL", "OPERON_PLANNER_MODEL", "OPERON_INTENT_CHECK_MODEL",
                  "OPERON_MODEL_REGISTRY", "GEMINI_API_BASE_URL", "ANTHROPIC_API_BASE_URL",
                  "OPENAI_API_BASE_URL", "OPERON_MODEL_PROFILE", "GEMINI_MODEL"}


def _settings_set_in(tree: ast.AST) -> set[str]:
    """The model settings written as a dict key, by subscript assignment or as a keyword of dict()/update()."""
    found: list[object] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            found += [key.value for key in node.keys if isinstance(key, ast.Constant)]
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            if isinstance(node.slice, ast.Constant):
                found.append(node.slice.value)
        elif isinstance(node, ast.Call):
            found += [keyword.arg for keyword in node.keywords]
    return MODEL_SETTINGS & set(found)


def test_only_bench_runner_sets_the_shared_model_settings() -> None:
    found = {path.relative_to(EVALS).as_posix(): sorted(_settings_set_in(ast.parse(path.read_text(encoding="utf-8"))))
             for path in sorted(EVALS.rglob("*.py"))}
    copies = {name: names for name, names in found.items() if names and name != "bench_runner.py"}
    assert not copies, f"set these in evals/bench_runner.py instead: {copies}"
    assert set(found.get("bench_runner.py", [])) == MODEL_SETTINGS


def _three_envs() -> dict[str, dict[str, str]]:
    from evals import mind2web, osworld, waa

    return {"osworld": osworld.operon_env("http://vm:5000", "/runs"),
            "waa": waa.waa_env("http://vm:5000", "/runs"),
            "mind2web": mind2web.operon_env("/runs")}


def test_one_new_shared_setting_reaches_every_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals import bench_runner

    monkeypatch.setitem(bench_runner.SHARED_SETTINGS, "OPERON_KAN_403_SENTINEL", "set")
    for name, env in _three_envs().items():
        assert env.get("OPERON_KAN_403_SENTINEL") == "set", name


def test_no_shared_setting_is_taken_from_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals import bench_runner

    junk = "junk-from-the-shell"
    names = set(bench_runner.SHARED_SETTINGS) | MODEL_SETTINGS | {"OPERON_DONE_CHECK"}
    for name in names:
        monkeypatch.setenv(name, junk)
    for runner, env in _three_envs().items():
        assert {name for name in names if env.get(name, junk) == junk} == set(), runner
