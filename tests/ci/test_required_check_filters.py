"""KAN-306: the required checks must run on every pull request; their path filters are checked on any trigger shape."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PR_TRIGGERS = ("pull_request", "pull_request_target")
FILTERS = ("paths", "paths-ignore")


def path_filters(doc: dict) -> list[str]:
    """Every pull-request trigger filter on paths. YAML reads ``on`` as True; a trigger written with no body is None."""
    triggers = doc.get(True, doc.get("on")) or {}
    if isinstance(triggers, str):
        triggers = {triggers: None}
    if isinstance(triggers, list):
        triggers = {name: None for name in triggers}
    found = []
    for trigger in PR_TRIGGERS:
        body = triggers.get(trigger) or {}
        found += [f"{trigger}.{name}" for name in FILTERS if name in body]
    return found


def test_the_filter_check_sees_each_trigger_shape() -> None:
    assert path_filters(yaml.safe_load("on:\n  pull_request:\n    paths-ignore: ['docs/**']\n")) == ["pull_request.paths-ignore"]
    assert path_filters(yaml.safe_load("on:\n  pull_request_target:\n    paths: ['src/**']\n")) == ["pull_request_target.paths"]
    assert path_filters(yaml.safe_load("on:\n  pull_request:\n")) == []  # a trigger with no body is not a TypeError
    assert path_filters(yaml.safe_load("on: pull_request\n")) == []
    assert path_filters(yaml.safe_load("on: [push, pull_request]\n")) == []


def test_no_required_workflow_filters_pull_requests_by_path() -> None:
    for wf in ("ci.yml", "security.yml", "red-test.yml"):
        doc = yaml.safe_load((ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8"))
        assert path_filters(doc) == [], wf
