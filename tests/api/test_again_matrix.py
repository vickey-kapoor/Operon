"""KAN-640: what the "Run again with changes" box allows is what its Start does, over every mix of what the
first run had, what the settings are now and what the person picks. Offline: the route and all of its checks
run for real; only the loop's start is stubbed."""

from __future__ import annotations

import base64
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from operon.api import frontdoor
from operon.api.runtime import loops
from operon.core.runtime import current_runtime
from operon.models import task_model
from operon.models.common import RunStatus, TaskFile
from tests.api.test_again import _post
from tests.api.test_compare import _done, _get, _Runs, costs, runs

__all__ = ["costs", "runs"]  # the fixtures of test_compare.py

_CLAUDE, _NO_KEY = "claude-sonnet-5-5", "gpt-6.1-sol"
# What the first run was given, and what OPERON_WORK_FOLDER names now ("set" is what it named for the "set" run).
_GIVEN = [("none", ""), ("none", "set"), ("files", ""), ("files", "set"), ("folder", ""), ("folder", "other"),
          ("set", "set"), ("set", "other"), ("set", "")]


@pytest.fixture
def folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, str]:
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPERON_MODEL_PROFILE", _CLAUDE)  # read only when a backend is "model"
    made = {"": ""}
    for name in ("picked", "set", "other"):
        folder = tmp_path.parent / f"{tmp_path.name}-{name}"
        folder.mkdir()
        made[name] = str(folder.resolve())
    return made


async def _first_runs(runs: _Runs, monkeypatch, folders, environment: str) -> dict[tuple[str, bool], str]:
    """One ended run per thing given and per follow-up or not, saved as a run of ``environment``."""
    async def saved(run_id: str) -> str:
        record = await runs.loop.run_store.get_run(run_id)
        record.environment = environment
        await runs.loop.run_store.save_state(record)
        return run_id

    earlier = await saved(await runs.make([_done()]))
    made = {}
    upload = TaskFile(name="data.csv", data=base64.b64encode(b"a,b\n").decode())
    for given, follow in product(("none", "files", "folder", "set"), (False, True)):
        monkeypatch.setenv("OPERON_WORK_FOLDER", folders["set"] if given == "set" else "")
        task: dict = {"files": [upload]} if given == "files" else {}
        if given == "folder":
            task["work_folder"] = folders["picked"]
        run_id = await runs.make([_done()], **task)
        if follow:
            record = await runs.loop.run_store.get_run(run_id)
            record.follow_up_of = earlier
            await runs.loop.run_store.save_state(record)
        made[given, follow] = await saved(run_id)
    return made


def _cases(default: str):
    """(choosable, given, set folder now, follow-up, first model, picked model, first mode, picked mode)."""
    firsts = (None, default, _CLAUDE, _NO_KEY, "gemini-not-a-model")
    for choosable in (True, False):
        picks = (None, default, _NO_KEY) if choosable else (None, default)
        if not choosable:  # no key is looked at, so two companies' models are one case
            firsts = tuple(model for model in firsts if model != _NO_KEY)
        for (given, now), first, picked in product(_GIVEN, firsts, picks):
            yield choosable, given, now, False, first, picked, None, None
        for first, picked in product(firsts, (None, default)):
            yield choosable, "none", "", True, first, picked, None, None
        for first_mode, picked_mode in product((None, "auto"), ("ask", "auto")):
            yield choosable, "none", "", False, default, None, first_mode, picked_mode


@pytest.mark.parametrize("environment", ["browser", "desktop"])
async def test_start_does_what_the_box_said(runs, monkeypatch, folders, environment: str) -> None:
    default = task_model.default_model(environment)
    made = await _first_runs(runs, monkeypatch, folders, environment)
    store, sent = runs.loop.run_store, []

    async def start_run(request):
        sent.append(request)
        return SimpleNamespace(run_id="started", status=RunStatus.RUNNING)

    async def nothing(*_args, **_kwargs) -> dict:
        return {}

    async def status_of(run_id: str) -> dict:
        return {"run_id": run_id}

    async def no_report(run_id: str) -> dict:
        return {"cost_usd": None}  # reading it is no check, and takes most of the time

    view = runs.loop
    monkeypatch.setattr(view, "start_run", start_run)
    monkeypatch.setattr(frontdoor, "run_status", status_of)
    monkeypatch.setattr(frontdoor, "build_report", no_report)
    monkeypatch.setattr(current_runtime(), "desktop_provider", SimpleNamespace(runs_on_host=True))
    if environment == "desktop":
        monkeypatch.setattr(frontdoor, "_environment_of", lambda run_id: "desktop")
        monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: True)
        monkeypatch.setattr(loops, "loop_for_run", lambda run_id: None)
        monkeypatch.setattr(loops, "desktop_read_view", lambda: view)
        monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: view)
        monkeypatch.setattr(loops, "ensure_desktop_provider", nothing)
        monkeypatch.setattr(loops, "replace_dead_desktop", nothing)

    wrong, allowed, refused = [], 0, 0
    for case in _cases(default):
        choosable, given, now, follow, first, picked, first_mode, picked_mode = case
        monkeypatch.setenv("OPERON_WORK_FOLDER", folders[now])
        for name in ("OPERON_BROWSER_BACKEND", "OPERON_DESKTOP_BACKEND"):
            monkeypatch.setenv(name, "computer_use" if choosable else "model")
        run_id = made[given, follow]
        record = await store.get_run(run_id)
        record.model, record.permission_mode = first, first_mode
        await store.save_state(record)
        picks = {key: value for key, value in (("model", picked), ("permission_mode", picked_mode)) if value}

        box = (await _get(f"/app/api/runs/{run_id}/again?" + "&".join(f"{k}={v}" for k, v in picks.items()))).json()
        sent.clear()
        response = await _post(f"/app/api/runs/{run_id}/again", picks)

        said = box["model_why"] or box["why_not"]
        allowed, refused = allowed + (not said), refused + bool(said)
        if bool(said) == (response.status_code == 202):
            wrong.append((case, said, response.status_code, response.json().get("detail")))
        elif not said:
            expected = picked or (first or default if choosable else None)
            replaced = box["model_note"] is not None
            if (sent[0].model, replaced) != (expected, not choosable and first is not None):
                wrong.append((case, "model sent", sent[0].model, box["model_note"]))

    assert not wrong, f"{len(wrong)} of {allowed + refused}: {wrong[:8]}"
    assert allowed > 40 and refused > 40, (allowed, refused)  # both sides are really walked
