"""KAN-409: the observer and the front door's step dicts follow the export's secret rules (KAN-103)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from operon.api import frontdoor, observer
from operon.api.runtime import loops
from operon.api.server import app
from operon.core import vault
from operon.models.common import RunStatus
from operon.models.policy import ActionType
from operon.models.state import AgentState
from tests.api.test_step_feed import RUN_ID, SECRET, _act, _row, _write


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("OPERON_BROWSER_ARTIFACTS_ROOT", str(tmp_path / "browser"))
    vault.set_secret("bank", SECRET)
    run_dir = tmp_path / "runs" / RUN_ID
    run_dir.mkdir(parents=True)
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path / "runs"))
    monkeypatch.setattr(loops, "loop_for_run", lambda run_id: loop)
    return run_dir


def _secret_run(run: Path) -> None:
    """Step 1 is plain, step 2 types a vault placeholder and the page echoes the value, step 3 is plain."""
    typed = _act(action_type=ActionType.TYPE, text="{{secret:bank}}")
    long_text = "x" * 70 + SECRET  # the value sits across the 80-character cut of the action summary
    _write(run, [
        _row(run, 1, _act(action_type=ActionType.TYPE, text=long_text), thought=f"I will use {SECRET}.", detail=f"typed {SECRET}"),
        _row(run, 2, typed, thought=f"Typing it ({SECRET}).", detail=f"field now shows {SECRET}"),
        _row(run, 3, _act(action_type=ActionType.STOP, text=f"Done, code {SECRET}")),
    ])
    (run / "state.json").write_text(
        AgentState(run_id=RUN_ID, intent="x", status=RunStatus.SUCCEEDED, step_count=3).model_dump_json(), encoding="utf-8")


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def test_the_artifact_route_refuses_a_secret_steps_images_and_serves_a_normal_one(run: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    _secret_run(run)
    auth = {"X-API-Key": "s3cret"}

    async def get(name: str) -> httpx.Response:
        async with _client() as client:
            return await client.get("/observer/api/artifact", params={"path": str(run / name)}, headers=auth)

    assert (await get("step_1/after.png")).content == b"after"
    for name in ("step_2/before.png", "step_2/after.png", "step_3/before.png"):  # the step after a secret one: its before-screen
        assert (await get(name)).status_code == 404
    (run / "step_2" / "zoom_crop.png").write_bytes(b"zoom")
    assert (await get("step_2/zoom_crop.png")).status_code == 404
    assert (await get("step_3/after.png")).status_code == 200


async def test_the_artifact_route_serves_everything_in_a_run_with_no_secret(run: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "other-config"))  # an empty vault
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    async with _client() as client:
        for name in ("before.png", "after.png"):
            response = await client.get("/observer/api/artifact", params={"path": str(run / "step_1" / name)}, headers={"X-API-Key": "s3cret"})
            assert response.status_code == 200


def test_the_front_door_step_dicts_mask_the_stored_value_and_drop_a_secret_steps_screenshot(run: Path) -> None:
    _secret_run(run)
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=run.parent))
    steps = frontdoor._steps(loop, RUN_ID)
    assert SECRET not in json.dumps(steps)
    assert steps[0]["action"].startswith("type \"" + "x" * 70) and "[secret]" in steps[0]["action"]
    assert "[secret]" in steps[0]["why"] and "[secret]" in steps[0]["detail"] and "[secret]" in steps[0]["text"]
    assert "[secret]" in steps[2]["text"]
    assert steps[0]["screenshot"].endswith("after.png")
    assert steps[1]["screenshot"] is None  # the secret step
    assert steps[2]["screenshot"].endswith("after.png")  # the step after keeps its after-screen only


def test_the_observer_snapshot_masks_text_and_hides_a_secret_steps_image_paths(run: Path) -> None:
    _secret_run(run)
    snapshot = observer.load_run_snapshot(RUN_ID)
    assert SECRET not in json.dumps(snapshot)
    by_index = {step["step_index"]: step for step in snapshot["steps"]}
    assert "[secret]" in by_index[1]["plan"]["rationale"] and "[secret]" in by_index[1]["execution"]["detail"]
    assert "[secret]" in by_index[1]["execution"]["action"]["text"]
    assert by_index[1]["before_artifact_path"] and by_index[1]["after_artifact_path"]
    assert by_index[2]["before_artifact_path"] is None and by_index[2]["after_artifact_path"] is None
    assert by_index[3]["before_artifact_path"] is None and by_index[3]["after_artifact_path"]
    shown = [e["detail"] for e in snapshot["event_log"] if e["event"] == "screenshot_captured"]
    assert shown[0] is not None and shown[1] is None and shown[2] is None
