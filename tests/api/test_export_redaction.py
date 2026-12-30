"""KAN-103: the run download is cleaned by default and holds no saved secret."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from operon.api import observer
from operon.api.run_export import effective_secret_steps, write_clean_zip
from operon.api.server import app
from operon.core import vault
from operon.core.secret_text import saved_json
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from operon.store.background_writer import bg_writer
from operon.store.private_screens import log_rows
from operon.store.run_logger import append_step_log
from tests.agent.test_kan426_saved_files import (
    BACKENDS,
    _Responses,
    _state,
    _step,
    _unreadable,
)
from tests.fixtures.step_rows import step_row

RUN_ID = "run-clean"
VAULT_VALUE = "hunter2-vault-value-XYZ"
ENV_KEY = "env-model-key-1234567890"
BEARER = "tok_live_abcdef1234567890"
USERINFO_PASSWORD = "p4ssw0rdUserinfo"
SHAPED_KEY = "sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2"


def _secret_action(text: str) -> dict:
    return {"action_type": "type", "text": text}


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_SECRETS", "off")  # stored values are masked even with the flag off
    vault.set_secret("bank", VAULT_VALUE)
    monkeypatch.setenv("GEMINI_API_KEY", ENV_KEY)
    runs = tmp_path / "runs"
    browser = tmp_path / "browser"
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(runs))
    monkeypatch.setenv("OPERON_BROWSER_ARTIFACTS_ROOT", str(browser))

    run_dir = runs / RUN_ID
    leak = f"{VAULT_VALUE} {ENV_KEY} Authorization: Bearer {BEARER} https://bob:{USERINFO_PASSWORD}@example.com/x {SHAPED_KEY}"
    for step in (1, 2, 3):
        (run_dir / f"step_{step}").mkdir(parents=True)
        (run_dir / f"step_{step}" / "before.png").write_bytes(b"png-before")
        (run_dir / f"step_{step}" / "after.png").write_bytes(b"png-after")
    rows = [
        {"step_index": 1, "policy_decision": {"action": {"action_type": "click"}}, "executed_action": {"action": {"action_type": "click"}}, "note": leak},
        {
            "step_index": 2,
            "policy_decision": {"action": _secret_action("{{secret:bank}}")},
            "executed_action": {"action": _secret_action("{{secret:bank}}")},
            "note": leak,
        },
        {"step_index": 3, "policy_decision": {"action": {"action_type": "wait"}}, "executed_action": {"action": {"action_type": "wait"}}},
    ]
    (run_dir / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (run_dir / "step_1" / "policy_model_io.json").write_text(json.dumps({"response": leak}), encoding="utf-8")
    (run_dir / "run.log").write_text(f"saw {leak}\n", encoding="utf-8")
    (run_dir / "settings.json").write_text(json.dumps({"GEMINI_API_KEY": ENV_KEY, "x": leak}), encoding="utf-8")
    video = browser / RUN_ID / "session_video" / "session.webm"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"webm-bytes")
    (run_dir / "state.json").write_text(
        AgentState(run_id=RUN_ID, intent="x", status=RunStatus.SUCCEEDED, step_count=3, artifact_paths=[str(video)]).model_dump_json(),
        encoding="utf-8",
    )
    return run_dir


def _zip(content: bytes) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(content))


def test_default_export_holds_no_secret(run: Path) -> None:
    resp = TestClient(app).get(f"/observer/api/export/{RUN_ID}")
    assert resp.status_code == 200
    archive = _zip(resp.content)
    names = archive.namelist()
    assert any(n.endswith("run.jsonl") for n in names)
    for name in names:
        data = archive.read(name)
        for raw in (VAULT_VALUE, ENV_KEY, BEARER, USERINFO_PASSWORD, SHAPED_KEY):
            assert raw.encode() not in data, f"{raw} left in {name}"
    assert b"[secret]" in archive.read(f"runs/{RUN_ID}/run.log")


def test_secret_step_screenshots_and_videos_are_dropped_and_listed(run: Path) -> None:
    archive = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content)
    names = archive.namelist()
    assert f"runs/{RUN_ID}/step_2/after.png" not in names
    assert f"runs/{RUN_ID}/step_2/before.png" not in names
    assert f"runs/{RUN_ID}/step_3/before.png" not in names
    assert f"runs/{RUN_ID}/step_1/after.png" in names
    assert f"runs/{RUN_ID}/step_3/after.png" in names
    assert not any(n.endswith(".webm") for n in names)
    manifest = json.loads(archive.read("export_manifest.json"))
    assert manifest["cleaned"] is True
    assert "screenshots can still show" in manifest["note"].lower()
    dropped = {d["file"]: d["reason"] for d in manifest["dropped"]}
    assert f"runs/{RUN_ID}/step_2/after.png" in dropped
    assert any(f.endswith("session.webm") for f in dropped)
    assert all(reason for reason in dropped.values())


def test_raw_export_needs_the_explicit_parameter(run: Path) -> None:
    client = TestClient(app)
    plain = _zip(client.get(f"/observer/api/export/{RUN_ID}").content)
    assert "export_manifest.json" in plain.namelist()
    raw = _zip(client.get(f"/observer/api/export/{RUN_ID}?raw=true").content)
    assert "export_manifest.json" not in raw.namelist()
    assert VAULT_VALUE.encode() in raw.read(f"runs/{RUN_ID}/run.log")
    assert any(n.endswith(".webm") for n in raw.namelist())


def test_export_with_no_vault_still_cleans_patterns(run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "empty-config"))
    archive = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content)
    data = archive.read(f"runs/{RUN_ID}/run.log")
    assert BEARER.encode() not in data and USERINFO_PASSWORD.encode() not in data


def test_zoom_crop_follows_before_png_and_is_kept_otherwise(run: Path) -> None:
    run_dir = run
    for step in (1, 2, 3):
        (run_dir / f"step_{step}" / "zoom_crop.png").write_bytes(b"png-crop")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/step_1/zoom_crop.png" in names  # the step before the secret one
    assert f"runs/{RUN_ID}/step_2/zoom_crop.png" not in names  # the secret step itself
    assert f"runs/{RUN_ID}/step_3/zoom_crop.png" not in names  # the step after it: a crop of the before shot
    assert f"runs/{RUN_ID}/step_3/after.png" in names


def test_an_unknown_image_after_a_secret_step_is_dropped(run: Path) -> None:
    (run / "step_3" / "annotated.png").write_bytes(b"png-other")
    (run / "step_1" / "annotated.png").write_bytes(b"png-other")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/step_3/annotated.png" not in names
    assert f"runs/{RUN_ID}/step_1/annotated.png" in names


def test_json_files_stay_valid_after_a_numeric_secret_is_masked(run: Path) -> None:
    vault.set_secret("pin", "4242")
    (run / "step_1" / "numbers.json").write_text(json.dumps({"x": 4242, "t": "pin 4242"}), encoding="utf-8")
    archive = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content)
    assert json.loads(archive.read(f"runs/{RUN_ID}/step_1/numbers.json")) == {"x": "[secret]", "t": "pin [secret]"}
    for line in archive.read(f"runs/{RUN_ID}/run.jsonl").decode().splitlines():
        json.loads(line)


def test_a_step_folder_with_no_log_row_is_dropped_when_the_run_holds_a_secret(run: Path) -> None:
    (run / "step_4").mkdir()  # a crash mid-step: files but no run.jsonl row
    (run / "step_4" / "before.png").write_bytes(b"png-before")
    (run / "step_4" / "after.png").write_bytes(b"png-after")
    (run / "step_5").mkdir()
    (run / "step_5" / "before.png").write_bytes(b"png-before")
    (run / "step_5" / "after.png").write_bytes(b"png-after")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/step_4/after.png" not in names
    assert f"runs/{RUN_ID}/step_4/before.png" not in names
    assert f"runs/{RUN_ID}/step_5/before.png" not in names  # follows an unlogged step
    assert f"runs/{RUN_ID}/step_5/after.png" not in names  # itself unlogged
    assert f"runs/{RUN_ID}/step_3/after.png" in names


def test_a_step_folder_with_no_log_row_is_kept_in_a_run_with_no_secret(run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "empty-config"))  # no vault
    rows = [r for r in (json.loads(x) for x in (run / "run.jsonl").read_text().splitlines()) if r["step_index"] != 2]
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")  # no secret step
    (run / "step_4").mkdir()
    (run / "step_4" / "after.png").write_bytes(b"png-after")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/step_4/after.png" in names
    assert f"runs/{RUN_ID}/step_2/before.png" in names


def test_the_bundle_does_not_follow_symlinks(run: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("private", encoding="utf-8")
    try:
        (run / "link.txt").symlink_to(outside)
    except OSError:
        pytest.skip("cannot create a symlink here")
    for url in (f"/observer/api/export/{RUN_ID}", f"/observer/api/export/{RUN_ID}?raw=true"):
        names = _zip(TestClient(app).get(url).content).namelist()
        assert not any(n.endswith("link.txt") for n in names)


def test_a_run_end_row_does_not_save_a_crashed_step_from_the_zip(run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (run / "step_4").mkdir()
    (run / "step_4" / "after.png").write_bytes(b"png-after")
    with (run / "run.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"run_id": RUN_ID, "step_index": 4, "status": "failed", "message": "crash"}) + "\n")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/step_4/after.png" not in names
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "empty-config"))  # no vault
    rows = [r for r in (json.loads(x) for x in (run / "run.jsonl").read_text().splitlines()) if r["step_index"] != 2]
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/step_4/after.png" in names


def test_an_image_outside_every_step_folder_is_dropped_when_the_run_holds_a_secret(run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (run / "overview.png").write_bytes(b"png-overview")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/overview.png" not in names
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "empty-config"))  # no vault
    rows = [r for r in (json.loads(x) for x in (run / "run.jsonl").read_text().splitlines()) if r["step_index"] != 2]
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/overview.png" in names


def test_a_crashed_secret_step_is_found_from_its_saved_policy_decision(run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "empty-config"))  # the vault entry is gone
    rows = [r for r in (json.loads(x) for x in (run / "run.jsonl").read_text().splitlines()) if r["step_index"] != 2]
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (run / "step_4").mkdir()
    (run / "step_4" / "after.png").write_bytes(b"png-after")
    (run / "step_4" / "policy_decision.json").write_text(json.dumps({"action": _secret_action("{{secret:bank}}")}), encoding="utf-8")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/step_4/after.png" not in names
    assert f"runs/{RUN_ID}/step_1/after.png" in names


def test_only_exactly_step_n_after_png_is_a_proven_after_screen(run: Path) -> None:
    (run / "step_3" / "after.jpg").write_bytes(b"jpg")
    (run / "step_3" / "sub").mkdir()
    (run / "step_3" / "sub" / "after.png").write_bytes(b"deep")
    names = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).namelist()
    assert f"runs/{RUN_ID}/step_3/after.png" in names
    assert f"runs/{RUN_ID}/step_3/after.jpg" not in names
    assert f"runs/{RUN_ID}/step_3/sub/after.png" not in names


def test_the_manifest_note_says_the_after_screen_of_the_next_step_is_kept(run: Path) -> None:
    manifest = json.loads(_zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content).read("export_manifest.json"))
    assert "after-screen of the step following a secret step is kept" in manifest["note"]


def test_one_export_reads_the_vault_once(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real = vault.stored_secret_values

    def counting(*, strict: bool = False):
        calls.append(1)
        return real(strict=strict)

    monkeypatch.setattr(vault, "stored_secret_values", counting)
    TestClient(app).get(f"/observer/api/export/{RUN_ID}")
    assert len(calls) == 1


def test_start_and_end_rows_of_the_real_shape_do_not_hide_or_log_a_step(run: Path) -> None:
    """KAN-257 rows: a run_start has no step_index; a run_end has the step count and no executed action."""
    rows = [json.loads(x) for x in (run / "run.jsonl").read_text().splitlines()]
    start = {"record_type": "run_start", "run_id": RUN_ID, "started_at": "2026-12-18T00:00:00Z", "environment": "live"}
    end = {"record_type": "run_end", "run_id": RUN_ID, "step_index": 4, "status": "failed", "message": "crash after typing"}
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in [start, *rows, end]) + "\n", encoding="utf-8")
    (run / "step_4").mkdir()
    (run / "step_4" / "after.png").write_bytes(b"png-after")
    archive = _zip(TestClient(app).get(f"/observer/api/export/{RUN_ID}").content)
    assert f"runs/{RUN_ID}/step_4/after.png" not in archive.namelist()  # a run_end row does not log step 4
    assert f"runs/{RUN_ID}/step_1/after.png" in archive.namelist()
    for line in archive.read(f"runs/{RUN_ID}/run.jsonl").decode().splitlines():
        json.loads(line)


def test_a_crashed_step_saved_with_a_word_like_secret_stored_is_still_a_secret_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    word = "sec" + "ret"
    vault.set_secret("BANK", word)
    step = tmp_path / "run" / "step_2"
    step.mkdir(parents=True)
    saved = saved_json({"action": {"action_type": "type", "text": "{{secret:BANK}}"}})
    (step / "policy_decision.json").write_text(saved, encoding="utf-8")
    vault.delete_secret("BANK")  # only the saved placeholder can say what the step typed
    assert effective_secret_steps(tmp_path / "run") == {2}


# ── KAN-477: a crashed step, found in the files its backend really wrote ──

PLACEHOLDER = "{{secret:bank}}"


@pytest.fixture
def empty_vault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is stored (the entry is gone), so only the saved placeholder can say what a step typed."""
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "empty-config"))


def _exported_after_crash(run_dir: Path, step: str, out: Path) -> list[str]:
    """The cleaned zip of a run whose step left an after screenshot and no run.jsonl row."""
    (run_dir / step / "after.png").write_bytes(b"png-after")
    write_clean_zip(run_dir, out)
    with zipfile.ZipFile(out) as archive:
        return archive.namelist()


@pytest.mark.parametrize("name", sorted(BACKENDS))
async def test_a_crashed_secret_step_is_found_in_the_files_its_backend_wrote(
    empty_vault: None, name: str, tmp_path: Path
) -> None:
    _client, decision, files = await _step(name, PLACEHOLDER, tmp_path)

    assert decision.action.text == PLACEHOLDER and "policy_decision.json" not in files
    assert effective_secret_steps(tmp_path / "run") == {1}
    assert "step_1/after.png" not in _exported_after_crash(tmp_path / "run", "step_1", tmp_path / "out.zip")


async def test_a_crashed_step_resumed_after_a_safety_check_is_found(empty_vault: None, tmp_path: Path) -> None:
    client = _Responses(PLACEHOLDER)
    client.reply["output"][0]["pending_safety_checks"] = [{"id": "sc_1", "message": "Check this."}]
    backend = BACKENDS["openai"][1](client)
    state = _state()
    frames = []
    for step in ("step_1", "step_2"):
        (tmp_path / "run" / step).mkdir(parents=True)
        path = tmp_path / "run" / step / "before.png"
        Image.new("RGB", (1280, 800), "white").save(path)
        frames.append(CaptureFrame(artifact_path=str(path), width=1280, height=800))
    paused = await backend.choose_action(state, await backend.perceive(frames[0], state))
    resumed = await backend.choose_action(state, await backend.perceive(frames[1], state))
    await bg_writer.flush()

    assert paused.action.action_type is ActionType.WAIT_FOR_USER and resumed.action.text == PLACEHOLDER
    assert len(client.sent) == 1
    # The paused step is logged, as the loop logs it; only the resumed one crashed.
    row = {"step_index": 1, "executed_action": {"action": paused.action.model_dump(mode="json")}}
    (tmp_path / "run" / "run.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert effective_secret_steps(tmp_path / "run") == {2}
    assert "step_2/after.png" not in _exported_after_crash(tmp_path / "run", "step_2", tmp_path / "out.zip")


async def test_a_placeholder_only_in_the_models_words_does_not_mark_the_step(empty_vault: None, tmp_path: Path) -> None:
    client_type, make = BACKENDS["adapter"]
    client = client_type(PLACEHOLDER)
    call = client.reply["choices"][0]["message"]["tool_calls"][0]["function"]
    call["name"], call["arguments"] = "click", json.dumps({"x": 500, "y": 500})
    backend = make(client)
    state = _state()
    step = tmp_path / "run" / "step_1"
    step.mkdir(parents=True)
    Image.new("RGB", (1280, 800), "white").save(step / "before.png")
    frame = CaptureFrame(artifact_path=str(step / "before.png"), width=1280, height=800)
    decision = await backend.choose_action(state, await backend.perceive(frame, state))
    await bg_writer.flush()

    assert decision.action.action_type is ActionType.CLICK
    assert PLACEHOLDER in (step / "model_parsed.json").read_text(encoding="utf-8")
    assert effective_secret_steps(tmp_path / "run") == set()


async def test_a_crashed_step_saved_while_secrets_could_not_be_read_is_marked(
    empty_vault: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _unreadable(monkeypatch)
    _client, _decision, files = await _step("gemini", PLACEHOLDER, tmp_path)

    assert PLACEHOLDER not in files["computer_use_parsed.json"]
    assert effective_secret_steps(tmp_path / "run") == {1}


@pytest.mark.parametrize("how", ["cleaned", "raw", "clean_zip"])
def test_no_export_carries_the_owner_file(run: Path, tmp_path: Path, how: str) -> None:
    """KAN-558: owner.json names this computer and a process; it stays here, in the raw download too."""
    (run / "owner.json").write_text(json.dumps({"pid": 1, "created": 1, "host": "my-own-pc"}), encoding="utf-8")
    if how == "clean_zip":
        write_clean_zip(run, tmp_path / "out.zip")
        data = (tmp_path / "out.zip").read_bytes()
    else:
        data = observer.build_run_bundle(RUN_ID, raw=how == "raw")

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        assert not any(name.endswith("owner.json") for name in names)
        assert not any(b"my-own-pc" in archive.read(name) for name in names)
        if how != "raw":
            dropped = json.loads(archive.read("export_manifest.json"))["dropped"]
            assert any(row["file"].endswith("owner.json") for row in dropped)


def test_a_secret_step_is_still_found_when_its_row_holds_an_odd_line_mark(tmp_path: Path) -> None:
    """KAN-503: the row was cut in two and lost, so with the vault entry since deleted the images shipped."""
    mark = "one\u2028two\u2029three\x85four"
    run_dir = tmp_path / "run"
    (run_dir / "step_1").mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(run_dir / "step_1" / "after.png")
    action = AgentAction(action_type=ActionType.TYPE, text="{{secret:gone}}")
    append_step_log(run_dir / "run.jsonl", step_row(ExecutedAction(action=action, success=True, detail=mark)))
    write_clean_zip(run_dir, tmp_path / "out.zip")
    assert "step_1/after.png" not in zipfile.ZipFile(tmp_path / "out.zip").namelist()
    assert [row["step_index"] for row in log_rows(run_dir)] == [1]
    assert effective_secret_steps(run_dir, stored=[]) == {1}


@pytest.mark.parametrize("raw", [False, True], ids=["cleaned", "raw"])
def test_kan_643_an_export_taken_as_the_run_ends_holds_the_last_step(
    run: Path, monkeypatch: pytest.MonkeyPatch, raw: bool
) -> None:
    state = AgentState.model_validate_json((run / "state.json").read_text(encoding="utf-8"))
    state.status = RunStatus.RUNNING
    (run / "state.json").write_text(state.model_dump_json(), encoding="utf-8")

    class RunEndsDuringTheZip(zipfile.ZipFile):
        def close(self) -> None:
            if state.status is RunStatus.RUNNING:  # every file of this zip has been read
                state.status = RunStatus.SUCCEEDED
                with (run / "run.jsonl").open("a", encoding="utf-8") as rows:
                    rows.write(json.dumps({"step_index": 4, "note": "the-last-step"}) + "\n")
                (run / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
            super().close()

    monkeypatch.setattr(observer, "ZipFile", RunEndsDuringTheZip)
    data = observer.build_run_bundle(RUN_ID, raw=raw)

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert b"the-last-step" in archive.read(f"runs/{RUN_ID}/run.jsonl")
        assert json.loads(archive.read(f"runs/{RUN_ID}/state.json"))["status"] == "succeeded"
