"""KAN-103: shots that leave the machine in a trace zip, GIF or video skip secret steps, like the run export."""

from __future__ import annotations

import json
import shutil
import zipfile

import pytest
from PIL import Image

from evals import demo_gif, run_video
from evals.dashboard import attach_traces, prepare, trace_files
from operon.api.run_export import MANIFEST_NAME
from operon.core import vault
from operon.store.private_screens import delete_private_screens

SECRET_ACTION = {"action_type": "type", "text": "{{secret:bank}}"}
KEY = "sk-" + "a1b2c3d4e5f6g7h8i9j0k1l2"


def _fake_run(root, name="r1"):
    """Four steps; step 2 types a secret, so its shots and step 3's before shot are secret."""
    run = root / name
    for i in range(1, 5):
        step = run / f"step_{i}"
        step.mkdir(parents=True)
        Image.new("RGB", (64, 48), (i * 30, 40, 90)).save(step / "before.png")
    Image.new("RGB", (64, 48), (0, 200, 0)).save(run / "step_4" / "after.png")
    rows = [
        {"step_index": i, "executed_action": {"action": SECRET_ACTION if i == 2 else {"action_type": "wait"}}, "note": f"key {KEY}"}
        for i in range(1, 5)
    ]
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (run / "state.json").write_text(json.dumps({"intent": "x"}), encoding="utf-8")
    (run / "session.webm").write_bytes(b"video")
    return run


def test_gif_frames_skip_secret_steps_and_the_step_after(tmp_path) -> None:
    shots = demo_gif.frames_of(_fake_run(tmp_path))
    assert [(p.parent.name, p.name) for p in shots] == [
        ("step_1", "before.png"),
        ("step_4", "before.png"),
        ("step_4", "after.png"),
    ]


def test_final_after_of_a_secret_last_step_is_left_out(tmp_path) -> None:
    run = _fake_run(tmp_path)
    rows = [json.loads(x) for x in (run / "run.jsonl").read_text().splitlines()]
    rows[3]["executed_action"]["action"] = SECRET_ACTION
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert all(p.name != "after.png" for p in demo_gif.frames_of(run))


@pytest.mark.parametrize("later_step", [False, True])
def test_kan_598_no_older_screen_is_the_final_frame_after_a_deleted_private_one(tmp_path, later_step) -> None:
    run = _fake_run(tmp_path)
    for name in ("step_3/after.png", "step_4/after.png"):
        Image.new("RGB", (64, 48)).save(run / name)
    (run / "step_4" / "private_screen").write_text("")
    if later_step:  # it saved a before.png only, which shows the private step's screen
        (run / "step_5").mkdir()
        shutil.copyfile(run / "step_1" / "before.png", run / "step_5" / "before.png")
        with (run / "run.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"step_index": 5, "executed_action": {"action": {"action_type": "wait"}}}) + "\n")
    delete_private_screens(run, tmp_path / "browser", tmp_path / "desktop")
    assert not (run / "step_4" / "after.png").exists() and (run / "step_3" / "after.png").is_file()
    assert [(p.parent.name, p.name) for p in demo_gif.frames_of(run)] == [("step_1", "before.png")]


def test_make_gif_and_video_use_only_the_kept_frames(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    run = _fake_run(tmp_path)
    assert demo_gif.make_gif(run, tmp_path / "d.gif", width=64) == 3
    assert run_video.make_video(run, tmp_path / "v.mp4", width=64, seconds_per_step=1, last_seconds=1) == 3 * 2


def test_trace_steps_skip_secret_steps(tmp_path) -> None:
    screens = tmp_path / "screens"
    _fake_run(screens, "task_a")
    (screens / "task_a.png").write_bytes(b"final")
    _final, steps, _run = trace_files(screens, "task_a")
    assert [n for n, _ in steps] == [1, 4]


def test_trace_zip_is_the_cleaned_bundle(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", "hunter2-vault-value-XYZ")
    screens = tmp_path / "screens"
    run = _fake_run(screens, "task_a")
    (run / "run.log").write_text("saw hunter2-vault-value-XYZ", encoding="utf-8")
    report = prepare(
        {"suite": "full", "mode": "browser", "started_at": "20261024T012945Z", "summary": {"tasks": 1},
         "results": [{"task": "task_a", "outcome": "success"}]},
        {},
    )
    uploaded: list = []

    def uploader(files):
        uploaded.extend(files)
        return [f"https://blob.example/{name}" for _, name in files]

    work = tmp_path / "work"
    work.mkdir()
    attach_traces(report, screens, uploader, work)
    archive = next(p for p, name in uploaded if name.endswith("trace.zip"))
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        blob = b"".join(z.read(n) for n in names if n.endswith((".jsonl", ".log")))
        manifest = json.loads(z.read(MANIFEST_NAME))
    assert KEY.encode() not in blob and b"hunter2" not in blob
    assert "step_2/before.png" not in names and "step_3/before.png" not in names
    assert "step_1/before.png" in names and "session.webm" not in names
    assert {d["file"] for d in manifest["dropped"]} >= {"session.webm", "step_2/before.png"}


def test_without_operon_no_run_folder_is_uploaded(tmp_path, monkeypatch, capsys) -> None:
    from evals import dashboard

    monkeypatch.setattr(dashboard, "_run_export", lambda: None)
    screens = tmp_path / "screens"
    _fake_run(screens, "task_a")
    final, steps, run_dir = trace_files(screens, "task_a")
    assert steps == [] and run_dir is None


def test_captions_are_cleaned_like_the_export(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", "hunter2-vault-value-XYZ")
    run = _fake_run(tmp_path)
    (run / "state.json").write_text(json.dumps({"intent": f"log in with hunter2-vault-value-XYZ and {KEY}"}), encoding="utf-8")
    rows = [{"step_index": 1, "executed_action": {"action": {"action_type": "type", "text": f"hunter2-vault-value-XYZ {KEY}"}}}]
    (run / "run.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    task = demo_gif.task_of(run)
    action = run_video.actions_of(run)[1]
    for text in (task, action):
        assert "hunter2" not in text and KEY not in text and "[secret]" in text


def test_graded_final_screen_is_left_out_when_the_last_step_typed_a_secret(tmp_path) -> None:
    screens = tmp_path / "screens"
    run = _fake_run(screens, "task_a")
    (screens / "task_a.png").write_bytes(b"final")
    assert trace_files(screens, "task_a")[0] is not None  # last step is not secret
    rows = [json.loads(x) for x in (run / "run.jsonl").read_text().splitlines()]
    rows[3]["executed_action"]["action"] = SECRET_ACTION
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert trace_files(screens, "task_a")[0] is None


def _add_unlogged_step(run):
    step = run / "step_5"  # a crash after typing, before the log row was written
    step.mkdir()
    Image.new("RGB", (64, 48), (9, 9, 9)).save(step / "before.png")
    Image.new("RGB", (64, 48), (8, 8, 8)).save(step / "after.png")


def test_gif_and_video_frames_leave_out_an_unlogged_step_in_a_run_with_a_secret(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    run = _fake_run(tmp_path)
    _add_unlogged_step(run)
    shots = [(p.parent.name, p.name) for p in demo_gif.frames_of(run)]
    assert not any(name == "step_5" for name, _ in shots)
    assert demo_gif.make_gif(run, tmp_path / "d.gif", width=64) == 2
    assert run_video.make_video(run, tmp_path / "v.mp4", width=64, seconds_per_step=1, last_seconds=1) == 2 * 2


def test_unlogged_step_is_kept_in_media_and_traces_when_the_run_holds_no_secret(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "empty-config"))
    run = _fake_run(tmp_path)
    rows = [json.loads(x) for x in (run / "run.jsonl").read_text().splitlines()]
    rows[1]["executed_action"]["action"] = {"action_type": "wait"}
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    _add_unlogged_step(run)
    assert ("step_5", "after.png") in [(p.parent.name, p.name) for p in demo_gif.frames_of(run)]
    screens = tmp_path / "screens"
    run2 = _fake_run(screens, "task_a")
    (run2 / "run.jsonl").write_text("\n".join(json.dumps({"step_index": i, "executed_action": {"action": {"action_type": "wait"}}}) for i in range(1, 5)), encoding="utf-8")
    _add_unlogged_step(run2)
    (screens / "task_a.png").write_bytes(b"final")
    final, steps, _ = trace_files(screens, "task_a")
    assert final is not None and [n for n, _ in steps] == [1, 2, 3, 4, 5]


def test_trace_files_leave_out_an_unlogged_step_and_the_final_screen_after_a_secret(tmp_path) -> None:
    screens = tmp_path / "screens"
    run = _fake_run(screens, "task_a")
    _add_unlogged_step(run)
    (screens / "task_a.png").write_bytes(b"final")
    final, steps, _ = trace_files(screens, "task_a")
    assert [n for n, _ in steps] == [1, 4]
    assert final is None  # the last step has no row, so it may hold the typed secret


def _crash_row(run, step_index):
    """What mark_run_failed() leaves: a run_end row carrying the step count, and no step row."""
    with (run / "run.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("\n" + json.dumps({"run_id": "r1", "step_index": step_index, "status": "failed", "message": "crash"}) + "\n")


def test_a_run_end_row_does_not_make_a_crashed_step_count_as_logged(tmp_path, monkeypatch) -> None:
    from operon.api.run_export import effective_secret_steps

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    run = _fake_run(tmp_path)
    _add_unlogged_step(run)
    _crash_row(run, 5)
    assert 5 in effective_secret_steps(run)
    assert not any(p.parent.name == "step_5" for p in demo_gif.frames_of(run))
    screens = tmp_path / "screens"
    run2 = _fake_run(screens, "task_a")
    _add_unlogged_step(run2)
    _crash_row(run2, 5)
    (screens / "task_a.png").write_bytes(b"final")
    final, steps, _ = trace_files(screens, "task_a")
    assert [n for n, _ in steps] == [1, 4] and final is None


def test_a_run_end_row_with_no_secret_in_the_run_keeps_the_step(tmp_path, monkeypatch) -> None:
    from operon.api.run_export import effective_secret_steps

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "empty-config"))
    run = _fake_run(tmp_path)
    rows = [json.loads(x) for x in (run / "run.jsonl").read_text().splitlines()]
    rows[1]["executed_action"]["action"] = {"action_type": "wait"}
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    _add_unlogged_step(run)
    _crash_row(run, 5)
    assert effective_secret_steps(run) == set()
    assert ("step_5", "after.png") in [(p.parent.name, p.name) for p in demo_gif.frames_of(run)]


def _unreadable_only_secret(tmp_path, monkeypatch) -> None:
    """One real stored secret that cannot be read (its file is not valid UTF-8, nothing mocked) and nothing else."""
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    folder = vault.vault_dir()
    folder.mkdir(parents=True)
    (folder / "broken.secret").write_bytes(b"\xff\xfe\x80")
    assert vault.stored_secret_values() == []  # the default read skips it
    with pytest.raises(vault.SecretError):
        vault.stored_secret_values(strict=True)


def _run_with_an_unlogged_step(root, name="r1"):
    """Two logged steps and a third folder with no log row (a crashed step)."""
    run = root / name
    for i in range(1, 4):
        step = run / f"step_{i}"
        step.mkdir(parents=True)
        Image.new("RGB", (64, 48), (i * 30, 40, 90)).save(step / "before.png")
    Image.new("RGB", (64, 48), (0, 200, 0)).save(run / "step_3" / "after.png")
    rows = [{"step_index": i, "executed_action": {"action": {"action_type": "wait"}}} for i in (1, 2)]
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (run / "state.json").write_text(json.dumps({"intent": "x"}), encoding="utf-8")
    return run


def test_an_unreadable_stored_secret_withholds_the_gif_and_video_frames(tmp_path, monkeypatch, capsys) -> None:
    _unreadable_only_secret(tmp_path, monkeypatch)
    run = _run_with_an_unlogged_step(tmp_path)
    with pytest.raises(demo_gif.FramesWithheld) as withheld:
        demo_gif.frames_of(run)
    # make_gif and make_video end with that one message, not a second "no step screenshots"
    for make in (
        lambda: demo_gif.make_gif(run, tmp_path / "d.gif", width=64),
        lambda: run_video.make_video(run, tmp_path / "v.mp4", width=64),
    ):
        with pytest.raises(demo_gif.FramesWithheld) as exc:
            make()
        assert str(exc.value) == "the screenshots were left out because a stored secret could not be read"
    message = str(withheld.value)
    assert "stored secret could not be read" in message and "broken" not in message and "hunter2" not in message
    assert demo_gif.main(["--run", str(run), "--out", str(tmp_path / "c.gif")]) == 1
    err = capsys.readouterr().err
    assert err.count("stored secret could not be read") == 1 and "no step screenshots" not in err and "broken" not in err


def test_an_unreadable_stored_secret_withholds_the_dashboard_screens(tmp_path, monkeypatch, capsys) -> None:
    _unreadable_only_secret(tmp_path, monkeypatch)
    screens = tmp_path / "screens"
    _run_with_an_unlogged_step(screens, "task_a")
    (screens / "task_a.png").write_bytes(b"final")
    final, steps, run_dir = trace_files(screens, "task_a")
    assert final is None and steps == [] and run_dir is None
    err = capsys.readouterr().err
    assert "stored secret could not be read" in err and "hunter2" not in err
