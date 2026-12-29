"""KAN-571: what the loop does with the small frames and the saved pictures, with no screen and no server."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from tests.agent.test_loop_fresh_look import CLICK, _setup


async def test_only_the_actions_own_frames_are_kept_for_the_next_step(tmp_path, monkeypatch) -> None:
    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=False, action=CLICK, peek=None)
    pending = [b"stale"]  # left over from before this action (a start page, a wait before the screenshot)

    def pop_small_frames() -> list[bytes]:
        taken = list(pending)
        pending.clear()
        return taken

    loop.executor = SimpleNamespace(pop_small_frames=pop_small_frames)
    loop._drop_stale_dialog = lambda ctx: None
    loop._set_dialog_policy = lambda ctx: None
    loop._disarm_dialog_accept = Mock()
    loop._execute_attempt = AsyncMock()
    for name in ("_absorb_dialog_message", "_note_cancelled_dialog", "_pass_on_change_note", "_check_expected_change"):
        setattr(loop, name, lambda ctx: None)
    loop._verify_attempt = loop._check_done_proof = loop._check_done_claim = AsyncMock()
    loop._planner_report = AsyncMock(return_value=True)

    await loop._execute_and_verify_stage(ctx)  # the action leaves no frames
    assert loop._peek("r1").small_frames == []

    loop._execute_attempt = AsyncMock(side_effect=lambda ctx: pending.append(b"moved"))
    await loop._execute_and_verify_stage(ctx)
    assert loop._peek("r1").small_frames == [b"moved"]


async def test_a_step_run_again_in_the_same_folder_drops_the_first_tries_pictures(tmp_path, monkeypatch) -> None:
    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=False, action=CLICK, peek=None)
    monkeypatch.setenv("OPERON_SMART_CAPTURE", "true")
    loop.perception_service = SimpleNamespace(add_step_images=Mock())
    old = [tmp_path / name for name in ("smart_frame_1.jpg", "smart_frame_4.jpg", "smart_closeup.png")]
    for path in old:
        path.write_bytes(b"first try")
    loop._scratch("r1").small_frames = [b"new"]

    await loop._smart_capture_stage(ctx)

    assert (tmp_path / "smart_frame_1.jpg").read_bytes() == b"new"
    assert not old[1].exists() and not old[2].exists()
    assert (tmp_path / "before.png").exists()


async def test_an_old_picture_that_cannot_be_deleted_still_gives_the_backend_this_tries_pictures(
    tmp_path, monkeypatch
) -> None:
    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=False, action=CLICK, peek=None)
    monkeypatch.setenv("OPERON_SMART_CAPTURE", "true")
    add = Mock()
    loop.perception_service = SimpleNamespace(add_step_images=add)
    loop._recovered = Mock()
    (tmp_path / "smart_closeup.png").write_bytes(b"first try")

    def locked(self, missing_ok: bool = False) -> None:  # as a file another program holds open on Windows
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "unlink", locked)

    await loop._smart_capture_stage(ctx)

    add.assert_called_once_with([], "r1", ctx.frame.artifact_path)
    loop._recovered.assert_called_once()
