"""KAN-677: a step names only the answer files its call saved. Offline: scripted clients."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from operon.agent.backends import browser_computer_use as gemini_module
from operon.agent.backends.base import BackendCompatibilityError, ModelBlockedError
from operon.agent.backends.model_adapter import backend as open_weight_module
from operon.models.common import StepRequest
from operon.models.logs import ModelDebugArtifacts
from operon.store.background_writer import bg_writer
from operon.store.replay import render_run_replay
from tests.agent.backends.model_adapter import test_openai_lost_calls as gpt
from tests.agent.backends.model_adapter.conftest import chat_reply, tool_call
from tests.agent.test_words_only_stop import _loop_with_backend, _rows, _start
from tests.clients import test_kan626_cost as claude
from tests.clients import test_kan637_cost as others

NEITHER = {"raw": False, "parsed": False}
RAW_ONLY = {"raw": True, "parsed": False}
BOTH = {"raw": True, "parsed": True}


async def _named(debug: ModelDebugArtifacts | None) -> dict[str, bool]:
    """Which answer files the record names; every one it names must exist."""
    await bg_writer.flush()
    assert debug is not None
    paths = {"raw": debug.raw_response_artifact_path, "parsed": debug.parsed_artifact_path}
    for name, path in paths.items():
        assert path is None or Path(path).is_file(), f"{name}: {path} was never written"
    assert debug.prompt_artifact_path and Path(debug.prompt_artifact_path).is_file()
    return {name: path is not None for name, path in paths.items()}


async def test_gpt_names_no_answer_file_when_every_try_failed(monkeypatch, tmp_path: Path) -> None:
    client, _ = gpt._client(monkeypatch, gpt.TIMEOUT)
    backend = gpt._backend(client)
    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(others._frame(tmp_path), others._state())
    assert await _named(backend.latest_debug_artifacts()) == NEITHER


async def test_open_weight_failed_call_names_no_answer_file(tmp_path: Path) -> None:
    backend = others._compat_backend(others.Script(httpx.ReadTimeout("slow")))
    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(others._frame(tmp_path), others._state())
    assert await _named(backend.latest_debug_artifacts()) == NEITHER


async def test_gemini_failed_call_names_no_answer_file(tmp_path: Path) -> None:
    backend = others._gemini_backend(others.Script(httpx.ReadTimeout("slow")))
    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(others._frame(tmp_path), others._state())
    assert await _named(backend.latest_debug_artifacts()) == NEITHER


async def test_claude_failed_call_names_no_answer_file(tmp_path: Path) -> None:
    backend = claude._backend(claude._client(claude.Script(*[httpx.ReadTimeout("slow")] * 9)))
    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(claude._frame(tmp_path), claude._state())
    assert await _named(backend.latest_debug_artifacts()) == NEITHER


async def test_a_gpt_step_cut_off_on_every_try_records_no_answer_file(monkeypatch, tmp_path: Path) -> None:
    client, _ = gpt._client(monkeypatch, gpt.CUT)
    loop, run_store = _loop_with_backend(tmp_path, gpt._backend(client))
    run = await _start(loop)

    await loop.step_run(StepRequest(run_id=run.run_id))

    await bg_writer.flush()
    (row,) = _rows(run_store, run.run_id)
    for stage in ("perception_debug", "policy_debug"):
        debug = row[stage]
        assert debug["raw_response_artifact_path"] is None and debug["parsed_artifact_path"] is None
        for key, path in debug.items():
            if key.endswith("_artifact_path") and path is not None:
                assert Path(path).is_file(), f"{stage}.{key}: {path} was never written"
    state = await run_store.get_run(run.run_id)
    assert state is not None  # a paused step adds nothing here today, so this only rules out made-up names
    assert [p for p in state.artifact_paths if not Path(p).is_file()] == []
    assert {Path(p).name for p in state.artifact_paths}.isdisjoint({"model_raw.json", "model_parsed.json"})
    replay = render_run_replay(run.run_id, root_dir=run_store.root_dir)
    for label in ("perception_raw", "perception_parsed", "policy_decision"):
        assert f"  {label}: none" in replay.splitlines()


async def test_a_claude_refusal_names_the_raw_answer_only(tmp_path: Path) -> None:
    backend = claude._backend(claude._client(claude.Script(claude._reply(stop_reason="refusal"))))
    with pytest.raises(ModelBlockedError):
        await backend.perceive(claude._frame(tmp_path), claude._state())
    debug = backend.latest_debug_artifacts()
    assert await _named(debug) == RAW_ONLY and debug.usage is not None


def _good(name: str, monkeypatch):
    if name == "gpt":
        return gpt._backend(gpt._client(monkeypatch, gpt.ANSWER)[0])
    if name == "claude":
        return claude._backend(claude._client(claude.Script(claude._reply())))
    if name == "gemini":
        return others._gemini_backend(others.Script(others._turn(), others._turn()))
    return others._compat_backend(others.Script(chat_reply(tool_calls=[tool_call("click", x=500, y=500)])))


@pytest.mark.parametrize("name", ["gpt", "claude", "gemini", "open-weight"])
async def test_a_good_call_names_both_answer_files(name: str, monkeypatch, tmp_path: Path) -> None:
    backend = _good(name, monkeypatch)
    await backend.perceive(others._frame(tmp_path), others._state())
    assert await _named(backend.latest_debug_artifacts()) == BOTH


@pytest.mark.parametrize(("name", "module"), [("gemini", gemini_module), ("open-weight", open_weight_module)])
async def test_a_reply_that_cannot_be_handled_names_the_raw_answer_only(
    name: str, module, monkeypatch, tmp_path: Path
) -> None:
    def broken(*args: object) -> None:
        raise ValueError("cannot handle this reply")

    backend = _good(name, monkeypatch)
    monkeypatch.setattr(module, "build_policy_decision", broken)
    with pytest.raises(ValueError, match="cannot handle"):
        await backend.perceive(others._frame(tmp_path), others._state())
    debug = backend.latest_debug_artifacts()
    assert await _named(debug) == RAW_ONLY and debug.usage is not None
