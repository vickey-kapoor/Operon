"""KAN-251: Claude and GPT runs record and replay (recording format 2), with no model and no key."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from evals import replay as rp

SETTINGS = {"OPERON_DESKTOP_PLATFORM": "windows", "OPERON_DESKTOP_BACKEND": "model", "OPERON_HARNESS_PROFILE": "thin"}


def _claude_call(name: str, call_id: str, **tool_input) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "toolset_name": "computer", "input": tool_input}


def _claude(*blocks: dict, stop_reason: str = "tool_use") -> dict:
    return {"content": list(blocks), "stop_reason": stop_reason}


CLAUDE_TURNS = [
    _claude(_claude_call("left_click", "t1", coordinate=[200, 120])),
    _claude(_claude_call("type", "t2", text="hello")),
    _claude({"type": "text", "text": "Done."}, stop_reason="end_turn"),
]

RESPONSES_TURNS = [
    {"id": "r1", "output": [{"type": "computer_call", "call_id": "c1", "pending_safety_checks": [],
                             "actions": [{"type": "click", "x": 200, "y": 120}]}]},
    {"id": "r2", "output": [{"type": "computer_call", "call_id": "c2", "pending_safety_checks": [],
                             "actions": [{"type": "type", "text": "hello"}]}]},
    {"id": "r3", "status": "completed", "output": [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]}]},
]


def _chat(tool_calls: list[dict]) -> dict:
    message = {"role": "assistant", "content": None, "tool_calls": tool_calls}
    return {"choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}


def _fn(name: str, call_id: str, **arguments) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


CHAT_TURNS = [
    _chat([_fn("click", "c1", x=200, y=120)]),
    _chat([_fn("type", "c2", text="hello")]),
    _chat([_fn("done", "c3", summary="Done.")]),
]

CASES = {
    "claude": ("claude-sonnet-5-5", CLAUDE_TURNS),
    "openai_responses": ("openai-computer-use", RESPONSES_TURNS),
    "openai_chat": ("qwen3-vl-32b", CHAT_TURNS),
}


def real_run(tmp_path: Path, fmt: str) -> dict:
    """A run folder as the real backend leaves it (the loop and the backend write it), recorded."""
    profile, turns = CASES[fmt]
    settings = {**SETTINGS, "OPERON_MODEL_PROFILE": profile}
    with rp.loop_environment(settings):
        run = asyncio.run(rp.run_turns(turns, mode="desktop", intent="Type hello", width=1280, height=800,
                                       root=tmp_path, max_steps=10, fmt=fmt, profile=profile))
    assert run.status == "succeeded", run.status
    return rp.record_run(run.run_dir, task=f"{fmt}-hello", mode="desktop", outcome="success")


@pytest.mark.parametrize("fmt", sorted(CASES))
def test_a_model_run_records_and_replays_the_same(tmp_path, fmt):
    recording = real_run(tmp_path, fmt)
    assert recording["format"] == 2
    assert recording["answer_format"] == fmt
    assert recording["model_profile"] == CASES[fmt][0]
    assert recording["turns"] == CASES[fmt][1]
    assert [s["action"]["action_type"] for s in recording["steps"]] == ["click", "type", "stop"]
    result = asyncio.run(rp.replay(json.loads(json.dumps(recording))))
    assert result.ok, result.message
    assert (result.matched_steps, result.total_steps) == (3, 3)
    assert result.turns_used == result.turns_recorded == 3
    assert result.model_view_changes == []


@pytest.mark.parametrize("fmt", sorted(CASES))
def test_a_changed_action_fails_at_its_step(tmp_path, fmt):
    recording = real_run(tmp_path, fmt)
    recording["steps"][1]["action"]["text"] = "goodbye"
    result = asyncio.run(rp.replay(recording))
    assert not result.ok
    assert "step 2" in result.message and "'goodbye'" in result.message
    assert (result.matched_steps, result.total_steps) == (1, 3)


@pytest.mark.parametrize("fmt", sorted(CASES))
def test_a_replay_that_wants_more_answers_is_told_the_replay_ended(tmp_path, fmt):
    recording = real_run(tmp_path, fmt)
    result = asyncio.run(rp.replay({**recording, "turns": recording["turns"][:1]}))
    assert not result.ok  # the loop asked for an answer the real run did not have


def test_the_claude_zoom_turns_of_a_step_are_all_kept(tmp_path):
    """computer_use_turns.json lists every turn of a step; a step with only computer_use_raw.json has one."""
    step = tmp_path / "step_1"
    step.mkdir()
    (step / "computer_use_raw.json").write_text(json.dumps({"content": [], "n": 2}), encoding="utf-8")
    assert rp._step_answers("claude", step) == [{"content": [], "n": 2}]
    (step / "computer_use_turns.json").write_text(json.dumps([{"n": 1}, {"n": 2}]), encoding="utf-8")
    assert rp._step_answers("claude", step) == [{"n": 1}, {"n": 2}]
    assert rp._step_answers("openai_responses", step) == []  # no model_raw.json: no model call this step
    (step / "model_raw.json").write_text(json.dumps({"id": "r"}), encoding="utf-8")
    assert rp._step_answers("openai_chat", step) == [{"id": "r"}]


def test_a_profile_missing_from_the_registry_is_refused(tmp_path):
    recording = real_run(tmp_path, "claude")
    for edit in ({"model_profile": "no-such-model"},
                 {"model_profile": None, "settings": {**recording["settings"], "OPERON_MODEL_PROFILE": "no-such-model"}}):
        with pytest.raises(rp.RecordingError, match="no-such-model"):
            asyncio.run(rp.replay({**recording, **edit}))
    run_dir = next((tmp_path / "runs").iterdir())
    settings = json.loads((run_dir / "settings.json").read_text())
    settings["OPERON_MODEL_PROFILE"] = "no-such-model"
    (run_dir / "settings.json").write_text(json.dumps(settings))
    with pytest.raises(rp.RecordingError, match="no-such-model"):
        rp.record_run(run_dir, task="t", mode="desktop")


def test_a_model_run_with_no_profile_is_refused(tmp_path):
    run_dir_recording = real_run(tmp_path, "claude")
    settings = {k: v for k, v in run_dir_recording["settings"].items() if k != "OPERON_MODEL_PROFILE"}
    with pytest.raises(rp.RecordingError, match="OPERON_MODEL_PROFILE"):
        asyncio.run(rp.replay({**run_dir_recording, "model_profile": None, "settings": settings}))


def test_a_model_run_replays_without_any_key_or_client(tmp_path, monkeypatch):
    """No constructor of a real client runs, and no key is read."""
    from operon.agent.backends.model_adapter.transports.openai_compat import (
        OpenAICompatClient,
    )
    from operon.agent.backends.model_adapter.transports.openai_responses import (
        OpenAIResponsesClient,
    )
    from operon.clients.anthropic_computer_use import AnthropicComputerUseHttpClient

    recordings = {fmt: real_run(tmp_path / fmt, fmt) for fmt in CASES}

    def refuse(*_args, **_kwargs):
        raise AssertionError("a replay built a real model client")

    for client in (AnthropicComputerUseHttpClient, OpenAICompatClient, OpenAIResponsesClient):
        monkeypatch.setattr(client, "__init__", refuse)
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENWEIGHT_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    for recording in recordings.values():
        assert asyncio.run(rp.replay(recording)).ok


def test_a_format_1_recording_still_replays_as_gemini():
    from evals.scripted_recordings import call, done

    with rp.loop_environment({"OPERON_DESKTOP_PLATFORM": "windows"}):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            run = asyncio.run(rp.run_turns([call("launch_app", app="notepad"), done()], mode="desktop", intent="x",
                                           width=640, height=400, root=Path(tmp), max_steps=5))
            recording = rp.record_run(run.run_dir, task="t", mode="desktop")
    recording["format"] = 1
    for key in ("answer_format", "model_profile", "model_view"):
        recording.pop(key)
    assert asyncio.run(rp.replay(recording)).ok


def test_the_tool_fingerprint_is_the_list_each_backend_sends(tmp_path):
    """KAN-245: not Gemini's function declarations for a Claude or GPT recording."""
    names = {fmt: real_run(tmp_path / fmt, fmt)["model_view"]["tools"]["names"] for fmt in CASES}
    assert names["openai_responses"] == ["computer", "launch_app"]
    assert names["claude"] == ["computer_toolset_20260801", "launch_app"]
    assert "click" in names["openai_chat"] and "launch_app" not in names["claude"][:1]


def test_a_change_to_the_tool_list_a_backend_sends_shows_up(tmp_path, monkeypatch):
    from operon.agent.backends.model_adapter import openai_native
    from operon.agent.backends.model_adapter.formats import neutral_tools as nt
    from operon.clients import anthropic_computer_use as acu

    recordings = {fmt: real_run(tmp_path / fmt, fmt) for fmt in CASES}
    extra = {"type": "function", "name": "extra_tool", "description": "x", "parameters": {"type": "object"}}
    original_custom, original_neutral, original_launch = openai_native._custom_tools, nt.neutral_tools, acu.launch_app_tool
    patches = {
        "openai_responses": lambda: monkeypatch.setattr(openai_native, "_custom_tools", lambda e: [*original_custom(e), extra]),
        "openai_chat": lambda: monkeypatch.setattr(nt, "neutral_tools", lambda e: [*original_neutral(e), extra]),
        "claude": lambda: monkeypatch.setattr(acu, "launch_app_tool", lambda *a, **k: {**original_launch(*a, **k), "description": "new"}),
    }
    for fmt, patch in patches.items():
        assert asyncio.run(rp.replay(json.loads(json.dumps(recordings[fmt])))).model_view_changes == []
        patch()
        changes = asyncio.run(rp.replay(json.loads(json.dumps(recordings[fmt])))).model_view_changes
        assert changes and "different tools" in changes[0], fmt
        monkeypatch.undo()


@pytest.mark.parametrize("fmt", ["openai_responses", "openai_chat", "claude"])
def test_a_gemini_only_tool_change_does_not_show_for_a_model_recording(tmp_path, monkeypatch, fmt):
    import operon.agent.tools as tools

    recording = real_run(tmp_path, fmt)
    original = tools.function_declarations
    monkeypatch.setattr(tools, "function_declarations", lambda enabled: [*original(enabled), {"name": "gemini_only"}])
    assert asyncio.run(rp.replay(recording)).model_view_changes == []


def test_a_tool_list_that_cannot_be_built_is_not_recorded_and_never_a_change(tmp_path, monkeypatch):
    recording = real_run(tmp_path / "a", "openai_responses")
    from operon.agent.backends.model_adapter import openai_native

    def boom(environment):
        raise RuntimeError("no offline list")

    monkeypatch.setattr(openai_native, "_custom_tools", boom)
    assert rp._backend_tools("openai_responses", "openai-computer-use", "desktop") is None
    fresh = rp.model_view("desktop", {**SETTINGS, "OPERON_MODEL_PROFILE": "openai-computer-use"}, [1280, 800])
    assert fresh["tools"] is None
    assert rp.model_view_changes(recording["model_view"], fresh) == []
    recording["model_view"]["tools"] = None  # an old null against a real list is not a change either
    monkeypatch.undo()
    assert asyncio.run(rp.replay(recording)).model_view_changes == []


ASK_TURNS = {
    "claude": _claude({"type": "tool_use", "id": "q1", "name": "ask_user", "input": {"question": "Which?"}}),
    "openai_responses": {"id": "r0", "output": [
        {"type": "function_call", "call_id": "q1", "name": "ask_user", "arguments": '{"question": "Which?"}'}]},
    "openai_chat": _chat([_fn("ask_user", "q1", question="Which?")]),
    "gemini": {"function_call": {"name": "ask_user", "args": {"question": "Which?"}},
               "function_calls": [{"name": "ask_user", "args": {"question": "Which?"}}],
               "perception": {"summary": "s", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
               "rationale": "", "confidence": 0.7, "active_subgoal": "ask", "model_content": {"parts": []}},
}
GEMINI_DONE = {
    "perception": {"summary": "Done.", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
    "function_call": {"name": "give_up", "args": {"reason": "no"}},
    "function_calls": [{"name": "give_up", "args": {"reason": "no"}}],
    "rationale": "", "confidence": 0.7, "active_subgoal": "stop", "model_content": {"parts": []},
}


@pytest.mark.parametrize("fmt", sorted(ASK_TURNS))
def test_a_run_that_asked_a_question_records_and_replays_with_the_same_view(tmp_path, fmt):
    profile, turns = CASES.get(fmt, (None, [GEMINI_DONE]))
    settings = {**SETTINGS, "OPERON_ASK_USER": "on", "OPERON_MODEL_PROFILE": profile}
    if fmt == "gemini":
        settings = {**settings, "OPERON_DESKTOP_BACKEND": "computer_use"}
    with rp.loop_environment(settings):
        run = asyncio.run(rp.run_turns([ASK_TURNS[fmt], *turns], mode="desktop", intent="Type hello", width=1280,
                                       height=800, root=tmp_path, max_steps=10, fmt=fmt, profile=profile))
    recording = rp.record_run(run.run_dir, task=f"{fmt}-ask", mode="desktop", outcome="success")

    assert recording["steps"][0]["action"]["tool"] == "ask_user"
    assert "ask_user" in recording["model_view"]["tools"]["names"]
    assert "ask_user_sha256" in recording["model_view"]["prompt"]
    result = asyncio.run(rp.replay(json.loads(json.dumps(recording))))
    assert result.ok, result.message
    assert result.model_view_changes == []
    fresh = json.loads(json.dumps(recording["model_view"]))
    fresh["prompt"]["ask_user_sha256"] = "0" * 64
    assert "ask_user line" in rp.model_view_changes(recording["model_view"], fresh)[0]


def test_with_ask_user_off_the_view_has_no_new_key(tmp_path):
    assert "ask_user_sha256" not in real_run(tmp_path, "claude")["model_view"]["prompt"]


@pytest.mark.parametrize("choices", [["Work", "Home"], None], ids=["choices", "none, as older recordings"])
def test_the_replay_compares_a_questions_choices(tmp_path, choices):
    args = {"question": "Which?", **({"choices": choices} if choices else {})}
    ask = _claude({"type": "tool_use", "id": "q1", "name": "ask_user", "input": args})
    profile, turns = CASES["claude"]
    settings = {**SETTINGS, "OPERON_ASK_USER": "on", "OPERON_MODEL_PROFILE": profile}
    with rp.loop_environment(settings):
        run = asyncio.run(rp.run_turns([ask, *turns], mode="desktop", intent="Type hello", width=1280, height=800,
                                       root=tmp_path, max_steps=10, fmt="claude", profile=profile))
    recording = json.loads(json.dumps(rp.record_run(run.run_dir, task="ask", mode="desktop", outcome="success")))

    assert recording["steps"][0]["action"].get("choices") == choices
    result = asyncio.run(rp.replay(recording))
    assert result.ok, result.message

    recording["steps"][0]["action"]["choices"] = ["Work", "Neither"]
    result = asyncio.run(rp.replay(recording))
    assert not result.ok
    assert "step 1" in result.message and "choices" in result.message
