"""KAN-167: record a run, replay it through the real loop, catch a change in behavior."""

from __future__ import annotations

import asyncio
import json
import os
import warnings
from pathlib import Path

import pytest

from evals import replay as rp
from evals import scripted_recordings as sr
from evals.scripted_recordings import call, done
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction
from operon.store.run_logger import append_step_log
from tests.fixtures.step_rows import step_row

TURNS = [
    call("launch_app", app="notepad"),
    call("type_text_at", x=500, y=500, text="hello", press_enter=False),
    call("key_combination", keys="control+s"),
    done(),
]


def real_run(tmp_path: Path, turns: list[dict] = TURNS) -> dict:
    """A run as a benchmark would leave it (the real loop writing its run folder), recorded."""
    with rp.loop_environment({"OPERON_DESKTOP_PLATFORM": "windows"}):
        run = asyncio.run(rp.run_turns(turns, mode="desktop", intent="Type hello in Notepad and save",
                                       width=1280, height=800, root=tmp_path, max_steps=10))
    assert run.status == "succeeded"
    return rp.record_run(run.run_dir, task="notepad-hello", mode="desktop", outcome="success")


def test_a_recorded_run_replays_the_same(tmp_path):
    recording = real_run(tmp_path)
    assert recording["settings"]["OPERON_DESKTOP_PLATFORM"] == "windows"
    assert recording["screen"] == {"width": 1280, "height": 800}
    assert len(recording["turns"]) == 4
    assert [s["action"]["action_type"] for s in recording["steps"]] == ["launch_app", "type", "hotkey", "stop"]
    result = asyncio.run(rp.replay(json.loads(json.dumps(recording))))  # survives a JSON round trip
    assert result.ok, result.message


def test_a_different_action_for_the_same_answer_fails_with_the_step(tmp_path):
    recording = real_run(tmp_path)
    recording["steps"][1]["action"]["text"] = "goodbye"  # what the code "used to" type
    result = asyncio.run(rp.replay(recording))
    assert not result.ok
    assert "step 2" in result.message and "'goodbye'" in result.message and "'hello'" in result.message


def test_a_run_that_ends_early_or_late_fails(tmp_path):
    recording = real_run(tmp_path)
    shorter = {**recording, "steps": recording["steps"][:2]}
    result = asyncio.run(rp.replay(shorter))
    assert not result.ok and "no longer ends where the real run did" in result.message

    longer = {**recording, "steps": [*recording["steps"], {"step": 5, "action": {"action_type": "wait"}}]}
    result = asyncio.run(rp.replay(longer))
    assert not result.ok and "now ends after 4 step(s)" in result.message


def test_only_thin_harness_runs_record(tmp_path):
    recording_dir = real_run(tmp_path)  # noqa: F841 - leaves a run folder behind
    run_dir = next((tmp_path / "runs").iterdir())
    settings = json.loads((run_dir / "settings.json").read_text())
    settings["OPERON_HARNESS_PROFILE"] = "full"
    settings["harness_profile_resolved"] = "full"
    (run_dir / "settings.json").write_text(json.dumps(settings))
    with pytest.raises(rp.RecordingError, match="thin"):
        rp.record_run(run_dir, task="t", mode="desktop")


def _edit_settings(tmp_path, **changes):
    run_dir = next((tmp_path / "runs").iterdir())
    settings = json.loads((run_dir / "settings.json").read_text())
    settings.update(changes)
    settings = {k: v for k, v in settings.items() if v is not None}
    (run_dir / "settings.json").write_text(json.dumps(settings))
    return run_dir


def test_a_default_run_with_an_unset_profile_records(tmp_path):
    """A new default Gemini run resolves thin (recorded apart from the raw, empty env value)."""
    real_run(tmp_path)
    run_dir = _edit_settings(tmp_path, OPERON_HARNESS_PROFILE="")
    assert json.loads((run_dir / "settings.json").read_text())["harness_profile_resolved"] == "thin"
    assert len(rp.record_run(run_dir, task="t", mode="desktop")["turns"]) == 4


def test_the_real_write_path_records_the_resolved_profile(tmp_path):
    real_run(tmp_path)
    run_dir = next((tmp_path / "runs").iterdir())
    assert json.loads((run_dir / "settings.json").read_text())["harness_profile_resolved"] == "thin"


def test_a_run_saved_before_the_thin_default_with_an_unset_profile_is_refused(tmp_path):
    real_run(tmp_path)
    run_dir = _edit_settings(tmp_path, OPERON_HARNESS_PROFILE="", harness_profile_resolved=None)
    with pytest.raises(rp.RecordingError, match="before the thin default"):
        rp.record_run(run_dir, task="t", mode="desktop")


def test_an_old_run_with_an_explicit_thin_profile_records(tmp_path):
    real_run(tmp_path)
    run_dir = _edit_settings(tmp_path, OPERON_HARNESS_PROFILE="thin", harness_profile_resolved=None)
    assert len(rp.record_run(run_dir, task="t", mode="desktop")["turns"]) == 4


def test_a_run_that_resolved_full_is_refused(tmp_path):
    real_run(tmp_path)
    run_dir = _edit_settings(tmp_path, OPERON_HARNESS_PROFILE="", harness_profile_resolved="full")
    with pytest.raises(rp.RecordingError, match="thin"):
        rp.record_run(run_dir, task="t", mode="desktop")


def test_a_json_backend_run_is_refused(tmp_path):
    real_run(tmp_path)
    run_dir = next((tmp_path / "runs").iterdir())
    settings = json.loads((run_dir / "settings.json").read_text())
    settings["OPERON_HARNESS_PROFILE"] = ""
    settings["OPERON_DESKTOP_BACKEND"] = "json"
    settings["harness_profile_resolved"] = "thin"
    (run_dir / "settings.json").write_text(json.dumps(settings))
    with pytest.raises(rp.RecordingError, match="thin"):
        rp.record_run(run_dir, task="t", mode="desktop")


def test_a_copied_run_folder_still_records(tmp_path):
    """Benchmark artifacts copy run folders elsewhere; the step files are found again inside."""
    real_run(tmp_path)
    run_dir = next((tmp_path / "runs").iterdir())
    moved = tmp_path / "artifact" / "task"
    run_dir.rename(moved) if moved.parent.mkdir(parents=True) is None else None
    recording = rp.record_run(moved, task="t", mode="desktop")
    assert len(recording["turns"]) == 4


@pytest.fixture
def no_model_calls(monkeypatch):
    """Fail the test on any real model client or HTTP request: replay must cost $0."""
    import httpx

    from operon.agent.backends.model_adapter.transports.openai_compat import (
        OpenAICompatClient,
    )
    from operon.agent.backends.model_adapter.transports.openai_responses import (
        OpenAIResponsesClient,
    )
    from operon.clients.anthropic_computer_use import AnthropicComputerUseHttpClient
    from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient

    def refuse(*_args, **_kwargs):
        raise AssertionError("a replay tried to call a real model")

    for client in (GeminiComputerUseHttpClient, AnthropicComputerUseHttpClient, OpenAICompatClient,
                   OpenAIResponsesClient):
        monkeypatch.setattr(client, "__init__", refuse)
    monkeypatch.setattr(httpx.AsyncClient, "send", refuse)
    monkeypatch.setattr(httpx.Client, "send", refuse)


@pytest.mark.parametrize("path", rp.recording_paths(), ids=lambda p: p.stem)
def test_saved_recordings_replay_the_same(path, no_model_calls):
    """Every recording in evals/recordings/ (real Gemini runs and scripted ones), with every
    recorded answer used and no model called."""
    recording = json.loads(path.read_text(encoding="utf-8"))
    result = asyncio.run(rp.replay(recording))
    assert result.ok, result.message
    assert result.turns_used == result.turns_recorded == len(recording["turns"])
    if result.model_view_changes:  # KAN-250: a note for the PR author, never a failure
        warnings.warn(f"{path.stem}: " + "; ".join(result.model_view_changes) + " (run `python -m evals.replay stamp` "
                      "after a paid run has judged the change)", stacklevel=1)


def test_desktop_and_hybrid_recordings_are_committed():
    modes = {json.loads(p.read_text(encoding="utf-8"))["mode"] for p in rp.recording_paths()}
    assert {"browser", "desktop", "hybrid"} <= modes


@pytest.mark.parametrize("name", sorted(sr.SCRIPTS))
def test_scripted_recordings_match_their_script(name, tmp_path):
    """A committed scripted recording is what its script makes now (re-run
    ``python -m evals.scripted_recordings`` after changing a script)."""
    saved = json.loads((rp.RECORDINGS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    built = sr.build(name, tmp_path)
    for key in ("task", "mode", "intent", "screen", "turns", "source"):
        assert saved[key] == built[key], key
    assert saved["host"] == sr.HOST


def test_a_hybrid_recording_replays_through_the_desktop_path(tmp_path):
    turns = [call("launch_app", app="browser"), call("launch_app", app="notepad"), done()]
    with rp.loop_environment({"OPERON_DESKTOP_PLATFORM": "windows"}):
        run = asyncio.run(rp.run_turns(turns, mode="hybrid", intent="site then file", width=1280, height=800,
                                       root=tmp_path, max_steps=10))
    assert run.status == "succeeded"
    recording = rp.record_run(run.run_dir, task="t", mode="hybrid")
    assert recording["mode"] == "hybrid"
    assert [s["action"]["action_type"] for s in recording["steps"]] == ["launch_app", "launch_app", "stop"]
    _replays(recording)


def test_an_unknown_mode_is_refused(tmp_path):
    recording = real_run(tmp_path)
    run_dir = next((tmp_path / "runs").iterdir())
    with pytest.raises(rp.RecordingError, match="unknown recording mode 'mobile'"):
        rp.record_run(run_dir, task="t", mode="mobile")
    with pytest.raises(rp.RecordingError, match="unknown recording mode 'mobile'"):
        asyncio.run(rp.replay({**recording, "mode": "mobile"}))


def test_a_model_run_with_an_unknown_profile_is_refused_at_record_time(tmp_path):
    """Claude and GPT runs record now (KAN-251); one whose profile is not in models.yaml cannot replay."""
    real_run(tmp_path)
    run_dir = _edit_settings(tmp_path, OPERON_DESKTOP_BACKEND="model", OPERON_MODEL_PROFILE="no-such-model")
    with pytest.raises(rp.RecordingError, match="no-such-model"):
        rp.record_run(run_dir, task="t", mode="desktop")
    with pytest.raises(rp.RecordingError, match="no-such-model"):
        rp.record_run(run_dir, task="t", mode="hybrid")


def test_the_backend_key_of_the_runs_own_loop_picks_the_answer_format():
    claude = {"OPERON_MODEL_PROFILE": "claude-sonnet-5-5"}
    for mode, key in (("browser", "OPERON_BROWSER_BACKEND"), ("desktop", "OPERON_DESKTOP_BACKEND"),
                      ("hybrid", "OPERON_DESKTOP_BACKEND")):
        assert rp.answer_format({key: "model", **claude}, mode) == "claude"
    desktop = {"OPERON_DESKTOP_BACKEND": "model"}
    assert rp.answer_format({**desktop, "OPERON_MODEL_PROFILE": "openai-computer-use"}, "desktop") == "openai_responses"
    assert rp.answer_format({**desktop, "OPERON_MODEL_PROFILE": "qwen3-vl-32b"}, "desktop") == "openai_chat"
    assert rp.answer_format({"OPERON_DESKTOP_BACKEND": "computer_use"}, "desktop") == "gemini"
    with pytest.raises(rp.RecordingError, match="OPERON_MODEL_PROFILE"):
        rp.answer_format({"OPERON_BROWSER_BACKEND": "model"}, "browser")


MIXED = {"OPERON_BROWSER_BACKEND": "model", "OPERON_DESKTOP_BACKEND": "computer_use",
         "OPERON_MODEL_PROFILE": "claude-sonnet-5-5"}


def test_a_desktop_gemini_run_is_not_a_model_run_when_only_the_browser_backend_is_model(tmp_path):
    """Codex round 3: the browser backend set to model with a Claude profile must not make a
    desktop Gemini run read as Claude, at record time or at replay time."""
    assert rp.answer_format(MIXED, "desktop") == "gemini"
    assert rp.answer_format(MIXED, "hybrid") == "gemini"
    assert rp.model_profile_name(MIXED, "desktop") is None
    assert rp.answer_format(MIXED, "browser") == "claude"
    real_run(tmp_path)
    run_dir = _edit_settings(tmp_path, **MIXED)
    recording = rp.record_run(run_dir, task="t", mode="desktop")
    assert recording["answer_format"] == "gemini"
    assert recording.get("model_profile") in (None, "")
    assert asyncio.run(rp.replay(json.loads(json.dumps(recording)))).ok
    old = {k: v for k, v in recording.items() if k not in ("answer_format", "model_profile")}
    assert asyncio.run(rp.replay(old)).ok  # replay reads the same key when the recording lacks the format


def test_a_model_recording_without_an_answer_format_replays_by_its_settings(tmp_path, monkeypatch):
    recording = real_run(tmp_path)
    recording["settings"] = {**recording["settings"], "OPERON_DESKTOP_BACKEND": "model",
                             "OPERON_MODEL_PROFILE": "openai-computer-use"}
    seen = {}

    async def fake(*_args, **kwargs):
        seen.update(fmt=kwargs["fmt"], profile=kwargs["profile"])
        raise rp.RecordingError("stop here")

    monkeypatch.setattr(rp, "run_turns", fake)
    with pytest.raises(rp.RecordingError, match="stop here"):
        asyncio.run(rp.replay({k: v for k, v in recording.items() if k != "answer_format"}))
    assert seen == {"fmt": "openai_responses", "profile": "openai-computer-use"}


def test_check_reports_a_refused_recording(tmp_path, capsys):
    recording = real_run(tmp_path / "loop")
    recording["settings"] = {**recording["settings"], "OPERON_DESKTOP_BACKEND": "model"}
    path = tmp_path / "refused.json"
    path.write_text(json.dumps(recording), encoding="utf-8")
    assert rp.main(["check", str(path)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_replay_takes_no_real_time_with_settle_detect_on():
    """A replay patches settle's sleep and clock, so a settle wait inside one takes no real time."""
    import time

    from operon.agent.perception import settle

    settings = {"OPERON_DESKTOP_PLATFORM": "windows", "OPERON_SETTLE_DETECT": "on",
                "OPERON_CHANGE_NOTE": "on", "OPERON_SETTLE_MAX_S": "3"}
    state = {"n": 0}

    async def never_quiet() -> bytes:  # every frame differs: only max_s can end the wait
        state["n"] += 1
        return bytes([state["n"] % 2 * 200]) * (settle.SIGNATURE_SIZE[0] * settle.SIGNATURE_SIZE[1])

    with rp.loop_environment(settings):
        start = time.perf_counter()
        result = asyncio.run(settle.settle_after_action(never_quiet, 1.0))
        elapsed = time.perf_counter() - start
    assert result is not None and not result.settled and result.waited_s >= 3.0
    assert elapsed < 0.5


def test_the_benchmark_saves_a_recording_per_thin_run(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from evals import live_bench

    real_run(tmp_path / "loop")
    run_dir = next((tmp_path / "loop" / "runs").iterdir())
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: run_dir if run_id == "r1" else tmp_path / "missing")
    results = [
        SimpleNamespace(task="notepad-hello", attempt=1, run_id="r1", outcome="success"),
        SimpleNamespace(task="never-started", attempt=1, run_id=None, outcome="error"),
        SimpleNamespace(task="gone", attempt=2, run_id="r2", outcome="failure"),
    ]
    target = tmp_path / "report" / "recordings"
    assert live_bench.save_recordings(results, target, mode="hybrid") == 1
    saved = json.loads((target / "notepad-hello.json").read_text())
    assert saved["mode"] == "hybrid" and saved["outcome"] == "success"
    assert asyncio.run(rp.replay(saved)).ok


# ── Codex review cases ─────────────────────────────────────────────────────


def _record(tmp_path, turns, *, max_steps=10, outcomes=None, settings=None, expect=None, **run_args):
    with rp.loop_environment({"OPERON_DESKTOP_PLATFORM": "windows", **(settings or {})}):
        run = asyncio.run(rp.run_turns(turns, mode="desktop", intent="task", width=1280, height=800,
                                       root=tmp_path, max_steps=max_steps, outcomes=outcomes, **run_args))
    if expect:
        assert run.status == expect
    return rp.record_run(run.run_dir, task="t", mode="desktop")


def _replays(recording) -> None:
    result = asyncio.run(rp.replay(json.loads(json.dumps(recording))))
    assert result.ok, result.message


def test_repeated_actions_replay_under_the_thin_harness(tmp_path):
    """The full harness blocks a repeated action; the thin harness (what ran) does not."""
    click = call("click_at", x=300, y=300)
    recording = _record(tmp_path, [click, click, click, done()], expect="succeeded")
    assert [s["action"]["action_type"] for s in recording["steps"]][:3] == ["click"] * 3
    _replays(recording)


def test_a_failed_action_replays_as_failed(tmp_path):
    """After a failed action a text-only answer is not a 'done'; the replay keeps the failure."""
    turns = [call("click_at", x=300, y=300), done(), call("click_at", x=310, y=310), done()]
    recording = _record(tmp_path, turns, outcomes=[{"success": False, "detail": "missed"}])
    assert recording["steps"][0]["success"] is False
    _replays(recording)


def test_a_retried_answer_is_recorded_and_replayed(tmp_path):
    """A weak first answer gets a stronger retry in the same step: both answers are kept."""
    weak = {**done(), "confidence": 0.1, "model_content": {"parts": [{"text": "Looking."}]}, "rationale": "Looking."}
    recording = _record(tmp_path, [weak, call("launch_app", app="notepad"), done()], expect="succeeded")
    assert len(recording["turns"]) == 3
    _replays(recording)


def test_a_run_that_ran_out_of_steps_replays(tmp_path):
    turns = [call("click_at", x=100 + i, y=100) for i in range(3)]
    recording = _record(tmp_path, turns, max_steps=3)
    assert recording["max_steps"] == 3 and len(recording["steps"]) == 3
    _replays(recording)


def test_a_confirmation_pause_replays(tmp_path):
    """Gemini's require_confirmation pauses the run (a logged step the executor never sees)."""
    risky = call("click_at", x=300, y=300, safety_decision={"decision": "require_confirmation", "explanation": "buy"})
    recording = _record(tmp_path, [risky, done()])
    assert "wait_for_user" in [s["action"]["action_type"] for s in recording["steps"]]
    _replays(recording)
    pause = next(s["action"] for s in recording["steps"] if s["action"]["action_type"] == "wait_for_user")
    pause["text"] = "the words this code used to ask with"  # KAN-666
    _replays(recording)


def _pause(text: str | None = "Buy it?", choices: list[str] | None = None) -> dict:
    return rp.compact_action({"action_type": "wait_for_user", "text": text, "choices": choices})


def test_a_pause_question_in_other_words_matches():
    """KAN-666: inside a batch too."""
    assert rp.compare("t", [_pause()], [_pause("Proceed?")]).ok
    assert rp.compare("t", [_batch(_pause())], [_batch(_pause("Proceed?"))]).ok


@pytest.mark.parametrize("replayed", [
    [{"action_type": "click", "x": 1, "y": 2}, {"action_type": "click", "x": 1, "y": 2}],
    [{"action_type": "click", "x": 1, "y": 2}],
])
def test_a_missing_pause_fails_at_its_step(replayed):
    result = rp.compare("t", [replayed[0], _pause()], replayed)
    assert not result.ok and result.matched_steps == 1
    assert "step 2" in result.message or "after 1 step(s)" in result.message
    assert "Buy it?" in result.message


@pytest.mark.parametrize("emptied", [None, ""])
def test_a_pause_that_lost_its_question_fails(emptied):
    result = rp.compare("t", [_pause()], [_pause(emptied)])
    assert not result.ok and "step 1" in result.message


def test_other_choices_on_a_reworded_pause_fail_and_are_named():
    result = rp.compare("t", [_pause(choices=["yes", "no"])], [_pause("Proceed?", choices=["yes"])])
    assert not result.ok and "(differs in choices)" in result.message
    assert "'Buy it?'" in result.message and "'Proceed?'" in result.message  # the real words are shown


def test_other_typed_text_still_fails():
    result = rp.compare("t", [{"action_type": "type", "text": "hello"}], [{"action_type": "type", "text": "bye"}])
    assert not result.ok and "step 1" in result.message


def test_the_saved_osworld_runs_keep_their_rarer_actions():
    """KAN-666: removing out-of-date recordings must not silently lose these."""
    actions = []
    for path in rp.recording_paths():
        if path.stem.startswith("osw_"):
            for step in json.loads(path.read_text(encoding="utf-8"))["steps"]:
                action = step.get("action") or {}
                actions += [action, *(action.get("actions") or [])]
    kinds = {a.get("action_type") for a in actions}
    assert {"double_click", "right_click", "drag", "hover"} <= kinds  # hover is a mouse move
    assert any(a.get("action_type") == "type" and a.get("press_enter") for a in actions)


def test_the_run_settings_are_restored(tmp_path, monkeypatch):
    recording = _record(tmp_path, TURNS, settings={"OPERON_TRUST_GATE": "off"})
    assert recording["settings"]["OPERON_TRUST_GATE"] in ("off", "false")
    assert not any(k in recording["settings"] for k in ("GEMINI_API_KEY", "OPERON_RUNS_ROOT", "OPERON_ALLOWED_HOSTS"))
    monkeypatch.setenv("OPERON_TRUST_GATE", "on")
    with rp.loop_environment(recording["settings"]):
        from operon.core.settings import get_settings

        assert get_settings().effective()["OPERON_TRUST_GATE"] in ("off", False)


@pytest.mark.parametrize(("machine", "prompt"), [
    ("osworld", "desktop_computer_use_prompt_gnome.txt"),
    ("waa", "desktop_computer_use_prompt.txt"),
])
def test_the_machine_that_picks_the_wording_is_recorded_and_restored(tmp_path, monkeypatch, machine, prompt):
    """KAN-615: the OSWorld and waa machines have their own prompt, launch_app text and app list."""
    from operon.agent.app_catalog import launch_targets
    from operon.core.runtime import current_runtime
    from operon.core.settings import get_settings

    monkeypatch.delenv("OPERON_ENVIRONMENT", raising=False)
    recording = _record(tmp_path, TURNS, settings={"OPERON_ENVIRONMENT": machine}, expect="succeeded")
    assert recording["settings"]["OPERON_ENVIRONMENT"] == machine
    assert recording["model_view"]["prompt"]["file"] == prompt
    with rp.loop_environment({}):
        here = launch_targets()
    with rp.loop_environment(recording["settings"]):
        assert launch_targets() != here
    result = asyncio.run(rp.replay(json.loads(json.dumps(recording))))
    assert result.ok and result.model_view_changes == [], (result.message, result.model_view_changes)
    assert current_runtime().desktop_provider is None  # no environment provider was started

    # This machine's own value does not leak into a replay of a recording without one.
    monkeypatch.setenv("OPERON_ENVIRONMENT", machine)
    with rp.loop_environment({}):
        assert get_settings().environment == "live"
    # Other values name who provides the machine, not what the model is told.
    for other in ("live", "azure-vm", "linux-container"):
        assert "OPERON_ENVIRONMENT" not in rp.recordable_settings({"OPERON_ENVIRONMENT": other})


@pytest.mark.parametrize(("machine", "setting", "platform"), [
    ("linux-container", "windows", "linux"),
    ("windows-sandbox", "linux", "windows"),
])
def test_a_providers_own_platform_is_recorded(machine, setting, platform):
    """KAN-621: the run was worded for the provider's platform, not the host's setting."""
    kept = rp.recordable_settings({"OPERON_ENVIRONMENT": machine, "OPERON_DESKTOP_PLATFORM": setting})
    assert kept == {"OPERON_DESKTOP_PLATFORM": platform}
    assert rp.recordable_settings(kept) == kept


def test_this_machines_provider_does_not_pick_a_replays_platform(monkeypatch):
    from operon.agent.app_catalog import desktop_platform

    monkeypatch.setenv("OPERON_ENVIRONMENT", "linux-container")
    with rp.loop_environment({"OPERON_DESKTOP_PLATFORM": "windows"}):
        assert desktop_platform() == "windows"


def test_backslash_paths_are_found_in_a_copied_folder(tmp_path):
    step = tmp_path / "run" / "step_1"
    step.mkdir(parents=True)
    (step / "computer_use_raw.json").write_text("{}")
    found = rp._local(r"C:\Users\runner\.operon\runs\abc\step_1\computer_use_raw.json", tmp_path / "run")
    assert found == step / "computer_use_raw.json"


def test_a_run_that_ended_waiting_at_a_pause_replays(tmp_path):
    """The benchmark's approval budget ran out: the real run stopped at the pause."""
    risky = call("click_at", x=300, y=300, safety_decision={"decision": "require_confirmation", "explanation": "buy"})
    recording = _record(tmp_path, [risky, done()], resumes_allowed=0, expect="waiting_for_user")
    assert rp.resumes_in(recording) == 0
    _replays(recording)


def test_a_run_folder_records_its_host(tmp_path):
    real_run(tmp_path)
    run_dir = next((tmp_path / "runs").iterdir())
    import os

    assert json.loads((run_dir / "host.json").read_text()) == {
        "os": os.name, "home": str(Path.home()), "cwd": os.getcwd()}


def test_file_roots_are_kept():
    kept = rp.recordable_settings({"OPERON_ALLOWED_FILE_ROOTS": ["C:/Users/runner/Documents"], "OPERON_RUNS_ROOT": "/x"})
    assert kept == {"OPERON_ALLOWED_FILE_ROOTS": "C:/Users/runner/Documents"}


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param(
            {"OPERON_HARNESS_PROFILE": "thin", "harness_profile_resolved": "thin"},
            id="test_the_resolved_profile_is_not_a_recordable_setting",
        ),
        pytest.param(
            {"operon_version": "0.2.0", "OPERON_HARNESS_PROFILE": "thin"},
            id="test_the_operon_version_is_not_a_recordable_setting",
        ),
        pytest.param(
            {"prompt_fingerprint": "0123456789abcdef", "OPERON_HARNESS_PROFILE": "thin"},
            id="test_the_prompt_fingerprint_is_not_a_recordable_setting",
        ),
    ],
)
def test_a_derived_value_is_not_a_recordable_setting(settings):
    assert rp.recordable_settings(settings) == {"OPERON_HARNESS_PROFILE": "thin"}


def test_a_secondary_monitor_origin_replays(tmp_path):
    """Clicks on a monitor right of a 1920 px screen carry its offset; the replay must too."""
    on_second = [{"success": True, "monitor_origin": [1920, 0]}] * 3
    recording = _record(tmp_path, [call("click_at", x=500, y=500), call("click_at", x=100, y=100), done()],
                        outcomes=on_second, expect="succeeded")
    assert recording["steps"][0]["monitor_origin"] == [1920, 0]
    assert recording["steps"][0]["action"]["x"] >= 1920
    _replays(recording)


def test_the_run_permission_mode_is_restored(tmp_path):
    recording = _record(tmp_path, TURNS, permission_mode="ask")
    assert recording["permission_mode"] == "ask"
    _replays(recording)


def test_the_trust_gate_sees_the_pages_it_saw(tmp_path):
    """Replay uses the recorded origins to reproduce the domain allowlist pause."""
    turns = [call("click_at", x=300, y=300), call("click_at", x=310, y=310), done()]
    recording = _record(tmp_path, turns, settings={"OPERON_TRUST_GATE": "on", "OPERON_TRUST_ALLOW_DOMAINS": "example.com"},
                        gate_urls=["https://example.com/", "https://evil.test/login?token=private#fragment"])
    assert recording["gate_urls"][:2] == ["https://example.com", "https://evil.test"]
    assert [s["action"]["action_type"] for s in recording["steps"]][:2] == ["click", "wait_for_user"]
    _replays(recording)
    blind = asyncio.run(rp.replay({**recording, "gate_urls": []}))  # the gate never sees the page
    assert not blind.ok and "step 2" in blind.message


def test_a_run_from_another_os_judges_file_paths_its_way(tmp_path):
    """A Windows run's Documents root authorizes C:\\...\\report.txt; replayed on Linux too."""
    host = {"os": "nt", "home": r"C:\Users\alice"}
    turns = [call("read_file", path=r"C:\Users\alice\Documents\report.txt"),
             call("read_file", path=r"Documents\notes.txt"), done()]  # relative: under the home folder
    settings = {"OPERON_ALLOWED_FILE_ROOTS": r"C:\Users\alice\Documents"}
    with rp.recorded_path_rules(host), rp.loop_environment({"OPERON_DESKTOP_PLATFORM": "windows", **settings}):
        run = asyncio.run(rp.run_turns(turns, mode="desktop", intent="task", width=1280, height=800,
                                       root=tmp_path, max_steps=10))  # the guard as it ran on Windows
    (run.run_dir / "host.json").write_text(json.dumps(host))  # what the Windows machine wrote
    recording = rp.record_run(run.run_dir, task="t", mode="desktop")  # recorded after copying to Linux
    assert {**recording["host"], "folders": None} == {**host, "folders": None}
    assert [s["action"]["action_type"] for s in recording["steps"]][:2] == ["tool", "tool"]
    _replays(recording)
    as_linux = asyncio.run(rp.replay({**recording, "host": {"os": "posix", "home": "/root"}}))
    assert not as_linux.ok and "step 1" in as_linux.message
    other_home = asyncio.run(rp.replay({**recording, "host": {"os": "nt", "home": None}}))
    assert not other_home.ok and "step 2" in other_home.message

    from operon.agent.policy.file_guard import blocked_file_path
    from operon.models.policy import ActionType, AgentAction

    outside = AgentAction(action_type=ActionType.TOOL, tool="read_file", tool_args={"path": r"C:\Windows\secret.txt"},
                          text="read_file: secret")
    with rp.loop_environment(settings), rp.recorded_path_rules(host):
        assert blocked_file_path(outside, intent="task", run_dir=tmp_path) == r"C:\Windows\secret.txt"
        inside = outside.model_copy(update={"tool_args": {"path": r"documents\report.txt"}})
        assert blocked_file_path(inside, intent="task", run_dir=tmp_path) is None


def test_relative_roots_follow_the_recorded_working_directory(tmp_path):
    """Roots resolve against the run's working directory; tool paths against its home."""
    from operon.agent.policy.file_guard import blocked_file_path
    from operon.models.policy import ActionType, AgentAction

    host = {"os": "nt", "home": r"C:\Users\alice", "cwd": r"C:\Operon"}
    read = AgentAction(action_type=ActionType.TOOL, tool="read_file", tool_args={"path": "report.txt"},
                       text="read_file: report.txt")
    with rp.loop_environment({"OPERON_ALLOWED_FILE_ROOTS": "."}), rp.recorded_path_rules(host):
        assert blocked_file_path(read, intent="task", run_dir=tmp_path) == "report.txt"  # C:\Users\alice\report.txt
        in_cwd = read.model_copy(update={"tool_args": {"path": r"C:\Operon\report.txt"}})
        assert blocked_file_path(in_cwd, intent="task", run_dir=tmp_path) is None


def test_a_recorded_windows_run_that_writes_a_file_is_judged_its_way(tmp_path):
    """KAN-448: the stand-in for ``Path`` had no ``cwd``, so replaying a Windows run's write_file crashed."""
    from operon.agent.policy.file_guard import blocked_file_path

    host = {"os": "nt", "home": r"C:\Users\alice", "cwd": r"C:\Operon\app"}
    settings = {"OPERON_ALLOWED_FILE_ROOTS": r"C:\Users\alice\Documents,C:\Operon"}

    def blocked(path: str) -> str | None:
        action = AgentAction.model_validate(_tool("write_file", path=path, content="milk"))
        return blocked_file_path(action, intent="task", run_dir=tmp_path)

    with rp.loop_environment(settings), rp.recorded_path_rules(host):
        assert blocked(r"C:\Users\alice\Documents\note.txt") is None
        assert blocked(r"C:\Operon\app\note.txt") is None
        # The settings file of the recorded working folder and the folders above it, in any case.
        for env in (r"C:\Operon\app\.env", r"c:\operon\APP\.ENV", r"C:\Operon\.env"):
            assert blocked(env) == env


def test_a_recorded_windows_upload_in_a_limited_run_is_judged_its_way(tmp_path):
    """KAN-448: nor had it ``is_absolute``, which a run limited to its work folder asks for a file upload."""
    from operon.agent.policy.file_guard import blocked_file_path

    work = tmp_path / "work"
    work.mkdir()
    upload = AgentAction(action_type=ActionType.UPLOAD_FILE_NATIVE, text=r"C:\other\a.txt", x=1, y=2)
    host = {"os": "nt", "home": r"C:\Users\alice"}
    with rp.loop_environment({"OPERON_WORK_FOLDER": str(work)}), \
            rp.recorded_path_rules(host):
        assert blocked_file_path(upload, intent="task", run_dir=tmp_path / "run") == upload.text


_WORK = r"C:\Users\alice\Work"
_WORK_HOST = {"os": "nt", "home": r"C:\Users\alice", "cwd": r"C:\Operon"}


@pytest.mark.parametrize(("setting", "folder"), [
    pytest.param({"OPERON_WORK_FOLDER": _WORK}, _WORK, id="the_settings_folder"),
    pytest.param({"OPERON_WORK_FOLDER": r"C:\Users\alice"}, _WORK, id="a_smaller_picked_folder"),
    # The saved folder is the resolved one; the setting may name it through a link or a short name.
    pytest.param({"OPERON_WORK_FOLDER": r"C:\Users\ALICE~1\Work"}, _WORK, id="a_short_name_in_the_setting"),
    pytest.param({"OPERON_TASK_FILES": "on"}, _WORK, id="a_picked_folder_with_no_limit"),
    pytest.param({"OPERON_WORK_FOLDER": _WORK}, None, id="a_recording_without_the_folder"),
])
def test_a_windows_runs_work_folder_is_judged_its_way(tmp_path, setting, folder):
    """KAN-693: the folder was looked up on this machine's disk, so an allowed write replayed as refused."""
    turns = [call("write_file", path=r"c:\users\alice\WORK\note.txt", content="milk"),
             call("write_file", path=r"C:\Users\alice\other.txt", content="milk"), done()]
    settings = {"OPERON_DESKTOP_PLATFORM": "windows", "OPERON_TOOLS": "write_file", **setting}
    with rp.loop_environment(settings), rp.recorded_path_rules(_WORK_HOST, folder):
        run = asyncio.run(rp.run_turns(turns, mode="desktop", intent="task", width=1280, height=800,
                                       root=tmp_path, max_steps=10))
    assert [a["action_type"] for a in run.actions][:2] == ["tool", "wait_for_user"]
    (run.run_dir / "host.json").write_text(json.dumps(_WORK_HOST))  # what the Windows machine wrote
    recording = rp.record_run(run.run_dir, task="t", mode="desktop")
    assert recording["work_folder"] == _WORK
    if folder is None:
        del recording["work_folder"]  # made before KAN-693
    _replays(recording)


def test_a_windows_runs_work_folder_opens_nothing_else(tmp_path):
    """KAN-693: only the folder the run had is open."""
    from operon.agent.policy.file_guard import blocked_file_path

    def blocked(path: str, folder: str | None = _WORK) -> str | None:
        action = AgentAction.model_validate(_tool("write_file", path=path, content="milk"))
        return blocked_file_path(action, intent="task", run_dir=tmp_path, work_folder=Path(folder) if folder else None)

    inside, beside = _WORK + r"\a\note.txt", r"C:\Users\alice\Workshop\note.txt"
    up, other_drive = _WORK + r"\..\note.txt", r"D:\Users\alice\Work\note.txt"
    with rp.loop_environment({"OPERON_WORK_FOLDER": _WORK}), rp.recorded_path_rules(_WORK_HOST):
        assert blocked(inside) is None and blocked(inside, None) is None
        for path in (beside, up, other_drive):
            assert blocked(path) == path and blocked(path, None) == path
        assert blocked(inside, r"C:\Users\alice\Elsewhere") == inside  # a folder that left the setting's
    with rp.loop_environment(), rp.recorded_path_rules(_WORK_HOST, _WORK):  # neither setting: no folder is open
        assert blocked(inside) == inside


_ALICE = {
    "nt": {"os": "nt", "home": r"C:\Users\alice", "cwd": r"D:\operon"},
    "posix": {"os": "posix", "home": "/home/alice", "cwd": "/srv/operon"},
}


def _on(system: str, path: str) -> str:
    """``path`` as that system writes it: ``~`` is Alice's home, ``@`` the folder her run started in."""
    host = _ALICE[system]
    full = path.replace("~", host["home"]).replace("@", host["cwd"])
    return full.replace("/", "\\") if system == "nt" else full


def _steps_in(run_folder: str) -> list[dict]:
    return [{"before_artifact_path": run_folder + "/step_1/before.png"}]


@pytest.mark.parametrize("system", ["nt", "posix"])
def test_a_run_from_another_computer_replays_its_own_folders(tmp_path, system):
    """KAN-707: the run's own folder, its home and Operon's folders were this computer's in a replay."""
    run_folder = _on(system, "@/.var/runs/abc")
    host = {**_ALICE[system], "folders": rp._run_folders(_ALICE[system], {}, _steps_in(run_folder))}
    turns = [call("write_file", path=_on(system, "@/.var/runs/abc/files/note.txt"), content="milk"),
             call("write_file", path="Documents/note.txt", content="milk"),  # under the home folder
             call("write_file", path=_on(system, "~/.operon/operon.env"), content="milk"),
             call("write_file", path=_on(system, "@/.var/runs/other/files/note.txt"), content="milk"), done()]
    settings = {"OPERON_DESKTOP_PLATFORM": "windows", "OPERON_TOOLS": "write_file",
                "OPERON_ALLOWED_FILE_ROOTS": _on(system, "~")}
    with rp.loop_environment(settings), rp.recorded_path_rules(host):  # the guard as it ran there
        run = asyncio.run(rp.run_turns(turns, mode="desktop", intent="task", width=1280, height=800,
                                       root=tmp_path, max_steps=10))
    kinds = [a["action_type"] for a in run.actions]
    assert kinds[:4] == ["tool", "tool", "wait_for_user", "wait_for_user"]
    # What that computer left behind: its host file, its settings and its own path in the log.
    (run.run_dir / "host.json").write_text(json.dumps(_ALICE[system]))
    _edit_settings(tmp_path, OPERON_CONFIG_DIR=None, OPERON_RUNTIME_ROOT=None, OPERON_RUNS_ROOT=None)  # the tests' own
    log, rows = run.run_dir / "run.jsonl", []
    for line in log.read_text(encoding="utf-8").split("\n"):
        row = json.loads(line) if line.strip() else {}
        if row.get("before_artifact_path"):
            name = "/".join(Path(row["before_artifact_path"]).parts[-2:])  # step_1/before.png
            row["before_artifact_path"] = _on(system, f"@/.var/runs/abc/{name}")
        rows.append(json.dumps(row) if row else "")
    log.write_text("\n".join(rows), encoding="utf-8")
    recording = rp.record_run(run.run_dir, task="t", mode="desktop")
    assert recording["host"]["folders"]["run"] == run_folder
    _replays(recording)


@pytest.mark.parametrize("system", ["nt", "posix"])
def test_operons_own_places_on_the_runs_computer_stay_closed(tmp_path, system):
    """KAN-707: a write the real run refused was judged as allowed. Each refused path has an allowed one beside it."""
    from operon.agent.policy.file_guard import blocked_file_path

    def blocked(path: str, tool: str = "write_file") -> bool:
        args = {"path": path, **({"content": "milk"} if tool == "write_file" else {})}
        action = AgentAction.model_validate(_tool(tool, **args))
        return blocked_file_path(action, intent="task", run_dir=tmp_path) is not None

    host = {**_ALICE[system], "folders": rp._run_folders(
        _ALICE[system], {"OPERON_CONFIG_DIR": _on(system, "~/conf"), "OPERON_BROWSER_HAR_DIR": "har"},
        _steps_in(_on(system, "@/.var/runs/abc")))}
    refused = ["~/conf/new.txt", "~/x/../conf/new.txt", "@/.var/schedules.json", "@/.var/remote-access.json",
               "@/.var/runs/other/files/a.txt", "@/.var/runs/memory/lessons/a.md", "@/har/a.har", "@/.env"]
    with rp.loop_environment({"OPERON_ALLOWED_FILE_ROOTS": f"{_on(system, '~')},{_on(system, '@')}"}), \
            rp.recorded_path_rules(host):
        assert [p for p in refused if not blocked(_on(system, p))] == []
        assert blocked(_on(system, "@/.var/browser-profile/Cookies"), "read_file")
        assert blocked(r"\users\ALICE\CONF\new.txt" if system == "nt" else "//home/alice/conf/new.txt")
        assert [p for p in ("~/config/new.txt", "@/har.txt", "@/env") if blocked(_on(system, p))] == []
        assert blocked("/home/alice2/a.txt") and blocked(r"C:\Users\alice2\a.txt" if system == "nt" else "/a.txt")
    older = _ALICE[system]  # a recording from before KAN-707: Operon's usual places
    with rp.loop_environment({"OPERON_ALLOWED_FILE_ROOTS": _on(system, "~")}), rp.recorded_path_rules(older):
        assert blocked(_on(system, "~/.operon/operon.env")) and not blocked(_on(system, "~/conf/new.txt"))


@pytest.mark.parametrize(("home", "other_case_refused"), [("/Users/alice", True), ("/home/alice", False)])
def test_a_macs_folders_are_matched_in_any_case(tmp_path, home, other_case_refused):
    """KAN-707: also a folder setting written with "~", which the real guard expands."""
    from operon.agent.policy.file_guard import blocked_file_path

    def blocked(path: str) -> bool:
        action = AgentAction.model_validate(_tool("write_file", path=path, content="milk"))
        return blocked_file_path(action, intent="task", run_dir=tmp_path) is not None

    host = {"os": "posix", "home": home, "cwd": "/srv/operon"}
    host["folders"] = rp._run_folders(host, {"OPERON_BROWSER_HAR_DIR": "~/data/har"}, [])
    with rp.loop_environment({"OPERON_ALLOWED_FILE_ROOTS": home}), rp.recorded_path_rules(host):
        assert blocked(f"{home}/data/har/a.txt") and not blocked(f"{home}/data/hare/a.txt")
        assert blocked(f"{home}/DATA/har/a.txt") is other_case_refused
        assert blocked(f"{home.upper()}/a.txt")  # an allowed folder opens as written only, as in the real run


@pytest.mark.parametrize(("settings", "run", "runtime", "runs"), [
    pytest.param({}, "@/.var/runs/abc", "@/.var", "@/.var/runs", id="from_the_run_folder"),
    pytest.param({"code_commit": "abc"}, "@/../repo/.var/runs/abc", "@/../repo/.var", "@/../repo/.var/runs",
                 id="started_outside_the_checkout"),
    pytest.param({"OPERON_RUNTIME_ROOT": "data"}, "@/data/runs/abc", "@/data", "@/data/runs", id="a_relative_setting"),
    pytest.param({"OPERON_RUNS_ROOT": "/r", "code_commit": "abc"}, "/r/abc", "@/.var", "/r", id="a_checkout"),
    pytest.param({"OPERON_RUNS_ROOT": "/r", "code_commit": None}, "/r/abc", "~/.operon", "/r", id="a_pip_install"),
    pytest.param({"code_commit": None}, None, "~/.operon", "~/.operon/runs", id="no_logged_screenshot"),
])
def test_the_folders_of_a_run_are_read_from_its_own_files(settings, run, runtime, runs):
    """KAN-707: never from this computer's settings or install."""
    steps = [{}, *(_steps_in(_on("posix", run)) if run else [])]
    folders = rp._run_folders(_ALICE["posix"], settings, steps)
    assert (folders["runtime"], folders["runs"]) == (_on("posix", runtime), _on("posix", runs))
    assert folders.get("run") == (_on("posix", run) if run else None)


def test_a_linux_runs_work_folder_need_not_exist_here(tmp_path):
    """KAN-707: the replay stopped at the start when the folder was missing on this computer."""
    work = "/home/alice/Work"
    turns = [call("write_file", path="Work/note.txt", content="milk"),
             call("write_file", path="/home/alice/work/note.txt", content="milk"), done()]  # another folder on Linux
    settings = {"OPERON_DESKTOP_PLATFORM": "windows", "OPERON_TOOLS": "write_file", "OPERON_WORK_FOLDER": work}
    with rp.loop_environment(settings), rp.recorded_path_rules(_ALICE["posix"], work):
        run = asyncio.run(rp.run_turns(turns, mode="desktop", intent="task", width=1280, height=800,
                                       root=tmp_path, max_steps=10))
    assert [a["action_type"] for a in run.actions][:2] == ["tool", "wait_for_user"]
    (run.run_dir / "host.json").write_text(json.dumps(_ALICE["posix"]))
    recording = rp.record_run(run.run_dir, task="t", mode="desktop")
    assert recording["work_folder"] == work
    _replays(recording)


def test_a_run_whose_work_folder_was_masked_is_not_recorded(tmp_path):
    """KAN-693: a folder with a secret cut out would replay as another folder."""
    real_run(tmp_path)
    run_dir = next((tmp_path / "runs").iterdir())
    state = json.loads((run_dir / "state.json").read_text())
    (run_dir / "state.json").write_text(json.dumps({**state, "work_folder": "C:\\[secret]\\Work"}))
    with pytest.raises(rp.RecordingError, match="^the saved work folder has a secret masked"):
        rp.record_run(run_dir, task="t", mode="desktop")


def test_variables_of_the_removed_full_harness_in_an_old_recording_are_not_applied():
    """Recordings from before KAN-183 carry OPERON_HARNESS_PROFILE and friends; nothing reads
    them now, so the replay leaves them out of its environment instead of tripping the warning."""
    stale = {"OPERON_HARNESS_PROFILE": "thin", "OPERON_CRITIC": "same", "OPERON_ZOOM": "off"}
    with rp.loop_environment(stale):
        assert os.environ["OPERON_ZOOM"] == "off"
        assert "OPERON_HARNESS_PROFILE" not in os.environ and "OPERON_CRITIC" not in os.environ


# Gemini points on a 0-999 grid: (500, 500) is recorded as (640, 400) on the 1280x800 screen.
SHIFT_CLICK_TURNS = [
    call("key_down", key="Shift"),
    call("click_at", x=500, y=500),
    call("key_up", key="Shift"),
    done(),
]


def test_a_shift_click_that_becomes_a_plain_click_fails(tmp_path, monkeypatch):
    """KAN-313: the keys held during a click are compared, so code that drops them is caught."""
    recording = real_run(tmp_path, SHIFT_CLICK_TURNS)
    clicks = [s for s in recording["steps"] if s["action"]["action_type"] == "click"]
    assert len(clicks) == 1 and (clicks[0]["action"]["x"], clicks[0]["action"]["y"]) == (640, 400)
    assert asyncio.run(rp.replay(json.loads(json.dumps(recording)))).ok

    from operon.agent.actions import translation

    real_normalize = translation.normalize_computer_use_function_call

    def plain_clicks(*args, **kwargs):  # a regression: the held key is lost, the click runs plain
        payload = real_normalize(*args, **kwargs)
        payload.pop("modifiers", None)
        return payload

    monkeypatch.setattr(translation, "normalize_computer_use_function_call", plain_clicks)
    result = asyncio.run(rp.replay(recording))
    assert not result.ok
    assert f"step {clicks[0]['step']}" in result.message
    assert result.message.index("modifiers=['shift']") < result.message.index("this code now does")


def test_a_change_the_description_does_not_show_names_the_field():
    """Two actions that read the same in the message still say which field changed."""
    want = {"action_type": "type", "x": 1, "y": 2, "text": "hi", "press_enter": True}
    got = {"action_type": "type", "x": 1, "y": 2, "text": "hi"}
    result = rp.compare("t", [want], [got])
    assert not result.ok and "(differs in press_enter)" in result.message


def _uncovered_action_fields(fields: set[str]) -> set[str]:
    """Action fields the replay neither compares nor names as left out on purpose."""
    return fields - set(rp._ACTION_FIELDS) - rp._ACTION_FIELDS_NOT_COMPARED


def test_every_action_field_is_compared_or_named_as_not_compared():
    """A new AgentAction field must be compared by the replay, or left out on purpose."""
    from operon.models.policy import AgentAction

    fields = set(AgentAction.model_fields)
    assert not set(rp._ACTION_FIELDS) & rp._ACTION_FIELDS_NOT_COMPARED
    assert _uncovered_action_fields(fields) == set()
    assert (set(rp._ACTION_FIELDS) | rp._ACTION_FIELDS_NOT_COMPARED) <= fields  # no stale names


def test_the_field_check_catches_a_new_field():
    """The check above fails for a field nobody listed (here, a made-up one)."""
    assert _uncovered_action_fields({"action_type", "modifiers", "new_field"}) == {"new_field"}


def test_a_hidden_change_inside_a_batch_names_the_child_field():
    want = {"action_type": "batch", "actions": [{"action_type": "click", "x": 1, "y": 2},
                                                 {"action_type": "type", "text": "hi", "press_enter": True}]}
    got = {"action_type": "batch", "actions": [{"action_type": "click", "x": 1, "y": 2},
                                                {"action_type": "type", "text": "hi"}]}
    result = rp.compare("t", [want], [got])
    assert not result.ok and "(differs in actions[2].press_enter)" in result.message


def test_held_keys_compare_by_canonical_name_in_any_order():
    """A respelling or reordering of the same held keys is the same action; another key is not."""
    def held(*keys):
        return rp.compact_action({"action_type": "click", "x": 1, "y": 2, "modifiers": list(keys)})

    assert held("Shift", "Control") == held("ctrl", "shift_l") == held("shift", "ctrl")
    assert held("Shift")["modifiers"] == ["shift"]
    assert held("Shift") != held("Control")
    assert rp.compact_action({"action_type": "batch", "actions": [{"action_type": "click", "modifiers": ["Shift_R"]}]}) == {
        "action_type": "batch", "actions": [{"action_type": "click", "modifiers": ["shift"]}]}


def test_a_hand_edited_spelling_of_the_same_held_key_still_matches(tmp_path):
    recording = real_run(tmp_path, SHIFT_CLICK_TURNS)
    click = next(s for s in recording["steps"] if s["action"]["action_type"] == "click")
    for spelling in (["Shift_L"], "Shift"):
        click["action"]["modifiers"] = spelling
        result = asyncio.run(rp.replay(json.loads(json.dumps(recording))))
        assert result.ok, result.message


@pytest.mark.parametrize("empty", [[], ""])
def test_an_empty_held_key_list_reads_as_no_held_key(empty):
    plain = {"action_type": "click", "x": 1, "y": 2}
    assert rp.compact_action({**plain, "modifiers": empty}) == rp.compact_action(plain)


@pytest.mark.parametrize("bad", [3, True, {"shift": True}, [None], [["shift"]], [""], "ctrl+shift", ["ctrl+shift"]])
def test_a_held_key_value_that_is_not_a_list_is_a_recording_error(bad):
    with pytest.raises(rp.RecordingError, match="modifiers must be a list"):
        rp.compact_action({"action_type": "click", "x": 1, "y": 2, "modifiers": bad})


def test_the_same_held_key_spelled_twice_is_one_key():
    click = {"action_type": "click", "x": 1, "y": 2}
    assert rp.compact_action({**click, "modifiers": ["Shift", "shift_l"]}) == rp.compact_action({**click, "modifiers": ["shift"]})


def test_a_held_key_that_is_not_a_modifier_is_kept_as_written():
    # Not a recording error: the executor refuses it when it runs, and the replay compares it as written.
    click = {"action_type": "click", "x": 1, "y": 2}
    assert rp.compact_action({**click, "modifiers": ["X"]})["modifiers"] == ["x"]
    assert rp.compact_action({**click, "modifiers": ["x"]}) != rp.compact_action(click)


# ── KAN-250: how far a replay matches, and what the model sees ──────────────


@pytest.fixture(scope="module")
def recorded_json(tmp_path_factory):
    return json.dumps(real_run(tmp_path_factory.mktemp("notepad")))


@pytest.fixture
def recording(recorded_json):
    """Each replay gets its own mutable copy of the same real run."""
    return json.loads(recorded_json)


def test_a_match_says_how_many_steps_it_matches(recording):
    result = asyncio.run(rp.replay(recording))
    assert (result.matched_steps, result.total_steps) == (4, 4)
    assert result.message.endswith("matches all 4 steps")


@pytest.mark.parametrize(
    ("index", "field", "value", "matched"),
    [
        pytest.param(0, "text", "word", 0, id="test_an_early_change_matches_up_to_the_step_before"),
        pytest.param(2, "key", "ctrl+p", 2, id="test_a_late_change_matches_up_to_the_step_before"),
    ],
)
def test_a_change_matches_up_to_the_step_before(recording, index, field, value, matched):
    recording["steps"][index]["action"][field] = value
    result = asyncio.run(rp.replay(recording))
    assert (result.matched_steps, result.total_steps) == (matched, 4)
    assert f"matches up to step {matched} of 4" in result.message


def test_a_run_that_ends_early_matches_the_steps_it_ran(recording):
    result = asyncio.run(rp.replay({**recording, "steps": recording["steps"][:2]}))
    assert not result.ok and (result.matched_steps, result.total_steps) == (2, 2)
    longer = {**recording, "steps": [*recording["steps"], {"step": 5, "action": {"action_type": "wait"}}]}
    result = asyncio.run(rp.replay(longer))
    assert not result.ok and (result.matched_steps, result.total_steps) == (4, 5)


def test_a_recording_stores_its_model_view(recording):
    view = recording["model_view"]
    assert view["screen"] == [1280, 800] and view["sent"] == [1280, 800]
    assert view["prompt"]["file"] == "desktop_computer_use_prompt.txt" and len(view["prompt"]["sha256"]) == 64
    assert view["tools"]["names"][0] == "launch_app"
    assert set(view) == {"screen", "sent", "prompt", "tools", "keep_screenshots", "computed_at"}


def test_an_unchanged_model_view_says_nothing(recording):
    result = asyncio.run(rp.replay(recording))
    assert result.model_view_changes == []


def test_a_recording_without_a_model_view_says_not_recorded(recording):
    del recording["model_view"]
    result = asyncio.run(rp.replay(recording))
    assert result.ok and result.model_view_changes is None


def test_a_changed_prompt_or_tool_list_is_a_note_not_a_failure(recording):
    recording["model_view"]["prompt"]["sha256"] = "0" * 64
    recording["model_view"]["tools"]["names"] = ["launch_app", "gone_tool"]
    recording["model_view"]["tools"]["sha256"] = "1" * 64
    recording["model_view"]["sent"] = [640, 400]
    result = asyncio.run(rp.replay(recording))
    assert result.ok  # information, never a failure
    text = " | ".join(result.model_view_changes or [])
    assert "different prompt (desktop_computer_use_prompt.txt changed)" in text
    assert "removed gone_tool" in text and "only a paid run can judge this" in text
    assert "screen at 1280x800 instead of 640x400" in text


def test_check_prints_a_note_line_for_a_changed_model_view(tmp_path, capsys):
    recording = real_run(tmp_path / "loop")
    recording["model_view"]["prompt"]["sha256"] = "0" * 64
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(recording), encoding="utf-8")
    assert rp.main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "ok    " in out and "NOTE  notepad-hello: the model would now see a different prompt" in out


def test_stamp_fills_a_missing_model_view_once(tmp_path, capsys):
    recording = real_run(tmp_path / "loop")
    del recording["model_view"]
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(recording), encoding="utf-8")
    assert rp.main(["stamp", str(path)]) == 0
    stamped = json.loads(path.read_text(encoding="utf-8"))
    assert stamped["source"] == "stamped" and stamped["model_view"]["sent"] == [1280, 800]
    assert "stamped rec.json" in capsys.readouterr().out
    before = path.read_text(encoding="utf-8")
    assert rp.main(["stamp", str(path)]) == 0
    assert path.read_text(encoding="utf-8") == before and "already stamped" in capsys.readouterr().out


def test_stamp_keeps_a_scripted_source(tmp_path):
    recording = real_run(tmp_path)
    del recording["model_view"]
    recording["source"] = "scripted"
    assert rp.stamp_recording(recording) and recording["source"] == "scripted"


def test_every_committed_recording_has_a_model_view():
    for path in rp.recording_paths():
        assert json.loads(path.read_text(encoding="utf-8")).get("model_view"), path.name


# ── KAN-249: replay on a real executor ──────────────────────────────────────


class _RealScreen(rp.ReplayExecutor):
    """A stand-in for a real desktop: the same blank screen, but failing the step numbers it is given."""

    def __init__(self, tmp_path, fail_at=()):
        super().__init__(1280, 800, tmp_path, None, None)
        self.fail_at, self.ran = set(fail_at), 0

    async def execute(self, action):
        from operon.models.execution import ExecutedAction

        self.ran += 1
        self.actions.append(action)
        ok = self.ran not in self.fail_at
        return ExecutedAction(action=action, success=ok, detail="done" if ok else "no such window",
                              artifact_path=self._frame())


def test_a_real_executor_replay_matches_when_the_actions_succeed(tmp_path):
    recording = real_run(tmp_path / "loop")
    screen = _RealScreen(tmp_path / "frames")
    (tmp_path / "frames").mkdir()
    result = asyncio.run(rp.replay(recording, executor=screen, compare_outcomes=True))
    assert result.ok, result.message
    assert screen.ran == 4  # launch, type, hotkey and the stop


def test_a_step_that_fails_on_a_real_screen_does_not_match(tmp_path):
    recording = real_run(tmp_path / "loop")
    (tmp_path / "frames").mkdir()
    screen = _RealScreen(tmp_path / "frames", fail_at=(2,))
    result = asyncio.run(rp.replay(recording, executor=screen, compare_outcomes=True))
    assert not result.ok
    assert "step 2" in result.message and "succeeded in the real run but failed now" in result.message
    assert result.matched_steps == 1
    # Without compare_outcomes only the actions are compared.
    (tmp_path / "frames2").mkdir()
    assert asyncio.run(rp.replay(recording, executor=_RealScreen(tmp_path / "frames2", fail_at=(2,)))).matched_steps >= 1


def test_a_real_executor_keeps_real_time(tmp_path):
    import asyncio as aio

    original = aio.sleep
    with rp.loop_environment({}, real_time=True):
        assert aio.sleep is original
    with rp.loop_environment({}):
        assert aio.sleep is not original


def test_play_prints_the_json_the_free_replay_reads(tmp_path, monkeypatch, capsys):
    recording = _record(tmp_path / "loop", TURNS, settings={"OPERON_ENVIRONMENT": "osworld"}, expect="succeeded")
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(recording), encoding="utf-8")
    (tmp_path / "frames").mkdir()
    built = {}

    class FakeProvider:
        def __init__(self, *, url):
            built["url"] = url

        def build_executor(self):
            return _RealScreen(tmp_path / "frames")

    monkeypatch.setattr("operon.environments.osworld.OSWorldProvider", FakeProvider)
    assert rp.main(["play", str(path), "--osworld-url", "http://127.0.0.1:5000", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert built["url"] == "http://127.0.0.1:5000"
    assert set(out) == {"ok", "matched_steps", "total_steps", "message", "status", "model_view_changes"}
    assert out["ok"] is True and (out["matched_steps"], out["total_steps"]) == (4, 4)
    assert out["model_view_changes"] == []


def test_play_exits_1_with_the_matched_steps_when_a_step_fails(tmp_path, monkeypatch, capsys):
    recording = real_run(tmp_path / "loop")
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(recording), encoding="utf-8")
    (tmp_path / "frames").mkdir()

    class FakeProvider:
        def __init__(self, *, url):
            pass

        def build_executor(self):
            return _RealScreen(tmp_path / "frames", fail_at=(3,))

    monkeypatch.setattr("operon.environments.osworld.OSWorldProvider", FakeProvider)
    assert rp.main(["play", str(path), "--osworld-url", "http://x", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["matched_steps"] == 2 and out["total_steps"] == 4


def test_play_runs_an_old_recording_as_an_osworld_desktop_with_a_pause(tmp_path, monkeypatch, capsys):
    """KAN-667: a recording from before KAN-615 lacks OPERON_ENVIRONMENT, and a replay has no model thinking time."""
    from operon.agent.app_catalog import launch_targets

    recording = real_run(tmp_path / "loop")
    recording["settings"]["OPERON_DESKTOP_PLATFORM"] = "linux"
    recording["settings"].pop("OPERON_ENVIRONMENT", None)
    path = tmp_path / "rec.json"
    path.write_text(json.dumps(recording), encoding="utf-8")
    (tmp_path / "frames").mkdir()
    monkeypatch.delenv("OPERON_ENVIRONMENT", raising=False)
    terminals, slept = [], []

    class Screen(_RealScreen):
        async def execute(self, action):
            terminals.append(launch_targets()["terminal"])
            return await super().execute(action)

    class FakeProvider:
        def __init__(self, *, url):
            pass

        def build_executor(self):
            return Screen(tmp_path / "frames")

    real_sleep = asyncio.sleep

    async def no_wait(seconds, *args, **kwargs):
        slept.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr("operon.environments.osworld.OSWorldProvider", FakeProvider)
    monkeypatch.setattr(asyncio, "sleep", no_wait)
    rp.main(["play", str(path), "--osworld-url", "http://x", "--json"])
    assert terminals and set(terminals) == {"gnome-terminal"}
    assert slept.count(rp.STEP_PAUSE_S) == len(recording["steps"])
    assert "OPERON_ENVIRONMENT" not in json.loads(path.read_text(encoding="utf-8"))["settings"]


def test_a_blank_replay_has_no_step_pause(tmp_path, monkeypatch):
    recording = real_run(tmp_path)
    pauses, real_run_turns = [], rp.run_turns

    async def spy(*args, **kwargs):
        pauses.append(kwargs.get("step_pause_s"))
        return await real_run_turns(*args, **kwargs)

    monkeypatch.setattr(rp, "run_turns", spy)
    assert asyncio.run(rp.replay(recording)).ok
    assert pauses == [0.0]


def test_play_exits_2_for_a_recording_it_cannot_read(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"format": 9}), encoding="utf-8")
    assert rp.main(["play", str(path), "--osworld-url", "http://x", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_record_refuses_a_run_with_the_done_check_on(tmp_path):
    real_run(tmp_path)
    run_dir = _edit_settings(tmp_path, OPERON_DONE_CHECK=True)
    with pytest.raises(rp.RecordingError, match="OPERON_DONE_CHECK"):
        rp.record_run(run_dir, task="t", mode="desktop")
    run_dir = _edit_settings(tmp_path, OPERON_DONE_CHECK=False, OPERON_INTENT_CHECK=True)
    with pytest.raises(rp.RecordingError, match="OPERON_INTENT_CHECK"):
        rp.record_run(run_dir, task="t", mode="desktop")
    run_dir = _edit_settings(tmp_path, OPERON_INTENT_CHECK=False, OPERON_SUBTASK_PLANNER=True)
    with pytest.raises(rp.RecordingError, match="OPERON_SUBTASK_PLANNER"):
        rp.record_run(run_dir, task="t", mode="desktop")


@pytest.mark.parametrize("name", ["OPERON_DONE_CHECK", "OPERON_INTENT_CHECK", "OPERON_SUBTASK_PLANNER",
                                  "OPERON_LESSONS"])
def test_replay_refuses_a_recording_that_would_make_a_paid_call_before_any_client_is_built(
        tmp_path, monkeypatch, name):
    from operon.clients.gemini import GeminiHttpClient

    recording = json.loads(json.dumps(real_run(tmp_path)))
    built: list[bool] = []

    def boom(self, *a, **k):
        built.append(True)
        raise AssertionError("a real Gemini client was built")

    monkeypatch.setattr(GeminiHttpClient, "__init__", boom)
    recording["settings"][name] = "on"
    with pytest.raises(rp.RecordingError, match=name):
        asyncio.run(rp.replay(recording))
    assert built == []


def test_the_gemini_tool_fingerprint_is_the_list_the_backend_sends():
    """Codex round 3: give_up is appended by the backend, so a change to it must show up.

    The real desktop services are built offline (no key is read at construction) and the
    fingerprint must equal the full list and the extra prompt text they hold."""
    from operon.api.runtime import services

    settings = {"OPERON_TOOLS": "all", "OPERON_DESKTOP_BACKEND": "computer_use", "OPERON_STRUCTURE": "on"}
    with rp.loop_environment(settings):
        view = rp.model_view("desktop", settings, (1280, 720))
        backend = services.build_desktop_services().policy_delegate
    sent = backend.client.function_declarations
    assert view["tools"]["names"] == [d["name"] for d in sent]
    assert view["tools"]["names"][0] == "launch_app" and view["tools"]["names"][-1] == "give_up"
    assert view["tools"]["sha256"] == rp._sha(json.dumps(sent, sort_keys=True, default=str).encode("utf-8"))
    assert view["prompt"]["extra_sha256"] == rp._sha(backend._skill_text.encode("utf-8"))


@pytest.mark.parametrize(
    ("flag", "sha_key", "label"),
    [
        pytest.param(
            "OPERON_DONE_PROOF", "proof_sha256", "done-proof",
            id="test_the_done_proof_line_is_part_of_the_prompt_fingerprint",
        ),
        pytest.param(
            "OPERON_BATCH_HINT", "batch_sha256", "batch hint",
            id="test_the_batch_hint_is_part_of_the_prompt_fingerprint",
        ),
        pytest.param(
            "OPERON_EXACT_TASK", "exact_task_sha256", "exact-task line",
            id="test_the_exact_task_line_is_part_of_the_prompt_fingerprint",
        ),
    ],
)
def test_a_prompt_line_is_part_of_the_prompt_fingerprint(flag, sha_key, label):
    settings = {"OPERON_DESKTOP_BACKEND": "computer_use"}
    with rp.loop_environment(settings):
        off = rp.model_view("desktop", settings, (1280, 720))
    with rp.loop_environment({**settings, flag: "on"}):
        on = rp.model_view("desktop", {**settings, flag: "on"}, (1280, 720))
    assert sha_key not in off["prompt"] and sha_key in on["prompt"]
    changes = rp.model_view_changes(off, on)
    assert changes and label in changes[0]
    assert rp.model_view_changes(on, on) == []


@pytest.mark.parametrize(
    ("profile", "sends_it"),
    [(None, False), ("claude-sonnet-5-5", True), ("openai-computer-use", True)],
    ids=["gemini", "claude", "gpt"],
)
def test_the_give_up_line_is_fingerprinted_only_where_it_is_sent(profile, sends_it):
    settings = {"OPERON_DESKTOP_BACKEND": "computer_use"}
    if profile:
        settings = {"OPERON_DESKTOP_BACKEND": "model", "OPERON_MODEL_PROFILE": profile}
    with rp.loop_environment(settings):
        off = rp.model_view("desktop", settings, (1280, 720))
    with rp.loop_environment({**settings, "OPERON_GIVE_UP_LINE": "on"}):
        on = rp.model_view("desktop", {**settings, "OPERON_GIVE_UP_LINE": "on"}, (1280, 720))
    assert "give_up_sha256" not in off["prompt"]
    assert ("give_up_sha256" in on["prompt"]) is sends_it
    changes = rp.model_view_changes(off, on)
    if sends_it:
        assert changes and "give-up line" in changes[0]
    else:
        assert on["prompt"] == off["prompt"] and changes == []
    assert rp.model_view_changes(on, on) == []


def test_keep_screenshots_is_recorded_and_a_change_is_a_note():
    settings = {"OPERON_DESKTOP_BACKEND": "computer_use"}
    with rp.loop_environment(settings):
        off = rp.model_view("desktop", settings, (1280, 720))
    with rp.loop_environment({**settings, "OPERON_KEEP_SCREENSHOTS": "3"}):
        on = rp.model_view("desktop", {**settings, "OPERON_KEEP_SCREENSHOTS": "3"}, (1280, 720))
    assert off["keep_screenshots"] == 0 and on["keep_screenshots"] == 3
    changes = rp.model_view_changes(off, on)
    assert changes and "earlier screenshots (0 -> 3" in changes[0]
    # a recording from before the field existed meant "all screenshots", so it only notes a real change
    old = {k: v for k, v in off.items() if k != "keep_screenshots"}
    assert rp.model_view_changes(old, off) == []
    assert rp.model_view_changes(old, on)


def test_short_context_is_recorded_only_when_on_and_a_change_is_a_note():
    settings = {"OPERON_DESKTOP_BACKEND": "computer_use"}
    with rp.loop_environment(settings):
        off = rp.model_view("desktop", settings, (1280, 720))
    with rp.loop_environment({**settings, "OPERON_SHORT_CONTEXT": "on"}):
        on = rp.model_view("desktop", {**settings, "OPERON_SHORT_CONTEXT": "on"}, (1280, 720))
    assert "short_context" not in off and on["short_context"] is True
    for old, new, said in ((off, on, "condensed"), (on, off, "whole")):
        changes = rp.model_view_changes(old, new)
        assert changes and said in changes[0] and "only a paid run" in changes[0]
    assert rp.model_view_changes(on, on) == []


def test_a_change_to_the_give_up_schema_shows_up(recording, monkeypatch):
    from operon.agent.backends import browser_computer_use as bcu

    assert asyncio.run(rp.replay(json.loads(json.dumps(recording)))).model_view_changes == []
    monkeypatch.setattr(bcu, "GIVE_UP_FUNCTION", {**bcu.GIVE_UP_FUNCTION, "description": "changed"})
    changes = asyncio.run(rp.replay(json.loads(json.dumps(recording)))).model_view_changes
    assert changes and "different tools" in changes[0]


def test_turning_structure_on_shows_up(recording):
    recording["settings"] = {**recording["settings"], "OPERON_STRUCTURE": "on"}
    result = asyncio.run(rp.replay(json.loads(json.dumps(recording))))
    texts = " | ".join(result.model_view_changes)
    assert "different tools" in texts and "added" in texts
    assert "different tool notes" in texts  # the structure note joins the prompt too


def test_a_change_to_the_extra_prompt_text_shows_up(recording):
    """Turning on the file tools adds their notes to the real prompt text, so the replay must say so."""
    recording["settings"] = {**recording["settings"], "OPERON_TOOLS": "all"}
    changes = asyncio.run(rp.replay(json.loads(json.dumps(recording)))).model_view_changes
    assert any("different tool notes" in c for c in changes)


def test_the_running_plan_note_is_part_of_the_prompt_fingerprint():
    settings = {"OPERON_DESKTOP_BACKEND": "computer_use"}
    with rp.loop_environment(settings):
        off = rp.model_view("desktop", settings, (1280, 720))
    with rp.loop_environment({**settings, "OPERON_RUNNING_PLAN": "on"}):
        on = rp.model_view("desktop", {**settings, "OPERON_RUNNING_PLAN": "on"}, (1280, 720))
    assert "plan_sha256" not in off["prompt"] and "plan_sha256" in on["prompt"]
    changes = rp.model_view_changes(off, on)
    assert changes and "running-plan" in changes[0]
    assert rp.model_view_changes(on, on) == []


MARKER = "KAN410-OUTSIDE-MARKER"


def _point_step_one_at(run_dir: Path, **moves: Path) -> None:
    """Rewrite run.jsonl so step 1's before/prompt/raw paths name ``moves`` (a crafted or edited log)."""
    key = {"before": "before_artifact_path", "prompt": "prompt_artifact_path", "raw": "raw_response_artifact_path"}
    lines = []
    for line in (run_dir / "run.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line) if line.strip() else {}
        if row.get("step_index") == 1 and "executed_action" in row:
            for name, target in moves.items():
                if name == "before":
                    row["before_artifact_path"] = str(target)
                else:
                    row["perception_debug"][key[name]] = str(target)
        lines.append(json.dumps(row) if row else line)
    (run_dir / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fresh_run(tmp_path: Path) -> Path:
    real_run(tmp_path)
    return next((tmp_path / "runs").iterdir())


def test_a_run_log_path_outside_the_run_folder_never_reaches_the_recording(tmp_path):
    run_dir = _fresh_run(tmp_path)
    clean = rp.record_run(run_dir, task="t", mode="desktop")
    outside = tmp_path / "elsewhere" / "step_1"
    outside.mkdir(parents=True)
    (outside / "computer_use_prompt.txt").write_text(f"{MARKER} prompt", encoding="utf-8")
    (outside / "computer_use_raw.json").write_text(json.dumps({"marker": MARKER}), encoding="utf-8")
    (outside / "computer_use_answers.json").write_text(json.dumps([{"marker": MARKER}]), encoding="utf-8")
    (outside / "before.png").write_bytes((run_dir / "step_1" / "before.png").read_bytes())
    _point_step_one_at(run_dir, before=outside / "before.png", prompt=outside / "computer_use_prompt.txt",
                       raw=outside / "computer_use_raw.json")
    recording = rp.record_run(run_dir, task="t", mode="desktop")  # falls back to the run's own step_1
    assert MARKER not in json.dumps(recording)
    assert recording["turns"] == clean["turns"]


def test_a_run_log_path_outside_with_no_copy_inside_is_not_read_at_all(tmp_path):
    run_dir = _fresh_run(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "prompt.txt").write_text(f"{MARKER} prompt", encoding="utf-8")
    (outside / "raw.json").write_text(json.dumps({"marker": MARKER}), encoding="utf-8")
    _point_step_one_at(run_dir, prompt=outside / "prompt.txt", raw=outside / "raw.json")
    with pytest.raises(rp.RecordingError, match="not saved"):
        rp.record_run(run_dir, task="t", mode="desktop")


def test_a_symlink_in_the_run_folder_that_points_out_is_refused(tmp_path):
    run_dir = _fresh_run(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "answers.json").write_text(json.dumps([{"marker": MARKER}]), encoding="utf-8")
    answers = run_dir / "step_1" / "computer_use_answers.json"
    answers.unlink()
    try:
        answers.symlink_to(outside / "answers.json")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    recording = rp.record_run(run_dir, task="t", mode="desktop")  # the step's one raw answer instead
    assert MARKER not in json.dumps(recording)
    raw = run_dir / "step_1" / "computer_use_raw.json"
    (outside / "raw.json").write_text(json.dumps({"marker": MARKER}), encoding="utf-8")
    raw.unlink()
    raw.symlink_to(outside / "raw.json")
    with pytest.raises(rp.RecordingError, match="not saved"):
        rp.record_run(run_dir, task="t", mode="desktop")


def test_a_path_inside_the_run_folder_is_still_found(tmp_path):
    step = tmp_path / "run" / "step_1"
    step.mkdir(parents=True)
    target = step / "computer_use_raw.json"
    target.write_text("{}")
    link = step / "link.json"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        link = None
    run_dir = tmp_path / "run"
    assert rp._local(str(target), run_dir) == target.resolve()
    if link is not None:
        assert rp._local(str(link), run_dir) == target.resolve()  # a link that stays inside is fine
    assert rp._local(str(tmp_path / "elsewhere" / "x.json"), run_dir) is None


def test_a_normal_run_still_records_with_its_own_absolute_paths(tmp_path):
    run_dir = _fresh_run(tmp_path)
    assert len(rp.record_run(run_dir, task="t", mode="desktop")["turns"]) == 4


def test_the_typed_prefix_count_reaches_the_replayed_action(tmp_path):
    # KAN-438: a replay that dropped the count would read a stopped type as a different one.
    from operon.models.policy import ActionType, AgentAction

    action = {"action_type": "type", "text": "hello"}
    row = {"step_index": 1, "executed_action": {
        "action": action, "success": False, "detail": "stopped", "typed_prefix_chars": 0}}
    (tmp_path / "run.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    steps = rp.logged_steps(tmp_path)
    assert steps[0]["typed_prefix_chars"] == 0
    older = {k: v for k, v in steps[0].items() if k != "typed_prefix_chars"}  # an earlier recording
    screen = rp.ReplayExecutor(64, 48, tmp_path, [steps[0], older])
    typed = AgentAction(action_type=ActionType.TYPE, text="hello", x=1, y=2)
    assert asyncio.run(screen.execute(typed)).typed_prefix_chars == 0
    assert asyncio.run(screen.execute(typed)).typed_prefix_chars is None


_TYPE = {"action_type": "type", "text": "hello", "x": 1, "y": 2}
_CLICK = {"action_type": "click", "x": 3, "y": 4}
_ASKED = "Stopped before typing: the page asked a question"


def _batch(*actions: dict) -> dict:
    return {"action_type": "batch", "actions": list(actions)}


# Each row is a success that a page dialog stopped before "hello" was typed.
@pytest.mark.parametrize("executed", [
    pytest.param({"action": _TYPE, "detail": _ASKED, "stopped_before_typing": True}, id="type"),
    pytest.param({"action": _batch(_CLICK, _TYPE), "batch_failed_index": 0,
                  "detail": "Batch stopped after click: the page asked a question (click)"}, id="batch-at-0"),
    pytest.param({"action": _batch(_batch(_CLICK, _TYPE), _CLICK), "batch_failed_index": 0,
                  "inner_stopped_indexes": [0],
                  "detail": "Batch stopped after batch: the page asked a question (batch)"}, id="nested-at-0"),
    pytest.param({"action": _TYPE, "detail": _ASKED}, id="old-type"),
    pytest.param({"action": _batch(_batch(_CLICK, _TYPE), _CLICK), "batch_failed_index": 0,
                  "detail": "Batch stopped after batch: the page asked a question; inner batch stopped at 0 (batch)"},
                 id="old-nested"),
])
def test_a_dialog_stopped_success_replays_as_far_as_it_got(tmp_path, executed):
    from operon.agent.done_proof import _collect_executed
    from operon.models.policy import AgentAction

    action = AgentAction.model_validate(executed["action"])
    original = {**executed, "action": action.model_dump(mode="json"), "success": True}
    row = {"step_index": 1, "executed_action": original}
    (tmp_path / "run.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    screen = rp.ReplayExecutor(64, 48, tmp_path, rp.logged_steps(tmp_path))
    result = asyncio.run(screen.execute(action))

    wanted: list = []
    _collect_executed(original, wanted)
    found: list = []
    _collect_executed(result.model_dump(mode="json"), found)
    assert found == wanted
    assert "type" not in [done.action_type for done in found]


def test_a_replay_has_no_task_limits(tmp_path):
    """KAN-550: a replay relied on having no dollar or time limit, so it asks for none."""
    with rp.loop_environment({"OPERON_DESKTOP_PLATFORM": "windows"}):
        run = asyncio.run(rp.run_turns(TURNS, mode="desktop", intent="Type hello in Notepad and save",
                                       width=1280, height=800, root=tmp_path, max_steps=10))
    state = json.loads((run.run_dir / "state.json").read_text(encoding="utf-8"))
    assert [state[k] for k in ("max_cost_usd", "max_minutes", "max_step_seconds")] == [None, None, None]


def test_recording_reads_a_row_whose_text_holds_an_odd_line_mark(tmp_path):
    mark = "one\u2028two\u2029three\x85four"  # KAN-503: str.splitlines() cuts here
    action = AgentAction(action_type=ActionType.TYPE, text=mark)
    append_step_log(tmp_path / "run.jsonl", step_row(ExecutedAction(action=action, success=True, detail=mark)))
    [step] = rp._step_logs(tmp_path)
    assert step["executed_action"]["detail"] == mark


def _done_saying(text: str) -> dict:
    return {**done(), "rationale": text, "model_content": {"parts": [{"text": text}]}}


def test_a_saved_file_passes_the_done_check_in_the_replay_too(tmp_path):
    """KAN-448: the recording dropped what write_file returned, so the replay called "I saved the file" unproven."""
    from operon.executor.tools import ToolExecutor

    target = tmp_path / "files" / "note.txt"
    target.parent.mkdir()
    settings = {"OPERON_DONE_PROOF": "on", "OPERON_TOOLS": "files", "OPERON_ALLOWED_FILE_ROOTS": str(target.parent)}
    (tmp_path / "frames").mkdir()
    turns = [call("write_file", path=str(target), content="milk"), _done_saying("I saved the file (step 1).")]
    recording = _record(tmp_path, turns, settings=settings, expect="succeeded",
                        executor=ToolExecutor(rp.ReplayExecutor(1280, 800, tmp_path / "frames"), ("write_file",)))
    assert target.read_text(encoding="utf-8") == "milk"  # the first run really wrote it
    assert len(recording["steps"]) == 2
    assert recording["steps"][0]["tool_outputs"] == [{"tool": "write_file", "ok": True, "output": ""}]
    assert "tool_outputs" not in recording["steps"][1]
    target.unlink()
    _replays(recording)
    assert not target.exists()  # and the replay wrote nothing


def _tool(name: str, **args) -> dict:
    return {"action_type": "tool", "tool": name, "tool_args": args}


def test_a_recording_keeps_no_text_a_tool_returned(tmp_path):
    """KAN-448: a tool's answer can be a file, a page or a secret; only the lines the done check reads stay."""
    from operon.agent.done_proof import _collect_executed
    from operon.executor.batch_detail import batch_failure_fields

    controls = [{"id": "a1", "op": "type", "value": "milk"}, {"id": "a2", "op": "click"}]
    action = AgentAction.model_validate({"action_type": "batch", "actions": [
        _tool("read_file", path="a.txt"),
        {"action_type": "batch", "actions": [_tool("act_on_controls", actions=controls)]}]})
    outputs = [
        ToolOutput(tool="read_file", ok=True, output="private words\na1 click: ok"),
        ToolOutput(tool="act_on_controls", ok=False,
                   output="a1 type: ok - private note\nprivate click: ok\na2 click: FAILED - private reason"),
    ]
    # The details as the executors word them: a failed tool's detail quotes its answer.
    inner = action.actions[1]
    failed = ExecutedAction(action=inner.actions[0], success=False, detail=f"act_on_controls: {outputs[1].output}")
    nested = ExecutedAction(action=inner, success=False, **batch_failure_fields(inner.actions[0], failed, 0))
    executed = ExecutedAction(action=action, success=False, tool_outputs=outputs,
                              **batch_failure_fields(inner, nested, 1))
    assert "private reason" in executed.detail
    append_step_log(tmp_path / "run.jsonl", step_row(executed))
    [step] = rp.logged_steps(tmp_path)
    assert step["tool_outputs"] == [
        {"tool": "read_file", "ok": True, "output": ""},
        {"tool": "act_on_controls", "ok": False, "output": "a1 type: ok"},
    ]
    assert "private" not in json.dumps(step)

    older = {k: v for k, v in step.items() if k != "tool_outputs"}  # a recording made before this
    screen = rp.ReplayExecutor(64, 48, tmp_path, [step, older])
    replayed = asyncio.run(screen.execute(action))
    # The live check would also count the page's own "private click: ok" line, which names no control the model asked for.
    outputs[1] = outputs[1].model_copy(update={"output": outputs[1].output.replace("private click: ok\n", "")})
    wanted: list = []
    _collect_executed(executed.model_copy(update={"tool_outputs": outputs}).model_dump(mode="json"), wanted)
    found: list = []
    _collect_executed(replayed.model_dump(mode="json"), found)
    assert found == wanted and any(done.text == "milk" for done in found)
    assert asyncio.run(screen.execute(action)).tool_outputs is None


@pytest.mark.parametrize("in_batch", [False, True])
@pytest.mark.parametrize(("answer", "refused"), [("private words", False), ("private: Nothing was done", True)])
def test_a_failed_tool_call_is_recorded_without_its_answer(tmp_path, answer, refused, in_batch):
    """KAN-448: the detail of a failed call quotes its answer; only "it never ran" is kept from it."""
    from operon.agent.done_proof import _collect_executed
    from operon.executor.batch_detail import batch_failure_fields

    call_ = AgentAction.model_validate(_tool("read_file", path="a.txt"))
    outputs = [ToolOutput(tool="read_file", ok=False, output=answer)]
    executed = ExecutedAction(action=call_, success=False, detail=f"read_file: {answer}", tool_outputs=outputs)
    if in_batch:
        batch = AgentAction.model_validate(_batch(_tool("read_file", path="a.txt"), _CLICK))
        executed = ExecutedAction(action=batch, success=False, tool_outputs=outputs,
                                  **batch_failure_fields(call_, executed, 0))
    append_step_log(tmp_path / "run.jsonl", step_row(executed))
    [step] = rp.logged_steps(tmp_path)
    assert "private" not in json.dumps(step)
    replayed = asyncio.run(rp.ReplayExecutor(64, 48, tmp_path, [step]).execute(executed.action))
    wanted: list = []
    _collect_executed(executed.model_dump(mode="json"), wanted)
    found: list = []
    _collect_executed(replayed.model_dump(mode="json"), found)
    assert found == wanted and bool(found) is not refused
