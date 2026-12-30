"""KAN-575: the status names the model's question, and ``/answer`` hands the person's words to the model."""

from __future__ import annotations

import json

import pytest

from evals import replay as rp
from operon.agent import control
from operon.api.runtime import tasks
from operon.core import vault
from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.store.checkpoints import _flag
from tests.api.test_frontdoor import _client, _start, _use
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

ASK = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Which account?", tool="ask_user")


@pytest.fixture(autouse=True)
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


async def _asked(monkeypatch, tmp_path, client, action=ASK):
    loop, executor = build_loop(monkeypatch, tmp_path, [action, CLICK_SAVE])
    _use(monkeypatch, loop)
    run_id = (await _start(client))["run_id"]
    await loop.step_run(StepRequest(run_id=run_id))
    return loop, executor, run_id


async def test_the_answer_route(monkeypatch, tmp_path, scheduled) -> None:
    async with _client() as client:
        loop, executor, run_id = await _asked(monkeypatch, tmp_path, client)
        waiting = (await client.get(f"/app/api/runs/{run_id}")).json()["waiting"]
        record = await loop.run_store.get_run(run_id)
        assert waiting == {"kind": "question", "gate": None, "reason": "Which account?", "question": record.question_id()}

        stale = await client.post(f"/app/api/runs/{run_id}/answer", json={"text": "work", "question": "0" * 16})
        long = await client.post(f"/app/api/runs/{run_id}/answer", json={"text": "x" * 1001})
        blank = await client.post(f"/app/api/runs/{run_id}/answer", json={"text": "  "})
        assert (stale.status_code, long.status_code, blank.status_code) == (409, 422, 422)
        assert control.peek_person_note(run_id) is None

        ok = await client.post(
            f"/app/api/runs/{run_id}/answer", json={"text": "the work one", "question": waiting["question"]}
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["status"] == RunStatus.RUNNING.value and ok.json()["waiting"] is None
        assert control.peek_person_note(run_id) == "the work one"
        record = await loop.run_store.get_run(run_id)
        assert record.approval_count == 0 and record.model_question is None

        again = await client.post(f"/app/api/runs/{run_id}/answer", json={"text": "again"})
        assert again.status_code == 409

    assert executor.executed == []


async def test_answer_is_refused_in_a_takeover_and_without_a_question(monkeypatch, tmp_path) -> None:
    async with _client() as client:
        _, _, run_id = await _asked(monkeypatch, tmp_path, client)
        await client.post(f"/app/api/runs/{run_id}/takeover")
        taken = await client.post(f"/app/api/runs/{run_id}/answer", json={"text": "x"})
        other = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="I am stuck")
        _, _, second = await _asked(monkeypatch, tmp_path / "b", client, other)
        not_asked = await client.post(f"/app/api/runs/{second}/answer", json={"text": "x"})

    assert taken.status_code == 409 and not_asked.status_code == 409
    assert control.peek_person_note(run_id) is None and control.peek_person_note(second) is None


@pytest.mark.parametrize("note", ["the work one", None], ids=["note", "bare"])
async def test_declining_a_question_answers_it_or_continues(monkeypatch, tmp_path, note) -> None:
    hints: list[str] = []
    async with _client() as client:
        loop, executor, run_id = await _asked(monkeypatch, tmp_path, client)
        loop.perception_service.add_advisory_hints = lambda new, **_: hints.extend(new)
        waiting = (await client.get(f"/app/api/runs/{run_id}")).json()["waiting"]
        body = {"note": note, "question": waiting["question"]} if note else {}
        response = await client.post(f"/app/api/runs/{run_id}/decline", json=body)
        assert response.status_code == 200, response.text
        assert control.peek_person_note(run_id) == note
        assert control.peek_override_hint(run_id) is None and control.take_decisions(run_id) == []

    said = "answered your question" if note else "without answering"
    assert len(hints) == 1 and said in hints[0] and executor.executed == []


async def test_a_cut_off_question_run_is_resumed_first(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_CHECKPOINTS", "on")
    hints: list[str] = []
    async with _client() as client:
        loop, _, run_id = await _asked(monkeypatch, tmp_path, client)
        record = await loop.run_store.get_run(run_id)
        _flag(record)  # what a restart does to a run that was waiting
        await loop.run_store.save_state(record)
        loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])  # the new process
        loop.perception_service.add_advisory_hints = lambda new, **_: hints.extend(new)
        _use(monkeypatch, loop)

        url = f"/app/api/runs/{run_id}"
        assert (await client.get(url)).json()["waiting"]["kind"] == "interrupted"
        before = (await loop.run_store.get_run(run_id)).model_dump()
        refused = await client.post(f"{url}/answer", json={"text": "the work one"})
        assert refused.status_code == 409 and "resume it first" in refused.text
        assert (await loop.run_store.get_run(run_id)).model_dump() == before
        assert control.peek_person_note(run_id) is None and not hints

        assert (await client.post(f"{url}/resume-interrupted")).status_code == 200
        waiting = (await client.get(url)).json()["waiting"]
        assert (waiting["kind"], waiting["reason"]) == ("question", "Which account?")
        ok = await client.post(f"{url}/answer", json={"text": "the work one", "question": waiting["question"]})
        assert ok.status_code == 200, ok.text

    assert control.peek_person_note(run_id) == "the work one"
    assert any("answered your question" in hint and "Which account?" in hint for hint in hints)
    assert executor.executed == []


# KAN-633: ready-made answers.

CHOICES = ["Yes, buy it", "Keep looking"]
OFFER = ASK.model_copy(update={"choices": CHOICES})


async def test_the_status_offers_the_choices_and_a_click_is_a_plain_answer(monkeypatch, tmp_path) -> None:
    async with _client() as client:
        loop, executor, run_id = await _asked(monkeypatch, tmp_path, client, OFFER)
        url = f"/app/api/runs/{run_id}"
        waiting = (await client.get(url)).json()["waiting"]
        assert waiting["choices"] == CHOICES

        stale = await client.post(f"{url}/answer", json={"text": CHOICES[0], "question": "0" * 16})
        assert stale.status_code == 409 and control.peek_person_note(run_id) is None
        plain = await client.post(f"{url}/answer", json={"text": "  "})
        assert plain.status_code == 422

        ok = await client.post(f"{url}/answer", json={"text": CHOICES[0], "question": waiting["question"]})
        assert ok.status_code == 200, ok.text
        record = await loop.run_store.get_run(run_id)
        assert control.peek_person_note(run_id) == CHOICES[0]
        assert record.approval_count == 0 and record.model_choices == []

    assert executor.executed == []


async def test_a_picked_yes_approves_no_risky_step(monkeypatch, tmp_path) -> None:
    risky = AgentAction(action_type=ActionType.TYPE, text="confirm the purchase", x=1, y=1)
    loop, executor = build_loop(monkeypatch, tmp_path, [OFFER, risky])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        url = f"/app/api/runs/{run_id}"
        asked = (await client.get(url)).json()["waiting"]["question"]
        await client.post(f"{url}/answer", json={"text": CHOICES[0], "question": asked})
        await loop.step_run(StepRequest(run_id=run_id))
        waiting = (await client.get(url)).json()["waiting"]

    assert (waiting["kind"], waiting["gate"]) == ("approval", "trust") and "choices" not in waiting
    assert executor.executed == []


@pytest.mark.parametrize("how", ["takeover", "stop"])
async def test_no_buttons_after_a_takeover_or_a_stop(monkeypatch, tmp_path, how: str) -> None:
    async with _client() as client:
        loop, _, run_id = await _asked(monkeypatch, tmp_path, client, OFFER)
        url = f"/app/api/runs/{run_id}"
        response = await client.post(f"{url}/{how}", json={})
        assert response.status_code == 200, response.text
        assert "choices" not in ((await client.get(url)).json()["waiting"] or {})
        if how == "takeover":
            assert (await loop.run_store.get_run(run_id)).model_choices == []


async def test_a_choice_that_became_a_secret_is_on_no_button(monkeypatch, tmp_path) -> None:
    value = "zq7" + "Xk9pw" + "Lm2"
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    async with _client() as client:
        action = ASK.model_copy(update={"choices": [value, "Another one"]})
        _, _, run_id = await _asked(monkeypatch, tmp_path, client, action)
        url = f"/app/api/runs/{run_id}"
        assert (await client.get(url)).json()["waiting"]["choices"] == [value, "Another one"]

        vault.set_secret("pw", value)  # saved after the question was: the view still masks
        waiting = (await client.get(url)).json()["waiting"]

    assert waiting["kind"] == "question" and "choices" not in waiting


def _one_question_turns(fmt: str, args: dict) -> tuple[str | None, list[dict]]:
    """One question with ``args`` in the shape of each backend's replies, then the end of the run."""
    text = json.dumps(args)
    if fmt == "claude":
        ask = {"type": "tool_use", "id": "q1", "name": "ask_user", "input": args}
        done = {"type": "text", "text": "done"}
        return "claude-sonnet-5-5", [
            {"content": [ask], "stop_reason": "tool_use"}, {"content": [done], "stop_reason": "end_turn"}]
    if fmt == "openai_responses":
        ask = {"type": "function_call", "call_id": "q1", "name": "ask_user", "arguments": text}
        done = {"type": "message", "content": [{"type": "output_text", "text": "done"}]}
        return "openai-computer-use", [{"id": "r0", "output": [ask]}, {"id": "r1", "output": [done]}]
    if fmt == "openai_chat":
        def reply(name: str, arguments: str) -> dict:
            call = {"id": "q1", "type": "function", "function": {"name": name, "arguments": arguments}}
            return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]},
                                 "finish_reason": "tool_calls"}]}

        return "qwen3-vl-32b", [reply("ask_user", text), reply("done", "{}")]

    def turn(name: str, arguments: dict) -> dict:
        call = {"name": name, "args": arguments}
        return {
            "perception": {"summary": "s", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
            "function_call": call, "function_calls": [call], "rationale": "", "confidence": 0.7,
            "active_subgoal": "s", "model_content": {"parts": [{"function_call": call}]},
        }

    return None, [turn("ask_user", args), turn("give_up", {"reason": "no"})]


@pytest.mark.parametrize("resumes", [0, 1], ids=["waiting", "answered"])
@pytest.mark.parametrize("fmt", ["claude", "gemini", "openai_chat", "openai_responses"])
async def test_a_secret_in_a_choice_is_in_no_file_and_no_view_of_the_run(monkeypatch, tmp_path, fmt, resumes) -> None:
    value = "zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "work" / "runs"))  # where the observer looks
    vault.set_secret("pw", value)
    profile, turns = _one_question_turns(fmt, {"question": "Which?", "choices": [f"Use {value}", "Another one"]})
    settings = {"OPERON_ASK_USER": "on", "OPERON_MODEL_PROFILE": profile, "OPERON_DESKTOP_BACKEND": "computer_use"}
    with rp.loop_environment(settings):
        run = await rp.run_turns(
            turns, mode="desktop", intent="Type hello", width=1280, height=800, root=tmp_path / "work",
            max_steps=10, fmt=fmt, profile=profile, resumes_allowed=resumes,
        )
    run_id = run.run_dir.name

    names = {path.name for path in run.run_dir.rglob("*") if path.is_file()}
    assert {"run.jsonl", "state.json"} <= names
    assert '"policy_decision"' in (run.run_dir / "run.jsonl").read_text(encoding="utf-8")  # no backend has its own file
    assert any(name.endswith(("_raw.txt", "_parsed.json")) for name in names), names  # the model's own files
    for path in (tmp_path / "work").rglob("*"):
        if path.is_file():
            assert value.encode() not in path.read_bytes(), path
    assert "Another one" in (run.run_dir / "run.jsonl").read_text(encoding="utf-8")  # the choices did get that far

    loop, _ = build_loop(monkeypatch, run.run_dir.parent, [])
    _use(monkeypatch, loop)
    async with _client() as client:
        for view in (f"/app/api/runs/{run_id}", f"/app/api/runs/{run_id}/report", f"/observer/api/run/{run_id}"):
            response = await client.get(view)
            assert response.status_code == 200, (view, response.text)
            assert value not in response.text, view
