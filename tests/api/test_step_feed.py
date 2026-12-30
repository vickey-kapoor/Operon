"""KAN-390: the data the Run room shows for each step: label, channel, thought, tool cards, screenshot."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from operon.api import frontdoor, step_feed
from operon.api.runtime import loops
from operon.api.server import app
from operon.core import vault
from operon.core.secret_text import Needles
from operon.environments.osworld import _typed_failed, _typed_phrase
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.logs import ModelDebugArtifacts, StepLog
from operon.models.perception import ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.verification import VerificationResult, VerificationStatus
from tests.fixtures.batches import batch, failed_batch, stopped_batch, untyped
from tests.fixtures.links import link_dir_or_skip
from tests.fixtures.part_done import asked_controls_call

RUN_ID = "run-feed"
SECRET = "hunter2-vault-value-XYZ"


def _debug() -> ModelDebugArtifacts:
    return ModelDebugArtifacts(prompt_artifact_path="p", raw_response_artifact_path="r", parsed_artifact_path="d")


def _row(run_dir: Path, index: int, action: AgentAction, *, thought: str = "Because.", outputs: list[ToolOutput] | None = None,
         detail: str = "ok", success: bool = True, channels: dict[str, int] | None = None) -> dict:
    step = run_dir / f"step_{index}"
    step.mkdir(parents=True, exist_ok=True)
    (step / "before.png").write_bytes(b"before")
    (step / "after.png").write_bytes(b"after")
    entry = StepLog(
        run_id=RUN_ID, step_id=f"step_{index}", step_index=index,
        before_artifact_path=str(step / "before.png"), after_artifact_path=str(step / "after.png"),
        perception_debug=_debug(), policy_debug=_debug(),
        perception=ScreenPerception(summary="s", page_hint="unknown", capture_artifact_path=str(step / "before.png"), visible_elements=[]),
        policy_decision=PolicyDecision(action=action, rationale=thought, confidence=0.5, active_subgoal="g"),
        executed_action=ExecutedAction(action=action, success=success, detail=detail, tool_outputs=outputs),
        verification_result=VerificationResult(status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="ok"),
        recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue"),
        action_channels=channels or {},
    )
    return json.loads(entry.model_dump_json())


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    vault.set_secret("bank", SECRET)
    run_dir = tmp_path / "runs" / RUN_ID
    run_dir.mkdir(parents=True)
    async def get_run(run_id: str):
        return SimpleNamespace(run_id=run_id)

    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path / "runs", get_run=get_run))
    monkeypatch.setattr(loops, "loop_for_run", lambda run_id: loop)
    return run_dir


def _write(run_dir: Path, rows: list[dict]) -> None:
    (run_dir / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _steps(run_dir: Path) -> list[dict]:
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=run_dir.parent))
    return frontdoor._steps(loop, RUN_ID)


def _act(**kw) -> AgentAction:
    return AgentAction(**kw)


def test_labels_name_what_happened_and_never_the_typed_text(run: Path) -> None:
    rows = [
        _row(run, 1, _act(action_type=ActionType.CLICK, x=10, y=20)),
        _row(run, 2, _act(action_type=ActionType.TYPE, text="my private words")),
        _row(run, 3, _act(action_type=ActionType.NAVIGATE, url="https://example.com/a?b=1")),
        _row(run, 4, _act(action_type=ActionType.STOP, text="done")),
        _row(run, 5, _act(action_type=ActionType.WAIT_FOR_USER, text="approve?")),
        _row(run, 6, _act(action_type=ActionType.SCROLL, x=5, y=5, scroll_amount=-300)),
        _row(run, 7, _act(action_type=ActionType.PRESS_KEY, key="Enter")),
    ]
    _write(run, rows)
    steps = _steps(run)
    assert [s["label"] for s in steps] == [
        "Clicked (10, 20)", "Typed text", "Visited example.com", "Gave the answer", "Waiting for you", "Scrolled down", "Pressed Enter",
    ]
    assert all("private" not in s["label"] for s in steps)


def test_a_structure_click_names_its_control(run: Path) -> None:
    read = _act(action_type=ActionType.TOOL, tool="read_controls", tool_args={})
    act = _act(action_type=ActionType.TOOL, tool="act_on_controls",
               tool_args={"actions": [{"id": "a2", "op": "click"}, {"id": "a1", "op": "type", "value": "secret words"}]})
    listing = 'a1 textbox "Email" [focused]\na2 button "Submit" (1,2,3,4)'
    _write(run, [
        _row(run, 1, read, outputs=[ToolOutput(tool="read_controls", ok=True, output=listing)]),
        _row(run, 2, act, outputs=[ToolOutput(tool="act_on_controls", ok=True, output="a2 click: ok\na1 type: ok")]),
    ])
    steps = _steps(run)
    assert steps[1]["label"] == "Clicked the 'Submit' button and Typed into the 'Email' field"
    assert "secret words" not in json.dumps(steps[1])
    assert steps[1]["channel"] == "structure" and steps[1]["environment_block"] == "Using web browser"


def test_channel_comes_from_the_kan_274_classifier(run: Path) -> None:
    shell = _act(action_type=ActionType.TOOL, tool="run_shell", tool_args={"command": "ls"})
    _write(run, [
        _row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2)),
        _row(run, 2, shell, outputs=[ToolOutput(tool="run_shell", ok=True, output="a")]),
        _row(run, 3, _act(action_type=ActionType.WAIT, wait_ms=100)),
    ])
    steps = _steps(run)
    assert [s["channel"] for s in steps] == ["pixels", "code", "other"]
    assert [s["environment_block"] for s in steps] == ["Using web browser", None, None]


def test_tool_cards_say_whether_the_step_needed_approval(run: Path) -> None:
    fetch = _act(action_type=ActionType.TOOL, tool="http_get", tool_args={"url": "https://example.com/x"}, url="https://example.com/x")
    shell = _act(action_type=ActionType.TOOL, tool="run_shell", tool_args={"command": "echo hi"})
    pause = _act(action_type=ActionType.WAIT_FOR_USER, text="approve?")
    _write(run, [
        _row(run, 1, fetch, outputs=[ToolOutput(tool="http_get", ok=True, output="page " * 200)]),
        _row(run, 2, pause),  # the loop's pause writes its own row at the step that asked
        _row(run, 3, shell, outputs=[ToolOutput(tool="run_shell", ok=False, output="denied")]),
        _row(run, 4, shell, outputs=[ToolOutput(tool="run_shell", ok=True, output="hi")]),
    ])
    # the audit names the pausing step (2); the approved call runs one step later (3)
    event = {"request_id": "r", "run_id": RUN_ID, "step_index": 2, "category": "shell", "outcome": "approved"}
    (run / "approval_audit.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    steps = _steps(run)
    first, resumed, later = steps[0]["tools"][0], steps[2]["tools"][0], steps[3]["tools"][0]
    assert first["name"] == "http_get" and first["ran"] == "http_get: https://example.com/x"
    assert first["approval"] == "not_needed" and first["ok"] is True and len(first["result"]) <= step_feed.RESULT_LIMIT
    assert resumed["approval"] == "needed" and resumed["ok"] is False and resumed["ran"] == "run_shell: echo hi"
    assert later["approval"] == "not_needed"  # an unrelated later step is not covered by that approval


def test_a_ran_tool_card_shows_the_exact_command_and_path(run: Path) -> None:
    """KAN-501: nothing is joined, hidden characters are written out, and a stored secret stays masked."""
    command = f"echo  a # b\n\trm x\u202e {SECRET}"
    shell = _act(action_type=ActionType.TOOL, tool="run_shell", tool_args={"command": command})
    write = _act(action_type=ActionType.TOOL, tool="write_file",
                 tool_args={"path": f"/tmp/A  b\n{SECRET}.txt", "content": "not shown"})
    long = _act(action_type=ActionType.TOOL, tool="run_shell", tool_args={"command": "x\n" * 300})
    _write(run, [
        _row(run, 1, shell, outputs=[ToolOutput(tool="run_shell", ok=True, output="a")]),
        _row(run, 2, write, outputs=[ToolOutput(tool="write_file", ok=True, output="ok")]),
        _row(run, 3, long, outputs=[ToolOutput(tool="run_shell", ok=True, output="a")]),
    ])
    ran = [step["tools"][0]["ran"] for step in _steps(run)]
    assert ran[0] == "run_shell: echo  a # b\n\trm x\\u202e [secret]"
    assert ran[1] == "write_file: /tmp/A  b\\n[secret].txt"
    assert len(ran[2]) == step_feed.RAN_LIMIT and ran[2].endswith("\u2026")


def test_an_approval_marks_the_first_logged_step_after_it_even_with_no_pause_row(run: Path) -> None:
    shell = _act(action_type=ActionType.TOOL, tool="run_shell", tool_args={"command": "echo hi"})
    out = [ToolOutput(tool="run_shell", ok=True, output="hi")]
    _write(run, [_row(run, 1, shell, outputs=out), _row(run, 2, shell, outputs=out), _row(run, 3, shell, outputs=out)])
    event = {"request_id": "r", "run_id": RUN_ID, "step_index": 1, "category": "shell", "outcome": "approved"}
    (run / "approval_audit.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    approvals = [s["tools"][0]["approval"] for s in _steps(run)]
    assert approvals == ["not_needed", "needed", "not_needed"]


def test_an_answer_and_a_tool_result_keep_their_whitespace_and_stay_masked(run: Path) -> None:
    code = f"def f():\n    return 1  # two  spaces\n\nprint(f())  {SECRET}\n"
    read = _act(action_type=ActionType.TOOL, tool="read_file", tool_args={"path": "/tmp/a.py"})
    _write(run, [
        _row(run, 1, read, outputs=[ToolOutput(tool="read_file", ok=True, output=code)]),
        _row(run, 2, _act(action_type=ActionType.STOP, text=code)),
    ])
    steps = _steps(run)
    expected = "def f():\n    return 1  # two  spaces\n\nprint(f())  [secret]\n"
    assert steps[0]["tools"][0]["result"] == expected
    assert steps[1]["answer"] == expected
    assert "\n" not in steps[1]["label"] and "  " not in steps[0]["tools"][0]["ran"]


def test_a_stored_secret_is_masked_in_thought_and_tool_result(run: Path) -> None:
    read = _act(action_type=ActionType.TOOL, tool="read_file", tool_args={"path": "/tmp/a.txt"})
    _write(run, [_row(run, 1, read, thought=f"The code is {SECRET}.", outputs=[ToolOutput(tool="read_file", ok=True, output=f"x {SECRET} y")])])
    step = _steps(run)[0]
    new = {key: step[key] for key in ("label", "thought", "tools", "screenshot_url")}  # `why` keeps its old, unmasked text
    assert SECRET not in json.dumps(new)
    assert "[secret]" in step["thought"] and "[secret]" in step["tools"][0]["result"]


def test_a_stop_step_carries_its_whole_answer_masked(run: Path) -> None:
    long = "All done. " * 40 + f"The code was {SECRET}."
    stop = _act(action_type=ActionType.STOP, text=long)
    by_thought = _act(action_type=ActionType.STOP)
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2)), _row(run, 2, stop),
                 _row(run, 3, by_thought, thought=f"Finished, {SECRET}.")])
    steps = _steps(run)
    assert steps[0]["answer"] == ""
    assert SECRET not in steps[1]["answer"] and "[secret]" in steps[1]["answer"]
    assert steps[1]["answer"].startswith("All done.") and len(steps[1]["answer"]) > 300  # not cut to 80
    assert steps[2]["answer"] == "Finished, [secret]."


def test_a_stop_is_named_by_whether_it_gave_an_answer(run: Path) -> None:
    silent = _act(action_type=ActionType.STOP)
    planned = _row(run, 4, silent, thought="", detail="Acknowledged stop")
    planned["plan_answer"] = "330 metres."
    _write(run, [
        _row(run, 1, _act(action_type=ActionType.STOP, text=f"The code is {SECRET}.")),
        _row(run, 2, silent, thought="", detail="Acknowledged stop"),
        _row(run, 3, silent, thought="The tower is 330 metres.", detail="Acknowledged stop"),
        planned,
    ])
    steps = _steps(run)
    # KAN-609: the executor's own detail is not the model giving an answer.
    assert [s["label"] for s in steps] == ["Gave the answer", "Ended the task", "Gave the answer", "Gave the answer"]
    assert [s["answer"] for s in steps] == [
        "The code is [secret].", "", "The tower is 330 metres.", "330 metres.",
    ]


def test_existing_step_keys_are_unchanged(run: Path) -> None:
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))])
    step = _steps(run)[0]
    old = {"step", "action", "action_type", "ok", "detail", "verification", "checked_by", "why", "text", "screenshot", "plan_answer"}
    new = {"label", "channel", "thought", "answer", "gave_up", "tools", "screenshot_url", "screen_before", "environment_block"}
    assert set(step) == old | new
    assert step["action"] == "click" and step["screenshot"].endswith("after.png")


def test_a_row_says_when_its_picture_is_the_screen_before_it(run: Path) -> None:
    click = _act(action_type=ActionType.CLICK, x=1, y=2)
    rows = [_row(run, 1, click), _row(run, 2, click), _row(run, 3, _act(action_type=ActionType.STOP)),
            _row(run, 4, _act(action_type=ActionType.WAIT_FOR_USER, text="Sign in")), _row(run, 5, click)]
    for row in rows[1:4]:
        row["after_artifact_path"] = None  # no after-image: the feed falls back to before.png
    rows[4]["after_artifact_path"], rows[4]["before_artifact_path"] = None, str(run / "gone.png")  # no picture
    _write(run, rows)
    steps = _steps(run)
    assert [bool(s["screenshot_url"]) for s in steps] == [True, True, True, True, False]
    assert [s["screen_before"] for s in steps] == [False, True, False, False, False]


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def test_the_screenshot_route_serves_the_image_and_refuses_the_rest(run: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    typed = _act(action_type=ActionType.TYPE, text="{{secret:bank}}")
    _write(run, [_row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2)), _row(run, 2, typed)])
    steps = _steps(run)
    assert steps[0]["screenshot_url"] == f"/app/api/runs/{RUN_ID}/steps/1/screenshot"
    assert steps[1]["screenshot_url"] is None  # a secret step shows no image
    auth = {"X-API-Key": "s3cret"}
    async with _client() as client:
        assert (await client.get(steps[0]["screenshot_url"])).status_code == 401
        ok = await client.get(steps[0]["screenshot_url"], headers=auth)
        assert ok.status_code == 200 and ok.content == b"after"
        for path in (f"/app/api/runs/{RUN_ID}/steps/2/screenshot", f"/app/api/runs/{RUN_ID}/steps/9/screenshot"):
            assert (await client.get(path, headers=auth)).status_code == 404


async def test_a_path_outside_the_run_folder_is_never_served(run: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    outside = tmp_path / "elsewhere.png"
    outside.write_bytes(b"not yours")
    row = _row(run, 1, _act(action_type=ActionType.CLICK, x=1, y=2))
    row["after_artifact_path"] = row["before_artifact_path"] = str(outside)
    _write(run, [row])
    assert _steps(run)[0]["screenshot_url"] is None
    async with _client() as client:
        response = await client.get(f"/app/api/runs/{RUN_ID}/steps/1/screenshot", headers={"X-API-Key": "s3cret"})
    assert response.status_code == 404


@pytest.mark.parametrize("run_id", ["../outside", "a/b", "..", "", "x" * 65, "run\\..\\x"])
def test_the_feed_never_reads_a_folder_outside_the_runs_root(tmp_path: Path, run_id: str) -> None:
    (tmp_path / "outside").mkdir()
    with pytest.raises(ValueError):
        step_feed.feed_context(run_id, tmp_path / "runs", None)


def test_a_plain_run_id_reads_its_own_folder(tmp_path: Path) -> None:
    feed = step_feed.feed_context("run-1_a", tmp_path, None)
    assert feed.run_dir == tmp_path.resolve() / "run-1_a"


def _batch_row(run: Path, index: int, children: list[AgentAction], **executed_fields) -> dict:
    """A batch row whose executed action carries the executor's own stop and failure fields."""
    action = _act(action_type=ActionType.BATCH, actions=children)
    row = _row(run, index, action)
    row["executed_action"].update(executed_fields)
    return row


_CLICK = dict(action_type=ActionType.CLICK, x=10, y=20)


def test_a_batch_a_dialog_stopped_names_only_what_ran(run: Path) -> None:
    kids = [_act(**_CLICK), _act(action_type=ActionType.TYPE, text="hello")]
    _write(run, [_batch_row(run, 1, kids, batch_failed_index=0)])
    assert _steps(run)[0]["label"] == "Clicked (10, 20); stopped before 1 more"


def test_a_batch_whose_child_failed_does_not_claim_it(run: Path) -> None:
    kids = [_act(**_CLICK), _act(action_type=ActionType.TYPE, text="x"), _act(action_type=ActionType.PRESS_KEY, key="Enter")]
    row = _batch_row(run, 1, kids, batch_failed_index=1, success=False, detail="Batch failed on type: nope")
    _write(run, [row])
    assert _steps(run)[0]["label"] == "Clicked (10, 20), then tried to type text; stopped before 1 more"


def test_a_nested_batch_keeps_only_the_inner_children_that_ran(run: Path) -> None:
    inner = _act(action_type=ActionType.BATCH, actions=[_act(**_CLICK), _act(action_type=ActionType.TYPE, text="x"),
                                                         _act(action_type=ActionType.PRESS_KEY, key="Tab")])
    kids = [_act(action_type=ActionType.PRESS_KEY, key="Escape"), inner, _act(action_type=ActionType.WAIT, wait_ms=10)]
    # the inner batch failed on its second child (index 1), inside the outer batch's second child (index 1)
    row = _batch_row(run, 1, kids, batch_failed_index=1, success=False, inner_failed_indexes=[1], detail="Batch failed on batch: inner")
    _write(run, [row])
    assert _steps(run)[0]["label"] == "Pressed Escape, then Clicked (10, 20), then tried to type text; stopped before 2 more"


def _label(run: Path, executed: ExecutedAction) -> str:
    row = _row(run, 1, executed.action)
    row["executed_action"] = executed.model_dump(mode="json")
    _write(run, [row])
    return _steps(run)[0]["label"]


def test_a_type_stopped_before_typing_is_not_called_typed(run: Path) -> None:
    assert _label(run, untyped(_act(action_type=ActionType.TYPE, text="x", x=10, y=20))) == (
        "Clicked (10, 20); stopped before typing"
    )
    assert _label(run, untyped(_act(action_type=ActionType.TYPE, text="x"))) == "Stopped before typing"


def test_a_nested_dialog_stop_labels_only_what_ran(run: Path) -> None:
    typing = _act(action_type=ActionType.TYPE, text="x", x=1, y=2)
    escape = _act(action_type=ActionType.PRESS_KEY, key="Escape")
    inner = batch(_act(**_CLICK), typing, escape)
    outer = batch(escape, inner, escape)
    executed = stopped_batch(outer, 1, stopped_batch(inner, 1, untyped(typing)))
    assert _label(run, executed) == "Pressed Escape, then Clicked (10, 20), then Clicked (1, 2); stopped before typing and 2 more"
    assert _label(run, stopped_batch(batch(typing), 0, untyped(typing))) == "Clicked (1, 2); stopped before typing"


def test_a_nested_failure_labels_only_what_ran(run: Path) -> None:
    escape = _act(action_type=ActionType.PRESS_KEY, key="Escape")
    inner = batch(_act(**_CLICK), escape, escape)
    executed = failed_batch(batch(escape, inner, escape), 1, failed_batch(inner, 1))
    assert _label(run, executed) == "Pressed Escape, then Clicked (10, 20), then tried to press Escape; stopped before 2 more"


def test_a_batch_that_ran_whole_keeps_its_label(run: Path) -> None:
    kids = [_act(**_CLICK), _act(action_type=ActionType.TYPE, text="hello")]
    _write(run, [_batch_row(run, 1, kids)])
    assert _steps(run)[0]["label"] == "Clicked (10, 20), then Typed text"


def test_the_feed_keeps_the_maskers_needles_object(run: Path) -> None:
    feed = step_feed.feed_context(RUN_ID, run.parent, None)
    assert isinstance(feed.needles, Needles)  # never list(needles): that drops the encoded patterns


def test_encoded_forms_of_a_stored_secret_are_masked_everywhere(run: Path, monkeypatch) -> None:
    vault.set_secret("odd", "p@ss!word")
    typed = ["x=p%40ss!word", "y=p&#64;ss!word"]
    stop = _act(action_type=ActionType.STOP, text=f"answer {typed[0]} {typed[1]}")
    out = [ToolOutput(tool="read_file", ok=True, output=f"got {typed[0]} and {typed[1]}")]
    tool = _act(action_type=ActionType.TOOL, tool="read_file", tool_args={"path": f"/tmp/{typed[0]}"})
    _write(run, [_row(run, 1, tool, thought=f"thinking {typed[0]} {typed[1]}", outputs=out), _row(run, 2, stop)])
    # the feed's own fields (the older keys such as detail and text are not part of this change)
    dumped = json.dumps([{k: s[k] for k in ("label", "thought", "answer", "tools")} for s in _steps(run)])
    for leaked in ("p%40ss!word", "p&#64;ss!word", "p@ss!word"):
        assert leaked not in dumped
    assert "[secret]" in dumped


def test_a_stop_answer_adds_the_steps_plan_answer_once(run: Path) -> None:
    """KAN-388: the saved plan ANSWER line joins the model's words in the feed, as in the report."""
    stop = _act(action_type=ActionType.STOP)
    row = _row(run, 1, stop, thought="Finished.")
    row["plan_answer"] = "R-1042"
    _write(run, [row])
    assert _steps(run)[0]["answer"] == "Finished. R-1042"


def test_the_feed_refuses_a_run_folder_linked_out_of_the_root(tmp_path: Path) -> None:
    root, elsewhere = tmp_path / "runs", tmp_path / "elsewhere"
    root.mkdir()
    (elsewhere / "run-1").mkdir(parents=True)
    link_dir_or_skip(root / "run-1", elsewhere / "run-1")
    with pytest.raises(ValueError):
        step_feed.feed_context("run-1", root, None)


def test_step_image_refuses_a_file_outside_the_run_folder(tmp_path: Path) -> None:
    run_dir, other = tmp_path / "run-1", tmp_path / "run-2"
    for folder in (run_dir, other):
        (folder / "step_1").mkdir(parents=True)
        (folder / "step_1" / "after.png").write_bytes(b"png")
    sibling_prefix = tmp_path / "run-1-extra"
    (sibling_prefix).mkdir()
    (sibling_prefix / "after.png").write_bytes(b"png")
    mine = SimpleNamespace(step_index=1, after_artifact_path=str(run_dir / "step_1" / "after.png"), before_artifact_path=None)
    theirs = SimpleNamespace(step_index=1, after_artifact_path=str(other / "step_1" / "after.png"), before_artifact_path=None)
    prefix = SimpleNamespace(step_index=1, after_artifact_path=str(sibling_prefix / "after.png"), before_artifact_path=None)
    dotted = SimpleNamespace(step_index=1, after_artifact_path=str(run_dir / ".." / "run-2" / "step_1" / "after.png"), before_artifact_path=None)

    assert step_feed.step_image(mine, run_dir, set()) == (run_dir / "step_1" / "after.png").resolve()
    assert step_feed.step_image(theirs, run_dir, set()) is None
    assert step_feed.step_image(prefix, run_dir, set()) is None  # a look-alike name is not inside the folder
    assert step_feed.step_image(dotted, run_dir, set()) is None


def _controls_call(count: int) -> AgentAction:
    items = [{"id": f"a{n}", "op": "click"} for n in range(1, count + 1)]
    return _act(action_type=ActionType.TOOL, tool="act_on_controls", tool_args={"actions": items})


_LISTING = 'a1 button "One"\na2 button "Two"\na3 button "Three"'


def _labels_after_a_read(run: Path, call: AgentAction, outputs: list[ToolOutput], **kw) -> str:
    read = _act(action_type=ActionType.TOOL, tool="read_controls", tool_args={})
    _write(run, [
        _row(run, 1, read, outputs=[ToolOutput(tool="read_controls", ok=True, output=_LISTING)]),
        _row(run, 2, call, outputs=outputs, **kw),
    ])
    return _steps(run)[1]["label"]


@pytest.mark.parametrize(("output", "label"), [
    ("a1 click: FAILED - the page asked a question\nNot run: a2, a3.\nWindow changed: no.",
     "Tried to click the 'One' button; stopped before 2 more controls"),
    ("a1 click: ok\na2 click: FAILED - gone\nNot run: a3.",
     "Clicked the 'One' button, then tried to click the 'Two' button; stopped before 1 more control"),
    ("a1 click: ok\na2 click: ok\na3 click: FAILED - gone",
     "Clicked the 'One' button and Clicked the 'Two' button, then tried to click the 'Three' button"),
    # A refused or broken call has no item lines: no control is named.
    ("act_on_controls a2 is not in the last read_controls list", "Tried to use the screen controls"),
    ("act_on_controls failed: RuntimeError: gone", "Tried to use the screen controls"),
    # Page text that looks like an item line counts only in the items' own order.
    ("a1 click: FAILED - a dialog said:\na2 click: ok\na3 click: ok",
     "Tried to click the 'One' button; stopped before 2 more controls"),
])
def test_a_controls_call_names_only_what_it_got_to(run: Path, output: str, label: str) -> None:
    outputs = [ToolOutput(tool="act_on_controls", ok=False, output=output)]
    assert _labels_after_a_read(run, _controls_call(3), outputs, success=False) == label


def test_a_failed_controls_call_with_no_output_names_no_control(run: Path) -> None:
    assert _labels_after_a_read(run, _controls_call(3), [], success=False) == "Tried to use the screen controls"


def test_more_than_three_done_controls_still_show_the_tried_one(run: Path) -> None:
    output = "".join(f"a{n} click: ok\n" for n in range(1, 5)) + "a5 click: FAILED - gone"
    label = _labels_after_a_read(run, _controls_call(5), [ToolOutput(tool="act_on_controls", ok=False, output=output)], success=False)
    assert label == (
        "Clicked the 'One' button, Clicked the 'Two' button, Clicked the 'Three' button (+1 more), "
        "then tried to click a control"
    )


def test_a_controls_call_in_a_batch_names_only_what_it_got_to(run: Path) -> None:
    shell = _act(action_type=ActionType.TOOL, tool="run_shell", tool_args={"command": "ls"})
    call = batch(shell, _controls_call(3), _act(**_CLICK))
    failing = ExecutedAction(action=call.actions[1], success=False, detail="gone")
    executed = failed_batch(call, 1, failing).model_copy(update={"tool_outputs": [
        ToolOutput(tool="run_shell", ok=True, output="a"),
        ToolOutput(tool="act_on_controls", ok=False, output="a1 click: ok\na2 click: FAILED - gone\nNot run: a3."),
    ]})
    read = _act(action_type=ActionType.TOOL, tool="read_controls", tool_args={})
    row = _row(run, 2, call)
    row["executed_action"] = executed.model_dump(mode="json")
    _write(run, [_row(run, 1, read, outputs=[ToolOutput(tool="read_controls", ok=True, output=_LISTING)]), row])
    assert _steps(run)[1]["label"] == (
        "Ran a command, then Clicked the 'One' button, then tried to click the 'Two' button; "
        "stopped before 1 more control; stopped before 1 more"
    )


_FAILED_LABELS: dict[ActionType, tuple[dict, str]] = {
    ActionType.CLICK: (dict(x=1, y=2), "Tried to click (1, 2)"),
    ActionType.DOUBLE_CLICK: (dict(x=1, y=2), "Tried to double-click (1, 2)"),
    ActionType.TRIPLE_CLICK: (dict(x=1, y=2), "Tried to triple-click (1, 2)"),
    ActionType.RIGHT_CLICK: (dict(x=1, y=2), "Tried to right-click (1, 2)"),
    ActionType.HOVER: (dict(x=1, y=2), "Tried to hover over (1, 2)"),
    ActionType.TYPE: (dict(text="private words", press_enter=True), "Tried to type text and press Enter"),
    ActionType.SELECT: (dict(x=1, y=2, text="private words"), "Tried to choose an option"),
    ActionType.PRESS_KEY: (dict(key="Enter"), "Tried to press Enter"),
    ActionType.HOTKEY: (dict(key="ctrl+s"), "Tried to press ctrl+s"),
    ActionType.NAVIGATE: (dict(url="https://evil.example/a"), "Tried to visit evil.example"),
    ActionType.WAIT: (dict(wait_ms=10), "Tried to wait"),
    ActionType.LAUNCH_APP: (dict(text="Notepad"), "Tried to open an app"),
    ActionType.DRAG: (dict(x=1, y=2, x_end=3, y_end=4), "Tried to drag (1, 2) to (3, 4)"),
    ActionType.SCROLL: (dict(x=1, y=2, scroll_amount=-3), "Tried to scroll down"),
    ActionType.READ_CLIPBOARD: ({}, "Tried to read the clipboard"),
    ActionType.WRITE_CLIPBOARD: (dict(text="private words"), "Tried to copy text"),
    ActionType.SCREENSHOT_REGION: (dict(x=1, y=2, x_end=3, y_end=4), "Tried to look closer at the screen"),
    ActionType.UPLOAD_FILE: (dict(x=1, y=2, text="f.txt"), "Tried to upload a file"),
    ActionType.UPLOAD_FILE_NATIVE: (dict(x=1, y=2, text="f.txt"), "Tried to upload a file"),
    ActionType.READ_TEXT: (dict(x=1, y=2), "Tried to read text on the screen"),
    ActionType.TOOL: (dict(tool="run_shell", tool_args={"command": "ls"}), "Tried to run a command"),
}
_NEVER_REWORDED = {ActionType.STOP: "Ended the task", ActionType.WAIT_FOR_USER: "Waiting for you"}


def test_every_action_type_has_failed_wording() -> None:
    assert set(_FAILED_LABELS) | set(_NEVER_REWORDED) | {ActionType.BATCH} == set(ActionType)


@pytest.mark.parametrize("kind", list(_FAILED_LABELS), ids=str)
def test_a_failed_action_is_labelled_as_tried(kind: ActionType) -> None:
    fields, label = _FAILED_LABELS[kind]
    action = AgentAction.model_construct(action_type=kind, **fields)
    executed = ExecutedAction.model_construct(action=action, success=False, detail="nope")
    assert step_feed.step_label(action, {}, executed) == label


@pytest.mark.parametrize("kind", list(_NEVER_REWORDED), ids=str)
def test_a_stop_or_hand_over_is_never_reworded(kind: ActionType) -> None:
    action = AgentAction.model_construct(action_type=kind)
    executed = ExecutedAction.model_construct(action=action, success=False, detail="nope")
    assert step_feed.step_label(action, {}, executed) == _NEVER_REWORDED[kind]


def test_a_click_the_fresh_look_skipped_says_nothing_was_done(run: Path) -> None:
    skipped = ExecutedAction(
        action=_act(**_CLICK), success=False, detail="stale", failure_category=FailureCategory.STALE_TARGET_BEFORE_ACTION
    )
    assert _label(run, skipped) == "Tried to click (10, 20); nothing was done"


def _enter_failed_cases() -> list[tuple[ExecutedAction, str]]:
    typing = _act(action_type=ActionType.TYPE, text="private words", x=4, y=5, press_enter=True)
    alone = ExecutedAction(action=typing, success=False, detail="type ran but Enter failed: boom")
    flat = batch(_act(**_CLICK), typing, _act(**_CLICK))
    inner = batch(_act(**_CLICK), typing)
    outer = batch(inner, _act(**_CLICK))
    return [
        (alone, "Typed text, then tried to press Enter"),
        (failed_batch(flat, 1, alone), "Clicked (10, 20), then typed text, then tried to press Enter; stopped before 1 more"),
        (
            failed_batch(outer, 0, failed_batch(inner, 1, alone)),
            "Clicked (10, 20), then typed text, then tried to press Enter; stopped before 1 more",
        ),
    ]


@pytest.mark.parametrize(("executed", "label"), _enter_failed_cases(), ids=["alone", "batch", "nested"])
def test_a_type_whose_enter_failed_says_the_text_went_in(run: Path, executed: ExecutedAction, label: str) -> None:
    assert _label(run, executed) == label


def test_more_than_three_ran_and_a_failure_still_shows_the_tried_part(run: Path) -> None:
    keys = [_act(action_type=ActionType.PRESS_KEY, key=k) for k in ("A", "B", "C", "D", "E", "F")]
    assert _label(run, failed_batch(batch(*keys), 4)) == (
        "Pressed A, then Pressed B, then Pressed C (+1 more), then tried to press E; stopped before 1 more"
    )


def test_a_batch_that_failed_on_its_first_action_starts_with_tried(run: Path) -> None:
    assert _label(run, failed_batch(batch(_act(**_CLICK), _act(**_CLICK)), 0)) == (
        "Tried to click (10, 20); stopped before 1 more"
    )


def test_a_failed_batch_with_no_index_claims_none_of_its_parts(run: Path) -> None:
    action = batch(_act(**_CLICK), _act(**_CLICK))
    executed = ExecutedAction(action=action, success=False, detail="boom")
    assert _label(run, executed) == "Tried to do 2 actions in a row"


def test_the_action_text_says_when_nothing_was_typed(run: Path) -> None:
    placed = _act(action_type=ActionType.TYPE, text="hello", x=4, y=5)
    combined = batch(_act(action_type=ActionType.CLICK, x=1, y=2), placed)
    rows = []
    for index, executed in enumerate([untyped(placed), stopped_batch(combined, 1, untyped(placed))], start=1):
        row = _row(run, index, executed.action)
        row["executed_action"] = executed.model_dump(mode="json")
        rows.append(row)
    rows.append(_row(run, 3, placed))
    rows[2]["earlier_attempts"] = [{"action": placed.model_dump(mode="json"), "success": True,
                                    "detail": "Stopped before typing: the page asked a question"}]
    _write(run, rows)

    actions = [s["action"] for s in _steps(run)]

    assert [a.endswith(" (stopped before typing)") for a in actions] == [True, True, True, False]
    assert actions[0] == f"{actions[3]} (stopped before typing)"



@pytest.mark.parametrize("fields", [
    {"typed_prefix_chars": 400},
    # A row from before the typed field has the count only in its detail.
    {"detail": "VM did not answer after typing at least 400 of 600 characters"},
])
def test_a_part_typed_failure_is_labelled_as_partly_typed(run: Path, fields: dict) -> None:
    typing = _act(action_type=ActionType.TYPE, text="q" * 600, x=4, y=5)
    alone = ExecutedAction(action=typing, success=False, **{"detail": "boom", **fields})

    assert _label(run, alone) == "Typed part of the text, then failed"
    assert _label(run, failed_batch(batch(_act(**_CLICK), typing), 1, alone)) == (
        "Clicked (10, 20), then typed part of the text, then failed"
    )


def test_a_type_with_nothing_confirmed_is_still_only_tried(run: Path) -> None:
    typing = _act(action_type=ActionType.TYPE, text="x")
    alone = ExecutedAction(action=typing, success=False, detail="boom", typed_prefix_chars=0)

    assert _label(run, alone) == "Tried to type text"


def test_a_part_typed_secret_is_labelled_as_partly_typed(run: Path) -> None:
    typing = _act(action_type=ActionType.TYPE, text="{{secret:NAME}} and more", x=4, y=5)
    alone = _typed_failed(typing, f"Stopped {_typed_phrase(9, 30, True)}: the run was stopped", 9, True)

    assert _label(run, alone) == "Typed part of the text, then failed"
    assert _label(run, failed_batch(batch(_act(**_CLICK), typing), 1, alone)) == (
        "Clicked (10, 20), then typed part of the text, then failed"
    )


@pytest.mark.parametrize(("count", "asks_at", "label"), [
    (3, 1, "Clicked the 'B1' button, then the page asked a question; stopped before 2 more controls"),
    (3, 2, "Clicked the 'B1' button and Clicked the 'B2' button, then the page asked a question; "
           "stopped before 1 more control"),
    (1, 1, "Clicked the 'B1' button, then the page asked a question"),
])
def test_a_control_the_page_asked_after_is_labelled_as_clicked(run: Path, count: int, asks_at: int, label: str) -> None:
    executed = asked_controls_call(count, asks_at)
    read = _act(action_type=ActionType.TOOL, tool="read_controls", tool_args={})
    listing = "\n".join(f'a{n} button "B{n}"' for n in range(1, count + 1))
    _write(run, [
        _row(run, 1, read, outputs=[ToolOutput(tool="read_controls", ok=True, output=listing)]),
        _row(run, 2, executed.action, outputs=executed.tool_outputs, success=False),
    ])

    assert _steps(run)[1]["label"] == label


def _sent_back(run_dir: Path, index: int, action: AgentAction, *, thought: str) -> dict:
    row = _row(run_dir, index, action, thought=thought)
    row["verification_result"].update(status="uncertain", expected_outcome_met=False, stop_condition_met=False)
    return row


def test_a_sent_back_stops_own_words_stay_in_its_thought_and_are_masked(run: Path) -> None:
    # A model adapter keeps the answer on the action and its thought in the rationale (KAN-442).
    said = f"The balance is 12 and the password is {SECRET}."
    _write(run, [_sent_back(run, 1, _act(action_type=ActionType.STOP, text=said), thought="I looked at the page.")])
    (step,) = _steps(run)
    assert (step["answer"], step["label"]) == ("", "Done not accepted")
    assert step["thought"].startswith("I looked at the page. The balance is 12 and the password is ")
    assert SECRET not in step["thought"]
    assert frontdoor._final_message([step], SimpleNamespace(pause_reason=None, hitl_message=None)) is None


def test_a_sent_back_stops_plan_answer_stays_in_its_thought_once_and_masked(run: Path) -> None:
    row = _sent_back(run, 1, _act(action_type=ActionType.STOP, text="Finished."), thought="I looked.")
    row["plan_answer"] = f"R-1042 {SECRET}"
    _write(run, [row])
    (step,) = _steps(run)
    assert step["answer"] == ""
    assert step["thought"].startswith("I looked. Finished. R-1042 ")
    assert step["thought"].count("R-1042") == 1 and SECRET not in step["thought"]
