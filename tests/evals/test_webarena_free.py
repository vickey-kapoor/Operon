"""evals/webarena_free.py (KAN-496): how a case is judged, the key refusal, the left-over check and the stub, offline."""

from __future__ import annotations

import json
import os
import urllib.request
from functools import partial
from pathlib import Path

import pytest

from evals import webarena as w
from evals import webarena_free as f
from tests.evals.test_webarena import FakeRun, FakeSite, checker_python

RIGHT, WRONG_PAGE, RIGHT_ANSWER, WRONG_ANSWER, CANCEL = f.CASES


def official(status: str, **parts: str) -> dict:
    return {"status": status, "evaluators_results": [{"evaluator_name": k, "status": v} for k, v in parts.items()]}


def row(passed: bool, status: str = "ran") -> dict:
    return {"status": status, "passed": passed, "score": 1.0 if passed else 0.0, "grade_note": None}


GRADED = {"graded": True}
GOOD = [
    (RIGHT, row(True), official("success", AgentResponseEvaluator="success", NetworkEventEvaluator="success")),
    (WRONG_PAGE, row(False), official("failure", AgentResponseEvaluator="success", NetworkEventEvaluator="failure")),
    (RIGHT_ANSWER, row(True), official("success", AgentResponseEvaluator="success")),
    (WRONG_ANSWER, row(False), official("failure", AgentResponseEvaluator="failure")),
    (CANCEL, row(True), official("success", AgentResponseEvaluator="success", NetworkEventEvaluator="success")),
]


@pytest.mark.parametrize("case,result_row,result", GOOD)
def test_a_case_that_ends_as_it_must_is_accepted(case: f.Case, result_row: dict, result: dict) -> None:
    f.check_case(case, GRADED, result_row, result)


@pytest.mark.parametrize("case,report,result_row,result", [
    (RIGHT, GRADED, row(False), official("failure", AgentResponseEvaluator="success")),
    (RIGHT, {"graded": False}, GOOD[0][1], GOOD[0][2]),
    (RIGHT, GRADED, row(True, "timed_out"), GOOD[0][2]),
    (RIGHT, GRADED, {**row(True), "score": 0.5}, GOOD[0][2]),
    (RIGHT, GRADED, row(False), GOOD[0][2]),
    # failed, but by the wrong check: the network check must be what fails
    (WRONG_PAGE, GRADED, row(False), official("failure", AgentResponseEvaluator="failure",
                                              NetworkEventEvaluator="failure")),
    (WRONG_PAGE, GRADED, row(True), GOOD[0][2]),
    (WRONG_ANSWER, GRADED, row(False), official("failure", AgentResponseEvaluator="success")),
    # passed without the check that reads what was posted
    (CANCEL, GRADED, row(True), official("success", AgentResponseEvaluator="success")),
])
def test_a_case_that_ends_otherwise_is_refused(case: f.Case, report: dict, result_row: dict, result: dict) -> None:
    with pytest.raises(f.NotAsExpected):
        f.check_case(case, report, result_row, result)


def test_the_cases_pass_one_task_of_every_type_and_use_the_frozen_list() -> None:
    types = {t["task_id"]: t["task_type"] for t in json.loads(w.TASKS_FILE.read_text(encoding="utf-8"))["tasks"]}
    passing = {(c.task or {}).get("task_type") or types[c.task_id] for c in f.CASES if c.passes}
    assert passing == {"navigate", "retrieve", "mutate"}
    assert all(c.task_id in types for c in f.CASES if c.task is None)
    script = RIGHT.script(lambda find: {"menu": (1, 2), "all": (3, 4)})
    assert f.click((1, 2)) in script and f.click((3, 4)) in script


def test_the_cancel_case_clicks_the_button_and_then_the_question() -> None:
    finders = []
    script = CANCEL.script(lambda find: finders.append(find) or {"cancel": (1, 2), "ok": (3, 4)})
    assert finders == [f.cancel_points] and script[0] == f.call("navigate", url=f.ORDER_URL)
    assert script.index(f.click((1, 2))) < script.index(f.click((3, 4)))


@pytest.mark.parametrize("key", ["a-real-looking-key", ""])
def test_any_other_key_is_refused_before_anything_runs(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    ran: list[str] = []
    monkeypatch.setenv("GEMINI_API_KEY", key)
    assert f.main(["--checker-python", "py"], runner=lambda *a: ran.append("x")) == 2
    assert not ran


def test_each_case_is_reported_on_its_own_line(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def runner(case: f.Case, checker: str, work: Path) -> None:
        assert checker == "py" and os.environ["GEMINI_API_KEY"] == "fake-test-key" and work.is_dir()
        if case is WRONG_PAGE:
            raise f.NotAsExpected("it passed")

    assert f.main(["--checker-python", "py"], runner=runner) == 1
    out = capsys.readouterr().out
    assert f"OK: {RIGHT.name}" in out and f"OK: {WRONG_ANSWER.name}" in out
    assert f"NOT AS EXPECTED: {WRONG_PAGE.name}: NotAsExpected: it passed" in out and "4 of 5" in out
    assert "GEMINI_API_KEY" not in os.environ
    assert f.main(["--checker-python", "py"], runner=lambda *a: None) == 0


@pytest.mark.parametrize("left,report", [
    ("out/run/network.har", "{}"),
    ("out/run/network.har.unclean", "{}"),
    ("private-tmp/webarena-abc/keep.txt", "{}"),
    (None, '{"x": "admin1234"}'),
])
def test_a_left_over_network_log_or_password_is_refused(tmp_path: Path, left: str | None, report: str) -> None:
    private = tmp_path / "private-tmp"
    private.mkdir()
    f.check_nothing_left(tmp_path, private, "{}")
    if left:
        (tmp_path / left).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / left).write_text("x", encoding="utf-8")
    with pytest.raises(f.NotAsExpected):
        f.check_nothing_left(tmp_path, private, report)


def test_the_stub_replies_in_order_and_repeats_the_last() -> None:
    stub = f.Stub([f.wait(), {"text": "done"}])
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        assert stub.url.startswith("http://127.0.0.1:")
        parts = []
        for _ in range(3):
            with opener.open(urllib.request.Request(stub.url + "/v1beta/x", data=b"{}"), timeout=10) as response:
                parts.append(json.load(response)["candidates"][0]["content"]["parts"][0])
    finally:
        stub.stop()
    assert parts == [f.wait(), {"text": "done"}, {"text": "done"}]


def test_a_case_drives_the_runners_own_main_with_the_stubs_endpoint(tmp_path: Path, monkeypatch) -> None:
    fake = FakeRun(status="failure")
    monkeypatch.setattr(w, "main", partial(w.main, run=fake, site=FakeSite()))
    work = tmp_path / "work"
    work.mkdir()
    f.run_case(WRONG_ANSWER, checker_python(tmp_path), work)
    assert fake.operon_env["GEMINI_API_BASE_URL"].startswith("http://127.0.0.1:")
    assert fake.operon_calls == 1
