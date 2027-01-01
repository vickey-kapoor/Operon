"""evals/osworld_full.py (KAN-524): the full OSWorld list in parts. Fake task VM and Operon, no network."""

from __future__ import annotations

import collections
import json
import subprocess
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from evals import (
    bench_runner,
    dashboard,
    failure_cause,
    osworld,
    osworld_full,
    stopped_cost,
)
from operon.agent.backends.model_adapter.registry import resolve_profile
from operon.api.runtime.services import build_model_backend
from operon.api.runtime_config import history_edit_problem
from operon.clients.anthropic_computer_use import AnthropicComputerUseHttpClient
from operon.core.settings import get_settings
from operon.models.usage import merge_usage
from tests.evals.test_dashboard import _CellConn

DATA = osworld_full.load_list()
TASKS = DATA["tasks"]
SHA = DATA["osworld_commit"]
GIVE_UP = ("failed", "completion_unverified", "model_gave_up")


class _Done:
    def __init__(self, returncode=0, stdout=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, ""


class _Env:
    """OSWorld's DesktopEnv as far as the runner uses it, with its "FAIL" rule for infeasible tasks."""

    vm_ip, server_port = "1.2.3.4", 5000

    def __init__(self):
        self.action_history: list[str] = []
        self.histories: list[list[str]] = []
        self.infeasible = False

    def reset(self, task_config):
        self.action_history.clear()
        self.infeasible = task_config.get("evaluator", {}).get("func") == "infeasible"

    def evaluate(self):
        self.histories.append(list(self.action_history))
        failed = self.action_history[-1:] == ["FAIL"]
        return float(failed if self.infeasible else not failed)


class _Operon:
    """``subprocess.run`` for git, the model id question and ``operon run`` (which saves state.json)."""

    def __init__(self, state=("succeeded", "task_completed", None), head=SHA, timeout=False, started=True):
        self.state, self.head, self.timeout, self.started = state, head, timeout, started
        self.envs: list[dict[str, str]] = []

    def __call__(self, cmd, env=None, **kw):
        if cmd[0] == "git":
            return _Done(stdout=self.head + "\n")
        if "-c" in cmd:
            return _Done(stdout="gemini-3.6-flash\n")
        self.envs.append(env)
        if not self.started:
            return _Done(returncode=1)
        run_id = f"{len(self.envs):08x}"
        run_dir = Path(env["OPERON_RUNS_ROOT"]) / run_id
        run_dir.mkdir(parents=True)
        status, stop_reason, cause, *detail = self.state
        (run_dir / "state.json").write_text(
            json.dumps({"status": status, "stop_reason": stop_reason, "failure_cause": cause,
                        "failure_detail": detail[0] if detail else None}), encoding="utf-8")
        if self.timeout:
            raise subprocess.TimeoutExpired(cmd, 1, output=f"Run {run_id} started")
        return _Done(stdout=f"Run {run_id} started")


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(bench_runner, "checkout_commit", lambda *a: "a" * 40)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for task in TASKS:
        path = tmp_path / "osw" / "evaluation_examples" / "examples" / task["domain"] / f"{task['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        func = "infeasible" if task["group"] == "infeasible" else "exact_match"
        path.write_text(json.dumps({"evaluator": {"func": func}}), encoding="utf-8")
    return tmp_path / "osw"


def _run(repo: Path, out: Path, *extra: str, operon: _Operon | None = None, env: _Env | None = None) -> int:
    env = env or _Env()
    return osworld_full.main(["run", "--osworld-repo", str(repo), "--out", str(out), *extra],
                             env_factory=lambda _: env, run=operon or _Operon())


def _report(out: Path) -> dict:
    (path,) = out.glob("osworld-*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _refused(capsys, call, *words: str) -> None:
    with pytest.raises(SystemExit) as exit_:
        call()
    assert exit_.value.code == 2
    said = capsys.readouterr().err
    assert all(word in said for word in words), said


def test_the_list_holds_the_360_tasks_in_their_groups() -> None:
    assert len(TASKS) == 360 == len({t["id"] for t in TASKS})
    assert collections.Counter(t["group"] for t in TASKS) == {
        "ordinary": 270, "proxy": 49, "infeasible": 26, "thunderbird": 15}
    assert len(SHA) == 40 and all(t["instruction"] and t["domain"] for t in TASKS)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8, 12, 24])
def test_parts_cover_every_task_once_and_each_is_a_fair_sample(n: int) -> None:
    parts = [TASKS[k - 1::n] for k in range(1, n + 1)]
    assert sorted(t["id"] for p in parts for t in p) == sorted(t["id"] for t in TASKS)
    for key in ("group", "domain"):
        for value, total in collections.Counter(t[key] for t in TASKS).items():
            # One task per stratum at most; a group or domain spans several strata.
            assert all(abs(sum(t[key] == value for t in p) - total / n) < 2.5 for p in parts), (key, value)


def test_make_list_groups_each_task_and_is_stable(tmp_path: Path) -> None:
    examples = tmp_path / "evaluation_examples"
    listed = {"chrome": ["c1", "c2", "c3"], "thunderbird": ["t1"]}
    configs = {"c1": {"proxy": True}, "c2": {"evaluator": {"func": "infeasible"}}, "c3": {}, "t1": {}}
    for domain, ids in listed.items():
        (examples / "examples" / domain).mkdir(parents=True)
        for task_id in ids:
            config = {"instruction": f"do {task_id}", "evaluator": {"func": "x"}, **configs[task_id]}
            (examples / "examples" / domain / f"{task_id}.json").write_text(json.dumps(config), encoding="utf-8")
    (examples / "test_nogdrive.json").write_text(json.dumps(listed), encoding="utf-8")
    made = osworld_full.make_list(tmp_path, _Operon())
    assert made == osworld_full.make_list(tmp_path, _Operon()) and made["osworld_commit"] == SHA
    assert {t["id"]: t["group"] for t in made["tasks"]} == {
        "c1": "proxy", "c2": "infeasible", "c3": "ordinary", "t1": "thunderbird"}
    both = {"instruction": "x", "proxy": True, "evaluator": {"func": "infeasible"}}
    (examples / "examples" / "chrome" / "c1.json").write_text(json.dumps(both), encoding="utf-8")
    with pytest.raises(osworld_full.Refused, match="more than one group"):
        osworld_full.make_list(tmp_path, _Operon())


def test_another_osworld_commit_is_refused_before_any_vm(repo, tmp_path, capsys) -> None:
    operon = _Operon(head="b" * 40)
    _refused(capsys, lambda: _run(repo, tmp_path / "out", operon=operon), "b" * 40, SHA, "Nothing ran")
    assert not operon.envs and not (tmp_path / "out").exists()


def test_a_missing_task_file_is_refused(repo, tmp_path, capsys) -> None:
    (repo / "evaluation_examples" / "examples" / TASKS[0]["domain"] / f"{TASKS[0]['id']}.json").unlink()
    _refused(capsys, lambda: _run(repo, tmp_path / "out"), "missing", TASKS[0]["id"])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("cap", ["0", "-1", "nan", "inf"])
def test_a_full_run_always_has_a_cost_cap(repo, tmp_path, capsys, cap: str) -> None:
    _refused(capsys, lambda: _run(repo, tmp_path / "out", "--max-cost-usd", cap), "--max-cost-usd")


def _one(task_group: str) -> str:
    return next(t["id"] for t in TASKS if t["group"] == task_group)


def test_a_give_up_tells_osworld_fail_and_the_line_is_on(repo, tmp_path) -> None:
    env, operon = _Env(), _Operon(GIVE_UP)
    _run(repo, tmp_path / "out", "--only", _one("infeasible"), env=env, operon=operon)
    report = _report(tmp_path / "out")
    row = report["results"][0]
    assert env.histories == [["FAIL"]] and row["gave_up"] and row["passed"] and row["group"] == "infeasible"
    assert operon.envs[0]["OPERON_GIVE_UP_LINE"] == "on"
    assert report["benchmark"] == "osworld-verified-full" and report["max_steps"] == 50
    assert report["summary"]["by_group"] == {"infeasible": "1/1"} and report["suite_size"] == 360


@pytest.mark.parametrize("state, timeout", [
    (("succeeded", "task_completed", None), False),
    (("failed", "max_step_limit_reached", "max_steps"), False),
    (("failed", "model_only_talked", "model_only_talked"), False),
    (("failed", "completion_unverified", "run_crashed"), False),
    (("cancelled", None, None), False),
    (("waiting_for_user", "waiting_for_user", None), False),
    (GIVE_UP, True),
])
def test_nothing_but_the_models_own_give_up_says_fail(repo, tmp_path, state, timeout) -> None:
    env = _Env()
    _run(repo, tmp_path / "out", "--only", _one("infeasible"), env=env, operon=_Operon(state, timeout=timeout))
    assert env.histories == [[]] and not _report(tmp_path / "out")["results"][0]["gave_up"]


def test_a_task_operon_never_started_has_no_score(repo, tmp_path) -> None:
    _run(repo, tmp_path / "out", "--only", _one("ordinary"), operon=_Operon(started=False))
    row = _report(tmp_path / "out")["results"][0]
    assert (row["status"], row["passed"], row["score"]) == ("error", False, 0.0)


class _SpendingOperon(_Operon):
    """Each ``operon run`` also saves one model call of $0.25."""

    def __call__(self, cmd, env=None, **kw):
        done = super().__call__(cmd, env=env, **kw)
        if env and "Run " in done.stdout:
            step = Path(env["OPERON_RUNS_ROOT"]) / done.stdout.split()[1] / "step_1"
            step.mkdir()
            (step / "computer_use_usage.json").write_text(json.dumps(
                {"model": "gemini-3.6-flash", "input_tokens": 100, "output_tokens": 10, "estimated_cost_usd": 0.25}),
                encoding="utf-8")
        return done


def test_the_import_counts_each_parts_own_calls_once(repo, tmp_path) -> None:
    """KAN-521: a resumed part saves, and the dashboard sums, only what its own run paid for."""
    operon = _SpendingOperon()
    _run(repo, tmp_path / "a", "--part", "1/90", "--limit", "1", operon=operon)
    (first,) = (tmp_path / "a").glob("osworld-*.json")
    _run(repo, tmp_path / "b", "--part", "1/90", "--resume", str(first), operon=operon)

    for out, tasks in (("a", 1), ("b", 3)):
        raw = _report(tmp_path / out)
        assert raw["prices"]["gemini-3.6-flash"]["input"] > 0
        report = dashboard.prepare(raw, {})
        summary = report["summary"]
        assert (summary["tasks"], summary["cost_usd"], summary["calls"]) == (tasks, 0.25 * tasks, tasks)
        assert (summary["input_tokens"], summary["output_tokens"]) == (100 * tasks, 10 * tasks)
        assert summary["by_model"]["gemini-3.6-flash"]["cost_usd"] == 0.25 * tasks
        assert summary["by_kind"]["acting"]["requests"] == tasks and summary["prices"]
        _, rows = dashboard.to_rows(report)
        assert [r["input_tokens"] for r in rows] == [100] * tasks and all("usage" not in r["result"] for r in rows)


def test_the_25_task_runner_is_unchanged(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OPERON_GIVE_UP_LINE", raising=False)
    monkeypatch.setattr(osworld, "task_config", lambda repo, task: {})
    env, operon = _Env(), _Operon(GIVE_UP)
    assert osworld.main(["--osworld-repo", str(tmp_path), "--limit", "1", "--out", str(tmp_path / "out")],
                        env_factory=lambda _: env, run=operon) == 0
    report = _report(tmp_path / "out")
    assert env.histories == [[]] and operon.envs[0]["OPERON_GIVE_UP_LINE"] == "off"
    assert report["benchmark"] == "osworld-verified-subset"
    assert not {"part", "osworld_commit", "time_stop"} & set(report) and "by_group" not in report["summary"]


def _write(tmp_path: Path, name: str, rows: list[tuple[int, str]], **changes) -> Path:
    """A report over TASKS[i] with the given statuses, from a run with this identity."""
    results = [{"id": TASKS[i]["id"], "domain": TASKS[i]["domain"], "status": status, "passed": status == "passed",
                "score": float(status == "passed"), "run_id": f"{name}{i}", "cost_usd": 0.5} for i, status in rows]
    report = {"benchmark": "osworld-verified-full", "model": "", "model_id": "gemini-3.6-flash", "done_check": False,
              "max_steps": 50, "task_timeout": 1500.0, "task_list_sha256": osworld_full.list_hash(TASKS),
              "osworld_commit": SHA, "password_line": True, "git_sha": "a" * 40, "results": results, "summary": {},
              **changes}
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_resume_skips_only_scored_tasks(repo, tmp_path, capsys) -> None:
    # Part 1 of 90 is TASKS[0], [90], [180], [270].
    done = _write(tmp_path, "a", [(0, "passed"), (90, "failed"), (180, "error")], git_sha="c" * 40)
    more = _write(tmp_path, "b", [(270, "timed_out")])
    env = _Env()
    _run(repo, tmp_path / "out", "--part", "1/90", "--resume", str(done), "--resume", str(more), env=env)
    report = _report(tmp_path / "out")
    assert [r["id"] for r in report["results"]] == [TASKS[180]["id"]]
    assert report["part"] == "1/90" and report["tasks_planned"] == 1
    assert "c" * 40 in capsys.readouterr().out


def _listed(capsys, *extra: str) -> list[str]:
    assert osworld_full.main(["run", "--list", "--part", "1/90", *extra]) == 0
    return [line.split()[1] for line in capsys.readouterr().out.splitlines()]


def test_the_free_list_leaves_out_scored_tasks(tmp_path, capsys) -> None:
    # Without --gemini-model, model_id is not compared: without an installed Operon it cannot be known.
    done = _write(tmp_path, "a", [(0, "passed"), (90, "failed"), (180, "error")], model_id="gemini-3.8-flash")
    assert _listed(capsys, "--resume", str(done)) == [TASKS[180]["id"], TASKS[270]["id"]]
    assert osworld_full.main(["run", "--job-minutes", "--part", "1/90", "--resume", str(done)]) == 0
    assert capsys.readouterr().out.strip() == str(bench_runner.job_minutes(2))
    rest = _write(tmp_path, "b", [(180, "passed"), (270, "passed")])
    assert _listed(capsys, "--resume", str(done), "--resume", str(rest)) == []


@pytest.mark.parametrize("key, value", [
    ("benchmark", "osworld-verified-subset"), ("model", "gpt-6.2-sol"), ("done_check", True), ("max_steps", 100),
    ("task_timeout", 60.0), ("task_list_sha256", "0" * 64), ("osworld_commit", "d" * 40), ("exact_task", True),
])
@pytest.mark.parametrize("free", ["--list", "--job-minutes"])
def test_the_free_list_refuses_another_kind_of_run(tmp_path, capsys, free: str, key: str, value) -> None:
    other = _write(tmp_path, "a", [(0, "passed")], **{key: value})
    _refused(capsys, lambda: osworld_full.main(["run", free, "--resume", str(other)]), key, "Nothing ran")


@pytest.mark.parametrize("key, value", [
    ("benchmark", "osworld-verified-subset"), ("model", "gpt-6.2-sol"), ("model_id", "gemini-3.8-flash"),
    ("done_check", True), ("max_steps", 100), ("task_timeout", 60.0), ("task_list_sha256", "0" * 64),
    ("osworld_commit", "d" * 40), ("exact_task", True),
])
def test_resume_refuses_another_kind_of_run(repo, tmp_path, capsys, key: str, value) -> None:
    other = _write(tmp_path, "a", [(0, "passed")], **{key: value})
    operon = _Operon()
    _refused(capsys, lambda: _run(repo, tmp_path / "out", "--resume", str(other), operon=operon), key, "Nothing ran")
    assert not operon.envs


INFRA = list(failure_cause.NOT_THE_MODELS)
# A cause the loop saves for a dead browser too, told apart by the saved detail.
BROWSER = ("perception_failed", "TargetClosedError: page closed")
OWN = ("perception_failed", "ValueError: the reply held no action")
REAL = ["model_gave_up", "max_steps", "model_only_talked", "model_blocked", "perception_failed", "needs_user",
        "timeout", "wrong_result", "other", None]


def _cause_rows(tmp_path: Path, name: str, rows: list[tuple]) -> Path:
    """``_write`` with a failure_cause, and optionally an error, on each row."""
    path = _write(tmp_path, name, [(i, status) for i, status, *_ in rows])
    report = json.loads(path.read_text(encoding="utf-8"))
    for row, (_, _, cause, *error) in zip(report["results"], rows):
        row.update(failure_cause=cause, error=error[0] if error else None)
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


@pytest.mark.parametrize("cause", INFRA)
def test_a_zero_from_an_infrastructure_cause_is_run_again(repo, tmp_path, cause: str) -> None:
    done = _cause_rows(tmp_path, "a", [(0, "failed", cause), (90, "passed", cause), (180, "failed", "max_steps")])
    _run(repo, tmp_path / "out", "--part", "1/90", "--resume", str(done))
    assert [r["id"] for r in _report(tmp_path / "out")["results"]] == [TASKS[0]["id"], TASKS[270]["id"]]


def test_list_resume_and_merge_agree_on_a_browser_error_and_the_models_own_failure(repo, tmp_path, capsys) -> None:
    done = _cause_rows(tmp_path, "a", [(0, "failed", *BROWSER), (90, "failed", *OWN), (180, "error", "bench_error")])
    left = [TASKS[0]["id"], TASKS[180]["id"], TASKS[270]["id"]]
    assert _listed(capsys, "--resume", str(done)) == left
    _run(repo, tmp_path / "out", "--part", "1/90", "--resume", str(done))
    assert [r["id"] for r in _report(tmp_path / "out")["results"]] == left
    again = _cause_rows(tmp_path, "b", [(0, "passed", None), (90, "passed", None)])
    _refused(capsys, lambda: osworld_full.main(["merge", str(done), str(again)]), "2 scores", TASKS[90]["id"])
    first = _cause_rows(tmp_path, "c", [(0, "passed", None)])
    assert osworld_full.main(["merge", str(done), str(first)]) == 0
    assert "PARTIAL: 2 of 360" in capsys.readouterr().out


@pytest.mark.parametrize("detail, judged", [(BROWSER, "run_crashed"), (OWN, "perception_failed")])
def test_each_row_keeps_the_cause_to_judge_it_by_without_its_error(repo, tmp_path, detail, judged: str) -> None:
    state = ("failed", "pre_step_perception_failed", *detail)
    _run(repo, tmp_path / "out", "--only", _one("infeasible"), operon=_Operon(state))
    row = _report(tmp_path / "out")["results"][0]
    assert (row["failure_cause"], row["judged_cause"]) == ("perception_failed", judged)
    slim = {key: row[key] for key in ("status", "passed", "score")} | {"failure_cause": row["judged_cause"]}
    slim.update(status="failed", passed=False, score=0.0)
    assert osworld_full.is_score(slim) is (judged == "perception_failed")


@pytest.mark.parametrize("flag", [["--running-plan", "on"], ["--planner", "claude-opus"]])
@pytest.mark.parametrize("free", [[], ["--list"]])
def test_the_plan_switches_are_refused(repo, tmp_path, capsys, flag: list[str], free: list[str]) -> None:
    operon = _Operon()
    _refused(capsys, lambda: _run(repo, tmp_path / "out", *free, *flag, operon=operon), "unrecognized", flag[0])
    assert not operon.envs and not (tmp_path / "out").exists()


def test_a_run_in_which_every_task_broke_down_fails_and_keeps_its_report(repo, tmp_path, capsys) -> None:
    assert _run(repo, tmp_path / "out", "--limit", "2", operon=_Operon(started=False)) == 1
    assert "::error::" in capsys.readouterr().out
    report = _report(tmp_path / "out")
    assert [r["status"] for r in report["results"]] == ["error", "error"]
    assert dashboard.prepare(report, {})["config"]["flagged"] == failure_cause.no_score_flag()


@pytest.mark.parametrize("cause", REAL)
def test_the_models_own_zero_is_not_run_again(cause: str | None) -> None:
    assert osworld_full.is_score({"status": "failed", "passed": False, "failure_cause": cause})


def test_merge_replaces_an_infrastructure_zero_and_still_counts_its_money(tmp_path, capsys) -> None:
    a = _cause_rows(tmp_path, "a", [(0, "failed", "api_error"), (1, "failed", "environment_error")])
    b = _cause_rows(tmp_path, "b", [(0, "failed", "model_gave_up")])
    out = tmp_path / "merged.json"
    assert osworld_full.main(["merge", str(a), str(b), "--out", str(out)]) == 0
    assert "PARTIAL: 1 of 360" in capsys.readouterr().out
    merged = json.loads(out.read_text(encoding="utf-8"))
    assert merged["totals"]["scored"] == 1 and merged["totals"]["cost_usd"] == 1.5
    assert {r["id"]: r["failure_cause"] for r in merged["rows"]} == {
        TASKS[0]["id"]: "model_gave_up", TASKS[1]["id"]: "environment_error"}


@pytest.mark.parametrize("zeros", [1, 2])
def test_the_dashboard_counts_only_real_scores(repo, tmp_path, zeros: int) -> None:
    report = _part_report(repo, tmp_path)
    for row in report["results"][:zeros]:
        row.update(status="failed", passed=False, score=0.0, failure_cause="api_error")
    flagged = dashboard.prepare(report, {})["config"]["flagged"]
    # With both rows broken down the run has no score at all (KAN-515).
    assert flagged == ("part 2 of 4: 1 of 360 tasks" if zeros == 1 else failure_cause.no_score_flag())


def test_max_minutes_starts_no_task_it_cannot_finish(repo, tmp_path, monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(osworld_full.time, "monotonic", lambda: clock[0])

    class Slow(_Env):
        def evaluate(self):
            clock[0] += 1200.0
            return super().evaluate()

    # A task may take 25 + 10 minutes: at 0 and 20 minutes one still fits in 60, at 40 it does not.
    _run(repo, tmp_path / "out", "--max-minutes", "60", "--limit", "5", env=Slow())
    report = _report(tmp_path / "out")
    assert len(report["results"]) == 2 and report["tasks_planned"] == 5 and report["time_stop"]["max_minutes"] == 60


def test_max_minutes_under_one_task_is_refused(repo, tmp_path, capsys) -> None:
    _refused(capsys, lambda: _run(repo, tmp_path / "out", "--max-minutes", "20"), "--max-minutes")


def test_merge_counts_a_task_once_and_all_the_money(tmp_path, capsys) -> None:
    a = _write(tmp_path, "a", [(0, "passed"), (1, "error"), (2, "error")])
    b = _write(tmp_path, "b", [(1, "failed")], git_sha="c" * 40)
    out = tmp_path / "merged.json"
    assert osworld_full.main(["merge", str(a), str(b), str(a), "--out", str(out)]) == 0
    said = capsys.readouterr().out
    assert "PARTIAL: 2 of 360: passed 1 / 360" in said and "$2.00" in said and "::warning::" in said
    merged = json.loads(out.read_text(encoding="utf-8"))
    ids = {r["id"]: r["status"] for r in merged["rows"]}
    assert ids == {TASKS[0]["id"]: "passed", TASKS[1]["id"]: "failed", TASKS[2]["id"]: "error"}
    assert not dashboard.is_report(merged)
    assert dashboard.find_reports([out]) == []


def test_merge_carries_the_fresh_look_mode_and_takes_older_parts(tmp_path, capsys) -> None:
    old = _write(tmp_path, "a", [(0, "passed")])
    new = _write(tmp_path, "b", [(1, "passed")])
    report = json.loads(new.read_text(encoding="utf-8"))
    report["fresh_look"] = "watch"
    new.write_text(json.dumps(report), encoding="utf-8")
    for parts, mode in (([old], None), ([new], "watch"), ([old, new], "mixed")):
        assert osworld_full.merge([str(part) for part in parts])["fresh_look"] == mode


def test_kan_513_merge_says_which_costs_are_missing(tmp_path, capsys) -> None:
    a = _write(tmp_path, "a", [(0, "passed"), (1, "passed")])
    report = json.loads(a.read_text(encoding="utf-8"))
    report["results"][0].update(cost_usd=0.0, unpriced_model="new-model")
    a.write_text(json.dumps(report), encoding="utf-8")
    assert osworld_full.main(["merge", str(a)]) == 0
    assert "cost of all runs: $0.50 known, 1 task's cost not recorded" in capsys.readouterr().out


def test_merge_of_every_task_is_a_full_score(tmp_path, capsys) -> None:
    a = _write(tmp_path, "a", [(i, "passed") for i in range(0, 360, 2)])
    b = _write(tmp_path, "b", [(i, "failed") for i in range(1, 360, 2)])
    assert osworld_full.main(["merge", str(a), str(b)]) == 0
    said = capsys.readouterr().out
    assert "Full score: passed 180 / 360" in said and "PARTIAL" not in said


def test_merge_refuses_two_scores_and_mixed_runs(tmp_path, capsys) -> None:
    a = _write(tmp_path, "a", [(0, "passed")])
    b = _write(tmp_path, "b", [(0, "failed")])
    _refused(capsys, lambda: osworld_full.main(["merge", str(a), str(b)]), "2 scores", TASKS[0]["id"])
    c = _write(tmp_path, "c", [(1, "failed")], max_steps=100)
    _refused(capsys, lambda: osworld_full.main(["merge", str(a), str(c)]), "max_steps")


def test_a_report_from_before_the_exact_task_line_counts_as_off(repo, tmp_path, capsys) -> None:
    old = _write(tmp_path, "a", [(0, "passed")])  # no exact_task field
    assert "exact_task" not in json.loads(old.read_text(encoding="utf-8"))
    _run(repo, tmp_path / "off", "--part", "1/90", "--resume", str(old))
    off = _report(tmp_path / "off")
    assert off["exact_task"] is False and off["label"].endswith("OSWorld full")
    operon = _Operon()
    _refused(capsys, lambda: _run(repo, tmp_path / "no", "--part", "1/90", "--exact-task", "on", "--resume", str(old),
                                  operon=operon), "exact_task is False, not True", "Nothing ran")
    assert not operon.envs
    operon = _Operon()
    _run(repo, tmp_path / "on", "--part", "1/90", "--limit", "1", "--exact-task", "on", operon=operon)
    on = _report(tmp_path / "on")
    assert on["exact_task"] is True and on["label"].endswith("OSWorld full · exact task")
    assert [env["OPERON_EXACT_TASK"] for env in operon.envs] == ["on"]
    (new_off,) = (tmp_path / "off").glob("osworld-*.json")
    (new_on,) = (tmp_path / "on").glob("osworld-*.json")
    assert osworld_full.merge([str(old), str(new_off)])["exact_task"] is False
    for pair in ([old, new_on], [new_on, old]):
        with pytest.raises(osworld_full.Refused, match="exact_task"):
            osworld_full.merge([str(path) for path in pair])
    capsys.readouterr()
    assert _split(capsys, 2, "5", "--exact-task", "off", "--resume", str(old))
    _refused(capsys, lambda: _split(capsys, 2, "5", "--exact-task", "on", "--resume", str(old)), "exact_task")


def test_kan_540_a_report_from_before_the_password_line_is_not_joined_with_a_new_one(repo, tmp_path,
                                                                                     capsys) -> None:
    old = _write(tmp_path, "a", [(0, "passed")])
    older = _write(tmp_path, "b", [(1, "passed")])
    for path in (old, older):
        report = json.loads(path.read_text(encoding="utf-8"))
        del report["password_line"]
        path.write_text(json.dumps(report), encoding="utf-8")
    operon = _Operon()
    _refused(capsys, lambda: _run(repo, tmp_path / "out", "--resume", str(old), operon=operon), "password_line")
    _refused(capsys, lambda: osworld_full.main(["run", "--list", "--resume", str(old)]), "password_line")
    assert not operon.envs
    new = _write(tmp_path, "c", [(2, "passed")])
    for pair in ([old, new], [new, old]):
        _refused(capsys, lambda: osworld_full.main(["merge", *map(str, pair)]), "password_line")
    assert osworld_full.merge([str(old), str(older)])["password_line"] is None
    assert osworld_full.merge([str(new)])["password_line"] is True
    _run(repo, tmp_path / "run", "--limit", "1")
    assert _report(tmp_path / "run")["password_line"] is True


def _part_report(repo: Path, tmp_path: Path) -> dict:
    _run(repo, tmp_path / "out", "--part", "2/4", "--limit", "2")
    return _report(tmp_path / "out")


def test_the_dashboard_keeps_a_part_apart_and_out_of_trends(repo, tmp_path) -> None:
    report = _part_report(repo, tmp_path)
    run = dashboard.prepare(report, {})
    assert (run["mode"], run["suite"]) == ("osworldfull", "osworldfull")
    assert run["config"]["flagged"] == "part 2 of 4: 2 of 360 tasks"
    assert run["config"]["git_sha"] == "a" * 40 and "-2of4-" in dashboard.run_key(run)
    other = dashboard.prepare({**report, "part": "3/4"}, {})
    assert dashboard.run_key(other) != dashboard.run_key(run)


@pytest.mark.parametrize("folder, kept", [
    ("osworld-report-full", True), ("osworld-report", False), ("osworld-report-v2", False),
    ("bench-x", False), ("mind2web-report", False), ("webarena-report", False), ("webgames-report", False),
    ("vpi-bench-report", False),
])
def test_a_full_report_is_imported_only_from_its_own_artifact(repo, tmp_path, monkeypatch, folder: str,
                                                              kept: bool) -> None:
    report = _part_report(repo, tmp_path)
    root = tmp_path / "artifacts"
    (root / folder / ".var" / "bench").mkdir(parents=True)
    (root / folder / ".var" / "bench" / "osworld-20261225T000000.json").write_text(json.dumps(report), encoding="utf-8")
    written: list[dict] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "fill_changes", lambda conn: 0)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, run: written.append(run) or "key")
    dashboard.import_reports([root], _Conn(), {})
    assert [run["mode"] for run in written] == (["osworldfull"] if kept else [])


def test_the_full_lists_artifact_gives_no_other_report(tmp_path) -> None:
    path = tmp_path / "osworld-report-full" / "osworld-1.json"
    assert dashboard.from_another_benchmarks_artifact(path, [tmp_path], "osworld")
    assert not dashboard.from_another_benchmarks_artifact(path, [tmp_path], "osworldfull")


class _Conn:
    def execute(self, *args):
        return self

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


@pytest.mark.parametrize("broke, flagged", [(17, False), (18, True)])
def test_a_full_run_is_flagged_for_a_drop_of_five_points(repo, tmp_path, broke: int, flagged: bool) -> None:
    part = _part_report(repo, tmp_path)
    rows = [{**part["results"][0], "id": task["id"], "domain": task["domain"], "status": "passed" if i >= broke else "failed",
             "passed": i >= broke} for i, task in enumerate(TASKS)]
    summary = {**part["summary"], "tasks": len(rows)}
    report = dashboard.prepare({**part, "part": None, "summary": summary, "results": rows}, {})
    assert "flagged" not in report["config"]
    previous = ("old-key", {"success": len(TASKS), "tasks": len(TASKS)}, "https://gh/run/1", datetime(2026, 12, 1, tzinfo=timezone.utc))
    dashboard.add_change(_CellConn(previous, {"old-key": [(f"{task['domain']}/{task['id']}", "success") for task in TASKS]}), report)
    assert len(report["summary"]["change"]["broke"]) == broke
    assert ("drop" in report["summary"]) is flagged


def _as_main_wrote(tmp_path: Path) -> Path:
    """A part report in the shape main d96e020c writes (KAN-524): no ``usage``, ``prices`` or ``cut_off``. The keys and
    values were taken from a run of that commit with these fakes; the money is made up."""
    def row(i: int, status: str, cause: str | None) -> dict:
        passed = status == "passed"
        return {"domain": TASKS[i]["domain"], "id": TASKS[i]["id"], "score": float(passed), "passed": passed,
                "run_id": f"{i:08x}", "cost_usd": 0.25, "seconds": 0, "note": "operon exit 0", "log": "x.log",
                "status": status, "stop_reason": None, "run_status": "succeeded" if passed else "failed",
                "error": None, "failure_cause": cause, "steps_without_usage": 0, "unreadable_usage_files": 0,
                "done_checks": {}, "loop_flag": None, "gave_up": False, "group": TASKS[i]["group"],
                "judged_cause": cause}

    report = {"benchmark": "osworld-verified-full", "harness": "thin", "auto_confirm": True,
              "started_at": "20261201T101500Z", "git_sha": "b" * 40, "version": "0.2.0", "model": "",
              "model_id": "gemini-3.6-flash", "done_check": False, "label": "Gemini · OSWorld full",
              "summary": {"tasks": 2, "passed": 1, "errors": 0, "timed_out": 0, "by_cause": {"api_error": 1},
                          "success_rate": 0.5, "mean_seconds": 0.0, "cost_usd": 0.5, "steps_without_usage": 0,
                          "unreadable_usage_files": 0, "by_domain": {}, "by_group": {}},
              "results": [row(0, "passed", None), row(90, "failed", "api_error")], "tasks_planned": 2,
              "suite_size": 360, "complete": True, "budget_stop": None, "max_steps": 50, "task_timeout": 1500.0,
              "task_list_sha256": "e6263178958a38a003170add657f992af033a602417b7949baa036043f9f4af2",
              "osworld_commit": "61d031b59b60e8fa350181fbcb522d116552a789", "part": "1/90", "time_stop": None,
              "password_line": True}  # added after main wrote this shape: a report without it is refused (KAN-540)
    path = tmp_path / "from-main.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_a_part_report_written_before_the_cost_record_still_resumes_merges_and_imports(repo, tmp_path,
                                                                                       capsys) -> None:
    old = _as_main_wrote(tmp_path)
    slim = tmp_path / "slim.json"  # what the workflow's jq passes on
    report = json.loads(old.read_text(encoding="utf-8"))
    del report["summary"]
    report["results"] = [{k: r[k] for k in ("id", "status", "passed", "score")}
                         | {"failure_cause": r["judged_cause"]} for r in report["results"]]
    slim.write_text(json.dumps(report), encoding="utf-8")
    left = [TASKS[i]["id"] for i in (90, 180, 270)]
    assert _listed(capsys, "--resume", str(slim), "--gemini-model", "gemini-3.6-flash") == left
    _run(repo, tmp_path / "out", "--part", "1/90", "--resume", str(old))
    assert [r["id"] for r in _report(tmp_path / "out")["results"]] == left
    (new,) = (tmp_path / "out").glob("osworld-*.json")
    out = tmp_path / "merged.json"
    assert osworld_full.main(["merge", str(old), str(new), "--out", str(out)]) == 0
    totals = json.loads(out.read_text(encoding="utf-8"))["totals"]
    assert (totals["scored"], totals["passed"]) == (4, 4)
    run = dashboard.prepare(json.loads(old.read_text(encoding="utf-8")), {})
    assert run["summary"]["cost_usd"] == 0.5 and run["summary"]["tasks"] == 2
    assert len(dashboard.to_rows(run)[1]) == 2


# KAN-579: the list split across several machines.
def _split(capsys, machines: int, cap: str, *extra: str) -> list[dict]:
    assert osworld_full.main(["split", "--machines", str(machines), "--max-cost-usd", cap, *extra]) == 0
    return json.loads(capsys.readouterr().out)["include"]


def _run_parts(repo: Path, tmp_path: Path, parts: list[dict], *extra: str) -> list[Path]:
    operon, reports = _SpendingOperon(), []
    for part in parts:
        out = tmp_path / f"part{part['k']}"
        _run(repo, out, "--part", part["part"], "--limit", str(part["limit"]), "--max-cost-usd", part["max_cost_usd"],
             *extra, operon=operon)
        reports += out.glob("osworld-*.json")
    return reports


def _joined(tmp_path: Path, name: str, reports: list[Path]) -> dict:
    out = tmp_path / f"{name}.json"
    assert osworld_full.main(["merge", *map(str, reports), "--out", str(out)]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("machines", [2, 4, 8])
@pytest.mark.parametrize("resumed", [False, True])
def test_a_split_run_gives_the_same_joined_report_as_one_run(repo, tmp_path, capsys, machines: int,
                                                              resumed: bool) -> None:
    extra = []
    if resumed:
        extra = ["--resume", str(_write(tmp_path, "old", [(0, "passed"), (1, "error"), (5, "failed")]))]
    _run(repo, tmp_path / "one", "--limit", "11", "--max-cost-usd", "8", *extra, operon=_SpendingOperon())
    capsys.readouterr()
    parts = _split(capsys, machines, "8", "--limit", "11", *extra)
    assert sum(p["limit"] for p in parts) == 11 and 1 < len(parts) <= machines
    reports = _run_parts(repo, tmp_path, parts, *extra)
    one = _joined(tmp_path, "single", list((tmp_path / "one").glob("osworld-*.json")))
    split = _joined(tmp_path, "split", reports)
    ids = [r["id"] for r in split["rows"]]
    assert len(set(ids)) == len(ids) == 11 and ids == [r["id"] for r in one["rows"]]
    for key in ("totals", "by_domain", "by_group"):
        assert split[key] == one[key], key
    # Parts started in the same second stay apart on the dashboard, and each cost counts once.
    runs = [dashboard.prepare({**json.loads(r.read_text(encoding="utf-8")), "started_at": "20261229T000000Z"}, {})
            for r in reports]
    assert len({dashboard.run_key(run) for run in runs}) == len(parts)
    assert sum(run["summary"]["cost_usd"] for run in runs) == split["totals"]["cost_usd"] == 2.75


@pytest.mark.parametrize("machines", [2, 4, 8])
def test_the_parts_share_one_cost_cap(repo, tmp_path, capsys, machines: int) -> None:
    parts = _split(capsys, machines, "2")
    assert sum(p["limit"] for p in parts) == 360 and sum(float(p["max_cost_usd"]) for p in parts) <= 2
    spent = _joined(tmp_path, "split", _run_parts(repo, tmp_path, parts))["totals"]["cost_usd"]
    assert 0 < spent <= 2 + machines * 0.25  # each part may pass its share by the task in progress


@pytest.mark.parametrize("cap", ["0.29", "0.57", "1.999", "10", "2.01"])
@pytest.mark.parametrize("machines", [1, 2, 4, 8])
def test_the_shares_never_add_up_to_more_than_the_cap(capsys, cap: str, machines: int) -> None:
    parts = _split(capsys, machines, cap, "--limit", "13")
    assert sum(Decimal(p["max_cost_usd"]) for p in parts) <= Decimal(cap)


def test_a_part_with_nothing_left_is_dropped(tmp_path, capsys) -> None:
    # Part 1 of 2 holds the even positions of the list.
    done = _write(tmp_path, "a", [(i, "passed") for i in range(0, 360, 2)])
    assert [p["part"] for p in _split(capsys, 2, "5", "--resume", str(done))] == ["2/2"]


@pytest.mark.parametrize("args, word", [
    (["--machines", "0", "--max-cost-usd", "2"], "--machines"),
    (["--machines", "9", "--max-cost-usd", "2"], "--machines"),
    (["--machines", "2", "--max-cost-usd", "0"], "--max-cost-usd"),
    (["--machines", "2", "--max-cost-usd", "nan"], "--max-cost-usd"),
    (["--machines", "2"], "--max-cost-usd"),
    (["--machines", "2", "--max-cost-usd", "2", "--limit", "-1"], "--limit"),
    (["--machines", "8", "--max-cost-usd", "0.05"], "too low"),
])
def test_split_refuses_what_it_cannot_share_out(capsys, args: list[str], word: str) -> None:
    _refused(capsys, lambda: osworld_full.main(["split", *args]), word)


def test_split_refuses_another_kind_of_run_and_a_finished_list(tmp_path, capsys) -> None:
    other = _write(tmp_path, "a", [(0, "passed")], max_steps=100)
    split = ["split", "--machines", "2", "--max-cost-usd", "2", "--resume"]
    _refused(capsys, lambda: osworld_full.main([*split, str(other)]), "max_steps")
    done = _write(tmp_path, "b", [(i, "passed") for i in range(360)])
    _refused(capsys, lambda: osworld_full.main([*split, str(done)]), "already has a score")


def test_kan_507_each_task_is_given_its_cost_cap(repo, tmp_path, monkeypatch) -> None:
    caps: list[float] = []
    monkeypatch.setattr(bench_runner, "task_runner", lambda run, root, cap, hit: caps.append(cap) or run)
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: None)
    _run(repo, tmp_path / "out", "--limit", "1", "--max-task-cost-usd", "0.5")
    assert caps == [0.5]


# KAN-698: a chosen list of tasks.
CHOSEN_24 = ("6f81754e 358aa0a7 bb83cab4 68a25bd4 af23762e 8e116af7 347ef137 dd60633f 3b27600c 185f29bd 7ff48d5b "
             "d1acdb87 7aeae0e2 9656a811 b8adbc24 c82632a4 f5c13cdd 415ef462 82e3c869 4c26e3f3 12382c62 6a33f9b9 "
             "9d425400 3299584d")
# Places in TASKS of a chosen list of three.
THREE = (2, 90, 301)
THREE_IDS = [TASKS[i]["id"] for i in THREE]
THREE_TYPED = f"{TASKS[301]['id']} {TASKS[2]['id'][:8]}  {TASKS[90]['id'][:13]}"


def _short(rows: list[str]) -> str:
    return " ".join(i[:8] for i in rows)


def test_the_chosen_tasks_come_in_the_lists_order() -> None:
    chosen = osworld_full.choose_tasks(TASKS, CHOSEN_24)
    assert chosen == [t for t in TASKS if t["id"][:8] in CHOSEN_24.split()] and len(chosen) == 24
    assert osworld_full.choose_tasks(TASKS, " ".join(reversed(CHOSEN_24.split()))) == chosen
    assert [t["id"] for t in osworld_full.choose_tasks(TASKS, THREE_TYPED)] == THREE_IDS


@pytest.mark.parametrize("text, words", [
    ("6f81754e\n358aa0a7", ("nothing else",)), ("6f81754e\t358aa0a7", ("nothing else",)),
    ("6F81754E", ("nothing else",)), ("6f81754e,358aa0a7", ("nothing else",)), ("6f81754e\n", ("nothing else",)),
    ("   ", ("only spaces",)), ("6f81754", ("6f81754", "too short")), ("00000000", ("00000000", "not in the list")),
    ("6f81754e 6f81754e", ("6f81754e", "twice")),
    (f"6f81754e {next(t['id'] for t in TASKS if t['id'].startswith('6f81754e'))}", ("6f81754e", "twice")),
])
@pytest.mark.parametrize("free", [[], ["--list"]])
def test_a_bad_chosen_list_is_refused(repo, tmp_path, capsys, text: str, words: tuple, free: list[str]) -> None:
    operon = _Operon()
    _refused(capsys, lambda: _run(repo, tmp_path / "out", *free, f"--tasks={text}", operon=operon), *words,
             "Nothing ran")
    assert not operon.envs and not (tmp_path / "out").exists()


def test_a_refused_character_is_not_echoed() -> None:
    with pytest.raises(osworld_full.Refused) as refused:
        osworld_full.choose_tasks(TASKS, "$(secret)")
    assert "secret" not in str(refused.value)


def test_a_start_that_fits_two_tasks_is_refused_and_a_whole_id_is_not() -> None:
    listed = [{"id": "aaaaaaaa"}, {"id": "aaaaaaaa-1"}, {"id": "bbbbbbbb-1"}, {"id": "bbbbbbbb-2"}]
    with pytest.raises(osworld_full.Refused, match="bbbbbbbb fits 2 tasks"):
        osworld_full.choose_tasks(listed, "bbbbbbbb")
    assert osworld_full.choose_tasks(listed, "aaaaaaaa") == [listed[0]]


@pytest.mark.parametrize("extra", [["--part", "1/4"], ["--part", "1/1"], ["--only", "6f"], ["--limit", "5"]])
@pytest.mark.parametrize("free", [[], ["--list"], ["--job-minutes"]])
def test_a_chosen_list_takes_no_other_choice(repo, tmp_path, capsys, extra: list[str], free: list[str]) -> None:
    operon = _Operon()
    _refused(capsys, lambda: _run(repo, tmp_path / "out", "--tasks", "6f81754e", *extra, *free, operon=operon),
             "--tasks is the whole choice", "Nothing ran")
    assert not operon.envs and not (tmp_path / "out").exists()


def test_split_takes_no_tasks(capsys) -> None:
    _refused(capsys, lambda: _split(capsys, 2, "5", "--tasks", "6f81754e"), "unrecognized")


def _chosen_list(capsys, *extra: str) -> list[str]:
    assert osworld_full.main(["run", "--list", "--tasks", THREE_TYPED, *extra]) == 0
    return capsys.readouterr().out.splitlines()


def test_the_free_list_shows_the_chosen_tasks_and_their_count(tmp_path, capsys) -> None:
    lines = _chosen_list(capsys, "--limit", "0")
    assert [line.split()[1] for line in lines[:-1]] == THREE_IDS and lines[-1] == "3 of 3 chosen tasks to run"


def test_a_chosen_list_runs_exactly_its_tasks_and_saves_them(repo, tmp_path) -> None:
    operon = _Operon()
    assert _run(repo, tmp_path / "out", "--tasks", THREE_TYPED, operon=operon) == 0
    report = _report(tmp_path / "out")
    assert [r["id"] for r in report["results"]] == THREE_IDS and len(operon.envs) == 3
    assert report["chosen_tasks"] == THREE_IDS and report["part"] is None and report["tasks_planned"] == 3
    assert report["suite_size"] == 360


def test_a_part_report_keeps_the_keys_it_had(repo, tmp_path) -> None:
    assert "chosen_tasks" not in _part_report(repo, tmp_path)


def _chosen_report(tmp_path: Path, name: str, rows: list[tuple[int, str]], ids: list[str] = THREE_IDS,
                   **changes) -> Path:
    return _write(tmp_path, name, rows, chosen_tasks=ids, **changes)


def test_a_stopped_chosen_list_resumes_only_the_unscored_tasks(repo, tmp_path, capsys) -> None:
    first = _chosen_report(tmp_path, "a", [(2, "passed"), (90, "error")])
    lines = _chosen_list(capsys, "--resume", str(first))
    assert [line.split()[1] for line in lines[:-1]] == THREE_IDS[1:] and lines[-1] == "2 of 3 chosen tasks to run"
    _run(repo, tmp_path / "out", "--tasks", THREE_TYPED, "--resume", str(first))
    report = _report(tmp_path / "out")
    assert [r["id"] for r in report["results"]] == THREE_IDS[1:] and report["chosen_tasks"] == THREE_IDS
    rest = _chosen_report(tmp_path, "b", [(90, "failed"), (301, "passed")])
    _refused(capsys, lambda: _chosen_list(capsys, "--resume", str(first), "--resume", str(rest)),
             "every chosen task already has a score")


def test_a_chosen_list_and_anything_else_are_never_joined(repo, tmp_path, capsys) -> None:
    part = _write(tmp_path, "a", [(0, "passed")])  # a report from before the field
    mine = _chosen_report(tmp_path, "b", [(2, "passed")])
    other = _chosen_report(tmp_path, "c", [(90, "passed")], ids=THREE_IDS[:2])
    short = _short(THREE_IDS)
    for extra, resumed, words in [
        (["--tasks", THREE_TYPED], part, f"its chosen tasks are none, not 3 tasks: {short}"),
        (["--part", "1/90"], mine, f"its chosen tasks are 3 tasks: {short}, not none"),
        (["--tasks", THREE_TYPED], other, f"its chosen tasks are 2 tasks: {_short(THREE_IDS[:2])}, not 3 tasks"),
    ]:
        for free in ([], ["--list"]):
            operon = _Operon()
            _refused(capsys, lambda: _run(repo, tmp_path / "out", *extra, *free, "--resume", str(resumed),
                                          operon=operon), words, "Nothing ran")
            assert not operon.envs
    _refused(capsys, lambda: _split(capsys, 2, "5", "--resume", str(mine)), "its chosen tasks are 3 tasks")
    for pair in ([part, mine], [mine, part], [mine, other]):
        _refused(capsys, lambda: osworld_full.main(["merge", *map(str, pair)]), "its chosen tasks are")


def test_merge_of_one_chosen_list_counts_its_tasks_only(tmp_path, capsys) -> None:
    a = _chosen_report(tmp_path, "a", [(2, "passed"), (90, "error")])
    out = tmp_path / "merged.json"
    assert osworld_full.main(["merge", str(a)]) == 0
    assert "PARTIAL: 1 of 3 chosen tasks: passed 1 / 3" in capsys.readouterr().out
    b = _chosen_report(tmp_path, "b", [(90, "failed"), (301, "passed")])
    assert osworld_full.main(["merge", str(a), str(b), "--out", str(out)]) == 0
    said = capsys.readouterr().out
    assert "Chosen tasks: passed 2 / 3" in said and "Full score" not in said and "PARTIAL" not in said
    merged = json.loads(out.read_text(encoding="utf-8"))
    assert merged["chosen_tasks"] == THREE_IDS
    assert (merged["totals"]["listed"], merged["totals"]["complete"]) == (3, True)
    for key, groups in (("domain", merged["by_domain"]), ("group", merged["by_group"])):
        assert {k: int(v.split("/")[1]) for k, v in groups.items()} == collections.Counter(TASKS[i][key] for i in THREE)
    outside = _chosen_report(tmp_path, "c", [(5, "passed")])
    _refused(capsys, lambda: osworld_full.main(["merge", str(a), str(outside)]), "not in the chosen list")
    assert osworld_full.merge([str(_write(tmp_path, "d", [(0, "passed")]))])["chosen_tasks"] is None


# KAN-708: Claude Sonnet 5.6, and a call that a fallback model answered.
SONNET = "claude-sonnet-5-6"
FALLBACK = "claude-sonnet-5-5"


async def _served(answered: str):
    """The usage the Claude client records for a request to Sonnet 5.6 that the API answers as ``answered``."""
    reply = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "model": answered,
             "usage": {"input_tokens": 1000, "output_tokens": 100}}
    client = AnthropicComputerUseHttpClient(
        api_key="fake", model=SONNET, transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply)))
    await client.generate_turn(system="s", messages=[{"role": "user", "content": "go"}])
    return client.latest_usage()


class _UsageOperon(_Operon):
    """Each ``operon run`` also saves these usage records, one a step."""

    def __init__(self, *usages):
        super().__init__()
        self.usages = usages

    def __call__(self, cmd, env=None, **kw):
        done = super().__call__(cmd, env=env, **kw)
        if env and "Run " in done.stdout:
            for number, usage in enumerate(self.usages, 1):
                step = Path(env["OPERON_RUNS_ROOT"]) / done.stdout.split()[1] / f"step_{number}"
                step.mkdir()
                (step / "computer_use_usage.json").write_text(usage.model_dump_json(), encoding="utf-8")
        return done


async def test_kan_708_only_another_model_counts_as_a_fallback() -> None:
    dated, other = await _served(f"{SONNET}-20270101"), await _served(f"{FALLBACK}-20270101")
    assert dated.answered_by is None and "answered_by" not in dated.model_dump_json()
    assert other.answered_by == {FALLBACK: 1} and other.model == SONNET
    assert merge_usage(merge_usage(other, dated), other).answered_by == {FALLBACK: 2}
    assert merge_usage(dated, dated).answered_by is None


async def test_kan_708_a_fallback_answer_reaches_the_report_the_merge_and_the_dashboard(repo, tmp_path, capsys) -> None:
    operon = _UsageOperon(await _served(FALLBACK), await _served(SONNET), await _served(FALLBACK))
    _run(repo, tmp_path / "out", "--part", "1/90", "--limit", "2", "--model", SONNET, operon=operon)
    report = _report(tmp_path / "out")
    said = "4 model calls in 2 tasks were answered by Claude Sonnet 5.5, not by Claude Sonnet 5.6"
    assert f"::warning::{said}" in capsys.readouterr().out
    assert report["label"] == "Claude Sonnet 5.6 · OSWorld full · some calls answered by Claude Sonnet 5.5"
    assert [r["usage"]["answered_by"] for r in report["results"]] == [{FALLBACK: 2}] * 2
    assert (report["summary"]["answered_by"], report["summary"]["tasks_with_other_model"]) == ({FALLBACK: 4}, 2)
    assert operon.envs[0]["OPERON_MODEL_PROFILE"] == SONNET and operon.envs[0]["OPERON_DESKTOP_BACKEND"] == "model"
    price = report["prices"][SONNET]
    assert (price["input"], price["output"], price["cache_read"]) == (2.0, 10.0, 0.10)

    (path,) = (tmp_path / "out").glob("osworld-*.json")
    merged = _joined(tmp_path, "merged", [path])
    assert (merged["totals"]["answered_by"], merged["totals"]["tasks_with_other_model"]) == ({FALLBACK: 4}, 2)
    assert f"::warning::{said}" in capsys.readouterr().out

    # The importer counts the rows again: the report's own totals are data.
    odd = {**report, "summary": {**report["summary"], "answered_by": {"<b>": 99}, "tasks_with_other_model": 99}}
    stored = dashboard.prepare(odd, {})
    assert (stored["summary"]["answered_by"], stored["summary"]["tasks_with_other_model"]) == ({FALLBACK: 4}, 2)
    plain = dashboard.prepare({**report, "summary": dict(report["summary"])}, {})
    assert stored["config"].get("flagged") == plain["config"].get("flagged")
    assert "answered" not in plain["config"]["flagged"]


async def test_kan_708_a_run_with_no_fallback_has_no_new_key(repo, tmp_path, capsys) -> None:
    operon = _UsageOperon(await _served(SONNET))
    _run(repo, tmp_path / "out", "--part", "1/90", "--limit", "1", "--model", SONNET, operon=operon)
    report = _report(tmp_path / "out")
    (path,) = (tmp_path / "out").glob("osworld-*.json")
    merged = _joined(tmp_path, "merged", [path])
    stored = dashboard.prepare({**report, "summary": {**report["summary"], "answered_by": {FALLBACK: 9}}}, {})
    for saved in (report, merged, stored):
        assert "answered_by" not in json.dumps(saved) and "other_model" not in json.dumps(saved)
    assert "answered by" not in capsys.readouterr().out + report["label"]


def test_kan_708_a_hostile_answered_by_is_cleaned() -> None:
    many = {f"m{i}": 1 for i in range(40)}
    usage = {"calls": 1, "answered_by": {"<img>": 2, "a" * 200: 1, "x": 0, "y": -1, "z": "5", "w": True, **many}}
    cleaned = bench_runner.clean_usage(usage)["answered_by"]
    assert len(cleaned) <= bench_runner.MAX_USAGE_MODELS + 1 and cleaned["other"] == 3 + 40 - 15
    assert not {"<img>", "x", "y", "z", "w"} & set(cleaned)
    assert "answered_by" not in bench_runner.clean_usage({"calls": 1, "answered_by": ["a"]})


def test_kan_708_a_cut_off_task_adds_its_fallback_answers() -> None:
    summary = {"answered_by": {FALLBACK: 1}, "tasks_with_other_model": 1}
    row = {"cost_usd": 0.1, "cut_off": True, "steps_without_usage": 0, "unreadable_usage_files": 0,
           "usage": {"answered_by": {FALLBACK: 2}}}
    stopped_cost.add_to_summary(summary, [row], row)
    assert (summary["answered_by"], summary["tasks_with_other_model"]) == ({FALLBACK: 3}, 2)


def test_kan_708_sonnet_5_6_is_offered_and_opus_5_6_is_not(repo, tmp_path, capsys) -> None:
    assert _listed(capsys, "--model", SONNET)
    assert _split(capsys, 2, "5", "--model", SONNET)
    split = ["split", "--machines", "2", "--max-cost-usd", "5", "--model", "claude-opus-5-6"]
    _refused(capsys, lambda: osworld_full.main(split), "--model must be one of", SONNET)
    operon = _Operon()
    _refused(capsys, lambda: _run(repo, tmp_path / "out", "--model", "claude-opus-5-6", operon=operon),
             "--model must be one of")
    assert not operon.envs


def test_kan_708_a_5_6_run_resumes_only_a_5_6_run(repo, tmp_path, capsys) -> None:
    done = _write(tmp_path, "a", [(0, "passed")], model=SONNET, model_id=None)
    _run(repo, tmp_path / "out", "--part", "1/90", "--model", SONNET, "--resume", str(done))
    assert [r["id"] for r in _report(tmp_path / "out")["results"]] == [TASKS[i]["id"] for i in (90, 180, 270)]
    older = _write(tmp_path, "b", [(0, "passed")], model=FALLBACK, model_id=None)
    operon = _Operon()
    _refused(capsys, lambda: _run(repo, tmp_path / "no", "--model", SONNET, "--resume", str(older), operon=operon),
             "model is", "Nothing ran")
    assert not operon.envs


def test_kan_708_the_shells_history_settings_do_not_stop_a_5_6_run(monkeypatch) -> None:
    for name, value in (("OPERON_KEEP_SCREENSHOTS", "2"), ("OPERON_SHORT_CONTEXT", "on"),
                        ("OPERON_SMART_CAPTURE", "on")):
        monkeypatch.setenv(name, value)
    env = osworld_full.operon_env("http://vm:5000", "/runs", SONNET)
    for name, value in env.items():
        if name.startswith(("OPERON_", "GEMINI_")):
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    assert history_edit_problem(SONNET, get_settings()) is None
    assert build_model_backend("desktop", profile=resolve_profile(env["OPERON_MODEL_PROFILE"]))
