"""evals/sanity_free.py (KAN-526): the key refusal, how a case is judged and what is shown for a bad one, offline."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import pytest

from evals import sanity as s
from evals import sanity_free as f
from evals import sanity_tasks
from evals.gemini_stub import Stub, wait

RIGHT, WRONG = f.CASES[0], f.CASES[1]


def test_every_task_has_one_right_and_one_wrong_case() -> None:
    assert [(c.task_id, c.right) for c in f.CASES] == [(t["id"], right) for t in s.TASKS for right in (True, False)]
    assert len(f.CASES) == 30
    assert f.WORD in s.WORDS and f.WRONG_WORD in s.WORDS and f.WORD != f.WRONG_WORD
    for case in f.CASES:
        # "done" counts only after an action that is not a wait, and only once the script has one.
        names = [part["functionCall"]["name"] for part in case.script[:-1]]
        assert "text" in case.script[-1] and any(n != "wait_5_seconds" for n in names), case.name
        # One part is one step, and the last one ends the run: a script fits its task's step limit.
        assert len(case.script) <= sanity_tasks.limits(case.task_id)[0], (case.name, len(case.script))

@pytest.mark.parametrize("env", [{"GEMINI_API_KEY": "real-looking"}, {"GEMINI_API_KEY": ""},
                                 {"ANTHROPIC_API_KEY": "x"}, {"OPENAI_API_KEY": "x"}])
def test_any_real_key_is_refused_before_anything_runs(monkeypatch: pytest.MonkeyPatch, env: dict) -> None:
    for name in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert f.main([], runner=lambda *a: pytest.fail("ran"), env_factory=lambda repo: pytest.fail("booted")) == 2


@pytest.fixture
def no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_each_case_is_reported_and_all_are_tried(no_keys: None, monkeypatch: pytest.MonkeyPatch, capsys,
                                                 tmp_path: Path) -> None:
    ran = []

    def runner(case: f.Case, args, out: Path, env) -> None:
        assert os.environ["GEMINI_API_KEY"] == "fake-test-key"
        ran.append(case.name)
        if case is WRONG:
            raise f.NotAsExpected("it passed")

    monkeypatch.setattr(f, "show", lambda case, out, env: print(f"shown {case.name}"))
    assert f.main(["--out", str(tmp_path)], runner=runner) == 1
    out = capsys.readouterr().out
    assert len(ran) == 30 and "OK: typing right" in out and "29 of 30" in out
    assert "NOT AS EXPECTED: typing wrong: NotAsExpected: it passed" in out and "shown typing wrong" in out
    assert "GEMINI_API_KEY" not in os.environ
    assert f.main(["--out", str(tmp_path), "--only", "cell"], runner=lambda *a: None) == 0
    assert "2 of 2" in capsys.readouterr().out


@pytest.mark.parametrize("level", sanity_tasks.LEVELS)
def test_one_level_runs_its_ten_cases(no_keys: None, level: str, capsys, tmp_path: Path) -> None:
    ran: list[f.Case] = []
    assert f.main(["--out", str(tmp_path), "--level", level], runner=lambda case, *a: ran.append(case)) == 0
    assert len(ran) == 10 and {c.level for c in ran} == {level}
    with pytest.raises(SystemExit):
        f.main(["--out", str(tmp_path), "--level", level, "--only", "nothing"], runner=lambda *a: None)

def test_the_time_budget_stops_starting_cases(no_keys: None, capsys, tmp_path: Path) -> None:
    times = iter([0.0, 0.0] + [100.0] * 40)
    ran = []
    code = f.main(["--out", str(tmp_path), "--budget-minutes", "1"], runner=lambda case, *a: ran.append(case),
                  clock=lambda: next(times))
    assert code == 1 and len(ran) == 1 and "NOT RUN: typing wrong" in capsys.readouterr().out


@pytest.mark.parametrize(("case", "result", "ok"), [
    (RIGHT, {"status": "passed"}, True),
    (RIGHT, {"status": "failed", "failure_cause": "wrong_result"}, False),
    (WRONG, {"status": "failed", "failure_cause": "wrong_result"}, True),
    (WRONG, {"status": "passed"}, False),
    (WRONG, {"status": "error", "failure_cause": "bench_error"}, False),
    (WRONG, {"status": "failed", "failure_cause": "api_error"}, False),
    (WRONG, {"status": "timed_out", "failure_cause": "timeout"}, False),
])
def test_how_a_case_is_judged(case: f.Case, result: dict, ok: bool) -> None:
    result = {"run_id": "abcdef12", "run_status": "succeeded", **result}
    if ok:
        f.check_case(case, result)
    else:
        with pytest.raises(f.NotAsExpected):
            f.check_case(case, result)


def test_a_bad_case_prints_the_log_tail_and_the_screen(tmp_path: Path, capsys) -> None:
    log = tmp_path / "right" / "gemini" / "sanity-logs" / "typing.log"
    log.parent.mkdir(parents=True)
    log.write_text("\n".join(f"line {n}" for n in range(60)), encoding="utf-8")
    f.show(RIGHT, tmp_path, f.SharedEnv(None), shot=lambda env: "QUJD")
    out = capsys.readouterr().out
    assert "line 59" in out and "line 19\n" not in out
    assert "BEGIN SCREEN JPEG BASE64 typing right -----\nQUJD\n" in out

    def no_screen(env):
        raise OSError("gone")

    f.show(WRONG, tmp_path, f.SharedEnv(None), shot=no_screen)
    assert "(no task log)" in capsys.readouterr().out


class FakeDesktop:
    vm_ip, server_port = "localhost", 5000

    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def test_one_desktop_serves_every_case_and_closes_once() -> None:
    made = []
    env = f.SharedEnv(lambda repo: made.append(FakeDesktop()) or made[-1])
    env(Path("x")).close()
    env(Path("x")).close()
    assert len(made) == 1 and made[0].closed == 0
    env.finish()
    assert made[0].closed == 1


def test_a_case_drives_sanitys_own_main_with_the_stubs_endpoint(tmp_path: Path, monkeypatch) -> None:
    seen = {}

    def fake_main(argv, *, env_factory, choose_word):
        seen["argv"] = argv
        url = argv[argv.index("--gemini-base-url") + 1]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(urllib.request.Request(url + "/v1beta/x", data=b"{}"), timeout=10) as response:
            seen["part"] = json.load(response)["candidates"][0]["content"]["parts"][0]
        assert choose_word(s.WORDS) == f.WORD
        folder = Path(argv[argv.index("--out") + 1]) / "gemini"
        folder.mkdir(parents=True)
        (folder / "videos").mkdir()
        (folder / "videos" / "typing-pass.mp4").write_bytes(b"video")
        (folder / "sanity-1.json").write_text(
            json.dumps({"results": [{"status": "passed", "video": "videos/typing-pass.mp4"}]}), encoding="utf-8")
        return 0

    monkeypatch.setattr(f.sanity, "main", fake_main)
    args = f.argparse.Namespace(osworld_repo="repo", operon_python="py")
    f.run_case(RIGHT, args, tmp_path, f.SharedEnv(None))
    assert seen["part"] == RIGHT.script[0] == wait()
    assert seen["argv"][:3] == ["run", "--only", "typing"]
    s.build_parser().parse_args(seen["argv"])


@pytest.mark.parametrize(("result", "made", "ok"), [
    ({"video": "videos/a.mp4"}, b"video", True),
    ({"video": "videos/a.mp4"}, b"", False),
    ({"video": "videos/a.mp4"}, None, False),
    ({}, b"video", False),
])
def test_a_case_with_no_video_is_not_as_expected(tmp_path: Path, result: dict, made: bytes | None, ok: bool) -> None:
    if made is not None:
        (tmp_path / "videos").mkdir()
        (tmp_path / "videos" / "a.mp4").write_bytes(made)
    if ok:
        f.check_video(result, tmp_path)
    else:
        with pytest.raises(f.NotAsExpected, match="no video"):
            f.check_video(result, tmp_path)


def test_a_case_with_only_the_step_video_is_a_warning(tmp_path: Path, capsys) -> None:
    (tmp_path / "a.mp4").write_bytes(b"v")
    f.check_video({"video": "a.mp4", "steps_video": "a.mp4"}, tmp_path)
    assert "::warning::no screen recording" in capsys.readouterr().out


def test_the_stub_repeats_its_last_part() -> None:
    stub = Stub([wait()])
    try:
        assert stub.url.startswith("http://127.0.0.1:")
    finally:
        stub.stop()
