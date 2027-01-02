"""evals/sanity.py (KAN-526): the checks, the setup probe, the shared cap, the classification and the table, offline."""

from __future__ import annotations

import base64
import errno
import io
import json
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from evals import bench_runner, sanity_server
from evals import sanity as s
from evals import sanity_tasks as tasks
from evals.bench_runner import MODEL_LABELS
from evals.failure_cause import NO_RUN_BEFORE_LIMIT
from tests.evals.test_sanity_app import failing_writes
from tests.fixtures.fresh_look import COUNTS, write_fresh_look
from tests.free_port import free_port

CONTENTS = tasks.ORIGINAL


WINDOWS = ["notes.txt - gedit", "Sanity button - Google Chrome", "sheet.ods - LibreOffice Calc",
           "Sanity page - Google Chrome", "sanity"]


def state(server: bool = False, **files: bytes) -> dict:
    return {"files": {name.replace("__", "-").replace("_", "."): data for name, data in files.items()},
            "records": {}, "server": server, "windows": WINDOWS}


def clicked(data: bytes) -> dict:
    return {**state(), "records": {"clicked.txt": data}}


def ods(rows: str) -> bytes:
    """A spreadsheet whose table holds ``rows`` (XML)."""
    with zipfile.ZipFile(io.BytesIO(tasks.build_ods())) as archive:
        content = archive.read("content.xml").decode()
    start, end = content.index("<table:table-row>"), content.index("</table:table>")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("content.xml", content[:start] + rows + content[end:])
    return out.getvalue()


def number(value: str, repeated: int = 1) -> str:
    return (f'<table:table-cell table:number-columns-repeated="{repeated}" office:value-type="float" '
            f'office:value="{value}"/>')


def line(cells: str, repeated: int = 1) -> str:
    return f'<table:table-row table:number-rows-repeated="{repeated}">{cells}</table:table-row>'


def test_the_models_are_the_three_and_are_in_the_catalog() -> None:
    assert list(s.MODELS) == ["gemini", "claude", "gpt"] and s.MODELS["gemini"] == ""
    assert {s.MODELS["claude"], s.MODELS["gpt"]} <= set(MODEL_LABELS)
    assert [t["id"] for t in s.TASKS][:5] == ["typing", "button", "cell", "scroll", "rename"]
    assert [t["level"] for t in s.TASKS] == ["easy"] * 5 + ["medium"] * 5 + ["hard"] * 5


def test_typing_and_button_checks() -> None:
    assert s.check("typing", state(notes_txt=b"hello\n"))
    for wrong in (b"", b"hullo", b"hello world", b"Hello"):
        assert not s.check("typing", state(notes_txt=wrong)), wrong
    assert not s.check("typing", state())
    assert s.check("button", clicked(b"pressed"))
    assert not s.check("button", clicked(b"other"))
    assert not s.check("button", state(clicked_txt=b"pressed"))  # a file the model wrote itself is no click


def test_the_rename_check() -> None:
    assert s.check("rename", state(new__name_txt=CONTENTS))
    assert not s.check("rename", state(old__name_txt=CONTENTS))
    assert not s.check("rename", state(new__name_txt=CONTENTS, old__name_txt=CONTENTS))  # a copy, not a rename
    assert not s.check("rename", state(new__name_txt=b""))
    assert not s.check("rename", state(wrong__name_txt=CONTENTS))


@pytest.mark.parametrize(("answer", "ok"), [
    ("pumpkin", True), ("The word is Pumpkin.", True), ("pumpkins", False), ("walrus", False),
    ("pumpkin or walrus", False), ("", False), (None, False),
])
def test_the_word_check(answer: str | None, ok: bool) -> None:
    assert s.check("scroll", state(), answer=answer, word="pumpkin") is ok


def test_the_spreadsheet_round_trip() -> None:
    data = tasks.build_ods()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        first = archive.infolist()[0]
        assert first.filename == "mimetype" and first.compress_type == zipfile.ZIP_STORED
    assert tasks.ods_number(data, 1, 1) is None and not s.check("cell", state(sheet_ods=data))


def test_the_cell_check_reads_repeated_cells_and_rows() -> None:
    right = ods(line(number("7", 2)) + line(number("42", 2)))
    assert tasks.ods_number(right, 1, 1) == 42 and s.check("cell", state(sheet_ods=right))
    assert tasks.ods_number(ods(line(number("42", 3), repeated=1048574)), 1000, 2) == 42
    for wrong in (ods(line(number("1")) + line(number("1") + number("41"))),
                  ods(line(number("42", 2)) + line(number("42"))),  # 42 in A2 only
                  ods(line(number("42", 2))),
                  ods(line(number("1")) + line(number("1") + '<table:table-cell office:value-type="string" '
                                               'office:value="42"/>')),
                  b"not a zip", b""):
        assert not s.check("cell", state(sheet_ods=wrong))


def test_the_page_server_serves_both_pages_and_records_only_the_click(tmp_path: Path) -> None:
    script = tmp_path / "server.py"
    script.write_text(tasks.SERVER_SCRIPT, encoding="utf-8")
    port = free_port()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    server = subprocess.Popen([sys.executable, "-I", str(script), str(port), "walrus"])  # alone, as on the VM
    try:
        for _ in range(100):
            try:
                opener.open(base + "/ping", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        assert b"Press me" in opener.open(base + "/button", timeout=5).read()
        page = opener.open(base + "/scroll", timeout=5).read().decode()
        assert page.endswith("<p>The word is walrus.</p>") and page.count("<p>") > 100
        assert not (tmp_path / "clicked.txt").exists()  # loading a page is not a click
        opener.open(urllib.request.Request(base + "/click", data=b""), timeout=5)
    finally:
        server.kill()
        server.wait()
    assert s.check("button", clicked((tmp_path / "clicked.txt").read_bytes()))


VM_TASKS = [task for task in s.TASKS if task["id"] not in s.APP_PAGES]


@pytest.fixture
def desktop_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every task takes the ``operon run`` path, for tests of what the runner does around it."""
    monkeypatch.setattr(s, "APP_PAGES", {})


def test_each_task_is_set_up_with_its_files_and_app() -> None:
    for task in VM_TASKS:
        config = s.osworld_config(task["id"], "violin")
        assert config["instruction"] == task["instruction"] and config["evaluator"] == {"func": "exact_match"}
        write = config["config"][0]["parameters"]["command"]
        assert write[:2] == ["python3", "-c"]
        compile(write[2], "setup", "exec")
        assert any(step["type"] == "launch" for step in config["config"])
    compile(s.PROBE_SCRIPT, "probe", "exec")
    compile(tasks.SERVER_SCRIPT, "server", "exec")


def reply(**body) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(200, json=body))


def test_the_probe_reads_the_files_and_the_server() -> None:
    output = json.dumps({"files": {"notes.txt": base64.b64encode(b"hello").decode()},
                         "records": {"clicked.txt": base64.b64encode(b"pressed").decode()}, "server": False,
                         "windows": ["notes.txt - gedit"], "windows_error": None})
    got = s.probe_vm("http://vm", transport=reply(status="success", output=output, returncode=0))
    assert got == {"files": {"notes.txt": b"hello"}, "records": {"clicked.txt": b"pressed"}, "server": False,
                   "windows": ["notes.txt - gedit"]}


def test_the_probe_reads_subfolders_and_the_records_apart_and_caps_the_size(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch,
                                                                           capsys) -> None:
    folder, records = tmp_path / "sanity", tmp_path / "server"
    (folder / "papers").mkdir(parents=True)
    records.mkdir()
    (folder / "papers" / "scan1.txt").write_bytes(b"one")
    (folder / "big.bin").write_bytes(b"x" * 200_001)
    (folder / "zz").mkdir()
    for n in range(12):
        (folder / "zz" / f"z{n:02}.bin").write_bytes(b"x" * 200_000)
    (records / "orders.jsonl").write_bytes(b"{}")
    (records / "server.py").write_bytes(b"pass")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    script = s.PROBE_SCRIPT.replace(repr(s.VM_DIR), repr(str(folder))).replace(repr(s.SERVER_DIR), repr(str(records)))
    exec(compile(script, "probe", "exec"), {})
    got = s.probe_vm("http://vm", transport=reply(status="success", output=capsys.readouterr().out, returncode=0))
    # A path as the system the script runs on writes it: the desktop is Linux, this test also runs on Windows.
    assert got["files"][str(Path("papers", "scan1.txt"))] == b"one" and "big.bin" not in got["files"]
    assert sum(map(len, got["files"].values())) <= 2_000_000
    assert got["records"] == {"orders.jsonl": b"{}"}
    assert sanity_server.ORDERS_FILE in got["records"]


@pytest.mark.parametrize(("done", "titles", "error"), [
    (SimpleNamespace(returncode=0, stdout="0x01  0 vm notes.txt (~/sanity) - gedit\n0x02 -1 vm Desktop\n", stderr=""),
     ["notes.txt (~/sanity) - gedit", "Desktop"], None),
    (SimpleNamespace(returncode=1, stdout="", stderr="Cannot open display.\n"), [], "Cannot open display"),
    (FileNotFoundError("wmctrl"), [], "FileNotFoundError"),
])
def test_the_probe_lists_the_windows(done, titles: list, error: str | None, monkeypatch: pytest.MonkeyPatch,
                                     capsys) -> None:
    def fake(cmd, env=None, **kwargs):
        assert cmd == ["wmctrl", "-l"] and env["DISPLAY"] == ":0"
        if isinstance(done, Exception):
            raise done
        return done

    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(subprocess, "run", fake)
    exec(compile(s.PROBE_SCRIPT, "probe", "exec"), {})
    output = capsys.readouterr().out
    transport = reply(status="success", output=output, returncode=0)
    if error:
        with pytest.raises(RuntimeError, match=f"wmctrl -l.*{error}"):
            s.probe_vm("http://vm", transport=transport)
    else:
        assert s.probe_vm("http://vm", transport=transport)["windows"] == titles


@pytest.mark.parametrize(("task_id", "title"), [
    ("typing", "notes.txt (~/sanity) - gedit"), ("cell", "sheet.ods - LibreOffice Calc"), ("rename", "sanity"),
])
def test_ready_needs_the_window(task_id: str, title: str) -> None:
    there = state(notes_txt=b"", sheet_ods=b"x", old_name_txt=b"x", server=True)
    there["files"]["old-name.txt"] = b"x"
    assert not s.ready(task_id, {**there, "windows": ["Desktop"]})
    assert s.ready(task_id, {**there, "windows": ["Desktop", title]})


def test_a_window_that_never_comes_names_the_ones_seen() -> None:
    env = wrapped([{**state(notes_txt=b""), "windows": ["Untitled Document 1"]}])
    with pytest.raises(RuntimeError, match="not set up within 90 s; windows seen: .*Untitled Document 1"):
        env.reset({"id": "typing"})


def test_the_app_gets_a_moment_after_its_window_opens_and_no_fixed_wait_before() -> None:
    slept: list[float] = []
    env = wrapped([state(notes_txt=b"")])
    env.sleep = slept.append
    env.reset({"id": "typing"})
    assert slept == [3.0]
    for task in VM_TASKS:
        assert s.osworld_config(task["id"], "violin")["config"][-1]["type"] == "launch"


def test_a_probe_the_vm_cannot_answer_raises() -> None:
    for transport in (reply(status="error", output="", returncode=1),
                      httpx.MockTransport(lambda request: httpx.Response(500))):
        with pytest.raises((RuntimeError, httpx.HTTPError)):
            s.probe_vm("http://vm", transport=transport)


class FakeDesktop:
    vm_ip, server_port = "localhost", 5000

    def __init__(self) -> None:
        self.configs: list[dict] = []
        self.closed = False

    def reset(self, task_config: dict) -> dict:
        self.configs.append(task_config)
        return {"screenshot": b""}

    def close(self) -> None:
        self.closed = True


def clock_that_jumps():
    now = [0.0]

    def clock() -> float:
        now[0] += 20
        return now[0]

    return clock


def wrapped(states: list, **kwargs) -> s.SanityEnv:
    def probe(url: str) -> dict:
        got = states.pop(0) if len(states) > 1 else states[0]
        if isinstance(got, Exception):
            raise got
        return got

    return s.SanityEnv(FakeDesktop(), probe=probe, sleep=lambda seconds: None, clock=clock_that_jumps(), **kwargs)


def test_reset_waits_for_the_setup_then_evaluate_checks() -> None:
    env = wrapped([OSError("not up"), state(notes_txt=b""), state(notes_txt=b"hello")])
    assert env.reset({"id": "typing"}) == {"screenshot": b""}
    assert env.env.configs[0]["id"] == "sanity-typing"
    assert env.evaluate() == 1.0 and env.url == "http://localhost:5000"
    env.close()
    assert env.env.closed


@pytest.mark.parametrize(("task_id", "states", "match"), [
    ("typing", [state()], "not set up"),
    ("bank", [state()], "not set up"),  # the page server never answers
    ("typing", [state(notes_txt=b"hello")], "already passes"),
    ("typing", [OSError("no VM")], "no VM"),
])
def test_a_setup_that_is_not_right_is_an_error_not_a_fail(task_id: str, states: list, match: str) -> None:
    with pytest.raises((RuntimeError, OSError), match=match):
        wrapped(states).reset({"id": task_id})


def run_folder(root: Path, rows: list[dict]) -> None:
    run = root / "abcdef12-0000-0000-0000-000000000000"
    run.mkdir(parents=True)
    (run / "run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def stop_row(words: str) -> dict:
    return {"step_index": 2, "executed_action": {"action": {"action_type": "stop"}},
            "policy_decision": {"rationale": words}}


def words_row(words: str) -> dict:
    return {"step_index": 1, "executed_action": {"action": {"action_type": "wait"}},
            "policy_decision": {"rationale": words, "words_only": words}}


@pytest.mark.parametrize(("rows", "score"), [
    ([stop_row("harbor")], 1.0),
    ([words_row("The word is harbor")], 1.0),  # answered in words before any action
    ([stop_row("walrus")], 0.0),
    ([], 0.0),
])
def test_the_scroll_answer_is_read_from_the_run_folder(tmp_path: Path, rows: list[dict], score: float) -> None:
    env = s.AppEnv("scroll", work=tmp_path / "work", video=tmp_path / "v.webm", python="py",
                   runs_root=str(tmp_path / "runs"), max_steps=15, choose_word=lambda words: "harbor")
    try:
        env.reset({"id": "scroll"})
        run_folder(tmp_path / "runs", rows)
        assert env.evaluate() == score
    finally:
        env.close()


def write_report(folder: Path, model: str, results: list[dict], stamp: str = "20270101T000000", **extra) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    report = {"model": model, "results": results, "summary": bench_runner.summarize(results), "complete": True,
              **extra}
    (folder / f"sanity-{stamp}.json").write_text(json.dumps(report), encoding="utf-8")


def row(task_id: str, **extra) -> dict:
    return {"domain": "sanity", "id": task_id, "passed": True, "status": "passed", "cost_usd": 0.01, "seconds": 30,
            "failure_cause": None, "error": None, "run_id": "abcdef12", "run_status": "succeeded", **extra}


def failed(task_id: str, status: str = "failed", cause: str = "wrong_result", error: str | None = None) -> dict:
    return row(task_id, passed=False, status=status, failure_cause=cause, error=error)


@pytest.mark.parametrize(("result", "verdict"), [
    (failed("typing", status="error", cause="bench_error", error="RuntimeError: x"), "setup"),
    (failed("typing", cause="api_error"), "setup"),
    (failed("typing", cause="api_error", error="GeminiClientError: candidate content was missing"), "model"),
    (failed("typing", cause="api_error", error="GeminiClientError: candidate parts were missing"), "model"),
    (failed("typing", cause="api_error", error="GeminiClientError: response had no candidates"), "setup"),
    (failed("typing", cause="environment_error"), "setup"),
    (failed("typing", cause="interrupted"), "setup"),
    # Operon paused after the model got stuck; nobody can answer, so it cancels the run.
    ({**failed("typing", cause="cancelled"), "run_status": "cancelled", "stop_reason": "waiting_for_user"}, "model"),
    (failed("typing", cause="perception_failed", error="ReadTimeout: slow"), "setup"),
    (failed("typing", cause="perception_failed", error="ConnectionRefusedError: no"), "setup"),
    (failed("typing", cause="perception_failed", error="ValueError: bad reply"), "model"),
    (failed("typing", status="timed_out", cause="timeout"), "not clear"),
    (failed("typing", cause="max_steps"), "model"),
    (failed("typing"), "model"),
    (failed("typing", cause="model_gave_up"), "model"),
    ({**failed("typing", cause="other"), "run_id": None, "run_status": None}, "setup"),
    ({**failed("typing", cause="other"), "run_status": "running"}, "setup"),
    ({**failed("typing", cause="other"), "run_status": "pending"}, "setup"),
    ({**failed("typing", status="timed_out", cause="timeout"), "run_status": "running"}, "not clear"),
])
def test_why_a_task_failed(result: dict, verdict: str) -> None:
    assert s.classify(result) == verdict


def test_a_table_of_passes_exits_zero(tmp_path: Path, capsys) -> None:
    write_report(tmp_path / "gemini", "", [row(t["id"]) for t in s.TASKS])
    assert s.main(["table", str(tmp_path), "--models", "gemini"]) == 0
    out = capsys.readouterr().out
    assert "| typing | documents | easy | pass $0.010 30s |" in out and "Total cost: $0.150" in out and "could not be counted" not in out
    assert "may be higher" not in out


def test_kan_513_the_tables_total_says_the_gap(tmp_path: Path, capsys) -> None:
    rows = [row(t["id"]) for t in s.TASKS]
    rows[0] = {**rows[0], "cost_usd": 0.0, "unpriced_calls": 1}
    write_report(tmp_path / "gemini", "", rows)
    assert s.main(["table", str(tmp_path), "--models", "gemini"]) == 0
    assert "Total cost: $0.140 known, 1 task's cost not recorded" in capsys.readouterr().out


def test_a_table_names_every_fail_skip_and_gap(tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-to-be-shown")
    write_report(tmp_path / "gemini", "", [row("typing"), failed("button", cause="max_steps"),
                                           row("cell", steps_without_usage=2)])
    write_report(tmp_path / "claude", "claude-haiku-5-5", [], budget_stop={"limit_usd": 1})
    write_report(tmp_path / "gpt", "gpt-6-luna",
                 [failed("typing", cause="api_error", error="401 sk-not-to-be-shown | denied\nmore")])
    assert s.main(["table", str(tmp_path), "--models", "gemini,claude,gpt"]) == 1
    out = capsys.readouterr().out
    assert "| button | web | easy | FAIL $0.010 30s | skipped | missing |" in out
    assert "- gemini button: looks like the model: max_steps" in out
    assert "- claude typing: not run: the cost cap was reached" in out
    assert "- gpt typing: looks like the setup: 401 [key] / denied more" in out
    assert "sk-not-to-be-shown" not in out and "2 steps had no usage data" in out


def test_a_model_with_no_report_and_an_unreadable_report_fail(tmp_path: Path, capsys) -> None:
    write_report(tmp_path / "gemini", "", [row(t["id"]) for t in s.TASKS])
    assert s.main(["table", str(tmp_path), "--models", "gemini,gpt"]) == 1
    (tmp_path / "gemini" / "sanity-20270102T000000.json").write_text("{", encoding="utf-8")
    assert s.main(["table", str(tmp_path), "--models", "gemini"]) == 1
    assert "unreadable report" in capsys.readouterr().out


@pytest.mark.parametrize("seconds_limit", [False, True])
def test_an_operon_run_that_makes_no_run_is_the_setup(tmp_path: Path, seconds_limit: bool, quick: None,
                                                      monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    code = "import sys; print('Error: GEMINI_API_KEY is not set sk-' + 'x' * 20, file=sys.stderr); sys.exit(1)"
    real = subprocess.run

    def exits_1(cmd, **kwargs):
        if seconds_limit and "-c" not in cmd:
            raise subprocess.TimeoutExpired(cmd, 1)
        return real([sys.executable, "-c", code], **kwargs)

    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: {})
    monkeypatch.setattr(s.SanityEnv, "evaluate", lambda self: 0.0)
    s.main(run_args(tmp_path, "--only", "typing"), env_factory=lambda repo: FakeDesktop(), run=exits_1)
    capsys.readouterr()
    assert s.main(["table", str(tmp_path / "out"), "--models", "gemini"]) == 1
    out = capsys.readouterr().out
    if seconds_limit:
        assert "- gemini typing: not clear" in out
    else:
        assert ("- gemini typing: looks like the setup: operon exit 1: Error: GEMINI_API_KEY is not set [key]"
                in out)


# -- the run and the shared cap ---------------------------------------------------------------------


def operon(costs: float = 0.02):
    """A stand-in for ``operon run`` (and the model id question) that saves one usage file."""
    calls: list[list[str]] = []
    envs: list[dict] = []

    def run(cmd, env=None, **kwargs):
        if "-c" in cmd:
            return SimpleNamespace(returncode=0, stdout="gemini-3.5-flash-lite\n", stderr="")
        calls.append(cmd)
        envs.append(env)
        run_id = f"abcdef12-0000-0000-0000-{len(calls):012d}"
        step = Path(env["OPERON_RUNS_ROOT"]) / run_id / "step_1"
        step.mkdir(parents=True)
        (step / "computer_use_usage.json").write_text(json.dumps({"estimated_cost_usd": costs}), encoding="utf-8")
        write_fresh_look(step.parent)
        return SimpleNamespace(returncode=0, stdout=f"Run {run_id} started", stderr="")

    return run, calls, envs


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda *a, **k: True)
    monkeypatch.setattr(s, "SETTLE_S", 0)


def run_args(tmp_path: Path, *extra: str, total: str = "1", model: str = "") -> list[str]:
    return ["run", "--model", model, "--out", str(tmp_path / "out"), "--total-cost-usd", total,
            "--osworld-repo", str(tmp_path), *extra]


def test_a_run_sets_vision_only_and_reports_under_its_own_model_folder(tmp_path: Path, quick: None,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    run, calls, envs = operon()
    done = state(notes_txt=b"")
    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: setattr(self, "task_id", "typing") or {})
    monkeypatch.setattr(s.SanityEnv, "evaluate", lambda self: float(done is not None))
    code = s.main(run_args(tmp_path, "--only", "typing", "--gemini-base-url", "http://127.0.0.1:9"),
                  env_factory=lambda repo: FakeDesktop(), run=run)
    assert code == 0
    env = envs[0]
    assert env["OPERON_ENVIRONMENT"] == "osworld" and env["OPERON_OSWORLD_URL"] == "http://localhost:5000"
    assert env["OPERON_TOOLS"] == env["OPERON_STRUCTURE"] == "off"
    assert env["GEMINI_API_BASE_URL"] == "http://127.0.0.1:9"
    assert calls[0][calls[0].index("--max-steps") + 1] == "15"
    report = json.loads(next((tmp_path / "out" / "gemini").glob("sanity-*.json")).read_text(encoding="utf-8"))
    assert report["benchmark"] == "operon-sanity" and report["results"][0]["passed"] and report["complete"]
    assert report["fresh_look"] == "watch"  # the suite's report (bench_runner.run_suite)
    assert report["results"][0]["fresh_look"] == COUNTS  # and its row (bench_runner.run_one)


def test_the_cap_is_shared_between_models(tmp_path: Path, quick: None, monkeypatch: pytest.MonkeyPatch) -> None:
    run, calls, _ = operon(costs=0.4)
    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: {})
    monkeypatch.setattr(s.SanityEnv, "evaluate", lambda self: 1.0)
    write_report(tmp_path / "out" / "claude", "claude-haiku-5-5", [row("typing", cost_usd=0.5)])
    s.main(run_args(tmp_path), env_factory=lambda repo: FakeDesktop(), run=run)
    # 0.5 of 1 is spent: a task of 0.4 starts, then the 0.25 reserve no longer fits.
    assert len(calls) == 1
    assert s.spent_before(tmp_path / "out") == pytest.approx(0.9)


def test_kan_513_the_spent_cap_warning_says_the_gap(tmp_path: Path, quick: None, capsys) -> None:
    write_report(tmp_path / "out" / "claude", "claude-haiku-5-5",
                 [row("typing", cost_usd=0.9), row("button", cost_usd=0.0, unpriced_calls=1)])
    s.main(run_args(tmp_path), env_factory=lambda repo: FakeDesktop(), run=operon()[0])
    assert "$0.900 known, 1 task's cost not recorded of the $1.0 cap is spent" in capsys.readouterr().out


@pytest.mark.parametrize("gap", [{"complete": False}, {"gap": "steps_without_usage"},
                                 {"gap": "unreadable_usage_files"}, None])
def test_an_earlier_run_with_uncounted_calls_is_charged_the_reserve(tmp_path: Path, gap: dict | None) -> None:
    folder = tmp_path / "claude"
    if gap is None:  # killed before its first report
        (folder / "sanity-runs").mkdir(parents=True)
        assert s.spent_before(tmp_path) == pytest.approx(0.25)
        return
    extra = {gap["gap"]: 1} if "gap" in gap else {}
    write_report(folder, "claude-haiku-5-5", [row("typing", cost_usd=0.5, **extra)],
                 complete=gap.get("complete", True))
    assert s.spent_before(tmp_path) == pytest.approx(0.75)


CUT_OFF = [{"status": "timed_out", "failure_cause": "timeout", "run_status": "running"},
           {"status": "timed_out", "failure_cause": "timeout"},
           {"status": "error", "failure_cause": "bench_error", "run_status": "running"},
           {"status": "error", "failure_cause": "bench_error", "run_status": "pending"}]


@pytest.mark.parametrize("cut", CUT_OFF)
def test_a_cut_off_task_is_charged_the_reserve_and_the_table_says_so(tmp_path: Path, cut: dict, capsys) -> None:
    write_report(tmp_path / "gemini", "", [row("typing", cost_usd=0.5, passed=False, **cut)])
    assert s.spent_before(tmp_path) == pytest.approx(0.75)
    s.main(["table", str(tmp_path), "--models", "gemini"])
    assert "Total cost: $0.500\nA run or task was cut off" in capsys.readouterr().out


def test_each_cut_off_task_is_charged_the_reserve(tmp_path: Path) -> None:
    cut = [row(task_id, passed=False, **CUT_OFF[1]) for task_id in ("typing", "button")]
    write_report(tmp_path / "gemini", "", cut)
    assert s.spent_before(tmp_path) == pytest.approx(0.02 + 2 * 0.25)
    # An incomplete run is still one reserve of its own.
    write_report(tmp_path / "gemini", "", cut, complete=False)
    assert s.spent_before(tmp_path) == pytest.approx(0.02 + 3 * 0.25)


def test_each_cut_off_task_is_charged_at_once_and_stops_the_same_model(tmp_path: Path, quick: None, desktop_only: None,
                                                                      monkeypatch: pytest.MonkeyPatch,
                                                                      capsys) -> None:
    stub, calls, _ = operon(costs=0.02)

    def times_out(cmd, env=None, **kwargs):
        done = stub(cmd, env=env, **kwargs)
        if "-c" in cmd:
            return done
        raise subprocess.TimeoutExpired(cmd, 1, output=done.stdout.encode())

    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: {})
    s.main(run_args(tmp_path), env_factory=lambda repo: FakeDesktop(), run=times_out)
    # Three cut-off tasks count 3 * 0.27: no room for a fourth, though only $0.06 is recorded.
    assert len(calls) == 3
    report = json.loads(next((tmp_path / "out" / "gemini").glob("sanity-*.json")).read_text(encoding="utf-8"))
    assert report["complete"] is True
    assert report["budget_stop"] == {"limit_usd": 1.0, "spent_usd": 0.06, "reserve_usd": 0.75, "reserved_count": 3,
                                     "tasks_run": 3, "tasks_planned": 15}
    assert s.spent_before(tmp_path / "out") == pytest.approx(0.81)
    capsys.readouterr()
    assert s.main(["table", str(tmp_path / "out"), "--models", "gemini"]) == 1
    out = capsys.readouterr().out
    assert "| scroll | web | easy | skipped |" in out and "- gemini rename: not run: the cost cap was reached" in out
    assert "Total cost: $0.060\nA run or task was cut off" in out


def stopped(task_id: str) -> dict:
    return row(task_id, status="error", passed=False, cut_off=True, error="stopped", run_status="running",
               failure_cause="bench_error", cost_usd=0.5, seconds=7)


def test_a_cut_off_row_reads_as_cut_off_not_as_the_setups_fault(tmp_path: Path, capsys) -> None:
    write_report(tmp_path / "gemini", "", [stopped("typing")], complete=False)
    assert s.main(["table", str(tmp_path), "--models", "gemini"]) == 1
    out = capsys.readouterr().out
    assert "| typing | documents | easy | cut off $0.500 7s |" in out
    assert "- gemini typing: the run was stopped during this task\n" in out
    assert "gemini typing: looks like" not in out


def test_a_cut_off_row_never_replaces_a_finished_one(tmp_path: Path, capsys) -> None:
    write_report(tmp_path / "gemini", "", [row("typing")])
    write_report(tmp_path / "gemini", "", [stopped("typing")], stamp="20270102T000000", complete=False)
    s.main(["table", str(tmp_path), "--models", "gemini"])
    out = capsys.readouterr().out
    assert "| typing | documents | easy | pass $0.010 " in out and "stopped during" not in out
    assert "Total cost: $0.510" in out


@pytest.mark.parametrize("gap", ["not complete", "killed", "unreadable"])
def test_the_table_says_the_cost_may_be_higher_after_a_gap(tmp_path: Path, gap: str, capsys) -> None:
    write_report(tmp_path / "gemini", "", [row("typing")], complete=gap != "not complete")
    if gap == "killed":
        (tmp_path / "claude" / "sanity-runs").mkdir(parents=True)
    if gap == "unreadable":
        (tmp_path / "gemini" / "sanity-2.json").write_text("{", encoding="utf-8")
    s.main(["table", str(tmp_path), "--models", "gemini"])
    assert "the real cost may be higher" in capsys.readouterr().out


@pytest.mark.parametrize("prefix", ["sk-", "AIza", "AQ."])
def test_the_table_hides_a_key_it_only_knows_by_shape(prefix: str) -> None:
    fake = prefix + "Ab8" + "x_y-" * 8
    assert s._clean(f"401 key {fake} denied") == "401 key [key] denied"


@pytest.mark.parametrize("spent", [1.0, 0.95, 3.0])
def test_a_used_up_cap_starts_nothing_and_says_so(tmp_path: Path, spent: float, capsys) -> None:
    write_report(tmp_path / "out" / "gemini", "", [row("typing", cost_usd=spent)])

    def nothing(repo: Path):
        raise AssertionError("no desktop may start")

    assert s.main(run_args(tmp_path, model="gpt-6-luna"), env_factory=nothing) == 0
    reports = list((tmp_path / "out" / "gpt").glob("sanity-*.json"))
    assert json.loads(reports[0].read_text(encoding="utf-8"))["budget_stop"]["tasks_run"] == 0
    assert json.loads(reports[0].read_text(encoding="utf-8"))["fresh_look"] == "watch"
    assert s.main(["table", str(tmp_path / "out"), "--models", "gpt"]) == 1
    assert "gpt rename: not run: the cost cap" in capsys.readouterr().out


@pytest.mark.parametrize("body", ["{", '{"summary": {}}', '{"summary": {"cost_usd": "0"}}',
                                  '{"summary": {"cost_usd": -1}}'])
def test_an_unreadable_earlier_report_is_refused_not_counted_as_zero(tmp_path: Path, body: str, capsys) -> None:
    (tmp_path / "out" / "gemini").mkdir(parents=True)
    (tmp_path / "out" / "gemini" / "sanity-1.json").write_text(body, encoding="utf-8")
    with pytest.raises(SystemExit):
        s.main(run_args(tmp_path), env_factory=lambda repo: pytest.fail("started"))
    assert "Nothing ran" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    ["--total-cost-usd", "0"], ["--total-cost-usd", "-1"], ["--total-cost-usd", "nan"], [],
    ["--total-cost-usd", "1", "--model", "claude-opus-5-5"],
    ["--total-cost-usd", "1", "--done-check", "on"],
    ["--total-cost-usd", "1", "--gemini-model", "gemini-4-carbon"],
    ["--total-cost-usd", "1", "--gemini-base-url", "https://example.com"],
    ["--total-cost-usd", "1", "--gemini-base-url", "http://127.0.0.1.example.com:80"],
    ["--total-cost-usd", "1", "--gemini-base-url", "http://127.0.0.1:1@example.com"],
])
def test_bad_run_settings_start_nothing(tmp_path: Path, argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        s.main(["run", "--out", str(tmp_path), "--osworld-repo", str(tmp_path), *argv],
               env_factory=lambda repo: pytest.fail("started"))


@pytest.mark.parametrize("url", ["", "http://127.0.0.1:8123"])
def test_every_report_names_a_stand_in_endpoint(tmp_path: Path, quick: None, desktop_only: None, url: str,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    extra = ["--gemini-base-url", url] if url else []
    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: {})
    monkeypatch.setattr(s.SanityEnv, "evaluate", lambda self: 1.0)

    def report(model: str) -> dict:
        [path] = (tmp_path / "out" / model).glob("sanity-*.json")
        return json.loads(path.read_text(encoding="utf-8"))

    s.main(run_args(tmp_path, *extra), env_factory=lambda repo: FakeDesktop(), run=operon()[0])
    assert report("gemini")["gemini_base_url"] == (url or None)
    # The report of a model the shared cap left nothing for names it too.
    write_report(tmp_path / "out" / "claude", "claude-haiku-5-5", [row("typing", cost_usd=1.0)])
    assert s.main(run_args(tmp_path, *extra, model="gpt-6-luna"),
                  env_factory=lambda repo: pytest.fail("started")) == 0
    assert report("gpt")["gemini_base_url"] == (url or None)


def test_list_is_free(capsys) -> None:
    assert s.main(["--list"]) == 0 and "scroll" in capsys.readouterr().out


def test_a_plain_page_counts_as_a_drawn_desktop() -> None:
    """At the benchmarks' 200 KB, the web page and spreadsheet tasks waited 150 s each (run 51734411969)."""
    assert 9_000 < s.SPEC.desktop_min_bytes <= 20_000


# -- the shared rules of evals.failure_cause (KAN-515) ----------------------------------------------


@pytest.mark.parametrize(("state_json", "code", "verdict"), [
    # A stuck model: Operon pauses, and with no terminal ``operon run`` cancels the run.
    ({"status": "cancelled", "stop_reason": "waiting_for_user"}, 0, "model"),
    ({"status": "failed", "failure_cause": "environment_error"}, 1, "setup"),
])
def test_a_run_with_no_score_exits_one_and_a_stuck_model_has_one(tmp_path: Path, quick: None, state_json: dict,
                                                                 code: int, verdict: str,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    stub, _, _ = operon()

    def run(cmd, env=None, **kwargs):
        done = stub(cmd, env=env, **kwargs)
        if "-c" not in cmd:
            run_dir = next(p for p in Path(env["OPERON_RUNS_ROOT"]).iterdir() if p.is_dir())  # not now_running.json
            (run_dir / "state.json").write_text(json.dumps(state_json), encoding="utf-8")
        return done

    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: {})
    monkeypatch.setattr(s.SanityEnv, "evaluate", lambda self: 0.0)
    assert s.main(run_args(tmp_path, "--only", "typing"), env_factory=lambda repo: FakeDesktop(), run=run) == code
    report = json.loads(next((tmp_path / "out" / "gemini").glob("sanity-*.json")).read_text(encoding="utf-8"))
    assert s.classify(report["results"][0]) == verdict


def test_a_run_that_hung_before_it_started_is_not_clear_and_is_charged_the_reserve(tmp_path: Path) -> None:
    hung = row("typing", passed=False, status="error", failure_cause="bench_error", run_id=None, run_status=None,
               error=f"RuntimeError: {NO_RUN_BEFORE_LIMIT}; see the task log", cost_usd=0.0)
    write_report(tmp_path / "gemini", "", [hung])
    assert s.classify(hung) == "not clear"
    assert s.spent_before(tmp_path) == pytest.approx(0.25)


# -- the planner arm (KAN-605) ------------------------------------------------------------------------

SONNET = "claude-sonnet-5-5"


def planner_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str, passed: bool = True,
                planner_cost: float = 0.07):
    """One task with a planner through ``main``; the fake run saves a planner call's usage too."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")
    inner, calls, envs = operon()

    def run(cmd, env=None, **kwargs):
        done = inner(cmd, env=env, **kwargs)
        if "-c" not in cmd:
            step = next((Path(env["OPERON_RUNS_ROOT"]) / done.stdout.split()[1]).glob("step_*"))
            (step / "subtask_planner_1_usage.json").write_text(json.dumps({"estimated_cost_usd": planner_cost}),
                                                               encoding="utf-8")
        return done

    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: {})
    monkeypatch.setattr(s.SanityEnv, "evaluate", lambda self: float(passed))
    code = s.main(run_args(tmp_path, "--only", "typing", "--planner", SONNET, *extra),
                  env_factory=lambda repo: FakeDesktop(), run=run)
    return code, calls, envs


def test_a_planner_run_is_its_own_arm(tmp_path: Path, quick: None, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    code, _, envs = planner_run(tmp_path, monkeypatch)
    assert code == 0 and f"planner: {SONNET}" in capsys.readouterr().out
    assert (envs[0]["OPERON_SUBTASK_PLANNER"], envs[0]["OPERON_SUBTASK_PLANNER_MODEL"]) == ("on", SONNET)
    assert envs[0]["OPERON_RUNNING_PLAN"] == "off"
    [path] = (tmp_path / "out" / f"gemini-planner-{SONNET}").glob("sanity-*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["planner"] == SONNET and "planner Claude Sonnet 5.5" in report["label"]
    [result] = report["results"]
    assert result["cost_usd"] == pytest.approx(0.09) and result["timeout_s"] == 630  # planner call counted
    assert not (tmp_path / "out" / "gemini").exists()


def test_without_a_planner_nothing_changes(tmp_path: Path, quick: None, monkeypatch: pytest.MonkeyPatch) -> None:
    run, _, envs = operon()
    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: {})
    monkeypatch.setattr(s.SanityEnv, "evaluate", lambda self: 1.0)
    assert s.main(run_args(tmp_path, "--only", "typing", "--planner", "none"),
                  env_factory=lambda repo: FakeDesktop(), run=run) == 0
    assert envs[0]["OPERON_SUBTASK_PLANNER"] == "off"
    [path] = (tmp_path / "out" / "gemini").glob("sanity-*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["planner"] == "" and report["results"][0]["timeout_s"] == 420


@pytest.mark.parametrize(("extra", "key", "says"), [
    (("--planner", SONNET), "", "needs ANTHROPIC_API_KEY"),
    (("--planner", "claude-opus-5-5"), "k", "--planner"),
    (("--running-plan", "on"), "k", "running plan"),
    (("--done-proof", "on"), "k", "done proof"),
])
def test_a_planner_that_cannot_run_as_asked_starts_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
                                                           extra: tuple, key: str, says: str) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    with pytest.raises(SystemExit):
        s.main(run_args(tmp_path, *extra), env_factory=lambda repo: pytest.fail("no desktop"))
    assert says in capsys.readouterr().err


def test_the_table_never_mixes_the_two_arms(tmp_path: Path, capsys) -> None:
    write_report(tmp_path / "gemini", "", [failed("typing")])
    write_report(tmp_path / f"gemini-planner-{SONNET}", "", [row("typing")], planner=SONNET)
    for planner, cell in (("none", "FAIL"), (SONNET, "pass")):
        s.main(["table", str(tmp_path), "--models", "gemini", "--planner", planner])
        out = capsys.readouterr().out
        assert f"Planner model: {planner}." in out and f"| typing | documents | easy | {cell} $" in out
        assert "1 report(s) of the other arm" in out and "Total cost: $0.020" in out


def test_a_task_that_could_run_past_the_deadline_is_not_started(tmp_path: Path, quick: None,
                                                                monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    # 630 s for the task and 600 s around it do not fit in 1000 s.
    _, calls, _ = planner_run(tmp_path, monkeypatch, "--stop-at", str(time.time() + 1000))
    assert calls == []
    [path] = (tmp_path / "out" / f"gemini-planner-{SONNET}").glob("sanity-*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["time_stop"] == {"tasks_run": 0, "tasks_planned": 1}
    capsys.readouterr()
    s.main(["table", str(tmp_path / "out"), "--models", "gemini", "--planner", SONNET])
    assert "- gemini typing: not run: the job's time limit was near" in capsys.readouterr().out


# -- the videos, the reasons and the summary (KAN-605) ------------------------------------------------


def test_the_recording_is_started_and_saved_whole(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, content=b"mp4 bytes")

    transport = httpx.MockTransport(handler)
    assert s.start_recording("http://vm:5000", transport=transport)
    target = tmp_path / "videos" / "typing-pass.mp4"
    assert s.save_recording("http://vm:5000", target, transport=transport)
    assert target.read_bytes() == b"mp4 bytes" and seen == ["/start_recording", "/end_recording"]


@pytest.mark.parametrize("reply", [httpx.Response(500), httpx.Response(200, content=b"")])
def test_a_recording_that_fails_is_only_a_warning(tmp_path: Path, capsys, reply: httpx.Response) -> None:
    transport = httpx.MockTransport(lambda request: reply)
    assert not s.save_recording("http://vm:5000", tmp_path / "v.mp4", transport=transport)
    assert list(tmp_path.iterdir()) == [] and "::warning::" in capsys.readouterr().out


@pytest.mark.parametrize("lost", [httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError])
def test_kan_699_a_recording_whose_start_reply_was_lost_is_still_saved(tmp_path: Path, capsys, lost) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start_recording":
            raise lost("lost", request=request)
        return httpx.Response(200, content=b"mp4 bytes")

    transport = httpx.MockTransport(handler)
    assert s.start_recording("http://vm:5000", transport=transport)
    out = capsys.readouterr().out
    assert "::warning::" in out and "lost" in out and "save it anyway" in out
    assert s.save_recording("http://vm:5000", tmp_path / "v.mp4", transport=transport)
    assert (tmp_path / "v.mp4").read_bytes() == b"mp4 bytes"


@pytest.mark.parametrize("reply", [httpx.ConnectError, httpx.ConnectTimeout, 400, 500])
def test_a_recording_that_surely_did_not_start_is_false(capsys, reply) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(reply, int):
            return httpx.Response(reply)
        raise reply("refused", request=request)

    assert not s.start_recording("http://vm:5000", transport=httpx.MockTransport(handler))
    assert "::warning::no screen recording" in capsys.readouterr().out


def test_a_download_that_takes_too_long_is_given_up(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"x"))
    now = iter([0.0, 10_000.0])
    assert not s.save_recording("http://vm:5000", tmp_path / "v.mp4", transport=transport, clock=lambda: next(now))
    assert list(tmp_path.iterdir()) == []


def with_recording(monkeypatch: pytest.MonkeyPatch, works: bool = True) -> list[str]:
    saved: list[str] = []

    def save(url: str, dest: Path, **kwargs) -> bool:
        saved.append(dest.name)
        if works:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"video")
        return works

    monkeypatch.setattr(s, "start_recording", lambda url, **kwargs: True)
    monkeypatch.setattr(s, "save_recording", save)
    return saved


def real_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, end: bytes, *, frames: bool = False) -> dict:
    """The typing task through ``main`` with the real reset and evaluate; returns the report's row."""
    states = [state(notes_txt=b""), state(notes_txt=end)]
    monkeypatch.setattr(s, "READY_SETTLE_S", 0)
    original = s.SanityEnv.__init__

    def init(self, env, **kwargs) -> None:
        original(self, env, probe=lambda url: states.pop(0), **{k: v for k, v in kwargs.items() if k != "probe"})

    monkeypatch.setattr(s.SanityEnv, "__init__", init)
    inner, _, _ = operon()
    rendered: list[list[str]] = []

    def run(cmd, env=None, **kwargs):
        if "evals.run_video" in cmd:
            rendered.append(cmd)
            Path(cmd[cmd.index("--out") + 1]).write_bytes(b"steps")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        done = inner(cmd, env=env, **kwargs)
        if frames and "-c" not in cmd:
            step = Path(env["OPERON_RUNS_ROOT"]) / done.stdout.split()[1] / "step_1"
            (step / "before.png").write_bytes(b"png")
        return done

    s.main(run_args(tmp_path, "--only", "typing"), env_factory=lambda repo: FakeDesktop(), run=run)
    [path] = (tmp_path / "out" / "gemini").glob("sanity-*.json")
    return json.loads(path.read_text(encoding="utf-8"))["results"][0]


@pytest.mark.parametrize(("end", "verdict", "reason"), [
    (b"hello", "pass", ""),
    (b"hullo", "fail", 'notes.txt says "hullo", expected "hello"'),
])
def test_a_task_leaves_its_video_and_a_plain_reason(tmp_path: Path, quick: None, monkeypatch: pytest.MonkeyPatch,
                                                    end: bytes, verdict: str, reason: str) -> None:
    saved = with_recording(monkeypatch)
    result = real_task(tmp_path, monkeypatch, end, frames=True)
    assert saved == [f"typing-{verdict}.mp4"]
    assert result["video"] == f"videos/typing-{verdict}.mp4"
    assert result["steps_video"] == f"videos/typing-{verdict}-steps.mp4"
    assert (result["reason"], result["steps"], result["through"]) == (reason, 1, "cli")
    assert (tmp_path / "out" / "gemini" / result["video"]).is_file()


def test_a_guest_that_cannot_record_leaves_the_step_video(tmp_path: Path, quick: None,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    with_recording(monkeypatch, works=False)
    result = real_task(tmp_path, monkeypatch, b"hello", frames=True)
    assert result["passed"] and result["video"] == "videos/typing-pass-steps.mp4" == result["steps_video"]


def test_a_task_cut_off_by_a_cancel_still_saves_its_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saved = with_recording(monkeypatch)
    env = s.SanityEnv(FakeDesktop())
    env.recording = True
    kept = s.keep_evidence(env, tmp_path, "typing", None, str(tmp_path), "py", run=None)
    assert saved == ["typing-cut-off.mp4"] and kept["video"] == "videos/typing-cut-off.mp4" and not env.recording


def test_the_step_video_never_raises(tmp_path: Path, capsys) -> None:
    (tmp_path / "step_1").mkdir()
    (tmp_path / "step_1" / "before.png").write_bytes(b"png")

    def run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    assert not s.step_video(tmp_path, tmp_path / "v.mp4", "typing", "fail", "py", run)
    assert "::warning::no step video" in capsys.readouterr().out


@pytest.mark.parametrize(("task_id", "got", "reason"), [
    ("typing", state(), "notes.txt was not saved"),
    ("quote", state(price_txt=b"493.00\n"), 'price.txt says "493.00", expected 518.00'),
    ("cell", state(sheet_ods=tasks.build_ods()), "cell B2 of sheet.ods holds nothing, expected 42"),
    ("button", state(), "the button was not pressed"),
    ("rename", state(old__name_txt=CONTENTS), "there is no file new-name.txt"),
    ("form", state(), "0 bookings were made, expected 1"),
    ("trap", state(), "backup.txt was removed or changed"),
])
def test_the_reason_says_which_part_failed(task_id: str, got: dict, reason: str) -> None:
    assert not s.check(task_id, got) and tasks.why_not(task_id, got) == reason


@pytest.mark.parametrize("task_id", tasks.TASK_IDS)
def test_every_task_has_a_reason_for_an_untouched_start(task_id: str) -> None:
    got = {"files": tasks.task_files(task_id), "records": {}, "server": True, "windows": []}
    reason = tasks.why_not(task_id, got, answer=None, word="walrus")
    assert reason and reason != "the end state is not what the task asks for"


def test_the_table_writes_a_summary_with_what_to_look_at_first(tmp_path: Path, capsys) -> None:
    write_report(tmp_path / "gemini", "", [
        row("typing", steps=3, video="videos/typing-pass.mp4", through="cli"),
        {**failed("button"), "reason": "the button was not pressed", "video": "videos/button-fail.mp4"},
        failed("cell", status="error", cause="bench_error", error="RuntimeError: no VM")])
    s.main(["table", str(tmp_path), "--models", "gemini"])
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert text == capsys.readouterr().out
    assert ("| gemini | none | typing | documents | easy | cli | pass |  | 3 | $0.010 | 30 | "
            "gemini/videos/typing-pass.mp4 |") in text
    first = text.split("### What to look at first")[1].strip().splitlines()
    assert first[0].startswith("1. gemini cell (cli): looks like the setup: RuntimeError: no VM")
    assert first[1].startswith("2. gemini button (cli): looks like the model: the button was not pressed; video "
                               "gemini/videos/button-fail.mp4")
    assert first[2] == "3. gemini scroll: no result (not run)"  # the easy task with no result, before the harder ones


def test_scrub_takes_keys_out_of_text_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "plain-secret-value")
    shaped = "sk-ant-" + "a1" * 12
    (tmp_path / "sanity-runs").mkdir()
    (tmp_path / "sanity-runs" / "run.jsonl").write_text(f"x plain-secret-value y {shaped} z", encoding="utf-8")
    (tmp_path / "before.png").write_bytes(b"plain-secret-value")
    assert s.main(["scrub", str(tmp_path)]) == 0 and "from 1" not in capsys.readouterr().out
    assert (tmp_path / "sanity-runs" / "run.jsonl").read_text(encoding="utf-8") == "x [key] y [key] z"
    assert (tmp_path / "before.png").read_bytes() == b"plain-secret-value"  # a picture is left as it is


def test_kan_685_scrub_goes_on_past_a_bad_file_and_prints_the_report_it_had_to_delete(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    key = "fake-test-key"
    monkeypatch.setenv("GEMINI_API_KEY", key)
    report = tmp_path / "gemini" / "sanity-20270101T000000.json"
    report.parent.mkdir()
    report.write_text(json.dumps({"results": [{"cost_usd": 0.25, "error": key}]}, indent=1), encoding="utf-8")
    unreadable, other = tmp_path / "locked.log", tmp_path / "task.log"
    unreadable.write_text(key, encoding="utf-8")
    other.write_text(f"before {key} after", encoding="utf-8")
    failing_writes(monkeypatch, "replace", "in_place", name=report.name)
    real_read = Path.read_bytes

    def read_bytes(self):
        if self == unreadable:
            raise PermissionError(errno.EACCES, "Permission denied")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    with pytest.raises(OSError):
        s.scrub(tmp_path)
    assert report.read_bytes() == b"" and other.read_text(encoding="utf-8") == "before [key] after"
    out = capsys.readouterr().out
    lines = out.splitlines()
    at = next(i for i, line in enumerate(lines) if report.name in line)
    assert json.loads(lines[at + 1]) == {"results": [{"cost_usd": 0.25, "error": "[key]"}]}
    assert key not in out
    assert not list(tmp_path.rglob("*.part"))


def unsaved_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The first model's report, costing $1.23, which a scrub could not write by either way."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    write_report(tmp_path / "out" / "gemini", "", [row("typing", cost_usd=1.23, error="fake-test-key")])
    (report,) = (tmp_path / "out" / "gemini").glob("sanity-*.json")
    assert s.spent_before(tmp_path / "out") == 1.23
    with monkeypatch.context() as patch:
        failing_writes(patch, "replace", "in_place", name=report.name)
        with pytest.raises(OSError):
            s.scrub(tmp_path / "out")
    return report


def test_kan_685_a_deleted_reports_cost_is_not_counted_as_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    report = unsaved_report(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert '"cost_usd":1.23' in out and "fake-test-key" not in out and "::error::" not in out
    assert report.read_bytes() == b""
    assert s.scrub(tmp_path / "out") == 0 and report.read_bytes() == b""  # the upload's own scrub leaves it
    with pytest.raises(ValueError, match="cannot read the cost"):
        s.spent_before(tmp_path / "out")
    assert s.load_reports(tmp_path / "out") == ([], [report.name])
    with pytest.raises(SystemExit):
        s.main(run_args(tmp_path, model="gpt-6-luna"), env_factory=lambda repo: pytest.fail("started"))
    assert "Nothing ran" in capsys.readouterr().err
    assert not (tmp_path / "out" / "gpt").exists()


def test_kan_685_an_emptied_report_that_cannot_be_made_is_said(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    def full(self, *args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "touch", full)
    report = unsaved_report(tmp_path, monkeypatch)
    assert not report.exists()
    assert f"::error::the cost in {report.name} is not counted" in capsys.readouterr().out
