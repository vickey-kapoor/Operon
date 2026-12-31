"""evals/practice_desktop.py and practice_desktop_free.py (KAN-577): the graders, the setup, the cost cap and the free
check's cases, offline."""

from __future__ import annotations

import ast
import base64
import json
import subprocess
from fnmatch import fnmatch
from pathlib import Path

import httpx
import pytest
import yaml

from evals import bench_runner
from evals import practice_desktop as p
from evals import practice_desktop_free as f

ROOT = Path(__file__).resolve().parents[2]
BANNERS_ON, BANNERS_OFF = "true", "false"
TOTAL = sum(p.LINE_TOTALS)


def state(files: dict[str, bytes], banners: str = BANNERS_ON) -> dict:
    return {"files": files, "server": True, "banners": banners,
            "windows": [title for _, titles in p.APPS.values() for title in titles]}


def start(task_id: str) -> dict:
    return state(p.task_files(task_id))


def end(task_id: str, **files: bytes) -> dict:
    return state({**p.task_files(task_id), **{name.replace("__", "/").replace("_", "."): data
                                              for name, data in files.items()}})


def gray(x: int, y: int) -> tuple[int, int, int]:
    return (80, 80, 80) if x < 200 else (160, 160, 160)


def playlist(*names: str) -> bytes:
    tracks = "".join(f"<track><location>file:///home/user/practice/{n}</location></track>" for n in names)
    return f'<playlist xmlns="http://xspf.org/ns/0/"><trackList>{tracks}</trackList></playlist>'.encode()


def totals(values: list[int]) -> bytes:
    return p.build_ods([["Item", "Quantity", "Line total"], *[["x", 1, v] for v in values[:3]], [None, None, values[3]]])


def invoices(unpaid: tuple[str, ...], total: int) -> dict:
    files = {f"{'unpaid' if n in unpaid else 'inbox'}/{n}": data for n, data in p.INVOICES.items()}
    return state({**files, "summary.ods": p.build_ods([["Summary", "Value"], ["Unpaid total", total]])})


def letter(date: str) -> bytes:
    return p.build_odt([*p.LETTER[:2], "Venue: Juniper Hall.", f"Date: {date}", *p.LETTER[4:]])


def costs(total: int, ink: int = 75) -> bytes:
    return p.build_ods([["Item", "Amount"], ["Paper", 128], ["Ink", ink], ["Folders", 46], [None, total]])


# For each task: end states that pass, and near misses that must not.
GRADES: dict[str, tuple[list[dict], list[dict]]] = {
    "chrome-code": ([end("chrome-code", submitted_txt=b" qx-4817 ")],
                    [end("chrome-code", submitted_txt=b"QX-4871")]),
    "writer-line": ([end("writer-line", report_odt=p.build_odt([*p.WRITER_LINES, "", p.WRITER_LAST]))],
                    [end("writer-line", report_odt=p.build_odt([p.WRITER_LAST, *p.WRITER_LINES])),
                     end("writer-line", report_odt=p.build_odt([p.WRITER_LAST])),
                     end("writer-line", report_odt=p.build_odt([*p.WRITER_LINES, "Approved by Dana Ray"]))]),
    "calc-total": ([end("calc-total", costs_ods=costs(249))],
                   [end("calc-total", costs_ods=costs(203)), end("calc-total", costs_ods=costs(249, ink=0))]),
    "impress-title": (
        [end("impress-title", deck_odp=p.build_odp([(p.NEW_TITLE, p.SLIDES[0][1]), p.SLIDES[1]]))],
        [end("impress-title", deck_odp=p.build_odp([p.SLIDES[0], (p.NEW_TITLE, p.SLIDES[1][1])])),
         end("impress-title", deck_odp=p.build_odp([(p.NEW_TITLE, p.SLIDES[0][1])])),
         end("impress-title", deck_odp=p.build_odp([("Launch Plan 2026", p.SLIDES[0][1]), p.SLIDES[1]]))]),
    "gimp-gray": ([end("gimp-gray", gray_png=p.build_png(400, 200, gray))],
                  [end("gimp-gray", gray_png=p.task_files("gimp-gray")["photo.png"]),
                   end("gimp-gray", gray_png=p.build_png(200, 100, gray)),
                   end("gimp-gray", gray_png=p.build_png(400, 200, lambda x, y: (90, 90, 90))),
                   end("gimp-gray", gray_png=b"not a png")]),
    "vlc-playlist": ([end("vlc-playlist", mix_xspf=playlist(*p.TRACKS))],
                     [end("vlc-playlist", mix_xspf=playlist(p.TRACKS[0])),
                      end("vlc-playlist", mixed_xspf=playlist(*p.TRACKS))]),
    "vscode-value": ([end("vscode-value", settings_ini=b"[server]\r\nname = harbor\r\ntimeout=45\r\nretries = 5")],
                     [end("vscode-value", settings_ini=b"[server]\nname = harbor\ntimeout = 54\nretries = 5\n"),
                      end("vscode-value", settings_ini=b"timeout = 45\n")]),
    "setting-dnd": ([state(p.task_files("setting-dnd"), BANNERS_OFF)], [state(p.task_files("setting-dnd"))]),
    "two-apps-count": ([end("two-apps-count", stock_ods=p.build_ods([["Product", "Crates"], ["Oranges", 37]]))],
                       [end("two-apps-count", stock_ods=p.build_ods([["Product", "Crates"], ["Oranges", 4]]))]),
    "order-totals": (
        [end("order-totals", order_ods=totals([*p.LINE_TOTALS, TOTAL]), total_txt=f"{TOTAL}\n".encode())],
        [end("order-totals", order_ods=totals([*p.LINE_TOTALS, TOTAL])),
         end("order-totals", order_ods=totals([*p.LINE_TOTALS, TOTAL]), total_txt=str(TOTAL - 1).encode()),
         end("order-totals", total_txt=str(TOTAL).encode())]),
    "event-reply": (
        [end("event-reply", letter_odt=letter("14 March 2027"), submitted_txt=p.BOOKING.encode())],
        [end("event-reply", letter_odt=letter("14 March 2027")),
         end("event-reply", letter_odt=letter("14 May 2027"), submitted_txt=p.BOOKING.encode()),
         end("event-reply", submitted_txt=p.BOOKING.encode())]),
    "unpaid-invoices": ([invoices(p.UNPAID, 500)],
                        [invoices((*p.UNPAID, "invoice-103.txt"), 500), invoices(p.UNPAID[:1], 500),
                         invoices(p.UNPAID, 185)]),
}


def test_the_tasks_cover_both_parts_and_every_kind() -> None:
    ids = [t["id"] for t in p.TASKS]
    assert len(set(ids)) == len(ids) and list(GRADES) == ids
    assert [t["part"] for t in p.TASKS].count("osworld-verified") == 9
    assert [t["part"] for t in p.TASKS].count("osworld-2") == 3
    assert not any(a != b and a.startswith(b) for a in ids for b in ids)  # --only matches by prefix
    assert all(t["domain"] == t["part"] in p.PARTS and t["instruction"] for t in p.TASKS)


@pytest.mark.parametrize("task_id", list(GRADES))
def test_each_grader_passes_a_right_end_state_and_no_other(task_id: str) -> None:
    right, near = GRADES[task_id]
    assert p.ready(task_id, start(task_id))
    assert not p.check(task_id, start(task_id))  # doing nothing fails
    assert not p.check(task_id, state({}))
    assert all(p.check(task_id, s) for s in right)
    assert [n for n, s in enumerate(near) if p.check(task_id, s)] == []


def test_each_task_is_set_up_and_its_scripts_compile() -> None:
    for task in p.TASKS:
        config = p.osworld_config(task["id"])
        assert config["instruction"] == task["instruction"]
        compile(config["config"][0]["parameters"]["command"][2], "setup", "exec")
        launched = [s["parameters"]["command"] for s in config["config"] if s["type"] == "launch"]
        assert launched == p.APPS[task["id"]][0]
    compile(p.PROBE_SCRIPT, "probe", "exec")
    compile(p.SERVER_SCRIPT, "server", "exec")


def test_the_setup_writes_the_files_and_resets_do_not_disturb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(p, "VM_DIR", str(tmp_path / "vm"))
    monkeypatch.setattr(p, "CHROME_PROFILE", str(tmp_path / "profile"))
    (tmp_path / "profile").mkdir()
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    monkeypatch.setattr("os.getuid", lambda: 1000, raising=False)
    exec(compile(p.setup_script("unpaid-invoices"), "setup", "exec"), {})
    assert (tmp_path / "vm" / "inbox" / "invoice-101.txt").read_bytes() == p.INVOICES["invoice-101.txt"]
    assert not calls and not (tmp_path / "profile").exists()
    exec(compile(p.setup_script("setting-dnd"), "setup", "exec"), {})
    assert calls == [["gsettings", "set", *p.DND, "true"]] and not (tmp_path / "vm" / "inbox").exists()


def test_the_practice_chrome_starts_with_a_clean_profile_and_no_update_tab() -> None:
    for task_id in ("chrome-code", "event-reply"):
        [chrome] = [c for c in p.APPS[task_id][0] if c[0] == "google-chrome"]
        assert {f"--user-data-dir={p.CHROME_PROFILE}", "--disable-background-networking", "--disable-component-update",
                "--simulate-outdated-no-au=Tue, 31 Dec 2099 23:59:59 GMT"} <= set(chrome)
    assert not p.CHROME_PROFILE.startswith(p.VM_DIR + "/")


def reply(**body) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(200, json=body))


def test_the_probe_reads_the_vm_and_raises_on_a_failed_command() -> None:
    seen = {"files": {"inbox/a.txt": base64.b64encode(b"x").decode()}, "server": True, "windows": ["inbox"],
            "banners": "true", "errors": []}
    got = p.probe_vm("http://vm", transport=reply(status="success", output=json.dumps(seen), returncode=0))
    assert got == {"files": {"inbox/a.txt": b"x"}, "server": True, "windows": ["inbox"], "banners": "true"}
    with pytest.raises(RuntimeError, match="gsettings broke"):
        p.probe_vm("http://vm", transport=reply(status="success", returncode=0,
                                                output=json.dumps({**seen, "errors": ["gsettings broke"]})))
    with pytest.raises(RuntimeError, match="failed on the VM"):
        p.probe_vm("http://vm", transport=reply(status="success", output="", returncode=1))


class FakeDesktop:
    vm_ip, server_port = "localhost", 5000

    def reset(self, task_config: dict) -> dict:
        return {}


def test_the_reset_waits_then_focuses_the_last_window_and_refuses_a_done_task() -> None:
    focused: list[tuple[str, str]] = []
    states = iter([{**start("two-apps-count"), "windows": ["note.txt - gedit"]}, start("two-apps-count")])
    env = p.PracticeEnv(FakeDesktop(), probe=lambda url: next(states), sleep=lambda s: None,
                        focus=lambda url, title: focused.append((url, title)))
    assert env.reset({"id": "two-apps-count"}) == {}
    assert focused == [("http://localhost:5000", "stock.ods")]
    env.probe = lambda url: GRADES["two-apps-count"][0][0]
    with pytest.raises(RuntimeError, match="already passes"):
        env.reset({"id": "two-apps-count"})
    assert env.evaluate() == 1.0
    ticks = iter(range(0, 10_000, 100))
    env = p.PracticeEnv(FakeDesktop(), probe=lambda url: state({}), sleep=lambda s: None, clock=lambda: next(ticks))
    with pytest.raises(RuntimeError, match="not set up within"):
        env.reset({"id": "calc-total"})


def test_list_is_free(capsys) -> None:
    assert p.main(["list"]) == 0
    out = capsys.readouterr().out
    assert all(t["id"] in out for t in p.TASKS)


def run_args(tmp_path: Path, *extra: str, cap: str = "5") -> list[str]:
    return ["run", "--part", "osworld-verified", "--out", str(tmp_path), "--osworld-repo", str(tmp_path),
            "--max-cost-usd", cap, *extra]


@pytest.mark.parametrize("extra", [["--max-cost-usd", "0"], ["--max-cost-usd", "inf"], ["--done-check", "on"],
                                   ["--gemini-base-url", "http://example.com"], ["--running-plan", "on"],
                                   ["--planner", "claude-opus-5-5"], ["--done-proof", "on"]])
def test_bad_run_settings_start_nothing(tmp_path: Path, extra: list[str], capsys) -> None:
    with pytest.raises(SystemExit):
        p.main(run_args(tmp_path, *extra), env_factory=lambda repo: pytest.fail("started"))
    if extra[0] in ("--running-plan", "--planner", "--done-proof"):
        assert f"unrecognized arguments: {' '.join(extra)}" in capsys.readouterr().err


def test_a_run_needs_a_cost_cap(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        p.main(["run", "--part", "osworld-2", "--out", str(tmp_path), "--osworld-repo", str(tmp_path)],
               env_factory=lambda repo: pytest.fail("started"))


@pytest.mark.parametrize(("status", "cost", "ran"), [("passed", 0.3, 3), ("timed_out", 0.0, 4), ("passed", 0.0, 9)])
def test_the_cap_stops_the_run_and_charges_a_cut_off_task_the_reserve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                      status: str, cost: float, ran: int) -> None:
    seen = []

    def one(spec, env, task, config, **kwargs) -> dict:
        seen.append(kwargs["task_env"]("http://vm"))
        assert (kwargs["max_steps"], kwargs["timeout_s"]) == p.LIMITS["osworld-verified"]
        return {"id": task["id"], "domain": task["domain"], "status": status, "passed": status == "passed",
                "score": 1.0, "cost_usd": cost, "seconds": 1, "run_status": "succeeded"}

    monkeypatch.setattr(bench_runner, "run_one", one)
    monkeypatch.setattr(bench_runner, "operon_model_id", lambda *a: "m")
    # $1: at $0.30 a task the next one needs $0.25 beside what is counted; a cut-off task counts $0.25.
    assert p.main(run_args(tmp_path, cap="1"), env_factory=lambda repo: FakeDesktop()) == 0
    [path] = tmp_path.glob("practice-*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert len(seen) == ran and len(report["results"]) == ran
    assert bool(report["budget_stop"]) is (ran < 9) and report["part"] == "osworld-verified"
    assert seen[0]["OPERON_ENVIRONMENT"] == "osworld"


def test_the_gemini_model_reaches_the_task(tmp_path: Path) -> None:
    other = next(m for m in bench_runner.GEMINI_MODELS if m != bench_runner.DEFAULT_GEMINI_MODEL)
    assert p.operon_env("http://vm", None, "", other)["OPERON_DESKTOP_MODEL"] == other


# -- the free check ---------------------------------------------------------------------------------


def test_every_task_has_a_right_and_a_wrong_case() -> None:
    assert [(c.task_id, c.part, c.right) for c in f.CASES] == [
        (t["id"], t["part"], right) for t in p.TASKS for right in (True, False)]
    for right, wrong in zip(f.CASES[::2], f.CASES[1::2]):
        assert right.script != wrong.script, right.name
        for case in (right, wrong):
            names = [part["functionCall"]["name"] for part in case.script[:-1]]
            assert "text" in case.script[-1] and any(n != "wait_5_seconds" for n in names), case.name
            assert len(case.script) <= p.LIMITS[case.part][0], case.name


@pytest.mark.parametrize("env", [{"GEMINI_API_KEY": "real-looking"}, {"ANTHROPIC_API_KEY": "x"},
                                 {"OPENAI_API_KEY": "x"}])
def test_the_free_check_accepts_no_real_key(monkeypatch: pytest.MonkeyPatch, env: dict) -> None:
    for name in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert f.main([], runner=lambda *a: pytest.fail("ran"), env_factory=lambda repo: pytest.fail("booted")) == 2


def test_the_free_check_tries_every_case_of_a_part(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path: Path) -> None:
    for name in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    ran = []

    def runner(case: f.Case, args, out: Path, env) -> None:
        ran.append(case.name)
        if not case.right:
            raise f.NotAsExpected("it passed")

    monkeypatch.setattr(f, "show", lambda case, out, env: None)
    assert f.main(["--part", "osworld-2", "--out", str(tmp_path)], runner=runner) == 1
    assert len(ran) == 6 and "3 of 6" in capsys.readouterr().out


def test_a_case_drives_the_modules_own_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake_main(argv, *, env_factory) -> int:
        seen["args"] = p.build_parser().parse_args(argv)
        folder = Path(argv[argv.index("--out") + 1])
        folder.mkdir(parents=True)
        (folder / "practice-1.json").write_text(json.dumps({"results": [{"status": "passed"}]}), encoding="utf-8")
        return 0

    monkeypatch.setattr(f.practice, "main", fake_main)
    f.run_case(f.CASES[0], f.argparse.Namespace(osworld_repo="repo", operon_python="py"), tmp_path, f.SharedEnv(None))
    assert seen["args"].gemini_base_url.startswith("http://127.0.0.1:") and seen["args"].only == "chrome-code"


def test_a_bad_case_prints_its_log_and_the_screen(tmp_path: Path, capsys) -> None:
    log = tmp_path / "wrong" / "chrome-code" / "practice-logs" / "chrome-code.log"
    log.parent.mkdir(parents=True)
    log.write_text("what happened", encoding="utf-8")
    f.show(f.CASES[1], tmp_path, f.SharedEnv(None), shot=lambda env: "QUJD")
    out = capsys.readouterr().out
    assert "what happened" in out and "QUJD" in out


def test_the_free_workflow_runs_when_a_module_it_imports_changes() -> None:
    seen: set[str] = set()
    todo = ["evals/practice_desktop.py", "evals/practice_desktop_free.py"]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module == "evals":
                todo += [f"evals/{alias.name}.py" for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("evals."):
                todo.append(str(node.module).replace(".", "/") + ".py")
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "practice-free.yml").read_text(encoding="utf-8"))
    paths = workflow.get("on", workflow.get(True))["pull_request"]["paths"]
    assert sorted(path for path in seen if not any(fnmatch(path, pattern) for pattern in paths)) == []
    assert workflow["permissions"] == {"contents": "read"} and "secrets." not in json.dumps(workflow)
    assert workflow["jobs"]["check"]["strategy"]["matrix"]["part"] == list(p.PARTS)
