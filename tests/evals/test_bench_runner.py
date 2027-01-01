"""KAN-403: the benchmark runners share one env builder (``evals/bench_runner.py``)."""

from __future__ import annotations

import ast
import errno
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals import bench_runner

EVALS = Path(__file__).resolve().parents[2] / "evals"

# The model settings every runner passes to "operon run". One module sets them, so a runner cannot drift.
MODEL_SETTINGS = {"OPERON_DONE_CHECK_MODEL", "OPERON_INTENT_CHECK_MODEL",
                  "OPERON_LESSON_MODEL", "OPERON_SUBTASK_PLANNER_MODEL", "OPERON_MODEL_REGISTRY", "GEMINI_API_BASE_URL", "ANTHROPIC_API_BASE_URL",
                  "OPENAI_API_BASE_URL", "OPERON_MODEL_PROFILE", "GEMINI_MODEL"}
# Every shared setting, written out: a list read from SHARED_SETTINGS could not notice one that was deleted.
SHARED_NAMES = (MODEL_SETTINGS - {"OPERON_MODEL_PROFILE", "GEMINI_MODEL"}) | {
    "PYTHONUNBUFFERED", "OPERON_AUTO_CONFIRM", "OPERON_INTENT_CHECK", "OPERON_TOOLS", "OPERON_STRUCTURE", "OPERON_STRUCTURE_READ",
    "OPERON_SHORT_CONTEXT", "OPERON_SUBTASK_PLANNER", "OPERON_RUNNING_PLAN", "OPERON_GIVE_UP_LINE", "OPERON_DONE_PROOF",
    "OPERON_EXACT_TASK",
    "OPERON_ASK_USER", "OPERON_WAIT_BEFORE_GIVING_UP", "OPERON_STUCK_MODEL", "OPERON_LESSONS", "OPERON_BROWSER_PROFILE", "OPERON_TRUST_CATEGORIES", "OPERON_BROWSER_HAR_DIR", "OPERON_BROWSER_EXTRA_HEADERS",
    "OPERON_MAX_TASK_USD", "OPERON_MAX_TASK_MINUTES", "OPERON_MAX_STEP_SECONDS", "OPERON_USE_VERTEX",
    "OPERON_CHANGE_NOTE", "OPERON_UNCHANGED_NOTE", "OPERON_BATCH_HINT", "OPERON_LOOP_FLAG",
    "OPERON_KEEP_SCREENSHOTS", "OPERON_FRESH_LOOK",
    "OPERON_DESKTOP_THINKING", "OPERON_BROWSER_THINKING", "OPERON_ZOOM", "OPERON_ZOOM_MIN_SIDE", "OPERON_ZOOM_FACTOR",
    "OPERON_CLAUDE_ZOOM", "OPERON_SMART_CAPTURE", "OPERON_GEMINI_SAFETY", "OPERON_SETTLE_DETECT", "OPERON_CLICK_TEXT",
    "OPERON_SECRETS"}


def _settings_set_in(tree: ast.AST, names: set[str]) -> set[str]:
    """Which of ``names`` are written as a dict key, by subscript, by setdefault() or as a keyword of dict()/update()."""
    found: list[object] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            found += [key.value for key in node.keys if isinstance(key, ast.Constant)]
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            if isinstance(node.slice, ast.Constant):
                found.append(node.slice.value)
        elif isinstance(node, ast.Call):
            found += [keyword.arg for keyword in node.keywords]
            if isinstance(node.func, ast.Attribute) and node.func.attr == "setdefault" and node.args:
                found += [arg.value for arg in node.args[:1] if isinstance(arg, ast.Constant)]
    return names & set(found)


def test_only_bench_runner_sets_the_shared_model_settings() -> None:
    trees = {path.relative_to(EVALS).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
             for path in sorted(EVALS.rglob("*.py"))}
    found = {name: sorted(_settings_set_in(tree, MODEL_SETTINGS)) for name, tree in trees.items()}
    copies = {name: names for name, names in found.items() if names and name != "bench_runner.py"}
    assert not copies, f"set these in evals/bench_runner.py instead: {copies}"
    assert set(found.get("bench_runner.py", [])) == MODEL_SETTINGS
    # The offline evals switch the intent check themselves (free, scripted); every other module leaves it to this one.
    offline = {"harness.py", "scenarios.py", "replay.py"}
    setters = {name for name, tree in trees.items() if _settings_set_in(tree, {"OPERON_INTENT_CHECK"})}
    assert setters - offline == {"bench_runner.py"}


def test_the_settings_guard_sees_the_usual_ways_to_write_one() -> None:
    for code in ('env = {"GEMINI_MODEL": "x"}', 'env["GEMINI_MODEL"] = "x"', 'env.update(GEMINI_MODEL="x")',
                 'env.setdefault("GEMINI_MODEL", "x")'):
        assert _settings_set_in(ast.parse(code), MODEL_SETTINGS) == {"GEMINI_MODEL"}, code
    assert not _settings_set_in(ast.parse('x = env.get("GEMINI_MODEL")'), MODEL_SETTINGS)


def _runner_envs() -> dict[str, dict[str, str]]:
    from evals import mind2web, osworld, vpi_bench, waa, webarena, webgames

    return {"osworld": osworld.operon_env("http://vm:5000", "/runs"),
            "waa": waa.waa_env("http://vm:5000", "/runs"),
            "mind2web": mind2web.operon_env("/runs"),
            "webarena": webarena.task_env("/runs", Path("har")),
            "webgames": webgames.operon_env("/runs"),
            "vpi_bench": vpi_bench.task_env("/runs")}


def test_no_other_benchmark_takes_the_shells_give_up_line(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals import osworld_full

    monkeypatch.setenv("OPERON_GIVE_UP_LINE", "on")
    for name, env in _runner_envs().items():
        assert env["OPERON_GIVE_UP_LINE"] == "off", name
    monkeypatch.setenv("OPERON_GIVE_UP_LINE", "off")
    assert osworld_full.operon_env("http://vm:5000")["OPERON_GIVE_UP_LINE"] == "on"


def test_every_benchmark_turns_the_task_limits_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-550: benchmarks keep their own limits, whatever the shell holds."""
    from evals import bench_runner, osworld_full, osworld_v2, sanity

    limits = ("OPERON_MAX_TASK_USD", "OPERON_MAX_TASK_MINUTES", "OPERON_MAX_STEP_SECONDS")
    for name in limits:
        monkeypatch.setenv(name, "7")
    envs = {**_runner_envs(), "sanity": sanity.operon_env("http://vm:5000", "/runs", ""),
            "osworld_full": osworld_full.operon_env("http://vm:5000"),
            "osworld_v2": bench_runner.desktop_env(osworld_v2.SPEC, "http://vm:5000", "/runs")}
    for runner, env in envs.items():
        assert [env[name] for name in limits] == ["0", "0", "0"], runner


def _every_runner_env() -> dict[str, dict[str, str]]:
    """``_runner_envs`` and the runners with their own way to build one."""
    from evals import (
        bench_runner,
        osworld_full,
        osworld_v2,
        practice_desktop,
        run_room_live,
        sanity,
    )

    return {**_runner_envs(), "sanity": sanity.operon_env("http://vm:5000", "/runs", ""),
            "sanity app": sanity.operon_env("", "/runs", "", kind="browser"),
            "osworld_full": osworld_full.operon_env("http://vm:5000"),
            "osworld_v2": bench_runner.desktop_env(osworld_v2.SPEC, "http://vm:5000", "/runs"),
            "practice_desktop": practice_desktop.operon_env("http://vm:5000", "/runs", ""),
            "run_room_live": run_room_live.server_env("gemini", Path("work"), "fake-test-key")}


def test_no_benchmark_takes_vertex_or_a_model_input_switch_from_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-417: a task goes to Vertex, or gets extra text or fewer screenshots, only if its runner says so."""
    from operon.core.settings import Settings

    off = {"OPERON_USE_VERTEX": "off", "OPERON_CHANGE_NOTE": "off", "OPERON_UNCHANGED_NOTE": "off", "OPERON_BATCH_HINT": "off", "OPERON_LOOP_FLAG": "off",
           "OPERON_KEEP_SCREENSHOTS": "0"}
    for name in off:
        monkeypatch.setenv(name, "7" if name == "OPERON_KEEP_SCREENSHOTS" else "true")
    for runner, env in _every_runner_env().items():
        assert {name: env.get(name) for name in off} == off, runner
        settings = Settings.from_env(env)
        assert not settings.use_vertex and settings.keep_screenshots == 0, runner


def test_no_benchmark_takes_thinking_zoom_or_the_other_model_settings_from_the_shell(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-638: each is pinned at Operon's own default, and a browser runner's window size too."""
    from evals import run_room_live
    from operon.core.settings import Settings

    pinned = {"OPERON_DESKTOP_THINKING": ("high", "low"), "OPERON_BROWSER_THINKING": ("high", "low"),
              "OPERON_ZOOM": ("always", "dense"), "OPERON_ZOOM_MIN_SIDE": ("1", "2000"),
              "OPERON_ZOOM_FACTOR": ("5", "2.0"), "OPERON_CLAUDE_ZOOM": ("on", "off"),
              "OPERON_SMART_CAPTURE": ("on", "off"), "OPERON_GEMINI_SAFETY": ("high_only", "default"),
              "OPERON_SETTLE_DETECT": ("on", "off"), "OPERON_CLICK_TEXT": ("on", "off"),
              "OPERON_SECRETS": ("on", "off")}
    sizes = ("BROWSER_WIDTH", "BROWSER_HEIGHT")
    for name, (shell, _) in pinned.items():
        monkeypatch.setenv(name, shell)
    for name in sizes:
        monkeypatch.setenv(name, "640")
    fields = [field for field, name in Settings.env_names().items() if name in pinned]
    defaults = Settings.from_env({})
    envs = _every_runner_env()
    for runner, env in envs.items():
        assert {name: env.get(name) for name in pinned} == {n: value for n, (_, value) in pinned.items()}, runner
        settings = Settings.from_env(env)
        assert [getattr(settings, f) for f in fields] == [getattr(defaults, f) for f in fields], runner
    for runner in ("mind2web", "webarena", "webgames", "sanity app"):
        assert [envs[runner][name] for name in sizes] == ["1920", "1080"], runner
        settings = Settings.from_env(envs[runner])
        assert (settings.browser_width, settings.browser_height) == (defaults.browser_width, defaults.browser_height)
    assert tuple(int(envs["run_room_live"][name]) for name in sizes) == run_room_live.SCREEN


def test_one_new_shared_setting_reaches_every_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals import bench_runner

    monkeypatch.setitem(bench_runner.SHARED_SETTINGS, "OPERON_KAN_403_SENTINEL", "set")
    for name, env in _runner_envs().items():
        assert env.get("OPERON_KAN_403_SENTINEL") == "set", name


def test_no_shared_setting_is_taken_from_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    from evals import bench_runner

    assert set(bench_runner.SHARED_SETTINGS) == SHARED_NAMES
    junk = "junk-from-the-shell"
    names = SHARED_NAMES | MODEL_SETTINGS | {"OPERON_DONE_CHECK"}
    for name in names:
        monkeypatch.setenv(name, junk)
    for runner, env in _runner_envs().items():
        assert {name for name in names if env.get(name, junk) == junk} == set(), runner


@pytest.mark.parametrize("runner, floor, settle", [("osworld", 200_000, 20.0), ("waa", 30_000, 5.0)])
def test_each_runner_keeps_its_own_desktop_size_and_settle_wait(
        monkeypatch: pytest.MonkeyPatch, runner: str, floor: int, settle: float) -> None:
    from evals import bench_runner

    floors: list[int] = []
    waits: list[float] = []
    monkeypatch.setattr(bench_runner.time, "sleep", waits.append)
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, *, min_bytes: floors.append(min_bytes) or True)
    monkeypatch.setattr(bench_runner, "run_cost", lambda run_id, runs_root=None: 0.0)
    env = SimpleNamespace(vm_ip="10.1.1.1", server_port=5000, reset=lambda task_config: {}, evaluate=lambda: 1.0)
    where = {"url": "http://10.1.1.1:5000"} if runner == "waa" else {}
    importlib.import_module(f"evals.{runner}").run_one(
        env, {"domain": "os", "id": "abc", "instruction": "x"}, {}, **where, max_steps=5, timeout_s=9,
        run=lambda *a, **k: SimpleNamespace(stdout="", stderr="", returncode=0))
    assert (floors, waits) == ([floor], [settle])


@pytest.mark.parametrize("module, name, password", [
    ("osworld", "SPEC", "password"), ("osworld_full", "SPEC", "password"),
    ("osworld_v2", "SPEC", "osworld-public-evaluation"), ("waa", "SPEC", ""), ("sanity", "SPEC", ""),
    ("sanity", "APP_SPEC", ""), ("practice_desktop", "SPEC", "")])
def test_kan_540_only_osworld_tasks_end_with_the_vm_password(monkeypatch: pytest.MonkeyPatch, module: str, name: str,
                                                              password: str) -> None:
    from evals import bench_runner

    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs) -> SimpleNamespace:
        commands.append(command)
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    env = SimpleNamespace(reset=lambda task_config: {}, evaluate=lambda: 1.0)
    bench_runner.run_one(getattr(importlib.import_module(f"evals.{module}"), name), env,
                         {"domain": "os", "id": "abc", "instruction": "Do the task."}, {}, url=lambda: "http://10.1.1.1:5000",
                         task_env=lambda url: {}, max_steps=5, timeout_s=9, python=None, runs_root=None, settle_s=0.0,
                         logs_dir=None, run=run)
    line = f"My computer's password is '{password}', feel free to use it when you need sudo rights."
    assert [c[-1] for c in commands] == [f"Do the task.\n{line}" if password else "Do the task."]
    if not password:
        assert "password" not in commands[0][-1]


def full_disk_report(monkeypatch: pytest.MonkeyPatch, prefix: str) -> None:
    """Writing a ``prefix`` report that holds a result leaves half behind and raises, as on a full disk."""
    real = Path.write_text

    def write(self, text, *args, **kwargs):
        if self.name.startswith(f".{prefix}") and '"results": [\n' in text:
            real(self, text[: len(text) // 2], *args, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write)


def printed_report(out: str) -> dict:
    """The line of scores and costs after the ``::error::`` of a report that could not be saved."""
    lines = out.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("::error::the report could not be saved"))
    return json.loads(lines[at + 1])


def test_kan_685_a_suite_report_that_cannot_be_saved_prints_its_costs_and_closes_the_env(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    spec = SimpleNamespace(prog="osworld", benchmark="b", title="t", hybrid=False, planning=False, exact_task=False,
                           client_password="")
    args = SimpleNamespace(out=str(tmp_path), done_check="off", model="openai-computer-use", gemini_model="",
                           max_cost_usd=0.0)
    closed, after = [], []
    env = SimpleNamespace(close=lambda: closed.append(True))
    row = {"id": "1", "domain": "d", "passed": True, "score": 1.0, "cost_usd": 0.5, "seconds": 3, "status": "passed",
           "error": "secret-text", "note": "secret-text", "app_checks": {"starts": {"ok": True, "why": "secret-text"}}}
    full_disk_report(monkeypatch, "osworld")
    with pytest.raises(OSError, match="No space"):
        bench_runner.run_suite(spec, args, [{"domain": "d", "id": "1"}], suite_size=1, model_id=None,
                               env_factory=lambda: env, run_task=lambda *a, **k: dict(row),
                               after_run=lambda *a: after.append(True))
    out = capsys.readouterr().out
    assert closed == [True] and after == [True] and "PASS d 1" in out
    kept = printed_report(out)
    assert kept["summary"]["cost_usd"] == 0.5 and kept["results"][0]["score"] == 1.0
    assert kept["results"][0]["app_checks"] == {"starts": True}
    assert "secret-text" not in json.dumps(kept)
    assert not list(tmp_path.glob(".*.tmp"))


def test_kan_685_the_env_is_closed_when_the_end_of_run_extras_cannot_write(tmp_path: Path) -> None:
    spec = SimpleNamespace(prog="osworld", benchmark="b", title="t", hybrid=False, planning=False, exact_task=False,
                           client_password="")
    args = SimpleNamespace(out=str(tmp_path), done_check="off", model="openai-computer-use", gemini_model="",
                           max_cost_usd=0.0)
    closed = []

    def after_run(*args) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(OSError):
        bench_runner.run_suite(spec, args, [], suite_size=0, model_id=None,
                               env_factory=lambda: SimpleNamespace(close=lambda: closed.append(True)),
                               run_task=None, after_run=after_run)
    assert closed == [True]


def test_kan_685_a_bad_out_folder_starts_no_machine(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("", encoding="utf-8")
    spec = SimpleNamespace(prog="osworld")
    args = SimpleNamespace(out=str(tmp_path / "file" / "out"), done_check="off")
    started = []
    with pytest.raises(OSError):
        bench_runner.run_suite(spec, args, [], suite_size=0, model_id=None, env_factory=lambda: started.append(True),
                               run_task=None)
    assert started == []
