"""OSWorld provider, executor and runner (KAN-169): no VM, no network, no model."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from evals import bench_runner, osworld
from operon.agent.done_proof import check_done, read_rows
from operon.core.key_names import KNOWN_KEYS, UNKNOWN_KEY_MESSAGE, unknown_key_message
from operon.core.settings import get_settings
from operon.environments.osworld import (
    _TYPE_BUDGET_S,
    OSWorldExecutor,
    OSWorldProvider,
    region_mean,
    snippets_for_pieces,
    type_pieces,
)
from operon.environments.registry import get_provider, provider_names
from operon.models.common import FailureCategory
from operon.models.policy import ActionType, AgentAction
from tests.fixtures.fake_x import FakeX


def pyautogui_snippets(action, keep_spans=()):
    """The production path: cut the TYPE text with ``type_pieces``, then build its commands."""
    pieces = type_pieces(action.text or "", keep_spans=keep_spans) if action.action_type is ActionType.TYPE else None
    return snippets_for_pieces(action, pieces)


def _snippet(action):
    """All of an action's commands as one script, or None when it needs no input."""
    snippets = pyautogui_snippets(action)
    return None if snippets is None else "\n".join(snippets)


def test_registered_and_linux():
    assert "osworld" in provider_names()
    assert get_provider("osworld").platform() == "linux"


def test_check_needs_url(monkeypatch):
    monkeypatch.delenv("OPERON_OSWORLD_URL", raising=False)
    result = OSWorldProvider(url="").check()
    assert not result.ok and "OPERON_OSWORLD_URL" in result.problems[0]


def test_setting_read(monkeypatch):
    monkeypatch.setenv("OPERON_OSWORLD_URL", " http://10.0.0.5:5000 ")
    assert get_settings().osworld_url == "http://10.0.0.5:5000"


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (AgentAction(action_type=ActionType.CLICK, x=10, y=20), "pyautogui.click(10, 20)"),
        (AgentAction(action_type=ActionType.RIGHT_CLICK, x=1, y=2), "pyautogui.rightClick(1, 2)"),
        (AgentAction(action_type=ActionType.HOTKEY, key="Control+A"), "_platform = getattr(pyautogui, 'platformModule', None)\n"
         "_mapping = getattr(_platform, 'keyboardMapping', None)\n"
         "_x11 = getattr(_platform, '__name__', '').endswith('_pyautogui_x11')\n"
         "_unknown = [_k for _k in ['ctrl', 'a'] if _k not in pyautogui.KEYBOARD_KEYS or (_mapping is not None and (_mapping.get(_k) is None or (_x11 and _mapping.get(_k) == 0)))]\n"
         f"if _unknown: raise SystemExit({UNKNOWN_KEY_MESSAGE!r}.format(', '.join(_unknown), 'Control+A'))\n"
         "pyautogui.hotkey('ctrl', 'a')"),
        (AgentAction(action_type=ActionType.PRESS_KEY, key="Return"), "_platform = getattr(pyautogui, 'platformModule', None)\n"
         "_mapping = getattr(_platform, 'keyboardMapping', None)\n"
         "_x11 = getattr(_platform, '__name__', '').endswith('_pyautogui_x11')\n"
         "_unknown = [_k for _k in ['enter'] if _k not in pyautogui.KEYBOARD_KEYS or (_mapping is not None and (_mapping.get(_k) is None or (_x11 and _mapping.get(_k) == 0)))]\n"
         f"if _unknown: raise SystemExit({UNKNOWN_KEY_MESSAGE!r}.format(', '.join(_unknown), 'Return'))\n"
         "pyautogui.press('enter')"),
        (AgentAction(action_type=ActionType.SCROLL, x=5, y=6, scroll_amount=-300),
         "import time\nfor _ in range(2):\n    pyautogui.scroll(-1, x=5, y=6, _pause=False)\n    time.sleep(0.03)\n"
         "pyautogui.scroll(-1, x=5, y=6)"),
        (AgentAction(action_type=ActionType.SCROLL, x=5, y=6, scroll_amount=30), "pyautogui.scroll(1, x=5, y=6)"),
        (AgentAction(action_type=ActionType.SCROLL, x=5, y=6, scroll_amount=200, horizontal=True),
         "import time\nfor _ in range(1):\n    pyautogui.hscroll(1, x=5, y=6, _pause=False)\n    time.sleep(0.03)\n"
         "pyautogui.hscroll(1, x=5, y=6)"),
    ],
)
def test_snippets(action, expected):
    assert _snippet(action) == expected


def test_a_shift_click_snippet_holds_the_keys_and_releases_them_in_finally():
    snippet = _snippet(AgentAction(action_type=ActionType.CLICK, x=10, y=20, modifiers=["Control", "Shift"]))

    assert snippet.splitlines()[2:] == [
        "_held = []",
        "try:",
        "    _held.append('ctrl'); pyautogui.keyDown('ctrl')",
        "    _held.append('shift'); pyautogui.keyDown('shift')",
        "    pyautogui.click(10, 20)",
        "finally:",
        "    if 'ctrl' not in _held and ('win' in _held or 'alt' in _held):",
        "        try:",
        "            try: pyautogui.keyDown('ctrl')",
        "            finally:",
        "                try: pyautogui.keyUp('ctrl')",
        "                except Exception: pass",
        "        except Exception: pass",
        "    for _k in reversed(_held):",
        "        try: pyautogui.keyUp(_k)",
        "        except Exception: pass",
    ]


def _run_on_fake_vm(snippet: str, *, fail: bool = False, fail_key: str | None = None) -> list[str]:
    calls: list[str] = []

    def record(name):
        def call(*args, **kwargs):
            calls.append(f"{name}{args}")
            if name == "keyDown" and args and args[0] == fail_key:
                raise RuntimeError("X display gone")
            if fail and name in ("click", "scroll"):
                raise RuntimeError("X display gone")
        return call

    fake = SimpleNamespace(KEYBOARD_KEYS=["ctrl", "shift", "alt", "win", "f4"],
                           **{n: record(n) for n in ("keyDown", "keyUp", "click", "scroll")})
    try:
        exec(snippet, {"pyautogui": fake})  # our own snippet against a fake pyautogui
    except (RuntimeError, SystemExit):
        pass
    return calls


def test_a_ctrl_scroll_snippet_runs_the_wheel_with_ctrl_held():
    snippet = _snippet(
        AgentAction(action_type=ActionType.SCROLL, x=5, y=6, scroll_amount=-300, modifiers=["Control"]))

    assert _run_on_fake_vm(snippet) == ["keyDown('ctrl',)", *["scroll(-1,)"] * 3, "keyUp('ctrl',)"]


@pytest.mark.parametrize("pixels, notch", [(800, 1), (-800, -1)])
@pytest.mark.parametrize("name", ["scroll", "hscroll"])
def test_linux_wheel_clicks_are_sent_one_at_a_time_with_a_pause(monkeypatch, name, pixels, notch):
    """KAN-463: wheel clicks sent back to back can lose one while the window manager activates the window."""
    import time
    from unittest.mock import MagicMock, call

    from operon.executor import desktop

    log = MagicMock()
    monkeypatch.setattr(time, "sleep", log.sleep)
    exec(_snippet(AgentAction(action_type=ActionType.SCROLL, x=5, y=6, scroll_amount=pixels,
                              horizontal=name == "hscroll")), {"pyautogui": log})

    pause = call.sleep(desktop._NOTCH_GAP_S)  # the same pause as on the desktop (KAN-451)
    turn = getattr(call, name)
    assert log.mock_calls == [*[turn(notch, x=5, y=6, _pause=False), pause] * 7, turn(notch, x=5, y=6)]


def test_a_failed_click_snippet_still_releases_its_keys():
    snippet = _snippet(AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["Shift"]))

    assert _run_on_fake_vm(snippet, fail=True) == ["keyDown('shift',)", "click(1, 2)", "keyUp('shift',)"]


def test_a_failed_second_keydown_still_releases_the_first_key():
    snippet = _snippet(
        AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["Control", "Shift"]))

    # The second key is recorded before its keyDown, so a keyDown that raised half-way is released too.
    assert _run_on_fake_vm(snippet, fail_key="shift") == [
        "keyDown('ctrl',)", "keyDown('shift',)", "keyUp('shift',)", "keyUp('ctrl',)"]


def test_a_mask_key_whose_press_failed_halfway_is_still_released_on_the_vm():
    snippet = _snippet(AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["alt"]))

    # keyDown('ctrl') (the mask tap before alt is released) raises after the key went down.
    calls = _run_on_fake_vm(snippet, fail_key="ctrl")

    assert calls == ["keyDown('alt',)", "click(1, 2)", "keyDown('ctrl',)", "keyUp('ctrl',)", "keyUp('alt',)"]


def test_a_key_that_is_no_modifier_cannot_even_build_a_snippet():
    with pytest.raises(ValueError, match="hyper"):
        _snippet(AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["hyper"]))


def test_the_snippet_checks_its_keys_against_the_four_modifiers_not_pyautogui_keys():
    snippet = _snippet(AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["alt"]))
    # A real pyautogui has f4 in KEYBOARD_KEYS, so a check against that list would let it through.
    tampered = snippet.replace("for _k in ['alt']", "for _k in ['f4']").replace("_held.append('alt'); pyautogui.keyDown('alt')", "_held.append('f4'); pyautogui.keyDown('f4')")
    assert "'f4'" in tampered

    assert _run_on_fake_vm(tampered) == []  # no keyDown, no click: the snippet stops first


def test_type_clicks_clears_and_enters():
    snippet = _snippet(AgentAction(
        action_type=ActionType.TYPE, x=3, y=4, text="hi", clear_before_typing=True, press_enter=True))
    # KAN-323: selecting all must not send Delete or Backspace before typing.
    assert snippet.splitlines() == [
        "pyautogui.click(3, 4)",
        "pyautogui.hotkey('ctrl', 'a')",
        "pyautogui.write('hi', interval=0.02)",
        "pyautogui.press('enter')",
    ]


def _executor(handler, tmp_path):
    return OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                           post_action_wait_s=0)


def _tiny_png() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (1, 2, 3)).save(buf, format="PNG")
    return buf.getvalue()


def test_a_500_from_the_vm_screenshot_is_an_environment_error(tmp_path, monkeypatch):
    """KAN-369: the VM's own server failing is EnvironmentUnavailableError, labelled environment_error.
    capture() retries first (KAN-370), so its pauses are skipped here."""
    import operon.environments.osworld as osworld_module
    from operon.agent.failure_cause import cause_of_error
    from operon.environments.base import EnvironmentUnavailableError
    from operon.models.common import RunFailureCause

    async def no_sleep(seconds):
        return None

    monkeypatch.setattr(osworld_module.asyncio, "sleep", no_sleep)

    def handler(request):
        return httpx.Response(500, text="boom")

    executor = _executor(handler, tmp_path)
    for call in (executor.capture, executor.peek_frame):
        with pytest.raises(EnvironmentUnavailableError, match="OSWorld VM screenshot failed: HTTP 500") as info:
            asyncio.run(call())
        assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
        assert cause_of_error(info.value) is RunFailureCause.ENVIRONMENT_ERROR


def test_a_connect_error_on_the_vm_screenshot_is_an_environment_error(tmp_path, monkeypatch):
    import operon.environments.osworld as osworld_module
    from operon.environments.base import EnvironmentUnavailableError

    async def no_sleep(seconds):
        return None

    monkeypatch.setattr(osworld_module.asyncio, "sleep", no_sleep)

    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(EnvironmentUnavailableError, match="ConnectError"):
        asyncio.run(_executor(handler, tmp_path).capture())


def test_a_good_vm_screenshot_still_captures(tmp_path):
    png = _tiny_png()
    frame = asyncio.run(_executor(lambda request: httpx.Response(200, content=png), tmp_path).capture())
    assert (frame.width, frame.height) == (8, 8)


def test_execute_posts_python_to_vm(tmp_path):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_executor(handler, tmp_path).execute(
        AgentAction(action_type=ActionType.CLICK, x=7, y=8)))
    assert result.success
    assert seen["command"][:2] == ["python3", "-c"] and "pyautogui.click(7, 8)" in seen["command"][2]


def _execute_pointer_action(tmp_path, action):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/screenshot":
            return httpx.Response(404)
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_executor(handler, tmp_path).execute(action))
    return result, seen["command"][2]


def test_drag_command_matches_windows_gesture(tmp_path):
    action = AgentAction(action_type=ActionType.DRAG, x=10, y=20, x_end=30, y_end=40)
    result, code = _execute_pointer_action(tmp_path, action)
    assert result.success
    assert code.splitlines()[1:] == [
        "import time",
        "pyautogui.moveTo(10, 20)",
        "time.sleep(0.15)",
        "try:",
        "    pyautogui.mouseDown()",
        "    time.sleep(0.1)",
        "    pyautogui.moveTo(30, 40, duration=0.6)",
        "    time.sleep(0.1)",
        "finally:",
        "    pyautogui.mouseUp()",
        "time.sleep(0.3)",
    ]


def test_type_command_folds_crlf_but_preserves_blank_lines(tmp_path):
    scripts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/screenshot":
            return httpx.Response(404)
        scripts.append(json.loads(request.content)["command"][2])
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = _executor(handler, tmp_path)
    for original, expected in (("a\r\nb", "a\nb"), ("a\n\nb", "a\n\nb")):
        action = AgentAction(action_type=ActionType.TYPE, text=original)
        result = asyncio.run(executor.execute(action))
        assert result.success
        assert scripts[-1].splitlines()[1:] == [f"pyautogui.write({expected!r}, interval=0.02)"]
        assert action.text == original
        assert result.action.text == original


def test_vm_error_is_a_failed_action(tmp_path):
    handler = lambda request: httpx.Response(200, json={"status": "error", "returncode": 1})  # noqa: E731
    result = asyncio.run(_executor(handler, tmp_path).execute(AgentAction(action_type=ActionType.CLICK, x=1, y=1)))
    assert not result.success


def test_unreachable_vm_is_a_failed_action(tmp_path):
    def handler(request):
        raise httpx.ConnectError("down")

    result = asyncio.run(_executor(handler, tmp_path).execute(AgentAction(action_type=ActionType.CLICK, x=1, y=1)))
    assert not result.success and "unreachable" in result.detail


def test_capture_reads_png_size(tmp_path):
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 32)).save(buffer, "PNG")
    frame = asyncio.run(_executor(lambda r: httpx.Response(200, content=buffer.getvalue()), tmp_path).capture())
    assert (frame.width, frame.height) == (64, 32)


# ── runner ────────────────────────────────────────────────────────

def test_subset_is_fixed_and_valid():
    tasks = osworld.load_subset()
    assert len(tasks) == 25 and len({t["id"] for t in tasks}) == 25
    assert not any(t["domain"] == "thunderbird" for t in tasks)


def test_parse_run_id():
    assert bench_runner.parse_run_id("x\nRun 1a2b3c4d-1111-2222-3333-444455556666 started: desktop, auto mode") \
        == "1a2b3c4d-1111-2222-3333-444455556666"
    assert bench_runner.parse_run_id("nothing") is None


def test_run_one_scores_with_osworld_not_operon(monkeypatch):
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner, "run_cost", lambda run_id, runs_root=None: 0.12)
    env = SimpleNamespace(vm_ip="10.1.1.1", server_port=5000, reset=lambda task_config: None, evaluate=lambda: 1.0)
    calls = {}

    def fake_run(cmd, env, **kw):
        calls["env"] = env
        return SimpleNamespace(stdout="Run deadbeef0 started: x", stderr="", returncode=1)

    result = osworld.run_one(env, {"domain": "os", "id": "abc", "instruction": "do it"}, {}, max_steps=5,
                             timeout_s=9, settle_s=0, run=fake_run)
    assert result["passed"] and result["cost_usd"] == 0.12  # operon exit 1 does not matter
    assert calls["env"]["OPERON_OSWORLD_URL"] == "http://10.1.1.1:5000"
    assert "OPERON_HARNESS_PROFILE" not in calls["env"] and calls["env"]["OPERON_AUTO_CONFIRM"] == "on"


def test_run_one_waits_for_apps_to_settle_before_the_checker_runs(monkeypatch):
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner, "run_cost", lambda run_id, runs_root=None: 0.0)
    order: list[object] = []
    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: order.append(("sleep", s)))
    env = SimpleNamespace(vm_ip="10.1.1.1", server_port=5000, reset=lambda task_config: None,
                          evaluate=lambda: order.append("evaluate") or 1.0)
    osworld.run_one(env, {"domain": "chrome", "id": "abc", "instruction": "x"}, {}, max_steps=5, timeout_s=9,
                    run=lambda *a, **k: SimpleNamespace(stdout="", stderr="", returncode=0))
    assert order == [("sleep", osworld.EVALUATE_SETTLE_S), "evaluate"] and osworld.EVALUATE_SETTLE_S == 20.0


def test_summarize():
    s = bench_runner.summarize([
        {"domain": "os", "passed": True, "cost_usd": 0.1},
        {"domain": "os", "passed": False, "cost_usd": 0.2, "status": "error"},
        {"domain": "vlc", "passed": True, "cost_usd": 0.0, "status": "passed"},
        {"domain": "vlc", "passed": False, "cost_usd": 0.0, "status": "timed_out"},
    ])
    assert s["errors"] == 1 and s["timed_out"] == 1
    s = bench_runner.summarize([
        {"domain": "os", "passed": True, "cost_usd": 0.1},
        {"domain": "os", "passed": False, "cost_usd": 0.2},
        {"domain": "vlc", "passed": True, "cost_usd": 0.0},
    ])
    assert s["errors"] == 0 and s["passed"] == 2 and s["by_domain"] == {"os": "1/2", "vlc": "1/1"} and s["cost_usd"] == 0.3


def test_wait_for_desktop_polls_until_drawn(monkeypatch):
    sizes = iter([9_000, 9_000, 1_600_000])
    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(bench_runner.httpx if hasattr(bench_runner, "httpx") else __import__("httpx"), "get",
                        lambda *a, **k: SimpleNamespace(status_code=200, content=b"x" * next(sizes)))
    assert bench_runner.wait_for_desktop("http://vm:5000")


def test_run_cost_reads_usage_files_without_operon(tmp_path):
    step = tmp_path / "r1" / "step_1"
    step.mkdir(parents=True)
    (step / "policy_usage.json").write_text('{"estimated_cost_usd": 0.05}')
    (tmp_path / "r1" / "planner_usage.json").write_text('{"estimated_cost_usd": 0.02}')
    assert bench_runner.run_cost("r1", tmp_path) == pytest.approx(0.07)
    assert bench_runner.run_cost(None, tmp_path) == 0.0 and bench_runner.run_cost("missing", tmp_path) == 0.0


def test_command_uses_given_python():
    assert bench_runner.operon_command(osworld.SPEC, "x", 5, "/venv/bin/python")[0] == "/venv/bin/python"


# ── Codex review findings (PR #299) ───────────────────────────────

def _png(color=(255, 255, 255), noisy=False) -> bytes:
    import io
    import random

    from PIL import Image

    image = Image.new("RGB", (400, 300), color)
    if noisy:
        rnd = random.Random(1)
        image.putdata([(rnd.randrange(256),) * 3 for _ in range(400 * 300)])
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def test_visual_servo_refuses_a_click_on_a_blank_region(tmp_path):
    posted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=_png())
        posted.append(1)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_executor(handler, tmp_path).execute(AgentAction(action_type=ActionType.CLICK, x=200, y=150)))
    assert not result.success and "visual servo" in result.detail and posted == []


@pytest.mark.parametrize("noisy, ok", [(False, False), (True, True)])
def test_visual_servo_gates_a_drag_start(tmp_path, noisy, ok):
    """KAN-174: a drag's start point gets the same servo as a click."""
    posted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=_png(noisy=noisy))
        posted.append(1)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_executor(handler, tmp_path).execute(
        AgentAction(action_type=ActionType.DRAG, x=200, y=150, x_end=50, y_end=50)))
    assert result.success is ok
    if ok:
        assert posted
    else:
        assert "visual servo" in result.detail and posted == []


def test_visual_servo_allows_content_and_does_not_skip_an_input_zone_flag(tmp_path):
    posted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=_png(noisy=True))
        posted.append(1)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    assert asyncio.run(_executor(handler, tmp_path).execute(
        AgentAction(action_type=ActionType.CLICK, x=200, y=150))).success

    blank = lambda request: (httpx.Response(200, content=_png()) if request.method == "GET"  # noqa: E731
                             else httpx.Response(200, json={"status": "success", "returncode": 0}))
    blank_click = asyncio.run(_executor(blank, tmp_path).execute(
        AgentAction(action_type=ActionType.CLICK, x=200, y=150, is_input_zone=True)))
    assert not blank_click.success and "visual servo" in blank_click.detail


def _screens(*pngs):
    """A VM whose /screenshot answers each PNG in turn (the last repeats); input is recorded."""
    shots = list(pngs)
    posted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=shots.pop(0) if len(shots) > 1 else shots[0])
        posted.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    return handler, posted


def test_type_into_an_empty_editor_is_not_refused(tmp_path):
    """KAN-293: typing is not servo-gated (as on DesktopExecutor): an empty document is blank."""
    handler, posted = _screens(_png())
    executor = _executor(handler, tmp_path)
    asyncio.run(executor.capture())
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.TYPE, text="hello", x=200, y=150)))
    assert result.success and posted


def test_type_with_no_screenshot_seen_is_not_refused(tmp_path):
    handler, posted = _screens(_png())
    result = asyncio.run(_executor(handler, tmp_path).execute(AgentAction(action_type=ActionType.TYPE, text="hi", x=200, y=150)))
    assert result.success and posted


@pytest.mark.parametrize("kind", [ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK,
                                  ActionType.RIGHT_CLICK])
def test_click_into_an_empty_box_the_model_saw_is_not_refused(tmp_path, kind):
    """KAN-293 (Calc ecb0df7a): the spot was already blank in the model's screenshot, so it is the target."""
    handler, posted = _screens(_png())
    executor = _executor(handler, tmp_path)
    asyncio.run(executor.capture())
    result = asyncio.run(executor.execute(AgentAction(action_type=kind, x=200, y=150)))
    assert result.success and posted


def test_click_on_a_target_that_went_blank_is_refused(tmp_path):
    """The servo still catches a real shift: content where the model looked, blank now."""
    handler, posted = _screens(_png(noisy=True), _png())
    executor = _executor(handler, tmp_path)
    asyncio.run(executor.capture())
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.CLICK, x=200, y=150)))
    assert not result.success and "visual servo" in result.detail and posted == []
    assert result.failure_category is FailureCategory.EXECUTION_TARGET_NOT_FOUND


@pytest.mark.parametrize("now", [(250, 250, 250), (246, 245, 244), (60, 60, 60)])
def test_click_on_a_blank_spot_now_covered_by_another_blank_is_refused(tmp_path, now):
    """Blank in the model's screenshot (a white field) and blank now, but another colour (a dialog's
    plain grey area moved over it): something new is there, so the servo still refuses."""
    handler, posted = _screens(_png(), _png(color=now))
    executor = _executor(handler, tmp_path)
    asyncio.run(executor.capture())
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.CLICK, x=200, y=150)))
    assert not result.success and "visual servo" in result.detail and posted == []


def test_click_on_the_same_blank_with_a_little_noise_is_not_refused(tmp_path):
    """Screenshot noise on the same white field is not a change."""
    handler, posted = _screens(_png(), _png(color=(254, 253, 255)))
    executor = _executor(handler, tmp_path)
    asyncio.run(executor.capture())
    assert asyncio.run(executor.execute(AgentAction(action_type=ActionType.CLICK, x=200, y=150))).success and posted


def test_region_mean_reads_each_colour():
    assert region_mean(_png(color=(10, 20, 30)), 200, 150) == (10.0, 20.0, 30.0)
    assert region_mean(_png(), 5000, 5000) is None


def test_drag_from_a_start_that_went_blank_is_refused(tmp_path):
    handler, posted = _screens(_png(noisy=True), _png())
    executor = _executor(handler, tmp_path)
    asyncio.run(executor.capture())
    result = asyncio.run(executor.execute(
        AgentAction(action_type=ActionType.DRAG, x=200, y=150, x_end=50, y_end=50)))
    assert not result.success and "visual servo" in result.detail and posted == []


def test_batch_child_whose_target_went_blank_is_refused(tmp_path):
    """A batch's first child changes the screen; the second aims at a spot that had content in the
    step's screenshot and is blank now: it is refused, and the first child's input still ran.
    Passes on main too, by design: it guards that the KAN-293 change keeps refusing a real shift."""
    handler, posted = _screens(_png(noisy=True), _png(noisy=True), _png())
    executor = _executor(handler, tmp_path)
    asyncio.run(executor.capture())
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.CLICK, x=100, y=100),
        AgentAction(action_type=ActionType.CLICK, x=200, y=150),
    ])
    result = asyncio.run(executor.execute(batch))
    assert not result.success and "visual servo" in result.detail
    assert result.batch_failed_index == 1 and len(posted) == 1


def test_fresh_look_peek_does_not_replace_the_models_screenshot(tmp_path):
    """The fresh look's extra frame is not what the model saw: a blank peek must not excuse a shifted target."""
    handler, posted = _screens(_png(noisy=True), _png())
    executor = _executor(handler, tmp_path)
    asyncio.run(executor.capture())
    assert asyncio.run(executor.peek_frame()) is not None
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.CLICK, x=200, y=150)))
    assert not result.success and "visual servo" in result.detail and posted == []


def test_each_step_screenshot_replaces_the_last(tmp_path):
    """The comparison uses the newest step screenshot, not an older one."""
    handler, posted = _screens(_png(), _png(noisy=True), _png())
    executor = _executor(handler, tmp_path)
    asyncio.run(executor.capture())
    asyncio.run(executor.capture())
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.CLICK, x=200, y=150)))
    assert not result.success and "visual servo" in result.detail and posted == []


def _type_snippet(text):
    return _snippet(AgentAction(action_type=ActionType.TYPE, text=text))


def test_ascii_type_snippet_is_unchanged():
    assert _type_snippet("hi there") == "pyautogui.write('hi there', interval=0.02)"


@pytest.mark.parametrize("text", ["252–272", "café"])
def test_non_ascii_snippet_has_no_clipboard_and_no_fallback(text):
    snippet = _type_snippet(text)
    assert "pyperclip" not in snippet and "except" not in snippet and "clipboard" not in snippet.lower()
    compile(snippet, "<snippet>", "exec")


def test_non_ascii_text_is_typed_with_xtest(monkeypatch):
    fake = FakeX(monkeypatch)
    fake.run(_type_snippet("252–272"), monkeypatch)
    assert fake.calls == [
        ("write", "252"),
        ("map", 8, (0x1002013, 0x1002013)), ("sleep", 0.05), ("xtest", 2, 8), ("xtest", 3, 8), ("sleep", 0.05),
        ("write", "272"),
        ("sleep", 0.2), ("map", 8, (0, 0)),
    ]


def test_latin1_char_uses_its_latin1_keysym(monkeypatch):
    fake = FakeX(monkeypatch)
    fake.run(_type_snippet("é"), monkeypatch)
    assert ("map", 8, (0xE9, 0xE9)) in fake.calls and fake.calls[-1] == ("map", 8, (0, 0))


def test_missing_xlib_fails_instead_of_dropping_characters(monkeypatch):
    fake = FakeX(monkeypatch, xlib=False)
    with pytest.raises(ImportError):
        fake.run(_type_snippet("252–272"), monkeypatch)
    assert fake.calls == []


def _typing_seconds(piece: str) -> float:
    """What the VM script sleeps for ``piece``: pyautogui's 0.1 s pause after each write call plus
    0.02 s a key, and two 0.05 s sleeps for each character with no key."""
    runs = re.findall(r"[\x00-\x7f]+", piece)
    return sum(0.1 + 0.02 * len(run) for run in runs) + 0.1 * sum(not c.isascii() for c in piece)


LONG_CHINESE = "东京是日本的首都，人口很多。" * 120  # 1680 characters, none with a key


def test_kan_301_long_special_text_is_split_into_commands_that_fit_the_time_limit():
    pieces = type_pieces(LONG_CHINESE)
    assert len(pieces) > 1 and "".join(pieces) == LONG_CHINESE
    # Real cost per piece (sleeps only) stays well inside the 120 s request limit.
    assert max(_typing_seconds(p) for p in pieces) < _TYPE_BUDGET_S < 120


@pytest.mark.parametrize("text", ["", "hi there", "252–272", "café " * 50])
def test_kan_301_short_text_stays_one_command(text):
    assert type_pieces(text) == [text]


@pytest.mark.parametrize("text", ["a" * 5000, "a–" * 1500, "x" * 1999 + "é" * 700 + "y" * 3000])
def test_kan_301_every_mix_of_text_fits_the_budget_and_round_trips(text):
    pieces = type_pieces(text)
    assert "".join(pieces) == text and all(pieces)
    assert max(_typing_seconds(p) for p in pieces) < _TYPE_BUDGET_S


def test_kan_301_click_and_clear_come_first_and_enter_comes_last():
    snippets = pyautogui_snippets(AgentAction(action_type=ActionType.TYPE, x=3, y=4, text=LONG_CHINESE,
                                              clear_before_typing=True, press_enter=True))
    assert len(snippets) > 1
    assert snippets[0].startswith("pyautogui.click(3, 4)\npyautogui.hotkey('ctrl', 'a')")
    assert all("pyautogui.click" not in s and "hotkey" not in s for s in snippets[1:])
    assert snippets[-1].endswith("pyautogui.press('enter')")
    assert all("enter" not in s for s in snippets[:-1])
    for snippet in snippets:
        compile(snippet, "<snippet>", "exec")


def test_kan_301_each_command_types_its_piece_and_restores_the_key(monkeypatch):
    text = "ab–" * 600
    typed = []
    for snippet in pyautogui_snippets(AgentAction(action_type=ActionType.TYPE, text=text)):
        fake = FakeX(monkeypatch)
        fake.run(snippet, monkeypatch)
        assert fake.calls[-1] == ("map", 8, (0, 0))  # every command gives the borrowed key back
        typed += [c[1] if c[0] == "write" else "–" for c in fake.calls if c[0] == "write" or c[:2] == ("xtest", 2)]
    assert "".join(typed) == text


def test_kan_301_executor_sends_one_command_per_piece(tmp_path):
    scripts = []

    def handler(request: httpx.Request) -> httpx.Response:
        scripts.append(json.loads(request.content)["command"][2])
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_executor(handler, tmp_path).execute(
        AgentAction(action_type=ActionType.TYPE, text=LONG_CHINESE)))
    assert result.success and len(scripts) == len(type_pieces(LONG_CHINESE)) > 1


def _fail_second_post():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        posts.append(1)
        if len(posts) == 2:
            return httpx.Response(200, json={"status": "error", "returncode": 1})
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    return handler, posts


def test_kan_301_a_later_piece_failing_says_how_much_was_typed(tmp_path):
    handler, posts = _fail_second_post()
    result = asyncio.run(_executor(handler, tmp_path).execute(
        AgentAction(action_type=ActionType.TYPE, text=LONG_CHINESE)))
    first = len(type_pieces(LONG_CHINESE)[0])
    assert not result.success and len(posts) == 2
    assert f"after typing at least {first} of {len(LONG_CHINESE)} characters" in result.detail
    assert result.typed_prefix_chars == first  # KAN-344: the count is data too


@pytest.mark.parametrize("bad", ["decoding", "not_json"])
def test_kan_301_an_unreadable_reply_to_a_later_piece_fails_the_step_as_input(tmp_path, bad):
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        posts.append(1)
        if len(posts) == 2:
            if bad == "decoding":
                raise httpx.DecodingError("bad gzip")
            return httpx.Response(200, content=b"<html>")
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result, did_input = asyncio.run(_executor(handler, tmp_path)._execute_one(
        AgentAction(action_type=ActionType.TYPE, text=LONG_CHINESE)))
    assert not result.success and did_input is True and "after typing at least" in result.detail and len(posts) == 2


def test_kan_301_a_later_piece_unreachable_says_how_much_was_typed(tmp_path):
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        posts.append(1)
        if len(posts) == 2:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_executor(handler, tmp_path).execute(
        AgentAction(action_type=ActionType.TYPE, text=LONG_CHINESE)))
    assert not result.success and "unreachable after typing at least" in result.detail and len(posts) == 2


def test_kan_301_no_piece_holds_part_of_a_secret():
    secret = "S3cr3t-" + "k" * 40
    head = len(type_pieces("a" * 5000)[0])
    text = "a" * (head - 20) + secret + "b" * 3000  # the plain split would cut inside the secret
    assert not secret.startswith(type_pieces(text)[1][:5]) and secret[:5] in type_pieces(text)[0]  # control
    start = text.index(secret)
    pieces = type_pieces(text, keep_spans=((start, start + len(secret)),))
    assert "".join(pieces) == text and sum(secret in p for p in pieces) == 1
    assert not any(secret[:n] in p and secret not in p for p in pieces for n in range(2, len(secret)))
    assert not any(secret[-n:] in p and secret not in p for p in pieces for n in range(2, len(secret)))


def test_kan_301_a_secret_longer_than_the_budget_stays_in_one_piece():
    secret = "é" * 600  # about 90 s of typing
    pieces = type_pieces("ab" + secret + "cd", keep_spans=((2, 2 + len(secret)),))
    assert "".join(pieces) == "ab" + secret + "cd" and sum(secret in p for p in pieces) == 1


def test_kan_301_the_executor_never_splits_a_secret_and_a_failing_piece_names_none_of_it(tmp_path, monkeypatch):
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_SECRETS", "on")

    secret = "Zq9!-" + "w" * 60
    vault.set_secret("pw", secret)
    head = len(type_pieces("a" * 4000)[0])
    text = "a" * (head - 20) + "{{secret:pw}}" + "b" * 3000
    scripts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        script = json.loads(request.content)["command"][2]
        scripts.append(script)
        if len(scripts) == 2:  # the error text echoes the script, as a Python traceback can
            return httpx.Response(200, json={"status": "error", "returncode": 1, "error": script})
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = OSWorldExecutor("http://127.0.0.1:5000", artifact_dir=tmp_path,
                               transport=httpx.MockTransport(handler), post_action_wait_s=0)
    result = asyncio.run(executor.execute(
        AgentAction(action_type=ActionType.TYPE, text=text)))
    assert not result.success and len(scripts) == 2
    assert secret in scripts[0] or secret in scripts[1]
    assert not any(secret[:n] in result.detail for n in (6, 20, len(secret)))


def _secret_executor(tmp_path, monkeypatch, secret, handler):
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_SECRETS", "on")
    vault.set_secret("pw", secret)
    return OSWorldExecutor("http://127.0.0.1:5000", artifact_dir=tmp_path,
                           transport=httpx.MockTransport(handler), post_action_wait_s=0)


def test_kan_301_a_refusal_echoing_the_script_shows_no_part_of_a_secret_at_the_cut(tmp_path, monkeypatch):
    secret = "Zq9" + "w" * 80 + "TAIL"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        script = json.loads(request.content)["command"][2]
        return httpx.Response(200, json={"status": "error", "returncode": 1, "error": script})

    executor = _secret_executor(tmp_path, monkeypatch, secret, handler)
    result = asyncio.run(executor.execute(
        AgentAction(action_type=ActionType.TYPE, text="a" * 150 + "{{secret:pw}}")))
    assert not result.success and "VM refused" in result.detail
    assert "Zq9w" not in result.detail and "wwTAIL" not in result.detail and "TAIL" not in result.detail


def test_kan_433_a_stored_secret_across_the_refusal_cut_leaves_no_fragment(tmp_path, monkeypatch):
    # Stored but not typed by this action, so only the stored-secret mask knows it.
    secret = "Zq9" + "w" * 80

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        return httpx.Response(200, json={"status": "error", "returncode": 1, "error": "e" * 220 + secret})

    executor = _secret_executor(tmp_path, monkeypatch, secret, handler)
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.CLICK, x=1, y=1)))
    assert not result.success and "VM refused" in result.detail and "Zq9w" not in result.detail


def test_kan_301_a_secret_with_quote_and_backslash_is_masked_in_a_refusal(tmp_path, monkeypatch):
    secret = 'pa"ss\\word-9'

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        return httpx.Response(200, json={"status": "error", "returncode": 1, "error": "bad: " + secret,
                                         "more": ["x " + secret]})

    executor = _secret_executor(tmp_path, monkeypatch, secret, handler)
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.TYPE, text="{{secret:pw}}")))
    assert not result.success and "VM refused" in result.detail
    assert "word-9" not in result.detail and 'pa"ss' not in result.detail and "pa\\\"ss" not in result.detail


def test_kan_301_with_a_secret_the_progress_phrase_has_no_counts(tmp_path, monkeypatch):
    secret = "k" * 30
    head = len(type_pieces("a" * 5000)[0])
    handler, posts = _fail_second_post()
    executor = _secret_executor(tmp_path, monkeypatch, secret, handler)
    result = asyncio.run(executor.execute(AgentAction(
        action_type=ActionType.TYPE, text="a" * (head + 100) + "{{secret:pw}}" + "b" * 3000)))
    assert not result.success and len(posts) == 2
    assert "after typing part of the text" in result.detail and "characters" not in result.detail
    assert result.typed_prefix_chars == 0  # a secret confirms none of its text (KAN-344)


def test_kan_301_type_has_no_single_script_snippet():
    from operon.environments.osworld import _plain_snippet

    assert _plain_snippet(AgentAction(action_type=ActionType.TYPE, text="hi")) is None


def test_kan_301_a_cut_inside_a_secret_moves_back_to_where_the_secret_starts():
    secret = "S3cr3t-" + "k" * 40
    head = len(type_pieces("a" * 5000)[0])
    prefix = "a" * (head - 20)
    text = prefix + secret + "b" * 3000
    assert len(type_pieces(text)[0]) > len(prefix)  # without keep_spans the cut falls inside the secret
    pieces = type_pieces(text, keep_spans=((len(prefix), len(prefix) + len(secret)),))
    assert pieces[0] == prefix and pieces[1].startswith(secret)


def test_kan_301_a_cut_never_splits_the_real_position_of_a_self_overlapping_secret(tmp_path, monkeypatch):
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_SECRETS", "on")
    vault.set_secret("pw", "aa")
    # A search of "a" + "aa" finds "aa" at (0, 2); the real secret is at (1, 3).
    assert vault.resolve_text_spans("a{{secret:pw}}") == ("aaa", ("aa",), ((1, 3),))
    assert vault.resolve_text("a{{secret:pw}}") == ("aaa", ("aa",))
    head = len(type_pieces("a" * 5000)[0])
    text, values, spans = vault.resolve_text_spans("a" * (head - 1) + "{{secret:pw}}" + "b" * 3000)
    assert spans == ((head - 1, head + 1),) and values == ("aa",)
    assert len(type_pieces(text)[0]) == head  # control: the plain cut falls inside the secret
    pieces = type_pieces(text, keep_spans=spans)
    assert "".join(pieces) == text and len(pieces[0]) == head - 1 and pieces[1].startswith("aab")


def test_kan_301_a_stop_between_pieces_ends_the_typing(tmp_path):
    posts, asked = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(1)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = _executor(handler, tmp_path)

    async def check(action):
        asked.append(action.action_type)
        return "the run was stopped"

    executor.batch_child_check = check
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.TYPE, text=LONG_CHINESE)))
    first = len(type_pieces(LONG_CHINESE)[0])
    assert len(posts) == 1 and asked == [ActionType.TYPE]
    assert not result.success
    assert result.detail == f"Stopped after typing at least {first} of {len(LONG_CHINESE)} characters: the run was stopped"


def test_batch_stops_when_the_cancellation_check_blocks(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls.append(1)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = _executor(handler, tmp_path)

    async def check(child):
        return "run stopped"

    executor.batch_child_check = check
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.PRESS_KEY, key="a"), AgentAction(action_type=ActionType.PRESS_KEY, key="b")])
    result = asyncio.run(executor.execute(batch))
    assert not result.success and result.batch_failed_index == 1 and len(calls) == 1


def test_batch_failure_records_which_child_failed(tmp_path):
    """KAN-291: the adapter answers the calls before the failure as OK only if it knows the index."""
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(1)
            if len(posts) == 2:
                return httpx.Response(200, json={"status": "error", "returncode": 1})
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.PRESS_KEY, key="a"),
        AgentAction(action_type=ActionType.PRESS_KEY, key="b"),
        AgentAction(action_type=ActionType.PRESS_KEY, key="c")])
    result = asyncio.run(_executor(handler, tmp_path).execute(batch))
    assert not result.success and result.batch_failed_index == 1 and len(posts) == 2
    assert result.detail.startswith("Batch failed on press_key:")


def test_provider_never_lets_the_loop_wrap_host_tools():
    assert OSWorldProvider(url="http://x").runs_on_host is False


def test_launch_catalog_is_the_osworld_one(monkeypatch):
    from operon.agent.app_catalog import launch_targets

    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    targets = launch_targets()
    assert targets["browser"] == "google-chrome" and targets["settings"] == "gnome-control-center"
    monkeypatch.setenv("OPERON_ENVIRONMENT", "live")
    assert launch_targets().get("browser") != "google-chrome"


def test_timeout_still_counts_the_spend(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    step = tmp_path / "runs" / "abc12345-0000-0000-0000-000000000000" / "step_1"
    step.mkdir(parents=True)
    (step / "policy_usage.json").write_text('{"estimated_cost_usd": 0.4}')
    env = SimpleNamespace(vm_ip="v", server_port=5000, reset=lambda task_config: None, evaluate=lambda: 0.0)

    def timing_out(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1, output=b"Run abc12345-0000-0000-0000-000000000000 started: x")

    result = osworld.run_one(env, {"domain": "os", "id": "t", "instruction": "i"}, {}, max_steps=1, timeout_s=1, settle_s=0,
                             runs_root=str(tmp_path / "runs"), run=timing_out)
    assert result["run_id"].startswith("abc12345") and result["cost_usd"] == 0.4
    # even when no start line was read, the newest run folder is found
    assert bench_runner.find_run_since(tmp_path / "runs", 0).startswith("abc12345")


def test_finished_scores_survive_a_later_failure(monkeypatch, tmp_path):
    (tmp_path / "repo").mkdir()
    monkeypatch.setattr(osworld, "load_subset", lambda: [{"domain": "os", "id": "a", "instruction": "i"},
                                                           {"domain": "os", "id": "b", "instruction": "j"},
                                                           {"domain": "os", "id": "c", "instruction": "k"}])
    monkeypatch.setattr(osworld, "task_config", lambda repo, task: {})
    seen = []

    def fake_run_one(env, task, config, **k):
        seen.append(task["id"])
        if task["id"] == "b":
            raise RuntimeError("VM died")
        return {"domain": "os", "id": task["id"], "passed": True, "cost_usd": 0.1, "score": 1.0, "seconds": 1,
                "status": "passed"}

    monkeypatch.setattr(osworld, "run_one", fake_run_one)
    code = osworld.main(["--osworld-repo", str(tmp_path / "repo"), "--out", str(tmp_path / "out")],
                        env_factory=lambda repo: SimpleNamespace(close=lambda: None))
    assert code == 0 and seen == ["a", "b", "c"]
    saved = json.loads(next((tmp_path / "out").glob("osworld-*.json")).read_text())
    assert saved["summary"]["passed"] == 2 and saved["summary"]["errors"] == 1
    assert saved["results"][1]["status"] == "error" and "VM died" in saved["results"][1]["error"]


def _log_env():
    return SimpleNamespace(vm_ip="v", server_port=5000, reset=lambda task_config: None, evaluate=lambda: 0.0)


def test_run_one_saves_the_operon_output_when_startup_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner, "run_cost", lambda run_id, runs_root=None: 0.0)
    result = osworld.run_one(
        _log_env(), {"domain": "os", "id": "2c1ebcd7", "instruction": "i"}, {}, max_steps=1, timeout_s=9,
        settle_s=0, logs_dir=str(tmp_path / "logs"),
        run=lambda cmd, **kw: SimpleNamespace(stdout="", stderr="RuntimeError: no API key", returncode=1))
    assert result["run_id"] is None
    assert result["log"] == str(tmp_path / "logs" / "2c1ebcd7.log")
    text = (tmp_path / "logs" / "2c1ebcd7.log").read_text(encoding="utf-8")
    assert "operon exit 1" in text and "RuntimeError: no API key" in text


def test_run_one_saves_partial_output_on_timeout(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner, "run_cost", lambda run_id, runs_root=None: 0.0)

    def timing_out(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1, output=b"step 3 clicked caf\xc3\xa9", stderr=b"warn")

    result = osworld.run_one(_log_env(), {"domain": "os", "id": "t1", "instruction": "i"}, {}, max_steps=1,
                             timeout_s=1, settle_s=0, logs_dir=str(tmp_path), run=timing_out)
    text = open(result["log"], encoding="utf-8").read()
    assert "timed out after 1s" in text and "step 3 clicked café" in text and "warn" in text


def test_run_one_without_logs_dir_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner, "run_cost", lambda run_id, runs_root=None: 0.0)
    monkeypatch.chdir(tmp_path)
    result = osworld.run_one(_log_env(), {"domain": "os", "id": "t2", "instruction": "i"}, {}, max_steps=1,
                             timeout_s=9, settle_s=0,
                             run=lambda cmd, **kw: SimpleNamespace(stdout="x", stderr="y", returncode=0))
    assert result["log"] is None and list(tmp_path.iterdir()) == []


def test_main_passes_a_logs_dir_beside_the_runs_dir(monkeypatch, tmp_path):
    (tmp_path / "repo").mkdir()
    monkeypatch.setattr(osworld, "load_subset", lambda: [{"domain": "os", "id": "a", "instruction": "i"}])
    monkeypatch.setattr(osworld, "task_config", lambda repo, task: {})
    seen = {}

    def fake_run_one(*a, **k):
        seen.update(k)
        return {"domain": "os", "id": "a", "passed": False, "cost_usd": 0.0, "score": 0.0, "seconds": 1}

    monkeypatch.setattr(osworld, "run_one", fake_run_one)
    osworld.main(["--osworld-repo", str(tmp_path / "repo"), "--out", str(tmp_path / "out")],
                 env_factory=lambda repo: SimpleNamespace(close=lambda: None))
    assert seen["logs_dir"] == str(tmp_path / "out" / "osworld-logs")
    assert seen["runs_root"] == str(tmp_path / "out" / "osworld-runs")


def test_long_benchmark_instructions_are_accepted_by_the_run_request():
    from operon.api.frontdoor import FrontDoorTask
    from operon.models.common import MAX_INTENT_CHARS, RunTaskRequest

    long_task = "x" * 736  # OSWorld multi_apps 2c1ebcd7 is 736 characters
    assert FrontDoorTask(intent=long_task).intent == long_task
    assert RunTaskRequest(intent=long_task).intent == long_task
    with pytest.raises(ValueError):
        RunTaskRequest(intent="x" * (MAX_INTENT_CHARS + 1))


# ── post-action wait (OPERON_OSWORLD_POST_ACTION_WAIT_S) ───────────

from operon.environments import osworld as osworld_env  # noqa: E402


def _ok_handler(request: httpx.Request) -> httpx.Response:
    if request.method == "GET":
        return httpx.Response(200, content=_png(noisy=True))
    return httpx.Response(200, json={"status": "success", "returncode": 0})


@pytest.fixture
def sleeps(monkeypatch):
    monkeypatch.delenv("OPERON_OSWORLD_POST_ACTION_WAIT_S", raising=False)
    recorded: list[float] = []

    async def fake_sleep(seconds):
        recorded.append(seconds)

    monkeypatch.setattr(osworld_env.asyncio, "sleep", fake_sleep)
    return recorded


def _wait_executor(handler, tmp_path, wait):
    return OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                           post_action_wait_s=wait)


_INPUT_ACTIONS = [
    AgentAction(action_type=ActionType.CLICK, x=200, y=150),
    AgentAction(action_type=ActionType.TYPE, text="hi", x=200, y=150),
    AgentAction(action_type=ActionType.PRESS_KEY, key="enter"),
    AgentAction(action_type=ActionType.SCROLL, x=200, y=150, scroll_amount=-3),
    AgentAction(action_type=ActionType.DRAG, x=100, y=100, x_end=200, y_end=200),
]


def test_post_action_wait_defaults_to_two_seconds(tmp_path, sleeps):
    assert get_settings().osworld_post_action_wait_s == 2.0
    result = asyncio.run(_wait_executor(_ok_handler, tmp_path, None).execute(_INPUT_ACTIONS[0]))
    assert result.success and sleeps == [2.0]


def test_post_action_wait_ends_early_once_the_screen_is_still(tmp_path, monkeypatch, sleeps):
    from operon.agent.perception import settle

    monkeypatch.setenv("OPERON_SETTLE_DETECT", "true")
    now = [0.0]

    async def fake_sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(settle, "_sleep", fake_sleep)
    monkeypatch.setattr(settle, "_clock", lambda: now[0])
    result = asyncio.run(_wait_executor(_ok_handler, tmp_path, 2.0).execute(_INPUT_ACTIONS[0]))
    assert result.success and sleeps == []
    assert 0 < now[0] < 1.0  # the screen never changed: well short of the fixed 2 s


def test_post_action_wait_is_the_fixed_sleep_with_settle_detect_off(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_SETTLE_DETECT", "false")
    asyncio.run(_wait_executor(_ok_handler, tmp_path, 2.0).execute(_INPUT_ACTIONS[0]))
    assert sleeps == [2.0]


@pytest.mark.parametrize("action", _INPUT_ACTIONS, ids=lambda a: a.action_type.value)
def test_post_action_wait_follows_an_input_action(tmp_path, sleeps, action):
    result = asyncio.run(_wait_executor(_ok_handler, tmp_path, 1.5).execute(action))
    assert result.success and sleeps == [1.5]


def test_no_post_action_wait_after_stop_or_wait(tmp_path, sleeps):
    executor = _wait_executor(_ok_handler, tmp_path, 1.5)
    assert asyncio.run(executor.execute(AgentAction(action_type=ActionType.STOP))).success
    assert sleeps == []
    assert asyncio.run(executor.execute(AgentAction(action_type=ActionType.WAIT, wait_ms=250))).success
    assert sleeps == [0.25]


def test_post_action_wait_after_a_vm_error_that_may_have_acted(tmp_path, sleeps):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=_png(noisy=True))
        return httpx.Response(200, json={"status": "error", "returncode": 1})

    result = asyncio.run(_wait_executor(handler, tmp_path, 1.5).execute(_INPUT_ACTIONS[0]))
    assert not result.success and sleeps == [1.5]


def test_no_post_action_wait_after_a_servo_refusal(tmp_path, sleeps):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=_png())
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_wait_executor(handler, tmp_path, 1.5).execute(_INPUT_ACTIONS[0]))
    assert not result.success and "visual servo" in result.detail and sleeps == []


def test_batch_waits_once_after_the_whole_batch(tmp_path, sleeps):
    batch = AgentAction(action_type=ActionType.BATCH, actions=[_INPUT_ACTIONS[0], _INPUT_ACTIONS[0]])
    result = asyncio.run(_wait_executor(_ok_handler, tmp_path, 1.5).execute(batch))
    assert result.success and sleeps == [1.5]


def test_post_action_wait_setting_feeds_the_executor(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_OSWORLD_POST_ACTION_WAIT_S", "2.5")
    assert get_settings().osworld_post_action_wait_s == 2.5
    asyncio.run(_wait_executor(_ok_handler, tmp_path, None).execute(_INPUT_ACTIONS[0]))
    assert sleeps == [2.5]
    monkeypatch.setenv("OPERON_OSWORLD_POST_ACTION_WAIT_S", "99")
    assert get_settings().osworld_post_action_wait_s == 10.0


def _vm_error_after_first(request: httpx.Request) -> httpx.Response:
    if request.method == "GET":
        return httpx.Response(200, content=_png(noisy=True))
    return httpx.Response(200, json={"status": "error", "returncode": 1})


def _frames_handler(frames):
    """GET /screenshot answers the given PNGs in order, then the last one for ever."""
    queue = list(frames)
    posts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=queue.pop(0) if len(queue) > 1 else queue[0])
        posts.append(1)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    return handler, posts


_LAUNCH = AgentAction(action_type=ActionType.LAUNCH_APP, text="browser")


def test_post_action_wait_follows_a_catalog_app_launch(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    frame_a, frame_b = _png(), _png(noisy=True)
    handler, _ = _frames_handler([frame_b])
    executor = _wait_executor(handler, tmp_path, 1.5)
    executor._seen_png = frame_a  # what the model saw before the launch
    result = asyncio.run(executor.execute(_LAUNCH))
    assert result.success and sleeps == [0.5, 1.5]


def test_launch_waits_until_the_screen_changes(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    frame_a, frame_b = _png(), _png(noisy=True)
    handler, posts = _frames_handler([frame_a, frame_b])  # poll 1 (same as seen), poll 2 (changed)
    executor = _wait_executor(handler, tmp_path, 1.5)
    executor._seen_png = frame_a
    result = asyncio.run(executor.execute(_LAUNCH))
    assert result.success and posts == [1]
    assert sleeps == [0.5, 0.5, 1.5]
    assert "no screen change" not in result.detail


def test_launch_stops_at_the_limit_when_the_screen_never_changes(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    monkeypatch.setattr(osworld_env, "_LAUNCH_WAIT_S", 1.0, raising=False)
    monkeypatch.setattr(osworld_env, "_LAUNCH_POLL_S", 0.25, raising=False)
    handler, _ = _frames_handler([_png()])
    executor = _wait_executor(handler, tmp_path, 1.5)
    executor._seen_png = _png()
    result = asyncio.run(executor.execute(_LAUNCH))
    assert result.success and "no screen change seen within 1 s" in result.detail
    assert sleeps == [0.25] * 4 + [1.5]


def test_launch_wait_is_bounded_when_the_screenshot_endpoint_hangs(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    monkeypatch.setattr(osworld_env, "_LAUNCH_WAIT_S", 0.3, raising=False)
    monkeypatch.setattr(osworld_env, "_LAUNCH_POLL_S", 0.05, raising=False)
    frame = _png()

    class Slow(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if request.method == "GET":
                await asyncio.sleep(10)  # a stuck screenshot endpoint
                return httpx.Response(200, content=frame)
            return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=Slow(), post_action_wait_s=0.01)
    executor._seen_png = frame
    start = time.monotonic()
    result = asyncio.run(executor._execute_one(_LAUNCH))[0]
    # measured 0.32-0.33 s locally, 2026-12-01 (limit 0.3 s); 3 s is several times that
    assert time.monotonic() - start < 3
    assert result.success and "no screen change" in result.detail


def test_launch_before_grab_is_bounded_too(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    monkeypatch.setattr(osworld_env, "_LAUNCH_BEFORE_S", 0.2, raising=False)
    sent = []
    gets = []

    class Hang(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if request.method == "GET":
                gets.append(1)
                if len(gets) == 1:  # the launch child's fresh grab; the after shot answers at once
                    await asyncio.sleep(10)
                return httpx.Response(200, content=_png())
            sent.append(1)
            return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=Hang(), post_action_wait_s=0.01)
    start = time.monotonic()
    # A later batch child: a fresh before grab is made (a single launch uses the screenshot the model saw).
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.PRESS_KEY, key="enter"), _LAUNCH])
    result = asyncio.run(executor.execute(batch))
    # measured 0.20 s locally, 2026-12-01 (limit 0.2 s); 3 s is several times that
    assert time.monotonic() - start < 3
    assert gets and result.success and len(sent) == 2  # the grab was tried; key press and launch both went out


def test_change_note_alone_keeps_the_fixed_post_action_sleep(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_CHANGE_NOTE", "true")
    monkeypatch.setenv("OPERON_SETTLE_DETECT", "false")
    asyncio.run(_wait_executor(_ok_handler, tmp_path, 2.0).execute(_INPUT_ACTIONS[0]))
    assert sleeps == [2.0]


def test_launch_uses_the_screenshot_the_model_saw_as_the_before_frame(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    frame_a, frame_b = _png(), _png(noisy=True)
    handler, _ = _frames_handler([frame_b])  # the screen already differs from what the model saw
    executor = _wait_executor(handler, tmp_path, 1.5)
    executor._seen_png = frame_a
    result = asyncio.run(executor.execute(_LAUNCH))
    assert result.success and "no screen change" not in result.detail
    assert sleeps == [0.5, 1.5]  # first poll saw the change: no fresh pre-launch grab was compared


def test_launch_in_a_batch_takes_a_fresh_before_grab(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    monkeypatch.setattr(osworld_env, "_LAUNCH_WAIT_S", 1.0, raising=False)
    monkeypatch.setattr(osworld_env, "_LAUNCH_POLL_S", 0.5, raising=False)
    handler, _ = _frames_handler([_png(noisy=True)])  # a fresh grab equals every later poll
    executor = _wait_executor(handler, tmp_path, 1.5)
    executor._seen_png = _png()  # stale: earlier children changed the screen
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.PRESS_KEY, key="enter"), _LAUNCH])
    result = asyncio.run(executor.execute(batch))
    assert result.success and sleeps == [0.5, 0.5, 1.5]  # no change vs the fresh frame: ran to the limit


def test_batch_launch_is_not_sent_when_the_stop_check_blocks_after_the_grab(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    handler, posts = _frames_handler([_png()])
    executor = _wait_executor(handler, tmp_path, 1.5)
    answers = iter([None, "run stopped"])

    async def check(child):
        return next(answers)

    executor.batch_child_check = check
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.PRESS_KEY, key="enter"), _LAUNCH])
    result = asyncio.run(executor.execute(batch))
    assert not result.success and result.batch_failed_index == 1
    assert result.detail == "Batch stopped before launch_app: run stopped"
    assert result.failure_category is FailureCategory.EXECUTION_ERROR
    assert posts == [1]  # the key press only: the launch command was never sent


def test_nested_batch_launch_is_not_sent_when_the_stop_check_blocks_after_the_grab(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    handler, posts = _frames_handler([_png()])
    executor = _wait_executor(handler, tmp_path, 1.5)
    answers = iter([None, "run stopped"])  # the outer check for the inner batch, then the recheck

    async def check(child):
        return next(answers)

    executor.batch_child_check = check
    inner = AgentAction(action_type=ActionType.BATCH, actions=[_LAUNCH])
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.PRESS_KEY, key="enter"), inner])
    result = asyncio.run(executor.execute(batch))
    assert not result.success and result.batch_failed_index == 1
    assert result.detail == (
        "Batch failed on batch: Batch stopped before launch_app: run stopped; inner batch failed at 0"
    )
    assert result.failure_category is FailureCategory.EXECUTION_ERROR
    assert posts == [1]  # the key press only: the launch command was never sent
    assert sleeps == [1.5]  # the key press's post-action wait still runs


def test_launch_in_a_nested_batch_takes_a_fresh_before_grab(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    monkeypatch.setattr(osworld_env, "_LAUNCH_WAIT_S", 1.0, raising=False)
    monkeypatch.setattr(osworld_env, "_LAUNCH_POLL_S", 0.5, raising=False)
    handler, _ = _frames_handler([_png(noisy=True)])
    executor = _wait_executor(handler, tmp_path, 1.5)
    executor._seen_png = _png()  # stale after the key press
    inner = AgentAction(action_type=ActionType.BATCH, actions=[_LAUNCH])
    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.PRESS_KEY, key="enter"), inner])
    result = asyncio.run(executor.execute(batch))
    assert result.success and sleeps == [0.5, 0.5, 1.5]


def test_single_launch_with_no_seen_screenshot_skips_the_wait_and_the_grab(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    gets = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            gets.append(1)
            return httpx.Response(200, content=_png())
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_wait_executor(handler, tmp_path, 1.5).execute(_LAUNCH))
    assert result.success and sleeps == [1.5] and len(gets) == 1  # only the after shot
    assert "no screen change" not in result.detail


def test_zero_post_action_wait_turns_off_the_launch_wait(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    gets = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            gets.append(1)
            return httpx.Response(200, content=_png())
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_wait_executor(handler, tmp_path, 0).execute(_LAUNCH))
    assert result.success and sleeps == [] and len(gets) == 1  # only the after shot
    assert "no screen change" not in result.detail


def test_launch_skips_the_wait_when_the_before_screenshot_fails(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    gets = []
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            gets.append(1)
            if len(gets) == 1:  # the fresh grab of the batch's launch child
                return httpx.Response(500)
            return httpx.Response(200, content=_png())
        posts.append(1)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    batch = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.PRESS_KEY, key="enter"), _LAUNCH])
    result = asyncio.run(_wait_executor(handler, tmp_path, 1.5).execute(batch))
    assert result.success and "no screen change" not in result.detail
    assert len(posts) == 2  # key press and launch
    assert sleeps == [1.5]  # no 0.5 s polls: the wait was skipped; only the batch's fixed wait


def test_no_post_action_wait_after_an_unknown_app_launch(tmp_path, monkeypatch, sleeps):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    result = asyncio.run(_wait_executor(_ok_handler, tmp_path, 1.5).execute(
        AgentAction(action_type=ActionType.LAUNCH_APP, text="no-such-app")))
    assert not result.success and sleeps == []


def test_batch_waits_once_when_a_later_child_fails(tmp_path, sleeps):
    replies = iter([{"status": "success", "returncode": 0}, {"status": "error", "returncode": 1}])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=_png(noisy=True))
        return httpx.Response(200, json=next(replies))

    batch = AgentAction(action_type=ActionType.BATCH, actions=[_INPUT_ACTIONS[0], _INPUT_ACTIONS[2]])
    result = asyncio.run(_wait_executor(handler, tmp_path, 1.5).execute(batch))
    assert not result.success and sleeps == [1.5]


def test_batch_waits_once_when_a_later_child_is_blocked(tmp_path, sleeps):
    executor = _wait_executor(_ok_handler, tmp_path, 1.5)

    async def check(child):
        return "run stopped"

    executor.batch_child_check = check
    batch = AgentAction(action_type=ActionType.BATCH, actions=[_INPUT_ACTIONS[0], _INPUT_ACTIONS[2]])
    result = asyncio.run(executor.execute(batch))
    assert not result.success and result.batch_failed_index == 1 and sleeps == [1.5]


def test_post_action_wait_when_a_batch_fails_on_its_first_child(tmp_path, sleeps):
    batch = AgentAction(action_type=ActionType.BATCH, actions=[_INPUT_ACTIONS[0], _INPUT_ACTIONS[2]])
    result = asyncio.run(_wait_executor(_vm_error_after_first, tmp_path, 1.5).execute(batch))
    assert not result.success and sleeps == [1.5]


def test_run_usage_gaps_counts_missing_and_unreadable_usage(tmp_path):
    (tmp_path / "r1" / "step_1").mkdir(parents=True)
    (tmp_path / "r1" / "step_1" / "computer_use_raw.json").write_text("{}")
    (tmp_path / "r1" / "step_2").mkdir()
    (tmp_path / "r1" / "step_2" / "policy_usage.json").write_text("nope")
    assert bench_runner.run_usage_gaps("r1", tmp_path) == {"steps_without_usage": 1, "unreadable_usage_files": 1}
    assert bench_runner.run_usage_gaps(None, tmp_path) == {"steps_without_usage": 0, "unreadable_usage_files": 0}


def test_after_screenshot_uses_a_short_timeout_and_never_fails_the_action(tmp_path):
    shot_timeouts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/screenshot":
            shot_timeouts.append(request.extensions["timeout"])
            return httpx.Response(200, content=b"png")
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.CLICK, x=7, y=8)))
    assert result.success and Path(result.artifact_path).read_bytes() == b"png"
    # A stuck VM holds the action at most 15 s here, not the 120 s of an action request.
    assert shot_timeouts[-1] == {"connect": 5.0, "read": 15.0, "write": 15.0, "pool": 15.0}

    def stuck(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/screenshot":
            raise httpx.ReadTimeout("stuck", request=request)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(stuck),
                               post_action_wait_s=0)
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.CLICK, x=7, y=8)))
    assert result.success and not result.artifact_path


def test_a_step_that_made_no_model_call_is_no_usage_gap(tmp_path):
    from operon.models.usage import NO_MODEL_CALL, step_missing_usage

    step = tmp_path / "r1" / "step_1"
    step.mkdir(parents=True)
    (step / "computer_use_raw.json").write_text("{}")
    (step / "computer_use_prompt.txt").write_text(f"{NO_MODEL_CALL}: running the calls the person approved.\n")
    assert bench_runner.NO_MODEL_CALL == NO_MODEL_CALL
    assert bench_runner.run_usage_gaps("r1", tmp_path)["steps_without_usage"] == 0
    assert not step_missing_usage(step)
    (step / "computer_use_prompt.txt").write_text("a real prompt")
    assert bench_runner.run_usage_gaps("r1", tmp_path)["steps_without_usage"] == 1
    assert step_missing_usage(step)


def test_usage_gaps_reach_the_task_row_the_summary_and_the_dashboard_flag(monkeypatch, tmp_path):
    from evals import dashboard

    (tmp_path / "r1" / "step_1").mkdir(parents=True)
    (tmp_path / "r1" / "step_1" / "computer_use_raw.json").write_text("{}")
    (tmp_path / "r1" / "step_2").mkdir()
    (tmp_path / "r1" / "step_2" / "policy_usage.json").write_text("nope")
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner, "parse_run_id", lambda text: "r1")
    env = SimpleNamespace(vm_ip="10.1.1.1", server_port=5000, reset=lambda task_config: None, evaluate=lambda: 0.0)
    row = osworld.run_one(env, {"domain": "os", "id": "abc", "instruction": "x"}, {}, max_steps=5, timeout_s=9,
                          settle_s=0, runs_root=str(tmp_path),
                          run=lambda *a, **k: SimpleNamespace(stdout="", stderr="", returncode=0))
    assert row["run_id"] == "r1"
    assert row["steps_without_usage"] == 1 and row["unreadable_usage_files"] == 1
    summary = bench_runner.summarize([row, {**row, "id": "def"}])
    assert summary["steps_without_usage"] == 2 and summary["unreadable_usage_files"] == 2
    assert bench_runner.summarize([{"domain": "os", "passed": True, "cost_usd": 0.0}])["steps_without_usage"] == 0
    # The dashboard reads the same summary keys to flag the run.
    prepared = dashboard.prepare({"suite": "osworld", "summary": summary, "results": []}, {})
    assert "2 steps had no usage file and 2 usage files were unreadable" in prepared["config"]["flagged"]


# ── the fresh look's extra screenshot (KAN-267) ─────────────────


def test_peek_frame_is_one_screenshot_and_no_input(tmp_path):
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return _ok_handler(request)

    frame = asyncio.run(_executor(handler, tmp_path).peek_frame())
    assert frame is not None
    assert (frame.width, frame.height) == (400, 300)
    assert Path(frame.artifact_path).exists()
    assert seen == [("GET", "/screenshot")]


def test_peek_uses_its_own_short_timeout_not_the_shared_one(tmp_path):
    """A hung VM must not hold a click for the client's 120 s timeout; capture keeps the shared one."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.extensions["timeout"]))
        return _ok_handler(request)

    executor = _executor(handler, tmp_path)
    assert asyncio.run(executor.peek_frame()) is not None
    assert seen == [{"connect": 2.5, "read": 2.5, "write": 2.5, "pool": 2.5}]
    asyncio.run(executor.capture())
    assert seen[-1]["read"] == 120.0


def test_a_chord_held_for_a_click_cannot_build_a_snippet():
    with pytest.raises(ValueError, match="f4"):
        _snippet(AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["alt", "F4"]))


@pytest.mark.parametrize(
    ("action_type", "modifiers", "extra", "expected"),
    [
        (ActionType.CLICK, ["alt", "F4"], {}, "during a click; got 'f4'"),
        (ActionType.SCROLL, ["Enter"], {"scroll_amount": -300}, "during a scroll; got 'enter'"),
        (ActionType.DRAG, ["alt", "F4"], {"x_end": 5, "y_end": 6}, "during a drag; got 'f4'"),
        (ActionType.CLICK, ["ctrl-l"], {}, "during a click; got 'ctrl-l'"),
        (ActionType.CLICK, ["ctrl l"], {}, "during a click; got 'ctrl l'"),
        (ActionType.CLICK, ["alt-l"], {}, "during a click; got 'alt-l'"),
        (ActionType.CLICK, ["shift-r"], {}, "during a click; got 'shift-r'"),
        (ActionType.CLICK, ["win-r"], {}, "during a click; got 'win-r'"),
        (ActionType.CLICK, ["win r"], {}, "during a click; got 'win r'"),
    ],
)
def test_a_non_modifier_held_key_is_refused_on_the_host_before_the_vm_is_called(
    tmp_path, action_type, modifiers, extra, expected
):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_executor(handler, tmp_path).execute(
        AgentAction(action_type=action_type, x=1, y=2, modifiers=modifiers, **extra)))

    assert result.success is False
    assert "only shift, ctrl, alt or the Windows/command key can be held " + expected in result.detail
    assert calls == []


@pytest.mark.parametrize(
    ("name", "pressed"), [("shift", "shift"), ("Control", "ctrl"), ("alt", "alt"), ("win", "win"), ("Meta", "win")]
)
def test_a_real_modifier_is_still_held_on_the_vm(tmp_path, name, pressed):
    action = AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=[name])
    result, code = _execute_pointer_action(tmp_path, action)
    assert result.success
    # The finally's ctrl mask tap also says keyDown, so look for the held key's own call.
    assert f"_held.append({pressed!r}); pyautogui.keyDown({pressed!r})" in code
    assert result.detail == f"Executed click holding {pressed} on the OSWorld VM"


def test_a_drag_holds_its_keys_around_the_pointer_move(tmp_path):
    action = AgentAction(action_type=ActionType.DRAG, x=10, y=20, x_end=30, y_end=40, modifiers=["shift"])
    result, code = _execute_pointer_action(tmp_path, action)
    assert result.success
    assert code.index("pyautogui.keyDown('shift')") < code.index("pyautogui.moveTo(10, 20)")
    assert code.index("pyautogui.moveTo(10, 20)") < code.index("finally:")


def test_a_hover_with_held_keys_is_refused_before_the_vm_is_called(tmp_path):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result = asyncio.run(_executor(handler, tmp_path).execute(
        AgentAction(action_type=ActionType.HOVER, x=10, y=20, modifiers=["shift"])))

    assert result.success is False
    assert "keys cannot be held during a hover" in result.detail
    assert calls == []


# -- KAN-301 review notes ------------------------------------------------------------------------


def test_kan_301_with_no_spare_keycode_the_key_is_restored_after_each_special_character(monkeypatch):
    fake = FakeX(monkeypatch, spare=False)
    fake.run(_type_snippet("a–b—c"), monkeypatch)
    kinds = [c[0] for c in fake.calls if c[0] in ("write", "map")]
    # Highest keycode (10) is borrowed; every special character is followed by a restore before the next write.
    assert kinds == ["write", "map", "map", "write", "map", "map", "write", "map"]
    maps = [c for c in fake.calls if c[0] == "map"]
    assert [m[1] for m in maps] == [10] * 5
    assert [m[2] for m in maps] == [(0x1002013,) * 2, (99, 67), (0x1002014,) * 2, (99, 67), (99, 67)]


def test_kan_301_with_a_spare_keycode_the_key_is_restored_once_at_the_end(monkeypatch):
    fake = FakeX(monkeypatch)
    fake.run(_type_snippet("a–b—c"), monkeypatch)
    maps = [c for c in fake.calls if c[0] == "map"]
    assert len(maps) == 3 and maps[-1] == ("map", 8, (0, 0)) and fake.calls[-1] == maps[-1]


def _vm_refusal_executor(tmp_path, posts_before_refusal=0):
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        posts.append(1)
        if len(posts) > posts_before_refusal:
            return httpx.Response(200, json={"status": "error", "returncode": 1})
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    return OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                           post_action_wait_s=0)


def test_kan_301_a_refused_type_on_the_first_command_still_counts_as_input(tmp_path):
    executor = _vm_refusal_executor(tmp_path)
    result, did_input = asyncio.run(executor._execute_one(
        AgentAction(action_type=ActionType.TYPE, text="café", x=3, y=4, clear_before_typing=True)))
    assert not result.success and "VM refused" in result.detail and did_input is True


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("text", ["hello", LONG_CHINESE])
def test_kan_432_a_type_refused_on_the_first_command_confirms_no_text(tmp_path, text, batch):
    executor = _vm_refusal_executor(tmp_path)
    action = AgentAction(action_type=ActionType.TYPE, text=text, x=3, y=4)
    if batch:
        action = AgentAction(action_type=ActionType.BATCH, actions=[action])
    result = asyncio.run(executor.execute(action))
    assert not result.success and "VM refused type: " in result.detail and result.typed_prefix_chars == 0
    # The done check reads this result: the focus click ran, the text is not proven.
    logged, _ = read_rows([{"step_index": 1, "executed_action": result.model_dump(mode="json")}])
    assert check_done("I clicked the field.", logged) == ()
    assert [f.kind for f in check_done(f'I typed "{text[:5]}".', logged)] == ["unlogged_action"]


@pytest.mark.parametrize("batch", [False, True])
def test_kan_457_a_type_refused_on_the_first_command_says_the_field_may_be_half_filled(tmp_path, batch):
    action = AgentAction(action_type=ActionType.TYPE, text="hello", x=3, y=4)
    if batch:
        action = AgentAction(action_type=ActionType.BATCH, actions=[action])
    result = asyncio.run(_vm_refusal_executor(tmp_path).execute(action))
    assert "VM refused type: the field may hold part of the text: " in result.detail
    assert result.typed_prefix_chars == 0


def test_kan_457_a_refused_click_does_not_speak_of_a_half_filled_field(tmp_path):
    action = AgentAction(action_type=ActionType.CLICK, x=3, y=4)
    result = asyncio.run(_vm_refusal_executor(tmp_path).execute(action))
    assert not result.success and "may hold part of the text" not in result.detail


def test_kan_432_a_refused_key_press_has_no_typed_count(tmp_path):
    result = asyncio.run(_vm_refusal_executor(tmp_path).execute(AgentAction(action_type=ActionType.PRESS_KEY, key="enter")))
    assert not result.success and result.typed_prefix_chars is None


@pytest.mark.parametrize(("text", "count"), [("hello", None), (LONG_CHINESE, 0)])
def test_kan_432_no_good_answer_to_the_first_of_many_commands_confirms_no_text(tmp_path, text, count):
    """One command may have typed it all; with more to send, the whole text was surely not typed."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        raise httpx.ReadTimeout("timed out")

    result = asyncio.run(_executor(handler, tmp_path).execute(AgentAction(action_type=ActionType.TYPE, text=text)))
    assert not result.success and "gave no good answer" in result.detail and result.typed_prefix_chars == count


@pytest.mark.parametrize(("action", "said"), [
    (AgentAction(action_type=ActionType.PRESS_KEY, key="enter"),
     "VM refused press_key: the press key may have partly run: "),
    (AgentAction(action_type=ActionType.CLICK, x=3, y=4), "VM refused click: the click may have partly run: "),
    (AgentAction(action_type=ActionType.DRAG, x=1, y=2, x_end=3, y_end=4),
     "VM refused drag: the drag may have partly run, so something may have been dragged or dropped: "),
], ids=["press_key", "click", "drag"])
def test_kan_469_a_refused_command_counts_as_input_and_says_it_may_have_run(tmp_path, action, said):
    result, did_input = asyncio.run(_vm_refusal_executor(tmp_path)._execute_one(action))
    assert not result.success and said in result.detail and did_input is True


@pytest.mark.parametrize("error", [httpx.ConnectTimeout("no connect"), httpx.PoolTimeout("no connection free")])
def test_kan_301_a_type_that_never_connected_is_still_no_input(tmp_path, error):
    def handler(request: httpx.Request) -> httpx.Response:
        raise error

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result, did_input = asyncio.run(executor._execute_one(AgentAction(action_type=ActionType.TYPE, text="hi", x=3, y=4)))
    assert not result.success and did_input is False


def test_kan_301_a_self_overlapping_secret_is_kept_whole_only_where_it_occurs():
    text = "a" * 5000
    plain = type_pieces(text)
    pieces = type_pieces(text, keep_spans=tuple((i, i + 2) for i in range(0, len(text), 2)))
    assert "".join(pieces) == text and len(pieces) > 1  # not one huge uncuttable span
    # Non-overlapping occurrences of "aa" start at even offsets, so every cut is even and splits none.
    assert all(len(p) % 2 == 0 for p in pieces[:-1])
    assert max(len(p) for p in pieces) <= len(plain[0])  # each piece stays within the plain budget


@pytest.mark.parametrize("secret", ['zq"X9\\kv7w', "zq\tX9kv7w", "zqX'9kv7w"], ids=["quote-backslash", "tab", "apostrophe"])
def test_kan_301_a_secrets_repr_form_is_masked_in_a_refusal(tmp_path, monkeypatch, secret):
    import json

    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_SECRETS", "on")
    vault.set_secret("pw", secret)
    # A traceback's source line shows the literal as Python writes it: the repr, with its quotes.
    source_line = f"  pyautogui.write({secret!r}, interval=0.02)"
    forms = [repr(secret), repr(secret)[1:-1]]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        return httpx.Response(200, json={"status": "error", "returncode": 1,
                                         "error": f'File "<string>", line 2\n{source_line}'})

    executor = OSWorldExecutor("http://127.0.0.1:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.TYPE, text="{{secret:pw}}")))
    detail = result.detail
    assert not result.success and "VM refused" in detail
    for form in forms + [secret]:
        assert form not in detail and json.dumps(form)[1:-1] not in detail
    assert vault.REDACTED in detail
    assert not any(secret[i:i + 4] in detail for i in range(len(secret) - 3))


def test_kan_301_a_type_whose_first_command_times_out_counts_as_input(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result, did_input = asyncio.run(executor._execute_one(
        AgentAction(action_type=ActionType.TYPE, text="hi", x=3, y=4)))
    assert not result.success and did_input is True and "type may have partly run" in result.detail


def test_kan_301_a_key_press_that_times_out_counts_as_input(tmp_path):
    # The key may have been pressed before the answer was lost, like any action's command.
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result, did_input = asyncio.run(executor._execute_one(AgentAction(action_type=ActionType.PRESS_KEY, key="enter")))
    assert not result.success and did_input is True and "press_key may have partly run" in result.detail


def test_kan_301_the_after_screenshot_follows_a_refused_type(tmp_path):
    shots = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            shots.append(1)
            return httpx.Response(200, content=_png())
        return httpx.Response(200, json={"status": "error", "returncode": 1})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.TYPE, text="x")))
    assert not result.success and result.artifact_path and shots


def test_kan_301_the_budget_counts_each_commands_fixed_cost():
    from operon.environments.osworld import (
        _ASCII_CHAR_S,
        _ASCII_RUN_S,
        _COMMAND_FIXED_S,
    )

    first = type_pieces("a" * 5000)[0]
    assert _COMMAND_FIXED_S + _ASCII_RUN_S + _ASCII_CHAR_S * len(first) <= _TYPE_BUDGET_S
    assert _COMMAND_FIXED_S + _ASCII_RUN_S + _ASCII_CHAR_S * (len(first) + 2) > _TYPE_BUDGET_S  # near the edge


def test_kan_301_the_executor_cuts_the_text_once(tmp_path, monkeypatch):
    from operon.environments import osworld as module

    calls = []
    real = module.type_pieces
    monkeypatch.setattr(module, "type_pieces", lambda *a, **k: calls.append(1) or real(*a, **k))
    handler = lambda request: httpx.Response(200, json={"status": "success", "returncode": 0})  # noqa: E731
    result = asyncio.run(_executor(handler, tmp_path).execute(
        AgentAction(action_type=ActionType.TYPE, text=LONG_CHINESE)))
    assert result.success and len(calls) == 1


def test_kan_301_snippets_for_pieces_builds_commands_for_each_piece():
    from operon.environments.osworld import snippets_for_pieces

    action = AgentAction(action_type=ActionType.TYPE, text=LONG_CHINESE, x=1, y=2, press_enter=True)
    snippets = snippets_for_pieces(action, type_pieces(LONG_CHINESE))
    assert len(snippets) > 1 and snippets[0].startswith("pyautogui.click(1, 2)")
    assert snippets[-1].endswith("pyautogui.press('enter')")
    click = AgentAction(action_type=ActionType.CLICK, x=1, y=2)
    click_snippets = snippets_for_pieces(click, None)
    assert click_snippets == ["pyautogui.click(1, 2)"]


def test_kan_301_the_executor_cuts_at_the_secrets_real_position(tmp_path, monkeypatch):
    # Text "ab" + secret "aba": a search for "aba" in the resolved "ababa" finds it at offset 0, not at
    # the real offset 2, so only the real span keeps the cut off the secret.
    text = "x" * 1925 + "ab{{secret:pw}}" + "y" * 3000
    scripts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            scripts.append(json.loads(request.content)["command"][2])
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = _secret_executor(tmp_path, monkeypatch, "aba", handler)
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.TYPE, text=text)))
    assert result.success and len(scripts) >= 2
    first, second = (re.search(r"pyautogui\.write\('([^']*)'", s).group(1) for s in scripts[:2])
    assert first.endswith("ab") and not first.endswith("abab")
    assert second.startswith("aba")


@pytest.mark.parametrize("error", [
    httpx.RemoteProtocolError("server disconnected"),
    httpx.ReadError("connection reset"),
    httpx.ReadTimeout("timed out"),
    httpx.WriteTimeout("timed out"),
    httpx.WriteError("broken pipe"),
    httpx.CloseError("reset on close"),
    httpx.DecodingError("bad gzip"),
    "status500",
    "not_json",
    "json_list",
])
def test_kan_301_a_type_whose_first_command_may_have_reached_the_vm_counts_as_input(tmp_path, monkeypatch, error):
    secret = "Zq9-hidden-value"

    def handler(request: httpx.Request) -> httpx.Response:
        if error == "status500":
            return httpx.Response(500, json={"error": request.content.decode()})
        if error == "not_json":
            return httpx.Response(200, content=b"<html>" + request.content + b"</html>")
        if error == "json_list":
            return httpx.Response(200, json=["ok"])
        raise error

    executor = _secret_executor(tmp_path, monkeypatch, secret, handler)
    result, did_input = asyncio.run(executor._execute_one(
        AgentAction(action_type=ActionType.TYPE, text="{{secret:pw}}", x=3, y=4)))
    assert not result.success and did_input is True and "may have partly run" in result.detail
    assert secret not in result.detail and "hidden-value" not in result.detail


@pytest.mark.parametrize("status", [None, 404])
def test_kan_301_a_connect_error_on_a_type_is_still_no_input(tmp_path, status):
    # A connect error, or a 4xx such as a missing /execute endpoint: the command never ran.
    def handler(request: httpx.Request) -> httpx.Response:
        if status is not None:
            return httpx.Response(status, json={"error": "not found"})
        raise httpx.ConnectError("refused")

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result, did_input = asyncio.run(executor._execute_one(AgentAction(action_type=ActionType.TYPE, text="hi")))
    assert not result.success and did_input is False


def test_kan_301_a_no_input_error_is_masked_too(tmp_path, monkeypatch):
    # The outer handler (nothing ran) masks a secret like every other path, should an error ever name it.
    secret = "Zq9-hidden-value"

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"refused while sending {secret}")

    executor = _secret_executor(tmp_path, monkeypatch, secret, handler)
    result, did_input = asyncio.run(executor._execute_one(
        AgentAction(action_type=ActionType.TYPE, text="{{secret:pw}}", x=3, y=4)))
    assert not result.success and did_input is False and "unreachable" in result.detail
    assert secret not in result.detail and "hidden-value" not in result.detail


@pytest.mark.parametrize("body", [b"<html>", b'["ok"]', "timeout", "status500"])
@pytest.mark.parametrize("action", [
    AgentAction(action_type=ActionType.CLICK, x=3, y=4),
    AgentAction(action_type=ActionType.LAUNCH_APP, text="__first__"),
])
def test_kan_301_a_reply_that_may_follow_any_actions_command_fails_it_as_input(tmp_path, monkeypatch, body, action):
    # The command ran before the reply came back unreadable: fail the step, never crash it.
    if action.action_type is ActionType.LAUNCH_APP:
        from operon.agent import app_catalog

        name = next(iter(app_catalog.launch_targets()))
        action = action.model_copy(update={"text": name})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        if body == "timeout":
            raise httpx.ReadTimeout("timed out")
        if body == "status500":
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, content=body)

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result, did_input = asyncio.run(executor._execute_one(action))
    assert not result.success and did_input is True and "may have" in result.detail


@pytest.mark.parametrize("failure", ["status404", "connect"])
@pytest.mark.parametrize("action", [
    AgentAction(action_type=ActionType.CLICK, x=3, y=4),
    AgentAction(action_type=ActionType.PRESS_KEY, key="enter"),
    AgentAction(action_type=ActionType.LAUNCH_APP, text="__first__"),
])
def test_kan_301_an_action_that_never_reached_the_vm_is_no_input(tmp_path, action, failure):
    if action.action_type is ActionType.LAUNCH_APP:
        from operon.agent import app_catalog

        action = action.model_copy(update={"text": next(iter(app_catalog.launch_targets()))})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        if failure == "connect":
            raise httpx.ConnectError("refused")
        return httpx.Response(404, json={"error": "no such endpoint"})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0)
    result, did_input = asyncio.run(executor._execute_one(action))
    assert not result.success and did_input is False and "unreachable" in result.detail


def test_kan_301_the_stop_check_between_pieces_never_sees_a_secrets_value(tmp_path, monkeypatch):
    # The check gets the model's action (with the placeholder), never the text with the value filled in.
    secret = "Zq9-hidden-value"
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = _secret_executor(tmp_path, monkeypatch, secret, handler)

    async def check(child):
        seen.append(child.text)
        return None

    executor.batch_child_check = check
    text = "x" * 3000 + "{{secret:pw}}" + "y" * 3000
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.TYPE, text=text)))
    assert result.success and seen
    assert all(t == text and secret not in t for t in seen)


# KAN-324: exercise the actual generated script, not just its printed key names.
@pytest.mark.parametrize(("name", "expected"), [
    (" ", " "), ("\t", "\t"), ("\n", "\n"), ("\r", "\r"),
    ("minus", "-"), ("plus", "+"), ("equal", "="), ("equals", "="),
    ("page down", "pagedown"), ("page up", "pageup"),
    ("Caps_Lock", "capslock"), ("Num_Lock", "numlock"), ("Scroll_Lock", "scrolllock"),
    ("Super_L", "win"), ("Super_R", "win"), ("Win_L", "win"), ("Win_R", "win"),
    ("Control_L", "ctrl"), ("Control_R", "ctrl"), ("Ctrl_L", "ctrl"), ("Ctrl_R", "ctrl"),
    ("Alt_L", "alt"), ("Alt_R", "alt"), ("Shift_L", "shift"), ("Shift_R", "shift"),
    ("Menu", "apps"), ("Print", "print"), ("Prior", "pageup"), ("Next", "pagedown"),
    ("Back_Space", "backspace"),
    ("period", "."), ("comma", ","), ("slash", "/"), ("semicolon", ";"), ("apostrophe", "'"),
    ("bracketleft", "["), ("bracketright", "]"), ("backslash", "\\"), ("grave", "`"),
    ("asterisk", "*"), ("underscore", "_"), ("colon", ":"), ("quotedbl", '"'),
    ("exclam", "!"), ("at", "@"), ("numbersign", "#"), ("dollar", "$"), ("percent", "%"),
    ("asciicircum", "^"), ("ampersand", "&"), ("parenleft", "("), ("parenright", ")"),
    ("braceleft", "{"), ("braceright", "}"), ("bar", "|"), ("less", "<"), ("greater", ">"),
    ("question", "?"), ("asciitilde", "~"), ("ISO_Left_Tab", "tab"),
    ("KP_Equal", "="), ("KP_Separator", "separator"), ("KP_Delete", "delete"),
    ("KP_Home", "home"), ("KP_End", "end"), ("KP_Up", "up"), ("KP_Down", "down"),
    ("KP_Left", "left"), ("KP_Right", "right"), ("KP_Page_Up", "pageup"), ("KP_Page_Down", "pagedown"),
    ("KP_Prior", "pageup"), ("KP_Next", "pagedown"), ("KP_Insert", "insert"),
    ("KP_Tab", "tab"), ("KP_Space", "space"),
    *((f"{prefix}{i}", f"num{i}") for prefix in ("kp_", "numpad", "numpad_") for i in range(10)),
    *((f"{prefix}{name}", name) for prefix in ("kp_", "numpad", "numpad_")
      for name in ("add", "subtract", "multiply", "divide", "decimal", "enter")),
])
def test_kan_324_translated_key(name, expected):
    assert expected in KNOWN_KEYS
    calls = []
    fake = SimpleNamespace(KEYBOARD_KEYS=[expected], press=lambda key: calls.append(key))
    exec(_snippet(AgentAction(action_type=ActionType.PRESS_KEY, key=name)), {"pyautogui": fake})
    assert calls == [expected]


@pytest.mark.parametrize(("name", "expected"), [
    ("ctrl+minus", ("ctrl", "-")), ("ctrl++", ("ctrl", "+")),
    ("ctrl+ +", ("ctrl", "+")), ("ctrl+ +s", ("ctrl", "+", "s")),
    ("ctrl+  + s", ("ctrl", "+", "s")),
    ("ctrl+plus", ("ctrl", "+")), ("+", ("+",)), (" ctrl + + ", ("ctrl", "+")),
    (" ", ("space",)), ("ctrl+ ", ("ctrl", "space")), ("ctrl+\t", ("ctrl", "tab")),
    ("ctrl+page down", ("ctrl", "pagedown")),
])
def test_kan_324_hotkey_retains_punctuation(name, expected):
    calls = []
    fake = SimpleNamespace(KEYBOARD_KEYS=list(expected), hotkey=lambda *keys: calls.append(keys))
    exec(_snippet(AgentAction(action_type=ActionType.HOTKEY, key=name)), {"pyautogui": fake})
    assert calls == [expected]


async def _refused_on_host(tmp_path, action):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result, did_input = await _executor(handler, tmp_path)._execute_one(action)
    assert not result.success and not did_input and calls == []
    assert result.failure_category is FailureCategory.EXECUTION_ERROR
    return result


@pytest.mark.parametrize("kind", [ActionType.PRESS_KEY, ActionType.HOTKEY])
@pytest.mark.parametrize("key", [
    "altleft+f4", "Alt_L+F4", "ALTRIGHT + F4", "option+f4", "f4+alt",
    "ctrl+alt+f4", "alt+fn+F4", "alt left+f4", "alt+f 4", "shift+alt_r+f4", "Alt+F4",
])
@pytest.mark.parametrize("in_batch", [False, True])
async def test_kan_324_blocked_chord_never_reaches_vm(tmp_path, kind, key, in_batch):
    action = AgentAction(action_type=kind, key=key)
    if in_batch:
        action = AgentAction(action_type=ActionType.BATCH, actions=[
            AgentAction(action_type=ActionType.WAIT, wait_ms=1), action])
    result = await _refused_on_host(tmp_path, action)
    assert "alt+f4 is blocked for safety — use the stop action instead of closing windows" in result.detail
    assert result.batch_failed_index == (1 if in_batch else None)


@pytest.mark.parametrize(("kind", "key", "unknown"), [
    (ActionType.PRESS_KEY, "KP_Begin", ["kp_begin"]),
    (ActionType.PRESS_KEY, "bogus", ["bogus"]), (ActionType.HOTKEY, "ctrl+bogus+weird", ["bogus", "weird"]),
])
async def test_kan_324_unknown_key_refused_on_host(tmp_path, kind, key, unknown):
    result = await _refused_on_host(tmp_path, AgentAction(action_type=kind, key=key))
    assert result.detail == unknown_key_message(unknown, key)


@pytest.mark.parametrize(("kind", "key"), [
    (ActionType.PRESS_KEY, "f24"), (ActionType.HOTKEY, "ctrl+f24"),
])
async def test_kan_324_vm_key_list_refuses_before_press_and_reports_error(tmp_path, kind, key):
    calls = []
    fake = SimpleNamespace(KEYBOARD_KEYS=["ctrl"], press=lambda *keys: calls.append(keys),
                           hotkey=lambda *keys: calls.append(keys))

    def handler(request):
        script = json.loads(request.content)["command"][2]
        # Skip the import of real pyautogui, use the VM's own (here deliberately smaller) key list.
        try:
            exec(script.split("\n", 1)[1], {"pyautogui": fake})
        except SystemExit as exc:
            return httpx.Response(200, json={"status": "error", "returncode": 1, "error": str(exc)})
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result, did_input = await _executor(handler, tmp_path)._execute_one(AgentAction(action_type=kind, key=key))
    assert not result.success and not did_input and calls == []
    assert result.failure_category is FailureCategory.EXECUTION_ERROR
    assert unknown_key_message(["f24"], key) in result.detail
    assert "may have partly run" not in result.detail  # KAN-469: the guard stopped it before any key


@pytest.mark.parametrize(("kind", "key"), [
    (ActionType.HOTKEY, "ctrl+"), (ActionType.HOTKEY, "++"),
    (ActionType.HOTKEY, ""), (ActionType.PRESS_KEY, ""),
])
async def test_kan_324_empty_key_refused_on_host(tmp_path, kind, key):
    # Empty strings are normally rejected by the schema; exercise the executor too.
    action = AgentAction(action_type=kind, key="a").model_copy(update={"key": key})
    result = await _refused_on_host(tmp_path, action)
    assert result.detail == f"Empty key name in '{key}'; nothing was pressed"


@pytest.mark.parametrize("key", [" ", "\t", "\n", "\r", "print"])
async def test_kan_324_native_press_key_reaches_vm(tmp_path, key):
    calls = []
    fake = SimpleNamespace(KEYBOARD_KEYS=KNOWN_KEYS, press=calls.append)

    def handler(request):
        script = json.loads(request.content)["command"][2]
        exec(script.split("\n", 1)[1], {"pyautogui": fake})
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    result, did_input = await _executor(handler, tmp_path)._execute_one(
        AgentAction(action_type=ActionType.PRESS_KEY, key=key)
    )
    assert result.success and did_input
    assert calls == [key]


@pytest.mark.parametrize("mapping", [{"ctrl": 37}, {"ctrl": 37, "fn": None}, {"ctrl": 37, "fn": 0}])
def test_vm_keyboard_mapping_refuses_unmapped_keys(mapping):
    calls = []
    raw = "ctrl+fn"
    fake = SimpleNamespace(
        KEYBOARD_KEYS=KNOWN_KEYS,
        platformModule=SimpleNamespace(__name__="pyautogui._pyautogui_x11", keyboardMapping=mapping),
        hotkey=lambda *keys: calls.append(keys),
    )
    with pytest.raises(SystemExit) as exc:
        exec(_snippet(AgentAction(action_type=ActionType.HOTKEY, key=raw)), {"pyautogui": fake})
    assert str(exc.value) == unknown_key_message(["fn"], raw)
    assert calls == []


def test_vm_keyboard_mapping_accepts_zero_on_non_x11():
    calls = []
    raw = "a"
    fake = SimpleNamespace(
        KEYBOARD_KEYS=KNOWN_KEYS,
        platformModule=SimpleNamespace(__name__="pyautogui._pyautogui_osx", keyboardMapping={raw: 0}),
        press=lambda key: calls.append(key),
    )
    exec(_snippet(AgentAction(action_type=ActionType.PRESS_KEY, key=raw)), {"pyautogui": fake})
    assert calls == [raw]


def test_less_than_uses_xtest_in_ascii_text(monkeypatch):
    fake = FakeX(monkeypatch)
    fake.run(_type_snippet("a<b>c"), monkeypatch)
    assert fake.calls == [
        ("write", "a"),
        ("map", 8, (0x3C, 0x3C)), ("sleep", 0.05), ("xtest", 2, 8), ("xtest", 3, 8), ("sleep", 0.05),
        ("write", "b>c"),
        ("sleep", 0.2), ("map", 8, (0, 0)),
    ]


@pytest.mark.parametrize(("secret", "template", "expected"), [
    ("left<right", "{{secret:pw}}", "left<right"),
    ("hidden-value", "{{secret:pw}}<tail", "hidden-value<tail"),
])
def test_ascii_secret_with_less_than_uses_xtest_and_masks_failed_reply(tmp_path, monkeypatch, secret, template, expected):
    fake = FakeX(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(404)
        script = json.loads(request.content)["command"][2]
        fake.run(script, monkeypatch)
        return httpx.Response(200, json={"status": "error", "returncode": 1, "error": f"bad: {secret}"})

    executor = _secret_executor(tmp_path, monkeypatch, secret, handler)
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.TYPE, text=template)))
    assert not result.success and "VM refused" in result.detail
    assert "[secret]" in result.detail and secret not in result.model_dump_json()
    assert result.action.text == template
    typed = [c[1] if c[0] == "write" else "<" for c in fake.calls if c[0] == "write" or c[:2] == ("xtest", 2)]
    assert "".join(typed) == expected
    assert ("map", 8, (0x3C, 0x3C)) in fake.calls
    assert ("xtest", 3, 8) in fake.calls
    assert fake.calls[-1] == ("map", 8, (0, 0))


# --- KAN-370: the step's screenshot is tried again on a 5xx or a dropped connection ----------------------------


def _flaky_screenshot(tmp_path, answers, monkeypatch):
    """An executor whose /screenshot gives each answer in turn: an int is that status, an exception class is raised,
    "ok" is a PNG. Pauses are recorded instead of slept; the timeout each request got is recorded too."""
    import operon.environments.osworld as osworld_module

    calls, pauses = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/screenshot"
        calls.append(request.extensions.get("timeout"))
        answer = answers[min(len(calls) - 1, len(answers) - 1)]
        if answer == "ok":
            return httpx.Response(200, content=_png())
        if isinstance(answer, int):
            return httpx.Response(answer)
        raise answer("simulated", request=request)

    async def fake_sleep(seconds):
        pauses.append(seconds)

    monkeypatch.setattr(osworld_module.asyncio, "sleep", fake_sleep)
    return _executor(handler, tmp_path), calls, pauses


def test_a_500_screenshot_is_tried_again_and_the_step_goes_on(tmp_path, monkeypatch):
    """Dec 15 run, vs_code 9439a27b: one 500 from /screenshot ended the task. Now the next try is used."""
    executor, calls, pauses = _flaky_screenshot(tmp_path, [500, "ok"], monkeypatch)
    frame = asyncio.run(executor.capture())
    assert (frame.width, frame.height) == (400, 300) and len(calls) == 2 and pauses == [1.0]
    assert executor._seen_png is not None  # the retried screenshot is the one the model decides on


def test_a_dropped_connection_is_tried_again(tmp_path, monkeypatch):
    executor, calls, pauses = _flaky_screenshot(tmp_path, [httpx.ConnectError, httpx.RemoteProtocolError, "ok"], monkeypatch)
    asyncio.run(executor.capture())
    assert len(calls) == 3 and pauses == [1.0, 2.0]


def test_a_screenshot_that_keeps_failing_still_ends_the_step_after_three_tries(tmp_path, monkeypatch):
    """After the last try the VM's failure is labelled an environment error (KAN-369), with the 503 as its cause."""
    from operon.environments.base import EnvironmentUnavailableError

    executor, calls, pauses = _flaky_screenshot(tmp_path, [503], monkeypatch)
    with pytest.raises(EnvironmentUnavailableError, match="HTTP 503") as info:
        asyncio.run(executor.capture())
    assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
    assert len(calls) == 3 and pauses == [1.0, 2.0]


@pytest.mark.parametrize("answer", [404, httpx.ReadTimeout])
def test_a_4xx_or_a_timeout_is_not_tried_again(tmp_path, monkeypatch, answer):
    """A 4xx is a real refusal; a timeout already waited the client's full limit."""
    from operon.environments.base import EnvironmentUnavailableError

    executor, calls, pauses = _flaky_screenshot(tmp_path, [answer, "ok"], monkeypatch)
    with pytest.raises(EnvironmentUnavailableError) as info:
        asyncio.run(executor.capture())
    assert isinstance(info.value.__cause__, (httpx.HTTPStatusError, httpx.ReadTimeout))
    assert len(calls) == 1 and pauses == []


def test_each_retry_is_bounded_by_the_time_left(tmp_path, monkeypatch):
    """The first try keeps the client's limit; a retry gets at most what is left of the budget, never 120 s."""
    import operon.environments.osworld as osworld_module

    executor, calls, _ = _flaky_screenshot(tmp_path, [500, "ok"], monkeypatch)
    asyncio.run(executor.capture())
    assert calls[0]["read"] == 120.0
    # The time left is measured after the pause (not slept here), so the retry gets at most the budget.
    assert calls[1]["read"] < osworld_module._CAPTURE_RETRY_BUDGET_S
    assert calls[1]["connect"] <= 10.0  # the connect cap stays at most the client's own 10 s


def test_a_retry_that_trickles_is_cut_at_the_budget_not_per_read(tmp_path, monkeypatch):
    """httpx's timeout limits each read, so a server that keeps sending slow chunks could hold a retry past the
    budget (Codex on #505). The whole retry is bounded by the time left, and ends as a timeout."""
    import time as real_time

    import operon.environments.osworld as osworld_module

    # A retry is made only if budget - elapsed - 1 s pause >= 1 s, so 5 s leaves 3 s of slack before the first
    # request for a slow runner (KAN-211: margin several times the worst sample; 2.5 s left only 0.5 s). The
    # hung retry then waits the ~4 s left, so the test takes about 4 s.
    monkeypatch.setattr(osworld_module, "_CAPTURE_RETRY_BUDGET_S", 5.0)
    executor, calls, pauses = _flaky_screenshot(tmp_path, [500], monkeypatch)
    real_grab = executor._grab
    hung = []

    async def grab(timeout=httpx.USE_CLIENT_DEFAULT):
        if not calls:
            return await real_grab(timeout=timeout)
        hung.append(timeout)
        await asyncio.Event().wait()  # a request whose answer never finishes, whatever its per-read limit

    monkeypatch.setattr(executor, "_grab", grab)
    from operon.environments.base import EnvironmentUnavailableError

    started = real_time.monotonic()
    with pytest.raises(EnvironmentUnavailableError) as info:
        asyncio.run(executor.capture())
    assert isinstance(info.value.__cause__, httpx.TimeoutException)
    assert len(calls) == 1 and len(hung) == 1 and pauses == [1.0]
    # Cut at the ~4 s left (the pause is not slept here); without the bound it would wait forever, so the
    # limit has a wide margin for a slow CI machine.
    assert real_time.monotonic() - started < 10.0


def test_no_retry_once_the_budget_is_spent(tmp_path, monkeypatch):
    """A retry that would not fit in the time left (pause plus at least a second for the request) is not made."""
    import operon.environments.osworld as osworld_module
    from operon.environments.base import EnvironmentUnavailableError

    monkeypatch.setattr(osworld_module, "_CAPTURE_RETRY_BUDGET_S", 1.5)  # 1 s pause leaves under a second
    executor, calls, pauses = _flaky_screenshot(tmp_path, [500, "ok"], monkeypatch)
    with pytest.raises(EnvironmentUnavailableError) as info:
        asyncio.run(executor.capture())
    assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
    assert len(calls) == 1 and pauses == []


def test_the_fresh_look_peek_is_not_retried(tmp_path, monkeypatch):
    """The peek keeps its own short bound (KAN-266): it is not wrapped in the step screenshot's retries."""
    from operon.environments.base import EnvironmentUnavailableError

    executor, calls, pauses = _flaky_screenshot(tmp_path, [500, "ok"], monkeypatch)
    with pytest.raises(EnvironmentUnavailableError) as info:
        asyncio.run(executor.peek_frame())
    assert isinstance(info.value.__cause__, httpx.HTTPStatusError)
    assert len(calls) == 1 and pauses == []


def test_smart_capture_keeps_small_frames_while_the_vm_screen_settles(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_SMART_CAPTURE", "true")
    shades = iter([0, 90, 180])

    def handler(request):
        if request.url.path == "/screenshot":
            shade = next(shades, 255)
            return httpx.Response(200, content=_png((shade, shade, shade)))
        return httpx.Response(200, json={"status": "success", "output": "", "returncode": 0})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0.5)

    async def run():
        await executor.execute(AgentAction(action_type=ActionType.PRESS_KEY, key="enter"))
        return executor.pop_small_frames(), executor.pop_small_frames()

    frames, again = asyncio.run(run())
    assert len(frames) == 4 and again == []


async def test_live_frame_is_only_for_the_run_on_the_vm(tmp_path):
    """Another run on screen (a browser run) must not get the VM's picture (KAN-606)."""
    paths: list[str] = []

    def handler(request):
        paths.append(request.url.path)
        return httpx.Response(200, content=b"vm screen")

    executor = _executor(handler, tmp_path)
    assert await executor.live_frame_png("run-1") is None  # no run yet
    executor.set_current_run_id("run-1")
    assert await executor.live_frame_png("browser-run") is None
    assert await executor.live_frame_png(None) is None
    assert paths == []
    assert await executor.live_frame_png("run-1") == b"vm screen"
    assert paths == ["/screenshot"]
    await executor.aclose()


def test_kan_626_a_stored_secret_in_a_short_refusal_is_masked(tmp_path, monkeypatch):
    secret = "Zq9" + "w" * 20  # the whole reply is under the cut

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200, content=b"")
        return httpx.Response(200, json={"status": "error", "returncode": 1, "error": secret})

    executor = _secret_executor(tmp_path, monkeypatch, secret, handler)
    result = asyncio.run(executor.execute(AgentAction(action_type=ActionType.CLICK, x=1, y=1)))
    assert not result.success and "VM refused" in result.detail and "Zq9w" not in result.detail
