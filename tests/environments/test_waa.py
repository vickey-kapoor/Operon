"""Windows Agent Arena provider and Windows guest of the OSWorld executor (KAN-184): no VM, no network, no model."""

from __future__ import annotations

import asyncio
import ctypes
import json

import httpx
import pytest

from operon.core.settings import benchmark_run, get_settings
from operon.environments.osworld import (
    _WINDOWS_INPUT_STRUCTS,
    LINUX_GUEST,
    WINDOWS_GUEST,
    OSWorldExecutor,
    snippets_for_pieces,
    type_pieces,
)
from operon.environments.registry import get_provider, provider_names
from operon.environments.waa import WAAProvider
from operon.models.policy import ActionType, AgentAction


def _executor(tmp_path, posts, guest=WINDOWS_GUEST):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/screenshot":
            return httpx.Response(404)  # the servo skips on a screenshot it cannot read
        posts.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    return OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                           post_action_wait_s=0, guest=guest)


def _run(executor, action):
    return asyncio.run(executor.execute(action))


def test_registry_builds_the_waa_provider_for_windows(monkeypatch):
    monkeypatch.setenv("OPERON_WAA_URL", "http://20.20.20.21:5000/")
    assert "waa" in provider_names()
    provider = get_provider("waa")
    assert isinstance(provider, WAAProvider)
    assert provider.platform() == "windows"
    assert provider.url == "http://20.20.20.21:5000"
    assert provider.runs_on_host is False and provider.throwaway and provider.external_machine
    assert "Windows Agent Arena" in provider.summary and "KAN-184" in provider.summary


def test_waa_settings_are_read_and_clamped(monkeypatch):
    monkeypatch.setenv("OPERON_WAA_URL", " http://10.0.0.5:5000 ")
    monkeypatch.setenv("OPERON_WAA_POST_ACTION_WAIT_S", "99")
    assert get_settings().waa_url == "http://10.0.0.5:5000"
    assert get_settings().waa_post_action_wait_s == 10.0
    monkeypatch.delenv("OPERON_WAA_POST_ACTION_WAIT_S")
    assert get_settings().waa_post_action_wait_s == 2.0


def test_waa_counts_as_a_benchmark_run(monkeypatch):
    assert benchmark_run(False, "waa") and benchmark_run(False, "osworld") and not benchmark_run(False, "live")
    monkeypatch.setenv("OPERON_ENVIRONMENT", "waa")
    assert get_settings().is_benchmark_run


def test_check_needs_a_url(monkeypatch):
    monkeypatch.setenv("OPERON_TOOLS", "off")
    result = WAAProvider(url="").check()
    assert not result.ok and "OPERON_WAA_URL" in result.problems[0]


def test_check_refuses_tools_and_structure_before_asking_the_vm(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not call the VM")

    monkeypatch.setattr(httpx, "get", boom)
    monkeypatch.setenv("OPERON_TOOLS", "on")
    monkeypatch.setenv("OPERON_STRUCTURE", "off")
    result = WAAProvider(url="http://vm:5000").check()
    assert not result.ok and "OPERON_TOOLS=off" in result.problems[0]
    monkeypatch.setenv("OPERON_TOOLS", "off")
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    result = WAAProvider(url="http://vm:5000").check()
    assert not result.ok and "OPERON_STRUCTURE=off" in result.problems[0]


def test_check_passes_on_a_screenshot_and_fails_without_one(monkeypatch):
    monkeypatch.setenv("OPERON_TOOLS", "off")
    monkeypatch.setenv("OPERON_STRUCTURE", "off")
    monkeypatch.setattr(httpx, "get", lambda url, **k: httpx.Response(200, content=b"png"))
    assert WAAProvider(url="http://vm:5000").check().ok
    monkeypatch.setattr(httpx, "get", lambda url, **k: httpx.Response(500))
    assert not WAAProvider(url="http://vm:5000").check().ok

    def down(url, **k):
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(httpx, "get", down)
    assert not WAAProvider(url="http://vm:5000").check().ok


def test_build_executor_is_the_bare_windows_executor(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_TOOLS", "all")
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    monkeypatch.setenv("OPERON_WAA_POST_ACTION_WAIT_S", "0")
    monkeypatch.setenv("OPERON_DESKTOP_ARTIFACTS_ROOT", str(tmp_path))
    executor = WAAProvider(url="http://vm:5000").build_executor()
    assert type(executor) is OSWorldExecutor  # never wrapped in a ToolExecutor
    assert executor._guest is WINDOWS_GUEST and executor._post_action_wait_s == 0
    assert executor.structure_backend is None  # even with OPERON_STRUCTURE=on


def test_a_click_runs_with_python_not_python3(tmp_path):
    posts: list = []
    assert _run(_executor(tmp_path, posts), AgentAction(action_type=ActionType.CLICK, x=7, y=8)).success
    assert posts[0]["command"][:2] == ["python", "-c"] and "pyautogui.click(7, 8)" in posts[0]["command"][2]
    assert posts[0]["shell"] is False


def test_ascii_type_uses_pyautogui_write(tmp_path):
    posts: list = []
    assert _run(_executor(tmp_path, posts), AgentAction(action_type=ActionType.TYPE, text="hello")).success
    script = posts[0]["command"][2]
    assert posts[0]["command"][0] == "python"
    assert "pyautogui.write('hello', interval=0.02)" in script and "SendInput" not in script


def test_non_ascii_type_uses_sendinput_unicode_and_no_xlib(tmp_path):
    posts: list = []
    assert _run(_executor(tmp_path, posts), AgentAction(action_type=ActionType.TYPE, text="caf\u00e9 \U0001f600")).success
    script = posts[0]["command"][2]
    assert "SendInput" in script and "KEYEVENTF_UNICODE" in script
    assert "Xlib" not in script and "xtest" not in script
    compile(script, "<waa type>", "exec")


def test_the_linux_typer_is_unchanged_and_the_windows_one_compiles():
    action = AgentAction(action_type=ActionType.TYPE, text="\u00e9")
    linux = "\n".join(snippets_for_pieces(action, type_pieces("\u00e9")) or [])
    assert "Xlib" in linux and "SendInput" not in linux
    assert linux == "\n".join(snippets_for_pieces(action, type_pieces("\u00e9"), guest=LINUX_GUEST) or [])
    compile(WINDOWS_GUEST.typer, "<windows typer>", "exec")


def test_the_input_struct_is_40_bytes_on_64_bit():
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        pytest.skip("the 40-byte layout is the 64-bit one")
    namespace: dict = {}
    exec(_WINDOWS_INPUT_STRUCTS, namespace)  # the structs need no windll, so they build on any OS
    assert ctypes.sizeof(namespace["_INPUT"]) == 40
    assert ctypes.sizeof(namespace["_KEYBDINPUT"]) == 24
    assert namespace["_INPUT"].u.offset == 8


def test_launch_app_uses_cmd_start_with_the_windows_catalog(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "waa")
    monkeypatch.setenv("OPERON_DESKTOP_PLATFORM", "linux")  # the host running the runner is Linux
    posts: list = []
    result = _run(_executor(tmp_path, posts), AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad"))
    assert result.success, result.detail
    assert posts[0]["command"] == ["cmd", "/c", "start", "", "notepad.exe"]


def test_the_linux_guest_still_uses_python3_and_bash(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    posts: list = []
    executor = _executor(tmp_path, posts, guest=LINUX_GUEST)
    _run(executor, AgentAction(action_type=ActionType.CLICK, x=7, y=8))
    _run(executor, AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad"))
    assert posts[0]["command"][:2] == ["python3", "-c"]
    assert posts[1]["command"] == ["bash", "-c", "DISPLAY=:0 nohup gedit >/dev/null 2>&1 &"]


def test_structure_backend_exists_on_the_linux_guest_only(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    assert _executor(tmp_path, [], guest=LINUX_GUEST).structure_backend is not None
    assert _executor(tmp_path, []).structure_backend is None


# ── KAN-184 review fixes ──────────────────────────────────────────

def _scroll(tmp_path, guest, **kw):
    posts: list = []
    assert _run(_executor(tmp_path, posts, guest=guest), AgentAction(action_type=ActionType.SCROLL, **kw)).success
    return posts[0]["command"][2]


def test_windows_vertical_scroll_sends_raw_wheel_units(tmp_path):
    from operon.executor.scroll_units import WIN_WHEEL_DELTA, wheel_clicks

    script = _scroll(tmp_path, WINDOWS_GUEST, x=10, y=20, scroll_amount=300)
    units = wheel_clicks(300) * WIN_WHEEL_DELTA
    # Windows' wheel event does not move the pointer, so the script moves it first.
    assert script.endswith(f"pyautogui.moveTo(10, 20)\npyautogui.scroll({units})")


def test_windows_horizontal_scroll_sends_a_horizontal_wheel_event(tmp_path):
    from operon.executor.scroll_units import WIN_WHEEL_DELTA, wheel_clicks

    script = _scroll(tmp_path, WINDOWS_GUEST, x=10, y=20, scroll_amount=300, horizontal=True)
    assert "hscroll" not in script and "pyautogui.moveTo(10, 20)" in script
    assert f"mouse_event(4096, 0, 0, {wheel_clicks(300) * WIN_WHEEL_DELTA}, 0)" in script


def test_linux_scroll_snippet_sends_one_click_at_a_time(tmp_path):
    """The Linux guest gets one wheel click a call (KAN-463); only Windows gets one event for the whole scroll."""
    for horizontal, fn in ((False, "scroll"), (True, "hscroll")):
        script = _scroll(tmp_path, LINUX_GUEST, x=10, y=20, scroll_amount=300, horizontal=horizontal)
        assert script.endswith(f"for _ in range(2):\n    pyautogui.{fn}(1, x=10, y=20, _pause=False)\n"
                               f"    time.sleep(0.03)\npyautogui.{fn}(1, x=10, y=20)")


def test_waa_catalog_has_no_office_and_launches_libreoffice_calc(monkeypatch, tmp_path):
    from operon.agent.app_catalog import WAA_APP_LAUNCH_TARGETS, launch_targets

    monkeypatch.setenv("OPERON_ENVIRONMENT", "waa")
    monkeypatch.setenv("OPERON_DESKTOP_PLATFORM", "linux")
    assert launch_targets() is WAA_APP_LAUNCH_TARGETS
    for name in ("word", "excel", "powerpoint"):
        assert name not in WAA_APP_LAUNCH_TARGETS
    posts: list = []
    action = AgentAction(action_type=ActionType.LAUNCH_APP, text="libreoffice calc")
    assert _run(_executor(tmp_path, posts), action).success
    assert posts[0]["command"] == ["cmd", "/c", "start", "", "soffice", "--calc"]


def test_waa_catalog_has_no_bare_calc_names():
    from operon.agent.app_catalog import WAA_APP_LAUNCH_TARGETS

    assert "calc" not in WAA_APP_LAUNCH_TARGETS and "calc spreadsheet" not in WAA_APP_LAUNCH_TARGETS
    assert WAA_APP_LAUNCH_TARGETS["calculator"] == "calc.exe"
    assert WAA_APP_LAUNCH_TARGETS["libreoffice calc"] == "soffice --calc"


def test_waa_catalog_values_have_no_shell_metacharacters():
    from operon.agent.app_catalog import WAA_APP_LAUNCH_TARGETS

    for value in WAA_APP_LAUNCH_TARGETS.values():
        assert not set(value) & set('&|<>^"'), value


def test_check_refuses_a_linux_desktop_platform(monkeypatch):
    monkeypatch.setenv("OPERON_TOOLS", "off")
    monkeypatch.setenv("OPERON_STRUCTURE", "off")
    monkeypatch.setenv("OPERON_DESKTOP_PLATFORM", "linux")
    result = WAAProvider(url="http://vm:5000").check()
    assert not result.ok and "OPERON_DESKTOP_PLATFORM" in result.problems[0]


# ── Fable review fixes (KAN-184, #518) ────────────────────────────────

def _reply_executor(tmp_path, reply, guest):
    posts: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/screenshot":
            return httpx.Response(404)
        posts.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0, guest=guest)
    return executor, posts


@pytest.mark.parametrize("reply", [{"status": "error", "returncode": 1, "error": "no such file"},
                                   {"status": "success", "returncode": 2}])
def test_a_failed_windows_launch_is_reported_as_failed_and_as_input(monkeypatch, tmp_path, reply):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "waa")
    executor, posts = _reply_executor(tmp_path, reply, WINDOWS_GUEST)
    result, did_input = asyncio.run(executor._execute_one(AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad")))
    assert not result.success and did_input and posts
    assert result.detail.startswith("VM refused launch_app: the launch may have run: ")


def test_a_linux_launch_ignores_the_reply_as_before(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    executor, _posts = _reply_executor(tmp_path, {"status": "error", "returncode": 1}, LINUX_GUEST)
    result = _run(executor, AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad"))
    assert result.success and result.detail.startswith("Launched notepad")


def test_the_windows_guest_still_refuses_alt_f4(tmp_path):
    posts: list = []
    for key in ("alt+f4", "f4+alt"):
        result = _run(_executor(tmp_path, posts), AgentAction(action_type=ActionType.HOTKEY, key=key))
        assert not result.success and "blocked for safety" in result.detail
    assert posts == []


def test_the_windows_guest_refuses_a_secret_for_a_vm_that_is_not_loopback(tmp_path, monkeypatch):
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_SECRETS", "on")
    stored = "Zq9-hunter-two"
    vault.set_secret("pw", stored)
    posts: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(request)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = OSWorldExecutor("http://20.20.20.21:5000", artifact_dir=tmp_path,
                               transport=httpx.MockTransport(handler), post_action_wait_s=0, guest=WINDOWS_GUEST)
    result = _run(executor, AgentAction(action_type=ActionType.TYPE, text="{{secret:pw}}"))
    assert not result.success and "not at a loopback address" in result.detail
    assert posts == [] and stored not in result.detail


def _png_bytes(noisy: bool) -> bytes:
    import io
    import random

    from PIL import Image

    image = Image.new("RGB", (400, 300), (255, 255, 255))
    if noisy:
        rnd = random.Random(1)
        image.putdata([(rnd.randrange(256),) * 3 for _ in range(400 * 300)])
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def test_the_windows_guest_servo_refuses_a_region_that_went_blank_since_the_models_screenshot(tmp_path):
    shown = {"noisy": True}
    posts: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, content=_png_bytes(shown["noisy"]))
        posts.append(1)
        return httpx.Response(200, json={"status": "success", "returncode": 0})

    executor = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path, transport=httpx.MockTransport(handler),
                               post_action_wait_s=0, guest=WINDOWS_GUEST)
    asyncio.run(executor.capture())  # the model saw content at the spot
    shown["noisy"] = False  # then it went blank
    result = _run(executor, AgentAction(action_type=ActionType.CLICK, x=200, y=150))
    assert not result.success and "visual servo" in result.detail and posts == []


def test_a_stored_key_in_a_short_launch_refusal_is_masked(monkeypatch, tmp_path):
    value = "Zq9" + "w" * 20  # the whole reply is under the cut
    monkeypatch.setenv("OPERON_ENVIRONMENT", "waa")
    monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    executor, _posts = _reply_executor(tmp_path, {"status": "error", "returncode": 1, "error": value}, WINDOWS_GUEST)
    result, _ = asyncio.run(executor._execute_one(AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad")))
    assert result.detail.startswith("VM refused launch_app: ") and "Zq9w" not in result.detail
