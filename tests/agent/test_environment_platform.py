"""KAN-621: the model is told the chosen machine's platform, not just OPERON_DESKTOP_PLATFORM."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from operon.agent.app_catalog import (
    APP_LAUNCH_TARGETS,
    LINUX_APP_LAUNCH_TARGETS,
    OSWORLD_APP_LAUNCH_TARGETS,
    WAA_APP_LAUNCH_TARGETS,
    desktop_platform,
    launch_targets,
)
from operon.agent.backends.desktop_claude_computer_use import (
    DesktopClaudeComputerUseBackend,
)
from operon.agent.backends.model_adapter.formats.base import PromptContext
from operon.api.runtime.services import _claude_prompt_name, desktop_prompt_name
from operon.environments import guest
from operon.environments.waa import WAAProvider


def _configure(monkeypatch, environment: str, platform: str | None) -> None:
    monkeypatch.setenv("OPERON_ENVIRONMENT", environment)
    if platform is None:
        monkeypatch.delenv("OPERON_DESKTOP_PLATFORM", raising=False)
    else:
        monkeypatch.setenv("OPERON_DESKTOP_PLATFORM", platform)


def _assert_model_is_told(platform: str, rules_name: str, system_name: str, suffix: str, apps: dict) -> None:
    assert desktop_platform() == platform
    assert launch_targets() is apps
    assert desktop_prompt_name() == f"desktop_computer_use_prompt{suffix}.txt"
    assert _claude_prompt_name("desktop") == f"desktop_claude_computer_use_prompt{suffix}.txt"
    rules = PromptContext.environment_rules("desktop")
    assert rules.startswith(f"You are driving a {rules_name} desktop.")
    assert rules.endswith(f"Apps you can launch: {', '.join(sorted(apps))}.")
    # The property reads no instance state, so no client or executor is needed.
    system = DesktopClaudeComputerUseBackend.system_prompt.fget(None)
    assert system.startswith(f"You are a desktop automation agent on {system_name}. ")


def _assert_linux() -> None:
    _assert_model_is_told("linux", "Linux (XFCE)", "Linux", "_linux", LINUX_APP_LAUNCH_TARGETS)


def _assert_windows(apps: dict = APP_LAUNCH_TARGETS) -> None:
    _assert_model_is_told("windows", "Windows", "Windows", "", apps)


@pytest.mark.parametrize("setting", [None, "windows"])
def test_the_linux_container_is_linux_whatever_the_setting_says(monkeypatch, setting) -> None:
    _configure(monkeypatch, "linux-container", setting)
    _assert_linux()


@pytest.mark.parametrize(
    ("environment", "apps"),
    [
        ("waa", WAA_APP_LAUNCH_TARGETS),
        ("windows-sandbox", APP_LAUNCH_TARGETS),
        ("dockur-windows", APP_LAUNCH_TARGETS),
        ("azure-vm", APP_LAUNCH_TARGETS),
        ("windows365", APP_LAUNCH_TARGETS),
    ],
)
def test_windows_machines_are_windows_despite_a_leftover_linux_setting(monkeypatch, environment, apps) -> None:
    _configure(monkeypatch, environment, "linux")
    _assert_windows(apps)


def test_live_still_follows_the_setting(monkeypatch) -> None:
    _configure(monkeypatch, "live", None)
    _assert_windows()
    _configure(monkeypatch, "live", "linux")
    _assert_linux()


@pytest.mark.parametrize("setting", [None, "linux"])
def test_osworld_is_unchanged(monkeypatch, setting) -> None:
    _configure(monkeypatch, "osworld", setting)
    _assert_model_is_told("linux", "Linux (Ubuntu GNOME)", "Linux (Ubuntu GNOME)", "_gnome", OSWORLD_APP_LAUNCH_TARGETS)


def test_an_unknown_environment_name_falls_back_to_the_setting(monkeypatch) -> None:
    _configure(monkeypatch, "no-such-machine", None)
    _assert_windows()
    _configure(monkeypatch, "no-such-machine", "linux")
    _assert_linux()


def test_a_guest_reads_its_own_setting_whatever_environment_it_holds(monkeypatch) -> None:
    _configure(monkeypatch, "windows-sandbox", "linux")
    monkeypatch.setattr("operon.executor.linux_desktop.LinuxDesktopExecutor", lambda: "x11")
    assert guest.build_guest_executor().inner == "x11"
    client = TestClient(guest.create_guest_app(object(), "tok"))
    assert client.get("/health", headers={"Authorization": "Bearer tok"}).json()["platform"] == "linux"


def test_the_waa_refusal_does_not_claim_the_model_is_told_linux(monkeypatch) -> None:
    _configure(monkeypatch, "waa", "linux")
    problems = " ".join(WAAProvider(url="http://vm:5000").check().problems)
    assert "OPERON_DESKTOP_PLATFORM=windows" in problems and "Linux desktop" not in problems
