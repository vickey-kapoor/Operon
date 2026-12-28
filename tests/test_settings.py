"""One typed settings object (KAN-157): parsing, startup checks, caching, per-run record."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from operon.core import settings as settings_mod
from operon.core.settings import (
    _REMOVED_FULL_HARNESS_VARS,
    DIRECT_READS,
    SECRET_VARIABLES,
    Settings,
    SettingsError,
    check_startup_settings,
    get_settings,
)

ROOT = Path(__file__).resolve().parents[1]
_LISTED = re.compile(r"^#?\s*([A-Z][A-Z0-9_]+)=", re.MULTILINE)
# A read: os.getenv("X"), os.environ.get("X") or os.environ["X"], but not os.environ["X"] = ...
_DIRECT = re.compile(r"""(?:getenv\(|environ\.get\(|environ\[)\s*["']([A-Z][A-Z0-9_]+)["'](?!\]\s*=[^=])""")


def _listed() -> set[str]:
    return set(_LISTED.findall((ROOT / ".env.example").read_text(encoding="utf-8")))


def test_every_setting_is_listed_in_env_example() -> None:
    names = set(Settings.env_names().values()) | set(DIRECT_READS)
    assert names == _listed()


def test_only_settings_and_the_named_tools_read_operon_variables_directly() -> None:
    allowed = set(DIRECT_READS)
    for path in (ROOT / "src" / "operon").rglob("*.py"):
        if path.name == "settings.py" and path.parent.name == "core":
            continue
        read = set(_DIRECT.findall(path.read_text(encoding="utf-8")))
        stray = sorted(read - allowed)
        assert not stray, f"{path.relative_to(ROOT)} reads {stray} directly; add them to Settings"


def test_defaults_match_the_old_call_sites() -> None:
    s = Settings.from_env({})
    assert s.desktop_backend == s.browser_backend == "computer_use"
    assert s.browser_model == "gemini-3.5-flash-lite"
    assert s.browser_thinking == "low"
    assert s.trust_gate is True and s.trust_confirm == ()
    assert s.permission_mode == "" and s.tools is None
    assert (s.zoom, s.zoom_min_side, s.zoom_factor) == ("dense", 2000, 2.0)
    assert (s.browser_width, s.browser_height, s.browser_headless) == (1920, 1080, False)
    assert s.runs_retain_days == 14 and s.stream_token_ttl_s == 600
    assert s.environment == "live" and s.desktop_platform == "windows"
    assert (s.sandbox_memory_mb, s.sandbox_start_timeout) == (0, 240)
    assert s.errors == () and s.warnings == ()


def test_values_parse_as_before() -> None:
    s = Settings.from_env(
        {
            "API_KEYS": " a , ,b",
            "OPERON_ALLOWED_HOSTS": "Box.Local, ",
            "OPERON_BROWSER_THINKING": "",
            "OPERON_BROWSER_MODEL": "",
            "OPERON_DESKTOP_BACKEND": "  ",
            "OPERON_TRUST_GATE": "No",
            "OPERON_TRUST_DENY": "Rm -rf, Format",
            "OPERON_ZOOM": "yes",
            "OPERON_ZOOM_FACTOR": "9",
            "OPERON_STREAM_TOKEN_TTL_S": "1",
            "OPERON_ENVIRONMENT": " Sandbox ",
            "OPERON_DESKTOP_PLATFORM": "LINUX",
            "OPERON_TEST_SAFE_MODE": "TRUE",
            "OPERON_STRICT_ERRORS": "on",
        }
    )
    assert s.api_keys == ("a", "b")
    assert s.allowed_hosts == ("box.local",)
    assert s.browser_thinking is None  # blank turns thinking off; unset means "low"
    assert s.browser_model == "gemini-3.5-flash-lite"
    assert s.desktop_backend == "computer_use"
    assert s.trust_gate is False
    assert s.trust_deny == ("rm -rf", "format")
    assert s.zoom == "dense" and s.zoom_factor == 6.0
    assert s.stream_token_ttl_s == 10
    assert s.environment == "sandbox" and s.desktop_platform == "linux"
    assert s.test_safe_mode is True and s.strict_errors is True


def test_unusable_values_fall_back_with_a_warning() -> None:
    s = Settings.from_env({"OPERON_ZOOM": "maybe", "OPERON_ZOOM_MIN_SIDE": "big", "OPERON_PERMISSION_MODE": "yolo"})
    assert s.zoom == "dense" and s.zoom_min_side == 2000 and s.permission_mode == ""
    assert s.errors == ()
    assert len(s.warnings) == 3
    assert any("OPERON_ZOOM='maybe'" in w for w in s.warnings)


@pytest.mark.parametrize("name", _REMOVED_FULL_HARNESS_VARS)
def test_variables_of_the_removed_full_harness_warn_and_are_ignored(name) -> None:
    s = Settings.from_env({name: "full"})
    assert s.errors == ()
    assert [w for w in s.warnings if name in w] == [f"{name} was removed with the Full harness (KAN-183), ignored"]
    assert Settings.from_env({name: ""}).warnings == ()  # blank means unset


def test_harness_profile_thin_does_not_warn() -> None:
    assert Settings.from_env({"OPERON_HARNESS_PROFILE": "thin"}).warnings == ()
    assert Settings.from_env({"OPERON_HARNESS_PROFILE": "full"}).warnings != ()


def test_values_that_used_to_crash_later_are_errors() -> None:
    s = Settings.from_env({"BROWSER_WIDTH": "wide", "OPERON_RUNS_RETAIN_DAYS": "two weeks"})
    assert s.browser_width == 1920
    assert len(s.errors) == 2
    assert any("BROWSER_WIDTH='wide' is not a number" in e for e in s.errors)


def test_startup_check_raises_with_every_problem(monkeypatch, caplog) -> None:
    monkeypatch.setenv("BROWSER_HEIGHT", "tall")
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "conputer_use")
    monkeypatch.setenv("OPERON_ZOOM", "maybe")
    with pytest.raises(SettingsError) as raised:
        check_startup_settings()
    message = str(raised.value)
    assert "BROWSER_HEIGHT='tall'" in message
    assert "OPERON_BROWSER_BACKEND='conputer_use'" in message
    assert "OPERON_ZOOM='maybe'" in caplog.text


def test_startup_check_passes_on_defaults(monkeypatch) -> None:
    for name in ("BROWSER_WIDTH", "BROWSER_HEIGHT", "OPERON_RUNS_RETAIN_DAYS"):
        monkeypatch.delenv(name, raising=False)
    assert isinstance(check_startup_settings(Settings.from_env({})), Settings)


def test_get_settings_follows_the_environment_and_caches(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_ZOOM", "off")
    first = get_settings()
    assert first.zoom == "off"
    assert get_settings() is first  # nothing changed: the same object
    monkeypatch.setenv("OPERON_ZOOM", "Always")
    assert get_settings().zoom == "always"


def test_effective_settings_hide_secrets() -> None:
    s = Settings.from_env({"API_KEYS": "k1", "GEMINI_API_KEY": "sekrit", "OPERON_RUNS_ROOT": "/tmp/r"})
    effective = s.effective()
    assert effective["API_KEYS"] == "<set>" and effective["GEMINI_API_KEY"] == "<set>"
    assert effective["GOOGLE_API_KEY"] is None
    assert effective["OPERON_RUNS_ROOT"] == str(Path("/tmp/r"))
    assert "sekrit" not in json.dumps(effective)
    assert set(effective) == set(Settings.env_names().values())
    assert SECRET_VARIABLES <= set(effective)


def test_each_run_records_its_settings(tmp_path, monkeypatch) -> None:
    from operon.store.run_store import FileBackedRunStore

    monkeypatch.setenv("GEMINI_API_KEY", "sekrit")
    monkeypatch.setenv("OPERON_PERMISSION_MODE", "ask")
    record = FileBackedRunStore(root_dir=tmp_path).create_run("do a thing")

    saved = json.loads((tmp_path / record.run_id / "settings.json").read_text(encoding="utf-8"))
    assert saved["OPERON_PERMISSION_MODE"] == "ask"
    assert saved["GEMINI_API_KEY"] == "<set>"


def test_settings_module_has_no_import_time_reads() -> None:
    # The cache is filled lazily, so importing operon never freezes the environment.
    assert settings_mod._ENV_NAMES and "OPERON_ZOOM" in settings_mod._ENV_NAMES


def test_expect_check_flag_defaults_off_and_parses_on():
    from operon.core.settings import Settings

    assert Settings.from_env({}).expect_check is False
    assert Settings.from_env({"OPERON_EXPECT_CHECK": "on"}).expect_check is True


# --- Experimental flags default to off (CLAUDE.md invariant) ------------------------------
# Settings.from_env({}) reads only the dict it is given, so this is a clean environment.
# Every Settings field must be in exactly one list below, so adding a setting forces a
# conscious choice: experimental (off), plain switch (off), graduated (on), or plain config.
_EXPERIMENTAL_OFF = [
    ("task_files", False),
    ("claude_zoom", False),
    ("progress_revisit", False),
    ("settle_detect", False),
    ("browser_har_dir", None),
    ("browser_extra_headers", {}),
    ("fresh_look", False),
    ("change_note", False),
    ("smart_capture", False),
    ("running_plan", False),
    ("loop_flag", False),
    ("stuck_model", ""),
    ("structure", False),
    ("structure_read", False),
    ("focus_guard", False),
    ("trust_categories", False),
    ("secrets", False),
    ("capture_backend", "mss"),
    ("dpi_aware", False),
    ("planner", False),
    ("task_note", False),
    ("click_text", False),
    ("expect_check", False),
    ("done_check", False),
    ("intent_check", False),
    ("lessons", False),
    ("subtask_planner", False),
    ("done_proof", False),
    ("batch_hint", False),
    ("give_up_line", False),
    ("ask_user", False),
    ("keep_screenshots", 0),
    ("short_context", False),
    ("model_profile", ""),
    ("parallel_runs", 1),
]
# Boolean switches that are off by default but not experimental features.
_PLAIN_SWITCHES_OFF = [
    "auto_confirm",
    "dockur_pull",
    "use_vertex",
    "allow_unauthenticated",
    "browser_headless",
    "test_safe_mode",
    "strict_errors",
    "trace",
    "w365_power",
    "benchmark",
    "remote",  # KAN-557
]
# Graduated: on by default on purpose. (`tools` is unset by default and resolves to on.)
_GRADUATED_ON = [
    ("trust_gate", True), ("zoom", "dense"),
    ("max_task_usd", 1.0), ("max_task_minutes", 30.0), ("max_step_seconds", 300.0),
    ("checkpoints", True),  # KAN-558
    ("browser_profile", True),  # KAN-573
]
_GRADUATED_RESOLVED = ["tools"]
# Plain configuration: models, paths, hosts, keys, timeouts and sizes; no feature to turn on.
_PLAIN_CONFIG = {
    "api_keys", "gemini_safety", "cors_origins", "allowed_hosts", "api_url", "runs_retain_days", "screenshots_retain_days", "stream_token_ttl_s",
    "hitl_webhook_url", "phone_notify_url", "remote_port", "remote_user", "config_dir", "runtime_root", "runs_root", "browser_artifacts_root",
    "desktop_artifacts_root", "test_artifacts_root", "gemini_api_key", "google_api_key", "gemini_model",
    "gemini_api_base_url", "vertex_project", "vertex_location", "model_registry", "anthropic_api_key",
    "anthropic_api_base_url", "openai_api_key", "openweight_api_key", "openai_api_base_url", "desktop_backend", "desktop_model",
    "desktop_thinking", "browser_backend", "browser_model", "browser_thinking", "settle_max_s",
    "planner_model", "done_check_model", "intent_check_model", "lesson_model", "subtask_planner_model", "task_note_max_items", "trust_deny", "trust_confirm", "trust_allow_domains", "trust_category_list",
    "permission_mode", "keyring",
    "allowed_file_roots", "work_folder", "zoom_min_side", "zoom_factor", "environment", "desktop_platform",
    "sandbox_memory_mb", "sandbox_start_timeout", "container_image", "container_start_timeout",
    "container_ca_bundle", "dockur_image", "dockur_port", "dockur_ram", "dockur_cpus",
    "dockur_disk", "dockur_version", "dockur_storage", "dockur_python_url", "dockur_boot_timeout", "osworld_url", "osworld_post_action_wait_s", "waa_url", "waa_post_action_wait_s", "browser_width", "browser_height",
    "azure_vm_name", "azure_resource_group", "azure_ssh_user", "azure_ssh_known_hosts", "azure_ssh_key",
    "azure_guest_port", "azure_local_port", "azure_start_timeout", "azure_guest_timeout",
    "w365_graph_token", "w365_guest_token", "w365_cloud_pc_id", "w365_guest_url",
    "w365_start_timeout",
}


@pytest.mark.parametrize(("field", "default"), _EXPERIMENTAL_OFF)
def test_experimental_flags_default_off(field: str, default: object) -> None:
    assert getattr(Settings.from_env({}), field) == default


@pytest.mark.parametrize("field", _PLAIN_SWITCHES_OFF)
def test_plain_switches_default_off(field: str) -> None:
    assert getattr(Settings.from_env({}), field) is False


@pytest.mark.parametrize(("field", "default"), _GRADUATED_ON)
def test_graduated_flags_default_on(field: str, default: object) -> None:
    assert getattr(Settings.from_env({}), field) == default


def test_tools_are_on_by_default() -> None:
    from operon.agent.tools import DEFAULT_TOOLS, enabled_tools

    assert DEFAULT_TOOLS
    assert enabled_tools(Settings.from_env({}).tools) == DEFAULT_TOOLS


def test_every_setting_is_classified() -> None:
    fields = set(Settings.model_fields) - {"errors", "warnings"}
    groups = [
        {f for f, _ in _EXPERIMENTAL_OFF},
        set(_PLAIN_SWITCHES_OFF),
        {f for f, _ in _GRADUATED_ON},
        set(_GRADUATED_RESOLVED),
        _PLAIN_CONFIG,
    ]
    classified = set().union(*groups)
    assert sum(len(g) for g in groups) == len(classified), "a setting is in more than one list"
    assert fields == classified, (
        "classify new settings as experimental (off), plain switch (off), graduated (on) or plain config: "
        f"{sorted(fields ^ classified)}"
    )


def test_openweight_api_key_is_masked() -> None:
    s = Settings.from_env({"OPENWEIGHT_API_KEY": " vllm-secret "})
    effective = s.effective()
    assert effective["OPENWEIGHT_API_KEY"] == "<set>"
    assert "vllm-secret" not in json.dumps(effective)
    assert s.openweight_api_key == "vllm-secret"


def test_cors_wildcard_is_refused_and_dropped() -> None:
    s = Settings.from_env({"CORS_ORIGINS": "*"})
    assert s.cors_origins == () and any("CORS_ORIGINS=*" in e for e in s.errors)
    s = Settings.from_env({"CORS_ORIGINS": "http://a,*"})
    assert s.cors_origins == ("http://a",) and any("CORS_ORIGINS=*" in e for e in s.errors)


def test_startup_refuses_cors_wildcard() -> None:
    import pytest

    from operon.core.settings import SettingsError, check_startup_settings

    with pytest.raises(SettingsError, match=r"CORS_ORIGINS=\*"):
        check_startup_settings(Settings.from_env({"CORS_ORIGINS": "*"}))


def test_keyring_setting_is_auto_on_or_off() -> None:
    assert Settings.from_env({}).keyring == "auto"
    assert Settings.from_env({"OPERON_KEYRING": " "}).keyring == "auto"
    assert Settings.from_env({"OPERON_KEYRING": "auto"}).keyring == "auto"
    for on in ("on", "ON", "true", "1", "yes"):
        assert Settings.from_env({"OPERON_KEYRING": on}).keyring == "on"
    for off in ("off", "OFF", "false", "0", "no"):
        assert Settings.from_env({"OPERON_KEYRING": off}).keyring == "off"
    bad = Settings.from_env({"OPERON_KEYRING": "disable"})
    assert bad.keyring == "auto"
    assert any("OPERON_KEYRING" in w for w in bad.warnings)


def test_the_test_suite_turns_the_paid_model_switches_off_whatever_the_shell_says() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path

    names = ["OPERON_SUBTASK_PLANNER", "OPERON_PLANNER", "OPERON_DONE_CHECK", "OPERON_INTENT_CHECK"]
    done = subprocess.run(
        [sys.executable, "-c", f"import os, tests.conftest; print(*[os.environ[n] for n in {names}])"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, **dict.fromkeys(names, "on")},
        capture_output=True, text=True, check=True,
    )
    assert done.stdout.split() == ["off"] * 4


def test_a_keyring_loaded_key_is_masked(memory_keyring, monkeypatch, tmp_path) -> None:
    import os

    from operon.core.paths import load_stored_keys

    memory_keyring.set_password("operon", "GEMINI_API_KEY", "keyring-sekrit")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPERON_KEYRING", "on")
    try:
        load_stored_keys({})
        assert os.environ["GEMINI_API_KEY"] == "keyring-sekrit"
        effective = get_settings().effective()
        assert effective["GEMINI_API_KEY"] == "<set>"
        assert "keyring-sekrit" not in json.dumps(effective)
    finally:
        os.environ.pop("GEMINI_API_KEY", None)
