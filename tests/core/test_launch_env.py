"""launch_env passes only known-safe names (KAN-187).

An oddly named key such as GH_PAT is not on the list, so it never reaches a shell
or an app the model starts. Names that are not set are left out.
"""

from __future__ import annotations

import os

import pytest

from operon.core.launch_env import launch_env

# The contract. Kept in the test so a name added only in the implementation, or
# dropped from it, fails here. POSIX matching is case-sensitive; Windows is not.
_POSIX_ALLOW = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LC_MESSAGES",
        "LC_COLLATE",
        "LC_NUMERIC",
        "LC_TIME",
        "LC_MONETARY",
        "LC_PAPER",
        "LC_NAME",
        "LC_ADDRESS",
        "LC_TELEPHONE",
        "LC_MEASUREMENT",
        "LC_IDENTIFICATION",
        "TMPDIR",
        "TMP",
        "TEMP",
        "PWD",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XAUTHORITY",
        "XDG_RUNTIME_DIR",
        "XDG_SESSION_TYPE",
        "XDG_CURRENT_DESKTOP",
        "XDG_DATA_DIRS",
        "XDG_CONFIG_DIRS",
        "DBUS_SESSION_BUS_ADDRESS",
        "NO_AT_BRIDGE",
        "GTK_A11Y",
    }
)
_WINDOWS_ALLOW = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "COMSPEC",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "HOME",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "ALLUSERSPROFILE",
        "PUBLIC",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "COMMONPROGRAMFILES(X86)",
        "USERNAME",
        "USERDOMAIN",
        "OS",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_ARCHITEW6432",
        "NUMBER_OF_PROCESSORS",
        "PSMODULEPATH",
    }
)


def _names(env: dict[str, str]) -> set[str]:
    if os.name == "nt":
        return {key.upper() for key in env}
    return set(env)


def _values_for(env: dict[str, str], name: str) -> list[str]:
    if os.name == "nt":
        return [value for key, value in env.items() if key.upper() == name.upper()]
    return [env[name]] if name in env else []


def _keys_holding(env: dict[str, str], values: tuple[str, ...]) -> list[str]:
    """Names whose value is one of ``values``. The values themselves are not returned."""
    return [key for key, value in env.items() if value in values]


def test_oddly_named_keys_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """GH_PAT matches no secret-shaped denylist, and still must not be passed through."""
    odd_pat = "odd-pat"
    odd_model = "odd-model"
    odd_flag = "odd-flag"
    odd_proxy = "odd-proxy"
    monkeypatch.setenv("GH_PAT", odd_pat)
    monkeypatch.setenv("GEMINI_API_KEY", odd_model)
    monkeypatch.setenv("OPERON_HARMLESS", odd_flag)
    monkeypatch.setenv("HTTPS_PROXY", odd_proxy)

    env = launch_env()
    names = _names(env)
    blocked = ("GH_PAT", "GEMINI_API_KEY", "OPERON_HARMLESS", "HTTPS_PROXY")
    leaked = [name for name in blocked if (name.upper() if os.name == "nt" else name) in names]
    assert leaked == []
    assert _keys_holding(env, (odd_pat, odd_model, odd_flag, odd_proxy)) == []


def test_path_is_kept_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    path_value = r"C:\Operon\bin" if os.name == "nt" else "/operon/bin"
    # On Windows the stored name may be "Path"; the match is case-insensitive.
    monkeypatch.setenv("Path" if os.name == "nt" else "PATH", path_value)

    assert _values_for(launch_env(), "PATH") == [path_value]


@pytest.mark.skipif(os.name == "nt", reason="Windows environment names are case-insensitive and would overwrite PATH")
def test_lowercase_path_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    path_value = "/operon/bin"
    lower = "odd-lower-path"
    monkeypatch.setenv("PATH", path_value)
    monkeypatch.setenv("path", lower)

    env = launch_env()

    assert _values_for(env, "PATH") == [path_value]
    assert "path" not in _names(env)
    assert _keys_holding(env, (lower,)) == []


def test_home_is_kept_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    home = r"C:\OperonHome" if os.name == "nt" else "/operon/home"
    monkeypatch.setenv("HOME", home)

    assert _values_for(launch_env(), "HOME") == [home]


@pytest.mark.skipif(os.name != "nt", reason="SYSTEMROOT and TEMP are Windows runtime names")
def test_windows_systemroot_and_temp_are_kept() -> None:
    parent = {name.upper(): value for name, value in os.environ.items()}
    env = launch_env()
    for name in ("SYSTEMROOT", "TEMP"):
        if name in parent:
            assert _values_for(env, name) == [parent[name]]


@pytest.mark.skipif(os.name == "nt", reason="display and accessibility names are POSIX")
def test_posix_display_and_accessibility_names_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "DISPLAY": ":77",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/operon/bus",
        "NO_AT_BRIDGE": "0",
        "GTK_A11Y": "atspi",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    env = launch_env()

    missing = [name for name, value in values.items() if _values_for(env, name) != [value]]
    assert missing == []


def test_an_unset_allowlist_name_is_not_inserted(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "PSMODULEPATH" if os.name == "nt" else "LC_PAPER"
    monkeypatch.delenv(name, raising=False)

    assert name not in _names(launch_env())


def test_only_known_safe_names_are_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every other name in the process environment is dropped, and values are unchanged."""
    expected = _WINDOWS_ALLOW if os.name == "nt" else _POSIX_ALLOW
    values = {name: f"kept-{index}" for index, name in enumerate(sorted(expected))}
    removed = "PSMODULEPATH" if os.name == "nt" else "LC_IDENTIFICATION"
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    odd_pat = "odd-pat"
    odd_model = "odd-model"
    odd_flag = "odd-flag"
    odd_proxy = "odd-proxy"
    monkeypatch.setenv("GH_PAT", odd_pat)
    monkeypatch.setenv("GEMINI_API_KEY", odd_model)
    monkeypatch.setenv("OPERON_HARMLESS", odd_flag)
    monkeypatch.setenv("HTTPS_PROXY", odd_proxy)
    if os.name != "nt":
        monkeypatch.setenv("path", "odd-lower-path")
    monkeypatch.delenv(removed, raising=False)

    env = launch_env()
    wanted = {name: value for name, value in values.items() if name != removed}
    assert _names(env) == set(wanted)
    mismatched = [name for name, value in wanted.items() if _values_for(env, name) != [value]]
    assert mismatched == []
    if os.name != "nt":
        assert "path" not in _names(env)
    blocked = ("GH_PAT", "GEMINI_API_KEY", "OPERON_HARMLESS", "HTTPS_PROXY", removed)
    leaked = [name for name in blocked if (name.upper() if os.name == "nt" else name) in _names(env)]
    assert leaked == []
    odd_values = (odd_pat, odd_model, odd_flag, odd_proxy, "odd-lower-path")
    assert _keys_holding(env, odd_values) == []
