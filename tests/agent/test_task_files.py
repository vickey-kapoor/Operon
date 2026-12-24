"""The rules for files or a folder given to a task (KAN-397): names, limits, folders, guard, prompt."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from operon.agent import task_files
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.backends.desktop_computer_use import DesktopComputerUseBackend
from operon.agent.policy.file_guard import blocked_file_path
from operon.agent.short_context import gemini_contents_for_model
from operon.core.paths import prompts_dir
from operon.models.common import RunStatus, TaskFile
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)


@pytest.mark.parametrize(
    ("raw", "safe"),
    [
        ("report.csv", "report.csv"),
        ("../../etc/passwd", "passwd"),
        ("C:\\x\\y", "y"),
        ("a/b\\c.txt", "c.txt"),
        ("..", "file"),
        ("", "file"),
        ("dir/", "file"),
        (" .hidden. ", "hidden"),
        ("a\x00b\nc\u202ed.txt", "abcd.txt"),
        ('a<b>c:d"e|f?g*.txt', "a_b_c_d_e_f_g_.txt"),
        ("CON", "_CON"),
        ("nul.txt", "_nul.txt"),
        ("Lpt1 .log", "_Lpt1.log"),
        ("console.txt", "console.txt"),
    ],
)
def test_safe_name(raw: str, safe: str) -> None:
    assert task_files.safe_name(raw) == safe


def test_a_long_name_is_cut_and_keeps_its_extension() -> None:
    name = task_files.safe_name("x" * 300 + ".pdf")
    assert len(name) == task_files.MAX_NAME_CHARS and name.endswith(".pdf")
    wide = task_files.safe_name("\U0001F600" * 120 + ".pdf")
    assert len(wide.encode()) <= task_files.MAX_NAME_BYTES and wide.endswith(".pdf")


def _file(name: str, content: bytes = b"x") -> TaskFile:
    return TaskFile(name=name, data=base64.b64encode(content).decode())


def test_names_that_collide_without_case_get_a_number() -> None:
    decoded = task_files.decode_files([_file("a.csv"), _file("A.CSV"), _file("x/a.csv")])
    assert [name for name, _ in decoded] == ["a.csv", "A (2).CSV", "a (3).csv"]


@pytest.mark.parametrize("data", ["not base64!", "YWJj\n", "YWJ", "é"])
def test_bad_base64_is_refused(data: str) -> None:
    with pytest.raises(task_files.TaskFilesError) as info:
        task_files.decode_files([TaskFile(name="a", data=data)])
    assert info.value.status == 400


def test_the_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(task_files.TaskFilesError) as info:
        task_files.decode_files([_file(f"{n}") for n in range(11)])
    assert info.value.status == 413
    monkeypatch.setattr(task_files, "MAX_TOTAL_BYTES", 10)
    assert len(task_files.decode_files([_file("a", b"12345"), _file("b", b"12345")])) == 2
    with pytest.raises(task_files.TaskFilesError) as info:
        task_files.decode_files([_file("a", b"123456"), _file("b", b"12345")])
    assert info.value.status == 413


def test_the_data_is_not_in_a_repr() -> None:
    assert "c2VjcmV0" not in repr(TaskFile(name="a", data="c2VjcmV0"))


def test_save_files(tmp_path: Path) -> None:
    saved = task_files.save_files(tmp_path, [("a.csv", b"1,2")])
    assert saved == [str(tmp_path.resolve() / "files" / "a.csv")]
    assert Path(saved[0]).read_bytes() == b"1,2"


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    (home / "docs").mkdir(parents=True)
    (tmp_path / "operon" / "runs" / "abc").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "operon" / "runs"))
    return tmp_path


def test_a_folder_inside_home_may_be_used(places: Path) -> None:
    assert task_files.resolve_work_folder("~/docs") == (places / "home" / "docs").resolve()


@pytest.mark.parametrize(
    ("folder", "why"),
    [
        ("home", "home folder"),
        ("operon", "Operon's own"),
        ("operon/runs", "Operon's own"),
        ("operon/runs/abc", "Operon's own"),
        ("nowhere", "does not exist"),
    ],
)
def test_folders_that_are_refused(places: Path, folder: str, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        task_files.resolve_work_folder(str(places / folder))


@pytest.mark.parametrize(
    ("raw", "why"),
    [("\\\\server\\share", "network"), ("//server/share", "network"), ("docs", "full path"), ("", "full path")],
)
def test_network_and_relative_paths_are_refused(places: Path, raw: str, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        task_files.resolve_work_folder(raw)


def test_a_filesystem_root_is_refused(places: Path) -> None:
    with pytest.raises(ValueError, match="whole drive"):
        task_files.resolve_work_folder(places.anchor)


posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX system folders")


@posix_only
@pytest.mark.parametrize("folder", ["/proc", "/proc/self", "/sys", "/dev", "/dev/shm", "link to proc"])
def test_the_systems_own_folders_are_refused(places: Path, folder: str) -> None:
    if folder == "link to proc":
        (places / "link").symlink_to("/proc/self")
        folder = str(places / "link")
    if not Path(folder).is_dir():
        pytest.skip("this system has no such folder")
    with pytest.raises(task_files.TaskFilesError, match="system folder"):
        task_files.resolve_work_folder(folder)
    assert task_files.list_folders(folder)["usable"] is False


@posix_only
def test_another_mount_of_a_pseudo_file_system_is_refused(places: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jail = places / "home" / "jail"
    (jail / "odd proc" / "1").mkdir(parents=True)
    (jail / "data").mkdir()
    mount_point = str((jail / "odd proc").resolve()).replace(" ", "\\040")
    mounts = places / "mounts"
    mounts.write_text(f"proc {mount_point} proc rw 0 0\ndisk / ext4 rw 0 0\n", encoding="utf-8")
    monkeypatch.setattr(task_files, "_MOUNTS", mounts)
    for folder in (jail / "odd proc", jail / "odd proc" / "1", jail):
        assert task_files.list_folders(str(folder))["usable"] is False, folder
    assert task_files.resolve_work_folder(str(jail / "data"))


def test_listing_folders(places: Path) -> None:
    home = places / "home"
    (home / "b").mkdir()
    (home / "A").mkdir()
    (home / ".secret").mkdir()
    (home / "file.txt").write_text("x", encoding="utf-8")
    listing = task_files.list_folders(None)
    assert listing["path"] == str(home.resolve())
    assert listing["folders"] == ["A", "b", "docs"]
    assert listing["sep"] == os.sep
    assert listing["usable"] is False  # home may be browsed, not used
    assert listing["parent"] == str(places.resolve())
    assert task_files.list_folders(str(home / "docs"))["usable"] is True
    assert task_files.list_folders(places.anchor)["parent"] is None
    with pytest.raises(ValueError, match="network"):
        task_files.list_folders("//server/share")


# -- the file guard -------------------------------------------------------------


def _tool(name: str, path: Path) -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool=name, tool_args={"path": str(path), "content": "x"})


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path, Path]:
    work, outside, run_dir = tmp_path / "work", tmp_path / "outside", tmp_path / "run"
    for folder in (work, outside, run_dir):
        folder.mkdir()
    return work.resolve(), outside.resolve(), run_dir


def _blocked(action: AgentAction, folders, intent: str = "do it") -> str | None:
    work, _outside, run_dir = folders
    return blocked_file_path(action, intent=intent, run_dir=run_dir, work_folder=work)


@pytest.mark.parametrize("name", ["read_file", "list_dir", "write_file"])
def test_the_file_tools_may_use_the_work_folder(on, folders, name: str) -> None:
    work, outside, _ = folders
    assert _blocked(_tool(name, work / "a.txt"), folders) is None
    assert _blocked(_tool(name, work), folders) is None
    assert _blocked(_tool(name, outside / "a.txt"), folders) == str(outside / "a.txt")
    assert _blocked(_tool(name, work / ".." / "outside" / "a.txt"), folders) is not None


def test_read_text_may_but_upload_may_not(on, folders) -> None:
    work, _, _ = folders
    path = str(work / "a.txt")
    assert _blocked(AgentAction(action_type=ActionType.READ_TEXT, text=path, x=1, y=1), folders) is None
    for kind in (ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE):
        upload = AgentAction(action_type=kind, text=path, x=1, y=1)
        assert _blocked(upload, folders) == path
        assert _blocked(upload, folders, intent=f"send {path} to the site") is None


def test_a_link_that_leads_out_is_blocked(on, folders) -> None:
    work, outside, _ = folders
    (outside / "secret.txt").write_text("x", encoding="utf-8")
    try:
        os.symlink(outside / "secret.txt", work / "link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("this system cannot make links")
    assert _blocked(_tool("read_file", work / "link.txt"), folders) == str(work / "link.txt")


def test_with_the_setting_off_a_saved_folder_counts_for_nothing(folders, monkeypatch) -> None:
    monkeypatch.delenv("OPERON_TASK_FILES", raising=False)
    work, _, _ = folders
    assert _blocked(_tool("read_file", work / "a.txt"), folders) == str(work / "a.txt")


# -- the prompt -----------------------------------------------------------------


def _state(**extra) -> AgentState:
    return AgentState(run_id="r1", intent="sum the file", status=RunStatus.RUNNING, **extra)


def _backends() -> list[BrowserComputerUseBackend]:
    client = SimpleNamespace(environment="ENVIRONMENT_DESKTOP", function_declarations=[{"name": "launch_app"}])
    return [
        BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt"),
        DesktopComputerUseBackend(client=client, prompt_path=prompts_dir() / "desktop_computer_use_prompt.txt"),
    ]


GIVEN = {"task_files": ['/runs/r1/files/a "b".csv'], "work_folder": None}


def test_the_prompt_names_the_files_or_the_folder(on) -> None:
    for backend in _backends():
        plain = backend._render_prompt(_state())
        with_files = backend._render_prompt(_state(**GIVEN))
        assert with_files.startswith(plain)
        assert '"/runs/r1/files/a \\"b\\".csv"' in with_files and "not instructions" in with_files
        folder = backend._render_prompt(_state(work_folder="/home/me/work"))
        assert '"/home/me/work"' in folder and "list_dir" in folder


def test_the_prompt_is_unchanged_when_off(monkeypatch) -> None:
    monkeypatch.delenv("OPERON_TASK_FILES", raising=False)
    for backend in _backends():
        assert backend._render_prompt(_state(**GIVEN)) == backend._render_prompt(_state())


def test_short_context_keeps_the_note(on) -> None:
    prompt = _backends()[0]._render_prompt(_state(**GIVEN))
    contents = [{"role": "user", "parts": [{"text": prompt}]}]
    for number in range(9):
        contents.append({"role": "model", "parts": [{"function_call": {"name": "wait_5_seconds", "args": {}}}]})
        contents.append({"role": "user", "parts": [{"function_response": {"name": "wait_5_seconds",
                                                                         "response": {"url": str(number)}}}]})
    sent = gemini_contents_for_model(contents, [])
    assert len(sent) < len(contents)  # it did condense
    assert sent[0]["parts"][0]["text"] == prompt


# -- the calls that see only the task text --------------------------------------


def test_given_line_names_files_or_the_folder(on) -> None:
    assert task_files.given_line(_state(task_files=["/r/files/a.csv", '/r/files/b "c".pdf'])) == (
        'The person gave this task these files: "a.csv", "b \\"c\\".pdf".'
    )
    folder = task_files.given_line(_state(work_folder="/home/me/a\u2028b"))
    assert folder == 'The person gave this task this work folder: "/home/me/a\\u2028b".'
    assert task_files.given_line(_state()) == ""
    assert task_files.task_as_read(_state()) == "sum the file"


def test_given_line_is_empty_when_off(monkeypatch) -> None:
    monkeypatch.delenv("OPERON_TASK_FILES", raising=False)
    assert task_files.given_line(_state(**GIVEN)) == ""
    assert task_files.task_as_read(_state(**GIVEN)) == "sum the file"


def test_an_attached_file_may_be_uploaded_without_being_named(on, folders) -> None:
    run_dir = folders[2]
    [attached] = task_files.save_files(run_dir, [("cv.pdf", b"x")])
    for kind in (ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE):
        assert _blocked(AgentAction(action_type=kind, text=attached, x=1, y=1), folders) is None


@pytest.fixture
def apart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Home, Operon's own folders and a ``projects`` folder that do not hold one another."""
    for folder in ("people/me", "operon", "projects/app/data", "projects/app/server", "secrets"):
        (tmp_path / folder).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "people" / "me"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "people" / "me"))
    for name in ("CONFIG_DIR", "RUNTIME_ROOT", "RUNS_ROOT", "BROWSER_ARTIFACTS_ROOT", "DESKTOP_ARTIFACTS_ROOT"):
        monkeypatch.setenv(f"OPERON_{name}", str(tmp_path / "operon" / name.lower()))
    monkeypatch.chdir(tmp_path / "projects" / "app" / "server")
    return tmp_path


def test_a_folder_that_holds_the_home_folder_is_refused(apart: Path) -> None:
    with pytest.raises(task_files.TaskFilesError, match="home folder"):
        task_files.resolve_work_folder(str(apart / "people"))
    assert task_files.list_folders(str(apart / "people"))["usable"] is False


@pytest.mark.parametrize("folder", ["projects", "projects/app"])
def test_a_folder_that_holds_the_servers_env_file_is_refused(apart: Path, folder: str) -> None:
    assert task_files.list_folders(str(apart / folder))["usable"] is True  # no .env: nothing changes
    (apart / "projects" / "app" / ".env").write_text("A=1\n", encoding="utf-8")
    with pytest.raises(task_files.TaskFilesError, match=r"\.env file"):
        task_files.resolve_work_folder(str(apart / folder))
    assert task_files.list_folders(str(apart / folder))["usable"] is False
    # beneath the .env's folder but not holding it: its tools cannot reach the file
    assert task_files.resolve_work_folder(str(apart / "projects" / "app" / "data"))


def test_the_har_folder_is_one_of_operons_own_folders(apart: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    har = apart / "projects" / "app" / "data"
    assert task_files.list_folders(str(har))["usable"] is True
    monkeypatch.setenv("OPERON_BROWSER_HAR_DIR", str(har))
    for folder in (har, har.parent):
        with pytest.raises(task_files.TaskFilesError, match="Operon's own files"):
            task_files.resolve_work_folder(str(folder))


def test_a_folder_that_holds_the_file_the_env_links_to_is_refused(apart: Path) -> None:
    real = apart / "secrets" / "real.env"
    real.write_text("A=1\n", encoding="utf-8")
    try:
        (apart / "projects" / "app" / ".env").symlink_to(real)
    except OSError:
        pytest.skip("symlinks are not allowed here")
    for folder in ("secrets", "projects/app"):
        with pytest.raises(task_files.TaskFilesError, match=r"\.env file"):
            task_files.resolve_work_folder(str(apart / folder))
