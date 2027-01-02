"""KAN-679: a busy download server must not end a run. The real scripts run with real git on a small made-up repo, and
the workflows that save and restore the copies are read as YAML. Nothing here calls GitHub."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from evals import webgames

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
SCRIPT = ROOT / "scripts" / "fetch-commit.sh"
URL = "https://github.com/xlang-ai/OSWorld"
WRITER = "saved-copies.yml"
needs_bash = pytest.mark.skipif(os.name == "nt", reason="needs a Linux bash and git")


def _wf(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _script(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


class Upstream:
    """A made-up OSWorld with two commits (the pinned one is not the tip), and a ``git`` that counts each download and
    can answer it with a busy server or a refusal."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.home, self.repo = tmp, tmp / "home", tmp / "upstream"
        self.home.mkdir()
        self.count, self.answers = tmp / "downloads", tmp / "answers"
        real = shutil.which("git")
        _script(tmp / "bin" / "git", f'''case " $* " in *" fetch "*" {URL} "*)
  echo x >>"{self.count}"
  said=$(sed -n "$(wc -l <"{self.count}")p" "{self.answers}" 2>/dev/null)
  if [ -n "$said" ]; then echo "fatal: unable to access: The requested URL returned error: $said" >&2; exit 128; fi;;
esac
exec {real} "$@"''')
        self.env = {"PATH": f"{tmp / 'bin'}:/usr/bin:/bin", "HOME": str(self.home), "GIT_CONFIG_NOSYSTEM": "1",
                    "FETCH_WAITS": "0 0"}
        self.git("init", "-q", str(self.repo))
        self.commits = []
        for text in ("pinned", "newer"):
            (self.repo / "requirements.txt").write_text(text, encoding="utf-8")
            self.git("-C", str(self.repo), "add", "-A")
            self.git("-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                     "commit", "-qm", text)
            self.commits.append(self.git("-C", str(self.repo), "rev-parse", "HEAD"))
        self.point_at(self.repo)

    def git(self, *args: str, stdin: str | None = None) -> str:
        return subprocess.run(["git", *args], env=self.env, input=stdin, capture_output=True, text=True, timeout=60,
                              check=True).stdout.strip()

    def point_at(self, where: Path) -> None:
        (self.home / ".gitconfig").write_text(f'[url "{where}"]\n\tinsteadOf = {URL}\n', encoding="utf-8")

    def head(self, checkout: Path) -> str:
        return self.git("-C", str(checkout), "rev-parse", "HEAD")

    def downloads(self) -> int:
        return len(self.count.read_text().split()) if self.count.exists() else 0

    def run(self, cmd: list[str], cwd: Path | None = None, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, env={**self.env, **env}, cwd=cwd or self.tmp, capture_output=True, text=True,
                              timeout=60, check=False)

    def save(self, commit: str, saved: Path) -> None:
        done = self.run([str(SCRIPT), URL, commit, str(self.tmp / "first"), str(saved)])
        assert done.returncode == 0 and saved.is_file(), done.stderr
        shutil.rmtree(self.tmp / "first")
        self.count.unlink()


# -- each place that takes OSWorld's code: (upstream, saved file) -> (the finished process, the checkouts it made)


def _direct(up: Upstream, saved: Path) -> tuple[subprocess.CompletedProcess[str], list[Path]]:
    dest = up.tmp / "dest"
    return up.run([str(SCRIPT), URL, up.commits[0], str(dest), str(saved)]), [dest]


def _sanity_setup(up: Upstream, saved: Path) -> tuple[subprocess.CompletedProcess[str], list[Path]]:
    script = (ROOT / "scripts" / "sanity-setup.sh").read_text(encoding="utf-8")
    lines = re.search(r'^"\$repo/scripts/fetch-commit\.sh".*?^echo "OSWorld commit:[^\n]*', script, re.M | re.S)
    assert lines, "sanity-setup.sh no longer takes OSWorld through fetch-commit.sh"
    dest = up.tmp / "OSWorld"
    code = f'set -euo pipefail\n{lines.group(0)}\n'
    return up.run(["bash", "-c", code], repo=str(ROOT), osworld=str(dest), osworld_commit=up.commits[0],
                  OSWORLD_SAVED=str(saved)), [dest]


def _setup_full(up: Upstream, saved: Path) -> tuple[subprocess.CompletedProcess[str], list[Path]]:
    scripts, repo = up.tmp / "scripts", up.tmp / "repo"
    (scripts / "osworld-vm").mkdir(parents=True)
    shutil.copy(SCRIPT, scripts)
    shutil.copy(ROOT / "scripts" / "osworld-vm" / "setup-full.sh", scripts / "osworld-vm")
    # The real setup.sh clones $HOME/OSWorld from the server only when it is not there.
    _script(scripts / "osworld-vm" / "setup.sh",
            f'[ -d "$HOME/OSWorld/.git" ] && echo filled >"{up.tmp}/setup" || echo empty >"{up.tmp}/setup"')
    for name in ("uv", "python"):
        _script(up.home / "osw-venv" / "bin" / name, "exit 0")
    (repo / "evals").mkdir(parents=True)
    (repo / "evals" / "osworld_full.json").write_text(json.dumps({"osworld_commit": up.commits[0]}), encoding="utf-8")
    had_copy = saved.is_file()
    done = up.run(["bash", str(scripts / "osworld-vm" / "setup-full.sh"), str(repo)], OSWORLD_SAVED=str(saved))
    if done.returncode == 0:
        assert (up.tmp / "setup").read_text().strip() == ("filled" if had_copy else "empty")
    return done, [up.home / "OSWorld-full", *([up.home / "OSWorld"] if had_copy else [])]


def _free_probe(up: Upstream, saved: Path) -> tuple[subprocess.CompletedProcess[str], list[Path]]:
    steps = _wf("osworld-free.yml")["jobs"]["probe"]["steps"]
    step = next(s for s in steps if s.get("name") == "Clone OSWorld at the pinned commit")
    dest, temp = up.tmp / "OSWorld", up.tmp / "runner-temp"
    (temp / "osworld-source").mkdir(parents=True)
    if saved.is_file():
        shutil.copy(saved, temp / "osworld-source" / "osworld.pack")
    done = up.run(["bash", "-eo", "pipefail", "-c", step["run"]], cwd=ROOT, RUNNER_TEMP=str(temp),
                  OSWORLD_REPO=str(dest), OSWORLD_COMMIT=up.commits[0])
    return done, [dest]


PLACES = [_direct, _sanity_setup, _setup_full, _free_probe]


def _spoil(up: Upstream, saved: Path, how: str) -> None:
    data = saved.read_bytes()
    if how == "changed":
        middle = len(data) // 2
        saved.write_bytes(data[:middle] + bytes([data[middle] ^ 0xFF]) + data[middle + 1:])
    elif how == "truncated":
        saved.write_bytes(data[: len(data) // 2])
    else:
        # A whole, valid pack: of the other commit, or of the pinned one without its file.
        wanted = [up.commits[1]] if how == "wrong-commit" else [
            up.commits[0], up.git("-C", str(up.repo), "rev-parse", f"{up.commits[0]}^{{tree}}")]
        done = subprocess.run(["git", "-C", str(up.repo), "pack-objects", "-q", "--stdout"], env=up.env,
                              input="".join(f"{i}\n" for i in wanted).encode(), capture_output=True, check=True)
        saved.write_bytes(done.stdout)


@needs_bash
@pytest.mark.parametrize("place", PLACES)
def test_the_saved_copy_is_used_when_the_download_always_fails(tmp_path: Path, place) -> None:
    up, saved = Upstream(tmp_path), tmp_path / "saved" / "osworld.pack"
    up.save(up.commits[0], saved)
    up.point_at(tmp_path / "gone")
    done, checkouts = place(up, saved)
    assert done.returncode == 0, done.stdout + done.stderr
    assert up.downloads() == 0
    for checkout in checkouts:
        assert up.head(checkout) == up.commits[0]
        assert (checkout / "requirements.txt").read_text(encoding="utf-8") == "pinned"


@needs_bash
@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("how", ["changed", "truncated", "wrong-commit", "file-missing"])
def test_a_bad_saved_copy_is_not_used_and_the_download_is(tmp_path: Path, place, how: str) -> None:
    up, saved = Upstream(tmp_path), tmp_path / "saved" / "osworld.pack"
    up.save(up.commits[0], saved)
    _spoil(up, saved, how)
    done, checkouts = place(up, saved)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "is not a good copy" in done.stderr and up.downloads() == 1
    assert all(up.head(checkout) == up.commits[0] for checkout in checkouts)


@needs_bash
@pytest.mark.parametrize("place", PLACES)
def test_a_server_busy_twice_is_tried_a_third_time(tmp_path: Path, place) -> None:
    up = Upstream(tmp_path)
    up.answers.write_text("503\n429\n", encoding="utf-8")
    done, checkouts = place(up, tmp_path / "saved" / "osworld.pack")
    assert done.returncode == 0, done.stdout + done.stderr
    assert up.downloads() == 3 and "returned error: 503" in done.stderr
    assert up.head(checkouts[0]) == up.commits[0]


@needs_bash
@pytest.mark.parametrize("place", PLACES)
def test_a_refused_download_is_not_tried_again(tmp_path: Path, place) -> None:
    up = Upstream(tmp_path)
    up.answers.write_text("403\n403\n403\n", encoding="utf-8")
    done, _ = place(up, tmp_path / "saved" / "osworld.pack")
    assert done.returncode != 0 and "returned error: 403" in done.stderr
    assert up.downloads() == 1


@needs_bash
def test_a_server_that_stays_busy_ends_after_three_tries_and_a_copy_that_cannot_be_saved_is_no_error(
        tmp_path: Path) -> None:
    up = Upstream(tmp_path)
    up.answers.write_text("503\n503\n503\n503\n", encoding="utf-8")
    done, _ = _direct(up, tmp_path / "saved.pack")
    assert done.returncode != 0 and up.downloads() == 3
    up.answers.unlink()
    (tmp_path / "in-the-way").write_text("a file, not a folder", encoding="utf-8")
    done, checkouts = _direct(up, tmp_path / "in-the-way" / "saved.pack")
    assert done.returncode == 0 and "could not save a copy" in done.stderr
    assert up.head(checkouts[0]) == up.commits[0]


# -- the workflows ---------------------------------------------------------------------------------

PREFIXES = ("osworld-source-", "webgames-source-", "grounding-", "vpi-bench-")
PACK = "${{ runner.temp }}/osworld-source/osworld.pack"


def _commits() -> tuple[str, str]:
    """(the free probe's commit, the full list's commit)."""
    full = json.loads((ROOT / "evals" / "osworld_full.json").read_text(encoding="utf-8"))["osworld_commit"]
    return _wf("osworld-free.yml")["jobs"]["probe"]["env"]["OSWORLD_COMMIT"], full


def _caches() -> list[tuple[str, str, dict, dict]]:
    """``(workflow, job, job's document, step)`` of every cache step of a saved copy."""
    return [(path.name, name, job, step) for path in sorted(WORKFLOWS.glob("*.yml"))
            for name, job in _wf(path.name)["jobs"].items() for step in job.get("steps", [])
            if step.get("uses", "").startswith("actions/cache") and step["with"]["key"].startswith(PREFIXES)]


def _saved() -> set[tuple[str, str]]:
    """``(path, key)`` of every copy the writer keeps, its matrix filled in."""
    return {(step["with"]["path"], step["with"]["key"].replace("${{ matrix.commit }}", commit))
            for file, _, job, step in _caches() if file == WRITER
            for commit in job.get("strategy", {}).get("matrix", {}).get("commit", [""])}


def test_readers_only_restore_what_the_writer_saves_under_the_same_path_and_key() -> None:
    readers = [c for c in _caches() if c[0] != WRITER]
    assert {(file, job) for file, job, _, _ in readers} >= {
        ("osworld-free.yml", "probe"), ("osworld-free.yml", "setup-runner"), ("sanity-free.yml", "check"),
        ("practice-free.yml", "check"), ("osworld-full-bench.yml", "osworld-source"), ("webgames.yml", "build-site"),
        ("vpi-bench-free.yml", "check"), ("vpi-bench.yml", "data")}
    for file, job, _, step in _caches():
        assert step["uses"].startswith("actions/cache@" if file == WRITER else "actions/cache/restore@"), (file, job)
        assert re.fullmatch(r"actions/cache(/restore)?@[0-9a-f]{40}", step["uses"])
        # The click-accuracy files are about 510 MB, so their restore gets 3 minutes.
        assert step["timeout-minutes"] <= (3 if "grounding" in (file.removesuffix(".yml"), job) else 2), (file, job)
        assert step["continue-on-error"] is True, (file, job)
        assert step["env"] == {"SEGMENT_DOWNLOAD_TIMEOUT_MINS": "1"}, (file, job)
    for file, job, _, step in readers:
        assert (step["with"]["path"], step["with"]["key"]) in _saved(), (file, job)


def test_no_job_that_unpacks_a_saved_copy_has_a_key_and_the_writer_has_no_secret() -> None:
    for file, name, job, _ in _caches():
        assert "secrets." not in json.dumps(job) and "environment" not in job, (file, name)
    text = (WORKFLOWS / WRITER).read_text(encoding="utf-8")
    assert "secrets." not in text.split("\non:\n", 1)[1] and "secrets" not in _wf(WRITER)
    assert _wf(WRITER)["permissions"] == {"contents": "read"}
    assert all("environment" not in job and "permissions" not in job for job in _wf(WRITER)["jobs"].values())


def test_the_writer_runs_daily_and_on_a_change_to_the_download_code() -> None:
    on = _wf(WRITER)[True]
    assert set(on) == {"schedule", "workflow_dispatch", "pull_request"}
    assert on["schedule"][0]["cron"].split()[2:] == ["*", "*", "*"]
    assert set(on["pull_request"]["paths"]) == {
        f".github/workflows/{WRITER}", "scripts/fetch-commit.sh", "evals/webgames.py", "evals/grounding.py",
        "evals/grounding_files.json", "evals/vpi_bench_pages.py", "evals/vpi_bench_cases.json"}
    assert SCRIPT.stat().st_mode & 0o111 or os.name == "nt"


def test_each_saved_copy_is_named_after_the_commit_it_holds() -> None:
    free, full = _commits()
    sanity = re.search(r"^osworld_commit=([0-9a-f]{40})$",
                       (ROOT / "scripts" / "sanity-setup.sh").read_text(encoding="utf-8"), re.M).group(1)
    assert set(_wf(WRITER)["jobs"]["osworld"]["strategy"]["matrix"]["commit"]) == {free, full}
    wanted = {("osworld-free.yml", "probe"): free, ("sanity-free.yml", "check"): sanity,
              ("practice-free.yml", "check"): sanity, ("osworld-free.yml", "setup-runner"): full,
              ("osworld-full-bench.yml", "osworld-source"): full}
    keys = {(file, job): step["with"]["key"] for file, job, _, step in _caches()}
    for where, commit in wanted.items():
        assert keys[where] == f"osworld-source-{commit}", where
    assert keys[("webgames.yml", "build-site")] == f"webgames-source-{webgames.SOURCE_COMMIT}"
    assert keys[(WRITER, "webgames")] == f"webgames-source-{webgames.SOURCE_COMMIT}"


@pytest.mark.parametrize("file, job", [("osworld-free.yml", "probe"), ("osworld-free.yml", "setup-runner"),
                                       ("sanity-free.yml", "check"), ("practice-free.yml", "check"),
                                       ("webgames.yml", "build-site")])
def test_a_reader_restores_before_the_checkout_and_hands_the_file_on(file: str, job: str) -> None:
    steps = _wf(file)["jobs"][job]["steps"]
    assert steps[0]["uses"].startswith("actions/cache/restore@"), "a bad cache must not overwrite checked-out files"
    name = steps[0]["with"]["path"].rsplit("/", 2)[-2:]
    assert "/".join(name) in json.dumps(steps[1:])
    if file != "webgames.yml":
        paths = _wf(file)[True]["pull_request"]["paths"]
        assert "scripts/fetch-commit.sh" in paths


def test_the_split_parts_take_the_code_from_a_job_with_no_key() -> None:
    jobs = _wf("osworld-full-bench.yml")["jobs"]
    source, split = jobs["osworld-source"], jobs["split"]
    assert source["needs"] == "check" and source["if"] == split["if"]
    assert source["permissions"] == {"contents": "read"} and "environment" not in source
    assert split["needs"] == ["check", "osworld-source"]
    upload = source["steps"][-1]["with"]
    assert upload["name"] == "osworld-source" and upload["path"] == PACK
    assert upload["if-no-files-found"] == "error" and upload["retention-days"] == 1
    down = next(s for s in split["steps"] if s.get("uses", "").startswith("actions/download-artifact@"))
    assert down["with"] == {"name": "osworld-source", "path": PACK.rsplit("/", 1)[0]}  # no token, this run only
    assert down["continue-on-error"] is True and down["timeout-minutes"] == 2
    assert down["uses"] == jobs["join"]["steps"][1]["uses"]
    setup = next(s for s in split["steps"] if s.get("name") == "Set up OSWorld and Operon")
    assert setup["env"] == {"OSWORLD_SAVED": PACK}


@needs_bash
def test_the_free_job_saves_the_full_lists_commit(tmp_path: Path) -> None:
    up = Upstream(tmp_path)
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "osworld_full.json").write_text(json.dumps({"osworld_commit": up.commits[0]}))
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts")
    step = next(s for s in _wf("osworld-full-bench.yml")["jobs"]["osworld-source"]["steps"]
                if s.get("name") == "Get the pinned commit")
    done = up.run(["bash", "-eo", "pipefail", "-c", step["run"]], RUNNER_TEMP=str(tmp_path / "temp"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "temp" / "osworld-source" / "osworld.pack").is_file()
