"""KAN-386: the eval site's blob store gets fixed names, smaller screens and a cleanup that never deletes unasked."""

from __future__ import annotations

import contextlib
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from PIL import Image

import evals.dashboard as dashboard
from evals.dashboard import (
    BLOB_CLEANUP_SCRIPT,
    BLOB_SCRIPT,
    BlobStore,
    attach_traces,
    clean_up_after_import,
    clean_up_blobs,
    cleanup_plan,
    keep_stored_links,
    main,
    prepare,
    run_key,
    task_blob_paths,
    write_report,
)

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
OLD_RUN = NOW - timedelta(days=90)
NEW_RUN = NOW - timedelta(days=5)
LONG_AGO = (NOW - timedelta(days=80)).isoformat()


@pytest.fixture
def frozen_clock(monkeypatch):
    """``clean_up_after_import`` passes no time, so ``clean_up_blobs`` reads the real clock, but the store's files are dated from NOW, so after a day a
    "just uploaded" file read as old enough to delete and these tests failed on every branch (2026-12-21)."""

    real = dashboard.clean_up_blobs

    def at_now(*args, **kwargs):
        kwargs.setdefault("now", NOW)
        return real(*args, **kwargs)

    monkeypatch.setattr(dashboard, "clean_up_blobs", at_now)


def _report() -> dict:
    return prepare({
        "suite": "full", "mode": "browser", "started_at": "20261024T012945Z", "backend": "computer_use",
        "summary": {"tasks": 2, "success": 0, "success_rate": 0.0},
        "results": [{"task": "slow_task", "outcome": "timeout"}, {"task": "go_back", "outcome": "failure"}],
    }, {})


def _png(path: Path, width: int = 2560, height: int = 1440) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), (40, 90, 160)).save(path, "PNG")


def _uploader(uploaded: list):
    def upload(files):
        uploaded.extend(files)
        return [f"https://store.example/{pathname}" for _, pathname in files]
    return upload


def test_screens_go_up_as_jpeg_and_steps_are_scaled_down(tmp_path) -> None:
    screens = tmp_path / "screens"
    _png(screens / "go_back.png")
    _png(screens / "go_back" / "step_1" / "before.png")
    (screens / "slow_task.png").write_bytes(b"not an image")  # still uploaded, as the PNG it is
    uploaded: list = []
    work = tmp_path / "work"
    work.mkdir()

    attach_traces(_report(), screens, _uploader(uploaded), work)

    key = run_key(_report())
    names = {pathname: path for path, pathname in uploaded}
    assert f"bench/{key}/slow_task/final.png" in names
    assert f"bench/{key}/go_back/final.jpg" in names
    step = names[f"bench/{key}/go_back/step_001.jpg"]
    with Image.open(step) as image:
        assert image.format == "JPEG" and image.width == 1280
    with Image.open(names[f"bench/{key}/go_back/final.jpg"]) as image:
        assert image.width == 2560  # the graded screen keeps its size


def test_dotted_names_never_share_a_converted_file(tmp_path) -> None:
    # Codex and the verifier on #532: with_suffix cut "a.red" and "a.blue" to one "a.jpg", so both got the last image.
    screens = tmp_path / "screens"
    screens.mkdir()
    Image.new("RGB", (40, 20), (255, 0, 0)).save(screens / "a.red.png")
    Image.new("RGB", (40, 20), (0, 0, 255)).save(screens / "a.blue.png")
    report = _report()
    report["results"] = [{"task": "a.red", "outcome": "success"}, {"task": "a.blue", "outcome": "success"}]
    report["config"]["model_profile"] = "gpt-6.2-sol"  # a dotted run key too
    uploaded: list = []
    work = tmp_path / "work"
    work.mkdir()

    attach_traces(report, screens, _uploader(uploaded), work)

    colours = {}
    for path, pathname in uploaded:
        with Image.open(path) as image:
            colours[pathname.split("/")[-2]] = image.convert("RGB").getpixel((5, 5))
    assert colours["a.red"][0] > 200 and colours["a.red"][2] < 50
    assert colours["a.blue"][2] > 200 and colours["a.blue"][0] < 50


def test_a_long_timeout_keeps_its_last_ten_steps_and_a_failure_its_first_forty(tmp_path) -> None:
    # Codex on #532: the 40 cap ran first, so a 60-step timeout kept steps 31-40, not 51-60.
    screens = tmp_path / "screens"
    for task in ("slow_task", "go_back"):
        for step in range(1, 61):
            _png(screens / task / f"step_{step}" / "before.png", 20, 10)
    uploaded: list = []
    work = tmp_path / "work"
    work.mkdir()
    report = _report()

    attach_traces(report, screens, _uploader(uploaded), work)

    timeout, failure = report["results"]
    assert [s["step"] for s in timeout["step_screenshots"]] == list(range(51, 61))
    assert [s["step"] for s in failure["step_screenshots"]] == list(range(1, 41))


def test_only_a_failed_task_keeps_every_step_screen(tmp_path) -> None:
    screens = tmp_path / "screens"
    for task in ("slow_task", "go_back"):
        for step in range(1, 16):
            _png(screens / task / f"step_{step}" / "before.png", 20, 10)
    uploaded: list = []
    work = tmp_path / "work"
    work.mkdir()
    report = _report()

    attach_traces(report, screens, _uploader(uploaded), work)

    timeout, failure = report["results"]
    assert [s["step"] for s in timeout["step_screenshots"]] == list(range(6, 16))
    assert [s["step"] for s in failure["step_screenshots"]] == list(range(1, 16))


def test_uploads_use_fixed_names_that_overwrite() -> None:
    script = BLOB_SCRIPT.read_text(encoding="utf-8")
    assert "addRandomSuffix: false" in script and "allowOverwrite: true" in script
    assert "immutable" not in (BLOB_SCRIPT.parents[1] / "api" / "blob.js").read_text(encoding="utf-8")
    assert BLOB_CLEANUP_SCRIPT.is_file()


def _blob(pathname: str, size: int = 1_000_000, uploaded: str = LONG_AGO) -> dict:
    return {"url": f"https://store.example/{pathname}", "pathname": pathname, "size": size, "uploadedAt": uploaded}


def _task(run: str, started: datetime, final: str, steps: list[str] = (), trace: str | None = None) -> dict:
    result: dict = {"task": "t", "screenshot_url": f"https://store.example/{final}"}
    if steps:
        result["step_screenshots"] = [{"step": i, "url": f"https://store.example/{p}"} for i, p in enumerate(steps)]
    if trace:
        result["trace_url"] = f"https://store.example/{trace}"
    return {"run_key": run, "task": "t", "attempt": 1, "result": result, "started_at": started}


def _store_and_tasks():
    blobs = [
        _blob("bench/old/t/final-AbC123.png"),           # linked: kept
        _blob("bench/old/t/step_001-AbC123.png"),        # old run's step screen: expired
        _blob("bench/old/t/trace-AbC123.zip"),           # old run's trace: expired
        _blob("bench/old/t/final-ZzZ999.png"),           # a copy an earlier import left: not linked
        _blob("bench/new/t/final.jpg"),                  # linked: kept
        _blob("bench/new/t/step_001.jpg"),               # new run's step screen: kept
        _blob("bench/new/t/step_002.jpg", uploaded=(NOW - timedelta(hours=1)).isoformat()),  # just uploaded: kept
    ]
    tasks = [
        _task("old", OLD_RUN, "bench/old/t/final-AbC123.png", ["bench/old/t/step_001-AbC123.png"],
              "bench/old/t/trace-AbC123.zip"),
        _task("new", NEW_RUN, "bench/new/t/final.jpg", ["bench/new/t/step_001.jpg"]),
    ]
    return blobs, tasks


def test_the_plan_deletes_unlinked_copies_and_old_steps_but_keeps_final_screens() -> None:
    blobs, tasks = _store_and_tasks()
    plan = cleanup_plan(blobs, tasks, NOW)
    assert [b["pathname"] for b in plan["orphans"]] == ["bench/old/t/final-ZzZ999.png"]
    assert sorted(b["pathname"] for b in plan["expired"]) == [
        "bench/old/t/step_001-AbC123.png", "bench/old/t/trace-AbC123.zip",
    ]
    assert plan["clear"] == [("old", "t", 1)]
    assert plan["kept"] == 4


def test_an_old_run_re_imported_in_the_grace_period_keeps_its_links_and_files() -> None:
    # The verifier on #532: its links were cleared while the grace period kept its fresh files.
    fresh = (NOW - timedelta(hours=2)).isoformat()
    blobs = [_blob("bench/old/t/final.jpg", uploaded=fresh), _blob("bench/old/t/step_001.jpg", uploaded=fresh)]
    tasks = [_task("old", OLD_RUN, "bench/old/t/final.jpg", ["bench/old/t/step_001.jpg"])]
    plan = cleanup_plan(blobs, tasks, NOW)
    assert plan["deletes"] == [] and plan["clear"] == []


def test_the_list_sha_covers_the_links_it_clears() -> None:
    # The verifier on #532: same files to delete (none), only the cleared links differ, so the sha must differ too.
    blobs = [_blob("bench/old/t/final.jpg")]
    old = _task("old", OLD_RUN, "bench/old/t/final.jpg", ["bench/old/t/step_001.jpg"], "bench/old/t/trace.zip")
    with_clear = cleanup_plan(blobs, [old], NOW)
    without = cleanup_plan(blobs, [{**old, "started_at": NEW_RUN}], NOW)
    assert with_clear["deletes"] == without["deletes"] == []
    assert with_clear["clear"] == [("old", "t", 1)] and without["clear"] == []
    assert with_clear["sha"] != without["sha"]


def test_a_percent_encoded_link_matches_its_listed_pathname() -> None:
    paths, _ = task_blob_paths({"screenshot_url": "https://store.example/bench/run/a%20b/final.jpg"})
    assert paths == {"bench/run/a b/final.jpg"}


def test_the_plan_refuses_when_the_database_links_to_nothing() -> None:
    blobs, _ = _store_and_tasks()
    with pytest.raises(RuntimeError, match="links to no stored file"):
        cleanup_plan(blobs, [], NOW)


class _FakeStore(BlobStore):
    def __init__(self, blobs: list[dict]) -> None:
        self.blobs = blobs
        self.deleted: list[str] = []

    def files(self) -> list[dict]:
        return list(self.blobs)

    def delete(self, urls: list[str]) -> int:
        self.deleted.extend(urls)
        return len(urls)


class _FakeConn:
    def __init__(self, tasks: list[dict]) -> None:
        self.tasks = tasks
        self.updates: list[tuple] = []
        self.log: list[str] = []

    def execute(self, sql: str, params: tuple = ()):
        self.log.append(sql.split("(")[0])
        if sql.startswith("UPDATE"):
            self.updates.append(params)
        rows = [(t["run_key"], t["task"], t["attempt"], t["result"], t["started_at"]) for t in self.tasks]
        return type("Cursor", (), {"fetchall": lambda _self: rows})()

    def transaction(self):
        return contextlib.nullcontext()

    def rollback(self) -> None:
        pass

    def commit(self) -> None:
        pass


def test_a_dry_run_deletes_nothing_and_writes_the_full_list(tmp_path, capsys) -> None:
    blobs, tasks = _store_and_tasks()
    store, conn = _FakeStore(blobs), _FakeConn(tasks)
    listing = tmp_path / "list.tsv"

    plan = clean_up_blobs(conn, store, list_file=listing, now=NOW)

    assert store.deleted == [] and conn.updates == []
    out = capsys.readouterr().out
    assert "would delete 3 files, 3.0 MB" in out and plan["sha"] in out and "dry run: nothing deleted" in out
    assert listing.read_text(encoding="utf-8").count("bench/") == 3


def test_a_delete_needs_the_approved_list_sha(tmp_path) -> None:
    blobs, tasks = _store_and_tasks()
    store, conn = _FakeStore(blobs), _FakeConn(tasks)
    with pytest.raises(RuntimeError, match="nothing deleted"):
        clean_up_blobs(conn, store, delete=True, expect_sha="0123456789abcdef", now=NOW)
    assert store.deleted == [] and conn.updates == []

    sha = cleanup_plan(blobs, tasks, NOW)["sha"]
    clean_up_blobs(conn, store, delete=True, expect_sha=sha, now=NOW)
    assert sorted(store.deleted) == sorted(
        f"https://store.example/bench/old/t/{n}" for n in ("final-ZzZ999.png", "step_001-AbC123.png", "trace-AbC123.zip")
    )
    assert conn.updates == [("old", "t", 1)]


def test_the_command_refuses_a_delete_without_a_sha(monkeypatch, capsys) -> None:
    monkeypatch.setenv("BLOB_READ_WRITE_TOKEN", "vercel_blob_rw_fake_value")
    assert main(["cleanup-blobs", "--database-url", "postgresql://unused", "--delete"]) == 2
    assert "--expect-sha" in capsys.readouterr().err


def test_the_import_cleanup_dry_run_deletes_nothing_and_a_failure_never_raises(capsys, frozen_clock) -> None:
    blobs, tasks = _store_and_tasks()
    store, conn = _FakeStore(blobs), _FakeConn(tasks)
    clean_up_after_import(conn, store, "dry-run")
    assert store.deleted == [] and conn.updates == []

    class _Broken(_FakeStore):
        def files(self) -> list[dict]:
            raise RuntimeError("store unreachable")

    clean_up_after_import(conn, _Broken(blobs), "delete")
    assert "Could not clean up the blob store: store unreachable" in capsys.readouterr().err


def test_the_import_cleanup_delete_mode_deletes_its_own_plan(frozen_clock) -> None:
    blobs, tasks = _store_and_tasks()
    store, conn = _FakeStore(blobs), _FakeConn(tasks)
    clean_up_after_import(conn, store, "delete")
    assert len(store.deleted) == 3 and conn.updates == [("old", "t", 1)]


def test_a_file_re_uploaded_after_the_plan_stops_the_delete() -> None:
    # Codex on #532: an import that overwrote a fixed-name file between the listing and the delete lost it.
    blobs, tasks = _store_and_tasks()
    sha = cleanup_plan(blobs, tasks, NOW)["sha"]

    class _ReUploaded(_FakeStore):
        listings = 0

        def files(self) -> list[dict]:
            self.listings += 1
            if self.listings == 1:
                return super().files()
            # An import re-uploads the unlinked copy under its fixed name right after the first listing.
            just_now = (NOW - timedelta(minutes=1)).isoformat()
            return [_blob(b["pathname"], uploaded=just_now) if b["pathname"].endswith("ZzZ999.png") else b
                    for b in self.blobs]

    store, conn = _ReUploaded(blobs), _FakeConn(tasks)
    with pytest.raises(RuntimeError, match="changed since the plan"):
        clean_up_blobs(conn, store, delete=True, expect_sha=sha, now=NOW)
    assert store.deleted == [] and conn.updates == []


def test_a_link_written_after_the_plan_stops_the_delete() -> None:
    blobs, tasks = _store_and_tasks()
    sha = cleanup_plan(blobs, tasks, NOW)["sha"]
    linked = tasks + [_task("again", NEW_RUN, "bench/old/t/final-ZzZ999.png", [])]

    class _Linking(_FakeConn):
        reads = 0

        def execute(self, sql: str, params: tuple = ()):
            if sql.startswith("SELECT"):
                self.reads += 1
                self.tasks = tasks if self.reads == 1 else linked
            return super().execute(sql, params)

    store, conn = _FakeStore(blobs), _Linking(tasks)
    with pytest.raises(RuntimeError, match="changed since the plan"):
        clean_up_blobs(conn, store, delete=True, expect_sha=sha, now=NOW)
    assert store.deleted == [] and conn.updates == []


def test_a_re_import_without_new_links_keeps_the_stored_ones() -> None:
    # Fable on #532: a re-import whose upload failed (or ran without --blob) wrote rows with no links, and the next
    # cleanup then deleted the run's files, final screens included, as linked to nothing.
    stored = [("go_back", 1, {"task": "go_back", "screenshot_url": "https://store.example/bench/r/go_back/final.jpg",
                              "step_screenshots": [{"step": 1, "url": "https://store.example/bench/r/go_back/step_001.jpg"}],
                              "trace_url": "https://store.example/bench/r/go_back/trace.zip"})]
    no_links = [{"task": "go_back", "attempt": 1, "result": {"task": "go_back", "outcome": "failure"}}]
    kept = keep_stored_links(no_links, stored)[0]["result"]
    assert kept["screenshot_url"].endswith("final.jpg") and kept["trace_url"].endswith("trace.zip")
    assert kept["step_screenshots"] == stored[0][2]["step_screenshots"] and kept["outcome"] == "failure"

    fresh = [{"task": "go_back", "attempt": 1, "result": {"task": "go_back", "screenshot_url": "https://new/final.jpg"}}]
    fresh_result = keep_stored_links(fresh, stored)[0]["result"]
    assert fresh_result["screenshot_url"] == "https://new/final.jpg"
    # Fable on #532: a row that got any new link keeps only its own, so an upload that left a screen out on
    # purpose (a secret step) never gets an older link mixed back in.
    assert "trace_url" not in fresh_result and "step_screenshots" not in fresh_result
    steps_only = [{"task": "go_back", "attempt": 1, "result": {"task": "go_back", "step_screenshots": []}}]
    assert "screenshot_url" not in keep_stored_links(steps_only, stored)[0]["result"]
    other_attempt = [{"task": "go_back", "attempt": 2, "result": {"task": "go_back"}}]
    assert "screenshot_url" not in keep_stored_links(other_attempt, stored)[0]["result"]


def test_write_report_carries_the_stored_links_into_the_new_rows(monkeypatch) -> None:
    json_mod = types.ModuleType("psycopg.types.json")
    setattr(json_mod, "Jsonb", lambda value: value)
    for name, mod in (("psycopg", types.ModuleType("psycopg")), ("psycopg.types", types.ModuleType("psycopg.types")),
                      ("psycopg.types.json", json_mod)):
        monkeypatch.setitem(sys.modules, name, mod)
    stored_link = "https://store.example/bench/r/go_back/final.jpg"
    inserted: list = []

    class _Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *exc) -> None:
            pass

        def executemany(self, sql: str, rows: list) -> None:
            inserted.extend(rows)

    class _Conn:
        def execute(self, sql: str, params=()):
            rows = [("go_back", 1, {"task": "go_back", "screenshot_url": stored_link})] if sql.startswith("SELECT") else []
            return type("Cursor", (), {"fetchall": lambda _self: rows})()

        def transaction(self):
            return contextlib.nullcontext()

        def cursor(self):
            return _Cursor()

    write_report(_Conn(), _report())
    by_task = {row["task"]: row["result"] for row in inserted}
    assert by_task["go_back"]["screenshot_url"] == stored_link
    assert "screenshot_url" not in by_task["slow_task"]


def test_the_automatic_delete_refuses_a_mostly_unlinked_store() -> None:
    # Fable on #532: a partly restored database would let the import's own cleanup delete most of the store unseen.
    blobs, tasks = _store_and_tasks()
    blobs = blobs + [_blob(f"bench/gone/t{n}/final.png") for n in range(60)]
    store, conn = _FakeStore(blobs), _FakeConn(tasks)
    with pytest.raises(RuntimeError, match="more than an automatic delete may remove"):
        clean_up_blobs(conn, store, delete=True, auto=True, now=NOW)
    assert store.deleted == [] and conn.updates == []
    sha = cleanup_plan(blobs, tasks, NOW)["sha"]  # a person who saw the list can still approve it
    clean_up_blobs(conn, store, delete=True, expect_sha=sha, now=NOW)
    assert len(store.deleted) == 63


def test_the_command_never_deletes_without_the_approved_sha(monkeypatch) -> None:
    calls: list[dict] = []
    monkeypatch.setenv("BLOB_READ_WRITE_TOKEN", "vercel_blob_rw_fake_value")
    monkeypatch.setattr(dashboard, "connect", lambda url: contextlib.nullcontext(object()))
    monkeypatch.setattr(dashboard, "blob_store", lambda token: object())
    monkeypatch.setattr(dashboard, "clean_up_blobs", lambda conn, store, **kw: calls.append(kw) or {})
    main(["cleanup-blobs", "--database-url", "postgresql://unused", "--delete", "--expect-sha", "0123456789abcdef"])
    assert calls and not calls[0].get("auto") and calls[0]["expect_sha"] == "0123456789abcdef"


def test_the_cleanup_job_waits_for_the_import_and_keeps_its_secrets_on_one_step() -> None:
    import yaml

    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github/workflows/dashboard-data.yml").read_text(encoding="utf-8"))
    job = workflow["jobs"]["blob-cleanup"]
    assert job["needs"] == ["import", "wrong-step-pictures"] and job["if"].startswith("always() && ")
    assert "env" not in job
    holders = [step for step in job["steps"] if "secrets." in str(step.get("env", {}))]
    assert [step["name"] for step in holders] == ["List (and, only with an approved sha, delete) what nothing needs"]
    assert job["steps"][0]["with"]["ref"] == "${{ github.event.repository.default_branch }}"
    assert "--ignore-scripts" in job["steps"][1]["run"]


def test_the_import_cleanup_spares_the_runs_it_just_wrote(capsys, frozen_clock) -> None:
    # Fable on #532: a re-import under the same run key with other task names dropped the old rows, and the
    # automatic delete then removed those tasks' files at once, final screens included, with no list shown.
    blobs, tasks = _store_and_tasks()
    store, conn = _FakeStore(blobs), _FakeConn(tasks)
    clean_up_after_import(conn, store, "delete", ["old"])
    assert store.deleted == [] and conn.updates == []  # every delete in this store is under bench/old/
    assert "would delete 0 files" in capsys.readouterr().out

    sha = cleanup_plan(blobs, tasks, NOW)["sha"]  # a manual cleanup later still lists them
    clean_up_blobs(conn, store, delete=True, expect_sha=sha, now=NOW)
    assert len(store.deleted) == 3 and conn.updates == [("old", "t", 1)]
