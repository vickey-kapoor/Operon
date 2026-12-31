"""KAN-682: the pictures of the step where a reviewed failed task went wrong. All data is made up."""

from __future__ import annotations

import contextlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from PIL import Image

import evals.dashboard as dashboard
from evals.dashboard import cleanup_plan, keep_stored_links, link_wrong_steps, main

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
STARTED = NOW - timedelta(days=5)
STORE = "https://s.private.blob.vercel-storage.com/"
PRIVATE_TEXT = "PRIVATE-REVIEW-TEXT"
CHROME = "chrome/aaaa-1111"


@pytest.fixture(autouse=True)
def _own_vault(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))


def _run_dir(files: Path, run_id: str, typed: dict[int, str] | None = None, log: bool = True) -> Path:
    """An artifact laid out as the OSWorld workflow uploads it, with three steps."""
    run_dir = files / "osworld-report-1" / ".var" / "bench" / "osworld-runs" / run_id
    rows = []
    for step in (1, 2, 3):
        (run_dir / f"step_{step}").mkdir(parents=True)
        for when in ("before", "after"):
            Image.new("RGB", (64, 36), (step, 0, 0)).save(run_dir / f"step_{step}" / f"{when}.png")
        action = {"action_type": "type", "text": (typed or {}).get(step, "hello")}
        rows.append({"step_index": step, "executed_action": {"action": action}})
    if log:
        (run_dir / "run.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return run_dir


def _row(task: str, run_id: str, outcome: str = "failure", workflow: str = "77", **more) -> dict:
    return {"run_key": f"key-{workflow}", "task": task, "attempt": 1, "outcome": outcome,
            "result": {"task": task, "run_id": run_id, "status": "failed" if outcome != "success" else "passed", **more},
            "started_at": STARTED, "mode": "osworldfull", "model": "m", "model_profile": None,
            "harness_profile": "thin", "workflow": workflow}


def _told(task: str, step: object = 2) -> dict:
    return {"task": task, "kind": "misclick", "why": PRIVATE_TEXT, "note": PRIVATE_TEXT, "step": step, "sure": True}


class _Conn:
    """The few statements ``link_wrong_steps`` sends; the SQL itself runs in the Postgres test below."""

    def __init__(self, rows: list[dict], reviews: list[tuple[str, object]]) -> None:
        self.rows, self.reviews = rows, reviews

    def execute(self, sql: str, params: tuple = ()):
        out: list = []
        if "to_regclass" in sql:
            out = [("run_reviews",)]
        elif "FROM run_reviews" in sql:
            out = [(ids, entry) for ids, entry in self.reviews if params[0] in ids.split(",")]
        elif sql.startswith("SELECT t.run_key"):
            out = [tuple(row.values()) for row in self.rows if row["workflow"] in params[0]]
        else:
            links, key, task, attempt = params
            for row in self.rows:
                if (row["run_key"], row["task"], row["attempt"]) == (key, task, attempt):
                    row["result"] = {**row["result"], "step_screenshots": links.obj}
        return type("Cursor", (), {"fetchall": lambda _self: out, "fetchone": lambda _self: out[0]})()

    def transaction(self):
        return contextlib.nullcontext()

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass


def _review(*told: dict, ids: str = "77") -> list[tuple[str, object]]:
    return [(ids, {"tasks": list(told)})]


def _link(tmp_path: Path, conn, uploaded: list[str] | None = None, run_id: str = "77", now: datetime = NOW) -> int:
    def upload(files: list[tuple[Path, str]]) -> list[str]:
        assert all(path.is_file() for path, _ in files)
        if uploaded is not None:
            uploaded.extend(name for _, name in files)
        return [STORE + name for _, name in files]

    (tmp_path / "work").mkdir(exist_ok=True)
    return link_wrong_steps(conn, run_id, tmp_path / "files", upload, tmp_path / "work", now=now)


def test_only_the_named_step_of_each_failed_task_is_uploaded_and_linked(tmp_path, capsys) -> None:
    pytest.importorskip("psycopg")
    _run_dir(tmp_path / "files", "uuid-a")
    conn = _Conn([_row(CHROME, "uuid-a")], _review(_told(CHROME)))
    uploaded: list[str] = []
    assert _link(tmp_path, conn, uploaded) == 2
    base = "bench/key-77/chrome_aaaa-1111/step_002"
    assert uploaded == [f"{base}.jpg", f"{base}-after.jpg"]
    assert conn.rows[0]["result"]["step_screenshots"] == [
        {"step": 2, "url": f"{STORE}{base}.jpg", "when": "before"},
        {"step": 2, "url": f"{STORE}{base}-after.jpg", "when": "after"},
    ]
    out = capsys.readouterr().out
    assert "run 77: 2 pictures for 1 tasks, 0 skipped" in out and PRIVATE_TEXT not in out


def test_a_second_import_keeps_the_links_and_the_cleanup_keeps_them_for_60_days(tmp_path) -> None:
    pytest.importorskip("psycopg")
    _run_dir(tmp_path / "files", "uuid-a")
    conn = _Conn([_row(CHROME, "uuid-a")], _review(_told(CHROME)))
    uploaded: list[str] = []
    _link(tmp_path, conn, uploaded)
    stored = conn.rows[0]["result"]
    again = keep_stored_links([{"task": CHROME, "attempt": 1, "result": {"task": CHROME}}], [(CHROME, 1, stored)])
    assert again[0]["result"]["step_screenshots"] == stored["step_screenshots"]

    blobs = [{"url": STORE + name, "pathname": name, "size": 1, "uploadedAt": NOW.isoformat()} for name in uploaded]
    task = {"run_key": "key-77", "task": CHROME, "attempt": 1, "result": stored, "started_at": STARTED}
    for later in (NOW, NOW + timedelta(days=2), STARTED + timedelta(days=59)):
        plan = cleanup_plan(blobs, [task], later)
        assert plan["deletes"] == [] and plan["clear"] == []
    plan = cleanup_plan(blobs, [task], STARTED + timedelta(days=61))
    assert sorted(b["pathname"] for b in plan["deletes"]) == sorted(uploaded)
    assert plan["clear"] == [("key-77", CHROME, 1)]


def test_an_old_run_is_warned_about(tmp_path, capsys) -> None:
    pytest.importorskip("psycopg")
    _run_dir(tmp_path / "files", "uuid-a")
    conn = _Conn([_row(CHROME, "uuid-a")], _review(_told(CHROME)))
    assert _link(tmp_path, conn, now=NOW + timedelta(days=90)) == 2
    assert "::warning::Run 77 started more than 60 days ago" in capsys.readouterr().out


@pytest.mark.parametrize(("step", "shown"), [(2, []), (3, ["after"]), (1, ["before", "after"])])
def test_a_secret_step_and_the_screen_it_left_are_left_out(tmp_path, capsys, step: int, shown: list[str]) -> None:
    pytest.importorskip("psycopg")
    _run_dir(tmp_path / "files", "uuid-a", typed={2: "{{secret:bank}}"})
    conn = _Conn([_row(CHROME, "uuid-a")], _review(_told(CHROME, step)))
    assert _link(tmp_path, conn) == len(shown)
    assert [s["when"] for s in conn.rows[0]["result"].get("step_screenshots", [])] == shown
    assert ("left out: may show a secret" in capsys.readouterr().out) is not shown


def test_an_unreadable_stored_secret_or_no_operon_shows_nothing(tmp_path, monkeypatch) -> None:
    from operon.core import vault

    run_dir = _run_dir(tmp_path, "uuid-a")

    def unreadable(strict: bool = False) -> list[str]:
        raise vault.SecretError("unreadable")

    monkeypatch.setattr(vault, "stored_secret_values", unreadable)
    assert dashboard.wrong_step_screens(run_dir, 2) == ([], "left out: may show a secret")
    monkeypatch.setattr(dashboard, "_run_export", lambda: None)
    assert dashboard.wrong_step_screens(run_dir, 2) == ([], "left out: may show a secret")


def test_every_task_without_a_picture_is_named_and_no_review_text_is_logged(tmp_path, capsys) -> None:
    pytest.importorskip("psycopg")
    files = tmp_path / "files"
    _run_dir(files, "uuid-ok")
    _run_dir(files, "uuid-nolog", log=False)
    gone = _run_dir(files, "uuid-nofile")
    for when in ("before", "after"):
        (gone / "step_2" / f"{when}.png").unlink()
    rows = [
        _row("a/nofolder", "uuid-none"), _row("a/nofile", "uuid-nofile"), _row("a/nostep", "uuid-ok"),
        _row("a/boolstep", "uuid-ok"), _row("a/nolog", "uuid-nolog"), _row("a/otherpart", "uuid-ok", workflow="78"),
        _row("a/passed", "uuid-ok"), _row("a/passed", "uuid-ok", "success", workflow="78"),
        _row("a/unscored", "uuid-ok", "error"), _row("a/cut", "uuid-ok", cut_off=True), _row("odd name", "uuid-ok"),
    ]
    reviews = _review(
        _told("a/nofolder"), _told("a/nofile"), _told("a/nostep", None), _told("a/boolstep", True), _told("a/nolog"),
        _told("a/otherpart"), _told("a/passed"), _told("a/unscored"), _told("a/cut"), _told("a/missing"),
        _told("odd name", None), "not a task", {"task": 5}, ids="77,78",
    )
    reviews += [("77", "not a review"), ("77", {"tasks": "none"}), ("77", {"tasks": [_told("a/smaller-review")]})]
    assert _link(tmp_path, _Conn(rows, reviews)) == 0
    out = capsys.readouterr().out
    for line in (
        "a/nofolder: skipped, no run folder", "a/nofile: skipped, no picture of step 2", "a/nostep: skipped, no wrong step",
        "a/boolstep: skipped, no wrong step", "a/nolog: skipped, no step log", "a/otherpart: skipped, in run 78",
        "a/passed: skipped, passed", "a/unscored: skipped, no scored result", "a/cut: skipped, no scored result",
        "a/missing: skipped, not in the stored results", "a task with an odd name: skipped, no wrong step",
        "run 77: 0 pictures for 0 tasks, 11 skipped",
    ):
        assert line in out, line
    assert PRIVATE_TEXT not in out and "odd name\n" not in out.replace("an odd name", "")
    assert all("step_screenshots" not in row["result"] for row in rows)


def test_a_linked_picture_or_step_folder_is_not_followed(tmp_path) -> None:
    run_dir = _run_dir(tmp_path, "uuid-a")
    picture = run_dir / "step_2" / "before.png"
    picture.unlink()
    try:
        os.symlink(run_dir / "step_1" / "before.png", picture)
        os.symlink(run_dir / "step_1", run_dir / "step_4", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks cannot be made here")
    assert [when for when, _ in dashboard.wrong_step_screens(run_dir, 2)[0]] == ["after"]
    assert dashboard.wrong_step_screens(run_dir, 4) == ([], "no picture of step 4")


def test_a_failed_upload_links_nothing(tmp_path) -> None:
    pytest.importorskip("psycopg")
    _run_dir(tmp_path / "files", "uuid-a")
    conn = _Conn([_row(CHROME, "uuid-a")], _review(_told(CHROME)))
    (tmp_path / "work").mkdir()
    with pytest.raises(RuntimeError, match="uploaded 1 of 2"):
        link_wrong_steps(conn, "77", tmp_path / "files", lambda files: ["only-one"], tmp_path / "work", now=NOW)
    assert "step_screenshots" not in conn.rows[0]["result"]


def test_runs_of_two_setups_are_refused_and_an_unreviewed_run_is_said(tmp_path, capsys) -> None:
    pytest.importorskip("psycopg")
    _run_dir(tmp_path / "files", "uuid-a")
    rows = [_row(CHROME, "uuid-a"), {**_row("a/other", "uuid-a"), "model": "another"}]
    uploaded: list[str] = []
    assert _link(tmp_path, _Conn(rows, _review(_told(CHROME))), uploaded) == 0
    assert _link(tmp_path, _Conn(rows, _review(_told(CHROME))), uploaded, run_id="99") == 0
    out = capsys.readouterr().out
    assert uploaded == [] and "more than one setup" in out and "No usable review holds run 99" in out


def test_the_command_checks_its_token_and_run_id_and_reports_an_error(monkeypatch, capsys) -> None:
    args = ["wrong-step-pictures", "folder", "--database-url", "postgresql://unused", "--run-id"]
    monkeypatch.delenv("BLOB_READ_WRITE_TOKEN", raising=False)
    assert main([*args, "77"]) == 2
    monkeypatch.setenv("BLOB_READ_WRITE_TOKEN", "fake")
    assert main([*args, "77;ls"]) == 2
    monkeypatch.setattr(dashboard, "connect", lambda url: contextlib.nullcontext(object()))

    def broken(*a, **k):
        raise RuntimeError("made-up trouble")

    monkeypatch.setattr(dashboard, "link_wrong_steps", broken)
    assert main([*args, "77"]) == 1
    assert "::error::made-up trouble" in capsys.readouterr().err


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_the_pictures_are_linked_in_a_real_database(tmp_path, capsys) -> None:
    psycopg = pytest.importorskip("psycopg")
    base = os.environ["OPERON_TEST_DATABASE_URL"]
    reviews_sql = (Path(__file__).resolve().parents[2] / "dashboard" / "schema" / "run_reviews.sql").read_text(encoding="utf-8")
    with psycopg.connect(base) as conn:
        conn.execute("DROP SCHEMA IF EXISTS wrong_steps_test CASCADE")
        conn.execute("CREATE SCHEMA wrong_steps_test")
    try:
        _run_dir(tmp_path / "files", "uuid-a")
        url = f"{base}{'&' if '?' in base else '?'}options=-csearch_path%3Dwrong_steps_test"
        with psycopg.connect(url) as conn:
            conn.execute(dashboard.SCHEMA)
            conn.commit()
            with pytest.raises(RuntimeError, match="run_reviews does not exist"):
                _link(tmp_path, conn)
            conn.rollback()
            conn.execute(reviews_sql)
            conn.execute("INSERT INTO run_reviews VALUES ('7,77,78', %s)", (json.dumps({"tasks": [_told(CHROME)]}),))
            for key, workflow, mode in (("key-77", "77", "osworldfull"), ("key-7", "7", "osworldfull"), ("key-x", "771", "osworld")):
                conn.execute(
                    "INSERT INTO bench_runs (key, mode, suite, model, started_at, github_run_url, config, summary) "
                    "VALUES (%s, %s, %s, 'm', %s, %s, '{}', '{}')",
                    (key, mode, mode, STARTED, f"https://github.com/o/r/actions/runs/{workflow}"),
                )
            result = json.dumps({"task": CHROME, "run_id": "uuid-a", "status": "failed", "score": 0})
            conn.execute(
                "INSERT INTO bench_task_results (run_key, position, task, outcome, result) "
                "VALUES ('key-77', 0, %s, 'failure', %s)", (CHROME, result),
            )
            conn.commit()
            assert _link(tmp_path, conn) == 2
        with psycopg.connect(url) as conn:
            stored = conn.execute("SELECT result FROM bench_task_results WHERE run_key = 'key-77'").fetchone()[0]
        assert [(s["step"], s["when"]) for s in stored["step_screenshots"]] == [(2, "before"), (2, "after")]
        assert stored["run_id"] == "uuid-a"
    finally:
        with psycopg.connect(base) as conn:
            conn.execute("DROP SCHEMA wrong_steps_test CASCADE")
