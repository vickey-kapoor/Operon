"""KAN-556: the scheduled-task file. Wall-clock times, one claim per occurrence, a damaged file left alone."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from operon.core.secret_text import default_masker
from operon.store import schedules
from operon.store.schedules import (
    ScheduleError,
    ScheduleFileError,
    ScheduleStore,
    instant,
)

UTC = timezone.utc
CHICAGO = ZoneInfo("America/Chicago")
NOW = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)


def _store(tmp_path, tz=UTC) -> ScheduleStore:
    return ScheduleStore(tmp_path / "schedules.json", tz=tz)


def test_a_once_task_is_claimed_once_and_is_then_done(tmp_path) -> None:
    store = _store(tmp_path)
    entry = store.add(intent=" Read the news ", at="2027-01-04 08:00", now=NOW)
    assert entry.intent == "Read the news" and entry.next_at == "2027-01-04T08:00"
    due = instant(entry.next_at, UTC)
    claimed = store.claim(entry.id, entry.next_at, due)
    assert claimed is not None and claimed.next_at is None
    assert store.claim(entry.id, entry.next_at, due) is None
    assert store.list()[0].next_at is None
    if sys.platform != "win32":
        assert store.path.stat().st_mode & 0o777 == 0o600


def test_two_stores_on_one_file_take_an_occurrence_once(tmp_path) -> None:
    first, second = _store(tmp_path), _store(tmp_path)
    entry = first.add(intent="x", at="2027-01-04T08:00", now=NOW, repeat="weekly")
    due = instant(entry.next_at, UTC)
    seen = second.list()[0]
    assert first.claim(entry.id, entry.next_at, due) is not None
    assert second.claim(entry.id, seen.next_at, due) is None
    assert second.list()[0].next_at == "2027-01-11T08:00"


def test_a_weekly_8_oclock_stays_8_oclock_across_the_clock_change(tmp_path) -> None:
    store = _store(tmp_path, CHICAGO)
    entry = store.add(intent="x", at="2027-03-08 08:00", now=NOW, repeat="weekly")
    before = instant(entry.next_at, CHICAGO)
    claimed = store.claim(entry.id, entry.next_at, before)
    assert claimed is not None and claimed.next_at == "2027-03-15T08:00"
    after = instant(claimed.next_at, CHICAGO)
    assert (before.hour, after.hour) == (14, 13)  # summer time began on 2027-03-14
    assert after - before == timedelta(days=7, hours=-1)


def test_a_long_missed_weekly_task_moves_to_the_next_future_week(tmp_path) -> None:
    store = _store(tmp_path)
    entry = store.add(intent="x", at="2027-01-04 08:00", now=NOW, repeat="weekly")
    later = datetime(2027, 1, 26, 9, 0, tzinfo=UTC)
    claimed = store.claim(entry.id, entry.next_at, later, status="missed")
    assert claimed is not None and claimed.next_at == "2027-02-01T08:00" and claimed.last_status == "missed"


def test_a_weekly_start_in_the_past_begins_at_the_next_one(tmp_path) -> None:
    entry = _store(tmp_path).add(intent="x", at="2026-12-28 08:00", now=NOW, repeat="weekly")
    assert entry.next_at == "2027-01-04T08:00"


def test_an_offset_becomes_local_time_and_a_past_once_task_is_refused(tmp_path) -> None:
    store = _store(tmp_path, CHICAGO)
    assert store.add(intent="x", at="2027-01-04T14:00+00:00", now=NOW).next_at == "2027-01-04T08:00"
    with pytest.raises(ScheduleError, match="passed"):
        store.add(intent="x", at="2026-12-31 08:00", now=NOW)
    for bad in ("2027-01-04", "Monday at 8", "9999-01-01 08:00"):
        with pytest.raises(ScheduleError, match="date and time"):
            store.add(intent="x", at=bad, now=NOW)


def test_a_damaged_file_is_kept_and_refused(tmp_path) -> None:
    store = _store(tmp_path)
    store.path.write_text('{"schedules": [{"id": "zz"', encoding="utf-8")
    for act in (store.list, lambda: store.add(intent="x", at="2027-01-04 08:00", now=NOW), lambda: store.remove("0" * 32)):
        with pytest.raises(ScheduleFileError, match="cannot be read"):
            act()
    assert store.path.read_text(encoding="utf-8") == '{"schedules": [{"id": "zz"'


def test_a_stored_value_is_refused_and_a_placeholder_is_not(tmp_path) -> None:
    default_masker().register_typed("hunter2-value")
    store = _store(tmp_path)
    with pytest.raises(ScheduleError, match="secret:NAME"):
        store.add(intent="Sign in with hunter2-value", at="2027-01-04 08:00", now=NOW)
    with pytest.raises(ScheduleError, match="secret:NAME"):
        store.add(intent="x", start_url="https://example.com/?token=abc123def", at="2027-01-04 08:00", now=NOW)
    assert not store.path.exists()
    store.add(intent="Sign in with {{secret:SITE}}", at="2027-01-04 08:00", now=NOW)
    assert json.loads(store.path.read_text(encoding="utf-8"))["schedules"][0]["intent"].endswith("{{secret:SITE}}")


def test_there_is_a_limit(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(schedules, "MAX_SCHEDULES", 1)
    store = _store(tmp_path)
    entry = store.add(intent="x", at="2027-01-04 08:00", now=NOW)
    with pytest.raises(ScheduleError, match="at most 1"):
        store.add(intent="y", at="2027-01-04 08:00", now=NOW)
    assert store.remove(entry.id) and not store.remove(entry.id)


def test_finished_one_off_tasks_make_room_oldest_first(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(schedules, "MAX_SCHEDULES", 3)
    store = _store(tmp_path)
    old, newer = (store.add(intent=name, at="2027-01-04 08:00", now=NOW) for name in ("old", "newer"))
    for days, entry in ((1, newer), (0, old)):
        store.claim(entry.id, entry.next_at, NOW + timedelta(days=days))
    store.add(intent="waiting", at="2027-01-04 08:00", now=NOW)
    store.add(intent="fourth", at="2027-01-04 08:00", now=NOW)
    assert [entry.intent for entry in store.list()] == ["newer", "waiting", "fourth"]
    store.add(intent="fifth", at="2027-01-04 08:00", now=NOW)
    assert [entry.intent for entry in store.list()] == ["waiting", "fourth", "fifth"]
    with pytest.raises(ScheduleError, match="at most 3"):
        store.add(intent="sixth", at="2027-01-04 08:00", now=NOW)


def test_skipping_stale_weeks_keeps_one_that_is_still_in_time(tmp_path) -> None:
    store = _store(tmp_path)
    entry = store.add(intent="x", at="2027-01-04 08:00", now=NOW, repeat="weekly")
    now = datetime(2027, 1, 18, 8, 5, tzinfo=UTC)
    claimed = store.claim(entry.id, entry.next_at, now, status="missed", keep_since=now - timedelta(hours=1))
    assert claimed is not None and claimed.next_at == "2027-01-18T08:00"
