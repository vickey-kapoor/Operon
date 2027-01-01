import io
import json
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.ci.conftest import load_script

ROOT = Path(__file__).resolve().parents[1]
scan = load_script("research_scan")

FEED = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/abs/2611.01234v2</id><title>New
    GUI Agent Paper</title><published>2026-11-10T01:00:00Z</published>
    <summary>It does a thing. It does another thing.</summary>
    <author><name>Ada A</name></author><author><name>Bo B</name></author></entry>
  <entry><id>http://arxiv.org/abs/2404.07972v1</id><title>OSWorld</title>
    <published>2024-04-11T00:00:00Z</published><summary>Old.</summary><author><name>X Y</name></author></entry>
</feed>"""


def test_known_ids_ignores_versions_and_finds_links():
    text = "see [x](https://arxiv.org/abs/2404.07972) and 2611.01234v3"
    assert scan.known_ids(text) == {"2404.07972", "2611.01234"}


def test_collect_skips_known_and_duplicate_papers_across_themes():
    start, end = datetime(2026, 11, 7, tzinfo=UTC), datetime(2026, 11, 14, tzinfo=UTC)
    found = scan.collect(lambda url: FEED, start, end, {"2404.07972"}, sleep=0)
    assert [p["id"] for papers in found.values() for p in papers] == ["2611.01234"]
    assert len(found) == 1  # later themes return the same paper, which is dropped


def test_build_url_has_date_window_and_newest_first():
    url = scan.build_url("all:x", datetime(2026, 11, 7, tzinfo=UTC), datetime(2026, 11, 14, tzinfo=UTC))
    assert "20261107" in url and "20261114" in url and "sortOrder=descending" in url


def test_render_and_insert_put_new_week_on_top():
    found = {"Agent designs": scan.parse_feed(FEED)[:1]}
    section = scan.render_markdown("2026-11-14", found)
    assert "Ada A et al." in section and "https://arxiv.org/abs/2611.01234" in section
    doc = f"intro\n\n{scan.HEADING}\n\n### Weekly scan 2026-11-07\n- old\n"
    out = scan.insert_section(doc, section)
    assert out.index("2026-11-14") < out.index("2026-11-07")


def test_insert_adds_heading_when_missing():
    assert scan.HEADING in scan.insert_section("intro\n", "### Weekly scan 2026-11-14\n")


def test_excerpt_cuts_at_sentence_end():
    text = "A" * 100 + ". " + "B" * 300
    assert scan.excerpt(text).endswith(".")


class FakePage:
    """A Confluence page behind ``urlopen``: a PUT on a wrong version is a 409. ``puts`` says how each PUT goes."""

    def __init__(self, monkeypatch, *puts: str) -> None:
        self.version, self.body, self.sent, self.puts = 1, "<p>intro</p>", [], list(puts)
        monkeypatch.setattr(scan.urllib.request, "urlopen", self.urlopen)
        monkeypatch.setattr(scan.time, "sleep", self.sleep)
        self.late: str | None = None

    def sleep(self, _s) -> None:
        if self.late:
            self.version, self.body, self.late = self.version + 1, self.late, None

    def urlopen(self, req, timeout):
        if req.get_method() == "GET":
            page = {"title": "t", "version": {"number": self.version}, "body": {"storage": {"value": self.body}}}
            return io.BytesIO(json.dumps(page).encode())
        payload = json.loads(req.data)
        self.sent.append(payload["version"]["number"])
        how = self.puts.pop(0) if self.puts else "ok"
        if how == "refused":
            raise urllib.error.HTTPError(req.full_url, 400, "refused", {}, None)
        if how == "lost after an edit":
            self.version, self.body = self.version + 1, self.body + "<p>theirs</p>"
            raise TimeoutError("lost")
        if payload["version"]["number"] != self.version + 1:
            raise urllib.error.HTTPError(req.full_url, 409, "conflict", {}, None)
        if how == "lost, saved a moment later":
            self.late = payload["body"]["storage"]["value"]
            raise TimeoutError("lost")
        self.version, self.body = self.version + 1, payload["body"]["storage"]["value"]
        if how == "saved, reply lost":
            raise TimeoutError("lost")
        return io.BytesIO(b"{}")


def sync() -> bool:
    return scan.sync_confluence("2026-11-14", "<h3>Weekly scan 2026-11-14</h3>", "https://x", "1", "e", "t")


def test_a_saved_page_whose_reply_was_lost_is_not_written_again(monkeypatch):
    page = FakePage(monkeypatch, "saved, reply lost")
    assert sync() is True
    assert page.sent == [2] and page.body.count("Weekly scan 2026-11-14") == 1


def test_a_write_lost_before_saving_is_rebuilt_from_the_page_as_it_is_now(monkeypatch):
    page = FakePage(monkeypatch, "lost after an edit")
    assert sync() is True
    assert page.sent == [2, 3] and "<p>theirs</p>" in page.body and page.body.count("Weekly scan 2026-11-14") == 1


def test_the_look_after_the_last_write_waits_for_a_late_save(monkeypatch):
    page = FakePage(monkeypatch, "refused", "refused", "lost, saved a moment later")
    assert sync() is True
    assert page.sent == [2, 2, 2] and page.body.count("Weekly scan 2026-11-14") == 1


def test_three_refused_writes_raise_the_writes_own_error(monkeypatch):
    page = FakePage(monkeypatch, "refused", "refused", "refused")
    with pytest.raises(urllib.error.HTTPError, match="refused"):
        sync()
    assert page.sent == [2, 2, 2]
