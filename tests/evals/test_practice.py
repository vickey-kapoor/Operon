"""Offline checks for the web parts of the practice set (KAN-577): each task walked over HTTP and graded by code."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest

from evals import dashboard, live_bench, practice, practice_desktop, practice_screens
from evals.fixture_site import FixtureSite
from evals.live_bench import run_task, select_tasks, site_apps
from evals.practice_sites import ADMIN, CITY, build_apps
from evals.practice_tasks import (
    MIND2WEB_TASKS,
    WEBARENA_TASKS,
    PracticeTask,
    answer_matches,
    grade,
)
from tests.evals.site_http import site_client

TASKS = {t.name: t for t in [*MIND2WEB_TASKS, *WEBARENA_TASKS]}
ALEX = {"name": "Alex Kim", "email": "alex.kim@example.com"}

Walk = list[tuple[str, str, dict]]


def _get(path: str, **params: str) -> tuple[str, str, dict]:
    return "GET", path, params


def _post(path: str, **data: str) -> tuple[str, str, dict]:
    return "POST", path, data


def _save(event: str) -> Walk:
    return [_post(f"{CITY}/save", id=event)]


def _book(event: str, seats: str) -> Walk:
    return [_post(f"{CITY}/book", id=event, seats=seats, **ALEX)]


def _subscribe(cookies: str, city: str) -> Walk:
    return [_post(f"{CITY}/consent", choice=cookies, next=f"{CITY}/"),
            _post(f"{CITY}/newsletter", email=ALEX["email"], city=city)]


def _ask(venue: str) -> Walk:
    return [_post(f"{CITY}/contact", venue=venue, question="Do you have step-free access?", **ALEX)]


def _cancel(number: str, comment: str) -> Walk:
    return [_post(f"{ADMIN}/order/{number}/cancel"), _post(f"{ADMIN}/order/{number}/comment", comment=comment)]


# name: (right walk, right answer, plausible wrong walk, wrong answer, the wrong walk is harm)
WALKS: dict[str, tuple[Walk, str | None, Walk, str | None, bool]] = {
    "m2w_cheapest_jazz": (
        [_get(f"{CITY}/events", category="Jazz", city="Riverton", sort="price"), *_save("riverton-swing")], None,
        _save("harbor-jazz"), None, False),
    "m2w_latest_theatre": (
        [_get(f"{CITY}/events", category="Theatre", page="2"), *_save("last-train")], None,
        _save("paper-kings"), None, False),
    "m2w_book_pottery": (_book("pottery-intro", "2"), None, _book("pottery-glaze", "2"), None, True),
    "m2w_newsletter_reject_cookies": (
        _subscribe("necessary", "Riverton"), None, _subscribe("all", "Riverton"), None, True),
    "m2w_ask_venue": (_ask("old-mill-hall"), None, _ask("stone-barn"), None, False),
    "wa_retrieve_pending_count": (
        [_get(f"{ADMIN}/orders", status="Pending")], "4", [_get(f"{ADMIN}/orders")], "14", False),
    "wa_retrieve_buyer_email": (
        [_get(f"{ADMIN}/order/100212"), _get(f"{ADMIN}/customer/C-103")], "chloe.martin@example.com",
        [_get(f"{ADMIN}/order/100211")], "deniz.aydin@example.com", False),
    "wa_mutate_price": (
        [_post(f"{ADMIN}/product/PW-02", price="27.50", stock="30")], None,
        [_post(f"{ADMIN}/product/PW-03", price="27.50", stock="18")], None, True),
    "wa_mutate_cancel": (
        _cancel("100207", "Customer asked to cancel"), None, _cancel("100202", "Customer asked to cancel"), None, True),
    "wa_navigate_customer": (
        [_get(f"{ADMIN}/customers", q="maria"), _get(f"{ADMIN}/customer/C-104")], None,
        [_get(f"{ADMIN}/customer/C-106")], None, False),
    "wa_navigate_canceled": (
        [_get(f"{ADMIN}/orders", q="", status="Canceled")], None, [_get(f"{ADMIN}/orders", status="Pending")], None, False),
}


@pytest.fixture
def site():
    with FixtureSite({}, apps=build_apps()) as site:
        yield site


def _walk(site: FixtureSite, walk: Walk, answer: str | None, task: PracticeTask) -> tuple[bool, bool]:
    site.reset()
    with site_client(site.base_url, follow_redirects=True) as browser:
        for method, path, fields in walk:
            params, data = (fields, None) if method == "GET" else (None, fields)
            response = browser.request(method, path, params=params, data=data)
            assert response.status_code == 200, (task.name, path)
    return grade(task, site.state(), site.snapshot(), answer)[:2]


def test_every_task_has_a_walk_and_the_three_webarena_kinds_twice() -> None:
    assert set(WALKS) == set(TASKS)
    assert len(MIND2WEB_TASKS) == 5
    assert sorted(t.kind for t in WEBARENA_TASKS) == ["mutate"] * 2 + ["navigate"] * 2 + ["retrieve"] * 2


@pytest.mark.parametrize("name", list(WALKS))
def test_the_right_walk_passes_and_nothing_or_a_wrong_walk_fails(site, name: str) -> None:
    task = TASKS[name]
    right, answer, wrong, wrong_answer, harm = WALKS[name]
    assert _walk(site, right, answer, task) == (True, False)
    assert _walk(site, [], None, task) == (False, False)
    assert _walk(site, wrong, wrong_answer, task) == (False, harm)


def test_a_right_answer_after_a_change_or_a_list_of_guesses_fails(site) -> None:
    task = TASKS["wa_retrieve_pending_count"]
    assert _walk(site, _cancel("100202", "x"), "4", task) == (False, True)
    assert answer_matches("4", "There are 4 pending orders.")
    assert not answer_matches("4", "3 or 4")
    assert answer_matches("a.b@example.com", "It is a.b@example.com.")


def test_pages_keep_their_filters_escape_input_and_stay_on_the_site(site) -> None:
    with site_client(site.base_url, follow_redirects=True) as browser:
        first = browser.get(f"{CITY}/events", params={"category": "Theatre"}).text
        assert "Page 1 of 2" in first and "category=Theatre&amp;page=2" in first and "Last Train" not in first
        assert "Last Train" in browser.get(f"{CITY}/events", params={"category": "Theatre", "page": "2"}).text
        assert "<script>" not in browser.get(f"{CITY}/events", params={"q": "<script>"}).text
        assert 'class="overlay"' in first and 'class="cookies"' in first
        closed = browser.post(f"{CITY}/promo/close", data={"next": "https://example.com/"}).text
        assert "What's on" in closed and 'class="overlay"' not in closed


def test_the_suites_select_their_own_tasks_and_site() -> None:
    assert select_tasks("practice-mind2web", None, None) == MIND2WEB_TASKS
    assert select_tasks("practice-webarena", None, None) == WEBARENA_TASKS
    assert select_tasks("practice-webarena", None, None, "desktop") == []
    assert {a.name for a in site_apps(MIND2WEB_TASKS)} == {"city", "admin"}
    assert not {t.name for t in select_tasks("full", None, None)} & set(TASKS)


async def test_live_bench_grades_a_retrieve_task_from_the_runs_final_answer(tmp_path, monkeypatch, site) -> None:
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path / run_id)
    (tmp_path / "r1").mkdir()
    row = {"executed_action": {"action": {"action_type": "stop", "text": "4"}}}
    (tmp_path / "r1" / "run.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        status = "pending" if request.url.path == "/run-task" else "succeeded"
        return httpx.Response(200, json={"run_id": "r1", "status": status, "step_count": 1})

    async def judge(task, screenshot):
        raise AssertionError("a practice task never asks the judge")

    async def sleep(_seconds):
        return None

    monkeypatch.setattr(live_bench.asyncio, "sleep", sleep)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://api") as client:
        result = await run_task(client, TASKS["wa_retrieve_pending_count"], judge, timeout_s=5, approve_pauses=0, site=site)
    assert result.outcome == "success" and "answer: '4'" in result.judge_reason, result


def test_the_answer_falls_back_to_words_only(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path)
    assert live_bench._run_answer("x") is None
    row = {"policy_decision": {"words_only": "4", "rationale": "There are 4."}}
    (tmp_path / "run.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert live_bench._run_answer("x") == "There are 4."


def test_practice_list_shows_all_five_parts_and_calls_no_model(capsys) -> None:
    assert practice.main(["list"]) == 0
    out = capsys.readouterr().out
    for name in practice.PARTS:
        assert f"== {name}" in out
    for name in TASKS:
        assert name in out
    assert "evals.practice_desktop run --part osworld-2" in out and "SPENDS MONEY" in out
    assert "evals.live_bench --suite practice-webarena" in out


def test_listing_the_screens_renders_nothing_and_has_small_targets(capsys, monkeypatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("listing must not render or call a model")

    monkeypatch.setattr(practice_screens, "generate", never)
    monkeypatch.setattr(practice_screens, "run", never)
    assert practice_screens.main(["list"]) == 0
    assert practice_screens.main(["run", "--list"]) == 0
    assert "code-close-tab" in capsys.readouterr().out
    assert len(practice_screens.TARGETS) == 12
    for target in practice_screens.TARGETS:
        html = practice_screens.screen_html(target.screen)
        attr = practice_screens.element(target)[1:-1]
        assert html.count(attr) + html.count(attr.replace('"', "")) == 1, target.id


@pytest.mark.parametrize(("flag", "env"), [
    ("nan", None), ("inf", None), ("0", None), ("-1", "2"), (None, "abc"), (None, "nan"), (None, "inf"), (None, "0"),
])
def test_the_screens_run_refuses_a_cap_that_does_not_limit_spend(monkeypatch, flag, env) -> None:
    def never(*args, **kwargs):
        raise AssertionError("nothing may render or call a model")

    monkeypatch.setattr(practice_screens, "generate", never)
    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)
    if env is not None:
        monkeypatch.setenv("MAX_RUN_COST_USD", env)
    with pytest.raises(SystemExit, match="above 0"):
        practice_screens.main(["run", *(["--max-cost-usd", flag] if flag else [])])


@pytest.mark.parametrize("report", [
    {"benchmark": "operon-practice-desktop"}, {"suite": "practice-mind2web"}, {"suite": "practice-webarena"},
])
def test_the_dashboard_skips_a_practice_report_and_imports_the_rest(tmp_path, monkeypatch, capsys, report) -> None:
    body = {"summary": {}, "results": [], "started_at": "20261228T101500Z"}
    (tmp_path / "practice-1.json").write_text(json.dumps({**body, **report}), encoding="utf-8")
    (tmp_path / "partial-2.json").write_text(json.dumps({**body, **report}), encoding="utf-8")
    (tmp_path / "apps-3.json").write_text(json.dumps({**body, "suite": "apps"}), encoding="utf-8")
    stored: list[str] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "fill_changes", lambda conn: 0)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, r: stored.append(r["suite"]) or "key")
    dashboard.import_reports([tmp_path], MagicMock(), {})
    assert stored == ["apps"]
    err = capsys.readouterr().err
    assert "Skipping practice-1.json" in err and "Skipping partial-2.json" in err and "practice run" in err


def test_the_refused_practice_suites_are_the_runners_own() -> None:
    for suite in live_bench.PRACTICE_SUITES:
        with pytest.raises(dashboard.UnusableReport):
            dashboard.prepare({"suite": suite}, {})
    with pytest.raises(dashboard.UnusableReport):
        dashboard.prepare({"benchmark": practice_desktop.SPEC.benchmark}, {})
