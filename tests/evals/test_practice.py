"""Offline checks for the web parts of the practice set (KAN-577): each task walked over HTTP and graded by code."""

from __future__ import annotations

import errno
import io
import json
import os
import re
import shlex
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from PIL import Image

from evals import (
    dashboard,
    grounding,
    live_bench,
    practice,
    practice_desktop,
    practice_screens,
)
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
from operon.core import run_logging
from operon.models.common import RunStatus
from operon.store.run_store import FileBackedRunStore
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


def _words_row(words: str | None, rationale: str) -> dict:
    """A words-only step as run.jsonl holds it: the backend's wait, with the reply in ``words_only``."""
    return {"policy_decision": {"words_only": words, "rationale": rationale},
            "executed_action": {"action": {"action_type": "wait", "wait_ms": 500}}}


@pytest.mark.parametrize(
    ("words", "rationale", "answer"),
    [
        ("There are 4.", "Invalid model reply: the reply has no tool call", "There are 4."),  # model adapter
        ("There are 4.", "There are 4.", "There are 4."),  # Claude, Gemini, OpenAI
        ("4\u2028pending", "4\u2028pending", "4\u2028pending"),
        ("", "Invalid model reply: the reply has no tool call", None),
        (None, "Invalid model reply: unknown tool", None),
    ],
)
def test_the_answer_falls_back_to_words_only(tmp_path, monkeypatch, words, rationale, answer) -> None:
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path)
    assert live_bench._run_answer("x") is None
    row = json.dumps(_words_row(words, rationale), ensure_ascii=False)
    (tmp_path / "run.jsonl").write_text(row + "\n", encoding="utf-8")
    assert live_bench._run_answer("x") == answer


def _stop_row(rationale: str, text: str | None = None) -> dict:
    """A STOP step as run.jsonl holds it."""
    return {"policy_decision": {"words_only": None, "rationale": rationale},
            "executed_action": {"action": {"action_type": "stop", "text": text}}}


@pytest.mark.parametrize(
    ("rows", "answer"),
    [
        ([_stop_row("I counted them.", "4")], "4"),  # done with an answer
        ([_stop_row("There are 4.")], "There are 4."),  # completion words, no text
        ([_stop_row("")], None),  # done that said nothing
        ([_stop_row("Model gave up: I only saw 4 of them")], None),  # fail, give_up, a give-up in words
        ([_stop_row("\n Model gave up: no reason given")], None),
        ([_stop_row("", "Model gave up: stuck on 4")], None),
        ([_stop_row("Done.", "4"), _stop_row("Model gave up: not sure")], None),
    ],
)
def test_a_practice_answer_is_never_a_give_up_line(tmp_path, monkeypatch, rows, answer) -> None:
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path)
    (tmp_path / "run.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert live_bench._run_answer("x") == answer


_SENT_BACK = {"status": "uncertain", "stop_condition_met": False}


@pytest.mark.parametrize(
    ("rows", "answer"),
    [
        ([_stop_row("Done.", "3") | {"verification_result": _SENT_BACK}, _words_row(None, "waiting")], None),
        ([_stop_row("Done.", "3") | {"verification_result": _SENT_BACK}, _stop_row("Done.", "4")], "4"),
        ([_stop_row("Done.", "4") | {"verification_result": {"status": "success", "stop_condition_met": True}}], "4"),
    ],
    ids=["sent back", "then accepted", "accepted"],
)
def test_a_practice_answer_was_not_sent_back(tmp_path, monkeypatch, rows, answer) -> None:
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path)
    (tmp_path / "run.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert live_bench._run_answer("x") == answer


async def test_the_words_only_answer_survives_the_run_end_row(tmp_path, monkeypatch) -> None:
    store = FileBackedRunStore(tmp_path)
    run_id = store.create_run("How many are pending?").run_id
    log = tmp_path / run_id / "run.jsonl"
    row = _words_row("There are 4.", "Invalid model reply: the reply has no tool call")
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    await store.set_status(run_id, RunStatus.SUCCEEDED)
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[-1])["record_type"] == "run_end"
    monkeypatch.setattr(live_bench, "_run_dir", lambda _: tmp_path / run_id)
    assert live_bench._run_answer(run_id) == "There are 4."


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


def test_the_printed_desktop_commands_parse_and_name_a_cap_and_a_checkout() -> None:
    commands = [part.paid for part in practice.parts() if "practice_desktop run" in part.paid]
    assert len(commands) == 2
    for command in commands:
        args = practice_desktop.build_parser().parse_args(shlex.split(command)[3:])
        assert args.max_cost_usd == 1 and args.osworld_repo and "<" not in command


@pytest.mark.parametrize(("path", "fields"), [
    ("save", {"id": "riverton-swing"}), ("book", {"id": "pottery-intro"}), ("contact", {"venue": "stone-barn"}),
    ("newsletter", {"email": "a@example.com"}),
])
def test_the_cookie_bar_after_a_form_post_leads_to_a_page_that_exists(site, path: str, fields: dict) -> None:
    site.reset()
    with site_client(site.base_url, follow_redirects=True) as browser:
        shown = browser.post(f"{CITY}/{path}", data=fields).text
        bar = shown[shown.index('class="cookies"'):]
        back = re.search(r'name="next" value="([^"]*)"', bar).group(1)
        response = browser.post(f"{CITY}/consent", data={"choice": "necessary", "next": back})
        assert response.status_code == 200, back


class _Killed(BaseException):
    pass


async def test_a_killed_screens_run_keeps_its_spend_and_its_model_calls(tmp_path, monkeypatch) -> None:
    def generate(folder):
        (folder / "code.png").write_bytes(b"png")
        return [{"id": t.id, "instruction": t.instruction, "image": "code.png", "bbox": [0, 0, 1, 1],
                 "data_type": t.data_type, "screen": t.screen} for t in practice_screens.TARGETS]

    seen: list[dict] = []
    scopes: list = []

    async def run_sample(sample, image, make_backend, work_dir):
        [path] = (tmp_path / "out").glob("practice-screens-*.json")
        seen.append(json.loads(path.read_text(encoding="utf-8")))
        scopes.append(run_logging._run_dir.get())
        if len(seen) == 3:
            raise _Killed
        return grounding.SampleResult(
            id=sample.id, set=sample.set, data_type=sample.data_type, source=sample.source,
            instruction=sample.instruction, outcome="hit", x=0, y=0, bbox=[0, 0, 1, 1], distance_px=0.0,
            image_width=1, image_height=1, seconds=0.0, cost_usd=0.1, input_tokens=1, output_tokens=1,
            cache_read_tokens=None, cache_write_tokens=None, detail="")

    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)
    monkeypatch.setattr(practice_screens, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(practice_screens, "generate", generate)
    monkeypatch.setattr(grounding, "run_sample", run_sample)
    args = practice_screens.build_parser().parse_args(["run", "--out-dir", str(tmp_path / "out"), "--concurrency", "1"])
    with pytest.raises(_Killed):
        await practice_screens.run(args, make_backend=SimpleNamespace())
    [path] = (tmp_path / "out").glob("practice-screens-*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert seen[0]["samples"] == [] and report["complete"] is False
    assert len(report["samples"]) == 2 and report["summary"]["cost_usd"] == pytest.approx(0.2)
    [folder] = (tmp_path / "runs").iterdir()
    assert scopes == [folder] * 3  # model_calls.jsonl goes into the log scope's folder


@pytest.mark.parametrize(("flags", "effort"), [([], "low"), (["--effort", "high"], "high")])
async def test_kan_638_the_screens_run_takes_no_effort_from_the_shell(tmp_path, monkeypatch, flags, effort) -> None:
    def generate(folder):
        return [{"id": t.id, "instruction": t.instruction, "image": "code.png", "bbox": [0, 0, 1, 1],
                 "data_type": t.data_type, "screen": t.screen} for t in practice_screens.TARGETS]

    async def run_samples(picked, dataset, make_backend, work_dir, **kwargs):
        return [], None

    asked: list = []
    monkeypatch.setenv("OPERON_BROWSER_THINKING", "minimal")
    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)
    monkeypatch.setattr(practice_screens, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(practice_screens, "generate", generate)
    monkeypatch.setattr(grounding, "run_samples", run_samples)
    monkeypatch.setattr(grounding, "BackendFactory", lambda model, level: asked.append(level))
    args = practice_screens.build_parser().parse_args(["run", "--out-dir", str(tmp_path / "out"), *flags])

    await practice_screens.run(args)

    [path] = (tmp_path / "out").glob("practice-screens-*.json")
    assert asked == [effort] and json.loads(path.read_text(encoding="utf-8"))["effort"] == effort
    assert os.environ["OPERON_BROWSER_THINKING"] == "low"  # what anything else in this process reads


def test_kan_513_the_screens_run_refuses_a_model_with_no_price(tmp_path, monkeypatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("nothing may render or call a model")

    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)
    monkeypatch.setattr(practice_screens, "generate", never)
    monkeypatch.setattr(practice_screens, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(grounding, "run_samples", never)
    with pytest.raises(SystemExit, match=r"'no-such-model'.*Nothing ran\.$"):
        practice_screens.main(["run", "--model", "no-such-model", "--out-dir", str(tmp_path / "out")])
    assert list(tmp_path.iterdir()) == []


def test_the_screens_and_desktop_help_say_the_cap_can_be_passed(capsys) -> None:
    for main, sentence in ((practice_screens.main, "calls in flight can go over it"),
                           (practice_desktop.main, "A task is not stopped midway")):
        with pytest.raises(SystemExit):
            main(["run", "--help"])
        assert sentence in " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("when", ['"complete": false', '"complete": true'])
async def test_kan_685_a_screens_report_that_cannot_be_saved_prints_the_table_once(
        tmp_path, monkeypatch, capsys, when: str) -> None:
    def generate(folder):
        (folder / "code.png").write_bytes(b"png")
        return [{"id": t.id, "instruction": t.instruction, "image": "code.png", "bbox": [0, 0, 1, 1],
                 "data_type": t.data_type, "screen": t.screen} for t in practice_screens.TARGETS]

    async def run_sample(sample, image, make_backend, work_dir):
        return grounding.SampleResult(
            id=sample.id, set=sample.set, data_type=sample.data_type, source=sample.source,
            instruction=sample.instruction, outcome="hit", x=0, y=0, bbox=[0, 0, 1, 1], distance_px=0.0,
            image_width=1, image_height=1, seconds=0.0, cost_usd=0.1, input_tokens=1, output_tokens=1,
            cache_read_tokens=None, cache_write_tokens=None, detail="")

    real = Path.write_text

    def full_disk(self, text, *args, **kwargs):
        if self.name.endswith(".tmp") and when in text and '"samples": [\n' in text:
            real(self, text[: len(text) // 2], *args, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, text, *args, **kwargs)

    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)
    monkeypatch.setattr(practice_screens, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(practice_screens, "generate", generate)
    monkeypatch.setattr(grounding, "run_sample", run_sample)
    monkeypatch.setattr(Path, "write_text", full_disk)
    args = practice_screens.build_parser().parse_args(["run", "--out-dir", str(tmp_path / "out"), "--concurrency", "4"])
    with pytest.raises(OSError, match="No space"):
        await practice_screens.run(args, make_backend=SimpleNamespace())
    out = capsys.readouterr().out
    assert out.count("::error::the report could not be saved") == 1
    title = grounding.format_report(grounding.summarize([])).splitlines()[0]
    assert out.count(title) == 1 and "$0." in out.split("::error::")[1]
    assert not list((tmp_path / "out").glob(".*.tmp"))


async def test_kan_685_a_screenshot_that_cannot_be_written_is_not_called_a_report(
        tmp_path, monkeypatch, capsys) -> None:
    def generate(folder):
        (folder / "code.png").write_bytes(grounding_png())
        return [{"id": t.id, "instruction": t.instruction, "image": "code.png", "bbox": [0, 0, 1, 1],
                 "data_type": t.data_type, "screen": t.screen} for t in practice_screens.TARGETS]

    real = Path.write_bytes

    def full_disk(self, data):
        if self.name == "screen.png":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, data)

    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)
    monkeypatch.setattr(practice_screens, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(practice_screens, "generate", generate)
    monkeypatch.setattr(Path, "write_bytes", full_disk)
    args = practice_screens.build_parser().parse_args(["run", "--out-dir", str(tmp_path / "out"), "--concurrency", "1"])
    with pytest.raises(OSError, match="No space"):
        await practice_screens.run(args, make_backend=SimpleNamespace())
    assert "the report could not be saved" not in capsys.readouterr().out


def grounding_png() -> bytes:
    image = io.BytesIO()
    Image.new("RGB", (4, 4)).save(image, "PNG")
    return image.getvalue()
