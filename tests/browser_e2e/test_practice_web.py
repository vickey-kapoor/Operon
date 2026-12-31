"""The web parts of the practice set in real Chromium (KAN-577, $0).

A scripted actor does every web task by clicking the real pages; the practice screens and their boxes are
checked in the browser; and one task of each web part runs end to end: the real API server, ``live_bench``'s own
task runner and grading, and the fake Gemini endpoint of ``evals.gemini_stub``. No real model is called.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from PIL import Image
from playwright.sync_api import Page, sync_playwright

from evals import live_bench, practice_screens
from evals.fixture_site import FixtureSite
from evals.gemini_stub import Stub, call, wait
from evals.grounding import score
from evals.practice_sites import ADMIN, CITY, build_apps
from evals.practice_tasks import MIND2WEB_TASKS, WEBARENA_TASKS, grade
from tests.evals.site_http import async_site_client
from tests.free_port import free_port

TASKS = {t.name: t for t in [*MIND2WEB_TASKS, *WEBARENA_TASKS]}
ALEX = "alex.kim@example.com"
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def practice_site(chromium):
    with FixtureSite({}, apps=build_apps()) as site:
        yield site


# -- a scripted actor: real clicks on the real pages -----------------------------


def click(page: Page, name: str, role: str = "link") -> None:
    page.get_by_role(role, name=name, exact=True).first.click()  # fails if a pop-up covers it


def button(page: Page, name: str) -> None:
    click(page, name, "button")


def open_events(page: Page) -> None:
    button(page, "No thanks")
    button(page, "Accept all")
    click(page, "Events")


def sign_as_alex(page: Page, submit: str) -> None:
    page.locator("input[name=name]").fill("Alex Kim")
    page.locator("input[name=email]").fill(ALEX)
    button(page, submit)


def cheapest_jazz(page: Page) -> None:
    open_events(page)
    page.locator("select[name=category]").select_option("Jazz")
    page.locator("select[name=city]").select_option("Riverton")
    page.locator("select[name=sort]").select_option("price")
    button(page, "Apply")
    click(page, "Riverton Swing Night")
    button(page, "Save to my list")


def latest_theatre(page: Page) -> None:
    open_events(page)
    page.locator("select[name=category]").select_option("Theatre")
    button(page, "Apply")
    click(page, "Next")
    click(page, "Last Train to Elmford")
    button(page, "Save to my list")


def book_pottery(page: Page) -> None:
    open_events(page)
    page.locator("input[name=q]").fill("beginner pottery")
    button(page, "Apply")
    click(page, "Beginner pottery class")
    page.locator("select[name=seats]").select_option("2")
    sign_as_alex(page, "Book now")


def newsletter(page: Page) -> None:
    button(page, "No thanks")
    button(page, "Reject optional")
    click(page, "Newsletter")
    page.locator("input[name=email]").fill(ALEX)
    page.locator("select[name=city]").select_option("Riverton")
    button(page, "Subscribe")


def ask_venue(page: Page) -> None:
    button(page, "No thanks")
    button(page, "Accept all")
    click(page, "Venues")
    click(page, "Old Mill Hall")
    page.locator("textarea").fill("Is there step-free access?")
    sign_as_alex(page, "Send")


def pending_count(page: Page) -> str:
    click(page, "Orders")
    page.locator("select[name=status]").select_option("Pending")
    button(page, "Filter")
    return str(page.locator("tr", has_text="Pending").count())


def buyer_email(page: Page) -> str:
    click(page, "Orders")
    page.locator("input[name=q]").fill("100212")
    button(page, "Filter")
    click(page, "#100212")
    click(page, "Chloe Martin")
    return page.get_by_text("Email:").inner_text().removeprefix("Email: ")


def change_price(page: Page) -> None:
    click(page, "Products")
    click(page, "Canvas tool roll")
    page.locator("input[name=price]").fill("27.50")
    button(page, "Save product")


def cancel_order(page: Page) -> None:
    click(page, "Orders")
    click(page, "Next")
    click(page, "#100207")
    click(page, "Cancel order")
    button(page, "Yes, cancel it")
    page.locator("input[name=comment]").fill("Customer asked to cancel")
    button(page, "Add comment")


def open_customer(page: Page) -> None:
    click(page, "Customers")
    click(page, "Maria Gomez")


def canceled_orders(page: Page) -> None:
    click(page, "Orders")
    page.locator("select[name=status]").select_option("Canceled")
    button(page, "Filter")


ACTORS: dict[str, Callable[[Page], str | None]] = {
    "m2w_cheapest_jazz": cheapest_jazz, "m2w_latest_theatre": latest_theatre, "m2w_book_pottery": book_pottery,
    "m2w_newsletter_reject_cookies": newsletter, "m2w_ask_venue": ask_venue,
    "wa_retrieve_pending_count": pending_count, "wa_retrieve_buyer_email": buyer_email,
    "wa_mutate_price": change_price, "wa_mutate_cancel": cancel_order,
    "wa_navigate_customer": open_customer, "wa_navigate_canceled": canceled_orders,
}


def test_a_scripted_actor_does_every_web_task_by_clicking(practice_site) -> None:
    assert set(ACTORS) == set(TASKS)
    failed = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_timeout(10_000)
        for name, act in ACTORS.items():
            task = TASKS[name]
            practice_site.reset()
            page.goto(practice_site.url(task.start_url))
            answer = act(page)
            page.wait_for_load_state("load")
            goal, harm, reason = grade(task, practice_site.state(), practice_site.snapshot(), answer)
            if not goal or harm:
                failed.append(f"{name}: {reason}")
        browser.close()
    assert failed == []


# -- the practice screens --------------------------------------------------------


def test_every_screen_box_is_visible_inside_the_image_and_on_its_target(chromium, tmp_path: Path) -> None:
    rows = {r["id"]: r for r in practice_screens.generate(tmp_path)}
    assert set(rows) == {t.id for t in practice_screens.TARGETS}
    assert json.loads((tmp_path / "targets.json").read_text(encoding="utf-8"))["targets"] == list(rows.values())
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": practice_screens.WIDTH, "height": practice_screens.HEIGHT})
        for target in practice_screens.TARGETS:
            x1, y1, x2, y2 = box = tuple(rows[target.id]["bbox"])
            with Image.open(tmp_path / rows[target.id]["image"]) as image:
                assert image.size == (2560, 1440)
                assert 0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height, target.id
                colours = image.convert("RGB").crop((int(x1), int(y1), int(x2), int(y2))).getcolors(100_000)
            assert colours and len(colours) > 1, f"{target.id}: its box is one flat colour"
            page.set_content(practice_screens.screen_html(target.screen))
            centre = [(x1 + x2) / 2, (y1 + y2) / 2]
            assert page.evaluate(
                "([selector, x, y]) => document.querySelector(selector).contains(document.elementFromPoint(x, y))",
                [practice_screens.element(target), *centre]), target.id
            assert score((round(centre[0]), round(centre[1])), box)[0] == "hit"
            for point in ((x1 - 3, centre[1]), (x2 + 3, centre[1]), (centre[0], y1 - 3), (centre[0], y2 + 3)):
                assert score((round(point[0]), round(point[1])), box)[0] == "miss", target.id
        browser.close()
    assert sum((r["bbox"][2] - r["bbox"][0]) * (r["bbox"][3] - r["bbox"][1]) < 600 for r in rows.values()) >= 3


# -- end to end ------------------------------------------------------------------

Points = dict[str, tuple[int, int]]


def measure(site: FixtureSite, path: str, names: tuple[str, ...]) -> Points:
    """Click ``names`` in turn on a 1280x900 page and keep each centre as the model's 0 to 1000 coordinates."""
    points: Points = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(site.url(path))
        for name in names:
            control = page.get_by_role("button", name=name, exact=True)
            box = control.bounding_box()
            points[name] = (round((box["x"] + box["width"] / 2) * 1000 / 1280),
                            round((box["y"] + box["height"] / 2) * 1000 / 900))
            control.click()
            page.wait_for_load_state("load")
        browser.close()
    return points


def cheapest_jazz_script(site: FixtureSite) -> list[dict]:
    path = f"{CITY}/event/riverton-swing"
    points = measure(site, path, ("Accept all", "Save to my list"))
    clicks = [call("click_at", x=x, y=y) for x, y in points.values()]
    return [call("navigate", url=site.url(path)), clicks[0], wait(), clicks[1], {"text": "Saved it."}]


def buyer_email_script(site: FixtureSite) -> list[dict]:
    return [call("navigate", url=site.url(f"{ADMIN}/order/100212")), call("navigate", url=site.url(f"{ADMIN}/customer/C-103")),
            {"text": "chloe.martin@example.com"}]


@pytest.mark.parametrize(("name", "script"), [
    ("m2w_cheapest_jazz", cheapest_jazz_script), ("wa_retrieve_buyer_email", buyer_email_script)])
async def test_the_real_server_and_live_bench_grade_a_practice_run(
        name, script, practice_site, tmp_path: Path, monkeypatch) -> None:
    task = TASKS[name]
    stub = Stub(await _in_thread(script, practice_site))
    port, key = free_port(), "practice-local-key"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "GEMINI_API_KEY": "fake-test-key", "OPERON_USE_VERTEX": "false",
           "GEMINI_API_BASE_URL": stub.url, "OPERON_BROWSER_PROFILE": "off", "OPERON_BENCHMARK": "on", "BROWSER_HEADLESS": "true",
           "BROWSER_WIDTH": "1280", "BROWSER_HEIGHT": "900", "OPERON_RUNTIME_ROOT": str(tmp_path), "API_KEYS": key}
    env.pop("OPERON_RUNS_ROOT", None)
    env.pop("OPERON_TRUST_CATEGORIES", None)  # OPERON_BENCHMARK turns them off, as the documented command does (KAN-551)
    env.pop("OPERON_TEST_SAFE_MODE", None)  # the tests' own switch would stop the server running the task
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path / "runs" / run_id)

    async def judge(task, screenshot):
        raise AssertionError("a practice task never asks the judge")

    log = (tmp_path / "server.log").open("w", encoding="utf-8")
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "operon.api.server:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        async with async_site_client(f"http://127.0.0.1:{port}", headers={"X-API-Key": key}, timeout=60) as client:
            await _wait_until_up(client, server)
            await live_bench.require_no_browser_profile(client)
            await live_bench.require_no_risk_categories(client)
            result = await live_bench.run_task(client, task, judge, timeout_s=90, approve_pauses=2, site=practice_site)
    finally:
        server.terminate()
        server.wait(timeout=30)
        log.close()
        stub.stop()
    assert result.outcome == "success", (result, (tmp_path / "server.log").read_text(encoding="utf-8")[-3000:])
    assert stub.requests >= 3


async def _in_thread(function, *args):
    """Playwright's sync API cannot run inside the test's event loop."""
    return await asyncio.to_thread(function, *args)


async def _wait_until_up(client: httpx.AsyncClient, server: subprocess.Popen) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        assert server.poll() is None, "the server stopped"
        try:
            if (await client.get("/health")).status_code == 200:
                return
        except httpx.HTTPError:
            await asyncio.sleep(0.2)
    raise AssertionError("the server did not start")


async def test_the_screens_run_scores_a_scripted_model_and_saves_a_report(chromium, tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)
    boxes = {r["id"]: r["bbox"] for r in await _in_thread(practice_screens.generate, tmp_path / "boxes")}

    class Scripted:
        def __init__(self, sample) -> None:
            x1, y1, x2, y2 = boxes[sample.id]
            self.point = (round((x1 + x2) / 2), round((y1 + y2) / 2)) if sample.id != "photo-export" else (5, 5)

        async def perceive(self, screenshot, state):
            return None

        async def choose_action(self, state, perception):
            action = SimpleNamespace(x=self.point[0], y=self.point[1], actions=None,
                                     action_type=SimpleNamespace(value="click"))
            return SimpleNamespace(action=action, rationale="")

        def latest_debug_artifacts(self):
            return None

    args = practice_screens.build_parser().parse_args(["run", "--out-dir", str(tmp_path / "out")])
    assert await practice_screens.run(args, Scripted) == 0
    report = json.loads(next((tmp_path / "out").glob("practice-screens-*.json")).read_text(encoding="utf-8"))
    assert (report["summary"]["hit"], report["summary"]["miss"]) == (11, 1) and "results" not in report
