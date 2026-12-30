"""KAN-640: comparing two runs on the Run room page, in a real Chromium against the real API and a
scripted model ($0): Compare, pick, click a step, download, the keyboard alone, and a phone."""

from __future__ import annotations

import asyncio
import functools
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from operon.agent.backends.routed import RoutedBackend
from operon.api.runtime import services
from operon.core.runtime import current_runtime

from .harness import call, say
from .run_room_server import KEY, open_options, serve_run_room
from .site import grid_point

INTENT = "Click the button labelled B"
ANSWER = "The task is complete."


def _run(page, url: str, intent: str) -> str:
    """One task from Home to its end; its id."""
    from playwright.sync_api import expect

    page.goto(f"{url}/app#key={KEY}")
    page.fill("#task-input", intent)
    open_options(page)
    page.select_option("#mode-select", "auto")
    page.get_by_role("button", name="Start", exact=True).click()
    page.wait_for_url("**/app/runs/*")
    expect(page.locator("#status-pill")).to_have_text("Finished", timeout=60_000)
    return page.url.rsplit("/", 1)[1]


def _one_row(page) -> None:
    """The end buttons of the task page share one line."""
    boxes = [button.bounding_box() for button in page.locator("#finish button:visible").all()]
    assert len(boxes) == 4 and len({round(box["y"]) for box in boxes}) == 1, boxes


def _level(page, selector: str) -> None:
    """The same part of both columns starts at the same height."""
    tops = [box.bounding_box()["y"] for box in page.locator(f".cmp-run {selector}").all()]
    assert len(tops) == 2 and abs(tops[0] - tops[1]) < 1, (selector, tops)


@pytest.mark.parametrize(("width", "height"), [(1366, 768), (1440, 900)])
def test_two_runs_are_compared_picked_and_downloaded_with_the_keyboard(
    tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch, width: int, height: int
) -> None:
    from playwright.sync_api import expect, sync_playwright

    button = grid_point("btn_bravo")
    go = call("navigate", url=site.url("/t/buttons"))
    script = [
        go, call("click_at", **button), say(ANSWER),           # another task
        go, call("click_at", **button), say(ANSWER),           # the first run
        go, say(ANSWER),                                       # the second run
    ]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(viewport={"width": width, "height": height}, accept_downloads=True)
            page = context.new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))

            other = _run(page, url, "Press the B button once")
            first = _run(page, url, INTENT)
            second = _run(page, url, INTENT)

            _one_row(page)
            # Compare, by keyboard: the newest other run of the same task is already picked.
            page.locator("#compare-btn").press("Enter")
            page.wait_for_url(f"**/app/runs/{second}/compare/{first}")
            columns = page.locator(".cmp-run")
            expect(columns).to_have_count(2)
            expect(columns.nth(0).locator("h2")).to_have_text("First run")
            expect(columns.nth(1).locator("h2")).to_have_text("Second run")
            expect(columns.nth(0).locator("#cmp-pick")).to_have_count(1)  # over the run the person did not come from
            expect(page.locator("#cmp-title")).to_have_text(INTENT)
            expect(page.locator("#cmp-sum")).to_contain_text("The second run took 1 step fewer")
            expect(page.locator("#cmp-sum")).to_contain_text("One run each can be luck.")
            expect(page.locator(".cmp-split")).to_have_count(2)
            for part in (".cmp-head", ".cmp-outcome", ".cmp-numbers", ".cmp-shot"):
                _level(page, part)
            expect(page.locator(".cmp-picture img")).to_have_count(2, timeout=15_000)
            assert page.evaluate("[...document.querySelectorAll('.cmp-picture img')].every(i => i.naturalWidth > 0)")
            assert page.locator("#main").evaluate("e => e.scrollWidth <= e.clientWidth")

            # A step's screen, by keyboard; the keyboard stays on the step.
            step = page.locator("#cmp-first-0")
            step.press("Space")
            expect(step).to_have_attribute("aria-pressed", "true")
            expect(step).to_be_focused()
            expect(columns.nth(0).locator("figcaption")).to_contain_text("step 1")

            # Another pick: the two-task words, and the keyboard is still on the picker.
            page.locator("#cmp-pick").focus()
            page.select_option("#cmp-pick", other)
            expect(page.locator("#cmp-sum")).to_contain_text("These are two different tasks.")
            expect(page.locator("#cmp-pick")).to_be_focused()
            expect(page.locator("#cmp-title")).to_be_hidden()
            expect(page.locator(".cmp-split")).to_have_count(0)
            page.select_option("#cmp-pick", first)
            expect(page.locator("#cmp-title")).to_have_text(INTENT)

            # The download, by keyboard.
            with page.expect_download() as saved:
                page.locator("#cmp-download").press("Enter")
            with zipfile.ZipFile(saved.value.path()) as bundle:
                assert bundle.namelist() == ["comparison.txt", "first-run.zip", "second-run.zip"]
            expect(page.locator("#cmp-download")).to_be_focused()

            # A reload keeps the pair; a phone has one column and no sideways scroll.
            page.reload()
            expect(columns).to_have_count(2)
            page.set_viewport_size({"width": 360, "height": 740})
            assert page.evaluate("[document.documentElement, document.getElementById('main')]"
                                 ".every(e => e.scrollWidth <= e.clientWidth)")
            assert columns.nth(1).bounding_box()["y"] > columns.nth(0).bounding_box()["y"] + 200
            for control in ("#cmp-back", "#cmp-download", "#cmp-pick", "#cmp-first-0"):
                assert page.locator(control).bounding_box()["height"] >= 44, control

            # Back to the task the person came from.
            page.locator("#cmp-back").press("Enter")
            page.wait_for_url(f"**/app/runs/{second}")
            expect(page.locator("#ended-answer")).to_have_text(ANSWER)
            assert problems == []
        finally:
            browser.close()


def test_a_run_again_with_a_change_opens_the_comparison_when_it_ends(
    tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    go = call("navigate", url=site.url("/t/buttons"))
    click = call("click_at", **grid_point("btn_bravo"))
    script = [go, click, say(ANSWER), go, say(ANSWER)]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            monkeypatch.setenv("OPERON_CHANGE_NOTE", "on")
            first = _run(page, url, INTENT)
            monkeypatch.setenv("OPERON_CHANGE_NOTE", "off")  # turned off in the settings since that run

            page.locator("#compare-btn").click()
            page.wait_for_url(f"**/app/runs/{first}/compare")
            expect(page.locator("#cmp-again")).to_be_visible()
            page.locator("#cmp-again").press("Enter")
            box = page.locator("#redo-box")
            expect(box).to_be_visible()
            start = page.locator("#redo-start")
            expect(page.locator("#redo-tools-words")).to_have_text("Same as the first run")
            expect(start).to_be_disabled()
            expect(page.locator("#redo-warn")).to_contain_text("Operon can book, buy or send without asking you.")
            said = page.locator("#redo-notes")
            expect(said).to_contain_text("Used in the first run, but off in Operon's settings now: ")
            assert said.evaluate("e => e.className") == "redo-soft"  # quiet, as the other notes

            # Only tools that can work for this task, and one switched by keyboard.
            page.locator("#redo-tools-btn").press("Enter")
            expect(page.locator("#redo-tool-focus_guard")).to_have_count(0)
            row = page.locator("#redo-tools-rows label[data-id='batch_hint']")
            assert row.evaluate("e => getComputedStyle(e).display") == "grid"  # laid out as on Home
            page.locator("#redo-tool-batch_hint").press("Space")
            expect(page.locator("#redo-tools-words")).to_have_text("1 changed")
            expect(start).to_be_enabled()
            expect(page.locator("#redo-tool-batch_hint")).to_be_focused()

            start.press("Enter")
            page.wait_for_url(f"**/app/runs/{first}/compare/*", timeout=60_000)
            new = page.url.rsplit("/", 1)[1]
            assert new not in (first, "compare")
            expect(page.locator(".cmp-run")).to_have_count(2)
            expect(page.locator(".cmp-run").nth(1)).to_contain_text("Do several steps at once")
            expect(box).to_be_hidden()

            # The new task's own Compare button leads to the same comparison, and Escape closes the box.
            page.goto(f"{url}/app/runs/{new}")
            page.locator("#compare-btn").click()
            page.wait_for_url(f"**/app/runs/{new}/compare/{first}")
            page.locator("#cmp-again").click()
            page.keyboard.press("Escape")
            expect(box).to_be_hidden()
            expect(page.locator("#cmp-again")).to_be_focused()

            page.set_viewport_size({"width": 360, "height": 640})
            page.locator("#cmp-again").click()
            expect(start).to_be_visible()
            assert box.evaluate("e => e.scrollWidth <= e.clientWidth")
            bottom = start.bounding_box()
            assert bottom["y"] + bottom["height"] <= 640
            assert problems == []
        finally:
            browser.close()


def test_a_claude_pick_runs_from_the_box_and_grey_tools_and_files_are_said_before_start(
    tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The production router and Claude backend; a fake transport answers for Anthropic, so no model is called."""
    from playwright.sync_api import expect, sync_playwright

    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "fake-test-key")
    monkeypatch.setenv("OPERON_TOOLS", "read_file,list_dir")
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    asked: list[str] = []

    def claude(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        asked.append(body["model"])
        done = len(asked) > 1  # one click, then done
        content = {"type": "text", "text": ANSWER} if done else {
            "type": "tool_use", "id": "t1", "name": "left_click", "toolset_name": "computer",
            "input": {"coordinate": [20, 20]}}
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
            "content": [content], "stop_reason": "end_turn" if done else "tool_use",
            "usage": {"input_tokens": 1000, "output_tokens": 100},
        })

    monkeypatch.setattr(services, "AnthropicComputerUseHttpClient", functools.partial(
        services.AnthropicComputerUseHttpClient, transport=httpx.MockTransport(claude), max_retries=0))
    given = tmp_path / "sales.csv"
    given.write_text("region,total\nnorth,4711\n", encoding="utf-8")
    tools = ("read_file", "list_dir")

    go = call("navigate", url=site.url("/t/buttons"))
    script = [go, say(ANSWER), go, say(ANSWER)]
    with serve_run_room(tmp_path, monkeypatch, script, tools) as (url, _model), sync_playwright() as p:
        loop = current_runtime().browser_loop
        executor = loop.executor
        router = RoutedBackend(
            loop.perception_service, environment="browser", model_of=loop.run_store.model_of,
            build=lambda model: services.build_chosen_backend("browser", model, executor=executor),
        )
        loop.perception_service = loop.policy_service.delegate = router
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            problems: list[str] = []
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            first = _run(page, url, INTENT)
            page.goto(f"{url}/app/runs/{first}/compare")
            page.locator("#cmp-again").click()
            model, start = page.locator("#redo-model"), page.locator("#redo-start")
            words = page.locator("#redo-tools-words")
            expect(words).to_have_text("Same as the first run")
            gemini = model.input_value()
            page.locator("#redo-tools-btn").click()
            batch = page.locator("#redo-tool-batch_hint")
            batch.check()
            expect(words).to_have_text("1 changed")

            # A GPT pick: what cannot work stays, grey and off, with Home's reason; the switch counts for nothing.
            model.select_option("gpt-6.1-sol")
            expect(page.locator("#redo-tool-about-batch_hint")).to_have_text("Not with a GPT model.")
            expect(batch).to_be_disabled()
            expect(batch).not_to_be_checked()
            expect(page.locator("#redo-tool-about-read_file")).to_have_text("Needs a Gemini model.")
            expect(words).to_have_text("2 changed")  # the two tools the first run had on
            model.select_option(gemini)
            expect(batch).to_be_checked()
            expect(batch).to_be_enabled()
            expect(words).to_have_text("1 changed")

            model.select_option("claude-sonnet-5-5")
            expect(page.locator("#redo-tool-about-read_file")).to_have_text("Needs a Gemini model.")
            expect(start).to_be_enabled()
            start.click()
            page.wait_for_url(f"**/app/runs/{first}/compare/*", timeout=60_000)
            expect(page.locator(".cmp-run").nth(1)).to_contain_text("Claude Sonnet 5.5")
            assert asked == ["claude-sonnet-5-5"] * 2

            # A first run with files: said at the model as soon as a GPT model is picked, and Start stays grey.
            page.goto(f"{url}/app#key={KEY}")
            page.locator("#file-input").set_input_files(str(given))
            with_files = _run(page, url, "Read the sales file")
            page.goto(f"{url}/app/runs/{with_files}/compare")
            page.locator("#cmp-again").click()
            expect(start).to_be_disabled()
            model.select_option("gpt-6.1-sol")
            said = page.locator("#redo-model-why")
            expect(said).to_have_text(
                "GPT-6.1 Sol works from the screen only, and the first run used files. Pick a Gemini model.")
            expect(page.locator("#redo-why")).to_be_hidden()
            expect(start).to_be_disabled()
            model.select_option(gemini)
            expect(said).to_be_hidden()
            assert problems == []
        finally:
            browser.close()


def test_a_first_model_that_is_gone_is_said_at_the_model_and_another_pick_starts(
    tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    go = call("navigate", url=site.url("/t/buttons"))
    with serve_run_room(tmp_path, monkeypatch, [go, say(ANSWER), go, say(ANSWER)]) as (url, _model), \
            sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            problems: list[str] = []
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            first = _run(page, url, INTENT)
            store = current_runtime().browser_loop.run_store

            async def retire_model() -> str:
                record = await store.get_run(first)
                used, record.model = record.model, "gemini-not-a-model"
                await store.save_state(record)
                return used

            with ThreadPoolExecutor(1) as other_thread:  # Playwright holds this thread's event loop
                used = other_thread.submit(asyncio.run, retire_model()).result()

            page.goto(f"{url}/app/runs/{first}/compare")
            page.locator("#cmp-again").click()
            model, start = page.locator("#redo-model"), page.locator("#redo-start")
            said = page.locator("#redo-model-why")
            expect(said).to_contain_text("The first run's model cannot be used.")
            expect(model).to_have_value("gemini-not-a-model")
            expect(start).to_be_disabled()

            model.select_option(used)
            expect(said).to_be_hidden()
            expect(start).to_be_enabled()
            start.click()
            page.wait_for_url(f"**/app/runs/{first}/compare/*", timeout=60_000)
            expect(page.locator(".cmp-run")).to_have_count(2)
            assert problems == []
        finally:
            browser.close()


def test_a_switch_that_takes_the_dollar_limit_away_changes_the_cost_words(
    tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("OPERON_DONE_CHECK", "false")
    monkeypatch.setenv("OPERON_DONE_CHECK_MODEL", "gemini-with-no-price")
    go = call("navigate", url=site.url("/t/buttons"))
    with serve_run_room(tmp_path, monkeypatch, [go, say(ANSWER)]) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            first = _run(page, url, INTENT)
            monkeypatch.setenv("OPERON_DONE_CHECK", "true")  # on in the settings since that run

            page.goto(f"{url}/app/runs/{first}/compare")
            page.locator("#cmp-again").click()
            cost = page.locator("#redo-cost")
            expect(cost).to_contain_text("This one stops at about $1.00.")
            page.locator("#redo-tools-btn").click()
            switch = page.locator("#redo-tool-done_check")
            switch.check()
            expect(cost).to_contain_text("No dollar limit works for this one.")
            switch.uncheck()
            expect(cost).to_contain_text("This one stops at about $1.00.")
        finally:
            browser.close()
