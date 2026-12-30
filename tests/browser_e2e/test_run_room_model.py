"""KAN-625: pick another model for one task by keyboard, on a phone, against the real API ($0).

The scripted client records which model it was asked with; no model call is made.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import httpx
import pytest

from operon.agent.backends.routed import RoutedBackend
from operon.api.runtime import services
from operon.clients.gemini_computer_use import current_model_override
from operon.core.runtime import current_runtime

from .harness import say
from .run_room_server import KEY, open_options, serve_run_room


def _fits(page, where: str) -> None:
    assert page.evaluate("[document.documentElement, document.querySelector('.main')]"
                         ".every(e => e.scrollWidth <= e.clientWidth)"), where


def test_a_model_picked_in_options_runs_the_task_and_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    with serve_run_room(tmp_path, monkeypatch, [say("The task is complete.")]) as (url, client):
        asked: list[str | None] = []
        generate = client.generate_turn

        async def recording(*, contents: list[dict]) -> dict:
            asked.append(current_model_override())
            return await generate(contents=contents)

        monkeypatch.setattr(client, "generate_turn", recording)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_context(viewport={"width": 360, "height": 740}).new_page()
                problems: list[str] = []
                page.on("pageerror", lambda exc: problems.append(str(exc)))
                page.goto(f"{url}/app#key={KEY}")
                page.fill("#task-input", "Read the page title")
                open_options(page)
                select = page.locator("#model-select")
                expect(select).to_be_visible()
                usual = select.input_value()
                select.focus()
                page.keyboard.press("ArrowDown")
                expect(select).not_to_have_value(usual)
                picked = select.input_value()
                name = select.locator("option:checked").inner_text().split(",")[0]
                _fits(page, "options")
                page.locator("#send").press("Enter")
                page.wait_for_url("**/app/runs/*")
                expect(page.locator("#report-btn")).to_be_visible(timeout=30_000)
                page.locator("#report-btn").press("Enter")
                expect(page.locator("#report .report-part", has_text="Model").get_by_text(name, exact=True)
                       ).to_be_visible(timeout=30_000)
                _fits(page, "report")
                assert asked and set(asked) == {picked}
                assert problems == []
            finally:
                browser.close()


def test_a_claude_model_picked_by_keyboard_runs_the_task_and_a_company_without_a_key_is_greyed_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KAN-626: the production router and Claude backend; the fake transport answers for Anthropic."""
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    asked: list[dict] = []

    def claude(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        asked.append(body)
        done = len(asked) > 1  # one click, then done
        content = {"type": "text", "text": "The task is complete."} if done else {
            "type": "tool_use", "id": "t1", "name": "left_click", "toolset_name": "computer",
            "input": {"coordinate": [20, 20]}}
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
            "content": [content], "stop_reason": "end_turn" if done else "tool_use",
            "usage": {"input_tokens": 1000, "output_tokens": 100},
        })

    monkeypatch.setattr(services, "AnthropicComputerUseHttpClient", functools.partial(
        services.AnthropicComputerUseHttpClient, transport=httpx.MockTransport(claude), max_retries=0))

    with serve_run_room(tmp_path, monkeypatch, []) as (url, gemini):
        loop = current_runtime().browser_loop
        executor = loop.executor
        router = RoutedBackend(
            loop.perception_service, environment="browser", model_of=loop.run_store.model_of,
            build=lambda model: services.build_chosen_backend("browser", model, executor=executor),
        )
        loop.perception_service = loop.policy_service.delegate = router
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_context(viewport={"width": 360, "height": 740}).new_page()
                problems: list[str] = []
                page.on("pageerror", lambda exc: problems.append(str(exc)))
                page.goto(f"{url}/app#key={KEY}")
                page.evaluate("localStorage.setItem('operon.settings', JSON.stringify({model: 'gpt-6.1-sol'}))")
                page.reload()
                page.fill("#task-input", "Read the page title")
                open_options(page)
                select = page.locator("#model-select")
                expect(select).to_be_visible()
                note = page.locator("#model-note")  # the saved model has no key, and the box says so
                expect(note).to_have_text("GPT-6.1 Sol has no key saved, so the default is used.")
                _fits(page, "saved model without a key")
                off = "OpenAI (no key saved, see Settings)"
                assert select.locator("optgroup").evaluate_all("groups => groups.map(g => g.label)") == [
                    "Google", "Anthropic", off]
                assert select.locator(f'optgroup[label="{off}"] option').evaluate_all(
                    "options => options.every(o => o.disabled)")
                select.focus()
                for _ in range(20):
                    if select.input_value() == "claude-sonnet-5-5":
                        break
                    page.keyboard.press("ArrowDown")
                expect(select).to_have_value("claude-sonnet-5-5")
                expect(note).to_have_text("Claude Sonnet 5.5 works from the screen only.")  # no longer the saved one
                _fits(page, "options")
                page.locator("#send").press("Enter")
                page.wait_for_url("**/app/runs/*")
                expect(page.locator("#report-btn")).to_be_visible(timeout=30_000)
                page.locator("#report-btn").press("Enter")
                expect(page.locator("#report .report-part", has_text="Model").get_by_text(
                    "Claude Sonnet 5.5", exact=True)).to_be_visible(timeout=30_000)
                _fits(page, "report")
                assert [body["model"] for body in asked] == ["claude-sonnet-5-5"] * 2 and gemini.requests == []
                assert not any("fallbacks" in body for body in asked)
                assert problems == []
            finally:
                browser.close()
