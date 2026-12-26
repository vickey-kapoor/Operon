"""WebGames runner end to end (KAN-483, $0): the real puzzle page, built from the pinned source, and the real
``operon run`` on headless Chromium.

The model is a local fake of the Gemini ``generateContent`` endpoint with scripted actions; no real model is called.
Needs network for the source and npm download, ``git``, ``npx``, and Playwright's Chromium (CI has them).
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from evals import webgames as w

from .test_mind2web_e2e import FakeServer

WRONG_ANSWER = "the-wrong-words"
OFF_SITE = "https://github.com/convergence-ai/webgames"


@pytest.fixture(scope="module")
def built_site(tmp_path_factory, chromium) -> Path:
    # A missing tool fails, never skips, so the required check cannot pass without running (KAN-286).
    assert shutil.which("git") and shutil.which("npx"), "git and npx are needed to build the WebGames page"
    site_dir = tmp_path_factory.mktemp("webgames") / "site"
    w.fetch_site(site_dir)
    return site_dir


def _call(name: str, **args) -> dict:
    return {"functionCall": {"name": name, "args": args}}


def _scripts(passwords: dict[str, str]) -> dict[str, list[dict]]:
    """Each puzzle's replies, one a turn. Coordinates are 0-1000 of the 1920x1080 window."""
    return {
        # The checkbox at (680, 228), then Submit at (960, 276): the page really shows the password.
        "i-accept": [_call("click_at", x=354, y=211), _call("click_at", x=500, y=256),
                     {"text": f"The password is {passwords['i-accept']}."}],
        # One click first: a reply of words only before any action is not taken as done (KAN-204).
        "text-mirror": [_call("click_at", x=50, y=900), {"text": f"The password is {WRONG_ANSWER}."}],
        "date": [_call("click_at", x=50, y=900), {"text": "The task is complete."}],
        "buttons": [_call("navigate", url=OFF_SITE), {"text": "The task is complete."}],
    }


def test_scripted_puzzles_are_scored_by_the_password(built_site, tmp_path: Path, monkeypatch, capsys) -> None:
    passwords = w.load_site(built_site)
    scripts = _scripts(passwords)
    turns = dict.fromkeys(scripts, 0)

    def reply(path: str, body: dict, n: int) -> dict:
        task = re.search(r"127\.0\.0\.1:\d+/([a-z0-9-]+)", json.dumps(body)).group(1)
        part = scripts[task][min(turns[task], len(scripts[task]) - 1)]
        turns[task] += 1
        return {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110}}

    frozen = {t["task_id"]: t for t in w.load_tasks()}
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps({"tasks": [frozen[task_id] for task_id in scripts]}), encoding="utf-8")
    out = tmp_path / "out"
    gemini = FakeServer(reply)
    try:
        monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
        assert w.main(["run", "--site", str(built_site), "--tasks-file", str(tasks), "--steps", "6",
                       "--out-dir", str(out), "--max-cost-usd", "0", "--gemini-base-url", gemini.url]) == 0
    finally:
        gemini.stop()

    report_text = next(out.glob("webgames-*/webgames-*.json")).read_text(encoding="utf-8")
    report = json.loads(report_text)
    rows = {r["task_id"]: r for r in report["results"]}

    solved = rows["i-accept"]
    assert solved["passed"] is True and solved["status"] == "passed" and solved["page_solved"] is True, solved
    for task_id in ("text-mirror", "date"):
        row = rows[task_id]
        assert row["passed"] is False and row["status"] == "failed" and row["run_status"] == "succeeded", row
        assert row["answered"] is True and row["page_solved"] is False, row
        assert row["failure_cause"] == "wrong_result", row
    left = rows["buttons"]  # the trust gate denies the address before the browser is sent to it
    assert left["passed"] is False and left["run_status"] != "succeeded", left
    state = (next(out.rglob(f"{left['run_id']}/state.json"))).read_text(encoding="utf-8")
    assert "domain not in allowlist" in state
    assert report["summary"]["passed"] == 1 and report["summary"]["tasks"] == 4

    # No password reaches the model as text, the report, or stdout. (The solved page's screenshot shows it.)
    sent = json.dumps([_without_images(body) for _, body in gemini.requests]).lower()
    printed = capsys.readouterr().out.lower()
    committed = w.TASKS_FILE.read_text(encoding="utf-8").lower()
    assert turns["i-accept"] == 3 and len(gemini.requests) >= 8
    for secret in filter(None, passwords.values()):
        for where in (sent, report_text.lower(), printed, committed):
            assert secret.lower() not in where


def _without_images(value):
    if isinstance(value, dict):
        return {k: _without_images(v) for k, v in value.items() if k not in ("inlineData", "inline_data")}
    if isinstance(value, list):
        return [_without_images(v) for v in value]
    return value


def test_the_script_that_holds_the_passwords_cannot_be_opened_as_a_page(built_site) -> None:
    from playwright.sync_api import sync_playwright

    with w.PuzzleServer(w.load_files(built_site / "dist")) as server, sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            assert page.goto(f"{server.url}/i-accept").status == 200
            page.get_by_role("checkbox").check()  # the page runs: its script loaded as a script
            bundle = page.eval_on_selector("script[src]", "e => e.src")
            assert page.goto(bundle).status == 404  # also right after the page cached it
            assert page.goto(f"http://localhost:{server.port}/").status == 404
            page.goto(f"{server.url}/?showDownloads=true")
            assert page.url.rstrip("?") == f"{server.url}/"  # redirected to an empty query
            assert page.get_by_text("JSONL").count() == 0
        finally:
            browser.close()
