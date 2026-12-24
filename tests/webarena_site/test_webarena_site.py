"""WebArena-Verified end to end (KAN-496, $0): the real site, the real ``operon run`` and the real official checker.

``evals.webarena run`` starts a fresh shop admin container per task, then ``operon run`` on headless Chromium. The model
is a local fake of the Gemini ``generateContent`` endpoint with a fixed script, so no real model is called. The answer
and the network log go to the official checker, installed here with its hash-checked requirements.
Needs Docker, ``uv``, Playwright's Chromium and network for the image and the checker's packages.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from evals import webarena as w
from operon.core.settings import get_settings
from tests.browser_e2e.test_mind2web_e2e import FakeServer

pytestmark = pytest.mark.webarena_site

REQUIREMENTS = Path(__file__).resolve().parents[2] / "evals" / "webarena_checker_requirements.txt"
CUSTOMERS_MENU = "#menu-magento-customer-customer > a"
ALL_CUSTOMERS = "li.item-customer-manage a"
TASK_157 = {"task_id": 157, "task_type": "navigate", "intent_template_id": 255, "start_urls": ["__SHOPPING_ADMIN__"],
            "intent": "View the details of all customers"}
RETRIEVE_TASK_ID = 344  # "How many reviews did our shop receive so far?", one of the frozen 25


@pytest.fixture(scope="module")
def checker_python(tmp_path_factory) -> str:
    # The workflow installs uv; a missing one fails, never skips.
    assert shutil.which("uv") is not None, "uv is needed to build the checker's own environment"
    venv = tmp_path_factory.mktemp("checker") / "venv"
    subprocess.run(["uv", "venv", "--python", "3.12", str(venv)], check=True, capture_output=True)
    python = str(venv / "bin" / "python")
    subprocess.run(["uv", "pip", "install", "--python", python, "--require-hashes", "-r", str(REQUIREMENTS)],
                   check=True, capture_output=True)
    return python


@pytest.fixture(scope="module")
def click_points() -> dict[str, tuple[int, int]]:
    """Where the two menu entries are at Operon's own viewport, as the model's 0 to 1000 coordinates."""
    from playwright.sync_api import sync_playwright

    settings = get_settings()
    width, height = settings.browser_width, settings.browser_height
    site = w.Site()
    assert site.ensure_image()
    assert site.start() is None

    def point(box: dict) -> tuple[int, int]:
        return (round((box["x"] + box["width"] / 2) * 1000 / width),
                round((box["y"] + box["height"] / 2) * 1000 / height))

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": width, "height": height},
                                    extra_http_headers=json.loads(w.EXTRA_HEADERS))
            page.goto(w.ADMIN_URL, timeout=120_000)
            page.wait_for_load_state("load", timeout=120_000)
            menu = page.locator(CUSTOMERS_MENU)
            points = {"menu": point(menu.bounding_box())}
            menu.click()
            item = page.locator(ALL_CUSTOMERS).first
            item.wait_for(state="visible", timeout=30_000)
            page.wait_for_timeout(2000)  # the flyout slides in
            points["all"] = point(item.bounding_box())
            browser.close()
    finally:
        site.remove()
    print(f"click points (0-1000): {points}")
    return points


def call(name: str, **args) -> dict:
    return {"functionCall": {"name": name, "args": args}}


def click(point: tuple[int, int]) -> dict:
    return call("click_at", x=point[0], y=point[1])


def answer(**fields) -> dict:
    return {"text": "```json\n" + json.dumps(fields) + "\n```"}


def run_task(tmp_path: Path, monkeypatch, checker: str, script: list[dict], task_id: int,
             tasks_file: Path | None = None) -> tuple[dict, dict]:
    """One task through ``main()`` with the scripted model; returns the report's row and the official result."""
    def reply(path: str, body: dict, n: int) -> dict:
        part = script[min(n, len(script)) - 1]
        return {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110}}

    private = tmp_path / "private-tmp"
    private.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(private))  # so a network log left behind would be under tmp_path
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    out = tmp_path / "out"
    argv = ["run", "--only", str(task_id), "--steps", "12", "--out-dir", str(out), "--max-cost-usd", "0",
            "--checker-python", checker]
    if tasks_file:
        argv += ["--tasks-file", str(tasks_file)]
    gemini = FakeServer(reply)
    try:
        assert w.main([*argv, "--gemini-base-url", gemini.url]) == 0
    finally:
        gemini.stop()
    report_path = next(out.rglob("webarena-*.json"))
    text = report_path.read_text(encoding="utf-8")
    assert w.DEMO_PASSWORD not in text
    assert not list(tmp_path.rglob("*.har")) and not list(private.glob("webarena-*"))
    report = json.loads(text)
    row = report["results"][0]
    print(json.dumps(row, indent=1))
    result_file = report_path.parent / "eval" / str(task_id) / "eval_result.json"
    assert result_file.is_file(), row
    official = result_file.read_text(encoding="utf-8")
    print(official)
    assert report["graded"] is True and row["status"] == "ran", row
    return row, json.loads(official)


def evaluator_status(official: dict) -> dict[str, str]:
    return {p["evaluator_name"]: p["status"] for p in official["evaluators_results"]}


def task_157_file(tmp_path: Path) -> Path:
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"tasks": [TASK_157]}), encoding="utf-8")
    return path


def test_the_right_page_and_answer_pass(tmp_path: Path, monkeypatch, checker_python, click_points) -> None:
    wait = call("wait_5_seconds")
    script = [wait, click(click_points["menu"]), wait, click(click_points["all"]), wait,
              answer(task_type="NAVIGATE", status="SUCCESS", retrieved_data=None, error_details=None)]
    row, official = run_task(tmp_path, monkeypatch, checker_python, script, 157, task_157_file(tmp_path))
    assert official["status"] == "success" and row["passed"] is True and row["score"] == 1.0, official


def test_the_wrong_page_fails_the_network_check(tmp_path: Path, monkeypatch, checker_python) -> None:
    wait = call("wait_5_seconds")
    script = [wait, call("navigate", url=w.ADMIN_URL + "/sales/order/"), wait,
              answer(task_type="NAVIGATE", status="SUCCESS", retrieved_data=None, error_details=None)]
    row, official = run_task(tmp_path, monkeypatch, checker_python, script, 157, task_157_file(tmp_path))
    assert row["passed"] is False and official["status"] == "failure", official
    assert evaluator_status(official) == {"AgentResponseEvaluator": "success", "NetworkEventEvaluator": "failure"}


def test_a_wrong_retrieved_answer_fails_the_answer_check(tmp_path: Path, monkeypatch, checker_python) -> None:
    script = [call("scroll_document", direction="down"),
              answer(task_type="RETRIEVE", status="SUCCESS", retrieved_data=[987654321], error_details=None)]
    row, official = run_task(tmp_path, monkeypatch, checker_python, script, RETRIEVE_TASK_ID)
    assert row["passed"] is False and official["status"] == "failure", official
    assert evaluator_status(official)["AgentResponseEvaluator"] == "failure"
