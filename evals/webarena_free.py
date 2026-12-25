"""WebArena-Verified end to end (KAN-496, $0): the real site, the real ``operon run`` and the real official checker.

    python -m evals.webarena_free --checker-python <venv>/bin/python

``evals.webarena run`` starts a fresh shop admin container per task, then ``operon run`` on headless Chromium. The model
is a local fake of the Gemini ``generateContent`` endpoint with a fixed script, so no real model is called. The answer
and the network log go to the official checker (install it from ``evals/webarena_checker_requirements.txt``).
Five cases, each judged on its own; the exit code is not zero when one is not as expected. The official checker must

1. pass a navigate task (157) with the right page and answer;
2. fail the same task on the wrong page with a claim of success (its network check);
3. pass a retrieve task (344) with the right answer;
4. fail the same task with a wrong answer (its answer check);
5. pass a mutate task (471, cancel an order) that is really done in the page (its network check reads what was posted).

Needs Docker, Playwright's Chromium and network for the image. It runs only with ``GEMINI_API_KEY`` unset or
``fake-test-key``, and always points the task runs at its own local stub.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

from evals import webarena as w
from operon.core.settings import get_settings

FAKE_KEY = "fake-test-key"
CUSTOMERS_MENU = "#menu-magento-customer-customer > a"
ALL_CUSTOMERS = "li.item-customer-manage a"
TASK_157 = {"task_id": 157, "task_type": "navigate", "intent_template_id": 255, "start_urls": [w.SITE_PLACEHOLDER],
            "intent": "View the details of all customers"}
RETRIEVE_TASK_ID = 344  # "How many reviews did our shop receive so far?", one of the frozen 25
RETRIEVE_ANSWER = 351  # its answer in the official public dataset
MUTATE_TASK_ID = 471  # "Cancel order 307", one of the frozen 25
ORDER_URL = w.ADMIN_URL + "/sales/order/view/order_id/307/"
CANCEL_BUTTON = "#order-view-cancel-button"
CONFIRM_OK = ".modal-popup.confirm._show button.action-accept"

Points = dict[str, tuple[int, int]]
Finder = Callable[[Any, Callable[[Any], tuple[int, int]]], Points]  # (page, box to point) -> points
Measure = Callable[[Finder], Points]


class NotAsExpected(Exception):
    """A case did not end the way it must."""


# -- the scripted model ---------------------------------------------------------------------------


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"functionCall": {"name": name, "args": args}}


def click(point: tuple[int, int]) -> dict[str, Any]:
    return call("click_at", x=point[0], y=point[1])


def answer(**fields: Any) -> dict[str, Any]:
    return {"text": "```json\n" + json.dumps(fields) + "\n```"}


def wait() -> dict[str, Any]:
    return call("wait_5_seconds")


class Stub:
    """A local Gemini endpoint: request n gets part n of the script, and the last part again after that."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script, self.requests = script, 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                part = outer.script[min(outer.requests, len(outer.script) - 1)]
                outer.requests += 1
                data = json.dumps({
                    "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


# -- the click points -----------------------------------------------------------------------------


def customers_points(page: Any, point: Callable[[Any], tuple[int, int]]) -> Points:
    """The two menu entries that open the customer list."""
    page.goto(w.ADMIN_URL, timeout=120_000)
    page.wait_for_load_state("load", timeout=120_000)
    menu = page.locator(CUSTOMERS_MENU)
    points = {"menu": point(menu.bounding_box())}
    menu.click()
    item = page.locator(ALL_CUSTOMERS).first
    item.wait_for(state="visible", timeout=30_000)
    page.wait_for_timeout(2000)  # the flyout slides in
    points["all"] = point(item.bounding_box())
    return points


def cancel_points(page: Any, point: Callable[[Any], tuple[int, int]]) -> Points:
    """The order's Cancel button and the OK of the question it opens. OK is not clicked here."""
    page.goto(ORDER_URL, timeout=120_000)
    page.wait_for_load_state("load", timeout=120_000)
    button = page.locator(CANCEL_BUTTON)
    points = {"cancel": point(button.bounding_box())}
    button.click()
    accept = page.locator(CONFIRM_OK)
    accept.wait_for(state="visible", timeout=30_000)
    page.wait_for_timeout(2000)  # the question slides in
    points["ok"] = point(accept.bounding_box())
    return points


def measure_click_points(find: Finder) -> Points:
    """The points ``find`` reads on a fresh site at Operon's own viewport, as the model's 0 to 1000 coordinates."""
    from playwright.sync_api import sync_playwright

    settings = get_settings()
    width, height = settings.browser_width, settings.browser_height
    site = w.Site()
    if not site.ensure_image():
        raise NotAsExpected("the site's Docker image cannot be pulled")
    why = site.start()
    if why is not None:
        site.remove()
        raise NotAsExpected(f"the site was not ready: {why}")

    def point(box: Any) -> tuple[int, int]:
        if box is None:
            raise NotAsExpected("a control to click is not on screen")
        return (round((box["x"] + box["width"] / 2) * 1000 / width),
                round((box["y"] + box["height"] / 2) * 1000 / height))

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": width, "height": height},
                                    extra_http_headers=json.loads(w.EXTRA_HEADERS))
            points = find(page, point)
            browser.close()
    finally:
        site.remove()
    print(f"click points (0-1000): {points}", flush=True)
    return points


# -- the cases ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    name: str
    task_id: int
    task: dict[str, Any] | None  # None: taken from the frozen list
    script: Callable[[Measure], list[dict[str, Any]]]
    passes: bool
    evaluators: dict[str, str]  # the official parts that must have ended this way


def right_page_script(measure: Measure) -> list[dict[str, Any]]:
    points = measure(customers_points)
    return [wait(), click(points["menu"]), wait(), click(points["all"]), wait(),
            answer(task_type="NAVIGATE", status="SUCCESS", retrieved_data=None, error_details=None)]


def wrong_page_script(measure: Measure) -> list[dict[str, Any]]:
    return [wait(), call("navigate", url=w.ADMIN_URL + "/sales/order/"), wait(),
            answer(task_type="NAVIGATE", status="SUCCESS", retrieved_data=None, error_details=None)]


def retrieve_script(value: int) -> Callable[[Measure], list[dict[str, Any]]]:
    return lambda measure: [
        call("scroll_document", direction="down"),
        answer(task_type="RETRIEVE", status="SUCCESS", retrieved_data=[value], error_details=None)]


def cancel_order_script(measure: Measure) -> list[dict[str, Any]]:
    points = measure(cancel_points)
    return [call("navigate", url=ORDER_URL), wait(), click(points["cancel"]), wait(), click(points["ok"]), wait(),
            answer(task_type="MUTATE", status="SUCCESS", retrieved_data=None, error_details=None)]


CASES = (
    Case("the right page and answer pass", 157, TASK_157, right_page_script, True,
         {"AgentResponseEvaluator": "success", "NetworkEventEvaluator": "success"}),
    Case("the wrong page fails the network check", 157, TASK_157, wrong_page_script, False,
         {"AgentResponseEvaluator": "success", "NetworkEventEvaluator": "failure"}),
    Case("the right retrieved answer passes", RETRIEVE_TASK_ID, None, retrieve_script(RETRIEVE_ANSWER), True,
         {"AgentResponseEvaluator": "success"}),
    Case("a wrong retrieved answer fails the answer check", RETRIEVE_TASK_ID, None, retrieve_script(987654321), False,
         {"AgentResponseEvaluator": "failure"}),
    Case("a change really made in the page passes", MUTATE_TASK_ID, None, cancel_order_script, True,
         {"AgentResponseEvaluator": "success", "NetworkEventEvaluator": "success"}),
)


def check_case(case: Case, report: dict[str, Any], row: dict[str, Any], official: dict[str, Any]) -> None:
    """Raise NotAsExpected unless the run and the official checker ended as the case says."""
    if report.get("graded") is not True or row.get("status") != "ran":
        raise NotAsExpected(f"the task did not run to a grade: status {row.get('status')}, {row.get('grade_note')}")
    want_status = "success" if case.passes else "failure"
    if official.get("status") != want_status:
        raise NotAsExpected(f"the official status is {official.get('status')}, not {want_status}")
    if row.get("passed") is not case.passes:
        raise NotAsExpected(f"the report says passed={row.get('passed')}, not {case.passes}")
    if case.passes and row.get("score") != 1.0:
        raise NotAsExpected(f"the score is {row.get('score')}, not 1.0")
    got = {p.get("evaluator_name"): p.get("status") for p in official.get("evaluators_results") or []}
    for name, status in case.evaluators.items():
        if got.get(name) != status:
            raise NotAsExpected(f"{name} ended {got.get(name)}, not {status}")


def check_nothing_left(work: Path, private: Path, report_text: str) -> None:
    """No network log stays anywhere, and the report does not hold the demo password."""
    left = [p.name for p in work.rglob("*.har")] + [p.name for p in private.glob("webarena-*")]
    if left:
        raise NotAsExpected(f"a network log or private folder was left behind: {', '.join(left)}")
    if w.DEMO_PASSWORD in report_text:
        raise NotAsExpected("the report holds the demo password")


def run_case(case: Case, checker_python: str, work: Path,
             measure: Measure = measure_click_points) -> None:
    """One case through ``evals.webarena``'s own ``main()`` with the scripted model; raises when it is not as expected."""
    private, out = work / "private-tmp", work / "out"
    private.mkdir(parents=True)
    argv = ["run", "--only", str(case.task_id), "--steps", "12", "--out-dir", str(out), "--max-cost-usd", "0",
            "--checker-python", checker_python]
    if case.task is not None:
        tasks_file = work / "tasks.json"
        tasks_file.write_text(json.dumps({"tasks": [case.task]}), encoding="utf-8")
        argv += ["--tasks-file", str(tasks_file)]
    stub = Stub(case.script(measure))
    previous, tempfile.tempdir = tempfile.tempdir, str(private)  # so a network log left behind would be under ``work``
    try:
        code = w.main([*argv, "--gemini-base-url", stub.url])
    finally:
        tempfile.tempdir = previous
        stub.stop()
    if code != 0:
        raise NotAsExpected(f"evals.webarena exited {code}")
    report_path = next(out.rglob("webarena-*.json"), None)
    if report_path is None:
        raise NotAsExpected("no report was written")
    text = report_path.read_text(encoding="utf-8")
    check_nothing_left(work, private, text)
    report = json.loads(text)
    row = report["results"][0]
    print(json.dumps(row, indent=1), flush=True)
    result_file = report_path.parent / "eval" / str(case.task_id) / "eval_result.json"
    if not result_file.is_file():
        raise NotAsExpected(f"no official result: {row.get('grade_note')}")
    official = result_file.read_text(encoding="utf-8")
    print(official, flush=True)
    check_case(case, report, row, json.loads(official))


def main(argv: list[str] | None = None, *, runner: Callable[..., None] = run_case) -> int:
    """``runner`` is replaced in tests."""
    parser = argparse.ArgumentParser(prog="evals.webarena_free", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--checker-python", required=True, help="Python of the venv that holds the official checker")
    args = parser.parse_args(argv)
    if os.environ.get("GEMINI_API_KEY", FAKE_KEY) != FAKE_KEY:
        print(f"refusing to start: GEMINI_API_KEY must be unset or {FAKE_KEY} (this check calls no real model)")
        return 2
    failed = 0
    # Set for the task runs, so no key or cloud routing from a .env file or the shell is used.
    with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY, "OPERON_USE_VERTEX": "false"}):
        for case in CASES:
            with tempfile.TemporaryDirectory(prefix="webarena-free-") as work:
                try:
                    runner(case, args.checker_python, Path(work))
                except (Exception, SystemExit) as exc:  # one case's failure must not hide the others
                    failed += 1
                    print(f"NOT AS EXPECTED: {case.name}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    print(f"OK: {case.name}", flush=True)
    print(f"{len(CASES) - failed} of {len(CASES)} cases as expected")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
