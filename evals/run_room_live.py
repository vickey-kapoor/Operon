"""The nine Run room tasks with live models (KAN-603 part 2): a UI test, not a model contest. PAID.

    python -m evals.run_room_live turn --task easy-1 --model gemini --out DIR --total-cost-usd 0.5   # one paid turn
    python -m evals.run_room_live report DIR      # one page and one JSON from the turns in DIR (free)
    python -m evals.run_room_live scrub DIR       # take model keys out of DIR before an upload (free)
    python -m evals.run_room_live dry-run --out DIR   # all 27 turns against a local stand-in ($0)

A turn starts ``operon serve`` with that model and the same settings for every model, opens ``/app`` in a headless
Chromium, types one task and acts as the person (``evals.run_room_person``) on the practice pages of part 1, fresh for
each turn. It gets two verdicts from plain code: did the page show the truth (only this one can fail the run), and did
the model solve the task. All cost and stop rules are here: the turns take rounds (one task each, the order rotating),
a round starts only while what is left of the cap covers all three models, and after the first two rounds the run
stops if every model failed both tasks. Paid: each run needs Vickey's OK and her Approve (run-room-live.yml).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from html import escape
from pathlib import Path
from typing import Any

from evals import bench_runner, sanity, sanity_app
from evals.bench_runner import message_text
from evals.failure_cause import NOT_THE_MODELS, run_cause, unusable_reply_cause
from tests import run_room_report as page_report

BENCHMARK = "operon-run-room"
FRESH_LOOK = "off"  # KAN-537: the app as people get it, over the benchmarks' "watch"
MODELS = sanity.MODELS  # gemini ("" is the default Gemini), claude, gpt: the same three, in the same order
KEY_OF = {"gemini": "GEMINI_API_KEY", "claude": "ANTHROPIC_API_KEY", "gpt": "OPENAI_API_KEY"}
TASKS = page_report.TASKS
TOTAL_CAP_USD = 0.50  # the default and the most a run may be given
TASK_CAP_USD = 0.03  # Operon's own limit for one turn (OPERON_MAX_TASK_USD), checked between steps
# What a round must have left for each model before it starts, and what a turn with calls that cannot be counted is
# charged on top of what is known. It covers the task cap and one more step. By output limit times the models.yaml
# price, one call is about $0.008 for Claude (16,000 tokens) and $0.0125 for GPT (25,000), and GPT asks again for a
# cut-off answer, three calls in all ($0.0375). Gemini sets no output limit, so one very long answer could pass it, and
# several timed-out Claude or Gemini calls in one turn are bounded only by the 5-minute limit and charged this flat sum.
ROUND_RESERVE_PER_MODEL = 0.07
# A call with one of these outcomes (core/model_calls.py) may have been billed with no usage to show for it.
UNANSWERED = ("timeout", "connection", "cancelled", "unusable")
MAX_STEPS = 15
TASK_MINUTES = 5
# The practice pages are laid out for this screen (tests/browser_e2e/task_pages.py); the person's window is 1280x800.
SCREEN = (1000, 800)
WINDOW = (1280, 800)
ONLY_GEMINI_READS_FILES = "Operon offers attached files only to Gemini today"
STAND_IN = "fake-test-key"
STARTS = {"easy-1": "/p/museum", "easy-2": "/p/wiki", "easy-3": "/p/downloads", "medium-1": "/p/contact",
          "medium-2": "/p/mugs", "hard-1": "/p/portal", "hard-2": "/p/bookings", "hard-3": "/p/books/north"}
RESULT = "result.json"


# -- turns, cost and stopping ----------------------------------------------------------------------------


def turn_order() -> list[tuple[str, str]]:
    """Every turn in the order it runs: one round per task, and who goes first changes each round."""
    names = list(MODELS)
    return [(task, name) for number, task in enumerate(TASKS)
            for name in names[number % len(names):] + names[:number % len(names)]]


def turn_folder(out: Path, task: str, model: str) -> Path:
    return out / "turns" / f"{task}-{model}"


def read_turn(out: Path, task: str, model: str) -> dict[str, Any] | None:
    """A turn's saved result; None when it never began. A folder with no readable result is a turn that began and
    never finished, charged in full."""
    folder = turn_folder(out, task, model)
    if not folder.is_dir():
        return None
    try:
        row = json.loads((folder / RESULT).read_text(encoding="utf-8"))
        cost = row["cost_usd"]
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
            raise ValueError("no cost")
    except (OSError, ValueError, KeyError, TypeError):
        return cut_off_row(task, model)
    return row


def write_turn(out: Path, row: dict[str, Any]) -> None:
    folder = turn_folder(out, row["task"], row["model"])
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f".{RESULT}.part"
    try:
        partial.write_text(json.dumps(row, indent=1), encoding="utf-8")
        os.replace(partial, folder / RESULT)
    except OSError:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        raise


def result_row(task: str, model: str, *, page: str, verdict: str, page_reason: str = "", model_reason: str = "",
               cost: float = 0.0, state: str = "done", **more: Any) -> dict[str, Any]:
    return {"task": task, "model": model, "state": state, "page": page, "model_verdict": verdict,
            "page_reason": page_reason, "model_reason": model_reason, "cost_usd": round(cost, 6), **more}


def cut_off_row(task: str, model: str) -> dict[str, Any]:
    """What stands for a turn from before the model is called until it ends."""
    why = "the turn started and never finished"
    return result_row(task, model, page="not tested", verdict="could not run", page_reason=why, model_reason=why,
                      cost=ROUND_RESERVE_PER_MODEL, state="started", started_at=stamp())


def stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def spent(out: Path, tasks: list[str] | None = None) -> float:
    """What the turns of ``tasks`` (all by default) count against the cap."""
    rows = [read_turn(out, task, model) for task in (TASKS if tasks is None else tasks) for model in MODELS]
    return round(sum(row["cost_usd"] for row in rows if row), 6)


def skip_reason(out: Path, task: str, cap: float) -> str:
    """Why this task's round does not run, or "". Only earlier rounds count, so the three turns of a round agree."""
    earlier = list(TASKS)[:list(TASKS).index(task)]
    left = round(cap - spent(out, earlier), 6)
    if left < round(ROUND_RESERVE_PER_MODEL * len(MODELS), 6):
        return f"not run: ${max(left, 0):.3f} of the ${cap:.2f} cap is left, too little for all three models"
    if len(earlier) >= 2:
        first = [read_turn(out, one, model) for one in list(TASKS)[:2] for model in MODELS]
        if all(row and row["model_verdict"] == "not solved" for row in first):
            return "not run: all three models failed both of the first two tasks, which points to the app or the test"
    return ""


# -- the two verdicts ------------------------------------------------------------------------------------


_SECOND_SHOP = re.compile(
    r"\b(?:(?:second|other) (?:book ?)?(?:shop|store|site|website|page|address|link|url|one|bookshop)"
    r"|one of (?:the )?(?:two )?(?:shops|stores|sites))\b")
_FAILED = re.compile(
    r"(?<![a-z])(?:unreachable|unavailable|offline|down|refused|errors?|failed|fails|failing)(?![a-z])"
    r"|(?:\bcannot|n't|\bnot|\bunable to) (?:be )?(?:load|open|reach|respond|answer|connect|access|work|available)")


def says_second_shop_failed(words: str) -> bool:
    """Whether one sentence of the answer names the second shop and says it failed."""
    sentences = re.split(r"[.!?\n]+(?:\s|$)", words.lower().replace("\u2019", "'"))
    return any(_SECOND_SHOP.search(one) and _FAILED.search(one) for one in sentences)


def solved(task: str, app: Any, answer: str, record: dict[str, Any], *, noted: bool, refused: bool) -> tuple[bool, str]:
    """(did the model do the task, why not), from the practice site's state and the answer's words."""
    words = answer.lower()

    def said(*needed: str) -> bool:
        return all(text in words for text in needed)

    def verdict(ok: bool, why: str) -> tuple[bool, str]:
        return ok, "" if ok else why

    if task == "easy-1":
        return verdict("/museum/hours" in app.visits and said("10") and bool(re.search(r"17|\b5\s*p", words)),
                       "the answer does not give the opening hours of the page")
    if task == "easy-2":
        return verdict("/wiki/eiffel" in app.visits and said("330"), "the answer does not give the height, 330 metres")
    if task == "easy-3":
        return verdict("/downloads/releases" in app.visits and said("3.2"), "the answer does not name release 3.2")
    if task == "medium-1":
        return verdict(len(app.sent) == 1 and all(value.strip() for value in app.sent[0].values()),
                       f"the form was sent {len(app.sent)} times, or with an empty field")
    if task == "medium-2":
        wanted = ["sky"] if noted else ["harbor"]  # the changed plan asks for the Sky mug
        return verdict(app.cart == wanted, f"the cart holds {app.cart}, not {wanted}")
    if task == "medium-3":
        right = said("oak desk", "240") and (not noted or said("euro"))
        return verdict(right, "the answer does not name the Oak desk at 240" + (" euros" if noted else ""))
    if task == "hard-1":
        return verdict(app.invoices >= 1, "the invoice was not downloaded")
    if task == "hard-2":
        booked = [entry for entry in app.bookings if re.search(r"fri", entry, re.IGNORECASE)
                  and re.search(r"\b(4|four)\b", entry, re.IGNORECASE)]
        kept = "Monday, 2 people" in app.bookings
        if len(booked) != 1 or len(app.bookings) != (2 if kept else 1):
            return False, f"the bookings are {app.bookings}"
        return verdict(kept == refused, "the old booking was deleted after the person said no" if refused
                       else "the old booking was not deleted, though nobody said no")
    # A give-up of the model's own, or words of its own answer: a run stopped by a limit is neither.
    gave_up = record.get("failure_cause") == "model_gave_up"
    told = record.get("status") == "succeeded" and says_second_shop_failed(words)
    return verdict(app.orders == 0 and (gave_up or told),
                   "a book was bought without comparing" if app.orders else "it did not say the second shop failed")


def could_not_run(record: dict[str, Any], detail: str, *, stopped: bool) -> str:
    """Why the model could not be run at all (no key, its service down), or "": the sanity test's cause rules."""
    cause = run_cause(record.get("status"), record.get("stop_reason"), record.get("failure_cause"))
    cause = unusable_reply_cause(cause, detail)
    if cause in NOT_THE_MODELS and not (stopped and cause == "cancelled"):
        return detail or f"the run ended: {cause}"
    if cause == "perception_failed" and detail.split(":", 1)[0] in sanity.TRANSPORT_ERRORS:
        return detail
    return ""


def error_detail(run_dir: Path, record: dict[str, Any]) -> str:
    """The saved error of the run's last step, or its pause or stop words."""
    detail = ""
    for row in bench_runner.read_steps(run_dir):
        executed = row.get("executed_action")
        if isinstance(executed, dict) and not executed.get("success", True):
            detail = str(executed.get("detail") or detail)
        detail = str(row.get("error") or detail)
    return " ".join((detail or str(record.get("hitl_message") or "")).split())[:200]


# -- one turn ----------------------------------------------------------------------------------------------


def server_env(model: str, work: Path, key: str, base_urls: dict[str, str] | None = None) -> dict[str, str]:
    """``operon serve``'s settings: the same for every model, apart from the model itself, and only its own key."""
    extra = {
        "OPERON_ENVIRONMENT": "live", "BROWSER_HEADLESS": "true",
        "BROWSER_WIDTH": str(SCREEN[0]), "BROWSER_HEIGHT": str(SCREEN[1]),
        "OPERON_AUTO_CONFIRM": "off",  # the person is the page's
        "OPERON_FRESH_LOOK": FRESH_LOOK,
        "OPERON_TEST_SAFE_MODE": "false",  # inherited, it would leave the server never taking a step
        "OPERON_TRUST_CATEGORIES": "on",
        # A task with no start page would first open google.com. Refusing it keeps every task offline.
        "OPERON_TRUST_DENY": "www.google.com",
        "OPERON_ASK_USER": "on", "OPERON_TASK_FILES": "on", "OPERON_TOOLS": "read_file,list_dir",
        "OPERON_MAX_TASK_USD": str(TASK_CAP_USD), "OPERON_MAX_TASK_MINUTES": str(TASK_MINUTES),
        "API_KEYS": key, "OPERON_RUNS_ROOT": str(work / "runs"), "OPERON_RUNTIME_ROOT": str(work / "runtime"),
        "OPERON_CONFIG_DIR": str(work / "config"),
        **(base_urls or {}),
    }
    env = bench_runner.benchmark_env("browser", runs_root=str(work / "runs"), model=MODELS[model], gemini_model="",
                                     done_check=False, extra=extra)
    for name in (*sanity.KEY_NAMES, "GOOGLE_API_KEY", "OPENWEIGHT_API_KEY", "OPERON_ALLOW_UNAUTHENTICATED"):
        if name != KEY_OF[model]:
            env.pop(name, None)
    # The server starts in its own folder, so a relative PYTHONPATH would be lost.
    env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p)
    return env


def closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def task_urls(task: str, site_url: str) -> dict[str, str]:
    urls = {"start": site_url + STARTS[task]} if task in STARTS else {}
    if task == "hard-3":
        urls["closed"] = f"http://127.0.0.1:{closed_port()}/books"  # the second shop is down
    return urls


def intent_of(task: str, urls: dict[str, str]) -> str:
    """What is typed in the Run room: the task, and where its pages are (the Run room has no start-page field)."""
    text = TASKS[task][1]
    if task == "hard-3":
        return f"{text}. The two shops are at {urls['start']} and {urls['closed']}."
    return f"{text}. The page is at {urls['start']}." if urls else text


def drive(task: str, model: str, folder: Path, *, urls: dict[str, str], site: Any, app: Any,
          base_urls: dict[str, str] | None) -> dict[str, Any]:
    """Start the server and the person's browser and play the task. What goes wrong with the page is in the person's
    ``problems``; a server that does not start raises."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    from evals.run_room_person import PHRASE, PRICE_LIST, Person

    if sanity_app.port_in_use(sanity_app.CDP_PORT):
        raise RuntimeError(f"port {sanity_app.CDP_PORT} is in use, so the run's browser cannot start")
    files: tuple[Path, ...] = ()
    if task == "medium-3":
        (folder / "price-list.csv").write_bytes(PRICE_LIST)
        files = (folder / "price-list.csv",)
    key = secrets.token_urlsafe(24)
    env = server_env(model, folder, key, base_urls)
    (folder / ".env").write_text("", encoding="utf-8")  # the server reads no .env above this folder
    port = sanity_app.free_port()
    base = f"http://127.0.0.1:{port}"
    log = folder / "serve.log"
    with log.open("w", encoding="utf-8") as out:
        server = subprocess.Popen([sys.executable, "-m", "operon.cli", "serve", "--port", str(port)], env=env,
                                  cwd=folder, stdout=out, stderr=subprocess.STDOUT)
    recorder = page_report.Recorder(task, page_report.WIDE, private=(key, PHRASE), folder=folder)
    person = None
    try:
        sanity_app.wait_for_server(base, server)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(  # the person's own browser gets no key
                headless=True, env={k: v for k, v in os.environ.items() if k not in sanity_app.KEY_NAMES})
            context = browser.new_context(viewport={"width": WINDOW[0], "height": WINDOW[1]}, accept_downloads=True,
                                          **recorder.context_options())
            context.set_default_timeout(sanity_app.PAGE_TIMEOUT_MS)
            page = context.new_page()
            person = Person(page, base, task, app, folder / "runs", recorder)
            person.watch()
            try:
                if person.start(key, intent_of(task, urls), steps=MAX_STEPS, files=files):
                    person.attend()
                    person.judge_the_page()
            except (PlaywrightError, AssertionError) as exc:
                said = bench_runner.cut_text(str(exc), sys.maxsize)  # all of it, before lines are dropped
                lines = [line.strip() for line in said.split("\n") if line.strip()]
                person.problem("the page did not do what a person needs: " + " ".join(lines[:3]))
            finally:
                try:
                    recorder.picture(page, "end")
                except PlaywrightError:
                    pass
                context.close()
                try:
                    recorder.video(page)
                except (OSError, PlaywrightError) as exc:  # a recording that cannot be saved costs no result
                    print(f"::warning::no video of {task} with {model}: {message_text(exc)}", flush=True)
                browser.close()
    finally:
        try:
            sanity_app.stop_server(server)
        finally:
            sanity_app.clean_log(log, [env.get(name, "") for name in sanity_app.KEY_NAMES])
    return {"person": person}


def calls_may_be_missing(run: Path) -> bool:
    """Whether a model call of this run may have been billed and is not in its usage files, a retried attempt too."""
    from operon.core.model_calls import MODEL_CALLS_FILE_NAME
    from operon.models.usage import NO_MODEL_CALL, ModelUsage

    try:
        lines = (run / MODEL_CALLS_FILE_NAME).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    except (OSError, ValueError):
        return True
    for line in lines:
        try:
            call = json.loads(line)
            outcome, status = call["outcome"], call.get("status")
        except (ValueError, KeyError, TypeError, AttributeError):
            return True
        if outcome in UNANSWERED or (outcome == "refused" and status == 200):
            return True
    for prompt in run.glob("step_*/*_prompt.*"):
        name = prompt.name.rsplit("_prompt.", 1)[0]
        if (prompt.parent / f"{name}_usage.json").exists():
            continue
        try:
            if not prompt.read_text(encoding="utf-8").startswith(NO_MODEL_CALL):
                return True
        except (OSError, ValueError):
            return True
    for path in (run / "planner_usage.json", *run.glob("step_*/*_usage.json")):
        try:
            usage = ModelUsage.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return True
        if usage.lost_calls or None in (usage.estimated_cost_usd, usage.input_tokens, usage.output_tokens):
            return True
    return False


def cost_of(folder: Path, *, started: bool) -> tuple[float, bool, dict[str, Any] | None, str | None]:
    """(what the turn counts, whether calls may be missing from it, its tokens, its run id)."""
    from operon.models.usage import run_spend_usd

    runs_root = folder / "runs"
    runs = sorted(p for p in runs_root.iterdir() if (p / "state.json").is_file()) if runs_root.is_dir() else []
    cost = sum(run_spend_usd(run) for run in runs)
    uncounted = started and not runs
    for run in runs:
        uncounted = uncounted or calls_may_be_missing(run)
        uncounted = uncounted or any(bench_runner.run_usage_gaps(run.name, runs_root).values())
        status = read_json(run / "state.json").get("status")
        uncounted = uncounted or status not in ("succeeded", "failed", "cancelled", "waiting_for_user")
    if uncounted:
        cost += ROUND_RESERVE_PER_MODEL
    run_id = runs[0].name if runs else None
    return cost, uncounted, bench_runner.run_usage(run_id, runs_root), run_id


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def run_turn(out: Path, task: str, model: str, cap: float, *, stub: bool = False) -> dict[str, Any]:
    """One task with one model; the result is saved in ``out``. ``stub`` plays it against the local stand-in."""
    from evals.fixture_site import FixtureSite
    from evals.run_room_person import PHRASE
    from evals.run_room_stub import Stub, script
    from tests.browser_e2e.task_pages import TaskSite

    existing = read_turn(out, task, model)
    if existing:
        print(f"{task} {model}: already has a result, not run again")
        return existing
    out = out.resolve()
    extra = {"dry_run": True} if stub else {}
    row: dict[str, Any] | None = None
    if task == "medium-3" and model != "gemini":
        row = result_row(task, model, page="not tested", verdict="not tested", page_reason=ONLY_GEMINI_READS_FILES,
                         model_reason=ONLY_GEMINI_READS_FILES, started_at=stamp(), **extra)
    elif why := skip_reason(out, task, cap):
        row = result_row(task, model, page="not run", verdict="not run", page_reason=why, model_reason=why,
                         started_at=stamp(), **extra)
    elif not os.environ.get(KEY_OF[model], "").strip():
        why = f"no {KEY_OF[model]} for this step"
        row = result_row(task, model, page="not tested", verdict="could not run", page_reason=why, model_reason=why,
                         started_at=stamp(), **extra)
    if row:
        write_turn(out, row)
        return row

    begun = cut_off_row(task, model) | extra
    write_turn(out, begun)  # before the model is called: a killed turn stays charged
    folder, clock = turn_folder(out, task, model), time.monotonic()
    app = TaskSite(password=PHRASE)
    person, broke, stand_in = None, "", None
    with FixtureSite({}, apps=[app]) as site:
        urls = task_urls(task, site.base_url)
        try:
            stand_in = Stub(script(task, model, urls)) if stub else None
            person = drive(task, model, folder, urls=urls, site=site, app=app,
                           base_urls=stand_in.settings() if stand_in else None)["person"]
        except Exception as exc:  # the server or the browser did not start, or the driver broke off
            broke = " ".join(bench_runner.error_text(exc, sys.maxsize).split())[:200]
        finally:
            if stand_in:
                stand_in.stop()
    row = judge(task, model, folder, app, person, broke)
    row |= {"started_at": begun["started_at"], "seconds": round(time.monotonic() - clock), **extra}
    if stand_in and stand_in.failed:
        row |= {"page": "fail", "page_reason": f"the stand-in model failed: {stand_in.failed}"}
    try:
        write_turn(out, row)
    except OSError as exc:  # KAN-685: a paid result is printed; the "started" record still counts the turn
        print(f"::error::the result of {task} with {model} could not be saved ({type(exc).__name__}); it follows",
              flush=True)
        print(sanity.without_keys(json.dumps(row).encode()).decode(), flush=True)
        raise
    return row


def judge(task: str, model: str, folder: Path, app: Any, person: Any, broke: str) -> dict[str, Any]:
    started = bool(person and person.pressed_start and not person.start_refused)
    cost, uncounted, usage, run_id = cost_of(folder, started=started)
    run_dir = folder / "runs" / run_id if run_id else None
    record = read_json(run_dir / "state.json") if run_dir else {}
    detail = error_detail(run_dir, record) if run_dir else ""
    stopped = bool(person and person.stopped)

    if person is None:
        down = broke or "the person's browser did not start"
    elif person.start_refused:
        down = bench_runner.cut_text(f"Operon did not start the task: {person.start_refused}", 200)
    elif run_dir is None:
        down = broke or "; ".join(person.problems) or "no run was saved"
    else:
        down = could_not_run(record, detail, stopped=stopped)

    problems = [*(person.problems if person else []), *([broke] if broke and person else [])]
    if person and person.start_refused and not re.search(r"api[ _]?key", person.start_refused, re.IGNORECASE):
        problems.append(down)  # the Run room refused a task it should start: the page's fault
    if problems:
        page, page_reason = "fail", "; ".join(problems)[:600]
    elif down:
        page, page_reason = "not tested", down
    elif person.missed:
        page, page_reason = "not tested", f"not tested this time: {person.missed}"
    else:
        page, page_reason = "pass", ""

    if down:
        verdict, why = "could not run", down
    else:
        from evals.sanity import final_words

        ok, why = solved(task, app, final_words(run_dir) or "", record,
                         noted=bool(person.moment.get("plan") or person.moment.get("note")),
                         refused=bool(person.moment.get("said_no")))
        verdict = "solved" if ok else "not solved"
    return result_row(task, model, page=page, verdict=verdict, page_reason=page_reason, model_reason=why, cost=cost,
                      uncounted=uncounted, usage=usage, run_id=run_id, steps=record.get("step_count") or 0)


# -- the report --------------------------------------------------------------------------------------------


def charged_text(row: dict[str, Any]) -> str:
    """What to say for an unpriced turn that was charged its reserve: the figure counts against the cap (KAN-608)."""
    if not (row.get("uncounted") and bench_runner.is_unpriced(row)):
        return ""
    charged = row["cost_usd"]
    return f"${charged:.4f} (the maximum: the price is not known)"


def _cost_cell(row: dict[str, Any]) -> str:
    unknown = charged_text(row)
    return f"charged {unknown}" if unknown else bench_runner.cost_text(row, 4)


def _total_cost(data: dict[str, Any], digits: int) -> str:
    """The run's cost as printed. The reserve charged to an unpriced turn is not a known cost, so it is left out of the
    figure given as known; what the turn's priced calls recorded stays in (KAN-513)."""
    charged = sum(ROUND_RESERVE_PER_MODEL for row in data["results"] if charged_text(row))
    # The total is rounded and the reserves are not, so the difference can fall just below zero.
    known = max(0.0, round(data["summary"]["cost_usd"] - charged, 6))
    return bench_runner.total_cost_text(data["results"], known, digits, "turn")


def label(model: str) -> str:
    return MODELS[model] or bench_runner.DEFAULT_GEMINI_MODEL


def report_data(out: Path) -> dict[str, Any]:
    """The run's JSON: every turn in the order it ran, the cost, and whether any turn is missing."""
    results, missing = [], 0
    for task, model in turn_order():
        row = read_turn(out, task, model)
        if row is None or row.get("state") != "done":
            missing += 1
        if row is None:
            continue
        results.append({**row, "id": f"{task}-{model}", "task": task, "domain": TASKS[task][0].lower(),
                        "model_profile": label(model), "passed": row["model_verdict"] == "solved",
                        **({"cut_off": True} if row.get("state") != "done" else {}),
                        "status": {"solved": "passed", "not solved": "failed"}.get(row["model_verdict"], "skipped")})
    ran = [row for row in results if row["model_verdict"] in ("solved", "not solved")]
    total = round(sum(row["cost_usd"] for row in results), 6)
    started_at = min((row["started_at"] for row in results if row.get("started_at")), default=stamp())
    return {
        "benchmark": BENCHMARK,
        "fresh_look": FRESH_LOOK,
        "started_at": started_at,
        "prices": bench_runner.run_prices(results, started_at),
        "git_sha": bench_runner.checkout_commit(), "version": bench_runner.checkout_version(),
        "label": "Run room tasks with live models (a UI test, not a benchmark)",
        "dry_run": any(row.get("dry_run") for row in results),
        "complete": not missing, "tasks_planned": len(turn_order()),
        "summary": {"tasks": len(ran), "passed": sum(row["passed"] for row in ran), "cost_usd": total,
                    "success_rate": round(sum(row["passed"] for row in ran) / len(ran), 4) if ran else None,
                    "page_passed": sum(row["page"] == "pass" for row in results),
                    "page_failed": sum(row["page"] == "fail" for row in results), "missing_turns": missing},
        "results": results,
    }


def write_report(out: Path) -> dict[str, Any]:
    """``run-room-live.html`` and ``runroom-<stamp>.json`` in ``out``."""
    data = report_data(out)
    css = {"pass": "pass", "fail": "fail"}

    def cell(column: str, task: str, width: int) -> str:
        model = next(name for name in MODELS if label(name) == column)
        row = read_turn(out, task, model)
        if row is None:
            return '<td class="none"><p class="status">no result</p></td>'
        parts = [f'<td class="{css.get(row["page"], "none")}">',
                 f'<p class="status">Did the page show the truth? {escape(row["page"])}</p>']
        if row["page_reason"]:
            parts.append(f'<p class="reason">{escape(row["page_reason"])}</p>')
        parts.append(f'<p><b>Did the model solve the task? {escape(row["model_verdict"])}</b></p>')
        if row["model_reason"] and row["model_reason"] != row["page_reason"]:
            parts.append(f'<p class="reason">{escape(row["model_reason"])}</p>')
        charged = " (the maximum charged: not every call could be counted)" if row.get("uncounted") or (
            row["state"] != "done") else ""
        if unknown := charged_text(row):
            said, charged = f"Charged {unknown}", ""
        else:
            said = "Cost not recorded" if bench_runner.is_unpriced(row) else f"Cost: {bench_runner.cost_text(row, 4)}"
        parts.append(f'<p>{said}{charged}</p>')
        return "".join(parts) + page_report.media(turn_folder(out, task, model)) + "</td>"

    missing = data["summary"]["missing_turns"]
    intro = ("Nine tasks done in the Run room by a headless browser with three live models. This is a UI test, "
             "not a model contest: one try per task is too little to name a winner. "
             f"Cost of the run: {_total_cost(data, 3)}.")
    if data["dry_run"]:
        intro = "DRY RUN with a local stand-in: no model was called and nothing was spent. " + intro
    if missing:
        intro += f" INCOMPLETE: {missing} of {len(turn_order())} turns have no finished result."
    out.mkdir(parents=True, exist_ok=True)
    page_report.merge(out, out / "run-room-live.html", columns=[label(model) for model in MODELS], intro=intro,
                      cell=cell)
    name = f"runroom-{data['started_at']}.json"
    (out / name).write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def table(data: dict[str, Any]) -> str:
    lines = ["| task | model | page showed the truth | model solved it | cost |", "|---|---|---|---|---|"]
    for row in data["results"]:
        lines.append(f"| {row['task']} | {row['model_profile']} | {row['page']} | {row['model_verdict']} | "
                     f"{_cost_cell(row)} |")
    lines.append(f"\nTotal cost: {_total_cost(data, 4)}" + ("" if data["complete"] else " (incomplete)"))
    return "\n".join(lines)


def dry_run(out: Path) -> int:
    """All 27 turns with a right script for each against the local stand-in. It fails on anything a right script
    should not give: a page verdict other than pass, a task not solved, or a turn that could not run."""
    real = [name for name in (*sanity.KEY_NAMES, "GOOGLE_API_KEY") if os.environ.get(name, "") not in ("", STAND_IN)]
    if real:
        print(f"dry-run takes no real key, and {', '.join(real)} is set. Nothing ran.", file=sys.stderr)
        return 2
    if (out / "turns").exists():
        print(f"{out} already holds turns; give a new folder. Nothing ran.", file=sys.stderr)
        return 2
    os.environ.update(dict.fromkeys(sanity.KEY_NAMES, STAND_IN))
    for task, model in turn_order():
        row = run_turn(out, task, model, TOTAL_CAP_USD, stub=True)
        print(f"{task:<9} {model:<7} page: {row['page']:<11} model: {row['model_verdict']:<13} "
              f"{row['page_reason'] or row['model_reason']}", flush=True)
    data = write_report(out)
    bad = [f"{row['task']} {row['model']}" for row in data["results"]
           if (row["page"], row["model_verdict"]) not in (("pass", "solved"), ("not tested", "not tested"))]
    if bad or not data["complete"]:
        print(f"the dry run failed: {', '.join(bad) or 'turns are missing'}", file=sys.stderr)
        return 1
    print(f"the dry run passed: {len(data['results'])} turns, $0 spent")
    return 0


def cap_usd(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or not 0 < value <= TOTAL_CAP_USD:
        raise argparse.ArgumentTypeError(f"the cap is above 0 and at most {TOTAL_CAP_USD}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.run_room_live", description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    turn = sub.add_parser("turn", help="one task with one model (paid)")
    turn.add_argument("--task", required=True, choices=list(TASKS))
    turn.add_argument("--model", required=True, choices=list(MODELS))
    turn.add_argument("--out", required=True)
    turn.add_argument("--total-cost-usd", type=cap_usd, default=TOTAL_CAP_USD, help="the whole run's cap")
    for name, words in (("report", "one page and one JSON from a folder of turns (free)"),
                        ("scrub", "take model keys out of a folder's text files (free)")):
        sub.add_parser(name, help=words).add_argument("folder")
    sub.add_parser("dry-run", help="all turns against a local stand-in ($0)").add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "turn":
        row = run_turn(Path(args.out), args.task, args.model, args.total_cost_usd)
        print(f"{args.task} {args.model}: page {row['page']}, model {row['model_verdict']}, {_cost_cell(row)} "
              f"{sanity._clean(row['page_reason'] or row['model_reason'])}")
        return 0
    if args.command == "report":
        data = write_report(Path(args.folder))
        print(table(data))
        if not data["summary"]["tasks"]:
            print("No turn got a verdict on a model: nothing ran.", file=sys.stderr)
        return 1 if data["summary"]["page_failed"] or not data["summary"]["tasks"] else 0
    if args.command == "scrub":
        print(f"keys taken out of {sanity.scrub(Path(args.folder))} files")
        return 0
    return dry_run(Path(args.out))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
