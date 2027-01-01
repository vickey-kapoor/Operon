"""The sanity test's browser tasks through the Operon app's own page, as a person would (KAN-605).

    <Operon's python> -m evals.sanity_app JOB.json

``evals.sanity`` starts this once per browser task (``drive_task``), in Operon's Python, which has Playwright; at module
level it imports only the standard library, so ``evals.sanity`` can import it in OSWorld's Python. It starts
``operon serve`` on a free loopback port with the task's settings, opens ``/app`` in a headless Chromium that records
video, types the task, presses Start and follows the run to its end (Stop at the time limit). With
``OPERON_AUTO_CONFIRM`` it presses Continue on the model's own confirmation, as ``operon run`` does. Besides running
the task it judges the app: ``app_checks``, one pass or fail with a reason each. The task's own check is ``evals.sanity``'s, not
this file's. No key is printed, put on a command line or shown in the video (the access key goes in a password field).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from evals.bench_runner import SHARED_SETTINGS, cut_text, run_state

# Where the driver finds things on the app's page, all in one place: a stable id first, then what a person reads
# (role and name), so a new layout does not break it.
SELECTORS: dict[str, tuple[str, str | None, str]] = {
    "connect_key": ("#connect-key", None, ""),
    "connect": ("#connect-form button[type=submit]", "button", "Connect"),
    "settings": ("#settings-btn", "button", "Settings"),
    "max_steps": ("#set-max", "spinbutton", "steps"),
    "settings_done": ("#settings-close", "button", "Done"),
    "options": ("#options-btn", "button", "Options"),
    "browser": ("input[name=env][value=browser]", "radio", "A hidden browser"),
    "ask_me": ("#mode-select", "combobox", "Ask me"),
    "task": ("#task-input", "textbox", "Task"),
    "start": ("#send", "button", "Start"),
    "start_error": ("#home-error", None, ""),
    "stop": ("#stop-run", "button", "Stop"),
    "stop_yes": ("#stop-yes", "button", "Stop task"),  # Stop asks in place first
    # The yes of the card for the model's own confirmation; a gate's card says "Approve" or "Yes".
    "confirm": (".approve-card:not(.blocked) button.btn-approve", "button", "Continue"),
    "status": ("#status-pill", None, ""),
    "steps_fold": ("#steps-fold", None, ""),  # "Show 4 steps" once the task is over
    "steps": ("#steps .step-row", None, ""),
    "picture": ("#live-img", "img", "Live view of the run"),
}
CHECKS = ("starts", "progress", "live_picture", "ending")
# What the page must say for each way the saved run can end.
ENDINGS = {"succeeded": "Finished", "failed": "Couldn't finish", "cancelled": "Stopped", "waiting_for_user": "Needs you"}
CDP_PORT = 9222  # Operon's observable browser, which the app uses, always takes this port
WIDTH, HEIGHT = 1440, 900  # the page's window and its video
PAGE_TIMEOUT_MS = 30_000
SERVER_START_S = 120.0
STOP_WAIT_S = 90.0
STOP_ASK_MS = 5_000  # the second press; the buttons are gone if the run ended first
ENDING_WAIT_S = 20.0
POLL_MS = 250
MAX_AUTO_CONFIRMS = 10  # per run, as operon.cli's _MAX_AUTO_CONFIRMS
# Notes the size of every picture the page makes from bytes, to tell a live frame from a step's saved screenshot
# (the page's security rules do not let a script read the picture back).
NOTE_PICTURES = """(() => {
  const sizes = new Map(), make = URL.createObjectURL.bind(URL);
  URL.createObjectURL = blob => { const url = make(blob); sizes.set(url, blob.size); return url; };
  window.sanityPictureSizes = sizes;
})();"""
# Time the driver has beyond the task's own limit: the server, the page, Stop and saving the video.
EXTRA_S = SERVER_START_S + STOP_WAIT_S + ENDING_WAIT_S + 120.0
KEY_NAMES = ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "API_KEYS")
# The driver's last line when its result file cannot be saved, read by ``drive_task`` (KAN-685).
RESULT_LINE = "sanity_app result: "


# -- judging the app ------------------------------------------------------------------------------


def judge(seen: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The app checks from what was seen. ``ok`` is None when the run gave the app nothing to show."""
    def check(ok: bool | None, why: str = "") -> dict[str, Any]:
        return {"ok": ok, "why": "" if ok else why}

    if seen.get("start_problem"):
        skipped = check(None, "the task did not start")
        return {"starts": check(False, seen["start_problem"]), **{name: skipped for name in CHECKS[1:]}}
    steps = seen.get("saved_steps") or 0
    checks = {"starts": check(True)}
    if steps == 0:
        checks["progress"] = check(None, "the run saved no step")
    elif steps == 1:  # too short to have been watched: the steps only have to be there at the end
        checks["progress"] = check(seen.get("steps_at_end") or seen.get("steps_while_working"),
                                   "the page showed no step, though the run saved one")
    else:
        checks["progress"] = check(bool(seen.get("steps_while_working")),
                                   f"the page showed no step while the run was working ({steps} steps saved)")
    if steps < 2:
        checks["live_picture"] = check(None, "the run was too short to watch")
    elif not seen.get("frames"):
        checks["live_picture"] = check(False, "no live picture frame reached the page")
    else:
        checks["live_picture"] = check(bool(seen.get("picture_while_working")),
                                       "frames reached the page but none was shown while the run was working")
    checks["ending"] = check(seen.get("ending_problem") is None, seen.get("ending_problem") or "")
    return checks


def failed_checks(row: dict[str, Any]) -> list[str]:
    """``["name: why"]`` for each app check of a result row that failed."""
    checks = row.get("app_checks")
    if not isinstance(checks, dict):
        return []
    return [f"{name}: {value.get('why')}" for name, value in checks.items()
            if isinstance(value, dict) and value.get("ok") is False]


# -- processes ------------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def port_in_use(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def kill_tree(process: subprocess.Popen) -> None:
    """Kill a process started with ``start_new_session`` and everything left in its group."""
    if sys.platform != "win32":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    else:
        process.kill()


def die_with_parent(every_s: float = 1.0) -> None:
    """The driver has its own process group, so a cancel that kills ``evals.sanity`` would leave it and its server
    calling the model. Kill the group when the parent is gone."""
    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(every_s)
        if sys.platform != "win32":
            os.killpg(os.getpgrp(), signal.SIGKILL)

    threading.Thread(target=watch, daemon=True).start()


def scrub(text: str, values: list[str]) -> str:
    for value in values:
        if value:
            text = text.replace(value, "[key]")
    return text


def write_clean(path: Path, clean: bytes) -> None:
    """Replace a file that may hold keys with its cleaned bytes. Where neither a copy beside it nor a write over it
    works (a full disk), the file is deleted and the error raised, so uncleaned text is never left (KAN-685)."""
    partial = path.with_name(f".{path.name}.part")
    try:
        try:
            partial.write_bytes(clean)
            os.replace(partial, path)
            return
        except OSError:
            with contextlib.suppress(OSError):
                partial.unlink(missing_ok=True)
        with path.open("r+b") as out:  # over the old bytes, which needs no new disk space
            out.write(clean)
            out.truncate()
    except OSError:
        path.unlink(missing_ok=True)
        raise


def clean_log(log: Path, values: list[str]) -> str:
    """Take the keys out of a server's log and give the cleaned text. The log is removed and written anew, so a server
    that would not stop can add nothing to the file in the folder. A log that cannot be read or saved is deleted.
    Never raises OSError (KAN-685)."""
    left = f"::error::an uncleaned log is left and must not be uploaded: {log.name}"  # the workflow's scrub step fails
    try:
        said = scrub(log.read_text(encoding="utf-8", errors="replace"), values)
    except FileNotFoundError:
        return ""  # there was no server log
    except OSError as exc:
        try:
            log.unlink(missing_ok=True)
        except OSError:
            print(f"{left} ({type(exc).__name__})", flush=True)
        else:
            print(f"::warning::the server log could not be read ({type(exc).__name__}), so it was deleted", flush=True)
        return ""
    data = said.encode("utf-8")
    try:
        log.unlink()  # this also frees its room on a full disk
    except OSError:
        try:
            with log.open("r+b") as out:
                out.write(data)
                out.truncate()
        except OSError as exc:
            print(f"{left} ({type(exc).__name__})", flush=True)
        return said
    try:
        log.write_bytes(data)
    except OSError as exc:
        with contextlib.suppress(OSError):
            log.unlink(missing_ok=True)
        print(f"::warning::the cleaned server log could not be saved ({type(exc).__name__})", flush=True)
    return said


def printed_result(out: str, mark: str) -> dict[str, Any]:
    """The result a driver printed as its last line because it could not save it, else ``{}``. Only a line with this
    task's ``mark`` counts, so a line of the server's log is never taken as the result (KAN-685)."""
    lines = [line for line in out.splitlines() if line.strip()]
    start = f"{RESULT_LINE}{mark} "
    if not lines or not lines[-1].startswith(start):
        return {}
    try:
        result = json.loads(lines[-1][len(start):])
    except ValueError:
        return {}
    return result if isinstance(result, dict) else {}


def drive_task(python: str, job: dict[str, Any], *, env: dict[str, str], timeout_s: float,
               command: list[str] | None = None) -> tuple[subprocess.CompletedProcess, dict[str, Any]]:
    """Run the driver for one task in ``python`` and give what it printed and what it saw (``{}`` if it died first).
    ``job`` holds no key: keys travel in ``env``. A driver that overruns is killed with its server."""
    work = Path(job["work"])
    work.mkdir(parents=True, exist_ok=True)
    result_file = work / "result.json"
    result_file.unlink(missing_ok=True)
    job_file = work / "job.json"
    mark = secrets.token_hex(16)  # KAN-685: tells the driver's own result line from any other
    job_file.write_text(json.dumps({**job, "result": str(result_file), "result_mark": mark}), encoding="utf-8")
    root = str(Path(__file__).resolve().parent.parent)
    path = [os.path.abspath(p) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env = {**env, "PYTHONPATH": os.pathsep.join([*path, root])}
    command = command or [python, "-m", "evals.sanity_app", str(job_file)]
    process = subprocess.Popen(command, env=env, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               errors="replace", start_new_session=True)
    try:
        out, err = process.communicate(timeout=timeout_s + EXTRA_S)
    except subprocess.TimeoutExpired:
        kill_tree(process)
        out, err = process.communicate()
    finally:
        kill_tree(process)  # nothing it started stays, also on Ctrl+C
    try:
        result = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = printed_result(out or "", mark)
    return subprocess.CompletedProcess(command, process.returncode, out, err), result


# -- the page -------------------------------------------------------------------------------------


def find(page: Any, name: str) -> Any:
    css, role, label = SELECTORS[name]
    found = page.locator(css)
    if role and not found.count():
        found = page.get_by_role(role, name=label)
    return found.first


def read_text(page: Any, name: str) -> str:
    found = find(page, name)
    return found.inner_text().strip() if found.count() and found.is_visible() else ""


def steps_shown(page: Any) -> bool:
    css = SELECTORS["steps"][0]
    return bool(re.search(r"\d", read_text(page, "steps_fold"))) or any(
        row.is_visible() for row in page.locator(css).all())


def picture_shown(page: Any, frames: set[int]) -> bool:
    """A live frame is on screen: a drawn picture whose size in bytes is that of a frame the stream sent. The page also
    shows each step's saved screenshot in the same place, which does not count."""
    found = find(page, "picture")
    if not (found.count() and found.is_visible()):
        return False
    return found.evaluate("img => img.naturalWidth > 0 ? window.sanityPictureSizes.get(img.src) || 0 : 0") in frames


def press_start(page: Any, base: str, key: str, job: dict[str, Any]) -> str:
    """Connect, set the step limit and "never ask", type the task and press Start. Returns the run id."""
    page.goto(f"{base}/app")
    find(page, "connect_key").fill(key)
    find(page, "connect").click()
    find(page, "task").wait_for()
    find(page, "settings").click()
    find(page, "max_steps").fill(str(job["max_steps"]))  # fill also fires "change", which saves it
    find(page, "settings_done").click()
    if not find(page, "ask_me").is_visible():
        find(page, "options").click()
    find(page, "browser").check()
    find(page, "ask_me").select_option("auto")
    find(page, "task").fill(job["instruction"])
    find(page, "start").click()
    page.wait_for_url(re.compile(r"/app/runs/[^/]+$"), wait_until="commit")
    return page.url.rsplit("/", 1)[1]


def saved_run(job: dict[str, Any], run_id: str) -> dict[str, Any]:
    try:
        data = json.loads((Path(job["runs_root"]) / run_id / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def ended(job: dict[str, Any], run_id: str) -> str | None:
    status, _ = run_state(run_id, job["runs_root"])
    return status if status in ENDINGS else None


def waiting_of(base: str, key: str, run_id: str) -> dict[str, Any] | None:
    """What the run waits on, as ``operon run`` reads it (the status's "waiting"); None when unknown."""
    request = urllib.request.Request(f"{base}/app/api/runs/{run_id}", headers={"X-API-Key": key})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=10) as answer:
            waiting = json.loads(answer.read()).get("waiting")
    except (OSError, ValueError):
        return None
    return waiting if isinstance(waiting, dict) else None


def follow(page: Any, base: str, key: str, job: dict[str, Any], seen: dict[str, Any]) -> None:
    """Start the task in the page and watch it to its end, filling ``seen`` for ``judge``."""
    from playwright.sync_api import Error as PlaywrightError

    def on_socket(socket_: Any) -> None:
        if "/ws/stream" in socket_.url:
            socket_.on("framereceived", on_frame)

    def on_frame(payload: Any) -> None:
        if isinstance(payload, bytes):
            seen["frames"] += 1
            sizes.add(len(payload))

    sizes: set[int] = set()

    page.on("websocket", on_socket)
    try:
        run_id = press_start(page, base, key, job)
    except PlaywrightError as exc:
        try:
            said = read_text(page, "start_error")
        except PlaywrightError:
            said = ""
        seen["start_problem"] = said or cut_text(str(exc), sys.maxsize).split("\n")[0][:200]
        return
    seen["run_id"] = run_id
    print(f"Run {run_id} started", flush=True)  # the line evals.bench_runner reads the run id from
    deadline = time.monotonic() + job["timeout_s"]
    status, problems, pressed_at = None, [], None
    # OPERON_AUTO_CONFIRM: the same setting operon run reads.
    from operon.core.settings import get_settings

    auto_confirm = get_settings().auto_confirm
    confirmed, question, question_at = 0, None, 0.0
    while True:
        status = ended(job, run_id)
        if status == "waiting_for_user" and auto_confirm:
            waiting = waiting_of(base, key, run_id)
            kind = waiting["kind"] if waiting else None
            # Only the model's own confirmation: never an approval gate or a question.
            if kind == "needs_you" and waiting.get("question") != question and confirmed < MAX_AUTO_CONFIRMS:
                try:
                    find(page, "confirm").click()
                    confirmed, question, question_at = confirmed + 1, waiting.get("question"), time.monotonic()
                    print(f"Auto-confirming (OPERON_AUTO_CONFIRM): {waiting.get('reason')}", flush=True)
                    status = None
                except PlaywrightError:
                    problems.append("the run asked for a confirmation and the page offered no Continue button")
            elif kind in (None, "asking"):
                status = None  # not known yet: look again
            elif kind == "needs_you" and waiting.get("question") == question:
                if time.monotonic() - question_at < ENDING_WAIT_S:
                    status = None  # the press is still on its way
                else:
                    problems.append("pressing Continue did not continue the run")
        if status is not None:
            break
        if time.monotonic() >= deadline:
            seen["timed_out"] = True
            break
        try:
            if steps_shown(page):
                seen["steps_while_working"] = ended(job, run_id) is None or seen["steps_while_working"]
            if sizes and picture_shown(page, sizes):
                seen["picture_while_working"] = ended(job, run_id) is None or seen["picture_while_working"]
            page.wait_for_timeout(POLL_MS)  # also lets the socket's frames be handled
        except PlaywrightError as exc:
            problems.append(f"the page stopped answering: {cut_text(str(exc), sys.maxsize).splitlines()[0][:150]}")
            time.sleep(POLL_MS / 1000)
    if seen["timed_out"]:
        pressed_at = saved_run(job, run_id).get("step_count") or 0
        try:
            find(page, "stop").click()
            find(page, "stop_yes").click(timeout=STOP_ASK_MS)
        except PlaywrightError:
            if ended(job, run_id) is None:  # a run that ended meanwhile takes both buttons with it
                problems.append("there was no Stop button to press at the time limit")
        end = time.monotonic() + STOP_WAIT_S
        while (status := ended(job, run_id)) is None and time.monotonic() < end:
            time.sleep(POLL_MS / 1000)
        if status is None:
            problems.append(f"the run was still going {STOP_WAIT_S:.0f} s after Stop")
    record = saved_run(job, run_id)
    seen["saved_steps"] = record.get("step_count") or 0
    # The step already under way may still be saved; more than that means Stop never reached the run.
    if pressed_at is not None and seen["saved_steps"] > pressed_at + 1 and not record.get("stopped_by_person"):
        problems.append("pressing Stop did not stop the run")
    if record and (record.get("max_steps"), record.get("permission_mode")) != (job["max_steps"], "auto"):
        seen["start_problem"] = (f"the run does not have the page's settings: max steps {record.get('max_steps')} and "
                                 f"ask mode {record.get('permission_mode')}")
    if status:
        wanted, said = ENDINGS[status], ""
        end = time.monotonic() + ENDING_WAIT_S
        try:
            while time.monotonic() < end:
                said = read_text(page, "status")
                if wanted.lower() in said.lower() and not (status != "waiting_for_user" and find(page, "stop").is_visible()):
                    break
                page.wait_for_timeout(POLL_MS)
            else:
                problems.append(f'the run was saved as {status} but the page said "{said}" and not "{wanted}" '
                                "(or still offered Stop)")
            seen["steps_at_end"] = steps_shown(page)
            page.wait_for_timeout(1500)  # the ending stays in the video
        except PlaywrightError as exc:
            problems.append(f"the page stopped answering: {cut_text(str(exc), sys.maxsize).splitlines()[0][:150]}")
    seen["ending_problem"] = "; ".join(dict.fromkeys(problems)) or None


# -- one task -------------------------------------------------------------------------------------


def wait_for_server(base: str, server: subprocess.Popen) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + SERVER_START_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"operon serve exited {server.returncode} before it answered")
        try:
            with opener.open(f"{base}/health", timeout=3):
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"operon serve did not answer within {SERVER_START_S:.0f} s")


def stop_server(server: subprocess.Popen) -> None:
    """Ask the server to stop, so it closes its own browser, then make sure it is gone."""
    server.terminate()
    try:
        server.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait(timeout=10)


def save_video(video: Any, target: Path) -> None:
    """A recording that cannot be saved is said, and never costs the task its result."""
    from playwright.sync_api import Error as PlaywrightError

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        video.save_as(target)
    except PlaywrightError as exc:
        print(f"::warning::no video of the app page: {cut_text(str(exc), sys.maxsize).splitlines()[0][:200]}", flush=True)


def drive(job: dict[str, Any], *, server_command: list[str] | None = None) -> dict[str, Any]:
    """One task through the app. A failure to start the server or the driver's own browser raises: it is the
    setup's. What the page does or fails to do is in ``app_checks``."""
    from playwright.sync_api import sync_playwright

    work = Path(job["work"])
    if port_in_use(CDP_PORT):
        raise RuntimeError(f"port {CDP_PORT} is in use, so Operon's browser and its live view cannot start")
    key = secrets.token_urlsafe(24)
    env = {**os.environ, "API_KEYS": key, "OPERON_RUNTIME_ROOT": str(work / "runtime"),
           "OPERON_FRESH_LOOK": SHARED_SETTINGS["OPERON_FRESH_LOOK"]}  # KAN-537: as the report says
    keys = [env.get(name, "") for name in KEY_NAMES]
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log = work / "serve.log"
    # The server reads the nearest .env upwards over its own environment. This empty one stops the search, so a
    # checkout's .env never changes the task's settings, endpoint or key.
    (work / ".env").write_text("", encoding="utf-8")
    seen: dict[str, Any] = {"run_id": None, "timed_out": False, "frames": 0, "steps_while_working": False,
                            "picture_while_working": False, "steps_at_end": False, "start_problem": None,
                            "ending_problem": None, "saved_steps": 0}
    with log.open("w", encoding="utf-8") as out:
        server = subprocess.Popen(server_command or [sys.executable, "-m", "operon.cli", "serve", "--port", str(port)],
                                  env=env, cwd=work, stdout=out, stderr=subprocess.STDOUT)
    try:
        wait_for_server(base, server)
        with sync_playwright() as playwright:
            # The page's own browser needs no model key.
            browser = playwright.chromium.launch(
                headless=True, env={k: v for k, v in os.environ.items() if k not in KEY_NAMES})
            context = browser.new_context(viewport={"width": WIDTH, "height": HEIGHT},
                                          record_video_dir=str(work / "video"),
                                          record_video_size={"width": WIDTH, "height": HEIGHT})
            context.set_default_timeout(PAGE_TIMEOUT_MS)
            context.add_init_script(NOTE_PICTURES)
            page = context.new_page()
            try:
                follow(page, base, key, job, seen)
            finally:
                video = page.video
                context.close()  # the video is complete only now
                if video:
                    save_video(video, Path(job["video"]))
                browser.close()
    finally:
        try:
            stop_server(server)
        finally:
            said = clean_log(log, keys)
            print("=== operon serve ===")
            print(said, flush=True)
    return {"run_id": seen["run_id"], "timed_out": seen["timed_out"], "app_checks": judge(seen)}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    job = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    die_with_parent()
    result = drive(job)
    print(json.dumps(result["app_checks"]), flush=True)
    try:
        Path(job["result"]).write_text(json.dumps(result), encoding="utf-8")
    except OSError as exc:  # KAN-685: the paid result goes to drive_task in the output instead
        print(f"::warning::the result file could not be saved ({type(exc).__name__}); it follows", flush=True)
        print(f"{RESULT_LINE}{job['result_mark']} {json.dumps(result)}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
