"""The ``operon`` command (KAN-89).

    operon run "task"               run a task here, in this process, and print a report
    operon run --request "task"     send the task to a running API and follow it
    operon run --after RUN_ID "now also do this"   follow up on a run that has ended
    operon serve                    start the API

Both ``run`` forms start the task through the front door (``operon.api.frontdoor.begin_run``,
KAN-200), the same code as the API's /app/api routes, so permission modes, approvals, takeover and the report
behave the same everywhere. While a run waits for you, the terminal asks:
approve or decline a paused action, or hand back after a takeover. Press Ctrl+C
once to take over (the run pauses: no screenshots, no model calls); press it again
to quit. With ``--request`` the run keeps going on the server after you quit, and
the run can be followed through the API.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import ipaddress
import math
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from operon.core.settings import get_settings

_DEFAULT_API = "http://127.0.0.1:8080"
_EXIT = {"succeeded": 0, "failed": 1, "cancelled": 1}


# ── clients: one interface, in process or over HTTP ──────────────────────────


class LocalClient:
    """Runs the task in this process, through the same service the API uses."""

    def __init__(self) -> None:
        from operon.api import frontdoor

        self._fd = frontdoor

    async def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        # No page watches an in-process run, so its browser is an ordinary batch one.
        return await self._fd.start_task(self._fd.FrontDoorTask(**payload), live_view=False)

    async def status(self, run_id: str) -> dict[str, Any]:
        return await self._fd.run_status(run_id)

    async def resume_interrupted(self, run_id: str) -> dict[str, Any]:
        return await self._fd.resume_interrupted(run_id)

    async def interrupted(self) -> list[dict[str, Any]]:
        return self._fd.interrupted_runs()

    async def approve(
        self, run_id: str, plan: list[str] | None = None, question: str | None = None
    ) -> dict[str, Any]:
        return await self._fd.approve(run_id, plan, question)

    async def decline(self, run_id: str, note: str | None, question: str | None = None) -> dict[str, Any]:
        return await self._fd.decline(run_id, note, question)

    async def answer(self, run_id: str, text: str, question: str | None = None) -> dict[str, Any]:
        return await self._fd.answer(run_id, text, question)

    async def take_over(self, run_id: str) -> dict[str, Any]:
        return await self._fd.take_over(run_id)

    async def end(self, run_id: str, question: str | None = None) -> dict[str, Any]:
        return await self._fd.end_gave_up(run_id, question)

    async def hand_back(self, run_id: str, note: str | None) -> dict[str, Any]:
        return await self._fd.hand_back(run_id, note)

    async def stop(self, run_id: str) -> dict[str, Any]:
        return await self._fd.stop(run_id)

    async def report(self, run_id: str) -> dict[str, Any]:
        return await self._fd.build_report(run_id)

    def format_report(self, report: dict[str, Any]) -> str:
        return self._fd.format_report(report)

    async def close(self) -> None:
        # Release the browser and desktop resources the run opened, as the server does at shutdown.
        from operon.api.runtime.loops import close_built_runtime

        await close_built_runtime()
        await settle_subprocess_pipes()


async def settle_subprocess_pipes(delay_s: float = 0.25) -> None:
    """Give Windows a moment to close Playwright's driver pipes before the event loop ends.

    On Windows the proactor loop closes a stopped subprocess's pipes a few ticks later.
    When ``asyncio.run`` closes the loop first, their ``__del__`` prints a scary
    "Exception ignored ... I/O operation on closed pipe" traceback after an otherwise
    clean run. Other platforms close them at once, so this is a no-op there.
    """
    if sys.platform == "win32":
        await asyncio.sleep(delay_s)


DEFAULT_REQUEST_TIMEOUT_S = 30.0
START_MARGIN_S = 60.0


MAX_SERVER_BUDGET_S = 7200.0
HEALTH_TIMEOUT_S = 5.0


def start_request_timeout_s(server_budget_s: float | None = None) -> float:
    """How long the remote start request may take. The server may boot a billed machine inside it, and
    the client cannot know which environment or budgets the SERVER runs. So the wait follows the budget the
    server reports on ``/health`` (``start_budget_s``, 0 for a server that boots nothing, which keeps the
    plain 30 s); an older server reports none, and then the longest budget in this machine's own settings
    stands in. A budget is clamped to 2 hours. The margin is added only when there is a budget."""
    if server_budget_s is None:
        from operon.environments.registry import longest_start_budget_s

        server_budget_s = longest_start_budget_s()
    server_budget_s = min(server_budget_s, MAX_SERVER_BUDGET_S)
    return DEFAULT_REQUEST_TIMEOUT_S + (server_budget_s + START_MARGIN_S if server_budget_s > 0 else 0.0)


class ApiRefused(RuntimeError):
    """The API answered with an error status. ``run_id`` is the other run a refusal names (KAN-645)."""

    def __init__(self, message: str, status: int, run_id: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.run_id = run_id


class NoGoodAnswer(RuntimeError):
    """No good answer (KAN-439): a call that changes something may have gone through, or what was sent for a run
    did not arrive; a run whose status was lost may still be going, and one whose report was lost has finished."""


def _refusal(response: Any) -> tuple[Any, bool]:
    """The detail of an error response, and whether it is Operon's own words."""
    try:
        reply = response.json()
    except ValueError:
        return response.text, False
    if not isinstance(reply, dict):
        return response.text, False
    detail = reply.get("detail")
    return detail, isinstance(detail, str) and bool(detail)


def _named_run(response: Any) -> str | None:
    """The ``run_id`` beside an error's words; None when there is none."""
    try:
        run_id = response.json().get("run_id")
    except (ValueError, AttributeError):
        return None
    return run_id if isinstance(run_id, str) else None


def _words(exc: Exception) -> str:
    """An error's words, followed by the run a refusal names: the one that has the desktop (KAN-645)."""
    from operon.api.frontdoor import DesktopBusy

    run_id = exc.run_id if isinstance(exc, (ApiRefused, DesktopBusy)) else None
    return f"{exc} Run {run_id} has it." if run_id else str(exc)


def _run_id(path: str) -> str:
    """The run a ``/app/api/runs`` path is about; empty for a start or another path."""
    if not path.startswith("/app/api/runs"):
        return ""
    return path.removeprefix("/app/api/runs").strip("/").split("/")[0]


class RemoteClient:
    """Sends the task to a running Operon API (``--request``)."""

    def __init__(self, base_url: str, api_key: str | None, *, transport=None) -> None:
        import httpx

        headers = {"X-API-Key": api_key} if api_key else {}
        self._http_error = httpx.HTTPError
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(base_url=self.base_url, headers=headers, timeout=30.0, transport=transport)

    async def _call(
        self, method: str, path: str, body: dict[str, Any] | None = None, *, timeout: float | None = None
    ) -> dict[str, Any]:
        # KAN-439: nothing is retried here; a person decides, after looking.
        changes = method != "GET"
        # A run's status or report: losing one, however it was lost, says nothing about the run.
        watches = not changes and path.startswith("/app/api/runs/")
        try:
            if timeout is None:
                response = await self._http.request(method, path, json=body)
            else:
                response = await self._http.request(method, path, json=body, timeout=timeout)
        except self._http_error as exc:
            error = self._no_reply(method, path, exc)
            if error is None:
                raise
            raise error from exc
        if response.status_code >= 400:
            detail, said = _refusal(response)
            if (changes or watches) and response.status_code >= 500 and not said:
                raise NoGoodAnswer(self._no_good_answer(method, path))
            raise ApiRefused(
                f"{method} {path} -> {response.status_code}: {detail}", response.status_code, _named_run(response))
        try:
            reply = response.json()
        except ValueError as exc:
            if changes or watches:
                raise NoGoodAnswer(self._no_good_answer(method, path)) from exc
            raise
        if (changes or watches) and not isinstance(reply, dict):
            raise NoGoodAnswer(self._no_good_answer(method, path))
        return reply

    def _no_reply(self, method: str, path: str, exc: Exception) -> RuntimeError | None:
        """What to raise for a call that got no reply; None keeps httpx's own error."""
        from operon.environments.base import request_may_have_run

        run_id = _run_id(path)
        if method == "GET":
            if path.startswith("/app/api/runs/"):
                return NoGoodAnswer(self._no_good_answer(method, path))
        elif request_may_have_run(exc):
            return NoGoodAnswer(self._no_good_answer(method, path))
        elif run_id:
            return NoGoodAnswer(f"Could not reach Operon; what you sent did not arrive. Run {run_id} may still be "
                                f"going. Check it at {self.base_url}/app/runs/{run_id}.")
        # Some httpx errors carry no text, which would print as nothing.
        return None if str(exc) else RuntimeError(f"Could not reach Operon ({type(exc).__name__}).")

    def _no_good_answer(self, method: str, path: str) -> str:
        """What to tell the person, and where to look, when a call got no good answer."""
        run_id = _run_id(path)
        if path.endswith("/report"):  # asked for only once the run is done
            return (f"Run {run_id} has finished, but its report did not arrive. See it at "
                    f"{self.base_url}/app/runs/{run_id}.")
        if method == "GET":
            return (f"Lost contact with Operon; run {run_id} may still be going. Check it at "
                    f"{self.base_url}/app/runs/{run_id} before you start it again.")
        if not run_id:
            return (f"Operon gave no good answer; the run may have started. Check the run list at {self.base_url}/app "
                    "before you start it again.")
        return (f"Operon gave no good answer; what you sent may have arrived. Check the run at "
                f"{self.base_url}/app/runs/{run_id} before you send it again.")

    async def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        # A billed desktop environment boots inside this request (the server starts it on the first
        # desktop run), so the wait follows that environment's start budget, not the 30 s of a normal call.
        return await self._driving_call("POST", "/app/api/runs", payload)

    async def _driving_call(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """A call whose server route can boot the run environment (start, approve, decline, take over, hand back,
        resume interrupted): it waits for the server's start budget instead of the 30 s of a plain call.
        stop, status and report never start a machine and keep the short timeout."""
        return await self._call(method, path, body, timeout=start_request_timeout_s(await self._server_budget()))

    async def _server_budget(self) -> float | None:
        """The server's start budget from its ``/health``; None when it does not say (an older server)."""
        try:
            response = await self._http.get("/health", timeout=HEALTH_TIMEOUT_S)  # a hung server costs 5 s, not 30
            value = response.json().get("start_budget_s")
        except (ValueError, AttributeError, OSError, self._http_error):
            return None
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        number = float(value)
        # A server that sends nonsense (not finite, negative) is treated like one that sent nothing.
        return min(number, MAX_SERVER_BUDGET_S) if math.isfinite(number) and number >= 0 else None

    async def status(self, run_id: str) -> dict[str, Any]:
        return await self._call("GET", f"/app/api/runs/{run_id}")

    async def schedules(self) -> dict[str, Any]:
        return await self._call("GET", "/app/api/schedules")

    async def add_schedule(self, body: dict[str, Any]) -> dict[str, Any]:
        return await self._call("POST", "/app/api/schedules", body)

    async def remove_schedule(self, schedule_id: str) -> dict[str, Any]:
        return await self._call("DELETE", f"/app/api/schedules/{schedule_id}")

    async def resume_interrupted(self, run_id: str) -> dict[str, Any]:
        return await self._driving_call("POST", f"/app/api/runs/{run_id}/resume-interrupted")

    async def interrupted(self) -> list[dict[str, Any]]:
        return (await self._call("GET", "/app/api/interrupted"))["runs"]

    async def approve(
        self, run_id: str, plan: list[str] | None = None, question: str | None = None
    ) -> dict[str, Any]:
        # Only what there is, and no body for nothing: an older server takes none and refuses unknown fields.
        body = {key: value for key, value in (("plan", plan), ("question", question)) if value is not None}
        return await self._driving_call("POST", f"/app/api/runs/{run_id}/approve", body or None)

    async def decline(self, run_id: str, note: str | None, question: str | None = None) -> dict[str, Any]:
        body = {"note": note}
        if note and question is not None:  # only words name their question; an older server takes no such field
            body["question"] = question
        return await self._driving_call("POST", f"/app/api/runs/{run_id}/decline", body)

    async def answer(self, run_id: str, text: str, question: str | None = None) -> dict[str, Any]:
        body = {"text": text} if question is None else {"text": text, "question": question}
        return await self._driving_call("POST", f"/app/api/runs/{run_id}/answer", body)

    async def take_over(self, run_id: str) -> dict[str, Any]:
        return await self._driving_call("POST", f"/app/api/runs/{run_id}/takeover")

    async def end(self, run_id: str, question: str | None = None) -> dict[str, Any]:
        body = {} if question is None else {"question": question}
        return await self._driving_call("POST", f"/app/api/runs/{run_id}/end", body)

    async def hand_back(self, run_id: str, note: str | None) -> dict[str, Any]:
        return await self._driving_call("POST", f"/app/api/runs/{run_id}/handback", {"note": note})

    async def stop(self, run_id: str) -> dict[str, Any]:
        return await self._call("POST", f"/app/api/runs/{run_id}/stop")

    async def report(self, run_id: str) -> dict[str, Any]:
        return await self._call("GET", f"/app/api/runs/{run_id}/report")

    def format_report(self, report: dict[str, Any]) -> str:
        from operon.api.frontdoor import format_report

        return format_report(report)

    async def close(self) -> None:
        await self._http.aclose()


# ── driving a run from the terminal ───────────────────────────────────────────


class _Interrupts:
    """Ctrl+C: the first asks for a takeover, the second quits."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, signum, frame) -> None:  # signal handler signature
        self.count += 1
        if self.count >= 2:
            raise KeyboardInterrupt


_NOT_USED = "Not used: that was typed before a question was asked."
_TOO_SOON_S = 0.5  # nobody reads a question and answers it this fast
_clock = time.monotonic


class _Reader:
    """Every prompt of one ``drive()``, read by ``ask`` on a daemon thread of our own: the pool behind
    ``asyncio.to_thread`` is joined at exit, so a read nobody answers would hold the process (KAN-634). A line
    answers only the prompt that was shown when it was read. A prompt nobody waits for any more is left
    (``leave``): a line it took and did not use, and any read after it, is dropped, and the next prompt takes the
    open read over, so two reads never race. A line that such a read gets right after the new prompt was typed
    before it, so it is dropped too."""

    def __init__(self, ask: Callable[[str], str], out: Callable[[str], None]) -> None:
        self._ask, self._out = ask, out
        self._lock = threading.Lock()
        self._read: asyncio.Future[str] | None = None
        self._left = False
        self._took = False  # the thread holds a line for the prompt that was shown when it read it
        # When the prompt that took the open read over was shown, and its words.
        self._taken_over: tuple[float, str] | None = None

    def open(self, prompt: str) -> asyncio.Future[str]:
        """Show ``prompt``; the future gets the line typed after it."""
        with self._lock:
            take_over = self._left and self._read is not None and not self._read.done()
            self._left = False
            self._taken_over = (_clock(), prompt) if take_over else None
        if take_over and self._read is not None:
            self._out(prompt)
            return self._read
        return self._start(prompt)

    def leave(self) -> None:
        """The prompt shown last wants no answer any more."""
        with self._lock:
            self._left = True
            unused = self._took
            if unused:
                self._out(_NOT_USED)
        if unused:
            self._start("")  # lines typed since are dropped too, until the next prompt

    def _start(self, prompt: str) -> asyncio.Future[str]:
        read: concurrent.futures.Future[str] = concurrent.futures.Future()
        read.set_running_or_notify_cancel()  # a cancelled wait must not make the thread's result an error
        self._read = waiting = asyncio.wrap_future(read)
        waiting.add_done_callback(lambda done: done.cancelled() or done.exception())  # EOF after leave()
        with self._lock:
            self._took = False
        threading.Thread(target=self._run, args=(prompt, read), daemon=True).start()
        return waiting

    def _run(self, prompt: str, read: concurrent.futures.Future[str]) -> None:
        try:
            while True:
                line = self._ask(prompt)
                with self._lock:
                    # Also catches a line read before that prompt and not yet recorded.
                    soon = self._taken_over is not None and _clock() - self._taken_over[0] < _TOO_SOON_S
                    if not self._left and not soon:
                        self._took = True
                        break
                    self._out(_NOT_USED)
                    if not self._left and self._taken_over is not None:
                        self._out(self._taken_over[1])  # the question still waits for its answer
                prompt = ""
        except BaseException as exc:  # Ctrl+C and end of input reach whoever reads the line
            read.set_exception(exc)
        else:
            read.set_result(line)


def _terminal_input(prompt: str) -> str:
    # On Windows, Ctrl+C does not end this read as end of input: off the main thread CPython 3.14 starts the console
    # read again (winconsoleio.c), as it does under input(), and the handler runs on the main thread.
    """``input`` read through ``sys.stdin``: on a terminal the builtin holds a C lock while it waits, and a daemon
    thread left in it stops the process from exiting."""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line.removesuffix("\n")


def _reader(ask: Callable[[str], str] | _Reader) -> _Reader:
    return ask if isinstance(ask, _Reader) else _Reader(ask, print)


_MAX_AUTO_CONFIRMS = 10  # per run, so a model that keeps asking cannot loop forever


def _nothing_hidden(out: Callable[[str], None]) -> Callable[[str], None]:
    """``out`` with hidden characters written out (KAN-635): model, provider and page text can hold ESC or bidi
    characters that would rewrite the lines above them."""
    from operon.agent.pause_words import shown_lines

    return lambda line: out(shown_lines(line))


async def drive(
    client,
    payload: dict[str, Any],
    *,
    ask: Callable[[str], str],
    out: Callable[[str], None] = print,
    interactive: bool = True,
    poll_s: float = 1.0,
    interrupts: _Interrupts | None = None,
    leave_paused: bool = False,
    resume_run_id: str | None = None,
) -> tuple[int, dict[str, Any] | None]:
    """Start the task and follow it to the end, asking ``ask`` whenever it waits for you.

    Returns ``(exit_code, report)``: 0 succeeded, 1 failed or stopped, 2 left paused
    (a non-interactive terminal with ``leave_paused``, i.e. ``--request``)."""
    out = _nothing_hidden(out)
    reader = _Reader(ask, out)  # one for the whole run: see _Reader
    if resume_run_id is not None:
        status = await client.resume_interrupted(resume_run_id)
        run_id = status["run_id"]
        out(f"Run {run_id} resumed from step {status['step_count']}: {status['environment']}, "
            f"{status['permission_mode']} mode. Ctrl+C to take over.")
    else:
        status = await client.start(payload)
        run_id = status["run_id"]
        out(f"Run {run_id} started: {status['environment']}, {status['permission_mode']} mode. Ctrl+C to take over.")
    if status.get("limit_note"):  # KAN-624
        out(status["limit_note"])
    printed = 0
    auto_confirmed = 0
    while True:
        for step in status.get("recent_steps", []):
            if step["step"] > printed:
                mark = "" if step["ok"] else "  (failed)"
                line = step["action"]
                if step.get("action_type") == "stop" and step.get("text"):
                    from operon.core.answer_text import plain_answer

                    line = f'stop "{plain_answer(step["text"])[:80]}"'  # KAN-622: marks off, then the cut
                out(f"  {step['step']:>3}. {' '.join(line.split())}{mark}")  # one step, one line
                printed = step["step"]
        if status["done"]:
            break
        if interrupts is not None and interrupts.count == 1 and not status["in_takeover"]:
            interrupts.count = 0
            status = await client.take_over(run_id)
            continue
        waiting = status.get("waiting")
        if waiting is not None and waiting["kind"] == "asking":
            waiting = None  # KAN-473: the question is still being written, so follow the run until it is there
        unattended = "OPERON_AUTO_CONFIRM" if get_settings().auto_confirm else (
            "no terminal to ask" if not interactive and not leave_paused else "")
        if waiting is not None and waiting["kind"] == "gave_up" and unattended:
            # KAN-634: there is nothing to say yes to, so an unattended run ends as failed.
            out(f"Operon gave up and nobody is here to help ({unattended}): ending the task.")
            status = await _end(client, run_id, waiting, out)
            continue
        if (waiting is not None and waiting["kind"] in {"needs_you", "question"} and auto_confirmed < _MAX_AUTO_CONFIRMS
                and get_settings().auto_confirm):
            # OPERON_AUTO_CONFIRM (benchmark runs, nobody can click Resume): the model's own
            # "require confirmation" pause is answered yes, and its question gets no answer (KAN-575). Gates
            # ("approval") are never answered here.
            auto_confirmed += 1
            out(f"Auto-confirming (OPERON_AUTO_CONFIRM): {waiting['reason']}")
            status = await _approve(client, run_id, waiting, out)
            continue
        if waiting is not None:
            if not interactive:
                if leave_paused:
                    out(f"Waiting for you: {waiting['reason']}")
                    if waiting["kind"] == "gave_up":
                        out("Left paused: help it or end it through the API, or in the Run room.")
                    elif waiting["kind"] == "interrupted":  # KAN-558: a yes is refused until it is resumed
                        out(f"Left paused: resume it with `operon resume {run_id} --request`, or in the Run room.")
                    else:
                        out("Left paused: approve it through the API, or run again in a terminal.")
                    page = getattr(client, "base_url", None)
                    if page:
                        out(f"Run {run_id} is on {page}")
                    return 2, None
                out(f"Waiting for you, but there is no terminal to ask: {waiting['reason']}. Stopping.")
                status = await client.stop(run_id)
                continue
            status = await _answer(client, run_id, waiting, reader, out, status.get("plan"), poll_s=poll_s)
            continue
        await asyncio.sleep(poll_s)
        status = await client.status(run_id)
    report = await client.report(run_id)
    out("")
    out(client.format_report(report))
    return _EXIT.get(report["status"], 1), report


async def _approve(client, run_id: str, waiting: dict[str, Any], out) -> dict[str, Any]:
    """Say yes to the question in ``waiting``."""
    send = client.approve(run_id, question=waiting.get("question"))
    return await _answered(client, run_id, waiting, send, out)


async def _decline(client, run_id: str, note: str | None, waiting: dict[str, Any], out) -> dict[str, Any]:
    """Say no to the question in ``waiting``; words name the question they were written for."""
    if note is None:
        return await client.decline(run_id, None)
    send = client.decline(run_id, note, question=waiting.get("question"))
    return await _answered(client, run_id, waiting, send, out)


async def _answered(client, run_id: str, waiting: dict[str, Any], send, out) -> dict[str, Any]:
    """Send an answer. One refused because the run now asks something else is reported in one line, and the
    run goes on to be asked about that (KAN-473)."""
    from operon.api.frontdoor import FrontDoorError

    try:
        return await send
    except (FrontDoorError, ApiRefused) as exc:
        if exc.status != 409:
            raise
        status = await client.status(run_id)
        now = status.get("waiting")
        if now is not None and now.get("question") == waiting.get("question"):
            raise
        out(_words(exc))
        return status


_MAX_PLAN_STEPS = 8  # the server's limit (running_plan.MAX_STEPS)
_MAX_ANSWER = 1000  # the server's limit (frontdoor.MESSAGE_MAX)


async def _edit_plan(
    client, run_id: str, steps: list[str], ask, out, question: str | None = None
) -> dict[str, Any]:
    """Go through the plan step by step and start with the person's version (KAN-393)."""
    from operon.agent.pause_words import shown_lines
    from operon.api.frontdoor import FrontDoorError

    if not all(steps):
        out("The plan cannot be shown, so it cannot be edited.")
        return await client.status(run_id)
    lines: list[str] = []
    for number, text in enumerate(steps, 1):
        reply = (await _reader(ask).open(shown_lines(f"{number}. {text} (Enter keeps it, - removes it, or type a new step): ")
        )).strip()
        if reply != "-":
            lines.append(reply or text)
    while len(lines) < _MAX_PLAN_STEPS:
        reply = (await _reader(ask).open("Add a step (Enter to finish): ")).strip()
        if not reply:
            break
        lines.append(reply)
    try:
        return await client.approve(run_id, lines, question)
    except (FrontDoorError, ApiRefused) as exc:
        if exc.status not in {409, 422}:
            raise
        out(f"That plan was not accepted: {_words(exc)}")
        return await client.status(run_id)  # still waiting: the plan is asked about again


async def _answer_plan(
    client, run_id: str, waiting: dict[str, Any], ask, out, plan: dict[str, Any] | None
) -> dict[str, Any]:
    steps = [str(step["text"]) for step in (plan or {}).get("steps", [])]
    out(waiting["reason"])
    for number, text in enumerate(steps, 1):
        out(f"  {number}. {text}")
    reply = (await _reader(ask).open("[y] start / [e] edit / type what to change / [t] take over / [s] stop: "
    )).strip()
    low = reply.lower()
    if low in {"y", "yes", "", "ok", "continue"}:
        return await _approve(client, run_id, waiting, out)
    if low in {"e", "edit"}:
        return await _edit_plan(client, run_id, steps, ask, out, waiting.get("question"))
    if low in {"s", "stop"}:
        return await client.stop(run_id)
    if low in {"t", "take over", "takeover"}:
        return await client.take_over(run_id)
    return await _decline(client, run_id, None if low in {"n", "no"} else reply, waiting, out)


async def _answer(
    client, run_id: str, waiting: dict[str, Any], ask, out, plan: dict[str, Any] | None = None, *, poll_s: float = 1.0
) -> dict[str, Any]:
    kind = waiting["kind"]
    if kind == "plan":
        return await _answer_plan(client, run_id, waiting, ask, out, plan)
    if kind == "takeover":
        out("You are in control: Operon takes no screenshots and makes no model calls.")
        reply = (await _reader(ask).open("Press Enter to hand back (or type a note for Operon, or 's' to stop): ")).strip()
        if reply.lower() in {"s", "stop"}:
            return await client.stop(run_id)
        return await client.hand_back(run_id, reply or None)
    if kind == "question":
        return await _answer_question(client, run_id, waiting, ask, out)
    if kind == "gave_up":
        return await _answer_gave_up(client, run_id, waiting, ask, out, poll_s)
    if kind == "interrupted":  # KAN-558: only a resume answers it, and only when asked for
        out(waiting["reason"])
        reply = (await _reader(ask).open("[r] resume from the current screen / [s] stop: ")).strip().lower()
        if reply in {"r", "resume"}:
            return await _answered(client, run_id, waiting, client.resume_interrupted(run_id), out)
        if reply in {"s", "stop"}:
            return await client.stop(run_id)
        return await client.status(run_id)  # still interrupted: asked again
    # A gate's reason already says what it wants ("Approval needed ...", "Blocked by policy ...").
    out(waiting["reason"] if kind == "approval" else f"Operon needs you: {waiting['reason']}")
    reply = (await _reader(ask).open("[y] approve / [n] decline / type what to do instead / [t] take over / [s] stop: "
    )).strip()
    low = reply.lower()
    if low in {"y", "yes", "", "ok", "continue"}:
        return await _approve(client, run_id, waiting, out)
    if low in {"s", "stop"}:
        return await client.stop(run_id)
    if low in {"t", "take over", "takeover"}:
        return await client.take_over(run_id)
    return await _decline(client, run_id, None if low in {"n", "no"} else reply, waiting, out)


async def _answer_question(client, run_id: str, waiting: dict[str, Any], ask, out) -> dict[str, Any]:
    """The model's own question (KAN-575): words answer it, and nothing is approved."""
    out(f"Operon has a question: {waiting['reason']}")
    if waiting.get("choices"):  # KAN-633: shown to read, the person still types
        out(f"Possible answers: {' / '.join(waiting['choices'])}")
    out("Don't type a password or code here; use /take and type it on screen.")
    reply = (await _reader(ask).open("Type your answer / Enter to continue without one / /take to take over / /stop to stop: "
    )).strip()
    low = reply.lower()
    if not reply:
        return await _approve(client, run_id, waiting, out)
    if low == "/stop":  # slash words only: "s" or "stop" may be the answer itself
        return await client.stop(run_id)
    if low == "/take":
        return await client.take_over(run_id)
    if len(reply) > _MAX_ANSWER:
        out(f"An answer is at most {_MAX_ANSWER} characters.")
        return await client.status(run_id)  # still waiting: it is asked again
    send = client.answer(run_id, reply, question=waiting.get("question"))
    return await _answered(client, run_id, waiting, send, out)


async def _end(client, run_id: str, waiting: dict[str, Any], out) -> dict[str, Any]:
    return await _answered(client, run_id, waiting, client.end(run_id, waiting.get("question")), out)


async def _answer_gave_up(
    client, run_id: str, waiting: dict[str, Any], ask, out, poll_s: float
) -> dict[str, Any]:
    """Operon gave up and waits (KAN-634): words to try, a takeover, or the end. Nothing is approved."""
    out(f"Operon can't go on. {waiting['reason']}".rstrip())
    if until := waiting.get("until"):
        ends = datetime.fromisoformat(until).astimezone()
        out(f"If nobody helps, this task ends at {ends:%H:%M}.")
    reader = _reader(ask)
    read = reader.open("Type what to try / takeover / end: ")
    # The wait can end by itself, or be answered on the page or the phone, while the prompt is open.
    while not (await asyncio.wait([read], timeout=poll_s))[0]:
        status = await client.status(run_id)
        now = status.get("waiting")
        if status["done"] or now is None or now.get("question") != waiting.get("question"):
            reader.leave()
            out("\nOperon no longer waits for this answer.")
            return status
    reply = read.result().strip()
    low = reply.lower()
    if low in {"takeover", "take over", "/take"}:
        return await _answered(client, run_id, waiting, client.take_over(run_id), out)
    if low in {"end", "/end"}:
        return await _end(client, run_id, waiting, out)
    if low in {"stop", "/stop"}:
        return await client.stop(run_id)
    if len(reply) > _MAX_ANSWER:
        out(f"An answer is at most {_MAX_ANSWER} characters.")
    if not reply or len(reply) > _MAX_ANSWER:
        return await client.status(run_id)  # still waiting, or ended by now: the next look says which
    send = client.answer(run_id, reply, question=waiting.get("question"))
    return await _answered(client, run_id, waiting, send, out)


# ── commands ─────────────────────────────────────────────────────────────────


def _print_error(command: str, exc: Exception) -> None:
    """An API's or a provider's error text, with nothing hidden in it (KAN-635)."""
    from operon.agent.pause_words import shown_lines

    print(shown_lines(f"{command}: {_words(exc)}"), file=sys.stderr)


def _load_env() -> None:
    from dotenv import find_dotenv, load_dotenv

    from operon.core.paths import load_stored_keys, load_user_env, real_environment

    real = real_environment()
    load_dotenv(find_dotenv(usecwd=True), override=False)
    load_user_env()  # the optional per-user key file (~/.operon/operon.env), for a run with no .env here
    load_stored_keys(real)  # KAN-186: OS credential store beats both files, the real environment beats it


def _payload(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "intent": args.task,
        "environment": "desktop" if args.desktop else "browser",
        "max_steps": args.max_steps if args.max_steps is not None else 25,
    }
    if args.url:
        payload["start_url"] = args.url
    if args.mode:
        payload["permission_mode"] = args.mode
    if args.headless:
        payload["headless"] = True
    if getattr(args, "review_plan", False):
        payload["review_plan"] = True
    if getattr(args, "after", None):
        payload["follow_up_of"] = args.after
    if getattr(args, "model", None):
        payload["model"] = args.model
    return payload


def _api_answers(base_url: str) -> bool:
    """Whether an Operon API already answers at ``base_url``: its /health, or a key check on it."""
    import httpx

    try:
        return httpx.get(f"{base_url.rstrip('/')}/health", timeout=1.5).status_code in {200, 401, 403}
    except httpx.HTTPError:
        return False


def _checkpoint_client(args: argparse.Namespace, *, resume_id: str | None = None):
    """A client for the resume command (and `runs --request`), or None after printing why not.

    Locally only the explicit `resume <id>` marks anything, and only that run, and only when
    its owner process is gone; `runs` never writes."""
    if args.request:
        from operon.api.auth import client_api_key

        try:
            key = _resolve_api_key(args)
        except ValueError as exc:
            _print_error("operon", exc)
            return None
        return RemoteClient(args.api, key or client_api_key())
    if not get_settings().checkpoints:
        print("operon: checkpoints are off; set OPERON_CHECKPOINTS=on (and restart `operon serve`).", file=sys.stderr)
        return None
    if resume_id is not None:
        api = get_settings().api_url or _DEFAULT_API
        if _api_answers(api):
            print(f"operon resume: an Operon API is running at {api}; resuming here would put two processes on "
                  f"one run. Use `operon resume {resume_id} --request` instead.", file=sys.stderr)
            return None
        from operon.core.paths import runs_dir
        from operon.store.checkpoints import mark_interrupted_runs

        # Legacy runs (no owner file) count as dead after two minutes without a save.
        mark_interrupted_runs(runs_dir(), min_age_s=120.0, only=resume_id)
    return LocalClient()


async def _runs(args: argparse.Namespace) -> int:
    if args.request:
        client = _checkpoint_client(args)
        if client is None:
            return 2
        try:
            runs = await client.interrupted()
        except Exception as exc:  # an unreachable API ends the command
            _print_error("operon runs", exc)
            return 1
        finally:
            await client.close()
    else:
        if not get_settings().checkpoints:
            print("operon: checkpoints are off; set OPERON_CHECKPOINTS=on (and restart `operon serve`).", file=sys.stderr)
            return 1
        from operon.core.paths import runs_dir
        from operon.core.secret_text import intent_for_api
        from operon.store.checkpoints import find_interrupted

        # Read-only: what a scan would flag is worked out in memory, nothing is written.
        runs = [
            {"run_id": s.run_id, "intent": intent_for_api(s.intent),  # masked whole, before the cut below (KAN-504)
             "environment": s.environment or "browser", "step_count": s.step_count}
            for s in find_interrupted(runs_dir(), min_age_s=120.0)
        ]
    from operon.agent.pause_words import KEPT_JOINERS, show_hidden

    if not runs:
        print("No interrupted runs.")
        return 0
    for run in runs:
        intent = show_hidden(" ".join(str(run["intent"]).split())[:70], keep=KEPT_JOINERS)
        print(f"{run['run_id']}  {run['environment']:<7} step {run['step_count']:<3} {intent}")
    print("Resume one with: operon resume <run_id>")
    return 0


async def _resume(args: argparse.Namespace) -> int:
    client = _checkpoint_client(args, resume_id=args.run_id)
    if client is None:
        return 2 if args.request else 1  # a bad --api-key-file is a usage error, as in `run` and `runs`
    if not args.request:
        from operon.core.settings import startup_problems

        errors, _warnings = startup_problems()
        if errors:
            print("Invalid Operon configuration:\n  - " + "\n  - ".join(errors), file=sys.stderr)
            return 1
    interrupts = _Interrupts()
    previous = signal.signal(signal.SIGINT, interrupts)
    try:
        code, _ = await drive(
            client, {}, ask=_terminal_input, interactive=sys.stdin.isatty(), interrupts=interrupts,
            leave_paused=bool(args.request), resume_run_id=args.run_id,
        )
        return code
    except Exception as exc:  # a run that cannot resume ends the command
        _print_error("operon resume", exc)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous)
        await client.close()


async def _run(args: argparse.Namespace) -> int:
    if getattr(args, "env", None):
        if args.request:
            print("operon run: --env picks this machine's environment; the API you --request uses its own "
                  "OPERON_ENVIRONMENT.", file=sys.stderr)
            return 2
        os.environ["OPERON_ENVIRONMENT"] = args.env
    if getattr(args, "review_plan", False) and not args.request and not sys.stdin.isatty():
        print("operon run: --review-plan asks you about the plan, and there is no terminal to ask in. Run it in a "
              "terminal, or add --request to answer in the Run room of `operon serve`.", file=sys.stderr)
        return 2
    client: LocalClient | RemoteClient
    if args.request:
        from operon.api.auth import client_api_key

        try:
            key = _resolve_api_key(args)
        except ValueError as exc:
            _print_error("operon run", exc)
            return 2
        client = RemoteClient(args.api or get_settings().api_url or _DEFAULT_API, key or client_api_key())
    else:
        from operon.core.settings import startup_problems

        errors, warnings = startup_problems()
        for warning in warnings:
            print(f"operon run: setting warning: {warning}", file=sys.stderr)
        if errors:
            print("Invalid Operon configuration:\n  - " + "\n  - ".join(errors), file=sys.stderr)
            return 1
        from operon.store.cleanup import retention_sweep

        # KAN-552: without `operon serve` nothing else expires old screens.
        retention_sweep(get_settings(), keep_run_folders=True)
        client = LocalClient()
    interrupts = _Interrupts()
    previous = signal.signal(signal.SIGINT, interrupts)
    try:
        payload = _payload(args)
        if getattr(args, "after", None) and not args.desktop:
            # A follow-up runs where the earlier run did.
            payload["environment"] = (await client.status(args.after))["environment"]
        code, _ = await drive(
            client,
            payload,
            ask=_terminal_input,
            interactive=sys.stdin.isatty(),
            interrupts=interrupts,
            leave_paused=bool(args.request),
        )
        return code
    except Exception as exc:  # a refused task or an unreachable API ends the command
        _print_error("operon run", exc)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous)
        await client.close()


def _run_entry(args: argparse.Namespace) -> int:
    if not args.task:
        print("operon run: give a task", file=sys.stderr)
        return 2
    return asyncio.run(_run(args))


def _is_loopback(host: str) -> bool:
    return host.strip().lower() in {"127.0.0.1", "localhost", "::1"}


def _display_host(host: str) -> str:
    host = host.strip().strip("[]")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host or "127.0.0.1"
    if address.is_unspecified:
        return "127.0.0.1"
    return f"[{host}]" if address.version == 6 else host


def _load_server_env() -> None:
    """The server's create_app() reloads .env with override=True; do the same first, so the checks
    that follow judge the configuration the server will actually run with (shared by `serve` and `app`)."""
    from dotenv import find_dotenv, load_dotenv

    from operon.core.paths import load_stored_keys, load_user_env, real_environment

    real = real_environment()
    load_dotenv(find_dotenv(usecwd=True), override=True)
    load_user_env()  # as create_app() does next; never overrides
    load_stored_keys(real)  # KAN-186, as create_app() does


def _configure_server_logging(log_level: str = "info") -> None:
    """The operon logger level and format `operon serve` uses, so per-run operon.log files hold the same lines."""
    import logging

    level = log_level.upper()
    from operon.core.run_logging import ensure_installed

    ensure_installed()  # KAN-257: every record gets run_tag, which the format below shows
    logging.basicConfig(level=level, format="%(levelname)s:%(name)s:%(run_tag)s%(message)s")
    logging.getLogger("operon").setLevel(level)


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from operon.api.auth import api_key_file, auth_disabled, local_api_key

    _load_server_env()
    if not _is_loopback(args.host):
        if not args.allow_remote:
            print(
                f"operon serve: refusing to listen on {args.host}; this API can drive your computer. "
                "Pass --allow-remote to allow it.",
                file=sys.stderr,
            )
            return 2
        if auth_disabled() and not get_settings().api_keys:
            print(
                f"operon serve: refusing to listen on {args.host} with authentication off; "
                "set API_KEYS or unset OPERON_ALLOW_UNAUTHENTICATED.",
                file=sys.stderr,
            )
            return 2
        print(f"operon serve: warning: listening on {args.host}; anyone who can reach this port and has the API key can drive this computer.", file=sys.stderr)
    print(f"API: http://{_display_host(args.host)}:{args.port}")
    if get_settings().api_keys:
        print("API key: from API_KEYS")
    elif not auth_disabled():
        local_api_key()  # creates the file
        print(f"API key file: {api_key_file()}")
    else:
        print("Authentication is off")
    _configure_server_logging(args.log_level)
    from operon.core.runtime import current_runtime

    current_runtime().api_port = args.port  # KAN-557: the phone port must not take it
    uvicorn.run("operon.api.server:app", host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _open(args: argparse.Namespace) -> int:
    """Open the Run room in the default browser (KAN-389). The key goes in the URL fragment, which the
    page removes at once; this command never prints the key or the full address."""
    import webbrowser
    from urllib.parse import quote

    from operon.api.auth import client_api_key

    base = (args.url or get_settings().api_url or _DEFAULT_API).rstrip("/")
    from operon.api.auth import _LOOPBACK_HOSTS
    from operon.core.urls import transport_host

    # The key goes in the address, so only a loopback http(s) address is ever opened: a foreign page
    # there (or one that answers 401 like Operon) could read it. Checked before any request.
    if transport_host(base) not in _LOOPBACK_HOSTS:
        print("operon open: only a loopback address (localhost, 127.0.0.1 or ::1, over http or https) is opened, "
              "because the page receives your API key.", file=sys.stderr)
        return 1
    if not _api_answers(base):
        print(f"operon open: no API answers at {base}. Start it with `operon serve` first.", file=sys.stderr)
        return 1
    path = f"/app/runs/{quote(args.run, safe='')}" if args.run else "/app"
    key = client_api_key()
    target = f"{base}{path}" + (f"#key={quote(key, safe='')}" if key else "")
    if not webbrowser.open(target):
        print(f"operon open: could not start a browser. Open {base}{path} yourself.", file=sys.stderr)
        return 1
    print(f"Opening the Run room at {base}/app")
    return 0


def _app(args: argparse.Namespace) -> int:
    from operon import app_window

    return app_window.command(args)


def _resolve_api_key(args: argparse.Namespace) -> str | None:
    """--api-key wins; else the contents of --api-key-file; raises ValueError when that file is unusable."""
    if args.api_key or not getattr(args, "api_key_file", None):
        return args.api_key
    try:
        key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"cannot read --api-key-file {args.api_key_file}: {exc.strerror or exc}") from exc
    if not key:
        raise ValueError(f"--api-key-file {args.api_key_file} is empty")
    return key


def build_parser() -> argparse.ArgumentParser:
    from operon import __version__

    parser = argparse.ArgumentParser(prog="operon", description="Operon, a vision-first computer-use agent.")
    parser.add_argument("--version", action="version", version=f"operon {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a task and print a report")
    run.add_argument("task", nargs="?", default=None, help="what Operon should do, in plain words")
    run.add_argument("--request", action="store_true", help="send the task to a running API instead of running it here")
    run.add_argument("--api", default=None, help=f"API address for --request (default $OPERON_API_URL or {_DEFAULT_API})")
    run.add_argument("--api-key", default=None, help="API key for --request (default: API_KEYS, else .var/api-key)")
    run.add_argument("--api-key-file", default=None, help="file holding the API key for --request (used when --api-key is not given)")
    run.add_argument("--after", metavar="RUN_ID", default=None,
                     help="follow up on this ended run: Operon is told what it did, then does the new task")
    run.add_argument("--model", metavar="ID", default=None,
                     help="Gemini, Claude or GPT model for this task, from /app/api/defaults (default: the configured one, "
                          "or with --after the earlier run's)")
    run.add_argument("--desktop", action="store_true", help="run on the desktop instead of in the browser")
    run.add_argument("--env", default=None, help="desktop run environment (default $OPERON_ENVIRONMENT, else live; see `operon envs`)")
    run.add_argument("--url", default=None, help="page to open first (browser)")
    run.add_argument("--mode", choices=["ask", "risky", "auto"], default=None, help="permission mode (default $OPERON_PERMISSION_MODE, else risky)")
    run.add_argument("--max-steps", type=int, default=None, help="step limit (default 25)")
    run.add_argument("--headless", action="store_true", help="hide the browser window")
    run.add_argument("--review-plan", action="store_true", help="see and edit the plan before the first action")
    run.set_defaults(func=_run_entry)

    for name, text in (("runs", "list runs a restart interrupted (OPERON_CHECKPOINTS)"),
                       ("resume", "continue an interrupted run from the current screen (OPERON_CHECKPOINTS)")):
        cp = sub.add_parser(name, help=text)
        if name == "runs":
            cp.add_argument("--interrupted", action="store_true", required=True, help="list the interrupted runs")
        else:
            cp.add_argument("run_id", help="the run to continue (see `operon runs --interrupted`)")
        cp.add_argument("--request", action="store_true", help="ask a running API instead of this process")
        cp.add_argument("--api", default=get_settings().api_url or _DEFAULT_API, help=f"API address for --request (default $OPERON_API_URL or {_DEFAULT_API})")
        cp.add_argument("--api-key", default=None, help="API key for --request (default: API_KEYS, else .var/api-key)")
        cp.add_argument("--api-key-file", default=None, help="file holding the API key for --request (used when --api-key is not given)")
        cp.set_defaults(func=(lambda a: asyncio.run(_runs(a))) if name == "runs" else (lambda a: asyncio.run(_resume(a))))

    serve = sub.add_parser("serve", help="start the API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--log-level", choices=("debug", "info", "warning", "error", "critical"), default="info")
    serve.add_argument("--allow-remote", action="store_true", help="allow a non-loopback --host; this exposes the API beyond this machine")
    serve.set_defaults(func=_serve)

    open_cmd = sub.add_parser("open", help="open the Run room (start and watch a run) in your browser")
    open_cmd.add_argument("--run", default=None, help="open this run's page")
    open_cmd.add_argument("--url", default=None, help=f"API address (default $OPERON_API_URL or {_DEFAULT_API})")
    open_cmd.set_defaults(func=_open)

    app_cmd = sub.add_parser("app", help="open the Run room in its own window (needs the app extra; KAN-405)")
    app_cmd.add_argument("--port", type=int, default=None, help="loopback port for the server (default: 8766, or a free one when that is taken)")
    app_cmd.add_argument("--start-with-windows", choices=("on", "off"), default=None,
                         help="start Operon's window when you sign in to Windows (Windows only); changes only that setting and exits")
    app_cmd.set_defaults(func=_app)

    from operon import (
        browser_profile_command,
        keys_command,
        remote_command,
        schedule_command,
        secrets_command,
    )
    from operon.environments import cli as environments_cli
    from operon.environments import guest

    secrets_command.add_parser(sub)
    keys_command.add_parser(sub)
    browser_profile_command.add_parser(sub)
    remote_command.add_parser(sub)
    schedule_command.add_parser(sub)
    environments_cli.add_parser(sub)
    guest.add_parser(sub)
    return parser


def quiet_closed_pipe_noise() -> None:
    """Drop the "I/O operation on closed pipe" noise Windows prints at exit after a clean run.

    Playwright's driver pipes can outlive the event loop on Windows; when Python later
    garbage-collects their transports, ``__del__`` tries to print the closed pipe and
    raises, and Python reports it as "Exception ignored ...". Nothing is lost, so only
    that one message is dropped; every other unraisable error still prints.
    """
    previous = sys.unraisablehook

    def hook(unraisable) -> None:
        exc = unraisable.exc_value
        if isinstance(exc, ValueError) and "closed pipe" in str(exc):
            return
        previous(unraisable)

    sys.unraisablehook = hook


def _console_logging(command: str) -> None:
    """Keep library log lines out of `operon run` output: errors only, unless logging is set up."""
    import logging

    if command != "serve" and not logging.getLogger().handlers:
        from operon.core.run_logging import ensure_installed, mask_console_handlers

        ensure_installed()  # KAN-257: every record gets run_tag, as for `operon serve`
        logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(run_tag)s%(message)s")
        mask_console_handlers()
        if command in ("run", "resume"):
            _keep_run_log_warnings()


def _keep_run_log_warnings() -> None:
    """KAN-544: operon's loggers pass warnings on to each run's operon.log; the console still shows errors only."""
    import logging

    def console(record: logging.LogRecord) -> bool:
        ours = record.name == "operon" or record.name.startswith("operon.")
        return not ours or record.levelno >= logging.ERROR

    for handler in logging.getLogger().handlers:
        handler.addFilter(console)
    logging.getLogger("operon").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    _load_env()
    if sys.platform == "win32":
        quiet_closed_pipe_noise()
    args = build_parser().parse_args(argv)
    _console_logging(args.command)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\nQuit.", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
