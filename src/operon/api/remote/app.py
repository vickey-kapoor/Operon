"""The phone's port (KAN-557, RFC 0005): its own app with the few routes a phone needs, and nothing else.

Every request, the page included, needs the Tailscale login that ``tailscale serve`` attaches and an accepted
Host. Every API route but pairing also needs a device key. The main API key is not accepted here, and no route
takes a key from a cookie or the address. Answers are built field by field, never passed through whole."""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from operon.agent.loop import QuestionChangedError, StartUrlBlockedError, check_question
from operon.api import frontdoor, run_state
from operon.api.auth import _host_name, configured_allowed_hosts
from operon.api.dependencies import (
    checked_run_id,
    ensure_cdp_ready,
    test_safe_mode_enabled,
)
from operon.api.remote import pairing
from operon.api.remote.server import no_limit_reason
from operon.api.runtime import loops
from operon.core.answer_text import plain_answer
from operon.core.secret_text import error_for_api
from operon.core.settings import get_settings
from operon.models.common import MAX_INTENT_CHARS, RunTaskRequest, StrictModel
from operon.models.state import AgentState

logger = logging.getLogger(__name__)

PAGE_DIR = Path(__file__).parent / "page"
MAX_BODY_BYTES = 64 * 1024
WRONG_KEYS_PER_MINUTE = 10
RECENT_STEPS = 25
_HEADERS = {
    "content-security-policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src blob:; connect-src 'self'; "
        "form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
}


async def _slow_down(seconds: float) -> None:
    """The wait after a wrong code or key (patched in tests)."""
    await asyncio.sleep(seconds)


def _refusal(scope: dict[str, Any]) -> tuple[int, str] | None:
    """Why the request stops at the door, or None."""
    headers = scope.get("headers", [])

    def only(name: bytes) -> str | None:
        values = [value for key, value in headers if key == name]
        return values[0].decode("latin-1") if len(values) == 1 else None

    host = _host_name(only(b"host") or "")
    if not (host in configured_allowed_hosts() or host.endswith(".ts.net")):
        return 403, "Refused"
    wanted = get_settings().remote_user.lower()
    login = (only(b"tailscale-user-login") or "").strip().lower()
    if not wanted or not login or not hmac.compare_digest(login.encode("utf-8"), wanted.encode("utf-8")):
        return 403, "Refused"
    if scope.get("method") == "POST":
        length = only(b"content-length")
        if length is None or not length.isdigit() or any(key == b"transfer-encoding" for key, _ in headers):
            return 411, "Length required"
        if int(length) > MAX_BODY_BYTES:
            return 413, "Too large"
    return None


class _Door:
    """Outermost: the Host and Tailscale login checks on every path, and the security headers on every answer."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def with_headers(message) -> None:
            if message["type"] == "http.response.start":
                kept = [(k, v) for k, v in message.get("headers", []) if k.decode("latin-1").lower() not in _HEADERS]
                added = [(k.encode("latin-1"), v.encode("latin-1")) for k, v in _HEADERS.items()]
                message = {**message, "headers": kept + added}
            await send(message)

        refused = _refusal(scope)
        if refused is not None:
            logger.warning("remote: refused a request at the door (%s)", refused[0])
            await PlainTextResponse(refused[1], status_code=refused[0])(scope, receive, with_headers)
            return
        await self.app(scope, receive, with_headers)


async def _device(request: Request) -> None:
    """A paired device's key in ``Authorization: Bearer``. A right key is always let in, so wrong ones from
    anyone else cannot lock the phone out; wrong ones are slowed, and past the limit answered 429."""
    values = request.headers.getlist("authorization")
    if len(values) != 1 or not values[0].startswith("Bearer "):
        raise HTTPException(401, "Pair this phone first")
    wrong: deque[float] = request.app.state.wrong_keys
    now = time.monotonic()
    while wrong and now - wrong[0] > 60:
        wrong.popleft()
    if await _paired(pairing.check_device, values[0][len("Bearer "):]) is None:
        wrong.append(now)
        logger.warning("remote: refused a wrong device key")
        await _slow_down(1.0)
        if len(wrong) > WRONG_KEYS_PER_MINUTE:
            raise HTTPException(429, "Too many wrong keys; wait a minute")
        raise HTTPException(401, "Pair this phone first")


async def _paired(function, *args):
    """A pairing call off the event loop; a damaged or unreadable state refuses."""
    try:
        return await asyncio.to_thread(function, *args)
    except pairing.PairingError as exc:
        logger.error("remote: %s", exc)
        raise HTTPException(503, "Pairing is not readable on the PC; nothing is allowed") from None


class PairBody(StrictModel):
    code: str = Field(min_length=1, max_length=32)


class StartBody(StrictModel):
    intent: str = Field(min_length=1, max_length=MAX_INTENT_CHARS)
    start_url: str | None = Field(default=None, min_length=1, max_length=4096)
    permission_mode: Literal["risky", "ask"] = "risky"


class QuestionBody(StrictModel):
    # ``waiting.question`` from the status, so a yes or a no cannot land on a different pause.
    question: str = Field(min_length=1, max_length=64)


class DeclineBody(QuestionBody):
    note: str | None = Field(default=None, max_length=1000)


class AnswerBody(QuestionBody):
    text: str = Field(min_length=1, max_length=1000)


class MessageBody(StrictModel):
    note: str = Field(min_length=1, max_length=1000)


async def _phone_run(run_id: str) -> AgentState:
    """The run, only if it was started from a phone; any other is not found."""
    run_id = checked_run_id(run_id)
    record = await loops.get_agent_loop().run_store.get_run(run_id)
    if record is None or record.from_phone is not True:
        raise HTTPException(404, "Run not found")
    return record


def _pc_only(record: AgentState) -> str | None:
    """Why the phone may not say yes to this pause, or None: it types a saved secret, or a trust rule denies it."""
    pending = record.pending_approval
    if pending is None:
        return None
    if pending.uses_secret:
        return "This step types a saved secret: approve this on the PC."
    if pending.verdict == "deny":
        return "This step is blocked by a rule: approve this on the PC."
    return None


def _shown(text: str | None) -> str | None:
    """An answer without the model's markdown marks (KAN-622); None stays None."""
    return None if text is None else plain_answer(text)


async def _status_view(status: dict[str, Any]) -> dict[str, Any]:
    record = await _phone_run(status["run_id"])
    waiting = status["waiting"]
    if waiting is not None:
        waiting = {key: waiting.get(key) for key in ("kind", "gate", "reason", "question", "category", "verdict")}
        waiting["pc_only"] = _pc_only(record) is not None
        if until := status["waiting"].get("until"):  # KAN-634: when a give-up wait ends
            waiting["until"] = until
        if choices := status["waiting"].get("choices"):  # KAN-633: shown as text, no buttons on the phone
            waiting["choices"] = choices
    keys = (
        "run_id", "intent", "status", "outcome", "done", "over", "state", "state_label", "step_count",
        "max_steps", "permission_mode", "in_takeover",
    )
    return {
        **{key: status[key] for key in keys},
        "waiting": waiting,
        # KAN-635: what happened and what to do, sent only for a task that couldn't finish.
        # The phone shows no error text, so no sentence may point to it.
        **({"state_note": run_state.for_phone(status["state_note"])} if status["state"] == "couldnt_finish" else {}),
        "steps": [
            {
                "step": step["step"],
                "label": step.get("label"),
                "ok": step["ok"],
                "thought": step.get("thought"),
                "answer": _shown(step.get("answer")),
                "screenshot": bool(step.get("screenshot_url")),
            }
            for step in status["recent_steps"]
        ],
    }


def _report_view(report: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "run_id", "intent", "status", "outcome", "state_label", "summary", "final_message", "steps",
        "approvals", "takeovers", "duration_s", "cost_usd", "stop_reason", "failure_cause",
    )
    view = {key: report[key] for key in keys}
    # An executor's own detail may name a folder on the PC, so it is never the last word here, unless
    # the model wrote those words itself. Compared before the marks are taken off.
    said = view["final_message"]
    timeline = report["timeline"]
    if said in {step["detail"] for step in timeline} - {step.get(key) for step in timeline for key in ("text", "why")}:
        said = None
    view["final_message"] = _shown(said)
    return view


async def _call(function, run_id: str, *args, **kwargs) -> dict[str, Any]:
    try:
        return await function(run_id, *args, **kwargs)
    except frontdoor.FrontDoorError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


async def _act(function, run_id: str, *args, **kwargs) -> dict[str, Any]:
    return await _status_view(await _call(function, run_id, *args, **kwargs))


async def _same_question(record: AgentState, question: str) -> None:
    loop = loops.loop_for_run(record.run_id) or loops.get_agent_loop()
    try:
        check_question(loop, record, question)
    except QuestionChangedError as exc:
        raise HTTPException(409, error_for_api(exc)) from exc


def create_remote_app() -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.state.wrong_keys = deque(maxlen=WRONG_KEYS_PER_MINUTE + 1)
    app.add_middleware(_Door)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": "That request is not accepted"})

    @app.exception_handler(StarletteHTTPException)
    async def refused(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = 404 if exc.status_code == 405 else exc.status_code
        return JSONResponse(status_code=code, content={"detail": "Not Found" if code == 404 else exc.detail})

    @app.get("/")
    async def page() -> FileResponse:
        return FileResponse(PAGE_DIR / "index.html")

    @app.get("/remote.js")
    async def script() -> FileResponse:
        return FileResponse(PAGE_DIR / "remote.js", media_type="text/javascript")

    @app.get("/remote.css")
    async def style() -> FileResponse:
        return FileResponse(PAGE_DIR / "remote.css", media_type="text/css")

    @app.post("/api/pair")
    async def pair(body: PairBody) -> dict[str, Any]:
        device = await _paired(pairing.claim, body.code)
        if device is None:
            logger.warning("remote: refused a wrong or old pairing code")
            await _slow_down(1.0)
            raise HTTPException(401, "That code did not work. Run `operon remote pair` on the PC for a new one.")
        logger.info("remote: paired device %r", device.name)
        return {"token": device.token, "name": device.name, "expires": device.expires}

    paired = [Depends(_device)]
    run = "/api/runs/{run_id}"

    @app.get("/api/runs", dependencies=paired)
    async def list_runs() -> dict[str, Any]:
        root = frontdoor.runs_root()
        runs = await asyncio.to_thread(frontdoor.recent_runs, 20, root, from_phone=True)
        keys = ("run_id", "intent", "status", "outcome", "state_label", "done", "step_count", "updated_at")
        return {"runs": [{key: item[key] for key in keys} for item in runs]}

    @app.post("/api/runs", status_code=202, dependencies=paired)
    async def start(body: StartBody) -> dict[str, Any]:
        try:
            request = RunTaskRequest(
                intent=body.intent,
                start_url=body.start_url,
                permission_mode=body.permission_mode,  # always named: the server's default may be auto
                mode="observable",  # as a start on the PC, so the Run room can show it
                from_phone=True,
            )
        except ValueError:
            raise HTTPException(422, "That request is not accepted") from None
        uncapped = no_limit_reason(get_settings())  # again here: a later change must not give an uncapped run
        if uncapped is not None:
            logger.warning("remote: start refused: %s", uncapped)
            raise HTTPException(409, "Tasks from a phone need a dollar limit on the PC. Look at the PC.")
        if not await _paired(pairing.reserve_start):
            raise HTTPException(429, f"At most {pairing.STARTS_PER_DAY} tasks a day start from a phone")
        could_not = "Operon could not start that task. Look at the PC."
        try:
            test_mode = test_safe_mode_enabled()
            if not test_mode:
                await ensure_cdp_ready(mode="observable")
            response = await frontdoor.begin_run(request, "browser", auto_run=not test_mode)
        except frontdoor.FrontDoorError as exc:
            # Its words may name a folder on the PC, except the "all slots are busy" one.
            logger.warning("remote: start refused: %s", exc)
            raise HTTPException(exc.status, str(exc) if exc.status == 429 else could_not) from exc
        except StartUrlBlockedError as exc:
            raise HTTPException(400, error_for_api(exc)) from exc
        except Exception as exc:
            logger.exception("remote: start failed")
            raise HTTPException(500, could_not) from exc
        # KAN-697: the task has started, so a status that cannot be read is not "could not start".
        try:
            return await _status_view(await frontdoor.run_status(response.run_id, recent=RECENT_STEPS))
        except Exception:
            logger.exception("remote: started, but the status could not be read")
            return {"run_id": response.run_id}

    @app.get(run, dependencies=paired)
    async def status(run_id: str) -> dict[str, Any]:
        await _phone_run(run_id)
        return await _act(frontdoor.run_status, run_id, recent=RECENT_STEPS)

    @app.get(run + "/report", dependencies=paired)
    async def report(run_id: str) -> dict[str, Any]:
        await _phone_run(run_id)
        return _report_view(await _call(frontdoor.build_report, run_id))

    @app.get(run + "/steps/{step}/screenshot", dependencies=paired)
    async def screenshot(run_id: str, step: int) -> FileResponse:
        await _phone_run(run_id)
        try:
            image = await frontdoor.step_screenshot(run_id, step)
        except frontdoor.FrontDoorError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        if image is None:
            raise HTTPException(404, "Not Found")
        return FileResponse(image)

    @app.post(run + "/stop", dependencies=paired)
    async def stop(run_id: str) -> dict[str, Any]:
        await _phone_run(run_id)
        return await _act(frontdoor.stop, run_id, by_person=True)

    @app.post(run + "/pause", dependencies=paired)
    async def pause(run_id: str) -> dict[str, Any]:
        await _phone_run(run_id)
        return await _act(frontdoor.pause, run_id)

    @app.post(run + "/message", dependencies=paired)
    async def message(run_id: str, body: MessageBody) -> dict[str, Any]:
        await _phone_run(run_id)
        await _call(frontdoor.send_message, run_id, body.note)
        return {"ok": True}

    @app.post(run + "/answer", dependencies=paired)
    async def answer(run_id: str, body: AnswerBody) -> dict[str, Any]:
        await _phone_run(run_id)
        return await _act(frontdoor.answer, run_id, body.text, body.question)

    @app.post(run + "/end", dependencies=paired)
    async def end(run_id: str, body: QuestionBody) -> dict[str, Any]:
        await _phone_run(run_id)
        return await _act(frontdoor.end_gave_up, run_id, body.question)

    @app.post(run + "/approve", dependencies=paired)
    async def approve(run_id: str, body: QuestionBody) -> dict[str, Any]:
        record = await _phone_run(run_id)
        await _same_question(record, body.question)
        # The front door checks the question again, so the pause judged here is the one approved.
        refusal = _pc_only(record)
        if refusal is not None:
            raise HTTPException(409, refusal)
        return await _act(frontdoor.approve, run_id, question=body.question)

    @app.post(run + "/decline", dependencies=paired)
    async def decline(run_id: str, body: DeclineBody) -> dict[str, Any]:
        await _same_question(await _phone_run(run_id), body.question)
        return await _act(frontdoor.decline, run_id, body.note, body.question, same_question=True)

    return app
