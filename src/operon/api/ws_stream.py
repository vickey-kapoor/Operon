"""WebSocket streaming endpoint.

Publishes step events (JSON text frames) and screenshot frames (binary JPEG)
to all connected observable clients.

Usage from route handlers:
    from operon.api import ws_stream
    ws_stream.publish_event({"type": "step", ...})
    ws_stream.publish_frame(jpeg_bytes)
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from contextlib import suppress
from typing import Any

import anyio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from operon.agent import control as _control
from operon.browser.manager import NO_LIVE_PAGE_MESSAGE, NoLivePageError
from operon.core.runtime import StreamState, current_runtime
from operon.core.secret_text import error_for_api, mask_for_api
from operon.models.common import RunStatus

router = APIRouter()
logger = logging.getLogger(__name__)

# What the stream serves from (subscriber queues, executors, the active run, the
# CDP browser manager) lives on the process runtime (KAN-156): ``_stream()``.
# Confidence threshold and override hints live in
# operon.agent.control, which the loop reads; this module only writes them.


def _stream() -> StreamState:
    return current_runtime().stream


def set_executor(executor: Any) -> None:
    """The browser loop's executor, for live frames when no CDP screencast runs."""
    _stream().browser_executor = executor


def set_desktop_executor(executor: Any) -> None:
    """The desktop loop's executor. Only one with a ``live_frame_png`` hook (the Linux
    desktop executor) streams; a Windows desktop shows step screenshots instead."""
    _stream().desktop_executor = executor


def set_active_run(run_id: str | None, loop: Any = None) -> None:
    """The run on screen and the loop (browser or desktop) that owns it. Control
    messages go to that loop; the browser loop is the fallback for callers that
    don't say which loop started the run."""
    stream = _stream()
    stream.active_run_id = run_id
    stream.active_loop = loop if run_id is not None else None
    if run_id is not None:
        stream.loops[run_id] = loop


def _held_record(run_id: str, loop: Any) -> Any:
    """The run's record from the store's memory, or None: no await between this read and the screen."""
    held_runs = getattr(getattr(loop, "run_store", None), "held_runs", None)
    return next((r for r in held_runs() if r.run_id == run_id), None) if held_runs is not None else None


def _has_ended(record: Any) -> bool:
    return record is not None and record.status in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}


def show_run(run_id: str, loop: Any) -> None:
    """Put a run that goes on back on screen (KAN-490). An ended run is refused."""
    stream = _stream()
    if _has_ended(_held_record(run_id, loop)):
        return
    if stream.active_run_id == run_id and stream.active_loop is loop:
        return
    set_active_run(run_id, loop=loop)
    publish_event({"type": "run_on_screen", "run_id": run_id})


def run_ended(run_id: str) -> None:
    """Forget an ended run. A screen left empty goes to the only run still going (KAN-490)."""
    stream = _stream()
    stream.loops.pop(run_id, None)
    if stream.active_run_id == run_id:
        set_active_run(None)
    if stream.active_run_id is not None:
        return
    going: list[str] = []
    waiting: list[str] = []
    for each, loop in list(stream.loops.items()):
        record = _held_record(each, loop)
        if record is None:
            continue
        if _has_ended(record):
            del stream.loops[each]
        elif record.status is RunStatus.WAITING_FOR_USER:
            waiting.append(each)
        else:
            going.append(each)
    choice = going or waiting
    if len(choice) == 1:
        show_run(choice[0], stream.loops[choice[0]])


def active_run_id() -> str | None:
    return _stream().active_run_id


def _control_loop() -> Any:
    stream = _stream()
    return stream.active_loop if stream.active_loop is not None else current_runtime().browser_loop


async def _active_run_in_takeover() -> bool:
    """Whether input over the live connection cannot fight a run: the run on screen is under the
    person's control or not stepping. With none marked on screen (several runs still going when the
    one on screen ended), that must hold for every run open in the shared browser (KAN-616)."""
    loop = _control_loop()
    run_id = _stream().active_run_id
    if loop is None:
        return True  # No run to fight with: the live view is just a browser.
    if run_id is not None:
        run_ids = [run_id]
    else:
        # Every run with a session on the shared browser's executor.
        run_ids = list(getattr(_unwrapped(_stream().browser_executor), "_sessions", ()))
    try:
        records = [await loop.run_store.get_run(each) for each in run_ids]
    except Exception:  # refuse on doubt
        return False
    return all(
        record is None
        or bool(getattr(record, "in_takeover", False))
        or record.status.value not in {"pending", "running"}
        for record in records
    )


def set_browser_manager(manager: Any) -> None:
    _stream().browser_manager = manager


def set_agent_loop(loop: Any) -> None:
    """The browser agent loop (control messages fall back to it)."""
    current_runtime().browser_loop = loop


set_confidence_threshold = _control.set_confidence_threshold
get_confidence_threshold = _control.get_confidence_threshold
consume_override_hint = _control.consume_override_hint


def _unwrapped(executor: Any) -> Any:
    """The executor itself, not the tool wrapper around it (``executor/tools.py``)."""
    from operon.executor.tools import ToolExecutor

    return executor.inner if isinstance(executor, ToolExecutor) else executor


def _run_executor() -> Any:
    """The executor of the run on screen: its loop's own, else the shared browser executor."""
    stream = _stream()
    own = getattr(stream.active_loop, "executor", None)
    return _unwrapped(own) if own is not None else stream.browser_executor


def _live_page_is_on_screen() -> bool:
    """Whether the browser manager's page belongs to the run on screen (KAN-614). It shows the
    shared browser executor's page: not a parallel or desktop run's, and not an earlier run's
    that is still open before the run on screen has opened its own."""
    stream = _stream()
    run_id = stream.active_run_id
    if run_id is None:
        return True  # No run on screen: the live view is just a browser.
    executor, shared = _run_executor(), stream.browser_executor
    if executor is not None and shared is not None and executor is not shared:
        return False
    may_show = getattr(executor, "live_view_may_show", None)
    return may_show is None or may_show(run_id)


def publish_event(event: dict[str, Any]) -> None:
    """Fan out a JSON step event to all connected WS clients."""
    for q in _stream().subscribers:
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass  # slow client — drop rather than block


def publish_frame(jpeg_bytes: bytes) -> None:
    """Fan out a raw JPEG frame of the manager's live page to all connected WS clients,
    unless another run is on screen."""
    if not _live_page_is_on_screen():
        return
    for q in _stream().subscribers:
        try:
            q.put_nowait(jpeg_bytes)
        except asyncio.QueueFull:
            pass


async def _sender(ws: WebSocket, q: asyncio.Queue) -> None:
    while True:
        item = await q.get()
        if item is None:
            return
        if isinstance(item, bytes):
            await ws.send_bytes(item)
        else:
            await ws.send_text(json.dumps(item))


def _message_type(msg: Any) -> str:
    """A control message's ``type`` as a log or a reply may show it: it is the client's own text (KAN-430)."""
    kind = msg.get("type") if isinstance(msg, dict) else None
    shown = mask_for_api(kind) if isinstance(kind, str) and len(kind) <= 40 else None
    return shown or "unparsed"


async def _receiver(ws: WebSocket, scope: str = "control") -> None:
    """Consume control messages from observable clients. A ``view`` client only watches."""
    async for raw in ws.iter_text():
        msg: Any = None
        try:
            msg = json.loads(raw)
            if scope != "control":
                publish_event({"type": "control_ack", "action": _message_type(msg), "error": "view-only stream"})
                continue
            await _handle_control(msg)
        except Exception as exc:
            # One bad message must not drop the connection, but it must not vanish either. The message
            # and the exception's text can hold a typed hint or password, so neither is logged (KAN-430).
            logger.warning(
                "ignoring WebSocket control message that failed: type=%r, error=%s",
                _message_type(msg),
                type(exc).__name__,
            )


async def _resume_run(loop: Any, run_id: str, *, approve_gated_action: bool = True, question: str | None = None) -> None:
    # Local import: runtime.tasks imports this module at load time.
    from operon.api.runtime.tasks import resume_and_schedule
    await resume_and_schedule(loop, run_id, approve_gated_action=approve_gated_action, question=question)


_SAY_WHICH_RUN = "say which run you mean: send its run_id"
_NOT_ON_SCREEN = "that run is not on screen, so nothing was done"


def _wrong_run(msg: dict) -> str | None:
    """Why a message that acts on a run does nothing (KAN-490): it must name the run on screen. The reason
    never repeats what the client sent."""
    named = msg.get("run_id")
    if not isinstance(named, str) or not named:
        return _SAY_WHICH_RUN
    return None if named == _stream().active_run_id else _NOT_ON_SCREEN


async def _input_to_run_page(msg: dict) -> None:
    """Send input to the page of the run on screen. Its picture is then that page's own
    screenshots (``_frame_pusher``). A desktop run takes input on the HTTP route only."""
    stream = _stream()
    run_id = stream.active_run_id
    executor = _run_executor()
    send = getattr(executor, "user_input", None)
    if run_id is None or send is None or executor is _unwrapped(stream.desktop_executor):
        raise NoLivePageError(NO_LIVE_PAGE_MESSAGE)
    input_type = msg.get("input_type", "click")
    if input_type in ("click", "dblclick") and msg.get("button", "left") != "left":
        raise ValueError("Only the left button can be used on this run's picture.")
    delivered = await send(
        run_id,
        input_type=input_type,
        x_ratio=float(msg.get("x_ratio", 0.0)),
        y_ratio=float(msg.get("y_ratio", 0.0)),
        text=msg.get("text", ""),
        key=msg.get("key", ""),
        delta_y=int(msg.get("delta_y", 300)),
    )
    if not delivered:  # it has no open page
        raise NoLivePageError(NO_LIVE_PAGE_MESSAGE)


async def _handle_control(msg: dict) -> None:
    msg_type = msg.get("type")

    if msg_type == "inject_input":
        # Frontend → real browser input via BrowserManager. While a run is steering
        # the browser, only a person who took control may type into it (as on the
        # HTTP input route).
        on_screen = _stream().active_run_id
        if not await _active_run_in_takeover():
            publish_event({"type": "control_ack", "action": "inject_input", "error": "take control of the run first"})
            return
        # Checked after the await above, so the screen cannot change between this and the send.
        if _stream().active_run_id != on_screen or ("run_id" in msg and msg["run_id"] != on_screen):
            publish_event({"type": "control_ack", "action": "inject_input", "error": _NOT_ON_SCREEN})
            return
        stream = _stream()
        manager = stream.browser_manager
        try:
            if manager is not None and manager.showing_live_page and _live_page_is_on_screen():
                await manager.inject_input(
                    x_ratio=float(msg.get("x_ratio", 0.0)),
                    y_ratio=float(msg.get("y_ratio", 0.0)),
                    input_type=msg.get("input_type", "click"),
                    text=msg.get("text", ""),
                    key=msg.get("key", ""),
                    button=msg.get("button", "left"),
                    delta_y=int(msg.get("delta_y", 300)),
                )
            else:
                await _input_to_run_page(msg)
        except (NoLivePageError, ValueError) as exc:  # say so: the person must not think it went through
            publish_event({"type": "control_ack", "action": "inject_input", "error": error_for_api(exc)})
            if not isinstance(exc, NoLivePageError):
                return
            refollow = getattr(_run_executor(), "refollow_live_view", None)
            if refollow is not None and stream.active_run_id is not None:
                refollow(stream.active_run_id)  # so that trying again works

    elif msg_type == "set_confidence_threshold":
        raw = float(msg.get("threshold", 0.0))
        if not math.isfinite(raw):
            publish_event({"type": "control_ack", "action": "set_confidence_threshold", "error": "threshold must be a number"})
            return
        threshold = set_confidence_threshold(raw)
        publish_event({"type": "control_ack", "action": "set_confidence_threshold", "threshold": threshold})

    elif msg_type == "pause":
        # Pause the run for real: the auto-run loop stops at the next step
        # boundary, and a step in flight ends paused instead of RUNNING.
        if refusal := _wrong_run(msg):
            publish_event({"type": "control_ack", "action": "pause", "error": refusal})
            return
        run_id, loop = msg["run_id"], _control_loop()
        ack = {"type": "control_ack", "action": "pause", "run_id": run_id}
        if loop is None:
            publish_event({**ack, "error": "no active run"})
            return
        try:
            run = await loop.pause_run(run_id)
        except Exception as exc:
            publish_event({**ack, "error": error_for_api(exc)})
            return
        publish_event({**ack, "status": run.status.value})

    elif msg_type == "resume":
        # Resume a HITL-paused run from the UI "Proceed" button.
        if refusal := _wrong_run(msg):
            publish_event({"type": "control_ack", "action": "resume", "error": refusal})
            return
        run_id, loop = msg["run_id"], _control_loop()
        ack = {"type": "control_ack", "action": "resume", "run_id": run_id}
        if loop is None:
            publish_event({**ack, "error": "no active run"})
            return
        try:
            question = msg.get("question")
            await _resume_run(loop, run_id, question=question if isinstance(question, str) else None)
            publish_event(ack)
        except Exception as exc:
            publish_event({**ack, "error": error_for_api(exc)})

    elif msg_type == "override":
        # Store the correction hint and resume the paused run in one shot.
        hint = msg.get("hint", "").strip()
        ack = {"type": "control_ack", "action": "override"}
        if refusal := _wrong_run(msg):
            publish_event({**ack, "hint": mask_for_api(hint), "error": refusal})
            return
        run_id, loop = msg["run_id"], _control_loop()
        ack["run_id"] = run_id
        if loop is not None:
            try:
                record = await loop.run_store.get_run(run_id)
                async with _control.attempt_while_waiting(loop.run_store, run_id, record, hint or None):
                    # A correction, not an approval: the paused action stays gated.
                    await _resume_run(loop, run_id, approve_gated_action=False)
            except BaseException as exc:  # CancelledError restores, then re-raises
                if not isinstance(exc, Exception):
                    raise
                publish_event({**ack, "hint": mask_for_api(hint), "error": error_for_api(exc)})
                return
        else:
            # No loop to resume (the hint is stored for the next step). An empty hint clears one.
            _control.set_override_hint(run_id, hint)
        publish_event({**ack, "hint": mask_for_api(hint)})


async def _frame_pusher(q: asyncio.Queue) -> None:
    """Fallback frame pusher for Operon agent runs (polls live_frame_png at 10fps).

    Skipped while the BrowserManager is showing a live page: then CDP Page.startScreencast
    drives frame delivery directly into publish_frame(), which fans out to all queues
    including this client's queue without needing a per-client poll loop.
    """
    while True:
        await asyncio.sleep(0.1)
        stream = _stream()
        run_id = stream.active_run_id
        # A desktop run streams its screen (it returns None for any run not on it).
        desktop = stream.desktop_executor
        if run_id and desktop is not None and hasattr(desktop, "live_frame_png"):
            try:
                frame = await desktop.live_frame_png(run_id)
            except Exception:
                frame = None
            if stream.active_run_id != run_id:
                continue  # another run took the screen meanwhile (KAN-490)
            if frame:
                try:
                    q.put_nowait(frame)
                except asyncio.QueueFull:
                    pass
                continue
        # BrowserManager is driving frames via CDP events — nothing to do here. It stays
        # registered after its screencast stops, so ask whether it is driving now (KAN-606).
        manager = stream.browser_manager
        if manager is not None and manager.showing_live_page and _live_page_is_on_screen():
            continue
        # A parallel run owns its own loop and executor; prefer it over the shared one.
        browser = stream.browser_executor
        own = _unwrapped(getattr(stream.active_loop, "executor", None))
        if own is not None and own is not _unwrapped(desktop) and hasattr(own, "live_frame_png"):
            browser = own
        if run_id and browser and hasattr(browser, "live_frame_png"):
            try:
                frame = await browser.live_frame_png(run_id)
                if frame and stream.active_run_id == run_id:  # not of a run that just left the screen
                    try:
                        q.put_nowait(frame)
                    except asyncio.QueueFull:
                        pass
            except Exception:
                pass


@router.websocket("/ws/stream")
async def stream(ws: WebSocket) -> None:
    # Auth gate: the stream both exposes live frames and accepts control messages
    # (inject_input, resume, ...), so it needs the API key like the HTTP routes.
    # Browsers can't set headers on a WebSocket — the key comes as an x-api-key
    # subprotocol. No-op only when OPERON_ALLOW_UNAUTHENTICATED is set.
    # The Origin gate is always on: CORS does not cover WebSockets, so without it
    # any page in a local browser could connect and drive the agent.
    # A short-lived stream token (x-stream-token, KAN-89) also opens it, with the
    # scope it was minted for: "view" clients get frames and events but no control.
    from operon.api.auth import (
        websocket_origin_ok,
        websocket_stream_scope,
        websocket_subprotocol,
    )
    scope = websocket_stream_scope(ws) if websocket_origin_ok(ws) else None
    if scope is None:
        await ws.close(code=1008)  # 1008 = policy violation (unauthorized)
        return
    await ws.accept(subprotocol=websocket_subprotocol(ws))
    q: asyncio.Queue = asyncio.Queue(maxsize=64)
    _stream().subscribers.append(q)
    # Static pages may emit no further CDP frames after this client connects.
    # The manager clears its cached frame when stopping or changing the stream.
    manager = _stream().browser_manager
    if manager is not None and _live_page_is_on_screen():
        frame = manager.latest_frame
        if frame is not None:
            q.put_nowait(frame)

    frame_task = asyncio.create_task(_frame_pusher(q))
    send_task = asyncio.create_task(_sender(ws, q))
    recv_task = asyncio.create_task(_receiver(ws, scope))

    try:
        done, pending = await asyncio.wait(
            [send_task, recv_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for t in pending:
            t.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        frame_task.cancel()
        send_task.cancel()
        recv_task.cancel()
        subscribers = _stream().subscribers
        if q in subscribers:
            subscribers.remove(q)
        # Finish cancelling child tasks even when the ASGI request's AnyIO
        # cancellation scope has already been cancelled (including TestClient).
        with anyio.CancelScope(shield=True):
            await asyncio.gather(frame_task, send_task, recv_task, return_exceptions=True)
            if (
                ws.application_state is WebSocketState.CONNECTED
                and ws.client_state is WebSocketState.CONNECTED
            ):
                # The peer can disconnect between the state check and the send.
                with suppress(WebSocketDisconnect):
                    await ws.close()
