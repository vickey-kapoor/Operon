"""``RemoteDesktopExecutor`` (KAN-80): the host's side of the guest agent.

The loop drives it like any desktop executor. Each call goes to ``operon guest``
on the run environment's machine (see ``guest.py``); screenshots and traces come
back as bytes and are written under this host's artifact folder, so the loop, the
verifier and the run store only ever see local files.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from operon.agent.perception.fresh_look import PEEK_REQUEST_TIMEOUT_S
from operon.core.paths import desktop_artifacts_dir
from operon.core.secret_text import mark_private_step, note_step_frame
from operon.core.vault import SecretError, redact, resolve_text, secret_endpoint_ok
from operon.environments.base import EnvironmentUnavailableError, request_may_have_run
from operon.environments.guest import FILE_FIELDS
from operon.environments.guest_cuts import resolve_cuts
from operon.executor.batch_detail import batch_blocked_fields, batch_failure_fields
from operon.executor.tools import switched_off
from operon.models.capture import CaptureFrame
from operon.models.common import FailureCategory, LoopStage
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction

logger = logging.getLogger(__name__)

# An action can include waits and app launches; screenshots are a few MB.
_TIMEOUT = httpx.Timeout(120.0, connect=10.0)

# KAN-371: one 500 or one dropped connection on a step's /capture ended the run. A capture changes nothing on the
# screen (the guest only re-records its focus reference), so a 5xx or a failed connect is tried again: at most
# this many tries, these pauses between them, every retry (pause and request) inside this budget, which starts
# before the first try. Only a request that never reached the guest (ConnectError) or one the guest answered with
# a 5xx is tried again: after a drop mid-request (RemoteProtocolError, ReadError) the first capture may still be
# running and would record a newer focus reference than the frame the model sees. A timeout is not retried (it
# already waited the client's limit), nor a 4xx, nor the fresh look's /peek, nor any /execute call (an input
# could run twice).
_CAPTURE_ATTEMPTS = 3
_CAPTURE_BACKOFF_S = (1.0, 2.0)
_CAPTURE_RETRY_BUDGET_S = 30.0


def _capture_pause(attempt: int) -> float:
    return _CAPTURE_BACKOFF_S[min(attempt, len(_CAPTURE_BACKOFF_S) - 1)]


class GuestUnavailableError(EnvironmentUnavailableError):
    """The guest agent did not answer."""


def _raise_for_guest_status(
    response: httpx.Response, base_url: str, path: str, *, action_path: bool = False, detail: str | None = None
) -> None:
    """``raise_for_status`` with a guest's own failure as GuestUnavailableError (KAN-369), so a run
    it ends is labelled environment_error, not api_error. Off the execute path (capture, reset,
    close, live frame, user input) every status but 400 is the guest's: a 5xx, or a 401/403 from a
    wrong or expired token. 400 stays an httpx.HTTPStatusError (``user_input`` turns it into a
    ValueError). On the execute path (``action_path``, which carries the model's action) a 4xx can be
    the action's own fault, so only a 5xx is wrapped. ``detail`` (the guest's reason, already masked)
    ends the message."""
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code >= 500 or (not action_path and code != 400):
            reason = f": {detail}" if detail else ""
            raise GuestUnavailableError(f"guest agent at {base_url} failed on {path}: {exc}{reason}") from exc
        raise


_INPUT_MAY_HAVE_RUN = (
    "The run environment gave no good answer; your input may have run. Check the screen before you send it again."
)
_INPUT_DID_NOT_RUN = "The run environment is unreachable; your input did not run."


def _text_detail(response: httpx.Response) -> str | None:
    """The reply body's ``detail`` when it carries one as text."""
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return None
    return detail if isinstance(detail, str) else None


def _bad_input_detail(response: httpx.Response) -> str:
    """The guest's reason for a 400, or "bad input" when the body does not carry one as text."""
    detail = _text_detail(response)
    return "bad input" if detail is None else detail


class RemoteDesktopExecutor:
    """Drives a desktop through its guest agent at ``base_url``."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        artifact_dir: str | Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        trusted_host: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # The one non-loopback address a secret may be sent to: the guest address the
        # provider itself reported (a Windows Sandbox's host-only IP).
        self._trusted_host = trusted_host
        self._headers = {"Authorization": f"Bearer {token}"}
        self._transport = transport
        self._artifact_dir = Path(artifact_dir) if artifact_dir is not None else desktop_artifacts_dir()
        self._artifact_dir.mkdir(parents=True, exist_ok=True)
        self._client: httpx.AsyncClient | None = None
        self._current_run_id: str | None = None
        self._close_when_done: set[str] = set()
        # run_id -> each secret value this host filled in (KAN-103), one by one, never the
        # composite text. Every later guest reply of the run is masked with them; forgotten
        # when the run ends.
        self._secrets_used: dict[str, set[str]] = {}
        # Set by the loop around a batch: checked before each child after the first
        # (a stop, a trust gate). A callable cannot cross to the guest, so batches are
        # split here and each child goes to the guest on its own.
        self.batch_child_check = None

    def reconnect(self, base_url: str, token: str, *, trusted_host: str | None = None) -> None:
        """Drive a replacement machine from now on (KAN-607). The values filled in from the vault are
        kept, so later replies of their runs are still masked. The old client is only dropped: it
        cannot be closed from the thread that calls this."""
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        self._trusted_host = trusted_host
        self._client = None
        self._close_when_done.clear()  # those apps were on the old machine

    # ── transport ────────────────────────────────────────────────

    def _http(self) -> httpx.AsyncClient:
        # Built on first use, inside the event loop that will use it.
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url, headers=self._headers, timeout=_TIMEOUT, transport=self._transport,
                # The guest is a machine on this host's own network: never via a proxy.
                trust_env=False,
            )
        return self._client

    async def _post(self, path: str, payload: dict[str, Any] | None = None) -> httpx.Response:
        try:
            response = await self._http().post(path, json=payload or {})
        except httpx.HTTPError as exc:
            raise GuestUnavailableError(f"guest agent at {self.base_url} did not answer {path}: {exc}") from exc
        _raise_for_guest_status(response, self.base_url, path, action_path=path == "/execute")
        return response

    async def _call(self, method: str, **kwargs: Any) -> Any:
        return (await self._post("/call", {"method": method, "kwargs": kwargs})).json().get("result")

    def _save(self, b64: str | None, suffix: str) -> str | None:
        if not b64:
            return None
        path = self._artifact_dir / f"remote_{uuid4().hex[:8]}{suffix}"
        raw = base64.b64decode(b64)
        known = self._secrets_used.get(self._current_run_id or "")
        if known and suffix == ".json":
            raw = redact(raw.decode("utf-8", errors="replace"), known).encode("utf-8")
        path.write_bytes(raw)
        return str(path)

    # ── the executor surface the loop uses ───────────────────────

    async def _capture_once(self, timeout: Any = httpx.USE_CLIENT_DEFAULT) -> httpx.Response:
        response = await self._http().post("/capture", json={}, timeout=timeout)
        response.raise_for_status()
        return response

    async def _capture_with_retry(self) -> httpx.Response:
        """POST /capture, tried again on a 5xx or a failed connect (KAN-371)."""
        deadline = time.monotonic() + _CAPTURE_RETRY_BUDGET_S
        for attempt in range(_CAPTURE_ATTEMPTS):
            try:
                if attempt == 0:
                    return await self._capture_once()
                # httpx limits each read, not the whole request: bound the whole retry by the time left.
                left = deadline - time.monotonic()
                timeout = httpx.Timeout(left, connect=min(10.0, left))
                try:
                    return await asyncio.wait_for(self._capture_once(timeout), timeout=left)
                except asyncio.TimeoutError as exc:
                    raise httpx.ReadTimeout(f"capture retry outlasted the {left:.1f} s left") from exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500 or not self._capture_retry_fits(attempt, deadline):
                    raise
                reason = f"HTTP {exc.response.status_code}"
            except httpx.ConnectError as exc:
                # Not a timeout (ConnectTimeout is not a ConnectError) and the request never reached the guest.
                if not self._capture_retry_fits(attempt, deadline):
                    raise
                reason = type(exc).__name__
            pause = _capture_pause(attempt)
            logger.warning("guest capture failed (%s); trying again in %.0f s (try %d of %d)",
                           reason, pause, attempt + 2, _CAPTURE_ATTEMPTS)
            await asyncio.sleep(pause)
        raise AssertionError("unreachable: the last try returns or raises")

    @staticmethod
    def _capture_retry_fits(attempt: int, deadline: float) -> bool:
        """True when another try is left and its pause plus at least a second for the request fit the budget."""
        if attempt == _CAPTURE_ATTEMPTS - 1:
            return False
        return deadline - time.monotonic() - _capture_pause(attempt) >= 1.0

    async def capture(self) -> CaptureFrame:
        try:
            # The retry reads the raw httpx error (KAN-371): only after it gives up is a guest status
            # labelled GuestUnavailableError (KAN-369), so a 5xx is still retried first.
            response = await self._capture_with_retry()
        except httpx.HTTPStatusError as exc:
            detail = _text_detail(exc.response)  # why the guest failed (KAN-674)
            if detail is not None:
                detail = redact(detail, self._secrets_used.get(self._current_run_id or "", ()))
            _raise_for_guest_status(exc.response, self.base_url, "/capture", detail=detail)
            raise
        except httpx.HTTPError as exc:
            raise GuestUnavailableError(f"guest agent at {self.base_url} did not answer /capture: {exc}") from exc
        data = response.json()
        frame = CaptureFrame.model_validate(data["frame"])
        local = self._save(data.get("png"), ".png")
        if local is None:
            raise GuestUnavailableError("guest agent sent a frame without its image")
        return frame.model_copy(update={"artifact_path": local})

    async def peek_frame(self) -> CaptureFrame | None:
        """The fresh look's extra screenshot from the guest (KAN-267). None when the guest has
        no ``peek_frame`` (204) or is an older guest without the route (404)."""
        try:
            response = await self._http().post("/peek", json={}, timeout=PEEK_REQUEST_TIMEOUT_S)
        except httpx.HTTPError as exc:
            raise GuestUnavailableError(f"guest agent at {self.base_url} did not answer /peek: {exc}") from exc
        if response.status_code in (204, 404):
            return None
        response.raise_for_status()
        data = response.json()
        frame = CaptureFrame.model_validate(data["frame"])
        local = self._save(data.get("png"), ".png")
        if local is None:
            raise GuestUnavailableError("guest agent sent a frame without its image")
        return frame.model_copy(update={"artifact_path": local})

    async def execute(self, action: AgentAction) -> ExecutedAction:
        if action.action_type is ActionType.BATCH:
            return await self._execute_batch(action)
        return await self._execute_one(action)

    async def _execute_batch(self, action: AgentAction) -> ExecutedAction:
        """A turn's calls in order, stopping at the first failure or a blocked child,
        as the local desktop and tool executors do."""
        outputs: list[ToolOutput] = []
        done: list[str] = []
        artifact_path: str | None = None
        for index, child in enumerate(action.actions or []):
            check = self.batch_child_check
            if index > 0 and check is not None:
                blocked = await check(child)
                if blocked is not None:
                    return _batch_failed(
                        action,
                        batch_blocked_fields(child, blocked, index),
                        outputs, artifact_path,
                    )
            result = await self._execute_one(child)
            note_step_frame(result.artifact_path)  # KAN-552
            outputs.extend(result.tool_outputs or [])
            artifact_path = result.artifact_path  # KAN-416: never an earlier child's older screen
            done.append(f"{child.action_type.value}:{'ok' if result.success else 'failed'}")
            if not result.success:
                return _batch_failed(
                    action, batch_failure_fields(child, result, index), outputs,
                    artifact_path, result,
                )
        return ExecutedAction(
            action=action,
            success=True,
            detail=f"Executed batch: {', '.join(done)}",
            artifact_path=artifact_path,
            tool_outputs=outputs or None,
        )

    def _local_endpoint(self) -> bool:
        """True when the guest is on loopback, or at exactly the address the provider reported.
        A secret is never sent anywhere else (no general private ranges)."""
        return secret_endpoint_ok(self.base_url, self._trusted_host)

    async def _execute_one(self, action: AgentAction) -> ExecutedAction:
        # KAN-639: the guest has no task settings, so a tool this task has off is refused here and never sent.
        if (refused := switched_off(action)) is not None:
            return refused
        # KAN-103: the guest has no vault, so a {{secret:NAME}} placeholder is filled in here,
        # on the host, in the copy sent over the token-protected local connection. `action`
        # itself keeps the placeholder, and the guest's reply is masked before it is returned.
        send = action
        secret_values: tuple[str, ...] = ()
        run_key = self._current_run_id or ""
        if action.action_type is ActionType.TYPE and action.text:
            try:
                resolved, secret_values = resolve_text(action.text)
                if secret_values and not self._local_endpoint():
                    raise SecretError("the run environment is not at a loopback or provider-reported address")
            except SecretError as exc:
                return ExecutedAction(
                    action=action, success=False, detail=f"type failed: {exc}",
                    failure_category=FailureCategory.EXECUTION_ERROR,
                )
            send = action.model_copy(update={"text": resolved})
            if secret_values:
                self._secrets_used.setdefault(run_key, set()).update(secret_values)
        known = self._secrets_used.get(run_key, ())

        def failed(detail: str) -> ExecutedAction:
            return ExecutedAction(
                action=action,
                success=False,
                detail=redact(detail, known),
                failure_category=FailureCategory.EXECUTION_ERROR,
            )

        no_answer = f"Run environment gave no good answer, the {action.action_type.value} may have partly run"
        # KAN-464: the guest has no stored secrets, so it leaves cutting long texts to this host.
        cut_token = secrets.token_hex(16)
        try:
            body: dict[str, Any] = {"action": send.model_dump(mode="json"), "cut_token": cut_token}
            if secret_values:
                body["secret_filled"] = True
            response = await self._post("/execute", body)
        except (GuestUnavailableError, httpx.HTTPStatusError) as exc:
            # KAN-429: "unreachable" means the action never ran; a lost or failed reply does not.
            if request_may_have_run(exc.__cause__ or exc):
                return failed(f"{no_answer}: {exc}")
            return failed(f"Run environment unreachable: {exc}")
        # Read apart from the send: a ValueError while encoding the request is not a reply.
        try:
            data = response.json()
            result = dict(data["result"])
            if data.get("private_screen") is True:  # KAN-552: an older guest sends none
                mark_private_step()
            if "cuts" in data:  # an older guest cuts itself and sends none
                result = resolve_cuts(result, data["cuts"], cut_token, lambda text: redact(text, known))
            if known:
                # Any reply of the run (a clipboard read, a tool output) may carry a value typed
                # earlier, so all replies are masked, longest value first.
                result = redact(result, known)
                result["action"] = action.model_dump(mode="json")
            # Guest paths mean nothing here (a recording stays on the guest); the files are saved below.
            result.update(dict.fromkeys((*FILE_FIELDS, "recording_path")))
            executed = ExecutedAction.model_validate(result)
        except (ValueError, KeyError, TypeError) as exc:
            # The type's name only: a validation message repeats the reply's values.
            return failed(f"{no_answer}: unreadable reply ({type(exc).__name__})")
        return self._with_saved_files(executed, data.get("files"))

    def _with_saved_files(self, executed: ExecutedAction, files: Any) -> ExecutedAction:
        """The guest's result with its files written on this host. A file that cannot be saved
        leaves its path None; the action ran, so the guest's success stands (KAN-429)."""
        if not isinstance(files, dict):
            files = {}
        update: dict[str, Any] = {}
        for name in FILE_FIELDS:
            suffix = ".json" if name == "execution_trace_artifact_path" else ".png"
            try:
                update[name] = self._save(files.get(name), suffix)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("could not save the guest's %s: %s", name, type(exc).__name__)
                if name == "artifact_path":
                    note = f"; its after screenshot could not be saved: {type(exc).__name__}"
                    update["detail"] = executed.detail + note
        return executed.model_copy(update=update)

    def set_current_run_id(self, run_id: str) -> None:
        # Sync in the executor interface: remember it here, tell the guest in the background.
        self._current_run_id = run_id
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._call("set_current_run_id", run_id=run_id))
        task.add_done_callback(_log_task_error)

    async def reset_desktop(self) -> None:
        await self._call("reset_desktop")

    async def context_reset(self) -> None:
        await self._call("context_reset")

    async def session_reset(self, start_url: str | None = None) -> None:
        await self._call("session_reset", start_url=start_url)

    def close_apps_when_done(self, run_id: str) -> None:
        # Remembered here and passed on when the run ends (aclose_run), in order.
        self._close_when_done.add(run_id)

    async def aclose_run(self, run_id: str) -> int:
        self._secrets_used.pop(run_id, None)
        if run_id in self._close_when_done:
            self._close_when_done.discard(run_id)
            await self._call("close_apps_when_done", run_id=run_id)
        return int(await self._call("aclose_run", run_id=run_id) or 0)

    async def live_frame_png(self, run_id: str) -> bytes | None:
        if run_id is None or run_id != self._current_run_id:
            return None
        try:
            response = await self._post("/live_frame", {"run_id": run_id})
        except (GuestUnavailableError, httpx.HTTPStatusError):
            return None
        return response.content if response.status_code == 200 else None

    async def user_input(self, run_id: str, *, input_type: str, **kwargs: Any) -> bool:
        try:
            response = await self._post("/user_input", {"run_id": run_id, "input_type": input_type, **kwargs})
        except GuestUnavailableError as exc:
            # KAN-435: a person who is told "unreachable" sends the input again, so say which it was.
            cause = exc.__cause__ or exc
            logger.warning("takeover input got no good answer: %s", type(cause).__name__)
            raise GuestUnavailableError(_INPUT_MAY_HAVE_RUN if request_may_have_run(cause) else _INPUT_DID_NOT_RUN) from cause
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400:
                raise ValueError(_bad_input_detail(exc.response)) from exc
            raise
        try:
            return bool(response.json()["ok"])
        except (ValueError, KeyError, TypeError) as exc:
            # Not a ValueError for the caller: that reads as "bad input, nothing sent".
            logger.warning("takeover input reply was unreadable: %s", type(exc).__name__)
            raise GuestUnavailableError(_INPUT_MAY_HAVE_RUN) from exc

    async def aclose(self) -> None:
        self._secrets_used.clear()
        try:
            await self._call("aclose")
        except Exception:  # the machine may already be gone at shutdown
            logger.debug("remote aclose failed", exc_info=True)
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _batch_failed(
    action: AgentAction,
    fields: dict[str, Any],
    outputs: list[ToolOutput],
    artifact_path: str | None,
    result: ExecutedAction | None = None,
) -> ExecutedAction:
    return ExecutedAction(
        action=action,
        success=False,
        **fields,
        artifact_path=artifact_path,
        execution_trace=result.execution_trace if result else None,
        failure_category=(result.failure_category if result else None) or FailureCategory.EXECUTION_ERROR,
        failure_stage=(result.failure_stage if result else None) or LoopStage.EXECUTE,
        tool_outputs=outputs or None,
    )


def _log_task_error(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning("guest set_current_run_id failed: %s", task.exception())


# KAN-607: a busy guest may not answer at once (its executor can block its event loop), hence several tries.
_PROBE_TRIES = 3
_PROBE_TIMEOUT_S = 10.0
_PROBE_PAUSE_S = 2.0


def probe_guest(base_url: str, token: str, *, transport: httpx.BaseTransport | None = None,
                sleep: Callable[[float], None] = time.sleep) -> bool:
    """Whether a started guest still answers ``/health``; False only when every try fails."""
    with httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {token}"}, timeout=_PROBE_TIMEOUT_S,
                      transport=transport, trust_env=False) as client:
        for attempt in range(_PROBE_TRIES):
            if attempt:
                sleep(_PROBE_PAUSE_S)
            try:
                response = client.get("/health")
            except httpx.HTTPError as exc:
                reason = type(exc).__name__
            else:
                if response.status_code == 200:
                    return True
                reason = f"HTTP {response.status_code}"
            logger.warning("guest health check failed (%s), try %d of %d", reason, attempt + 1, _PROBE_TRIES)
    return False


def wait_for_guest(base_url: str, token: str, *, timeout_s: float = 120.0, interval_s: float = 1.0,
                   transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    """Block until the guest's ``/health`` answers; returns its health JSON."""
    deadline = time.monotonic() + timeout_s
    last: Exception | None = None
    with httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {token}"}, timeout=5.0,
                      transport=transport, trust_env=False) as client:
        while True:
            try:
                response = client.get("/health")
                if response.status_code == 200:
                    return response.json()
                last = RuntimeError(f"HTTP {response.status_code}")
            except httpx.HTTPError as exc:
                last = exc
            if time.monotonic() >= deadline:
                raise GuestUnavailableError(f"guest agent at {base_url} did not start within {timeout_s:.0f}s: {last}")
            time.sleep(interval_s)
