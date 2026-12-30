"""KAN-635: the facts every model client's error carries, so a failed run can say what happened.

Facts only (the HTTP status, no answer in time, no connection, the provider's own error code); the words of an
error stay where they were. ``operon.agent.failure_cause.kind_of_error`` reads them.
"""

from __future__ import annotations

import json
from typing import Any

from operon.core.secret_text import loop_text, mask_then_cut


class ModelClientError(RuntimeError):
    """Base of the model clients' errors."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        timed_out: bool = False,
        not_connected: bool = False,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status  # the HTTP status of the reply, when there was one
        self.timed_out = timed_out  # no answer in time: the request may still be billed
        self.not_connected = not_connected  # the connection failed or was dropped
        self.error_code = error_code  # the provider's own code from the error body


def shown_text(text: str) -> str:
    """A reply body or a connection's words as an error may carry them: secrets masked, then cut. Read an error
    code from the raw body before this."""
    return mask_then_cut(loop_text(text), 300)


def _error_object(body: str) -> dict[str, Any]:
    """The ``error`` object of a reply body, or an empty one for any other shape. Never raises."""
    try:
        payload = json.loads(body)
    except (ValueError, TypeError, RecursionError):
        return {}
    if isinstance(payload, list) and payload:  # Google wraps some errors in a list
        payload = payload[0]
    error = payload.get("error") if isinstance(payload, dict) else None
    return error if isinstance(error, dict) else {}


def _first_text(*values: object) -> str | None:
    return next((value for value in values if isinstance(value, str) and value), None)


def anthropic_error_code(body: str) -> str | None:
    return _first_text(_error_object(body).get("type"))


def openai_error_code(body: str) -> str | None:
    error = _error_object(body)
    return _first_text(error.get("code"), error.get("type"))


def google_error_code(body: str) -> str | None:
    """``API_KEY_INVALID`` when a detail gives that reason, else ``error.status``, else the first reason."""
    error = _error_object(body)
    details = error.get("details")
    reasons = [item.get("reason") for item in details if isinstance(item, dict)] if isinstance(details, list) else []
    if "API_KEY_INVALID" in reasons:
        return "API_KEY_INVALID"
    return _first_text(error.get("status"), *reasons)
