"""KAN-175: shared failure-cause helpers for the benchmarks (labelling and grading input only).

Dependency-free on purpose: the OSWorld runner's venv (osw-venv) has no Operon install, so this
module must not import ``operon`` at import time (``final_screenshot``, which only live_bench calls, does so inside). ``state_cause_value`` mirrors
``operon.agent.failure_cause.cause_from_state``; tests/evals/test_failure_cause.py checks the two
agree for every run status and stop reason."""

from __future__ import annotations

import builtins
import re
from collections.abc import Iterable
from pathlib import Path

# Values of operon.models.common.RunFailureCause / StopReason / RunStatus, as plain strings.
_CAUSE_BY_STOP_REASON = {
    "max_step_limit_reached": "max_steps",
    "cost_limit_reached": "cost_limit",
    "time_limit_reached": "time_limit",
    "completion_unverified": "model_gave_up",
    "model_blocked": "model_blocked",
    "pre_step_perception_failed": "perception_failed",
    "perception_low_quality": "perception_failed",
    "interrupted": "interrupted",
    "model_only_talked": "model_only_talked",
}

# Saved run causes that are not the model's doing: such a task is left ungraded (the sanity test calls it the setup).
# Every other cause (max steps, gave up, only talked, blocked, unusable reply, waiting for a person) is the model's
# failure.
NOT_THE_MODELS = ("api_error", "environment_error", "run_crashed", "cancelled", "interrupted")
# The loop saves any error while it reads the screen as perception_failed: an unusable or badly formed model reply, but
# also a browser that did not start or died. The saved detail starts with the error's type. Only these types are the
# browser's or the machine's: Playwright's own, the browser executor's RuntimeError, Python's own OSError types, and
# Pillow's error for a screenshot it cannot read. Every other type counts against the model, so a new kind of bad reply
# is never excused.
# Python's own OSError types, by name, as they start a saved failure detail.
OS_ERROR_NAMES = frozenset(
    item.__name__ for item in vars(builtins).values() if isinstance(item, type) and issubclass(item, OSError))
BROWSER_ERRORS = frozenset({"Error", "TargetClosedError", "TimeoutError", "ProfileError", "RuntimeError",
                            "UnidentifiedImageError"}) | OS_ERROR_NAMES
# The one RuntimeError of the browser executor that the run's own actions cause.
NO_PAGE_LEFT = "no open page left"
# The Gemini client's words for a reply that arrived with nothing in it. The cause is saved as api_error, but the
# service answered: the model's reply is what was empty. An answer with no candidates at all stays the service's.
EMPTY_REPLIES = ("candidate content was missing", "candidate parts were missing")


def _value(item: object) -> str | None:
    value = getattr(item, "value", item)
    return str(value) if value else None


def state_cause_value(status: object, stop_reason: object, failure_cause: object = None) -> str | None:
    """The cause for a run's final state (stored cause wins), or None when the run did not fail."""
    stored = _value(failure_cause)
    if stored:
        return stored
    status_value, reason = _value(status), _value(stop_reason)
    if status_value == "cancelled":
        return "cancelled"
    if reason == "interrupted":
        return "interrupted"
    if status_value == "waiting_for_user":
        return "needs_user"
    if status_value != "failed":
        return None
    return _CAUSE_BY_STOP_REASON.get(reason or "", "other")


def run_cause(status: object, stop_reason: object, failure_cause: object = None) -> str | None:
    """``state_cause_value`` for a benchmark run. It has no terminal, so ``operon run`` cancels a run that waits for a
    person: that run needed a person, which is the model's own result, not a cancel."""
    cause = state_cause_value(status, stop_reason, failure_cause)
    if cause == "cancelled" and _value(status) == "cancelled" and _value(stop_reason) == "waiting_for_user":
        return "needs_user"
    return cause

_STEP_DIR = re.compile(r"^step_(\d+)$")


def bench_cause(
    *,
    passed: bool,
    bench_error: bool,
    run_status: object,
    stop_reason: object,
    state_cause: object = None,
    timed_out: bool = False,
) -> str | None:
    """The one cause for a bench result, or None when the task passed."""
    if passed:
        return None
    if bench_error:
        return "bench_error"
    if timed_out:
        return "timeout"
    if _value(stop_reason) == "interrupted":
        return "interrupted"
    cause = run_cause(run_status, stop_reason, state_cause)
    if cause:
        return cause
    if _value(run_status) == "succeeded":
        return "wrong_result"
    return "other"


def by_cause(causes: Iterable[str | None]) -> dict[str, int]:
    """Count causes, most common first (ties by name); None is skipped."""
    counts: dict[str, int] = {}
    for cause in causes:
        if cause:
            counts[cause] = counts.get(cause, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def final_screenshot(run_dir: Path) -> Path | None:
    """The run's last screenshot by step index: ``after.png``, else ``before.png``, of the highest step that has one.

    None when a higher step's pictures are missing because they are private (deleted when the run ended), so that an
    older screen is never taken for the final one; also when that cannot be read (KAN-598)."""
    steps: list[tuple[int, Path]] = []
    try:
        for entry in run_dir.iterdir():
            match = _STEP_DIR.match(entry.name)
            if match and entry.is_dir():
                steps.append((int(match.group(1)), entry))
    except OSError:
        return None
    private: set[int] | None = None
    for index, directory in sorted(steps, reverse=True):
        for name in ("after.png", "before.png"):
            if (directory / name).is_file():
                return directory / name
        # imported here: this module must load without Operon (see the top)
        from operon.store import private_screens as screens

        if private is None:
            try:
                # the same steps delete_private_screens deletes for, a crashed step with no log row included
                private = screens.secret_step_indexes(run_dir) | {
                    n for n in screens.step_folders(run_dir)
                    if screens.saved_decision_typed_secret(run_dir / f"step_{n}", proven=True)}
            except OSError:
                return None
        if screens.screenshot_is_secret(index, True, private):
            return None
    return None


def not_the_models_cause(cause: str | None, detail: str | None) -> str | None:
    """The run's cause when the failure is not the model's doing, else None."""
    detail = detail or ""
    if cause == "perception_failed" and detail.split(":", 1)[0] in BROWSER_ERRORS and NO_PAGE_LEFT not in detail:
        return "run_crashed"
    if cause == "api_error" and any(words in detail for words in EMPTY_REPLIES):
        return None
    return cause if cause in NOT_THE_MODELS else None


def unusable_reply_cause(cause: str | None, detail: str | None) -> str | None:
    """``cause``, except that an empty reply saved as api_error counts as any other unusable reply of the model."""
    if cause == "api_error" and any(words in (detail or "") for words in EMPTY_REPLIES):
        return "perception_failed"
    return cause


def judged_cause(cause: str | None, detail: str | None) -> str | None:
    """The cause to keep on a result whose detail is dropped, so ``broke_down`` judges it as it would with it."""
    read = unusable_reply_cause(cause, detail)
    if read != cause:
        return read
    return not_the_models_cause(cause, detail) or cause


# ``broke_off``'s words for a hang: no step was taken before the time limit (the sanity test calls that "not clear").
NO_RUN_BEFORE_LIMIT = "operon run did not start a run before the time limit"


def broke_off(exit_code: int | None, timed_out: bool, run_status: str | None) -> str | None:
    """Why an ``operon run`` broke down, judged from how its process ended and the status it saved, else None. A
    non-zero exit before the run ended is a crash; a time limit before the first step is a hang."""
    if exit_code and run_status in (None, "pending", "running"):
        return f"operon run exited {exit_code} before the run ended"
    if timed_out and run_status in (None, "pending"):
        return NO_RUN_BEFORE_LIMIT
    return None


def broke_down(result: object) -> bool:
    """True when a task never got as far as a real result: it did not pass, and it ended in an error of the run or
    the site, or with no score above 0 for a reason that is not the model's doing. The result may come from a file
    another job wrote, so a missing or odd field must not raise. ``error`` is the saved detail of the cause."""
    if not isinstance(result, dict):
        return True
    if result.get("passed") is True:
        return False
    if result.get("status") in ("error", "site_error"):
        return True
    score = result.get("score")
    if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 < score < float("inf"):
        return False  # the grader scored part of the task, whatever ended the run afterwards
    cause, detail = result.get("failure_cause"), result.get("error")
    return not_the_models_cause(cause if isinstance(cause, str) else None,
                                detail if isinstance(detail, str) else None) is not None


def no_score(results: Iterable[object]) -> bool:
    """True when a run has no results, or every task in it broke down."""
    return all(broke_down(r) for r in results)


def no_score_flag(noun: str = "task") -> str:
    """The dashboard's flag on a run with no score."""
    return f"no score: every {noun} broke down before it could be scored"


def no_score_line(results: list, noun: str = "task") -> str:
    """The sentence a runner prints for a run with no score."""
    if not results:
        return "The run gave no results, so it has no score."
    return f"Every {noun} broke down before it could be scored, so this run has no score."
