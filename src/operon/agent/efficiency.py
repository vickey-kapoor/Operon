"""Step-efficiency score for one run (KAN-85). Measurement only: it changes no behaviour.

It is a pure function of what a run already records on disk: the step records in
``run.jsonl`` (``StepLog`` rows, plus ``pre_step_failure`` rows) and each step's
``step_timing.json``. Anything missing gives ``None`` for the numbers that need it,
never an error, so it also works on runs saved before a field existed.

Fields
------
total_steps          step records in the run log (completed steps and pre-step failures).
model_calls          steps decided by the model: ``decision_source`` is set and is not a
                     ``[RULE]`` decision. None if no step has a ``decision_source``.
actions_per_model_call
                     actions that ran / model_calls: above 1.0 means batching saved model
                     calls. A batch counts the single actions in it that ran, at any depth
                     (``done_proof.ran_leaves``), and its tool calls from ``tool_outputs``.
wall_seconds         sum of the per-step ``total_ms`` in ``step_timing.json``; None if absent.
seconds_per_step     wall_seconds / total_steps.
wasted_steps         steps counted once if ANY of these signals holds:
  blocked            the action was suppressed as redundant: ``executed_action.failure_category``
                     is one of the four redundancy categories (repeated action, repeated target,
                     subgoal already completed, no meaningful progress across steps).
  failed             ``executed_action.success`` is false (this includes blocked steps), or the
                     step is a ``pre_step_failure`` record.
  repeat             the executed action equals the previous step's executed action and the
                     step's verification status is not ``success`` / ``progressing_stable``
                     (an identical repeat with no screen change confirmed).
  noop_wait          a ``wait`` action whose verification status is not ``success`` /
                     ``progressing_stable`` (waited, nothing changed).
  revisit            the action has the same ``action_signature`` as an earlier step and its
                     after-screenshot (``executed_action.artifact_path``) is near-identical
                     (RFC 0003, ``REVISIT_SAME_SCREEN_THRESHOLD``) to one of the last
                     3 that signature produced. Ignores the verification status, so it catches a
                     runaway whose every step the verifier called a success. The screenshots
                     are compared in ``run_efficiency``, which passes one True/False/None per step to the pure
                     function; None (a missing file or an unreadable action) never counts.
wasted_ratio         wasted_steps / total_steps (None for an empty run).

``blocked``, ``failed``, ``repeat``, ``noop_wait`` and ``revisit`` are also reported as counts; they
can overlap, so they may sum to more than wasted_steps.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from operon.agent.done_proof import ran_leaves
from operon.core.paths import (
    browser_artifacts_dir,
    desktop_artifacts_dir,
    runs_dir,
    safe_run_dir,
)
from operon.core.secret_text import REDACTED, WITHHELD
from operon.store.background_writer import bg_writer

logger = logging.getLogger(__name__)

REDUNDANT_CATEGORIES = frozenset({
    "repeated_action_without_progress",
    "repeated_target_without_progress",
    "subgoal_already_completed",
    "no_meaningful_progress_across_steps",
})
_PROGRESS_STATUSES = frozenset({"success", "progressing_stable"})
FLUSH_TIMEOUT_S = 5.0


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, Mapping) else None


def _ran_count(executed: Any) -> int:
    """How many actions ran, with the same tool rule as ``channels.count_channels``."""
    ran = ran_leaves(executed).ran
    outputs = _get(executed, "tool_outputs")
    if _get(_get(executed, "action"), "action_type") == "batch" and isinstance(outputs, list):
        return sum(_get(leaf, "action_type") != "tool" for leaf in ran) + len(outputs)
    return len(ran)


def _indeterminate(action: Any) -> bool:
    """True for a saved action holding a mask (KAN-433): two that read alike may have differed."""
    saved = json.dumps(action, ensure_ascii=False)
    return REDACTED in saved or WITHHELD in saved


def compute_efficiency(
    entries: Iterable[Mapping[str, Any]],
    step_ms: Sequence[float | None] | None = None,
    revisits: Sequence[bool | None] | None = None,
) -> dict[str, Any]:
    """Score a run from its run-log rows (as dicts), optional per-step durations in ms, and
    optional per-step revisit verdicts (aligned with the rows; see ``run_efficiency``)."""
    # KAN-175: a run_end row says how the run ended, and (KAN-257) a run_start row how it began; neither is a step.
    steps = [e for e in entries if isinstance(e, Mapping) and e.get("record_type") not in ("run_start", "run_end")]
    total = len(steps)
    blocked = failed = repeat = noop = revisit = wasted = 0
    model_calls: int | None = None
    executed = 0
    previous_action: Any = None
    for index, entry in enumerate(steps):
        executed_action = _get(entry, "executed_action")
        action = _get(executed_action, "action")
        is_failed = entry.get("record_type") == "pre_step_failure" or _get(executed_action, "success") is False
        status = _get(_get(entry, "verification_result"), "status")
        progressed = status in _PROGRESS_STATUSES

        is_blocked = _get(executed_action, "failure_category") in REDUNDANT_CATEGORIES
        is_repeat = action is not None and action == previous_action and not progressed and not _indeterminate(action)
        is_noop = _get(action, "action_type") == "wait" and not progressed
        blocked += is_blocked
        failed += is_failed
        repeat += is_repeat
        noop += is_noop
        is_revisit = bool(revisits[index]) if revisits is not None and index < len(revisits) else False
        revisit += is_revisit
        wasted += is_blocked or is_failed or is_repeat or is_noop or is_revisit
        previous_action = action

        source = entry.get("decision_source")
        if isinstance(source, str):
            model_calls = (model_calls or 0) + (0 if source.startswith("[RULE]") else 1)
        executed += _ran_count(executed_action)

    timings = [ms for ms in (step_ms or []) if isinstance(ms, (int, float))]
    wall = round(sum(timings) / 1000, 3) if timings else None
    return {
        "total_steps": total,
        "model_calls": model_calls,
        "wall_seconds": wall,
        "seconds_per_step": round(wall / total, 3) if wall is not None and total else None,
        "wasted_steps": wasted,
        "wasted_ratio": round(wasted / total, 3) if total else None,
        "wasted_blocked": blocked,
        "wasted_failed": failed,
        "wasted_repeat": repeat,
        "wasted_noop_wait": noop,
        "wasted_revisit": revisit,
        "actions_per_model_call": round(executed / model_calls, 3) if model_calls else None,
    }


async def efficiency_for_response(run: Any, run_store: Any) -> dict[str, Any] | None:
    """The score for a GET run response: the one saved at the end of the run, else (a run
    saved before KAN-85, or a restart) computed from its files; None while it is running.
    The screenshot comparisons run in a thread, off the event loop."""
    saved = getattr(run, "efficiency", None)
    if saved is not None:
        return saved if isinstance(saved, dict) else None
    status = getattr(getattr(run, "status", None), "value", None)
    root = getattr(run_store, "root_dir", None)
    if status not in {"succeeded", "failed", "cancelled"} or root is None:
        return None
    try:  # KAN-643: the last step may still be queued; the writer is shared, so a stuck write is not waited out
        await asyncio.wait_for(bg_writer.flush(), FLUSH_TIMEOUT_S)  # flush shields the writes
    except TimeoutError:
        logger.warning("Run %s: its writes are not done; scoring what is on disk", run.run_id)
    try:
        return await asyncio.to_thread(run_efficiency, safe_run_dir(root, run.run_id))
    except Exception:
        logger.debug("efficiency for run %s could not be computed", getattr(run, "run_id", "?"), exc_info=True)
        return None


def run_efficiency(run_dir: str | Path) -> dict[str, Any]:
    """Score the run saved in ``run_dir``; unreadable or missing files count as absent.

    Blocking (it decodes screenshots): async callers run it with ``asyncio.to_thread``."""
    root = Path(run_dir)
    entries: list[dict[str, Any]] = []
    try:
        # not splitlines(): it also breaks a row at characters such as U+2028, which JSON keeps as they are
        lines = (root / "run.jsonl").read_text(encoding="utf-8").split("\n")
    except OSError:
        lines = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("record_type") not in ("run_start", "run_end"):
            entries.append(row)
    step_ms: list[float | None] = []
    for path in sorted(root.glob("step_*/step_timing.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("total_ms")
        except (OSError, ValueError, AttributeError):
            continue
        step_ms.append(value if isinstance(value, (int, float)) else None)
    return compute_efficiency(entries, step_ms, _revisits(entries, root))


# A repeated action whose after-screen is within this ratio of an after-screen it produced before reached a
# screen it already reached (RFC 0003). Calibrated on saved runs: legitimate repeats (scroll, switching back to
# an app) differ by 3%+. Per action signature, this many after-screens are compared.
REVISIT_SAME_SCREEN_THRESHOLD = 0.01
_REVISIT_OUTCOMES_PER_ACTION = 3
# Same-screen thresholds (share of pixels changed). Pointer and scroll actions use RFC 0003's.
# Moving the keyboard focus (Tab, arrows) changes well under 1% of the screen (a focus ring
# measures about 0.75%), so keyboard actions use a much tighter one.
_KEY_ACTIONS = frozenset({"press_key", "hotkey"})
_KEY_SAME_SCREEN_THRESHOLD = 0.001
_PIXEL_DIFF = 30


def _thumb(path: str) -> Any:
    """The screenshot as a small grayscale image, or None when it is missing or cannot be
    decoded (so a corrupt file is never mistaken for an unchanged screen)."""
    from PIL import Image

    from operon.agent.perception.screen_diff import _COMPARE_HEIGHT, _COMPARE_WIDTH

    try:
        with Image.open(path) as image:
            return image.convert("L").resize((_COMPARE_WIDTH, _COMPARE_HEIGHT), Image.Resampling.LANCZOS)
    except Exception:
        return None


def _change_ratio(a: Any, b: Any) -> float:
    from PIL import ImageChops

    histogram = ImageChops.difference(a, b).histogram()
    return sum(histogram[_PIXEL_DIFF + 1 :]) / (a.width * a.height)


def _recorded_in_artifact_roots(recorded: str) -> str | None:
    """The recorded path when it is a regular file inside an artifact root (KAN-410), else None.

    A path read from a run file is data: a copied or edited run folder can name any file, so it is opened
    only when its real path lies inside the runs, browser or desktop artifact roots (the roots the observer
    serves from). Desktop runs record their screenshots under the desktop root, outside the run folder.
    """
    resolved = os.path.realpath(recorded)
    for root in (runs_dir(), browser_artifacts_dir(), desktop_artifacts_dir()):
        prefix = os.path.realpath(root).rstrip(os.sep) + os.sep
        if resolved.startswith(prefix):
            return resolved if os.path.isfile(resolved) else None
    return None


def _resolve_after(run_dir: Path, entry: Mapping[str, Any], recorded: Any) -> str | None:
    """The after-screenshot path: the recorded one when it is a regular file inside an artifact root, else
    (the run was moved) the step's ``after.png`` inside ``run_dir``, which must be a regular file too."""
    if isinstance(recorded, str) and recorded:
        inside = _recorded_in_artifact_roots(recorded)
        if inside is not None:
            return inside
    index = entry.get("step_index")
    if isinstance(index, int):
        candidate = run_dir / f"step_{index}" / "after.png"
        if candidate.is_file():
            return str(candidate)
    return None


def _revisits(entries: Sequence[Mapping[str, Any]], run_dir: Path) -> list[bool | None]:
    """Per step: did the action repeat an earlier step's signature AND land on a screen that
    signature already produced (RFC 0003's check, used here only to measure)?
    None when there is nothing to compare (first use of the signature, no action, a
    screenshot missing or undecodable): fail open. Each file is decoded once."""
    # Lazy imports: the tracker pulls in settings and models.
    from operon.agent.policy.progress_tracker import action_signature
    from operon.models.policy import AgentAction

    thumbs: dict[str, Any] = {}

    def thumb(path: str) -> Any:
        if path not in thumbs:
            thumbs[path] = _thumb(path)
        return thumbs[path]

    outcomes: dict[str, list[str]] = {}
    verdicts: list[bool | None] = []
    for entry in entries:
        executed = _get(entry, "executed_action")
        if _indeterminate(_get(executed, "action")):
            verdicts.append(None)
            continue
        try:
            action = AgentAction.model_validate(_get(executed, "action"))
            signature = action_signature(action)
        except Exception:
            verdicts.append(None)
            continue
        threshold = (
            _KEY_SAME_SCREEN_THRESHOLD
            if action.action_type.value in _KEY_ACTIONS
            else REVISIT_SAME_SCREEN_THRESHOLD
        )
        after = _resolve_after(run_dir, entry, _get(executed, "artifact_path"))
        current = thumb(after) if after else None
        earlier = [t for t in (thumb(p) for p in outcomes.get(signature, [])) if t is not None]
        if current is not None and earlier:
            verdicts.append(any(_change_ratio(t, current) < threshold for t in earlier))
        else:
            verdicts.append(None)
        if after:
            outcomes[signature] = [*outcomes.get(signature, []), after][-_REVISIT_OUTCOMES_PER_ACTION:]
    return verdicts
