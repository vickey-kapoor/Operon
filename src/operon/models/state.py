"""Schemas for persisted in-process agent state."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from operon.models.common import (
    ModelErrorKind,
    RunFailureCause,
    RunStatus,
    StopReason,
    StrictModel,
)
from operon.models.execution import ExecutedAction
from operon.models.perception import ScreenPerception
from operon.models.plan import RunningPlan, SubtaskPlannerState
from operon.models.progress import ProgressState
from operon.models.verification import VerificationResult


class ShownScreen(StrictModel):
    """The screen an approval question was asked about (KAN-538), so a yes can be checked against it."""

    picture: str | None = None  # the screenshot's path
    address: str | None = None  # a digest of the full page address, never the address: it can hold tokens
    window: str | None = None  # the window in front (desktop on Windows)
    area: tuple[int, int, int, int] | None = None  # its rect in picture pixels: left, top, width, height
    origin: tuple[int, int] = (0, 0)  # the captured monitor's left and top
    gates: list[str] = Field(default_factory=list)  # gates already approved for this action
    asks: int = 0  # how many times it was asked again because the screen changed
    at: float | None = None  # when the picture was taken, epoch seconds: a clock moves on with it


class PendingApproval(StrictModel):
    """What a paused run waits on from the person (KAN-226), saved so a restart keeps it.
    Gate fields are None for a model-confirmation pause, which has an audit event and no gate."""

    fingerprint: str | None = None
    gate: str | None = None
    category: str = ""
    verdict: str = ""
    start_url: str | None = None
    audit: dict[str, str | int] | None = None
    reason: str | None = None
    # A page dialog the executor cancelled (KAN-172): its kind and message.
    dialog_kind: str | None = None
    dialog_message: str | None = None
    # A tool call raised it, so a yes never replays the turn (KAN-446).
    dialog_from_tool: bool = False
    # A type the dialog stopped after its focus click, so no text was sent (KAN-470).
    dialog_untyped: bool = False
    # KAN-557: a yes would type a saved secret (or might: the held call cannot be read). The phone cannot give it.
    uses_secret: bool = False
    # KAN-538: the screen the question was asked about, and the digest of the action it was about (None: the
    # calls a backend holds, which name no single action).
    screen: ShownScreen | None = None
    screen_fingerprint: str | None = None


class PauseAction(StrictModel):
    """The action a pause holds, in plain words for a page (KAN-584). Display only."""

    do: str  # completes "Can I ...?"; masked, one line
    yes: str | None = None  # completes "Yes, ..."
    named: bool = False  # False when ``do`` is vague (a click by position, an Enter key)


class GiveUpWait(StrictModel):
    """A give-up that waits for the person before the task ends (KAN-634). Both texts are masked."""

    reason: str  # what ``failure_detail`` will be if the task ends
    said: str  # the model's own words, shown to the person
    cause: RunFailureCause
    stop_reason: StopReason
    until: float  # epoch seconds


class AgentState(StrictModel):
    """Local typed state stored for a single agent run."""

    run_id: str = Field(min_length=1)
    intent: str = Field(min_length=1)
    start_url: str | None = Field(default=None, min_length=1)
    headless: bool | None = None
    benchmark: str | None = Field(default=None, min_length=1)
    status: RunStatus
    current_subgoal: str | None = Field(default=None, min_length=1)
    # KAN-388 (OPERON_RUNNING_PLAN): the model's own last plan, saved as it wrote it. Nothing acts on it.
    running_plan: RunningPlan | None = None
    # KAN-396 (OPERON_SUBTASK_PLANNER): None when the planner model is off.
    subtask_planner: SubtaskPlannerState | None = None
    # KAN-393 (a run started with review_plan): "wanted" until a decision is held for the person, "waiting"
    # while they look at the plan, "done" once they OK it. None: not asked for. Not None also keeps the
    # running plan on for this run.
    plan_review: Literal["wanted", "waiting", "done"] | None = None
    step_count: int = Field(default=0, ge=0)
    max_steps: int = Field(default=25, ge=1, le=200)
    # KAN-550: the limits this run started with (None: no limit, as on runs saved before them), and the time
    # spent inside its steps so far. A wait for the person is in no step, so it does not count.
    max_cost_usd: float | None = None
    max_minutes: float | None = None
    max_step_seconds: float | None = None
    active_seconds: float = Field(default=0.0, ge=0)
    # KAN-624: a model of the run with no price when it started, so ``max_cost_usd`` may not stop it.
    unpriced_model: str | None = None
    observation_history: list[ScreenPerception] = Field(default_factory=list)
    action_history: list[ExecutedAction] = Field(default_factory=list)
    verification_history: list[VerificationResult] = Field(default_factory=list)
    retry_counts: dict[str, int] = Field(default_factory=dict)
    # KAN-208: the independent checks of the model's "done" (OPERON_DONE_CHECK): how many ran
    # ("checked") and how they came out ("accepted", "rejected", "error"). With OPERON_DONE_PROOF
    # (KAN-332) it also holds "proof_notes": how many unproven dones were sent back as a note.
    done_checks: dict[str, int] = Field(default_factory=dict)
    # KAN-407: the intent checks of risky auto-approved actions (OPERON_INTENT_CHECK): how many ran
    # ("checked": checks run, each a model call, or a pause where no call could be made, such as a withheld
    # instruction) and how they came out ("fits", "does_not_fit", "error"). "too_long" counts the
    # pauses where an argument was too long for the checker to read whole: no call was made, so it is not
    # in "checked" and has no verdict.
    intent_checks: dict[str, int] = Field(default_factory=dict)
    # KAN-407: what the person said after the start (a correction, a decline's words, a hand-back note, a
    # message), oldest first and bounded. Only text the person sent (Operon's fixed decline and hand-back
    # wording is left out); the intent check reads it as their later instructions. Filled only with
    # OPERON_INTENT_CHECK on; empty on runs saved before the field existed.
    person_instructions: list[str] = Field(default_factory=list)
    # One id per entry above, to pair a saved copy with the person's own words held in memory. Unique across
    # restarts; runs saved before the field existed have fewer ids than entries (the older entries have none).
    person_instruction_ids: list[str] = Field(default_factory=list)
    # KAN-158: errors the loop caught and carried on from, by site (see
    # AgentLoop._recovered); reported per task by the live benchmarks.
    recovered_errors: dict[str, int] = Field(default_factory=dict)
    # KAN-274: run totals of which way the model acted, and of refused / empty structure calls.
    action_channels: dict[str, int] = Field(default_factory=dict)
    structure_problems: dict[str, int] = Field(default_factory=dict)
    target_failure_counts: dict[str, int] = Field(default_factory=dict)
    progress_state: ProgressState = Field(default_factory=ProgressState)
    artifact_paths: list[str] = Field(default_factory=list)
    # Fields marked ``ending`` hold how the run ended; ``AgentState.reopen()`` clears them all (KAN-378).
    stop_reason: StopReason | None = Field(default=None, json_schema_extra={"ending": True})
    # KAN-175: the one cause a failed run ended with, and its text (an error message,
    # the model's reason). Set once by operon.agent.failure_cause.note_failure; None on
    # runs that did not fail and on runs saved before the field existed.
    failure_cause: RunFailureCause | None = Field(default=None, json_schema_extra={"ending": True})
    failure_detail: str | None = Field(default=None, json_schema_extra={"ending": True})
    # KAN-635: the kind of model error behind an ``api_error``; None when unknown.
    model_error_kind: ModelErrorKind | None = Field(default=None, json_schema_extra={"ending": True})
    hitl_message: str | None = Field(default=None, description="LLM-generated message shown to the human when a run pauses for intervention")
    force_fresh_perception: bool = Field(default=False, description="When True the loop waits an extra settle delay before the next capture, then resets. Set by a hand-back after a takeover.")
    # Leftover from the full harness. Nothing reads it. Kept so a run saved before
    # KAN-194 still loads: the state model rejects a field it does not know.
    last_rule_trace: str | None = None
    # Signals whether this run originated from an observable client
    # ("observable") or was launched programmatically/via benchmark ("batch").
    # Observable clients use this to decide whether to auto-attach the live CDP view.
    # Only observable runs open the CDP debug port (9222); batch browsers never do.
    mode: str = Field(default="batch", pattern=r"^(observable|batch)$")
    # Which loop drives the run. Saved so a restarted server (or /app) routes the run
    # to the right loop; None on runs saved before the field existed.
    environment: str | None = Field(default=None, pattern=r"^(browser|desktop)$")
    # Front door (KAN-89). The run's permission mode (ask | risky | auto); None means
    # the server default (OPERON_PERMISSION_MODE).
    permission_mode: str | None = Field(default=None, pattern=r"^(ask|risky|auto)$")
    # KAN-397: the absolute paths of the files the person uploaded with the task, and the one folder they
    # let the run work in. Saved raw: a resumed run reads and guards by them.
    task_files: list[str] = Field(default_factory=list)
    # KAN-640: each uploaded file's size and hash as uploaded, in ``task_files``'s order, so a file the run
    # changed is not passed off as the person's when the task is run again. Empty on older runs.
    task_file_digests: list[str] = Field(default_factory=list)
    work_folder: str | None = None
    # KAN-554: a follow-up run names the ended run it follows, holds a masked account of it for the model, and
    # what the person asked before (their words only, for the calls that judge or plan). Empty on other runs.
    follow_up_of: str | None = None
    # KAN-640: the ended run this one was started from with "Run again with changes".
    compare_with: str | None = None
    earlier_task: str | None = None
    earlier_requests: list[str] = Field(default_factory=list)
    # An earlier run of the chain was given files or a folder, so the account may quote them (the export says so).
    earlier_given_files: bool = False
    # KAN-557: started from a paired phone. Kept for the whole run, whoever resumes it: no file or shell
    # tools (agent/phone_limits.py), and only these runs are seen on the phone's port.
    from_phone: bool = False
    # KAN-639: what the task switched itself, saved in the run's first write; every other ability follows the
    # server's settings as they are. None: no choice.
    abilities: dict[str, bool] | None = None
    # KAN-639: which of them differed from the server's settings when the run started, for the page. None beside
    # ``abilities``: a record that holds every value (abilities.own_choice).
    abilities_changed: dict[str, bool] | None = None
    # KAN-625, KAN-626: the model this run's steps are asked of, fixed for the whole run. None: not recorded
    # (a run saved before, or another model service).
    model: str | None = None
    # True while the person has taken over the screen; no step runs until they hand back.
    in_takeover: bool = False
    # KAN-204: how many replies in a row had words only and no action (reset by any action
    # or by a person's answer). The thin recovery stops the run at 3.
    words_only_streak: int = Field(default=0, ge=0, json_schema_extra={"ending": True})
    # KAN-509: how many cut-off replies came in a row; the last allowed one pauses the run.
    cut_off_streak: int = Field(default=0, ge=0, json_schema_extra={"ending": True})
    takeover_count: int = Field(default=0, ge=0)
    # Gate pauses the person approved.
    approval_count: int = Field(default=0, ge=0)
    # Why the run is paused for the person (the gate's or the model's own words).
    pause_reason: str | None = Field(default=None, json_schema_extra={"ending": True})
    # KAN-584: the held action of that pause, for display; None when the pause holds none.
    pause_action: PauseAction | None = Field(default=None, json_schema_extra={"ending": True})
    # KAN-575: the model's own question (masked) while the run waits on the answer; None otherwise. Apart from
    # ``pause_reason``, which a restart overwrites.
    model_question: str | None = Field(default=None, json_schema_extra={"ending": True})
    # KAN-633: the ready-made answers of that question, as offered; empty when none are.
    model_choices: list[str] = Field(default_factory=list, json_schema_extra={"ending": True})
    # KAN-580: the person pressed Stop on the Run room page (a CLI or API stop leaves it False).
    stopped_by_person: bool = Field(default=False, json_schema_extra={"ending": True})
    # KAN-634: set while a give-up waits for the person; None otherwise.
    give_up_wait: GiveUpWait | None = Field(default=None, json_schema_extra={"ending": True})
    # KAN-634: how many times a give-up waited, for the report.
    gave_up_waits: int = Field(default=0, ge=0)
    # KAN-226: what the pause waits on, so an approval survives a restart; None otherwise.
    pending_approval: PendingApproval | None = None

    def cancel_ask(self) -> None:
        """Drop the question this pause was asking. A start page, if one was waiting, stays.

        The question is ``hitl_message``, ``pause_reason``, ``model_question`` (with
        ``model_choices``) and ``pending_approval.reason``.
        A takeover cancels the approval, so those three go together: a later yes must not
        answer a question this transition already dropped (KAN-236).
        """
        self.hitl_message = None
        self.pause_reason = None
        self.pause_action = None
        self.model_question = None
        self.model_choices = []
        self.give_up_wait = None
        pending = self.pending_approval
        if pending is not None:
            self.pending_approval = PendingApproval(start_url=pending.start_url)

    def question_id(self) -> str:
        """A short name for what this pause asks (KAN-473): a yes that names another question is refused.

        A pause the run asked for itself adds ``step_count``: nothing else tells apart two questions in the
        same words. A plain Pause by hand (no stop reason) leaves it out, so the step in flight can finish
        without changing what "Continue" answers."""
        pending = self.pending_approval
        asked = (pending.reason if pending is not None else None) or self.pause_reason or self.hitl_message
        parts: list[Any] = [self.run_id, asked, pending.model_dump(mode="json") if pending is not None else None]
        if self.stop_reason is StopReason.WAITING_FOR_USER:
            parts.append(self.step_count)
        if self.model_choices:  # KAN-633: only then, so every other question keeps its id
            parts.append(self.model_choices)
        if self.give_up_wait is not None:  # KAN-634: only then, as above
            parts.append(self.give_up_wait.model_dump(mode="json"))
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("ascii")).hexdigest()[:16]

    def reopen(self, *, end_marker_only: bool = False) -> None:
        """Forget how the run ended, because it is going on (KAN-378).

        Every field marked ``ending`` goes back to its default, so no resume path keeps its own
        shorter list. The caller reads ``interrupted_from`` first if it needs where the run was.
        ``end_marker_only=True`` is for ``RunStore.set_status`` ending a still-interrupted run again:
        only ``ended_at`` (the run.jsonl end-row marker) is cleared, so that ending writes its own
        row; the stop reason and failure the caller just set, and ``interrupted_from``, stay.
        """
        if end_marker_only:
            self.ended_at = None
            return
        for name, info in type(self).model_fields.items():
            extra = info.json_schema_extra
            if isinstance(extra, dict) and extra.get("ending"):
                setattr(self, name, info.get_default(call_default_factory=True))

    # OPERON_CHECKPOINTS (KAN-80): what the run was doing when the process died (running,
    # pending or waiting_for_user), kept while stop_reason is "interrupted". A run that
    # was waiting for the person re-pauses on resume instead of continuing.
    interrupted_from: RunStatus | None = Field(default=None, json_schema_extra={"ending": True})
    # KAN-257: when the run was created, and when its end row was written to run.jsonl
    # (cleared when a restart-interrupted run is resumed, so its next ending writes its own).
    # None on runs saved before the fields existed.
    started_at: datetime | None = None
    ended_at: datetime | None = Field(default=None, json_schema_extra={"ending": True})
    # KAN-85: the step-efficiency score (agent/efficiency.py), saved when the run ends.
    efficiency: dict[str, Any] | None = None
    # KAN-85 (OPERON_LOOP_FLAG): count, first_step, last_step and last pattern of the steps where the
    # progress tracker reported a loop. None when the flag is off or no loop was seen.
    loop_flag: dict[str, Any] | None = None
    # KAN-574 (OPERON_STUCK_MODEL): one {step, model, reason, fell_back} per step that asked the stronger model.
    stuck_model_steps: list[dict[str, Any]] | None = None
