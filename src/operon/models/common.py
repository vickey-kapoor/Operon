"""Shared strict model primitives and API-facing DTOs."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator


class StrictModel(BaseModel):
    """Base model that forbids undeclared fields across all schemas."""

    # The error text leaves the input out (KAN-504): pydantic shortens it mid-value, so the masker would miss a secret.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class RunStatus(StrEnum):
    """Lifecycle states for a local agent run."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_USER = "waiting_for_user"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class LoopStage(StrEnum):
    """Named stages of the core control loop."""

    ORCHESTRATE = "orchestrate"
    CAPTURE = "capture"
    PERCEIVE = "perceive"
    UPDATE_STATE = "update_state"
    CHOOSE_ACTION = "choose_action"
    EXECUTE = "execute"
    VERIFY = "verify"
    RECOVER = "recover"


class FailureCategory(StrEnum):
    """Explicit failure categories used across execution, verification, and recovery."""

    BENCHMARK_PRECONDITION_FAILED = "benchmark_precondition_failed"
    PRE_STEP_PERCEPTION_FAILED = "pre_step_perception_failed"
    MODEL_BLOCKED = "model_blocked"
    PERCEPTION_LOW_QUALITY = "perception_low_quality"
    AMBIGUOUS_TARGET_CANDIDATES = "ambiguous_target_candidates"
    SELECTOR_SCORE_BELOW_THRESHOLD = "selector_score_below_threshold"
    SELECTOR_NO_CANDIDATES_AFTER_FILTERING = "selector_no_candidates_after_filtering"
    TARGET_UNLABELED_INSUFFICIENT_GROUNDING = "target_unlabeled_insufficient_grounding"
    TARGET_ACTION_INCOMPATIBLE = "target_action_incompatible"
    SELECTOR_RECOVERY_USED = "selector_recovery_used"
    SELECTOR_RECOVERY_FAILED = "selector_recovery_failed"
    TARGET_RERESOLUTION_FAILED = "target_reresolution_failed"
    TARGET_RERESOLUTION_AMBIGUOUS = "target_reresolution_ambiguous"
    STALE_TARGET_BEFORE_ACTION = "stale_target_before_action"
    TARGET_SHIFTED_BEFORE_ACTION = "target_shifted_before_action"
    TARGET_LOST_BEFORE_ACTION = "target_lost_before_action"
    FOCUS_VERIFICATION_FAILED = "focus_verification_failed"
    FOCUS_STOLEN = "focus_stolen"
    CLICK_BEFORE_TYPE_FAILED = "click_before_type_failed"
    TYPE_VERIFICATION_FAILED = "type_verification_failed"
    CLICK_NO_EFFECT = "click_no_effect"
    CHECKBOX_VERIFICATION_FAILED = "checkbox_verification_failed"
    SELECT_VERIFICATION_FAILED = "select_verification_failed"
    EXECUTION_NO_PROGRESS = "execution_no_progress"
    REPEATED_ACTION_WITHOUT_PROGRESS = "repeated_action_without_progress"
    REPEATED_TARGET_WITHOUT_PROGRESS = "repeated_target_without_progress"
    REPEATED_FAILURE_LOOP = "repeated_failure_loop"
    NO_MEANINGFUL_PROGRESS_ACROSS_STEPS = "no_meaningful_progress_across_steps"
    SUBGOAL_ALREADY_COMPLETED = "subgoal_already_completed"
    EXECUTION_TARGET_NOT_FOUND = "execution_target_not_found"
    EXECUTION_TARGET_NOT_EDITABLE = "execution_target_not_editable"
    EXECUTION_ERROR = "execution_error"
    PICKER_NOT_DETECTED = "picker_not_detected"
    FILE_NOT_REFLECTED = "file_not_reflected"
    EXPECTED_OUTCOME_NOT_MET = "expected_outcome_not_met"
    UNCERTAIN_SCREEN_STATE = "uncertain_screen_state"
    RETRY_LIMIT_REACHED = "retry_limit_reached"
    MAX_STEP_LIMIT_REACHED = "max_step_limit_reached"
    # KAN-550: the run reached its dollar limit, or its task or step time limit.
    COST_LIMIT_REACHED = "cost_limit_reached"
    TIME_LIMIT_REACHED = "time_limit_reached"
    # KAN-175: the model itself called the run a failure (thin harness "gave up").
    MODEL_GAVE_UP = "model_gave_up"
    # KAN-204: the model replied with words only, no action, 3 times in a row.
    MODEL_ONLY_TALKED = "model_only_talked"
    HUMAN_INTERVENTION_REQUIRED = "human_intervention_required"


class StopReason(StrEnum):
    """Terminal reasons for ending a run."""

    STOP_BEFORE_SEND = "stop_before_send"
    FORM_SUBMITTED_SUCCESS = "form_submitted_success"
    TASK_COMPLETED = "task_completed"
    COMPLETION_UNVERIFIED = "completion_unverified"
    BENCHMARK_PRECONDITION_FAILED = "benchmark_precondition_failed"
    PRE_STEP_PERCEPTION_FAILED = "pre_step_perception_failed"
    MODEL_BLOCKED = "model_blocked"
    PERCEPTION_LOW_QUALITY = "perception_low_quality"
    AMBIGUOUS_TARGET_CANDIDATES = "ambiguous_target_candidates"
    SELECTOR_SCORE_BELOW_THRESHOLD = "selector_score_below_threshold"
    SELECTOR_NO_CANDIDATES_AFTER_FILTERING = "selector_no_candidates_after_filtering"
    TARGET_UNLABELED_INSUFFICIENT_GROUNDING = "target_unlabeled_insufficient_grounding"
    TARGET_ACTION_INCOMPATIBLE = "target_action_incompatible"
    SELECTOR_RECOVERY_USED = "selector_recovery_used"
    SELECTOR_RECOVERY_FAILED = "selector_recovery_failed"
    TARGET_RERESOLUTION_FAILED = "target_reresolution_failed"
    TARGET_RERESOLUTION_AMBIGUOUS = "target_reresolution_ambiguous"
    STALE_TARGET_BEFORE_ACTION = "stale_target_before_action"
    TARGET_SHIFTED_BEFORE_ACTION = "target_shifted_before_action"
    TARGET_LOST_BEFORE_ACTION = "target_lost_before_action"
    FOCUS_VERIFICATION_FAILED = "focus_verification_failed"
    CLICK_BEFORE_TYPE_FAILED = "click_before_type_failed"
    TYPE_VERIFICATION_FAILED = "type_verification_failed"
    CLICK_NO_EFFECT = "click_no_effect"
    CHECKBOX_VERIFICATION_FAILED = "checkbox_verification_failed"
    SELECT_VERIFICATION_FAILED = "select_verification_failed"
    EXECUTION_NO_PROGRESS = "execution_no_progress"
    REPEATED_ACTION_WITHOUT_PROGRESS = "repeated_action_without_progress"
    REPEATED_TARGET_WITHOUT_PROGRESS = "repeated_target_without_progress"
    REPEATED_FAILURE_LOOP = "repeated_failure_loop"
    NO_MEANINGFUL_PROGRESS_ACROSS_STEPS = "no_meaningful_progress_across_steps"
    SUBGOAL_ALREADY_COMPLETED = "subgoal_already_completed"
    RETRY_LIMIT_REACHED = "retry_limit_reached"
    MAX_STEP_LIMIT_REACHED = "max_step_limit_reached"
    COST_LIMIT_REACHED = "cost_limit_reached"  # KAN-550
    TIME_LIMIT_REACHED = "time_limit_reached"  # KAN-550
    # KAN-204: the model replied with words only, no action, 3 times in a row.
    MODEL_ONLY_TALKED = "model_only_talked"
    WAITING_FOR_USER = "waiting_for_user"
    # The process died while the run was in flight (OPERON_CHECKPOINTS, KAN-80); the run
    # waits, with this reason, for an explicit resume.
    INTERRUPTED = "interrupted"


class ModelErrorKind(StrEnum):
    """KAN-635: what an ``api_error`` was, from what the provider's reply said (never its words)."""

    KEY_REFUSED = "key_refused"
    LIMIT_REACHED = "limit_reached"  # too many requests, or a limit used up
    SERVICE_PROBLEM = "service_problem"
    NOT_REACHED = "not_reached"  # no connection, or no answer in time
    MODEL_UNAVAILABLE = "model_unavailable"  # the service has no such model for this key


class RunFailureCause(StrEnum):
    """KAN-175: the one cause a failed run ended with, from a fixed list a bench can group by.

    The loop and API store the first thirteen in ``AgentState.failure_cause``, except ``needs_user``
    and ``cancelled``, which ``cause_from_state`` derives from the run's status. The last four are
    for benchmark reports only: the bench could not finish the task (``timeout``,
    ``bench_error``), the run said done but the grader disagreed (``wrong_result``), or no
    known cause fits (``other``).

    ``environment_error`` (KAN-369): the machine the agent drives (its VM or guest server) failed,
    not the model.
    """

    MAX_STEPS = "max_steps"
    COST_LIMIT = "cost_limit"
    TIME_LIMIT = "time_limit"
    MODEL_GAVE_UP = "model_gave_up"
    MODEL_ONLY_TALKED = "model_only_talked"
    API_ERROR = "api_error"
    ENVIRONMENT_ERROR = "environment_error"
    MODEL_BLOCKED = "model_blocked"
    PERCEPTION_FAILED = "perception_failed"
    RUN_CRASHED = "run_crashed"
    NEEDS_USER = "needs_user"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    TIMEOUT = "timeout"
    BENCH_ERROR = "bench_error"
    WRONG_RESULT = "wrong_result"
    OTHER = "other"


class ResumeRequest(StrictModel):
    """Resume a run that is paused waiting for user input."""
    run_id: str = Field(min_length=1)
    # KAN-473: ``waiting.question`` from the run's status; a yes for another question is refused.
    question: str | None = Field(default=None, max_length=64)


# Longest task text a run accepts. 500 rejected real tasks (an OSWorld task is 736 characters,
# KAN-169), and the text is a few hundred tokens a step at most, so the cap is a guard against
# absurd input, not a style limit.
MAX_INTENT_CHARS = 4000
MAX_MODEL_CHARS = 200  # a model id a task names (KAN-625)


class TaskFile(StrictModel):
    """One file uploaded with a task (KAN-397): its name and its content in base64."""

    name: str = Field(min_length=1, max_length=255)
    data: str = Field(repr=False)


class RunTaskRequest(StrictModel):
    intent: str = Field(min_length=1, max_length=MAX_INTENT_CHARS)
    start_url: str | None = Field(default=None, min_length=1)
    headless: bool | None = None
    benchmark: str | None = Field(default=None, min_length=1)
    mode: str = Field(default="batch", pattern=r"^(observable|batch)$")
    max_steps: int = Field(default=25, ge=1, le=200)
    # KAN-550: where this run stops by itself. None = the setting (OPERON_MAX_TASK_USD, ...); 0 = no limit.
    max_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_minutes: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_step_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    # ask | risky | auto (see agent/policy/trust_gate.py); None = OPERON_PERMISSION_MODE.
    permission_mode: str | None = Field(default=None, pattern=r"^(ask|risky|auto)$")
    # KAN-205: hide every window (Win+D) before a desktop run starts. None = only when the run is
    # a benchmark run or runs on a throwaway machine (sandbox, container, VM), never on your own PC.
    clear_desktop: bool | None = None
    # KAN-393: pause before the first action so the person can check, edit or replace the model's plan.
    review_plan: bool = False
    # KAN-397 (OPERON_TASK_FILES): files saved into the run's own folder, or one folder the run may use.
    files: list[TaskFile] = Field(default_factory=list, max_length=10)
    work_folder: str | None = Field(default=None, min_length=1, max_length=4096)
    # KAN-554: the ended run this task follows up on. It is only read.
    follow_up_of: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    # KAN-640: the ended run this one is a second try of, to be compared with it.
    compare_with: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    # KAN-625, KAN-626: the model picked for this task. None: the default, or the followed run's model.
    model: str | None = Field(default=None, min_length=1, max_length=MAX_MODEL_CHARS)
    # KAN-557: started from a paired phone. It only ever takes powers away (agent/phone_limits.py).
    from_phone: bool = False
    # KAN-639: abilities this task switches on or off (agent/abilities.py); None: the server's settings.
    abilities: dict[str, StrictBool] | None = Field(default=None, max_length=64)

    @field_validator("intent", mode="before")
    @classmethod
    def strip_intent_whitespace(cls, v: str) -> str:
        if isinstance(v, str):
            stripped = v.strip()
            if not stripped:
                raise ValueError("intent must not be blank or whitespace-only")
            return stripped
        return v


class StepRequest(StrictModel):
    run_id: str = Field(min_length=1)


class RunResponse(StrictModel):
    run_id: str = Field(min_length=1)
    status: RunStatus
    intent: str = Field(min_length=1)
    step_count: int = Field(ge=0)
    hitl_message: str | None = None
    # KAN-85: step-efficiency score; set on the GET run endpoints.
    efficiency: dict[str, Any] | None = None


class StopRunRequest(StrictModel):
    """Request to cancel an active run."""

    run_id: str = Field(min_length=1)


class CleanupRequest(StrictModel):
    """Request to clean up resources from a completed desktop run."""
    run_id: str = Field(min_length=1)


class CleanupResponse(StrictModel):
    """Result of a desktop run cleanup."""
    run_id: str = Field(min_length=1)
    closed_count: int = Field(ge=0)
    detail: str = Field(min_length=1)


class HealthResponse(StrictModel):
    status: str = Field(min_length=1)
    # How long this server's own run environment may take to start (seconds, 0 for the live desktop): a
    # remote client outwaits it on a start request. Absent on an older server.
    start_budget_s: float | None = None
