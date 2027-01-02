from __future__ import annotations

import base64
import dataclasses
import json
import logging
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from operon.agent import structure
from operon.agent import tools as _tools
from operon.agent._agent_utils import saved_usage
from operon.agent.actions import zoom as _zoom
from operon.agent.actions.translation import (
    KeyHold,
    build_policy_decision,
    calls_run,
    normalize_computer_use_actions,
    translate_computer_use_action,
)
from operon.agent.ask_user import (
    ASK_USER,
    ASKED_MIXED,
    GEMINI_DECLARATION,
    ask_user_instruction,
    ask_user_on,
    question_action,
)
from operon.agent.backends.base import (
    AgentBackend,
    BackendCompatibilityError,
    ModelBlockedError,
    drop_replaced,
    restore_hints,
    snapshot_hints,
)
from operon.agent.backends.model_adapter.backend import GAVE_UP_PREFIX
from operon.agent.batch_hint import batch_instruction
from operon.agent.cut_off import CUT_OFF_NOTE, cut_off_payload, gemini_cut_off
from operon.agent.follow_up import earlier_task_note
from operon.agent.perception.smart_capture import LABEL, ExtraImage
from operon.agent.prompt_version import tool_text
from operon.agent.running_plan import (
    plan_ends_task,
    plan_prompt_text,
    plan_reminder,
    strip_plan_block,
    visible_words,
)
from operon.agent.short_context import (
    ONLY_CLICKED,
    dialog_stop_text,
    gemini_contents_for_model,
    ran_first,
)
from operon.agent.structure import STRUCTURE_TOOL_NAMES
from operon.agent.task_files import task_files_note
from operon.agent.task_suffix import task_suffix
from operon.clients.gemini_computer_use import (
    GeminiComputerUseClient,
    GeminiComputerUseError,
    GeminiPromptBlockedError,
    current_model_override,
    use_declarations,
    use_model,
)
from operon.core.answer_text import safe_cut
from operon.core.running_plan_switch import running_plan_on
from operon.core.secret_text import saved_json, saved_text
from operon.core.settings import get_settings, in_task_settings
from operon.core.text_parts import join_text_parts, whole_characters
from operon.core.untrusted import is_marked_fetch, mark, mark_focus_titles
from operon.models.capture import CaptureFrame
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.logs import ModelDebugArtifacts
from operon.models.perception import PageHint, ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.state import AgentState
from operon.models.usage import NO_MODEL_CALL, ModelUsage
from operon.store.background_writer import bg_writer

logger = logging.getLogger(__name__)

# When Gemini blocks a request, retry once with only this many recent screenshots.
BLOCK_RETRY_KEEP_SCREENSHOTS = 3


def _with_recent_screenshots_only(
    contents: list[dict], keep: int = BLOCK_RETRY_KEEP_SCREENSHOTS, *, mark: bool = False
) -> list[dict]:
    """Copy of contents with inline screenshots dropped from all but the last ``keep`` turns that have one.

    ``mark`` leaves a short text placeholder where a screenshot was dropped (OPERON_KEEP_SCREENSHOTS).
    """
    with_image = [
        i for i, c in enumerate(contents) if any("inline_data" in p for p in c.get("parts", []))
    ]
    stale = set(with_image[:-keep] if keep > 0 else with_image)
    pruned: list[dict] = []
    for i, content in enumerate(contents):
        if i not in stale:
            pruned.append(content)
            continue
        if mark:
            parts = [{"text": "(earlier screenshot omitted)"} if "inline_data" in p else p for p in content["parts"]]
        else:
            parts = [p for p in content["parts"] if "inline_data" not in p]
        pruned.append({**content, "parts": parts or [{"text": "(earlier screenshot omitted)"}]})
    return pruned


def _with_step_images(contents: list[dict], images: list[ExtraImage]) -> list[dict]:
    """``contents`` with the step's extra pictures (KAN-571) after the last turn's parts, in a copy; ``contents``
    itself when there are none."""
    if not images:
        return contents
    extra = [{"text": LABEL}, *({"inline_data": {"mime_type": i.media_type, "data": i.b64}} for i in images)]
    return [*contents[:-1], {**contents[-1], "parts": [*contents[-1]["parts"], *extra]}]


# Google's documented value for history written by another model; it calls it a last resort.
_SKIP_SIGNATURE = "skip_thought_signature_validator"
_SIGNATURE_KEYS = ("thoughtSignature", "thought_signature")


def _without_signatures(contents: list[dict], turns: list[dict]) -> list[dict] | None:
    """A copy of ``contents`` with the thought signatures of ``turns`` replaced; None when they carry none."""
    changed = False
    out: list[dict] = []
    for content in contents:
        if not any(content is turn for turn in turns):
            out.append(content)
            continue
        parts = []
        for part in content.get("parts", []):
            signed = [key for key in _SIGNATURE_KEYS if key in part]
            changed = changed or bool(signed)
            parts.append({**part, **{key: _SKIP_SIGNATURE for key in signed}})
        out.append({**content, "parts": parts})
    return out if changed else None


@dataclass(slots=True)
class _ConversationState:
    contents: list[dict] = field(default_factory=list)
    pending_function_names: list[str] = field(default_factory=list)
    acknowledged_actions: int = 0
    # Calls the model marked require_confirmation: the run paused on them, and the
    # next perceive (only reached after the user resumes) runs them as approved.
    held_calls: list[dict] = field(default_factory=list)
    # Calls of the open turn that ran before the held or replayed ones (KAN-452).
    turn_ran: int = 0
    # A page dialog stopped the first held or replayed call, which ran at least in part (KAN-472).
    turn_part_ran: bool = False
    turn_untyped: bool = False  # no run of that call typed; read only with turn_part_ran (KAN-470)
    # Per translated call, the turn's action count after it (``calls_run``).
    action_ends: list[int] = field(default_factory=list)
    # The person confirmed a call of the open turn: its answer says so, also when a later question
    # leaves only the rest of the turn to replay, or is declined (KAN-459).
    acknowledge_safety: bool = False
    # Set when the user declined the held calls: the next answer to the model's
    # open calls reports this instead of an outcome, since they never ran.
    declined_reason: str | None = None
    # Keys the model is holding down (key_down without its key_up yet); they join
    # its next key press, which may come several turns later.
    key_hold: KeyHold = field(default_factory=KeyHold)
    # The hold as the open calls would leave it. It replaces ``key_hold`` only once
    # those calls ran: a batch that failed part-way, or calls dropped by a re-look,
    # must not leave a key held that the model never got to press.
    pending_hold: KeyHold | None = None
    # The calls of the model's latest turn, until they run or are set aside: a gate
    # pause holds them so the person's approval runs exactly what the model asked.
    last_calls: list[dict] = field(default_factory=list)
    # The model's stated reason for ``last_calls`` / ``held_calls``: replaying held
    # calls keeps it, so a later gate (the trust gate reads it) still sees it.
    last_rationale: str | None = None
    held_rationale: str | None = None
    # Why the open calls did not run when a gate set them aside; the next answer
    # reports it instead of an outcome.
    not_run_reason: str | None = None
    # The model turns in ``contents`` that the stronger model wrote (KAN-574): the same dicts, not copies.
    strong_turns: list[dict] = field(default_factory=list)


# The "give up" tool (KAN-202). Gemini's computer use tool has no way to say a task
# cannot be done: a text reply after it has acted reads as "done". This custom
# function, declared next to the computer use tool, ends the run as given up with the
# model's reason, the same path the model backend's ``fail`` takes (Claude, GPT).
GIVE_UP = "give_up"
GIVE_UP_FUNCTION: dict = {
    "name": GIVE_UP,
    "description": (
        "Give up: the task cannot be done here. Call it alone, with a short reason, "
        "instead of replying with text. Never call it for a task that is done."
    ),
    "parameters": {
        "type": "object",
        "properties": {"reason": {"type": "string", "description": "Why the task cannot be done."}},
        "required": ["reason"],
    },
}
# Calls whose output comes back from the ToolExecutor: file tools and the structure tools (KAN-270).
_ANSWERED_TOOLS = frozenset(_tools.TOOL_NAMES) | frozenset(STRUCTURE_TOOL_NAMES)


# Tools whose answer can hold text from a file, a command, the screen or a web page (KAN-570). write_file's is
# Operon's own words.
_UNTRUSTED_TOOLS = _ANSWERED_TOOLS - {_tools.WRITE_FILE}


def _model_text(result: ToolOutput) -> str:
    """A tool's answer as the model reads it. The stored output stays as it is: the UI and task note parse it."""
    if result.tool not in _UNTRUSTED_TOOLS or (result.tool == _tools.HTTP_GET and is_marked_fetch(result.output)):
        return result.output
    return mark(result.output)


def _failure_text(executed: ExecutedAction) -> str:
    """A failed action's detail for the model, marked when a tool failed, since the detail quotes its answer."""
    detail = executed.detail or ""
    last = executed.tool_outputs[-1] if executed.tool_outputs else None
    if last is None or last.ok or last.tool not in _UNTRUSTED_TOOLS:
        return mark_focus_titles(detail)
    return mark(detail)


def _give_up_call(function_calls: list[dict]) -> dict | None:
    """The turn's give_up call, if the model made one."""
    return next((call for call in function_calls if call.get("name") == GIVE_UP), None)


def _ask_call(function_calls: list[dict]) -> dict | None:
    """The turn's ask_user call, if ``OPERON_ASK_USER`` is on and the model made one (KAN-575)."""
    if not ask_user_on():
        return None
    return next((call for call in function_calls if call.get("name") == ASK_USER), None)


def _give_up_reason(call: dict, rationale: object) -> str:
    reason = str((call.get("args") or {}).get("reason") or "").strip()
    if not reason:
        text = visible_words(str(rationale or "")).strip()
        reason = text or "no reason given"
    return reason


# Gemini finish reasons for a reply that ended normally. Anything else (MAX_TOKENS,
# MALFORMED_FUNCTION_CALL, SAFETY, RECITATION, ...) means the reply did not finish.
_CLEAN_FINISH_REASONS = frozenset({"STOP", "FINISH_REASON_STOP"})


def _requires_confirmation(call: dict) -> bool:
    decision = (call.get("args") or {}).get("safety_decision")
    return isinstance(decision, dict) and decision.get("decision") == "require_confirmation"


def _without_safety_decision(call: dict) -> dict:
    args = {key: value for key, value in (call.get("args") or {}).items() if key != "safety_decision"}
    return {**call, "args": args}


def _hold_after(calls: list[dict], hold: KeyHold) -> KeyHold:
    """The keys held once ``calls`` have run (``hold`` is what was held before them)."""
    if not calls:
        return hold
    after = hold.copy()
    # Only the keys are read, so the screen size does not matter.
    normalize_computer_use_actions(
        [_without_safety_decision(call) for call in calls], screen_width=1000, screen_height=1000, key_hold=after
    )
    return KeyHold(keys=after.keys)


def _cuts_cleanly(held_calls: list[dict], index: int, action_count: int) -> bool:
    """Whether held calls and actions are one to one, so ``index`` means the same in both."""
    return len(held_calls) == action_count and 0 <= index < action_count


class BrowserComputerUseBackend(AgentBackend):
    """Browser backend for Google Computer Use models.

    Protocol-level issues are surfaced as ``BackendCompatibilityError``.
    """

    _retry_suffix = (
        "\n\nRetry guidance:\n"
        "- A text-only response is not enough when a harmless browser tool action is available.\n"
        "- Prefer one concrete tool call that reveals more page structure.\n"
        "- If uncertain, choose a low-risk action like hover_at or scroll_at instead of waiting.\n"
    )

    def __init__(
        self,
        *,
        client: GeminiComputerUseClient,
        prompt_path: Path,
        browser_runtime=None,
        tools: tuple[str, ...] = (),
        extra_skill_text: str = "",
    ) -> None:
        self.client = client
        # Declare give_up next to the client's other custom functions (KAN-202). A client
        # with no declarations list (a scripted test client) is left as it is.
        declared = getattr(client, "function_declarations", None)
        if isinstance(declared, list) and not any(d.get("name") == GIVE_UP for d in declared):
            client.function_declarations = [*declared, GIVE_UP_FUNCTION]
        declared = getattr(client, "function_declarations", None)
        if ask_user_on() and isinstance(declared, list) and not any(d.get("name") == ASK_USER for d in declared):
            client.function_declarations = [*declared, GEMINI_DECLARATION]
        self.prompt_path = prompt_path
        self.browser_runtime = browser_runtime
        # The tools the client declares (RFC 0002); their skill notes join the prompt.
        self.tools = tuple(tools)
        self._prompt_template = prompt_path.read_text(encoding="utf-8")
        self._skill_text = _tools.skill_text(self.tools) + extra_skill_text
        self._cached_decisions: dict[str, PolicyDecision] = {}
        self._last_frames: dict[str, CaptureFrame] = {}
        self._last_debug_artifacts: ModelDebugArtifacts | None = None
        self._advisory_hints: dict[str, list[tuple[str, str]]] = {}
        self._conversations: dict[str, _ConversationState] = {}
        # Usage of a blocked (then retried) request, merged into the step's usage.
        self._blocked_usage: dict[str, ModelUsage] = {}
        # KAN-574: the runs whose next turn goes to the stronger model, what was asked of it, and the usage of
        # billed calls that failed before another model answered.
        self._stronger: dict[str, str] = {}
        self._stronger_calls: dict[str, dict[str, Any]] = {}
        self._failed_usage: dict[str, ModelUsage] = {}
        self._step_model: str | None = None  # the stronger model, when it did the latest step
        # Zoom before clicking on dense screens (KAN-82, OPERON_ZOOM; off by default).
        self.zoom = _zoom.zoom_settings()

    def prompt_texts(self) -> dict[str, str]:
        return {
            "template": self._prompt_template,
            "skills": self._skills(),
            "retry": self._retry_suffix,
            "hints_heading": self._hint_text([("{note}", "")]),
            "task_suffix": task_suffix(get_settings()),
            "batch": batch_instruction(),
            "plan": plan_prompt_text(running_plan_on(), None),
            "tools": tool_text({
                "functions": self._task_declarations() or getattr(self.client, "function_declarations", None),
                "environment": getattr(self.client, "environment", None),
                "excluded": getattr(self.client, "excluded_predefined_functions", None),
            }),
            **({"ask_user": ask_user_instruction()} if ask_user_on() else {}),
        }

    # KAN-639: what the settings decide is built once for the server, and again on each use inside a task's own.

    @property
    def zoom(self) -> _zoom.ZoomSettings:
        return _zoom.zoom_settings() if in_task_settings() else self._zoom

    @zoom.setter
    def zoom(self, value: _zoom.ZoomSettings) -> None:
        self._zoom = value

    def _skills(self) -> str:
        if not in_task_settings():
            return self._skill_text
        controls = structure.structure_skill_text() if structure.structure_enabled() else ""
        return _tools.skill_text(_tools.enabled_tools()) + controls

    def _task_declarations(self) -> list[dict[str, Any]] | None:
        """The custom tools a task with its own settings is offered, in the order they are built for the server
        (``build_browser_services``, then ``__init__``); None outside one."""
        built = getattr(self.client, "function_declarations", None)
        if not in_task_settings() or not isinstance(built, list):
            return None
        switched = {*_tools.TOOL_NAMES, *structure.STRUCTURE_TOOL_NAMES, GIVE_UP, ASK_USER}
        return [
            *(d for d in built if d.get("name") not in switched),
            *_tools.function_declarations(_tools.enabled_tools()),
            *(structure.function_declarations() if structure.structure_enabled() else []),
            GIVE_UP_FUNCTION,
            *([GEMINI_DECLARATION] if ask_user_on() else []),
        ]

    @property
    def model_label(self) -> str | None:
        return self._step_model or getattr(self.client, "model", None) or None

    def use_stronger_model(self, run_id: str, on: bool) -> str | None:
        model = get_settings().stuck_model if on else ""
        self._stronger_calls.pop(run_id, None)
        if model:
            self._stronger[run_id] = model
            return model
        self._stronger.pop(run_id, None)
        return None

    def take_stronger_call(self, run_id: str) -> dict[str, Any] | None:
        return self._stronger_calls.pop(run_id, None)

    async def perceive(self, screenshot: CaptureFrame, state: AgentState) -> ScreenPerception:
        # KAN-625: every call of the step goes to the run's own model; the stuck model's calls override it inside.
        with use_model(state.model), use_declarations(self._task_declarations()):
            return await self._perceive(screenshot, state)

    async def _perceive(self, screenshot: CaptureFrame, state: AgentState) -> ScreenPerception:
        # A step that fails before this ends must not report the previous step's files.
        self._last_debug_artifacts = None
        self._step_model = state.model
        self._last_frames[state.run_id] = screenshot
        step_dir = Path(screenshot.artifact_path).resolve().parent
        step_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = step_dir / "computer_use_prompt.txt"
        raw_path = step_dir / "computer_use_raw.json"
        parsed_path = step_dir / "computer_use_parsed.json"
        usage_path = step_dir / "computer_use_usage.json"

        zoom_usage = None
        # A step cancelled while perceiving did not count, so the next one uses this folder again: add to what
        # that call spent (KAN-596).
        await bg_writer.flush()
        earlier_usage = saved_usage(usage_path)

        def save_usage(usage: ModelUsage | None) -> ModelDebugArtifacts:
            """Add the step's billed, failed and earlier calls to ``usage`` and save the sum."""
            usage = _zoom.merge_usage(self._blocked_usage.pop(state.run_id, None), usage)
            # Second, so the record keeps the name of the model that answered.
            usage = _zoom.merge_usage(usage, self._failed_usage.pop(state.run_id, None))
            usage = _zoom.merge_usage(usage, earlier_usage)
            if usage is not None:
                bg_writer.enqueue(usage_path, usage.model_dump_json(indent=2))
            return ModelDebugArtifacts(
                prompt_artifact_path=str(prompt_path),
                raw_response_artifact_path=None,  # named only once saved (KAN-677)
                parsed_artifact_path=None,
                usage_artifact_path=str(usage_path) if usage is not None else None,
                usage=usage,
            )

        def save_cut_off() -> None:
            """A step with no answer still keeps what its calls cost."""
            failed = save_usage(None)
            if failed.usage is not None:
                self._last_debug_artifacts = failed

        # The client's answers for this step (retries and zoom included), saved below
        # so the run can be replayed (KAN-167).
        answers = getattr(self.client, "answers", None)
        if isinstance(answers, list):
            answers.clear()

        conversation = self._conversations.get(state.run_id)
        held_conversation = conversation if conversation is not None and conversation.held_calls else None
        model_turn = held_conversation is None
        response_payload: dict[str, Any]
        if held_conversation is not None:
            conversation = held_conversation
            # The run paused before these calls ran (the model's require_confirmation,
            # or an Operon gate) and the person approved: run them now, with no
            # model turn. Queued hints stay queued for the next turn.
            bg_writer.enqueue(prompt_path, f"{NO_MODEL_CALL}: running the calls the person approved.\n")
            held = conversation.held_calls
            function_calls = [_without_safety_decision(call) for call in held]
            conversation.held_calls = []
            conversation.last_calls = list(held)
            rationale = conversation.held_rationale or "Running the action the user confirmed."
            conversation.last_rationale = conversation.held_rationale
            conversation.held_rationale = None
            # The API rejects the answer to a require_confirmation call unless it
            # acknowledges the decision, and only those calls carry one.
            conversation.acknowledge_safety |= any(_requires_confirmation(call) for call in held)
            response_payload = {
                "function_call": function_calls[0],
                "function_calls": function_calls,
                "rationale": rationale,
            }
        else:
            saved_hints = snapshot_hints(self._advisory_hints, state.run_id)
            hints = self._take_hints(state)
            prompt = self._render_prompt(state, hints)
            bg_writer.enqueue(prompt_path, saved_text(prompt))
            try:
                response_payload = await self._run_with_retry(
                    prompt=prompt, screenshot=screenshot, state=state, hints=hints
                )
            except BaseException:
                # The model never saw these hints: queue them again for the next try.
                restore_hints(self._advisory_hints, saved_hints)
                # The step has no answer, but its billed calls still count towards the run's cost.
                save_cut_off()
                raise
            cut_off = gemini_cut_off(response_payload)
            asked = None if cut_off else _ask_call(response_payload.get("function_calls") or [])
            if (
                self.zoom.enabled
                and not cut_off
                and asked is None
                and _give_up_call(response_payload.get("function_calls") or []) is None
            ):
                try:
                    with use_model(self._stronger.get(state.run_id)):
                        response_payload, zoom_usage = await self._zoom_first_click(
                            response_payload, screenshot, state
                        )
                except BaseException:  # a stop or the step's time limit: the zoom does not catch those
                    save_cut_off()
                    raise
            self._step_model = self._stronger.get(state.run_id) or state.model
            function_calls = response_payload.get("function_calls") or []
            conversation = self._conversations[state.run_id]
            conversation.last_calls = list(function_calls)
            conversation.last_rationale = response_payload.get("rationale")
            if cut_off:
                # KAN-509: nothing of this turn runs or is held; the next turn answers its calls with why.
                conversation.last_calls = []
                conversation.not_run_reason = CUT_OFF_NOTE
            elif asked is not None:
                # KAN-575: nothing of this turn runs, so nothing is ever held for a yes.
                conversation.last_calls = []
                if len(function_calls) > 1:
                    conversation.not_run_reason = ASKED_MIXED
            elif _give_up_call(function_calls) is None and any(_requires_confirmation(call) for call in function_calls):
                conversation.held_calls = function_calls
                conversation.held_rationale = conversation.last_rationale

        if not model_turn:
            # No model call this step: the client's latest usage is the previous turn's,
            # and recording it again would count that turn twice.
            usage = None
        elif zoom_usage is None:
            usage = self._client_usage()
        else:
            # The client only remembers the zoom request; the step's turn is the one before it.
            usage = _zoom.merge_usage(zoom_usage[0], zoom_usage[1])
        # Before the reply is parsed, so a reply that cannot be handled keeps its cost.
        self._last_debug_artifacts = save_usage(usage if isinstance(usage, ModelUsage) else None).model_copy(
            update={"raw_response_artifact_path": str(raw_path)}
        )

        bg_writer.enqueue(raw_path, saved_json(response_payload, indent=2))
        if isinstance(answers, list) and answers:
            bg_writer.enqueue(step_dir / "computer_use_answers.json", saved_json(answers))

        perception_payload = response_payload.get("perception") or {}
        perception = self._build_perception(
            payload=perception_payload,
            screenshot_path=screenshot.artifact_path,
        )
        cut_off = model_turn and gemini_cut_off(response_payload)
        give_up = (
            _give_up_call(response_payload.get("function_calls") or [response_payload["function_call"]])
            if "function_call" in response_payload and not cut_off
            else None
        )
        asked = _ask_call(response_payload.get("function_calls") or []) if model_turn and not cut_off else None
        if cut_off:
            response_payload = {**response_payload, **cut_off_payload(state, self._all_words_of(response_payload))}
        elif asked is not None:
            response_payload = {
                **response_payload,
                "action": question_action(asked.get("args")),
                "active_subgoal": "ask the person",
            }
        elif give_up is not None:
            # The model gave up (KAN-202): the run ends as not done, with its reason.
            # Other calls in the same turn do not run.
            response_payload = {
                **response_payload,
                "action": {"action_type": ActionType.STOP.value},
                "rationale": f"{GAVE_UP_PREFIX}{_give_up_reason(give_up, response_payload.get('rationale'))}",
                "active_subgoal": "complete task",
            }
        elif "function_call" in response_payload:
            function_calls = response_payload.get("function_calls") or [response_payload["function_call"]]
            conversation = self._conversations.get(state.run_id)
            hold = conversation.key_hold.copy() if conversation is not None else KeyHold()
            ends: list[int] = []
            intents: list[str] = []
            response_payload = {
                **response_payload,
                "action": normalize_computer_use_actions(
                    function_calls,
                    screen_width=screenshot.width,
                    screen_height=screenshot.height,
                    key_hold=hold,
                    action_ends=ends,
                    intents=intents,
                ),
                "call_intents": intents,
                "active_subgoal": self._subgoal_for_calls(function_calls),
            }
            if conversation is not None:
                conversation.pending_hold = hold
                conversation.action_ends = ends
        elif self._is_completion_text(response_payload, state):
            # A text-only reply after the model has acted is how Computer Use says
            # the task is done. Surface it as STOP so the verifier judges the claim.
            response_payload = {
                **response_payload,
                "action": {"action_type": ActionType.STOP.value},
                "active_subgoal": "complete task",
            }
        elif model_turn and self._is_clean_text_only(response_payload):
            # Words only, before acting: the loop counts these (KAN-204). The reply is
            # not changed; this only records what the model said.
            response_payload = {**response_payload, "words_only": self._words_of(response_payload)}
        decision = build_policy_decision(response_payload)
        self._cached_decisions[state.run_id] = decision
        bg_writer.enqueue(
            parsed_path,
            saved_json(
                {
                    "perception": perception.model_dump(mode="json"),
                    "decision": decision.model_dump(mode="json"),
                }
            ),
        )
        self._last_debug_artifacts = self._last_debug_artifacts.model_copy(
            update={"parsed_artifact_path": str(parsed_path)}
        )
        return perception

    async def choose_action(
        self,
        state: AgentState,
        perception: ScreenPerception,
    ) -> PolicyDecision:
        if state.run_id not in self._cached_decisions:
            # perceive() was skipped (the loop reused a prior perception) or the
            # coordinator is asking for a second decision this step: take a fresh
            # turn on the current screenshot rather than failing the step.
            frame = self._last_frames.get(state.run_id)
            if frame is None or not perception.capture_artifact_path:
                raise RuntimeError("No cached computer-use decision available")
            await self.perceive(frame.model_copy(update={"artifact_path": perception.capture_artifact_path}), state)
        return self._cached_decisions.pop(state.run_id)

    def latest_debug_artifacts(self) -> ModelDebugArtifacts | None:
        return self._last_debug_artifacts

    def has_held_actions(self, run_id: str) -> bool:
        conversation = self._conversations.get(run_id)
        return bool(conversation is not None and conversation.held_calls)

    def drop_held_calls_before(self, run_id: str, index: int, action_count: int) -> bool:
        """Keep only the held calls from ``index`` on: the earlier ones already ran.

        Only when calls and actions are one to one (a click and the type after it can be
        merged into one action, so their positions would not line up): otherwise False."""
        conversation = self._conversations.get(run_id)
        if conversation is None or not conversation.held_calls:
            return False
        if not _cuts_cleanly(conversation.held_calls, index, action_count):
            return False
        conversation.held_calls = conversation.held_calls[index:]
        conversation.turn_ran += index
        return True

    def held_action(self, run_id: str, index: int = 0, action_count: int | None = None) -> AgentAction | None:
        conversation = self._conversations.get(run_id)
        frame = self._last_frames.get(run_id)
        if conversation is None or frame is None or not conversation.held_calls:
            return None
        if action_count is not None and not _cuts_cleanly(conversation.held_calls, index, action_count):
            return None
        payload = normalize_computer_use_actions(
            [_without_safety_decision(call) for call in conversation.held_calls[index:]],
            screen_width=frame.width,
            screen_height=frame.height,
            key_hold=conversation.key_hold.copy(),
        )
        return translate_computer_use_action(payload)

    def ran_before_held_calls(self, run_id: str, actions_ran: int = 0) -> int:
        conversation = self._conversations.get(run_id)
        if conversation is None:
            return actions_ran
        return conversation.turn_ran + calls_run(conversation.action_ends, actions_ran)

    def held_call_part_ran(self, run_id: str) -> bool:
        conversation = self._conversations.get(run_id)
        return bool(conversation is not None and conversation.held_calls and conversation.turn_part_ran)

    def held_call_untyped(self, run_id: str) -> bool:
        return self.held_call_part_ran(run_id) and self._conversations[run_id].turn_untyped

    def discard_held_actions(self, run_id: str, reason: str) -> None:
        conversation = self._conversations.get(run_id)
        if conversation is None or not conversation.held_calls:
            return
        conversation.held_calls = []
        conversation.held_rationale = None
        conversation.last_calls = []
        conversation.declined_reason = reason

    def note_not_executed(
        self, run_id: str, reason: str, ran: int = 0, *, part_ran: bool = False, untyped: bool = False
    ) -> None:
        """An Operon gate paused the run before the model's calls ran. Hold them:
        the person's approval runs exactly these calls, and a correction declines
        them (``discard_held_actions``), so the model never hears them reported as
        done. Calls already set aside (a rule ran something else) are not held."""
        conversation = self._conversations.get(run_id)
        if conversation is None or not conversation.pending_function_names:
            return
        if conversation.held_calls:
            return  # Already held for the model's own confirmation request.
        if conversation.not_run_reason == CUT_OFF_NOTE:
            return  # Nothing of a cut-off reply could run anyway: the model hears that (KAN-509).
        # A replay of the same dialog action (nothing ran before the stop): an earlier run of it may have typed.
        if not ran and conversation.turn_part_ran and not conversation.turn_untyped:
            untyped = False
        if conversation.last_calls and conversation.not_run_reason is None:
            if ran:
                # Whatever the person answers, the keys the first actions left held (or let go) stay so (KAN-459).
                calls_ran = calls_run(conversation.action_ends, ran)
                conversation.key_hold = _hold_after(conversation.last_calls[:calls_ran], conversation.key_hold)
            conversation.held_calls = list(conversation.last_calls)
            conversation.held_rationale = conversation.last_rationale
            conversation.turn_part_ran |= part_ran  # a later gate pause on the replay leaves it set
            if part_ran:
                conversation.turn_untyped = untyped
            return
        ran = conversation.turn_ran + calls_run(conversation.action_ends, ran)
        conversation.not_run_reason = (
            dialog_stop_text(ran, reason, untyped=untyped) if part_ran else ran_first(ran, f"Not executed: {reason}")
        )

    def _reset_advisory_hints_for_test(self, hints: list[str]) -> None:
        """Reset hints to a known state. Test use only."""
        self._advisory_hints = {"": [(h, "") for h in hints if h]}

    def add_advisory_hints(self, hints: list[str], source: str = "", run_id: str = "") -> None:
        """Append hints without discarding hints set by other writers."""
        incoming = [(h, source) for h in hints if h]
        bucket = self._advisory_hints.setdefault(run_id, [])
        drop_replaced(bucket, source)
        bucket.extend(incoming)
        logger.debug(
            "add_advisory_hints(%s): run=%r source=%r incoming=%d total=%d",
            self.__class__.__name__, run_id, source, len(incoming), len(bucket),
        )

    def clear_advisory_hints(self, run_id: str = "") -> None:
        self._advisory_hints.pop(run_id, None)

    async def _zoom_first_click(
        self, response_payload: dict, screenshot: CaptureFrame, state: AgentState
    ) -> tuple[dict, tuple | None]:
        """Refine the turn's first click on a zoomed crop (OPERON_ZOOM). Returns the
        payload, with the click moved if zoom ran, and (turn usage, zoom usage) when a
        zoom request was made. The conversation keeps the model's original call."""
        function_calls = response_payload.get("function_calls") or []
        if not function_calls:
            return response_payload, None
        turn_usage = self.client.latest_usage() if hasattr(self.client, "latest_usage") else None
        try:
            result = await _zoom.refine_click(
                client=self.client,
                settings=self.zoom,
                function_calls=function_calls,
                screenshot_path=screenshot.artifact_path,
                width=screenshot.width,
                height=screenshot.height,
                intent=state.intent,
                rationale=visible_words(str(response_payload.get("rationale") or "")),
            )
        except BaseException:  # keep the turn's own usage and the cut-off zoom's
            self._add_failed_usage(state.run_id, turn_usage)
            if (latest := self._client_usage()) is not turn_usage:
                self._add_failed_usage(state.run_id, latest)
            raise
        if result.detail:
            logger.info("%s", result.detail)
        zoom_usage = result.usage
        if result.requested and zoom_usage is None and hasattr(self.client, "latest_usage"):
            # The zoom request failed after the client recorded its usage (for example a
            # reply it could not parse): count that, and never lose the turn's own usage.
            latest = self.client.latest_usage()
            zoom_usage = latest if latest is not turn_usage else None
        usages = (turn_usage, zoom_usage) if result.requested else None
        if not result.zoomed:
            return response_payload, usages
        return (
            {
                **response_payload,
                "function_call": result.function_calls[0],
                "function_calls": result.function_calls,
                "zoom": result.detail,
            },
            usages,
        )

    def _add_retry_usage(self, run_id: str, usage: ModelUsage) -> None:
        self._blocked_usage[run_id] = _zoom.merge_usage(self._blocked_usage.get(run_id), usage) or usage

    async def _run_with_retry(
        self, *, prompt: str, screenshot: CaptureFrame, state: AgentState, hints: list[tuple[str, str]] | None = None
    ) -> dict:
        try:
            response_payload = await self._ask_turn(prompt=prompt, screenshot=screenshot, state=state, hints=hints)
        except ModelBlockedError:
            raise
        except (GeminiComputerUseError, BackendCompatibilityError) as exc:
            raise BackendCompatibilityError(str(exc)) from exc

        if not self._needs_stronger_retry(response_payload):
            return response_payload

        if state.action_history:
            return response_payload

        # If this stronger retry fails, run_step does not touch the conversation, so
        # the first turn's conversation (and its answer) stays as _run_turn left it.
        retry_prompt = prompt + self._retry_suffix
        first_usage = self.client.latest_usage() if hasattr(self.client, "latest_usage") else None
        strong = self._stronger.get(state.run_id)
        try:
            images = self.step_images_for(state.run_id, screenshot.artifact_path)
            if images:
                # ``run_step`` builds its own request, which cannot carry the pictures: build the same one here.
                first = self._build_user_content(prompt=retry_prompt, image_path=Path(screenshot.artifact_path))
                with use_model(strong):
                    retry_payload = await self.client.generate_turn(contents=_with_step_images([first], images))
            else:
                with use_model(strong):
                    retry_payload = await self.client.run_step(
                        prompt=retry_prompt,
                        screenshot_path=screenshot.artifact_path,
                    )
        except (GeminiComputerUseError, BackendCompatibilityError):
            # The first turn's usage is already what the client holds unless the failed
            # retry recorded its own: then both were paid for and perceive sums them.
            if isinstance(first_usage, ModelUsage) and self.client.latest_usage() is not first_usage:
                self._add_retry_usage(state.run_id, first_usage)
            return response_payload
        except BaseException:  # a stop or the step's time limit: both turns were paid for
            latest = self._client_usage()
            self._add_failed_usage(state.run_id, first_usage)
            if latest is not first_usage:
                self._add_failed_usage(state.run_id, latest)
            raise
        # Both turns were paid for: the step's usage is this first turn plus the retry
        # (the client's latest), whichever answer is kept.
        if isinstance(first_usage, ModelUsage):
            self._add_retry_usage(state.run_id, first_usage)
        if not self._needs_stronger_retry(retry_payload):
            conversation = _ConversationState()
            conversation.contents.append(
                self._build_user_content(
                    prompt=retry_prompt,
                    image_path=Path(screenshot.artifact_path),
                )
            )
            model_content = retry_payload.get("model_content")
            if isinstance(model_content, dict):
                conversation.contents.append({"role": "model", "parts": model_content.get("parts", [])})
                if strong:
                    conversation.strong_turns.append(conversation.contents[-1])
            if retry_payload.get("function_calls"):
                conversation.pending_function_names = [
                    function_call.get("name")
                    for function_call in retry_payload["function_calls"]
                    if function_call.get("name")
                ]
            self._conversations[state.run_id] = conversation
        return retry_payload if not self._needs_stronger_retry(retry_payload) else response_payload

    async def _ask_turn(
        self, *, prompt: str, screenshot: CaptureFrame, state: AgentState, hints: list[tuple[str, str]] | None = None
    ) -> dict:
        """One turn, from the stronger model when the loop asked for it (KAN-574). An API error there asks the
        normal model instead, but not after a timeout: that call may be billed (it counts as lost), so asking
        again could pay twice. Only which model is asked changes, never an action."""
        run_id = state.run_id
        strong = self._stronger.get(run_id)
        if strong:
            call = self._stronger_calls[run_id] = {"model": strong, "fell_back": False}
            try:
                with use_model(strong):
                    return await self._run_turn_keeping_usage(prompt=prompt, screenshot=screenshot, state=state, hints=hints)
            except GeminiComputerUseError as exc:
                if exc.timed_out:
                    raise
                logger.warning("The stronger model %s failed; asking the normal model: %s", strong, exc)
                self._stronger.pop(run_id, None)
                call["fell_back"] = True
        try:
            return await self._run_turn_keeping_usage(prompt=prompt, screenshot=screenshot, state=state, hints=hints)
        except GeminiComputerUseError as exc:
            # The API may refuse history another model signed (a 400): try once without those signatures.
            conversation = self._conversations.get(run_id)
            if exc.status != 400 or conversation is None:
                raise
            replaced = _without_signatures(conversation.contents, conversation.strong_turns)
            if replaced is None:
                raise
            logger.warning("Retrying without the stronger model's thought signatures after: %s", exc)
            original, strong_turns = conversation.contents, conversation.strong_turns
            conversation.contents, conversation.strong_turns = replaced, []
            try:
                return await self._run_turn_keeping_usage(prompt=prompt, screenshot=screenshot, state=state, hints=hints)
            except BaseException:
                conversation.contents, conversation.strong_turns = original, strong_turns
                raise

    def _client_usage(self) -> ModelUsage | None:
        return self.client.latest_usage() if hasattr(self.client, "latest_usage") else None

    async def _run_turn_keeping_usage(
        self, *, prompt: str, screenshot: CaptureFrame, state: AgentState, hints: list[tuple[str, str]] | None = None
    ) -> dict:
        """``_run_turn``; a failed call that reported usage was billed, so keep it for the step's usage record."""
        before = self._client_usage()
        try:
            return await self._run_turn(prompt=prompt, screenshot=screenshot, state=state, hints=hints)
        except BaseException:
            after = self._client_usage()
            if after is not before:
                self._add_failed_usage(state.run_id, after)
            raise

    def _add_failed_usage(self, run_id: str, usage: ModelUsage | None) -> None:
        if isinstance(usage, ModelUsage):
            self._failed_usage[run_id] = _zoom.merge_usage(self._failed_usage.get(run_id), usage) or usage

    async def _run_turn(
        self, *, prompt: str, screenshot: CaptureFrame, state: AgentState, hints: list[tuple[str, str]] | None = None
    ) -> dict:
        conversation = self._conversations.setdefault(state.run_id, _ConversationState())
        # Everything below changes the conversation before the model is asked. If the
        # call fails, put it back, in place (other code holds this same object), so the
        # next turn answers the same open calls with the new screenshot. Every field is
        # a list, scalar or a KeyHold that is replaced rather than mutated, so a shallow
        # copy of the lists is enough.
        snapshot = dataclasses.replace(
            conversation,
            contents=list(conversation.contents),
            pending_function_names=list(conversation.pending_function_names),
            held_calls=list(conversation.held_calls),
            last_calls=list(conversation.last_calls),
            strong_turns=list(conversation.strong_turns),
        )
        if conversation.pending_function_names:
            # Always answer the model's open tool call before asking again: the API
            # rejects a request that ends with a model turn. A mid-step re-look (an
            # execution or adaptation retry) arrives before the action is recorded,
            # so the answer is just the current screen.
            current_url = None
            if self.browser_runtime is not None and hasattr(self.browser_runtime, "get_current_url"):
                current_url = await self.browser_runtime.get_current_url()
            error = None
            declined = conversation.declined_reason is not None
            not_run = conversation.not_run_reason
            conversation.not_run_reason = None
            if declined:
                error = conversation.declined_reason
                conversation.declined_reason = None
            elif not_run is not None:
                error = not_run
            # Every action run for this turn: a replay after a page dialog adds a second one, and
            # calls declined or set aside may follow tools that did run (KAN-446).
            recorded = state.action_history[conversation.acknowledged_actions:]
            tool_outputs = [output for done in recorded for output in done.tool_outputs or []]
            if not declined and not_run is None and recorded and not recorded[-1].success:
                # A batch failing part-way ran its children before the failed one, on top of any earlier stop's:
                # their keys stay as they left them (KAN-459).
                calls_ran = calls_run(conversation.action_ends, recorded[-1].batch_failed_index or 0)
                conversation.key_hold = _hold_after(conversation.last_calls[:calls_ran], conversation.key_hold)
                failed = _failure_text(recorded[-1])
                if not calls_ran and conversation.turn_part_ran:
                    # The replay of the dialog's action failed at once: what it did the first time still stands.
                    already = (
                        f"{ONLY_CLICKED} before its dialog was cancelled. "
                        if conversation.turn_untyped
                        else "ran at least in part before its dialog was cancelled, so text may already be there. "
                    ) + f"Running it again failed: {failed}"
                    failed = (
                        f"The next one already {already}"
                        if conversation.turn_ran
                        else f"Partly executed: this action already {already}"
                    )
                error = ran_first(conversation.turn_ran + calls_ran, failed)
            ran = not declined and not_run is None and bool(recorded) and recorded[-1].success
            hold, conversation.pending_hold = conversation.pending_hold, None
            if ran and hold is not None:
                conversation.key_hold = KeyHold(keys=hold.keys)
                if hold.skipped:
                    error = (
                        f"Not run: {'; '.join(hold.skipped)}. Only shift, ctrl, alt or the Windows key can be held "
                        "with a click, scroll or drag. A held key also joins a key press or a one-character type as a "
                        "hotkey, and that hotkey must pass the same safety checks as any other; "
                        "hover_at, move, type_text_at and typing more than one character cannot run with a key held, "
                        "and middle_click is not supported at all. "
                        "Use a plain click, hotkey or typing instead."
                    )
            function_response = self._build_function_response_content(
                function_names=conversation.pending_function_names,
                screenshot_path=screenshot.artifact_path,
                current_url=current_url,
                error=error,
                tool_outputs=tool_outputs,
            )
            if conversation.acknowledge_safety:
                # The API rejects the answer to a require_confirmation call unless
                # it acknowledges the decision the user just made.
                for part in function_response["parts"]:
                    if "function_response" in part:
                        part["function_response"]["response"]["safety_acknowledgement"] = "true"
                conversation.acknowledge_safety = False
            if declined:
                # The user resumed with a correction instead: send it with the
                # decline, since this turn is otherwise only the function response.
                function_response["parts"].append({"text": prompt})
            elif hints:
                # Operon's notes for this step (the person's override or hand-back
                # note, memory, a stagnation hint) ride along with the answer; the
                # full prompt went out on the first turn.
                function_response["parts"].append({"text": self._hint_text(hints)})
            if not declined and get_settings().short_context and running_plan_on():
                # KAN-395: a plan written in a turn that is later condensed must still reach the model. The
                # declined branch's full prompt already holds it.
                reminder = plan_reminder(getattr(state, "running_plan", None)).strip()
                if reminder:
                    function_response["parts"].append({"text": reminder})
            conversation.contents.append(function_response)
            conversation.acknowledged_actions = len(state.action_history)
            conversation.pending_function_names = []
            conversation.last_calls = []
            conversation.turn_ran = 0
            conversation.turn_part_ran = False
        elif not conversation.contents or (
            not conversation.pending_function_names and conversation.contents[-1].get("role") == "model"
        ):
            # First turn, or the model's last turn had no tool call to answer:
            # show it the current screen so the conversation keeps alternating.
            conversation.contents.append(
                self._build_user_content(
                    prompt=prompt,
                    image_path=Path(screenshot.artifact_path),
                )
            )
            if conversation.not_run_reason == CUT_OFF_NOTE:
                # A cut-off reply with words only: there is no call whose answer could say so.
                conversation.contents[-1]["parts"].append({"text": CUT_OFF_NOTE})
                conversation.not_run_reason = None

        try:
            try:
                # OPERON_KEEP_SCREENSHOTS: the model is sent a copy with only the last N screenshots;
                # the stored conversation stays complete. Off (0): the stored list itself, as before.
                keep = get_settings().keep_screenshots
                sent = (
                    _with_recent_screenshots_only(conversation.contents, keep, mark=True)
                    if keep > 0
                    else conversation.contents
                )
                sent = self._short_context(sent, state.run_id)
                images = self.step_images_for(state.run_id, screenshot.artifact_path)
                response_payload = await self.client.generate_turn(contents=_with_step_images(sent, images))
            except GeminiPromptBlockedError as blocked:
                # An API-call retry, not a change to any model action: same turn, older
                # screenshots dropped. The stored history is only replaced if it succeeds.
                # The retry never sends more screenshots than the blocked request did: with
                # OPERON_KEEP_SCREENSHOTS below the retry count, it keeps that many.
                retry_keep = min(keep, BLOCK_RETRY_KEEP_SCREENSHOTS) if keep > 0 else BLOCK_RETRY_KEEP_SCREENSHOTS
                logger.warning(
                    "Gemini blocked the request (%s); retrying once with only the last %d screenshots",
                    blocked.block_reason,
                    retry_keep,
                )
                pruned = _with_recent_screenshots_only(conversation.contents, retry_keep, mark=keep > 0)
                pruned_view = self._short_context(pruned, state.run_id)
                if pruned_view == sent:
                    # Nothing to drop from what was actually sent: an identical request would just be blocked again.
                    raise ModelBlockedError(blocked.block_reason) from blocked
                first_usage = self._client_usage()
                try:
                    try:
                        response_payload = await self.client.generate_turn(
                            contents=_with_step_images(pruned_view, images)
                        )
                    except GeminiPromptBlockedError as again:
                        raise ModelBlockedError(again.block_reason) from again
                except BaseException:
                    # The caller keeps the client's latest usage. If the retry recorded its own, that would
                    # drop the blocked request's; if it recorded none, the latest is still the blocked one.
                    if self._client_usage() is not first_usage:
                        self._add_failed_usage(state.run_id, first_usage)
                    raise
                if isinstance(first_usage, ModelUsage):
                    self._blocked_usage[state.run_id] = first_usage
                conversation.contents = pruned
        except BaseException:
            for f in dataclasses.fields(conversation):
                setattr(conversation, f.name, getattr(snapshot, f.name))
            raise
        model_content = response_payload.get("model_content")
        if isinstance(model_content, dict):
            conversation.contents.append({"role": "model", "parts": model_content.get("parts", [])})
            if current_model_override() not in (None, state.model):  # the stronger model's turn (KAN-574)
                conversation.strong_turns.append(conversation.contents[-1])
        if response_payload.get("function_calls"):
            conversation.pending_function_names = [
                function_call.get("name")
                for function_call in response_payload["function_calls"]
                if function_call.get("name")
            ]
            # The open turn starts here: a conversation begun after a restart has older actions.
            conversation.acknowledged_actions = len(state.action_history)
        return response_payload

    def _short_context(self, contents: list[dict], run_id: str) -> list[dict]:
        """What to send for ``contents`` (KAN-395); ``contents`` itself with the flag off."""
        if not get_settings().short_context:
            return contents
        return gemini_contents_for_model(contents, self.person_notes_for(run_id), cache=self.summary_cache_for(run_id))

    def _take_hints(self, state: AgentState) -> list[tuple[str, str]]:
        """Pop the hints queued for this run (or the shared test bucket)."""
        hints = self._advisory_hints.pop(state.run_id, None) or self._advisory_hints.pop("", None) or []
        if hints:
            _counts: dict[str, int] = {}
            for _, _src in hints:
                _label = _src or "unknown"
                _counts[_label] = _counts.get(_label, 0) + 1
            logger.debug("hints consumed (%s): [%s]", self.__class__.__name__, ", ".join(f"{k}:{v}" for k, v in _counts.items()))
        return hints

    @staticmethod
    def _hint_text(hints: list[tuple[str, str]]) -> str:
        return "Notes from Operon for this step:\n" + "\n".join(f"- {h}" for h, _ in hints)

    def _render_prompt(self, state: AgentState, hints: list[tuple[str, str]] | None = None) -> str:
        hint_block = "\n".join(f"- {h}" for h, _ in hints) if hints else "none"
        return self._prompt_template.format(
            intent=state.intent,
            current_subgoal=state.current_subgoal or "not set",
            step_count=state.step_count,
            previous_summary=state.observation_history[-1].summary if state.observation_history else "none",
            retry_counts=json.dumps(state.retry_counts, sort_keys=True),
            advisory_hints=hint_block,
        ) + self._skills() + task_suffix(get_settings()) + batch_instruction() + ask_user_instruction() + plan_prompt_text(
            running_plan_on(), state
        ) + task_files_note(state) + earlier_task_note(state)

    @staticmethod
    def _subgoal_for_calls(function_calls: list[dict]) -> str:
        """Name the step by the call and its arguments, not the bare tool name.

        The progress tracker blocks a subgoal already completed on the same page,
        and this backend's page signature never changes, so a bare tool name would
        block every second ``type_text_at`` (a form's second field) for the run.
        """
        described = []
        for call in function_calls:
            args = call.get("args") or {}
            details = " ".join(f"{key}={args[key]}" for key in sorted(args) if key not in {"safety_decision", "intent"})
            described.append(f"{call.get('name', 'browser step')} {details}".strip())
        return "; ".join(described)

    @staticmethod
    def _is_clean_text_only(response_payload: dict) -> bool:
        """A reply with no function call, a wait action and a clean finish (words only)."""
        if "function_call" in response_payload:
            return False
        if (response_payload.get("action") or {}).get("action_type") != "wait":
            return False
        finish = (response_payload.get("raw_candidate") or {}).get("finish_reason")
        # A reply with no finish reason (older recordings, scripted replies) is read as before.
        return finish is None or str(finish).upper() in _CLEAN_FINISH_REASONS

    @staticmethod
    def _words_of(response_payload: dict) -> str:
        """What the model said in a word-only reply: its text parts, "" when it wrote none."""
        # KAN-388: strip the PLAN block first, so a long plan cannot push the words past the cut.
        return safe_cut(visible_words(BrowserComputerUseBackend._all_words_of(response_payload)), 2000)

    @staticmethod
    def _all_words_of(response_payload: dict) -> str:
        """The text parts of a reply, whole."""
        parts = (response_payload.get("raw_candidate") or {}).get("text_parts")
        if isinstance(parts, list) and parts:
            words = join_text_parts([str(part) for part in parts if part]).strip()
        else:
            words = str(response_payload.get("rationale") or "").strip()
        return words

    @staticmethod
    def _is_completion_text(response_payload: dict, state: AgentState) -> bool:
        """Whether a text-only reply is the model saying the task is done (KAN-102).

        Only a clean finish counts: a reply cut off, malformed or stopped by a safety
        filter is not a "done". It stays a wait, and the model gets another turn on a
        fresh screenshot. The reply's wording is never judged (thin harness,
        KAN-183), with one structural exception: with ``OPERON_RUNNING_PLAN`` on, a reply that is only the model's
        PLAN block is not read as done (KAN-388), unless the plan is finished and holds the answer (KAN-627)."""
        if not BrowserComputerUseBackend._is_clean_text_only(response_payload):
            return False
        if running_plan_on():
            # KAN-388: a reply that is only the model's PLAN block says nothing about being done.
            words = BrowserComputerUseBackend._all_words_of(response_payload)
            if words and not strip_plan_block(words) and not plan_ends_task(words):
                return False
        return any(
            executed.success and executed.action.action_type not in {ActionType.WAIT, ActionType.STOP, ActionType.WAIT_FOR_USER}
            for executed in state.action_history
        )

    @staticmethod
    def _needs_stronger_retry(response_payload: dict) -> bool:
        if "function_call" in response_payload:
            return False
        action = response_payload.get("action", {})
        if action.get("action_type") != "wait":
            return False
        confidence = float(response_payload.get("confidence", 0.0))
        # The client leaves the summary empty when the model wrote no text (KAN-359); it used
        # to write a stand-in sentence, which this check matched.
        summary = str(response_payload.get("perception", {}).get("summary", "")).strip()
        return confidence <= 0.4 or not summary

    @staticmethod
    def _build_perception(*, payload: dict, screenshot_path: str) -> ScreenPerception:
        summary = payload.get("summary", "Browser screen observed")
        return ScreenPerception(
            summary=whole_characters(visible_words(summary)) if isinstance(summary, str) else summary,  # KAN-652
            page_hint=payload.get("page_hint", PageHint.UNKNOWN),
            visible_elements=payload.get("visible_elements", []),
            focused_element_id=payload.get("focused_element_id"),
            capture_artifact_path=screenshot_path,
            confidence=float(payload.get("confidence", 0.5)),
            elements_reported=False,
        )

    @staticmethod
    def _build_user_content(*, prompt: str, image_path: Path) -> dict:
        image_bytes = image_path.read_bytes()
        mime_type, _ = mimetypes.guess_type(str(image_path))
        if mime_type is None:
            mime_type = "image/png"
        return {
            "role": "user",
            "parts": [
                {"text": prompt},
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(image_bytes).decode("utf-8"),
                    }
                },
            ],
        }

    def _build_function_response_content(
        self,
        *,
        function_names: list[str],
        screenshot_path: str,
        current_url: str | None,
        error: str | None = None,
        tool_outputs: list[ToolOutput] | None = None,
    ) -> dict:
        first = self.client.build_function_response_content(
            function_name=function_names[0],
            screenshot_path=screenshot_path,
            current_url=current_url,
            error=error,
        )
        parts = [first["parts"][0]]
        for function_name in function_names[1:]:
            response_payload: dict[str, str] = {}
            if current_url:
                response_payload["url"] = current_url
            if error:
                response_payload["error"] = error
            parts.append(
                {
                    "function_response": {
                        "name": function_name,
                        "response": response_payload,
                    }
                }
            )
        parts.append(first["parts"][1])
        self._add_tool_outputs(parts, tool_outputs or [], error)
        return {"role": "user", "parts": parts}

    @staticmethod
    def _add_tool_outputs(parts: list[dict], tool_outputs: list[ToolOutput], error: str | None) -> None:
        """Answer each tool call with its own output (RFC 0002), in call order. A tool
        call with no output did not run, because an earlier call in the turn failed."""
        outputs = iter(tool_outputs)
        for part in parts:
            response = part.get("function_response")
            if not response or response.get("name") not in _ANSWERED_TOOLS:
                continue
            payload = response.setdefault("response", {})
            result = next(outputs, None)
            if result is None:
                payload["error"] = f"Not run: {error}" if error else "This call did not run."
            elif result.ok:
                payload.pop("error", None)
                payload["output"] = _model_text(result)
            else:
                payload["error"] = _model_text(result)


