"""Browser backend for Claude's computer use toolset (``OPERON_BROWSER_BACKEND=claude_computer_use``)."""

from __future__ import annotations

import base64
import io
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from operon.agent._agent_utils import saved_call
from operon.agent.actions.translation import (
    CLAUDE_COMPUTER_CALLS,
    build_policy_decision,
    translate_claude_computer_calls,
)
from operon.agent.ask_user import (
    ASK_USER,
    ASKED,
    ASKED_MIXED,
    CLAUDE_TOOL,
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
from operon.agent.batch_hint import batch_instruction
from operon.agent.cut_off import (
    CUT_OFF_NOTE,
    FORMAT_TRIES,
    bad_format_pause,
    cut_off_payload,
)
from operon.agent.follow_up import earlier_task_note
from operon.agent.give_up_line import give_up_instruction, says_gave_up
from operon.agent.perception.smart_capture import LABEL, ExtraImage
from operon.agent.prompt_version import tool_text
from operon.agent.running_plan import (
    is_plan_only,
    plan_ends_task,
    plan_prompt_text,
    plan_reminder,
    visible_words,
)
from operon.agent.screenshot_trim import claude_messages_for_model
from operon.agent.short_context import claude_messages_short, dialog_stop_text
from operon.agent.task_suffix import task_suffix
from operon.clients.anthropic import AnthropicClientError, history_is_append_only
from operon.clients.anthropic_computer_use import (
    COMPUTER_TOOLSET,
    COMPUTER_TOOLSET_WITH_ZOOM,
    TOOLSET_NAME,
    AnthropicComputerUseHttpClient,
)
from operon.core.running_plan_switch import running_plan_on
from operon.core.secret_text import cut_without_fragment, saved_json
from operon.core.settings import get_settings
from operon.core.text_parts import join_text_parts
from operon.core.untrusted import mark_focus_titles
from operon.models.capture import CaptureFrame
from operon.models.logs import ModelDebugArtifacts
from operon.models.perception import PageHint, ScreenPerception
from operon.models.policy import ActionType, PolicyDecision
from operon.models.state import AgentState
from operon.models.usage import ModelUsage, merge_usage
from operon.store.background_writer import bg_writer

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = "You are a browser automation agent. You see the browser through screenshots and act with the tools."

# Screenshots are downscaled so their long edge fits this; Claude's coordinates are
# scaled back up. Smaller images cost fewer tokens and the docs advise web
# resolutions around 1280x800.
_MAX_LONG_EDGE = 1280

_NOT_EXECUTED = "Not executed: an earlier computer action in this turn failed."
# Zoom turns answered within one step before the step goes on without them.
_MAX_ZOOMS = 3
_CUT_OFF_STOPS = ("max_tokens", "model_context_window_exceeded")
_CUT_OFF_PLACEHOLDER = "(cut off)"
_ZOOM_NOT_RUN = (
    "Error: zoom was not run. Call zoom on its own, with no other actions in the turn, "
    f"and at most {_MAX_ZOOMS} times in a row."
)
_CONTINUE = "Continue with the task using the tools. If it is already done, say so in one sentence."


@dataclass(slots=True)
class _ConversationState:
    messages: list[dict[str, Any]] = field(default_factory=list)
    pointer: tuple[int, int] | None = None
    screen_size: tuple[int, int] | None = None
    # tool_use blocks of the last assistant turn that still need a tool_result.
    pending_calls: list[dict[str, Any]] = field(default_factory=list)
    # Per runnable pending call, by id: the half-open range of batch actions it maps to.
    call_spans: dict[str, tuple[int, int]] = field(default_factory=dict)
    # Predicted pointer after each runnable call; committed only on execution evidence.
    pending_pointers: dict[str, tuple[int, int] | None] = field(default_factory=dict)
    acknowledged_actions: int = 0
    # Action types Claude's open calls translate to (a batch and its members). A
    # deterministic rule can run something else in their place; Claude must hear
    # that its calls did not run.
    proposed_action_types: frozenset[ActionType] = frozenset()
    # Open calls naming a tool the executor doesn't have: answered with an error, never run.
    unknown_call_ids: frozenset[str] = frozenset()
    # Set when a gate paused the run before the open calls ran: the next answer
    # reports them as not executed instead of "OK".
    not_executed_reason: str | None = None
    # Actions of the turn that did run before a gate or dialog stopped it (a stopped batch).
    not_executed_ran: int = 0
    # A page dialog stopped the action after those, which ran at least in part (KAN-472).
    not_executed_part_ran: bool = False
    not_executed_untyped: bool = False  # read only with not_executed_part_ran (KAN-470)
    # The open calls asked the person a question, so none of the others ran (KAN-575).
    asked: bool = False
    # The latest reply was cut off, so none of its calls ran (KAN-509).
    cut_off: bool = False


def encode_screenshot(path: Path, max_long_edge: int = _MAX_LONG_EDGE) -> tuple[str, str, int, int]:
    """Return (base64 data, media type, width, height) of the image Claude is sent."""
    raw = path.read_bytes()
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as opened:
            image: Image.Image = opened
            width, height = image.size
            ratio = min(1.0, max_long_edge / max(width, height))
            if ratio < 1.0:
                width, height = max(1, round(width * ratio)), max(1, round(height * ratio))
                image = image.resize((width, height), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("ascii"), "image/jpeg", width, height
    except Exception:  # an unreadable image is sent as-is
        logger.debug("Could not decode screenshot %s; sending raw bytes", path)
        return base64.b64encode(raw).decode("ascii"), "image/png", 0, 0


class BrowserClaudeComputerUseBackend(AgentBackend):
    """Drives the browser with Claude's ``computer_toolset_20260801``.

    One Messages API conversation per run: each step answers the previous turn's
    tool calls with the new screenshot and asks for the next ones. API failures
    stay compatibility errors so the configured fallback backend can take over.
    A refusal is a ModelBlockedError, the same exception a Gemini block raises,
    so the run is labelled model blocked.
    """

    system_prompt = _SYSTEM_PROMPT
    # Custom tools answered alongside the computer toolset's members.
    custom_tool_names: frozenset[str] = frozenset({"navigate"})
    screen_name = "Browser"
    # Scroll units per wheel notch: pixels for the browser executor.
    scroll_step = 100

    def __init__(
        self,
        *,
        client: AnthropicComputerUseHttpClient,
        prompt_path: Path,
        browser_runtime=None,
        full_history: bool = False,
    ) -> None:
        self.client = client
        # KAN-626: a model a person chose gets its earlier turns unchanged and no extra pictures, whatever
        # OPERON_KEEP_SCREENSHOTS, OPERON_SHORT_CONTEXT and OPERON_SMART_CAPTURE say: Anthropic may refuse an
        # edited history.
        self.full_history = full_history
        self.prompt_path = prompt_path
        self.browser_runtime = browser_runtime
        self._prompt_template = prompt_path.read_text(encoding="utf-8")
        self._cached_decision: PolicyDecision | None = None
        self._last_frames: dict[str, CaptureFrame] = {}
        self._last_debug_artifacts: ModelDebugArtifacts | None = None
        self._advisory_hints: dict[str, list[tuple[str, str]]] = {}
        self._conversations: dict[str, _ConversationState] = {}
        self._sync_ask_user()

    def _sync_ask_user(self) -> None:
        """Declare ask_user, and read its calls, only while ``OPERON_ASK_USER`` is on (KAN-575)."""
        on = ask_user_on()
        # The name is read from the replies whatever the client is (a replay's client declares nothing).
        names = type(self).custom_tool_names
        self._reply_tool_names = names | {ASK_USER} if on else names
        tools = getattr(self.client, "custom_tools", None)
        if isinstance(tools, tuple):
            others = tuple(tool for tool in tools if tool.get("name") != ASK_USER)
            self.client.custom_tools = (*others, CLAUDE_TOOL) if on else others

    def _instructions(self) -> str:
        return self.system_prompt + batch_instruction() + give_up_instruction() + ask_user_instruction()

    def prompt_texts(self) -> dict[str, str]:
        self._sync_ask_user()
        toolset = COMPUTER_TOOLSET_WITH_ZOOM if getattr(self.client, "zoom", False) else COMPUTER_TOOLSET
        return {
            "template": self._prompt_template,
            "system": self._instructions(),
            "continue": _CONTINUE,
            "hints_heading": _hint_text(["{note}"]),
            "not_executed": _NOT_EXECUTED,
            "zoom_not_run": _ZOOM_NOT_RUN,
            "task_suffix": task_suffix(get_settings()),
            "plan": plan_prompt_text(running_plan_on(), None),
            "tools": tool_text([toolset, *getattr(self.client, "custom_tools", ())]),
        }

    @property
    def model_label(self) -> str | None:
        return getattr(self.client, "model", None) or None

    async def perceive(self, screenshot: CaptureFrame, state: AgentState) -> ScreenPerception:
        # A step that fails before this ends must not report the previous step's files.
        self._last_debug_artifacts = None
        self._last_frames[state.run_id] = screenshot
        self._sync_ask_user()
        step_dir = Path(screenshot.artifact_path).resolve().parent
        step_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = step_dir / "computer_use_prompt.txt"
        raw_path = step_dir / "computer_use_raw.json"
        parsed_path = step_dir / "computer_use_parsed.json"

        usage_path = step_dir / "computer_use_usage.json"
        retries_path = step_dir / "computer_use_retries.json"
        # A step cancelled while perceiving did not count, so the next one uses this folder again: keep what that
        # call spent and add to it (KAN-543).
        await bg_writer.flush()
        earlier_usage, earlier_retries = saved_call(usage_path, retries_path)
        usages: list[ModelUsage] = []  # one record a finished turn
        retries: list[dict[str, Any]] = []

        def turn_spent() -> tuple[list[ModelUsage], list[dict[str, Any]]]:
            """What the client's latest turn cost and the attempts of it that gave no answer."""
            usage = self.client.latest_usage()
            attempts = self.client.latest_attempts() if hasattr(self.client, "latest_attempts") else []
            return [usage] if isinstance(usage, ModelUsage) else [], attempts

        def record_call(*, in_flight: bool = False) -> ModelDebugArtifacts:
            """Save what the step's call spent and every attempt that gave no answer, also when it failed."""
            spent, attempts = turn_spent() if in_flight else ([], [])
            total = earlier_usage
            for usage in [*usages, *spent]:
                total = merge_usage(total, usage)
            if total is not None and (usages or spent):
                bg_writer.enqueue(usage_path, total.model_dump_json(indent=2))
            new_retries = [*retries, *attempts]
            all_retries = [*earlier_retries, *new_retries]
            if new_retries:
                number = step_dir.name.removeprefix("step_")
                bg_writer.enqueue(retries_path, json.dumps(
                    {"run_id": state.run_id, "step": int(number) if number.isdigit() else None,
                     "retries": all_retries}, indent=2))
            return ModelDebugArtifacts(
                prompt_artifact_path=str(prompt_path),
                raw_response_artifact_path=None,  # named only once saved (KAN-677)
                parsed_artifact_path=None,
                usage_artifact_path=str(usage_path),
                usage=total,
                model_retries=all_retries,
            )

        async def save_so_far() -> None:
            # Before a call is asked again: a process killed at its deadline keeps what it lost until then.
            record_call(in_flight=True)
            await bg_writer.flush()

        tracked = {"before_retry": save_so_far} if hasattr(self.client, "latest_attempts") else {}
        conversation = self._conversations.setdefault(state.run_id, _ConversationState())
        screen_size = (screenshot.width, screenshot.height)
        if conversation.screen_size != screen_size:
            conversation.pointer = None
            conversation.pending_pointers = {}
            conversation.screen_size = screen_size
        open_calls, acknowledged = list(conversation.pending_calls), conversation.acknowledged_actions
        history_length = len(conversation.messages)
        open_spans, open_unknown = dict(conversation.call_spans), conversation.unknown_call_ids
        open_pointer, open_pointers = conversation.pointer, dict(conversation.pending_pointers)
        not_executed_reason = conversation.not_executed_reason
        not_executed_ran = conversation.not_executed_ran  # _next_user_message resets both
        not_executed_part_ran = conversation.not_executed_part_ran
        open_asked, open_cut_off = conversation.asked, conversation.cut_off
        image, media_type, sent_width, sent_height = encode_screenshot(Path(screenshot.artifact_path))
        saved_hints = snapshot_hints(self._advisory_hints, state.run_id)

        def put_back() -> None:
            """Leave the conversation as it was, so a later turn can answer the same calls."""
            del conversation.messages[history_length:]
            conversation.pending_calls, conversation.acknowledged_actions = open_calls, acknowledged
            conversation.call_spans, conversation.unknown_call_ids = open_spans, open_unknown
            conversation.pointer, conversation.pending_pointers = open_pointer, open_pointers
            conversation.not_executed_reason = not_executed_reason
            conversation.not_executed_ran = not_executed_ran
            conversation.not_executed_part_ran = not_executed_part_ran
            conversation.asked, conversation.cut_off = open_asked, open_cut_off
            restore_hints(self._advisory_hints, saved_hints)

        turns: list[dict] = []
        turns_path = step_dir / "computer_use_turns.json"
        zooms = 0
        bad_replies = 0  # in a row, for the turn being asked
        try:
            user_message = await self._next_user_message(
                conversation, state=state, image=image, media_type=media_type
            )
            bg_writer.enqueue(prompt_path, saved_json(_without_images(user_message), indent=2))
            conversation.messages.append(user_message)

            while True:
                system = self._instructions()
                sent = _with_step_images(
                    self._messages_to_send(conversation.messages, state.run_id),
                    self.step_images_for(state.run_id, screenshot.artifact_path),
                    # The step's own message, which holds the screenshot; zoom turns follow it.
                    len(conversation.messages) - history_length,
                )
                try:
                    response = await self.client.generate_turn(**tracked, system=system, messages=sent)
                finally:
                    spent, attempts = turn_spent()
                    usages.extend(spent)
                    retries.extend(attempts)
                # computer_use_raw.json is the final turn; every turn (zooms included) is kept in the list.
                turns.append(response)
                bg_writer.enqueue(raw_path, saved_json(response, indent=2))
                bg_writer.enqueue(turns_path, saved_json(turns, indent=2))

                if response.get("stop_reason") == "refusal":
                    details = response.get("stop_details") or {}
                    category = details.get("category") or "refusal"
                    raise ModelBlockedError(category, message=f"Claude declined the turn ({category}).")

                if response.get("stop_reason") == "schema_enforcement_failed":
                    # KAN-539: nothing in it is stored or run; the same request can succeed when sent again.
                    bad_replies += 1
                    record_call()
                    await bg_writer.flush()  # a process killed during the next try keeps what this one cost
                    if bad_replies < FORMAT_TRIES:
                        continue
                    content, calls, cut_off = [], [], False
                    break
                bad_replies = 0

                content = response["content"]
                cut_off = response.get("stop_reason") in _CUT_OFF_STOPS
                # Pass every block back unchanged, thinking blocks included. A reply cut off before any words or
                # call has nothing the API accepts back, so a placeholder stands in for it (KAN-509).
                stored = content
                if cut_off and not any(block.get("type") == "tool_use" or block.get("text", "").strip() for block in content):
                    stored = [{"type": "text", "text": _CUT_OFF_PLACEHOLDER}]
                conversation.messages.append({"role": "assistant", "content": stored})
                calls = [
                    block for block in content
                    if block.get("type") == "tool_use"
                    and (cut_off or block.get("toolset_name") == TOOLSET_NAME or block.get("name") in self._reply_tool_names)
                ]
                # A turn of only zooms is answered here with crops of this screenshot, and
                # Claude goes on in the same step; nothing on the screen changes meanwhile.
                if cut_off or not (
                    getattr(self.client, "zoom", False) is True
                    and calls
                    and all(call.get("name") == "zoom" for call in calls)
                    and zooms < _MAX_ZOOMS
                ):
                    break
                zooms += 1
                conversation.messages.append(
                    {
                        "role": "user",
                        "content": [
                            _zoom_result(call, Path(screenshot.artifact_path), sent_width, sent_height)
                            for call in calls
                        ],
                    }
                )
        except BaseException as exc:
            put_back()
            failed = record_call()
            if turns:  # a refusal or a failure after a zoom turn did save the reply
                failed = failed.model_copy(update={"raw_response_artifact_path": str(raw_path)})
            if failed.usage is not None or failed.model_retries:
                self._last_debug_artifacts = failed
            if isinstance(exc, AnthropicClientError):
                raise BackendCompatibilityError(str(exc)) from exc
            raise
        called = record_call()
        conversation.pending_calls = calls
        # A call to a tool that doesn't exist (Claude sometimes invents one) is
        # answered with an error next turn; the rest of its batch still runs.
        # KAN-575: a question runs alone, so every other call of its turn is left out.
        asked = None if cut_off else next(
            (call for call in calls if ASK_USER in self._reply_tool_names and call.get("name") == ASK_USER), None
        )
        conversation.asked, conversation.cut_off = asked is not None, cut_off
        runnable = [] if asked or cut_off else [call for call in calls if call.get("name") in CLAUDE_COMPUTER_CALLS]
        conversation.unknown_call_ids = (
            frozenset() if asked else frozenset(call["id"] for call in calls if call not in runnable)
        )
        conversation.call_spans = {}
        text = join_text_parts(
            [block["text"].strip() for block in content if block.get("type") == "text" and block.get("text", "").strip()]
        )

        ended = response.get("stop_reason") in (None, "end_turn", "stop_sequence")
        perception = ScreenPerception(
            summary=visible_words(text) or self._describe(calls) or f"{self.screen_name} screen observed",
            page_hint=PageHint.UNKNOWN,
            visible_elements=[],
            capture_artifact_path=screenshot.artifact_path,
            confidence=0.5,
            elements_reported=False,
        )
        if bad_replies:
            conversation.pending_pointers = {}
            decision_payload = bad_format_pause()
        elif cut_off:
            conversation.pending_pointers = {}
            decision_payload = cut_off_payload(state, text or "")
        elif asked is not None:
            conversation.pending_pointers = {}
            decision_payload = {
                "action": question_action(asked.get("input")),
                "rationale": text or "",
                "confidence": 0.7,
                "active_subgoal": "ask the person",
            }
        elif runnable:
            scale_x = screenshot.width / sent_width if sent_width else 1.0
            scale_y = screenshot.height / sent_height if sent_height else 1.0
            pointer_log: list[tuple[int, int] | None] = []
            action, spans = translate_claude_computer_calls(
                [{"name": call.get("name"), "input": call.get("input") or {}} for call in runnable],
                scale_x=scale_x,
                scale_y=scale_y,
                screen_width=screenshot.width,
                screen_height=screenshot.height,
                scroll_step=self.scroll_step,
                pointer=conversation.pointer,
                pointer_log=pointer_log,
            )
            conversation.pending_pointers = {call["id"]: pointer for call, pointer in zip(runnable, pointer_log, strict=True)}
            conversation.call_spans = {call["id"]: span for call, span in zip(runnable, spans, strict=True)}
            decision_payload = {
                "action": action,
                "rationale": text or "",
                "confidence": 0.7,
                "active_subgoal": self._describe(calls),
            }
        elif not calls and (
            # KAN-509: only a reply that ended normally can mean done.
            # A reply that is only a plan is a done only when it finished cleanly and holds the answer (KAN-627).
            ended
            and ((self._has_acted(state) and (not is_plan_only(text) or plan_ends_task(text))) or says_gave_up(text))
        ):
            # A reply without tool calls after acting is Claude saying the task is
            # done (or, before acting too, giving up: KAN-524). Surface it as STOP so
            # the verifier judges the claim.
            decision_payload = {
                "action": {"action_type": ActionType.STOP.value},
                "rationale": text or "",
                "confidence": 0.7,
                "active_subgoal": "complete task",
            }
        else:
            decision_payload = {
                "action": {"action_type": "wait", "wait_ms": 1000},
                "rationale": text or "",
                "confidence": 0.4,
                "active_subgoal": f"gather more {self.screen_name.lower()} context",
            }
            if not calls and ended:
                # Words only, before acting: the loop counts these (KAN-204).
                decision_payload["words_only"] = visible_words(text)
        self._cached_decision = build_policy_decision(decision_payload)
        proposed = self._cached_decision.action
        conversation.proposed_action_types = (
            frozenset({proposed.action_type, *(child.action_type for child in proposed.actions or [])})
            if runnable
            else frozenset()
        )
        bg_writer.enqueue(
            parsed_path,
            saved_json(
                {
                    "perception": perception.model_dump(mode="json"),
                    "decision": self._cached_decision.model_dump(mode="json"),
                }
            ),
        )
        self._last_debug_artifacts = called.model_copy(
            update={"raw_response_artifact_path": str(raw_path), "parsed_artifact_path": str(parsed_path)}
        )
        return perception

    def _messages_to_send(self, messages: list[dict], run_id: str) -> list[dict]:
        """The stored conversation as it is sent: older screenshots dropped (OPERON_KEEP_SCREENSHOTS), then
        older turns condensed (OPERON_SHORT_CONTEXT). With both off, ``messages`` itself."""
        if self.full_history or history_is_append_only(self.model_label or ""):
            return messages
        settings = get_settings()
        sent = claude_messages_for_model(messages, settings.keep_screenshots)
        if not settings.short_context:
            return sent
        return claude_messages_short(
            sent,
            self.person_notes_for(run_id),
            zoom_not_run=(_ZOOM_NOT_RUN, "Error: there is no zoom tool, so this call was not run."),
            cache=self.summary_cache_for(run_id),
        )

    def step_images_for(self, run_id: str, screenshot_path: str) -> list[ExtraImage]:
        # The pictures are sent but not stored, so the next request would rewrite this turn (KAN-539). A task
        # can turn smart capture on after the start-up check.
        if self.full_history or history_is_append_only(self.model_label or ""):
            return []
        return super().step_images_for(run_id, screenshot_path)

    async def choose_action(self, state: AgentState, perception: ScreenPerception) -> PolicyDecision:
        if self._cached_decision is None:
            # perceive() was skipped or a second decision is asked for this step:
            # take a fresh turn on the current screenshot.
            frame = self._last_frames.get(state.run_id)
            if frame is None or not perception.capture_artifact_path:
                raise RuntimeError("No cached computer-use decision available")
            await self.perceive(frame.model_copy(update={"artifact_path": perception.capture_artifact_path}), state)
        decision = self._cached_decision
        self._cached_decision = None
        if decision is None:
            raise RuntimeError("No computer-use decision was produced")
        return decision

    def latest_debug_artifacts(self) -> ModelDebugArtifacts | None:
        return self._last_debug_artifacts

    def _reset_advisory_hints_for_test(self, hints: list[str]) -> None:
        """Reset hints to a known state. Test use only."""
        self._advisory_hints = {"": [(h, "") for h in hints if h]}

    def add_advisory_hints(self, hints: list[str], source: str = "", run_id: str = "") -> None:
        bucket = self._advisory_hints.setdefault(run_id, [])
        drop_replaced(bucket, source)
        bucket.extend((h, source) for h in hints if h)

    def clear_advisory_hints(self, run_id: str = "") -> None:
        self._advisory_hints.pop(run_id, None)

    def note_not_executed(
        self, run_id: str, reason: str, ran: int = 0, *, part_ran: bool = False, untyped: bool = False
    ) -> None:
        conversation = self._conversations.get(run_id)
        if conversation is not None and conversation.pending_calls:
            conversation.not_executed_reason = cut_without_fragment(reason.strip(), 300) or "blocked by a gate"
            conversation.not_executed_ran = ran
            conversation.not_executed_part_ran = part_ran
            conversation.not_executed_untyped = untyped

    async def _next_user_message(
        self,
        conversation: _ConversationState,
        *,
        state: AgentState,
        image: str,
        media_type: str,
    ) -> dict[str, Any]:
        image_block = {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image}}
        hints = self._take_hints(state.run_id)
        if not conversation.messages:
            prompt = self._prompt_template.format(
                intent=state.intent,
                current_subgoal=state.current_subgoal or "not set",
                step_count=state.step_count,
                previous_summary=state.observation_history[-1].summary if state.observation_history else "none",
                retry_counts=json.dumps(state.retry_counts, sort_keys=True),
                advisory_hints="\n".join(f"- {h}" for h in hints) if hints else "none",
            ) + task_suffix(get_settings()) + plan_prompt_text(running_plan_on(), state) + earlier_task_note(state)
            return {"role": "user", "content": [{"type": "text", "text": prompt}, image_block]}

        if not conversation.pending_calls:
            # The last turn had no tool call: show the current screen and nudge on.
            text = f"{CUT_OFF_NOTE} {_CONTINUE}" if conversation.cut_off else _CONTINUE
            text += _hint_text(hints) + self._plan_reminder(state)
            conversation.cut_off = False
            return {"role": "user", "content": [{"type": "text", "text": text}, image_block]}

        # Answer every open call. A mid-step re-look (an execution or adaptation
        # retry) arrives before the action is recorded, so it reports success
        # with the current screen.
        error = None
        # Index of the batch action a failed batch stopped on, when the calls can be
        # matched to the batch's actions: then each call is answered for itself.
        failed_at: int | None = None
        recorded = len(state.action_history) > conversation.acknowledged_actions
        gated = conversation.not_executed_reason is not None
        if gated:
            # A gate paused the run before these calls ran. Say so, so Claude proposes
            # the action again once the human has looked; an approval then lets it run.
            part_ran = conversation.not_executed_part_ran
            error = (
                # Only the call on the dialog's action hears this; the calls before and after are answered below.
                dialog_stop_text(
                    0, conversation.not_executed_reason or "", untyped=conversation.not_executed_untyped
                )
                if part_ran
                else f"Not executed: the run paused for a human before this action ran "
                f"({conversation.not_executed_reason}). Check the screen and propose the next action again."
            )
            conversation.not_executed_reason = None
            if (part_ran or conversation.not_executed_ran) and conversation.call_spans:
                # A page dialog stopped the turn: the calls before its action ran, answer each for itself.
                failed_at = conversation.not_executed_ran
            conversation.not_executed_ran, conversation.not_executed_part_ran = 0, False
        elif recorded:
            executed = state.action_history[-1]
            ran = executed.action.action_type
            if conversation.proposed_action_types and ran not in conversation.proposed_action_types:
                detail = f" ({mark_focus_titles(executed.detail)})" if executed.detail else ""
                error = f"Not executed: the agent ran {ran.value}{detail} instead. Check the screen before going on."
            elif not executed.success:
                error = mark_focus_titles(executed.detail or "") or "The action failed."
                if executed.batch_failed_index is not None and conversation.call_spans:
                    failed_at = executed.batch_failed_index
        conversation.acknowledged_actions = len(state.action_history)

        results: list[dict[str, Any]] = []
        runnable_ids = [call["id"] for call in conversation.pending_calls if call["id"] not in conversation.unknown_call_ids]
        for call in conversation.pending_calls:
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": call["id"]}
            if call.get("toolset_name") == TOOLSET_NAME:
                result["toolset_name"] = TOOLSET_NAME
            if conversation.cut_off:
                result["is_error"] = True
                result["content"] = CUT_OFF_NOTE
            elif conversation.asked:
                if call.get("name") == ASK_USER:
                    result["content"] = [{"type": "text", "text": ASKED}]
                else:
                    result["is_error"] = True
                    result["content"] = ASKED_MIXED
            elif call["id"] in conversation.unknown_call_ids:
                result["is_error"] = True
                if call.get("name") == "zoom" and getattr(self.client, "zoom", False) is True:
                    result["content"] = _ZOOM_NOT_RUN
                else:
                    result["content"] = f"Error: there is no {call.get('name')} tool, so this call was not run."
            elif failed_at is not None:
                # Answer each call by where the batch stopped: calls whose actions all
                # ran are OK, the call on the failing action gets the error, and the
                # rest did not run. A wrong "did not run" makes Claude repeat a step.
                start, end = conversation.call_spans[call["id"]]
                if end <= failed_at:
                    result["content"] = [{"type": "text", "text": "OK"}]
                elif start <= failed_at:
                    result["is_error"] = True
                    result["content"] = f"Error: {error}"
                else:
                    result["is_error"] = True
                    result["content"] = _NOT_EXECUTED
            elif error is not None:
                # The calls cannot be matched to the batch's actions: report the
                # failure on the first call and mark the rest as skipped.
                result["is_error"] = True
                result["content"] = f"Error: {error}" if gated or call["id"] == runnable_ids[0] else _NOT_EXECUTED
            elif call.get("name") == "screenshot":
                result["content"] = [image_block]
            else:
                result["content"] = [{"type": "text", "text": "OK"}]
            # Failed or differently executed calls and mouse moves by a person during takeover
            # never commit a position, even if the mouse moved; the next coordinate-free click
            # uses the last confirmed spot.
            # Answering "OK" without a commit when no execution was recorded is deliberately conservative.
            if (recorded or failed_at is not None) and not result.get("is_error"):
                if call["id"] in conversation.pending_pointers:
                    conversation.pointer = conversation.pending_pointers[call["id"]]
            results.append(result)
        conversation.pending_pointers = {}
        conversation.pending_calls = []
        conversation.unknown_call_ids = frozenset()
        conversation.call_spans = {}
        conversation.asked = conversation.cut_off = False

        extra: list[dict[str, Any]] = []
        answered_with_image = error is None and any(r.get("content") == [image_block] for r in results)
        if not answered_with_image:
            if error is None and not results[-1].get("is_error"):
                results[-1]["content"] = [*results[-1]["content"], image_block]
            else:
                extra.append(image_block)
        current_url = await self._current_url()
        note = (f"Current URL: {current_url}" if current_url else "") + _hint_text(hints) + self._plan_reminder(state)
        if note.strip():
            extra.append({"type": "text", "text": note.strip()})
        return {"role": "user", "content": [*results, *extra]}

    @staticmethod
    def _plan_reminder(state: AgentState) -> str:
        """The last saved running plan (KAN-388) for a later turn; empty with the flag off."""
        if not running_plan_on():
            return ""
        return plan_reminder(getattr(state, "running_plan", None))

    async def _current_url(self) -> str | None:
        if self.browser_runtime is not None and hasattr(self.browser_runtime, "get_current_url"):
            try:
                return await self.browser_runtime.get_current_url()
            except Exception:  # the URL is a courtesy, never a blocker
                return None
        return None

    def _take_hints(self, run_id: str) -> list[str]:
        hints = self._advisory_hints.pop(run_id, None) or self._advisory_hints.pop("", None) or []
        return [h for h, _ in hints]

    @staticmethod
    def _has_acted(state: AgentState) -> bool:
        # A step reported as failed still counts: it may have done its job (a
        # submit that navigated away mid-batch), and Claude, who sees the screen,
        # is the one saying the task is done. The verifier judges that claim;
        # treating it as a wait instead loops on the "say so" nudge until max_steps.
        return any(
            executed.action.action_type not in {ActionType.WAIT, ActionType.STOP, ActionType.WAIT_FOR_USER}
            for executed in state.action_history
        )

    @staticmethod
    def _describe(calls: list[dict[str, Any]]) -> str:
        """Name the step by the call and its arguments, so two different steps on
        the same page never share a subgoal (see BrowserComputerUseBackend)."""
        described = []
        for call in calls:
            args = call.get("input") or {}
            details = " ".join(f"{key}={args[key]}" for key in sorted(args))
            described.append(f"{call.get('name', 'browser step')} {details}".strip())
        return "; ".join(described)


def _zoom_result(call: dict[str, Any], screenshot: Path, sent_width: int, sent_height: int) -> dict[str, Any]:
    """Answer a zoom call with the asked region of the full-resolution screenshot.

    ``region`` is ``[x0, y0, x1, y1]`` in the pixel space of the screenshots Claude is
    sent; the crop comes from the original capture, so it holds detail the downscaled
    screenshot lost, and is enlarged to fit ``_MAX_LONG_EDGE``."""
    result: dict[str, Any] = {"type": "tool_result", "tool_use_id": call["id"], "toolset_name": TOOLSET_NAME}
    region = (call.get("input") or {}).get("region")
    try:
        from PIL import Image

        x0, y0, x1, y1 = (float(value) for value in region or ())
        with Image.open(screenshot) as image:
            width, height = image.size
            scale_x = width / sent_width if sent_width else 1.0
            scale_y = height / sent_height if sent_height else 1.0
            box = (
                max(0, round(min(x0, x1) * scale_x)),
                max(0, round(min(y0, y1) * scale_y)),
                min(width, round(max(x0, x1) * scale_x)),
                min(height, round(max(y0, y1) * scale_y)),
            )
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                raise ValueError("empty region")
            crop = image.crop(box).convert("RGB")
        ratio = _MAX_LONG_EDGE / max(crop.size)
        crop = crop.resize(
            (max(1, round(crop.width * ratio)), max(1, round(crop.height * ratio))), Image.Resampling.LANCZOS
        )
        buffer = io.BytesIO()
        crop.save(buffer, format="JPEG", quality=85)
    except Exception:  # a bad region is Claude's to fix, never a crash
        result["is_error"] = True
        result["content"] = "Error: zoom needs region [x0, y0, x1, y1] inside the screenshot."
        return result
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    result["content"] = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}]
    return result


def _hint_text(hints: list[str]) -> str:
    if not hints:
        return ""
    return "\nAdvisory hints:\n" + "\n".join(f"- {h}" for h in hints)


def _with_step_images(messages: list[dict], images: list[ExtraImage], from_end: int) -> list[dict]:
    """``messages`` with the step's extra pictures (KAN-571) at the end of the message ``from_end`` from the end,
    in a copy; ``messages`` itself when there are none."""
    if not images:
        return messages
    extra: list[dict[str, Any]] = [{"type": "text", "text": LABEL}]
    extra += [{"type": "image", "source": {"type": "base64", "media_type": i.media_type, "data": i.b64}} for i in images]
    sent = list(messages)
    sent[-from_end] = {**sent[-from_end], "content": [*sent[-from_end]["content"], *extra]}
    return sent


def _without_images(message: dict[str, Any]) -> dict[str, Any]:
    """The user turn as written to disk, with image data elided."""

    def strip(block: Any) -> Any:
        if isinstance(block, dict):
            if block.get("type") == "image":
                return {"type": "image", "source": "<screenshot>"}
            return {key: strip(value) for key, value in block.items()}
        if isinstance(block, list):
            return [strip(item) for item in block]
        return block

    return strip(message)
