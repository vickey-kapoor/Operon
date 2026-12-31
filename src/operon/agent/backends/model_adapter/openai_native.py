"""OpenAI computer use (Responses API, ``{"type": "computer"}`` tool) as an ``AgentBackend``.

One stateful conversation per run, chained with ``previous_response_id``: each step
answers the previous turn's calls (a ``computer_call_output`` carrying the new
screenshot, a ``function_call_output`` for ``navigate`` / ``launch_app``) and reads
the next ones. A ``computer_call`` holds an ordered ``actions`` list (older replies
carry one ``action``); they map to neutral actions and run as one batch.

The model says it is done by replying with a message and no call. After it has
acted, that is a STOP (its own "done"); before, it is nudged to go on. A call with
pending safety checks pauses the run for a human; on resume every call of that reply
runs, in order, and the checks are acknowledged.
Experimental: used only through a registry profile with ``adapter: openai_native``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from operon.agent._agent_utils import saved_call
from operon.agent.actions.translation import build_policy_decision, calls_run
from operon.agent.app_catalog import (
    launch_targets,
    on_osworld_machine,
    on_xfce_machine,
)
from operon.agent.ask_user import (
    ASK_USER,
    ASKED,
    ASKED_MIXED,
    OPENAI_TOOL,
    ask_user_instruction,
    ask_user_on,
    question_action,
)
from operon.agent.backends.base import (
    AgentBackend,
    BackendCompatibilityError,
    drop_replaced,
    restore_hints,
    snapshot_hints,
)
from operon.agent.backends.model_adapter.actions import (
    SCROLL_STEP_PX,
    CoordinateMapper,
    InvalidAction,
    NeutralAction,
    to_payload,
)
from operon.agent.backends.model_adapter.backend import (
    ADVISORY_HEADING,
    INVALID_PREFIX,
    _stop,
    _without_images,
)
from operon.agent.backends.model_adapter.formats.base import PromptContext
from operon.agent.backends.model_adapter.images import SentImage, prepare_image
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.backends.model_adapter.transports import (
    ModelCutOffError,
    ModelTransportError,
)
from operon.agent.cut_off import (
    CUT_OFF_NOTE,
    DROPPED_REPLY_NOTE,
    cut_off_pause,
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
from operon.agent.short_context import (
    KEEP_TURNS,
    EarlierTurn,
    describe_call,
    dialog_stop_text,
    kept_advice,
    ran_first,
    render_summary,
)
from operon.agent.task_suffix import task_suffix
from operon.core.held_keys import held_key_duplicate, held_key_refusal, holding_phrase
from operon.core.running_plan_switch import running_plan_on
from operon.core.secret_text import (
    cut_without_fragment,
    mask_then_cut,
    saved_json,
    saved_text,
)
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

# The words of a final reply are the task's answer, so they get far more room than a step's reason. A bound stays only so
# that a runaway reply cannot fill the run's files.
FINAL_WORDS_LIMIT = 100_000
_CONTINUE = "Continue with the task. When it is fully done, reply with one sentence saying so and make no call."
_DONE_RULE = (
    "When the task is fully done, reply with one short sentence saying what the screen shows and make no "
    "further calls. Put any answer the task asks for in that sentence."
)


def _instructions() -> str:
    return f"You operate a computer to complete a task. {_DONE_RULE}{give_up_instruction()}{ask_user_instruction()}"


def _custom_tools(environment: str) -> list[dict[str, Any]]:
    return [*_environment_tools(environment), *([OPENAI_TOOL] if ask_user_on() else [])]


def _environment_tools(environment: str) -> list[dict[str, Any]]:
    if environment == "desktop":
        if on_osworld_machine():
            instead = "clicking Activities, the dock or desktop icons"
        elif on_xfce_machine():
            instead = "using the Applications menu or panel"
        else:
            instead = "using the Start menu or panel"
        return [{
            "type": "function",
            "name": "launch_app",
            "description": f"Open a desktop application by name, instead of {instead}.",
            "parameters": {
                "type": "object",
                "properties": {"app": {"type": "string", "enum": sorted(launch_targets())}},
                "required": ["app"],
                "additionalProperties": False,
            },
        }]
    return [{
        "type": "function",
        "name": "navigate",
        "description": "Open an http or https URL in the current tab. The screenshots show no address bar.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
            "additionalProperties": False,
        },
    }]


def computer_actions(call: dict[str, Any]) -> list[NeutralAction]:
    """The neutral actions of one ``computer_call``, in order."""
    raw = call.get("actions")
    if raw is None and call.get("action") is not None:
        raw = [call["action"]]
    if not isinstance(raw, list) or not raw:
        raise InvalidAction("computer_call has no actions")
    actions: list[NeutralAction] = []
    for action in raw:
        if not isinstance(action, dict):
            raise InvalidAction("a computer action must be an object")
        kind = action.get("type")
        held = _held_keys(action, kind) if isinstance(kind, str) and kind in _HELD_KINDS else []
        if isinstance(kind, str) and kind in _NO_KEY_KINDS and not _no_keys(action.get("keys")):
            raise InvalidAction(f"{kind} cannot hold keys")
        first = len(actions)
        point = {"x": action.get("x"), "y": action.get("y")}
        if kind == "click":
            button = str(action.get("button") or "left").lower()
            if button not in _BUTTONS:
                raise InvalidAction(f"unknown click button {action.get('button')!r}")
            if held and button in {"back", "forward", "middle", "wheel"}:
                raise InvalidAction(f"keys cannot be held during a {button} click; drop the keys")
            if button == "back":
                actions.append(NeutralAction("key", {"keys": "alt+Left"}))
            elif button == "forward":
                actions.append(NeutralAction("key", {"keys": "alt+Right"}))
            else:
                name = {"right": "right_click", "wheel": "middle_click", "middle": "middle_click"}.get(button, "click")
                actions.append(NeutralAction(name, point))
        elif kind == "double_click":
            actions.append(NeutralAction("double_click", point))
        elif kind == "move":
            actions.append(NeutralAction("hover", point))
        elif kind == "type":
            actions.append(NeutralAction("type", {"text": action.get("text")}))
        elif kind == "keypress":
            keys = action.get("keys") or []
            actions.append(NeutralAction("key", {"keys": [str(k) for k in keys] if isinstance(keys, list) else str(keys)}))
        elif kind == "scroll":
            if isinstance(action.get("scroll_x"), bool) or isinstance(action.get("scroll_y"), bool):
                raise InvalidAction("scroll_x and scroll_y must be numbers of pixels")
            try:
                dx, dy = float(action.get("scroll_x") or 0), float(action.get("scroll_y") or 0)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InvalidAction("scroll_x and scroll_y must be numbers of pixels") from exc
            if not (math.isfinite(dx) and math.isfinite(dy)):
                raise InvalidAction("scroll_x and scroll_y must be finite numbers")
            if dx == 0 and dy == 0:
                raise InvalidAction("scroll needs a non-zero scroll_x or scroll_y")
            if abs(dy) >= abs(dx):
                direction, amount = ("down" if dy > 0 else "up"), abs(dy)
            else:
                direction, amount = ("right" if dx > 0 else "left"), abs(dx)
            # OpenAI scrolls by pixels; neutral scroll counts 100-pixel wheel notches.
            actions.append(NeutralAction("scroll", {**point, "direction": direction, "amount": max(1, round(amount / 100))}))
        elif kind == "drag":
            path = action.get("path") or []
            if not isinstance(path, (list, tuple)) or len(path) < 2:
                raise InvalidAction("drag needs a path of at least two points")
            (sx, sy), (ex, ey) = (_xy(path[0]), _xy(path[-1]))
            actions.append(NeutralAction("drag", {"start_x": sx, "start_y": sy, "end_x": ex, "end_y": ey}))
        elif kind == "wait":
            actions.append(NeutralAction("wait", {"seconds": 2}))
        elif kind == "screenshot":
            actions.append(NeutralAction("screenshot"))
        else:
            raise InvalidAction(f"unknown computer action {kind!r}")
        if held:
            actions[first:] = [replace(made, held=tuple(held)) for made in actions[first:]]
    return actions


_BUTTONS = frozenset({"left", "right", "wheel", "middle", "back", "forward"})
_HELD_KINDS = frozenset({"click", "double_click", "move", "scroll", "drag"})


_NO_KEY_KINDS = frozenset({"type", "wait", "screenshot"})


def _no_keys(keys: Any) -> bool:
    """True when ``keys`` names nothing: missing, empty, false or zero."""
    return keys is None or keys is False or keys == [] or keys == "" or (type(keys) in (int, float) and keys == 0)


def _held_keys(action: dict[str, Any], kind: str) -> list[str]:
    """The keys an action holds down: a list of names, or one string split on "+"."""
    keys = action.get("keys")
    if _no_keys(keys):
        return []
    parts = keys.split("+") if isinstance(keys, str) else keys
    if not isinstance(parts, list) or not all(isinstance(k, str) for k in parts):
        raise InvalidAction(f"{kind} keys must be a list of key names")
    parts = [k.strip() for k in parts]
    if not all(parts):
        raise InvalidAction(f"{kind} keys has a blank key name")
    if (refusal := held_key_refusal(parts, "hover" if kind == "move" else kind.replace("_", " "))) is not None:
        raise InvalidAction(refusal)
    if (dup := held_key_duplicate(parts)) is not None:
        raise InvalidAction(f"{kind} names the key {dup!r} twice")
    return parts


def _xy(point: Any) -> tuple[Any, Any]:
    if isinstance(point, dict):
        return point.get("x"), point.get("y")
    if isinstance(point, (list, tuple)) and len(point) == 2:
        return point[0], point[1]
    raise InvalidAction("a drag path point must be {x, y} or [x, y]")


@dataclass(slots=True)
class _Conversation:
    previous_response_id: str | None = None
    # Calls of the last response that still need an output item.
    pending: list[dict[str, Any]] = field(default_factory=list)
    acknowledged_actions: int = 0
    invalid: str | None = None
    # What the last reply's calls hear when one of them asked the person a question (KAN-575).
    asked: str | None = None
    # The last reply was cut off, so none of its calls ran (KAN-509).
    cut_off: bool = False
    # Every try of the last request was cut off, so the next one says so.
    dropped: bool = False
    not_executed_reason: str | None = None
    not_executed_ran: int = 0  # actions of the turn that did run before a page dialog stopped it
    not_executed_part_ran: bool = False  # the dialog's action ran at least in part (KAN-472)
    not_executed_untyped: bool = False  # it only clicked; read only with the flag above (KAN-470)
    # Per model action of the payload that runs, the action count after it (``calls_run``).
    action_ends: list[int] = field(default_factory=list)
    # Every safety check of the held reply; each call's own are acknowledged with its output.
    held_checks: list[dict[str, Any]] = field(default_factory=list)
    # The whole held reply's actions, run without a new request once the human resumes the run.
    held_payload: dict[str, Any] | None = None
    invalid_replies: int = 0
    replies: int = 0
    # KAN-395 (OPERON_SHORT_CONTEXT): every reply so far, and how many the current chain holds.
    history: list[EarlierTurn] = field(default_factory=list)
    chain_replies: int = 0
    # The first request's advisory notes, sent again on every new chain.
    first_advice: str = ""


class OpenAIComputerUseBackend(AgentBackend):
    def __init__(
        self,
        *,
        profile: ModelProfile,
        client: Any,
        environment: Literal["browser", "desktop"],
        task_prompt_path: Path,
        browser_runtime: Any = None,
    ) -> None:
        self.profile = profile
        self.client = client
        self.environment = environment
        self.browser_runtime = browser_runtime
        self._task_template = task_prompt_path.read_text(encoding="utf-8")
        self._runs: dict[str, _Conversation] = {}
        self._cached_decision: PolicyDecision | None = None
        self._last_frames: dict[str, CaptureFrame] = {}
        self._last_debug: ModelDebugArtifacts | None = None
        self._hints: dict[str, list[tuple[str, str]]] = {}
        # Runs where the human resumed with a correction rather than an approval.
        self._corrected: set[str] = set()

    def prompt_texts(self) -> dict[str, str]:
        return {
            "template": self._task_template,
            "environment_rules": PromptContext.environment_rules(self.environment),
            "instructions": _instructions(),
            "continue": _CONTINUE,
            "hints_heading": ADVISORY_HEADING,
            "task_suffix": task_suffix(get_settings()),
            "plan": plan_prompt_text(running_plan_on(), None),
            "tools": tool_text([{"type": "computer"}, *_custom_tools(self.environment)]),
        }

    @property
    def model_label(self) -> str | None:
        return self.profile.name or None

    async def perceive(self, screenshot: CaptureFrame, state: AgentState) -> ScreenPerception:
        # A step that fails before this ends must not report the previous step's files.
        self._last_debug = None
        self._last_frames[state.run_id] = screenshot
        step_dir = Path(screenshot.artifact_path).resolve().parent
        step_dir.mkdir(parents=True, exist_ok=True)
        prompt_path, raw_path = step_dir / "model_prompt.json", step_dir / "model_raw.json"
        parsed_path, usage_path = step_dir / "model_parsed.json", step_dir / "model_usage.json"
        retries_path = step_dir / "model_retries.json"

        conv = self._runs.setdefault(state.run_id, _Conversation())
        if conv.held_payload is not None and state.run_id in self._corrected:
            # The human answered the safety check with a correction, not an approval:
            # drop the held actions and tell the model they did not run.
            conv.held_payload, conv.held_checks = None, []
            conv.not_executed_reason = "the user declined this action and sent a correction"
            conv.not_executed_ran, conv.not_executed_part_ran = 0, False
        self._corrected.discard(state.run_id)
        if conv.held_payload is not None:
            # The run paused on a safety check and a human resumed it: run the held
            # actions now; the next step acknowledges the checks with the outcome.
            payload, conv.held_payload = conv.held_payload, None
            conv.not_executed_reason, conv.not_executed_ran, conv.not_executed_part_ran = None, 0, False
            self._cached_decision = build_policy_decision({
                "action": payload,
                "rationale": "Running the action the human confirmed.",
                "confidence": 0.7,
                "active_subgoal": "run the confirmed action",
            })
            conv.acknowledged_actions = len(state.action_history)
            self._last_debug = None
            # No model was called, but the step's folder still has to say what it is about to run: after a crash
            # this is all that shows a typed secret (KAN-477).
            bg_writer.enqueue(parsed_path, saved_json({
                "profile": self.profile.name,
                "parser": "openai_native",
                "decision": self._cached_decision.model_dump(mode="json"),
            }))
            return ScreenPerception(
                summary="Confirmed action resumed",
                page_hint=PageHint.UNKNOWN,
                visible_elements=[],
                capture_artifact_path=screenshot.artifact_path,
                confidence=0.5,
                elements_reported=False,
            )
        image = prepare_image(Path(screenshot.artifact_path), self.profile.image)
        mapper = CoordinateMapper(
            space="pixels",
            sent_width=image.width,
            sent_height=image.height,
            screen_width=screenshot.width or image.source_width,
            screen_height=screenshot.height or image.source_height,
            scroll_step=SCROLL_STEP_PX,
        )
        saved_hints = snapshot_hints(self._hints, state.run_id)
        # The server holds the history, so a short context means starting a new chain (KAN-395). Not while a
        # safety check is open: it can only be acknowledged on the chain that asked.
        restart = (
            get_settings().short_context
            and conv.previous_response_id is not None
            and conv.chain_replies >= 2 * KEEP_TURNS
            and not conv.held_checks
            and conv.held_payload is None
        )
        # What the last turn's calls came to, recorded on its history entry once the request succeeds.
        outcome = self._outcome(conv, state) if conv.pending else ""
        input_items, advice = await self._input(conv, state, image, outcome, restart=restart)
        input_items = _with_step_images(input_items, self.step_images_for(state.run_id, screenshot.artifact_path))
        tools = [{"type": "computer"}, *_custom_tools(self.environment)]
        # Instructions do not carry over through previous_response_id, so send them every turn.
        instructions = _instructions()
        bg_writer.enqueue(prompt_path, saved_json({"input": _without_images(input_items), "tools": tools}, indent=2))
        # A step cancelled while perceiving did not count, so the next one uses this folder again: keep what that
        # call spent and add to it (KAN-543).
        await bg_writer.flush()
        earlier_usage, earlier_retries = saved_call(usage_path, retries_path)

        def record_call() -> ModelDebugArtifacts:
            """Save what the call spent and every attempt that gave no answer, also when it failed (KAN-543)."""
            usage = self.client.latest_usage() if hasattr(self.client, "latest_usage") else None
            usage = usage if isinstance(usage, ModelUsage) else None
            new_retries = self.client.latest_attempts() if hasattr(self.client, "latest_attempts") else []
            retries = [*earlier_retries, *new_retries]
            if usage is not None:
                usage = merge_usage(earlier_usage, usage) or usage
                bg_writer.enqueue(usage_path, usage.model_dump_json(indent=2))
            else:
                usage = earlier_usage
            if new_retries:
                number = step_dir.name.removeprefix("step_")
                bg_writer.enqueue(retries_path, json.dumps(
                    {"run_id": state.run_id, "step": int(number) if number.isdigit() else None, "retries": retries},
                    indent=2))
            return ModelDebugArtifacts(
                prompt_artifact_path=str(prompt_path),
                raw_response_artifact_path=None,  # only a good reply writes these two (KAN-677)
                parsed_artifact_path=None,
                usage_artifact_path=str(usage_path),
                usage=usage,
                model_retries=retries,
            )

        async def save_so_far() -> None:
            # Before a call is asked again: a process killed at its deadline keeps what it lost until then.
            record_call()
            await bg_writer.flush()

        tracked = {"before_retry": save_so_far} if hasattr(self.client, "latest_attempts") else {}
        try:
            response = await self.client.create(
                **tracked,
                input_items=input_items,
                tools=tools,
                previous_response_id=None if restart else conv.previous_response_id,
                instructions=instructions,
            )
        except ModelCutOffError:
            # KAN-509: every try was cut off, so pause now instead of paying for more turns. The conversation is
            # left as it was, so the turn after the person's answer answers the same calls.
            restore_hints(self._hints, saved_hints)
            conv.dropped = True
            self._last_debug = record_call()
            self._cached_decision = build_policy_decision(cut_off_pause(""))
            return ScreenPerception(
                summary="The model's reply was cut off",
                page_hint=PageHint.UNKNOWN,
                visible_elements=[],
                capture_artifact_path=screenshot.artifact_path,
                confidence=0.5,
                elements_reported=False,
            )
        except ModelTransportError as exc:
            # The conversation is left as it was, so a later step answers the same calls.
            restore_hints(self._hints, saved_hints)
            failed = record_call()
            if failed.usage is not None or failed.model_retries:
                self._last_debug = failed
            raise BackendCompatibilityError(str(exc)) from exc
        except asyncio.CancelledError:
            restore_hints(self._hints, saved_hints)
            record_call()
            raise
        except Exception:  # an error nothing above names: the call may have been billed all the same
            restore_hints(self._hints, saved_hints)
            self._last_debug = record_call()
            raise
        called = record_call()
        conv.held_checks, conv.not_executed_reason, conv.dropped = [], None, False
        conv.not_executed_ran, conv.not_executed_part_ran = 0, False
        bg_writer.enqueue(raw_path, saved_json(response, indent=2))
        conv.previous_response_id = response["id"]
        conv.chain_replies = 1 if restart else conv.chain_replies + 1
        if conv.history and outcome:
            conv.history[-1].result = outcome
        if not conv.replies:
            conv.first_advice = advice
        conv.replies += 1
        conv.acknowledged_actions = len(state.action_history)

        output = response.get("output") or []
        calls = [item for item in output if item.get("type") in {"computer_call", "function_call"}]
        text = join_text_parts(
            [
                part.get("text", "").strip()
                for item in output
                if item.get("type") == "message"
                for part in item.get("content") or []
                if part.get("type") in {"output_text", "text"} and part.get("text", "").strip()
            ]
        )
        conv.pending, conv.invalid = calls, None
        status = response.get("status")
        conv.cut_off = status == "incomplete" or bool(calls and status in ("failed", "cancelled"))
        asked = None if conv.cut_off else next(
            (c for c in calls if ask_user_on() and c.get("type") == "function_call" and c.get("name") == ASK_USER), None
        )
        conv.asked = None if asked is None else (ASKED_MIXED if len(calls) > 1 else ASKED)
        conv.action_ends = []
        actions: list[NeutralAction] = []
        checks: list[dict[str, Any]] = []
        decision: PolicyDecision | None = None
        if conv.cut_off:
            # KAN-509: nothing of this reply runs, so nothing is held for approval either.
            decision = build_policy_decision(cut_off_payload(state, text or ""))
        try:
            if asked is not None:
                # KAN-575: nothing else of this reply runs, so its safety checks are never held or acknowledged.
                decision = build_policy_decision({
                    "action": question_action(_arguments(asked)),
                    "rationale": text or "",
                    "confidence": 0.7,
                    "active_subgoal": "ask the person",
                })
            for call in [] if asked is not None or conv.cut_off else calls:
                if call.get("type") == "computer_call":
                    checks.extend(call.get("pending_safety_checks") or [])
                    actions.extend(computer_actions(call))
                else:
                    actions.append(_function_action(call))
            if checks:
                # The yes runs the whole reply, since every call of it is answered as run (KAN-462).
                conv.held_payload, conv.held_checks = to_payload(actions, mapper, conv.action_ends), checks
                decision = build_policy_decision({
                    "action": {"action_type": "wait_for_user", "text": _safety_question(checks, actions)},
                    "rationale": text or "",
                    "confidence": 0.5,
                    "active_subgoal": "confirm a sensitive action",
                })
            elif actions:
                decision = build_policy_decision({
                    "action": to_payload(actions, mapper, conv.action_ends),
                    "rationale": text,
                    "confidence": 0.7,
                    "active_subgoal": mask_then_cut(
                        "; ".join(f"{a.name} {a.args}{holding_phrase(list(a.held))}" for a in actions), 500
                    ),
                })
        except InvalidAction as exc:
            # Nothing of this reply runs, so nothing is held for approval either.
            conv.held_payload, conv.held_checks = None, []
            conv.invalid = str(exc)
            conv.invalid_replies += 1
            decision = build_policy_decision({
                "action": {"action_type": "wait", "wait_ms": 500},
                "rationale": f"{INVALID_PREFIX}{exc}",
                "confidence": 0.3,
                "active_subgoal": "reply with valid actions",
            })
        if decision is None:
            ended = not calls and response.get("status") in (None, "completed")
            # KAN-509: only a reply that ended normally can mean done.
            # A give-up in words ends the run even before the model has acted (KAN-524).
            # A reply that is only a plan is a done only when it finished cleanly and holds the answer (KAN-627).
            answered = not is_plan_only(text) or plan_ends_task(text)
            if ended and ((_has_acted(state) and answered) or says_gave_up(text)):
                # This reply's words are the answer itself, so they are kept whole, as Gemini's and Claude's are.
                decision = _stop(text or "", None, limit=FINAL_WORDS_LIMIT)
            else:
                wait_payload: dict[str, Any] = {
                    "action": {"action_type": "wait", "wait_ms": 1000},
                    "rationale": text or "",
                    "confidence": 0.4,
                    "active_subgoal": "start the task",
                }
                if ended:
                    # Words only, before acting: the loop counts these (KAN-204).
                    wait_payload["words_only"] = visible_words(text)
                decision = build_policy_decision(wait_payload)
        self._cached_decision = decision
        if get_settings().short_context:
            done = [] if conv.invalid else actions
            conv.history.append(EarlierTurn(
                words=text,
                actions=[describe_call(a.name, a.args, a.held) for a in done],
                result=CUT_OFF_NOTE if conv.cut_off else "",
            ))

        perception = ScreenPerception(
            summary=mask_then_cut(visible_words(text), 2000) or f"{self.environment.title()} screen observed",
            page_hint=PageHint.UNKNOWN,
            visible_elements=[],
            capture_artifact_path=screenshot.artifact_path,
            confidence=0.5,
            elements_reported=False,
        )
        bg_writer.enqueue(parsed_path, saved_json({
            "profile": self.profile.name,
            "parser": "openai_native",
            "invalid": conv.invalid is not None,
            "invalid_reason": conv.invalid,
            "invalid_replies": conv.invalid_replies,
            "replies": conv.replies,
            "actions": [{"name": a.name, "args": a.args, "held": list(a.held)} for a in actions],
            "sent_image": [image.width, image.height],
            "screen": [screenshot.width, screenshot.height],
            "decision": decision.model_dump(mode="json"),
        }))
        self._last_debug = called.model_copy(
            update={"raw_response_artifact_path": str(raw_path), "parsed_artifact_path": str(parsed_path)}
        )
        return perception

    async def choose_action(self, state: AgentState, perception: ScreenPerception) -> PolicyDecision:
        if self._cached_decision is None:
            frame = self._last_frames.get(state.run_id)
            if frame is None or not perception.capture_artifact_path:
                raise RuntimeError("No cached OpenAI decision available")
            await self.perceive(frame.model_copy(update={"artifact_path": perception.capture_artifact_path}), state)
        decision, self._cached_decision = self._cached_decision, None
        if decision is None:
            raise RuntimeError("No OpenAI decision was produced")
        return decision

    def latest_debug_artifacts(self) -> ModelDebugArtifacts | None:
        return self._last_debug

    def has_held_actions(self, run_id: str) -> bool:
        """Whether the run is paused on a call the model asked the user to confirm."""
        conv = self._runs.get(run_id)
        return bool(conv is not None and conv.held_payload is not None)

    def discard_held_actions(self, run_id: str, reason: str) -> None:
        """The user answered the confirmation with a correction: the held call never runs."""
        conv = self._runs.get(run_id)
        if conv is None or conv.held_payload is None:
            return
        conv.held_payload, conv.held_checks = None, []
        conv.not_executed_reason = reason.removeprefix("Not executed: ").rstrip(".")
        conv.not_executed_ran, conv.not_executed_part_ran = 0, False  # the reason already says what ran

    def add_advisory_hints(self, hints: list[str], source: str = "", run_id: str = "") -> None:
        bucket = self._hints.setdefault(run_id, [])
        drop_replaced(bucket, source)
        bucket.extend((h, source) for h in hints if h)
        if source == "user_override":
            self._corrected.add(run_id)

    def clear_advisory_hints(self, run_id: str = "") -> None:
        self._hints.pop(run_id, None)

    def note_not_executed(
        self, run_id: str, reason: str, ran: int = 0, *, part_ran: bool = False, untyped: bool = False
    ) -> None:
        conv = self._runs.get(run_id)
        if conv is not None and conv.pending:
            conv.not_executed_reason = cut_without_fragment(reason.strip(), 300) or "blocked by a gate"
            conv.not_executed_ran = ran
            conv.not_executed_part_ran = part_ran
            conv.not_executed_untyped = untyped

    def invalid_reply_counts(self, run_id: str) -> tuple[int, int]:
        conv = self._runs.get(run_id)
        return (conv.invalid_replies, conv.replies) if conv else (0, 0)

    async def _input(
        self, conv: _Conversation, state: AgentState, image: SentImage, outcome: str, *, restart: bool = False
    ) -> tuple[list[dict[str, Any]], str]:
        """The request's input, and what of its notes to keep if it is the run's first."""
        screenshot_part = {"type": "input_image", "image_url": image.data_url}
        notes, advice = await self._notes(state.run_id)
        first = conv.previous_response_id is None or restart
        if conv.cut_off and not conv.pending:
            # A cut-off reply with words only: there is no call output that could say so.
            notes = "\n\n".join(p for p in (CUT_OFF_NOTE, notes) if p)
        if conv.dropped:
            notes = "\n\n".join(p for p in (DROPPED_REPLY_NOTE, notes) if p)
        if not first and running_plan_on():
            # KAN-388: later turns carry the last saved plan, as the Claude backend does.
            notes = "\n\n".join(p for p in (notes, plan_reminder(state.running_plan).strip()) if p)
        if first:
            task = self._task_template.format(
                intent=state.intent, environment_rules=PromptContext.environment_rules(self.environment)
            ) + task_suffix(get_settings()) + plan_prompt_text(running_plan_on(), state) + earlier_task_note(state)
            summary = last = ""
            if restart:
                history = list(conv.history)
                if history and outcome:
                    history[-1] = replace(history[-1], result=outcome)
                summary = render_summary(
                    history, self.person_notes_for(state.run_id), self.summary_cache_for(state.run_id)
                )
                last = outcome if outcome != "OK" else ""
            kept = conv.first_advice if restart else ""
            text = "\n\n".join(p for p in (task, kept, summary, last, notes) if p)
            return [{"role": "user", "content": [{"type": "input_text", "text": text}, screenshot_part]}], advice
        if not conv.pending:
            text = "\n\n".join(p for p in (_CONTINUE, notes) if p)
            return [{"role": "user", "content": [{"type": "input_text", "text": text}, screenshot_part]}], advice

        items: list[dict[str, Any]] = []
        for call in conv.pending:
            if call.get("type") == "computer_call":
                item: dict[str, Any] = {
                    "type": "computer_call_output",
                    "call_id": call.get("call_id"),
                    "output": {"type": "computer_screenshot", "image_url": image.data_url},
                }
                if conv.held_checks and (own := call.get("pending_safety_checks")):
                    item["acknowledged_safety_checks"] = own
                items.append(item)
            else:
                items.append({"type": "function_call_output", "call_id": call.get("call_id"), "output": outcome})
        extra = "\n\n".join(p for p in ((outcome if outcome != "OK" else ""), notes) if p)
        content: list[dict[str, Any]] = [{"type": "input_text", "text": extra}] if extra else []
        if conv.asked and not any(call.get("type") == "computer_call" for call in conv.pending):
            # KAN-575: the person may have changed the screen while answering, and no call output shows it.
            content.append(screenshot_part)
        if content:
            items.append({"role": "user", "content": content})
        return items, advice

    def _outcome(self, conv: _Conversation, state: AgentState) -> str:
        if conv.cut_off:
            return CUT_OFF_NOTE
        if conv.invalid:
            return f"Error: those actions could not be run ({conv.invalid}), so nothing ran."
        if conv.asked:
            return conv.asked
        if conv.not_executed_reason:
            reason = conv.not_executed_reason
            ran = calls_run(conv.action_ends, conv.not_executed_ran)
            if conv.not_executed_part_ran:
                return dialog_stop_text(ran, reason, untyped=conv.not_executed_untyped)
            if ran:
                return (
                    f"Partly executed: the first {ran} action(s) of your reply DID run, so do "
                    f"not repeat them; the run then paused for a human ({reason}) and the rest did not run. "
                    "Check the screen and propose the next action again."
                )
            return (
                f"Not executed: the run paused for a human before this action ran ({reason}). "
                "Check the screen and propose the next action again."
            )
        if len(state.action_history) > conv.acknowledged_actions:
            executed = state.action_history[-1]
            if not executed.success:
                ran = calls_run(conv.action_ends, executed.batch_failed_index or 0)
                return ran_first(ran, f"Error: {mark_focus_titles(executed.detail or '') or 'the action failed'}")
        return "OK"

    async def _notes(self, run_id: str) -> tuple[str, str]:
        parts = []
        if self.environment == "browser" and self.browser_runtime is not None and hasattr(self.browser_runtime, "get_current_url"):
            try:
                if url := await self.browser_runtime.get_current_url():
                    parts.append(f"Current URL: {url}")
            except Exception:  # the URL is a courtesy, never a blocker
                pass
        hints = self._hints.pop(run_id, None) or self._hints.pop("", None) or []
        if hints:
            parts.append(ADVISORY_HEADING + "\n".join(f"- {h}" for h, _ in hints))
        return "\n".join(parts), kept_advice(hints)


def _with_step_images(items: list[dict[str, Any]], images: list[ExtraImage]) -> list[dict[str, Any]]:
    """The request's input with the step's extra pictures (KAN-571) after the screenshot; ``items`` itself when
    there are none. They join the last user message, or one of their own after the call outputs."""
    if not images:
        return items
    extra: list[dict[str, Any]] = [{"type": "input_text", "text": LABEL}]
    extra += [{"type": "input_image", "image_url": i.data_url} for i in images]
    if items and items[-1].get("role") == "user":
        return [*items[:-1], {**items[-1], "content": [*items[-1]["content"], *extra]}]
    return [*items, {"role": "user", "content": extra}]


def _safety_question(checks: list[dict[str, Any]], actions: list[NeutralAction]) -> str:
    """What the person is asked: the checks, then every action a yes runs."""
    reason = "; ".join(str(c.get("message") or c.get("code") or "safety check") for c in checks)
    # Masked before the cut, after the prefix: this text ends up in the saved pause (KAN-426).
    prefix = "OpenAI safety check: "
    # On one line, so it cannot draw a list of its own; masked first, as a secret may span lines (KAN-486).
    asked = prefix + "\\n".join(saved_text(reason).splitlines())[: 500 - len(prefix)]
    if not actions:
        return asked
    order = ", in order" if len(actions) > 1 else ""
    return f"{asked} A yes runs{order}: {'; '.join(_named_for_person(a) for a in actions)}"


def _named_for_person(action: NeutralAction) -> str:
    """An action as the pause names it: arguments masked, then as JSON, so typed text is quoted and stays on one line."""
    args = json.dumps(json.loads(saved_json(action.args or {})), ensure_ascii=False)
    shown = args if len(args) <= 500 else f"{args[:500]}... ({len(args) - 500} more characters)"
    return f"{action.name} {shown}{holding_phrase(list(action.held))}"


def _arguments(call: dict[str, Any]) -> Any:
    """A function call's arguments; None when they are not valid JSON."""
    try:
        return json.loads(call.get("arguments") or "{}")
    except json.JSONDecodeError:
        return None


def _function_action(call: dict[str, Any]) -> NeutralAction:
    name = call.get("name")
    try:
        arguments = json.loads(call.get("arguments") or "{}")
    except json.JSONDecodeError as exc:
        raise InvalidAction(f"the arguments of {name} are not valid JSON") from exc
    if name in {"navigate", "launch_app"} and isinstance(arguments, dict):
        return NeutralAction(name, arguments)
    raise InvalidAction(f"there is no {name!r} tool")


def _has_acted(state: AgentState) -> bool:
    return any(
        executed.action.action_type not in {ActionType.WAIT, ActionType.STOP, ActionType.WAIT_FOR_USER}
        for executed in state.action_history
    )
