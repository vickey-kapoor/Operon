"""``ModelAdapterBackend``: any profiled model as an ``AgentBackend``."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from operon.agent._agent_utils import saved_usage
from operon.agent.actions.translation import build_policy_decision, calls_run
from operon.agent.ask_user import ASKED, ASKED_MIXED, question_action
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
    to_payload,
)
from operon.agent.backends.model_adapter.formats import (
    ActionFormat,
    ParsedReply,
    PromptContext,
    Turn,
    get_format,
)
from operon.agent.backends.model_adapter.images import SentImage, prepare_image
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.backends.model_adapter.transports import ModelTransportError
from operon.agent.cut_off import CUT_OFF_NOTE, cut_off_payload
from operon.agent.done_proof import clean_proof_steps
from operon.agent.follow_up import earlier_task_note
from operon.agent.perception.smart_capture import LABEL
from operon.agent.prompt_version import tool_text
from operon.agent.running_plan import parse_plan_block, plan_prompt_text, visible_words
from operon.agent.short_context import (
    EarlierTurn,
    condensed_turns,
    describe_call,
    dialog_stop_text,
    kept_advice,
    ran_first,
    render_summary,
)
from operon.agent.task_suffix import task_suffix
from operon.core.answer_text import safe_cut
from operon.core.running_plan_switch import running_plan_on
from operon.core.secret_text import cut_without_fragment, mask_then_cut, saved_json
from operon.core.settings import get_settings
from operon.core.text_parts import whole_characters, whole_strings
from operon.core.untrusted import mark_focus_titles
from operon.models.capture import CaptureFrame
from operon.models.logs import ModelDebugArtifacts
from operon.models.perception import PageHint, ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.state import AgentState
from operon.models.usage import ModelUsage, merge_usage
from operon.store.background_writer import bg_writer

logger = logging.getLogger(__name__)

# Rationale prefix of a STOP the model chose with ``fail``; the own-done verifier
# reads it to end the run as given up rather than as a claimed success.
GAVE_UP_PREFIX = "Model gave up: "
# Rationale prefix of the WAIT that stands in for a reply the parser could not use.
INVALID_PREFIX = "Invalid model reply: "


# Heads the advisory notes of a turn, here and in the native GPT backend.
ADVISORY_HEADING = "Advisory hints:\n"


@dataclass(slots=True)
class _Run:
    turns: list[Turn] = field(default_factory=list)
    acknowledged_actions: int = 0
    not_executed_reason: str | None = None
    not_executed_ran: int = 0  # actions of the turn that did run before a page dialog stopped it
    not_executed_part_ran: bool = False  # the dialog's action ran at least in part (KAN-472)
    not_executed_untyped: bool = False  # it only clicked; read only with the flag above (KAN-470)
    refused_reason: str | None = None  # KAN-396: the loop did not accept the last call
    invalid_replies: int = 0
    replies: int = 0
    # The first turn's advisory notes, repeated once that turn is condensed (KAN-395).
    first_advice: str = ""


class ModelAdapterBackend(AgentBackend):
    """Prompt and history builder + transport + action parser for one model profile.

    The history keeps every turn, with the screenshot for only the last
    ``history_screens`` of them (older ones become a short text placeholder). A reply
    the parser cannot use is recorded and answered with a WAIT, and the model is told
    why on the next turn; it never crashes the run.
    """

    def __init__(
        self,
        *,
        profile: ModelProfile,
        client: Any,
        environment: Literal["browser", "desktop"],
        task_prompt_path: Path,
        action_format: ActionFormat | None = None,
        browser_runtime: Any = None,
    ) -> None:
        self.profile = profile
        self.client = client
        self.environment = environment
        self.format = action_format or get_format(profile.parser)
        self.browser_runtime = browser_runtime
        self._task_template = task_prompt_path.read_text(encoding="utf-8")
        self._runs: dict[str, _Run] = {}
        self._cached_decision: PolicyDecision | None = None
        self._last_frames: dict[str, CaptureFrame] = {}
        self._last_debug: ModelDebugArtifacts | None = None
        self._hints: dict[str, list[tuple[str, str]]] = {}

    # ── AgentBackend ────────────────────────────────────────────────────────
    def prompt_texts(self) -> dict[str, str]:
        # A fixed task and screen size, so only the wording and the profile change the result.
        mapper = CoordinateMapper(
            space=self.profile.coords, sent_width=1280, sent_height=800,
            screen_width=1280, screen_height=800, scroll_step=SCROLL_STEP_PX,
        )
        task_prompt = self._task_template.format(
            intent="{intent}", environment_rules=PromptContext.environment_rules(self.environment)
        ) + task_suffix(get_settings(), proof_steps_field=self.format.done_has_proof_steps) + plan_prompt_text(
            running_plan_on(), None
        )
        ctx = PromptContext(intent="{intent}", environment=self.environment, mapper=mapper, task_prompt=task_prompt)
        return {
            "task": task_prompt,
            "hints_heading": ADVISORY_HEADING,
            "system": self.format.system_prompt(ctx),
            "tools": tool_text(self.format.tools(ctx)),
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

        # A step cancelled while perceiving did not count, so the next one uses this folder again: add to what
        # that call spent (KAN-596).
        await bg_writer.flush()
        earlier_usage = saved_usage(usage_path)

        def record_call() -> ModelDebugArtifacts:
            """Save what the step's call spent, also when it failed."""
            latest = self.client.latest_usage() if hasattr(self.client, "latest_usage") else None
            usage = merge_usage(latest if isinstance(latest, ModelUsage) else None, earlier_usage)
            if usage is not None:
                bg_writer.enqueue(usage_path, usage.model_dump_json(indent=2))
            return ModelDebugArtifacts(
                prompt_artifact_path=str(prompt_path),
                raw_response_artifact_path=None,  # named only once saved (KAN-677)
                parsed_artifact_path=None,
                usage_artifact_path=str(usage_path),
                usage=usage,
            )

        run = self._runs.setdefault(state.run_id, _Run())
        self._settle_last_turn(run, state)
        image = prepare_image(Path(screenshot.artifact_path), self.profile.image)
        ctx = self._context(state, image, screenshot)
        saved_hints = snapshot_hints(self._hints, state.run_id)
        note, advice = await self._note(state.run_id)
        messages = self._messages(run, ctx, image, note, state.run_id)
        if extra := self.step_images_for(state.run_id, screenshot.artifact_path):
            # KAN-571: after the current screenshot, in this request only; the stored turns never hold them.
            messages[-1]["content"] += [{"type": "text", "text": LABEL}]
            messages[-1]["content"] += [{"type": "image_url", "image_url": {"url": i.data_url}} for i in extra]
        tools = self.format.tools(ctx)
        bg_writer.enqueue(prompt_path, saved_json({"messages": _without_images(messages), "tools": tools}, indent=2))

        try:
            response = await self.client.chat(messages, tools=tools)
        except BaseException as exc:  # a failed, stopped or cut-off call may still be billed (KAN-637, KAN-596)
            failed = record_call()
            if failed.usage is not None:
                self._last_debug = failed
            if isinstance(exc, ModelTransportError):
                restore_hints(self._hints, saved_hints)
                raise BackendCompatibilityError(str(exc)) from exc
            raise
        # Before the reply is parsed, so a reply that cannot be handled keeps its cost.
        self._last_debug = record_call().model_copy(update={"raw_response_artifact_path": str(raw_path)})
        bg_writer.enqueue(raw_path, saved_json(response, indent=2))
        message = response["choices"][0]["message"]
        parsed = self.format.parse(message, ctx)
        parsed.thought = whole_characters(parsed.thought)  # KAN-652
        if response["choices"][0].get("finish_reason") == "length":
            # KAN-509: nothing of a cut-off reply runs, and it is not counted as an invalid one.
            parsed = ParsedReply(thought=parsed.thought, cut_off=True)
            decision = build_policy_decision(cut_off_payload(state, parsed.thought.strip()))
        else:
            decision = self._decide(parsed, ctx)
        run.replies += 1
        if parsed.invalid:
            run.invalid_replies += 1
            logger.info("run %s: invalid reply from %s: %s", state.run_id[:8], self.profile.name, parsed.invalid)
        if not run.turns:
            run.first_advice = advice
        run.turns.append(Turn(image=image, assistant=message, parsed=parsed, note=note))
        # Only the last history_screens images are ever sent again; free the older ones.
        for old_turn in run.turns[: max(0, len(run.turns) - self.profile.history_screens)]:
            old_turn.image = None
        self._cached_decision = decision

        perception = ScreenPerception(
            summary=mask_then_cut(visible_words(parsed.thought), 2000) or f"{self.environment.title()} screen observed",
            page_hint=PageHint.UNKNOWN,
            visible_elements=[],
            capture_artifact_path=screenshot.artifact_path,
            confidence=0.5,
            elements_reported=False,
        )
        bg_writer.enqueue(
            parsed_path,
            saved_json(
                {
                    "profile": self.profile.name,
                    "parser": self.format.name,
                    "invalid": parsed.invalid is not None,
                    "invalid_reason": parsed.invalid,
                    "invalid_replies": run.invalid_replies,
                    "replies": run.replies,
                    "actions": [{"name": a.name, "args": a.args} for a in parsed.actions],
                    "terminal": None if parsed.terminal is None else {"name": parsed.terminal.name, "args": parsed.terminal.args},
                    "sent_image": [image.width, image.height],
                    "screen": [screenshot.width, screenshot.height],
                    "decision": decision.model_dump(mode="json"),
                }
            ),
        )
        self._last_debug = self._last_debug.model_copy(update={"parsed_artifact_path": str(parsed_path)})
        return perception

    async def choose_action(self, state: AgentState, perception: ScreenPerception) -> PolicyDecision:
        if self._cached_decision is None:
            frame = self._last_frames.get(state.run_id)
            if frame is None or not perception.capture_artifact_path:
                raise RuntimeError("No cached model decision available")
            await self.perceive(frame.model_copy(update={"artifact_path": perception.capture_artifact_path}), state)
        decision, self._cached_decision = self._cached_decision, None
        if decision is None:
            raise RuntimeError("No model decision was produced")
        return decision

    def latest_debug_artifacts(self) -> ModelDebugArtifacts | None:
        return self._last_debug

    def add_advisory_hints(self, hints: list[str], source: str = "", run_id: str = "") -> None:
        bucket = self._hints.setdefault(run_id, [])
        drop_replaced(bucket, source)
        bucket.extend((h, source) for h in hints if h)

    def clear_advisory_hints(self, run_id: str = "") -> None:
        self._hints.pop(run_id, None)

    def _reset_advisory_hints_for_test(self, hints: list[str]) -> None:
        self._hints = {"": [(h, "") for h in hints if h]}

    def note_not_executed(
        self, run_id: str, reason: str, ran: int = 0, *, part_ran: bool = False, untyped: bool = False
    ) -> None:
        run = self._runs.get(run_id)
        if run is not None and run.turns:
            run.not_executed_reason = cut_without_fragment(reason.strip(), 300) or "blocked by a gate"
            run.not_executed_ran = ran
            run.not_executed_part_ran = part_ran
            run.not_executed_untyped = untyped

    def refuse_last_call(self, run_id: str, reason: str) -> None:
        run = self._runs.get(run_id)
        if run is not None and run.turns:
            run.refused_reason = cut_without_fragment(reason.strip(), 300)

    def invalid_reply_counts(self, run_id: str) -> tuple[int, int]:
        """(invalid replies, all replies) so far in a run."""
        run = self._runs.get(run_id)
        return (run.invalid_replies, run.replies) if run else (0, 0)

    # ── internals ───────────────────────────────────────────────────────────
    def _context(self, state: AgentState, image: SentImage, screenshot: CaptureFrame) -> PromptContext:
        mapper = CoordinateMapper(
            space=self.profile.coords,
            sent_width=image.width,
            sent_height=image.height,
            screen_width=screenshot.width or image.source_width,
            screen_height=screenshot.height or image.source_height,
            scroll_step=SCROLL_STEP_PX,
        )
        task_prompt = self._task_template.format(
            intent=state.intent, environment_rules=PromptContext.environment_rules(self.environment)
        ) + task_suffix(get_settings(), proof_steps_field=self.format.done_has_proof_steps) + plan_prompt_text(
            running_plan_on(), state
        ) + earlier_task_note(state)
        return PromptContext(intent=state.intent, environment=self.environment, mapper=mapper, task_prompt=task_prompt)

    def _settle_last_turn(self, run: _Run, state: AgentState) -> None:
        """Record what happened to the last turn's actions, as the model will hear it."""
        if not run.turns or run.turns[-1].outcome is not None:
            return
        last = run.turns[-1]
        if last.parsed.cut_off:
            last.outcome = CUT_OFF_NOTE
            run.not_executed_reason, run.not_executed_ran, run.not_executed_part_ran = None, 0, False
        elif last.parsed.invalid:
            last.outcome = (
                f"Error: your reply could not be used ({last.parsed.invalid}), so nothing ran. "
                "Look at the screen and reply again in the required format."
            )
        elif last.parsed.question is not None:
            last.outcome = ASKED_MIXED if len(last.parsed.call_ids) > 1 else ASKED
            run.not_executed_reason, run.not_executed_ran, run.not_executed_part_ran = None, 0, False
        elif run.refused_reason:
            last.outcome = f"Not executed: {run.refused_reason}"
            run.refused_reason = None
        elif run.not_executed_reason:
            ran = calls_run(last.parsed.action_ends, run.not_executed_ran)
            if run.not_executed_part_ran:
                last.outcome = dialog_stop_text(ran, run.not_executed_reason, untyped=run.not_executed_untyped)
            elif ran:
                last.outcome = (
                    f"Partly executed: the first {ran} action(s) of your reply DID run, so do not "
                    f"repeat them; the run then paused for a human ({run.not_executed_reason}) and the rest did "
                    "not run. Check the screen and propose the next action again."
                )
            else:
                last.outcome = (
                    f"Not executed: the run paused for a human before this action ran ({run.not_executed_reason}). "
                    "Check the screen and propose the next action again."
                )
            run.not_executed_reason = None
            run.not_executed_ran = 0
            run.not_executed_part_ran = False
        elif len(state.action_history) > run.acknowledged_actions:
            executed = state.action_history[-1]
            ran = calls_run(last.parsed.action_ends, executed.batch_failed_index or 0)
            last.outcome = "OK" if executed.success else ran_first(
                ran, f"Error: {mark_focus_titles(executed.detail or '') or 'the action failed'}"
            )
        else:
            # A re-look before the action was recorded (a mid-step retry).
            last.outcome = "OK"
        run.acknowledged_actions = len(state.action_history)

    def _messages(
        self, run: _Run, ctx: PromptContext, image: SentImage, note: str, run_id: str
    ) -> list[dict[str, Any]]:
        keep_images_from = len(run.turns) - (self.profile.history_screens - 1)
        if self.format.system_as_user:
            # The format's prompt already carries the task.
            messages: list[dict[str, Any]] = [{"role": "user", "content": self.format.system_prompt(ctx)}]
        else:
            messages = [
                {"role": "system", "content": self.format.system_prompt(ctx)},
                {"role": "user", "content": ctx.task_prompt},
            ]
        carry = ""
        # KAN-395: replay only the latest turns; the summary of the older ones joins the first of them.
        first = condensed_turns(len(run.turns)) if get_settings().short_context else 0
        if first:
            earlier = [_earlier(turn) for turn in run.turns[:first]]
            summary = render_summary(earlier, self.person_notes_for(run_id), self.summary_cache_for(run_id))
            carry = _join(run.first_advice, summary)
        for index, turn in enumerate(run.turns[first:], first):
            messages.append(
                _user_message(turn.image if index >= keep_images_from else None, _join(carry, turn.note))
            )
            replayed, carry = self.format.replay(turn)
            messages.extend(replayed)
        messages.append(_user_message(image, _join(carry, note)))
        # KAN-652: a replayed reply or result with a broken character cannot be sent. Only this copy changes.
        return whole_strings(messages)

    async def _note(self, run_id: str) -> tuple[str, str]:
        """This turn's note, and what of it to keep if it is the first turn (no URL, which goes stale)."""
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

    def _decide(self, parsed: ParsedReply, ctx: PromptContext) -> PolicyDecision:
        thought = parsed.thought.strip()
        plan = parse_plan_block(thought) if running_plan_on() else None
        thought = visible_words(thought).strip()
        if parsed.question is not None:
            return build_policy_decision(
                {
                    "action": question_action(parsed.question),
                    "rationale": thought,
                    "confidence": 0.7,
                    "active_subgoal": "ask the person",
                }
            ).model_copy(update={"running_plan": plan})
        if parsed.invalid is None and parsed.terminal is not None:
            args = parsed.terminal.args or {}
            if parsed.terminal.name == "fail":
                reason = str(args.get("reason") or thought or "no reason given")
                return _stop(f"{GAVE_UP_PREFIX}{reason}", None).model_copy(update={"running_plan": plan})
            answer = str(args.get("answer") or "").strip() or None
            if answer and answer.startswith(GAVE_UP_PREFIX):
                # A format with a done action but no advertised fail (UI-TARS) gives up this way (KAN-396).
                return _stop(answer, None).model_copy(update={"running_plan": plan})
            decision = _stop(thought or answer or "", answer, clean_proof_steps(args.get("proof_steps")))
            return decision.model_copy(update={"running_plan": plan})
        if parsed.invalid is None:
            try:
                payload = to_payload(parsed.actions, ctx.mapper, parsed.action_ends)
            except InvalidAction as exc:
                parsed.invalid = str(exc)
            else:
                decision = build_policy_decision(
                    {
                        "action": payload,
                        "rationale": thought,
                        "confidence": 0.7,
                        "active_subgoal": _describe(parsed),
                    }
                )
                return decision.model_copy(update={"running_plan": plan})
        decision = build_policy_decision(
            {
                "action": {"action_type": "wait", "wait_ms": 500},
                "rationale": f"{INVALID_PREFIX}{parsed.invalid}",
                "confidence": 0.3,
                "active_subgoal": "reply in the required format",
                "words_only": safe_cut(thought, 2000) if parsed.no_action else None,
            }
        )
        return decision.model_copy(update={"running_plan": plan})


def _stop(
    rationale: str, answer: str | None, proof_steps: list[int] | None = None, *, limit: int = 2000
) -> PolicyDecision:
    # KAN-388: with the running plan on, the PLAN block is cut out BEFORE the text is shortened, so a long plan
    # cannot push the done words out; the plan travels on the decision for the loop to save.
    rationale = whole_characters(rationale)  # KAN-652
    answer = whole_characters(answer) if answer else answer
    plan = parse_plan_block(rationale) if running_plan_on() else None
    return PolicyDecision(
        action=AgentAction(action_type=ActionType.STOP, text=answer, proof_steps=proof_steps or None),
        rationale=safe_cut(visible_words(rationale), limit),
        running_plan=plan,
        confidence=0.7,
        active_subgoal="complete task",
    )


def _describe(parsed: ParsedReply) -> str:
    """Name the step by its actions and arguments, so two steps never share a subgoal."""
    parts = []
    for action in parsed.actions:
        args = " ".join(f"{k}={action.args[k]}" for k in sorted(action.args or {}))
        parts.append(f"{action.name} {args}".strip())
    return mask_then_cut("; ".join(parts), 500) or "model step"


def _earlier(turn: Turn) -> EarlierTurn:
    """A turn as the summary records it. Nothing of an invalid reply ran, so it lists only its outcome."""
    parsed = turn.parsed
    ran = [] if parsed.invalid else [*parsed.actions, *([parsed.terminal] if parsed.terminal else [])]
    return EarlierTurn(
        words=parsed.thought,
        actions=[describe_call(a.name, a.args, a.held) for a in ran],
        result=turn.outcome or "",
    )


def _join(*parts: str) -> str:
    return "\n".join(p for p in parts if p)


def _user_message(image: SentImage | None, text: str) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if image is not None:
        content.append({"type": "image_url", "image_url": {"url": image.data_url}})
    else:
        content.append({"type": "text", "text": "(earlier screenshot omitted)"})
    if text:
        content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


def _without_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def strip(value: Any) -> Any:
        if isinstance(value, dict):
            if value.get("type") == "image_url":
                return {"type": "image_url", "image_url": "<screenshot>"}
            if value.get("type") in {"input_image", "computer_screenshot"}:
                # Responses API shapes (OpenAI computer use): image_url is the data URL itself.
                return {**value, "image_url": "<screenshot>"}
            return {k: strip(v) for k, v in value.items()}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return strip(messages)





