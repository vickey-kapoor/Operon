"""Schemas for policy decisions and agent actions."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from operon.core.held_keys import held_key_duplicate
from operon.models.common import StrictModel
from operon.models.plan import RunningPlan
from operon.models.selector import TargetSelectionContext


class ExpectedChange(StrEnum):
    """What visual change the policy expects after the action executes.

    Used by the video-verifier gate: video verification only fires when
    the action was expected to produce visible change (content/navigation/dialog)
    but no pixel change was detected. Actions with expectation=none or focus
    are correct with low pixel delta — video-verifying them wastes Gemini calls.

    none       — hover, scroll-into-view, no-op confirmations; low delta is correct
    focus      — click into input, checkbox tick, radio select; low delta is correct
    content    — click that should swap visible content (search submit, tab switch)
    navigation — click that should change page or URL
    dialog     — click that should open or close a modal/overlay
    """

    NONE = "none"
    FOCUS = "focus"
    CONTENT = "content"
    NAVIGATION = "navigation"
    DIALOG = "dialog"


class ActionType(StrEnum):
    """Supported actions for browser and desktop automation."""

    BATCH = "batch"
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    TRIPLE_CLICK = "triple_click"
    RIGHT_CLICK = "right_click"
    TYPE = "type"
    SELECT = "select"
    PRESS_KEY = "press_key"
    NAVIGATE = "navigate"
    WAIT = "wait"
    WAIT_FOR_USER = "wait_for_user"
    STOP = "stop"
    LAUNCH_APP = "launch_app"
    HOTKEY = "hotkey"
    DRAG = "drag"
    SCROLL = "scroll"
    HOVER = "hover"
    READ_CLIPBOARD = "read_clipboard"
    WRITE_CLIPBOARD = "write_clipboard"
    SCREENSHOT_REGION = "screenshot_region"
    UPLOAD_FILE = "upload_file"
    UPLOAD_FILE_NATIVE = "upload_file_native"
    READ_TEXT = "read_text"
    # A call to one of Operon's tools (RFC 0002): ``tool`` names it, ``tool_args`` holds
    # its arguments, ``text`` a short summary the gates judge, ``url`` an http_get's URL.
    TOOL = "tool"


# Actions that can run with keys held down (``AgentAction.modifiers``).
_MODIFIER_ACTIONS = frozenset({
    ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK, ActionType.RIGHT_CLICK,
    ActionType.SCROLL, ActionType.DRAG, ActionType.HOVER,
})


class AgentAction(StrictModel):
    """A single execution-focused action selected by policy."""

    action_type: ActionType
    selector: str | None = Field(default=None, min_length=1)
    target_element_id: str | None = Field(default=None, min_length=1)
    text: str | None = Field(default=None, min_length=1)
    key: str | None = Field(default=None, min_length=1)
    url: str | None = Field(default=None, min_length=1)
    clear_before_typing: bool | None = None
    press_enter: bool | None = None
    wait_ms: int | None = Field(default=None, ge=1, le=30000)
    x: int | None = Field(default=None, ge=0)
    y: int | None = Field(default=None, ge=0)
    x_end: int | None = Field(default=None, ge=0)
    y_end: int | None = Field(default=None, ge=0)
    scroll_amount: int | None = Field(default=None)
    # SCROLL only: True scrolls sideways (positive = right), else vertically
    # (positive = up).
    horizontal: bool | None = None
    # Clicks (CLICK, DOUBLE_CLICK, TRIPLE_CLICK, RIGHT_CLICK), SCROLL, DRAG and HOVER (HOVER is
    # accepted only so executors can refuse it loudly): keys held down
    # during the action, in press order (e.g. ["Shift"] for a shift-click, KAN-292). Only shift,
    # ctrl, alt and the OS key; executors fail the action for any other key, and for keys on a
    # HOVER (released before the screen is read), never click plainly.
    modifiers: list[str] | None = None
    actions: list["AgentAction"] | None = None
    tool: str | None = Field(default=None, min_length=1)
    tool_args: dict[str, Any] | None = None
    # KAN-633: the model's ready-made answers to its own question. Left out of dumps when there are none, so every
    # other action is saved and compared as before.
    choices: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    target_context: TargetSelectionContext | None = None
    # STOP only (KAN-364, OPERON_DONE_PROOF): the steps the model says show its done, as data. The backend
    # cleans them (ints above 0, at most 50); the done-proof check reads them before parsing the prose.
    proof_steps: list[int] | None = Field(default=None, max_length=50)
    # Internal servo flag: skip variance check for known blank-but-valid input regions
    # (e.g. Notepad text area). Set by the loop after target element type lookup.
    is_input_zone: bool = False

    @model_validator(mode="after")
    def validate_payload(self) -> "AgentAction":
        """Ensure action payloads contain only the fields valid for the action type."""
        _new_fields = (self.x_end, self.y_end, self.scroll_amount)
        _typing_flags = (self.clear_before_typing, self.press_enter)
        if self.proof_steps is not None and self.action_type is not ActionType.STOP:
            raise ValueError("proof_steps is only valid on stop")
        if self.horizontal is not None and self.action_type is not ActionType.SCROLL:
            raise ValueError("horizontal is only valid on scroll")
        if self.modifiers is not None:
            if self.action_type not in _MODIFIER_ACTIONS:
                raise ValueError("modifiers are only valid on click, double_click, triple_click, right_click, scroll, drag and hover")
            if not self.modifiers or any(not key.strip() for key in self.modifiers):
                raise ValueError("modifiers must name one or more keys (use None for none)")
            if (twice := held_key_duplicate(self.modifiers)) is not None:
                # ["shift", "Shift_L"] is one key twice: it would be pressed twice and released once.
                raise ValueError(f"modifiers name the same key twice: {twice!r}")
        # KAN-575: the model's own question is the one wait that names a tool.
        asks = self.action_type is ActionType.WAIT_FOR_USER and self.tool == "ask_user" and self.tool_args is None
        if not asks and self.choices is not None:
            raise ValueError("choices are only valid on the ask_user wait")
        if self.action_type is ActionType.TOOL:
            if self.tool is None:
                raise ValueError("tool requires the tool's name")
            if any(
                value is not None
                for value in (
                    self.selector, self.target_element_id, self.key, self.wait_ms, self.x, self.y,
                    self.actions, self.target_context, *_new_fields, *_typing_flags,
                )
            ):
                raise ValueError("tool cannot include fields other than tool, tool_args, text and url")
            return self
        if not asks and (self.tool is not None or self.tool_args is not None):
            raise ValueError("tool and tool_args are only valid on a tool action")

        if self.action_type is ActionType.BATCH:
            if not self.actions:
                raise ValueError("batch requires one or more actions")
            if any(
                value is not None
                for value in (
                    self.selector,
                    self.target_element_id,
                    self.text,
                    self.key,
                    self.url,
                    self.wait_ms,
                    self.x,
                    self.y,
                    self.target_context,
                    *_new_fields,
                    *_typing_flags,
                )
            ):
                raise ValueError("batch cannot include non-batch action payload fields")
            return self

        if self.actions is not None:
            raise ValueError("actions is only valid for batch")

        if self.action_type is ActionType.CLICK:
            if self.selector is None and (self.x is None or self.y is None) and self.target_element_id is None:
                raise ValueError("click requires selector, coordinates, or target_element_id")
            if any(v is not None for v in _typing_flags):
                raise ValueError("click cannot include typing flags")
            if self.text is not None or self.key is not None or self.url is not None or self.wait_ms is not None:
                raise ValueError("click cannot include text, key, url, or wait_ms")
            if any(v is not None for v in _new_fields):
                raise ValueError("click cannot include x_end, y_end, or scroll_amount")

        elif self.action_type in (ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK, ActionType.RIGHT_CLICK):
            label = self.action_type.value
            if self.selector is None and (self.x is None or self.y is None) and self.target_element_id is None:
                raise ValueError(f"{label} requires selector, coordinates, or target_element_id")
            if any(v is not None for v in _typing_flags):
                raise ValueError(f"{label} cannot include typing flags")
            if self.text is not None or self.key is not None or self.url is not None or self.wait_ms is not None:
                raise ValueError(f"{label} cannot include text, key, url, or wait_ms")
            if any(v is not None for v in _new_fields):
                raise ValueError(f"{label} cannot include x_end, y_end, or scroll_amount")

        elif self.action_type is ActionType.TYPE:
            if self.text is None:
                raise ValueError("type requires text")
            # Targetless TYPE is allowed: executor types into the currently focused element.
            if self.key is not None or self.url is not None or self.wait_ms is not None:
                raise ValueError("type cannot include key, url, or wait_ms")
            if any(v is not None for v in _new_fields):
                raise ValueError("type cannot include x_end, y_end, or scroll_amount")

        elif self.action_type is ActionType.SELECT:
            if self.text is None:
                raise ValueError("select requires text")
            if self.selector is None and self.target_element_id is None and (self.x is None or self.y is None):
                raise ValueError("select requires selector, coordinates, or target_element_id")
            if any(v is not None for v in _typing_flags):
                raise ValueError("select cannot include typing flags")
            if self.key is not None or self.url is not None or self.wait_ms is not None:
                raise ValueError("select cannot include key, url, or wait_ms")
            if any(v is not None for v in _new_fields):
                raise ValueError("select cannot include x_end, y_end, or scroll_amount")

        elif self.action_type is ActionType.PRESS_KEY:
            if self.key is None:
                raise ValueError("press_key requires key")
            if any(v is not None for v in _typing_flags):
                raise ValueError("press_key cannot include typing flags")
            if self.selector is not None or self.text is not None or self.url is not None or self.wait_ms is not None:
                raise ValueError("press_key cannot include selector, text, url, or wait_ms")
            if any(v is not None for v in _new_fields):
                raise ValueError("press_key cannot include x_end, y_end, or scroll_amount")

        elif self.action_type is ActionType.NAVIGATE:
            if self.url is None:
                raise ValueError("navigate requires url")
            if any(v is not None for v in _typing_flags):
                raise ValueError("navigate cannot include typing flags")
            if self.selector is not None or self.text is not None or self.key is not None or self.wait_ms is not None:
                raise ValueError("navigate cannot include selector, text, key, or wait_ms")
            if any(v is not None for v in _new_fields):
                raise ValueError("navigate cannot include x_end, y_end, or scroll_amount")

        elif self.action_type is ActionType.WAIT:
            if self.wait_ms is None:
                raise ValueError("wait requires wait_ms")
            if any(v is not None for v in _typing_flags):
                raise ValueError("wait cannot include typing flags")
            if self.selector is not None or self.text is not None or self.key is not None or self.url is not None:
                raise ValueError("wait cannot include selector, text, key, or url")
            if any(v is not None for v in _new_fields):
                raise ValueError("wait cannot include x_end, y_end, or scroll_amount")

        elif self.action_type is ActionType.WAIT_FOR_USER:
            if self.text is None:
                raise ValueError("wait_for_user requires text (reason for user)")
            if any(v is not None for v in _typing_flags):
                raise ValueError("wait_for_user cannot include typing flags")
            if any(
                value is not None
                for value in (self.selector, self.target_element_id, self.key, self.url, self.wait_ms, self.x, self.y, self.target_context, *_new_fields)
            ):
                raise ValueError("wait_for_user cannot include action payload fields other than text")

        elif self.action_type is ActionType.STOP:
            # text is permitted on STOP as the answer payload for information-
            # retrieval tasks (e.g. intent "find the year X was released" -> stop
            # with text="1991"). The downstream WebArena runner reads this field
            # to feed the string_match evaluator. All other payload fields stay
            # forbidden so STOP remains a control-flow signal, not a generic
            # action carrier.
            if any(
                value is not None
                for value in (
                    self.selector, self.target_element_id, self.key,
                    self.url, self.wait_ms, self.x, self.y, self.target_context,
                    *_new_fields, *_typing_flags,
                )
            ):
                raise ValueError("stop cannot include action payload fields other than text")

        elif self.action_type is ActionType.LAUNCH_APP:
            if self.text is None:
                raise ValueError("launch_app requires text (application name)")
            if any(v is not None for v in _typing_flags):
                raise ValueError("launch_app cannot include typing flags")
            if any(
                value is not None
                for value in (self.selector, self.target_element_id, self.key, self.url, self.wait_ms, self.x, self.y, *_new_fields)
            ):
                raise ValueError("launch_app cannot include selector, target, key, url, wait_ms, coordinates, or desktop fields")

        elif self.action_type is ActionType.HOTKEY:
            if self.key is None:
                raise ValueError("hotkey requires key (e.g. 'win+r', 'ctrl+c')")
            if any(v is not None for v in _typing_flags):
                raise ValueError("hotkey cannot include typing flags")
            if any(
                value is not None
                for value in (self.selector, self.target_element_id, self.text, self.url, self.wait_ms, *_new_fields)
            ):
                raise ValueError("hotkey cannot include selector, target, text, url, wait_ms, or desktop fields")

        elif self.action_type is ActionType.DRAG:
            if self.x is None or self.y is None or self.x_end is None or self.y_end is None:
                raise ValueError("drag requires x, y, x_end, y_end")
            if any(v is not None for v in _typing_flags):
                raise ValueError("drag cannot include typing flags")
            if any(
                value is not None
                for value in (self.selector, self.text, self.key, self.url, self.wait_ms, self.scroll_amount)
            ):
                raise ValueError("drag cannot include selector, text, key, url, wait_ms, or scroll_amount")

        elif self.action_type is ActionType.SCROLL:
            if self.scroll_amount is None:
                raise ValueError("scroll requires scroll_amount")
            if self.scroll_amount == 0:
                raise ValueError("scroll_amount must not be zero")
            if self.x is None or self.y is None:
                raise ValueError("scroll requires x, y coordinates")
            if any(v is not None for v in _typing_flags):
                raise ValueError("scroll cannot include typing flags")
            if any(
                value is not None
                for value in (self.selector, self.target_element_id, self.text, self.key, self.url, self.wait_ms, self.x_end, self.y_end)
            ):
                raise ValueError("scroll cannot include selector, target, text, key, url, wait_ms, x_end, or y_end")

        elif self.action_type is ActionType.HOVER:
            if self.x is None or self.y is None:
                raise ValueError("hover requires x, y coordinates")
            if any(v is not None for v in _typing_flags):
                raise ValueError("hover cannot include typing flags")
            if any(
                value is not None
                for value in (self.selector, self.text, self.key, self.url, self.wait_ms, *_new_fields)
            ):
                raise ValueError("hover cannot include selector, text, key, url, wait_ms, or desktop fields")

        elif self.action_type is ActionType.READ_CLIPBOARD:
            if any(
                value is not None
                for value in (
                    self.selector, self.target_element_id, self.text, self.key,
                    self.url, self.wait_ms, self.x, self.y, self.target_context,
                    *_new_fields, *_typing_flags,
                )
            ):
                raise ValueError("read_clipboard cannot include any action payload fields")

        elif self.action_type is ActionType.WRITE_CLIPBOARD:
            if self.text is None:
                raise ValueError("write_clipboard requires text")
            if any(v is not None for v in _typing_flags):
                raise ValueError("write_clipboard cannot include typing flags")
            if any(
                value is not None
                for value in (
                    self.selector, self.target_element_id, self.key, self.url,
                    self.wait_ms, self.x, self.y, self.target_context, *_new_fields,
                )
            ):
                raise ValueError("write_clipboard cannot include fields other than text")

        elif self.action_type is ActionType.UPLOAD_FILE:
            if self.text is None:
                raise ValueError("upload_file requires text (the absolute file path to upload)")
            if any(v is not None for v in _typing_flags):
                raise ValueError("upload_file cannot include typing flags")
            if any(
                value is not None
                for value in (self.key, self.url, self.wait_ms, *_new_fields)
            ):
                raise ValueError("upload_file cannot include key, url, or wait_ms fields")

        elif self.action_type is ActionType.UPLOAD_FILE_NATIVE:
            if self.selector is None and self.target_element_id is None and (self.x is None or self.y is None):
                raise ValueError("upload_file_native requires selector, target_element_id, or coordinates to identify the upload control")
            if any(v is not None for v in _typing_flags):
                raise ValueError("upload_file_native cannot include typing flags")
            if any(
                value is not None
                for value in (self.key, self.url, self.wait_ms, *_new_fields)
            ):
                raise ValueError("upload_file_native cannot include key, url, wait_ms, or drag fields")

        elif self.action_type is ActionType.SCREENSHOT_REGION:
            if self.x is None or self.y is None or self.x_end is None or self.y_end is None:
                raise ValueError("screenshot_region requires x, y, x_end, y_end")
            if any(v is not None for v in _typing_flags):
                raise ValueError("screenshot_region cannot include typing flags")
            if any(
                value is not None
                for value in (self.selector, self.target_element_id, self.text, self.key, self.url, self.wait_ms, self.scroll_amount)
            ):
                raise ValueError("screenshot_region cannot include selector, target, text, key, url, wait_ms, or scroll_amount")

        return self


class PolicyDecision(StrictModel):
    """The next action decision chosen from current perception plus agent state."""

    action: AgentAction
    # Empty when the model gave no reason (KAN-346, KAN-359): no backend invents a reason for it. A
    # backend may still write a system label when it runs an action the person confirmed
    # (openai_native: "Running the action the human confirmed."). Older runs saved stand-ins,
    # which `LEGACY_RATIONALES` in `operon.api.legacy_rationale` hides.
    rationale: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    active_subgoal: str = Field(min_length=1)
    # What visual change the planner expects after this action executes.
    # Defaults to "none" so old disk records deserialize without error.
    # build_policy_decision sets NONE when the model gave none; a model-adapter
    # stop leaves it unset.
    expected_change: ExpectedChange = ExpectedChange.NONE
    # Leftover from the full harness. Nothing sets it, and the loop does not label a
    # decision from it. Kept so a decision saved before KAN-194 still loads.
    rule_name: str | None = None
    # Set only by a backend when the model's reply had no action at all: what it said
    # ("" when it wrote nothing). The loop counts these replies in a row (KAN-204).
    words_only: str | None = None
    # KAN-509: the reply was cut off before it finished, so nothing of it runs.
    cut_off: bool = False
    # KAN-551: what the model said for each action of the turn (Gemini's per-call ``intent``), in the order the
    # actions run; "" where it said nothing. For a TYPE it is only what was said for the click merged into it,
    # never the type's own words. Only the gates read it; it is never saved in a decision.
    call_intents: tuple[str, ...] = Field(default=(), exclude=True)
    # KAN-388, OPERON_RUNNING_PLAN: set only by a backend that cut the model's PLAN block out of the rationale
    # before shortening it. The loop saves it as the run's plan and clears it; it is never written to a log.
    running_plan: RunningPlan | None = Field(default=None, exclude=True)


AgentAction.model_rebuild()
