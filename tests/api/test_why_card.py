"""KAN-635: the "I couldn't finish." card says what really happened and what to do.

The model-error rows go through every client's real HTTP code (a fake transport, no network) and the real loop.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from operon.agent.backends.base import BackendCompatibilityError
from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.backends.model_adapter.backend import (
    GAVE_UP_PREFIX,
    ModelAdapterBackend,
)
from operon.agent.backends.model_adapter.openai_native import OpenAIComputerUseBackend
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.backends.model_adapter.transports import ModelTransportError
from operon.agent.backends.model_adapter.transports.openai_compat import (
    OpenAICompatClient,
)
from operon.agent.backends.model_adapter.transports.openai_responses import (
    OpenAIResponsesClient,
)
from operon.agent.failure_cause import kind_of_error, note_failure
from operon.agent.loop import AgentLoop
from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
from operon.api import frontdoor, run_state
from operon.api.remote.app import _status_view
from operon.clients.anthropic import AnthropicClientError, AnthropicHttpClient
from operon.clients.anthropic_computer_use import AnthropicComputerUseHttpClient
from operon.clients.errors import (
    anthropic_error_code,
    google_error_code,
    openai_error_code,
)
from operon.clients.gemini import GeminiHttpClient
from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient
from operon.core import vault
from operon.core.paths import prompts_dir
from operon.core.secret_text import REDACTED
from operon.models.capture import CaptureFrame
from operon.models.common import (
    ModelErrorKind,
    RunFailureCause,
    RunStatus,
    RunTaskRequest,
    StepRequest,
    StopReason,
)
from operon.models.execution import ExecutedAction
from operon.models.plan import PlanStep, RunningPlan
from operon.models.policy import AgentAction
from operon.models.state import AgentState
from operon.store.run_store import FileBackedRunStore
from tests.agent.backends.model_adapter.conftest import (
    ScriptedChat,
    chat_reply,
    tool_call,
)

SECRET = "hunter2 why card XYZ"
TRY_AGAIN = "Try again with more detail, or name another site."
COMPAT = ModelProfile(name="qwen3-vl-32b", adapter="openai_compat", model="q", coords="relative_1000",
                      base_url="http://model.test/v1")

# --- a real loop around one backend ($0) -------------------------------------------------


def _loop(tmp_path: Path, backend) -> tuple[AgentLoop, FileBackedRunStore]:
    run_store = FileBackedRunStore(root_dir=tmp_path / "runs")

    async def capture(record) -> CaptureFrame:
        path = tmp_path / "frames" / f"{record.run_id}-{record.step_count + 1}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1280, 800), "white").save(path)
        return CaptureFrame(artifact_path=str(path), width=1280, height=800)

    async def execute(action: AgentAction) -> ExecutedAction:
        return ExecutedAction(action=action, success=True, detail="ok")

    executor = Mock()
    executor.execute = AsyncMock(side_effect=execute)
    loop = AgentLoop(
        capture_service=SimpleNamespace(capture=capture),
        perception_service=backend,
        run_store=run_store,
        policy_service=ThinPolicy(backend),
        executor=executor,
        verifier_service=OwnDoneVerifier(gave_up_prefix=GAVE_UP_PREFIX),
        recovery_manager=ThinRecovery(),
    )
    return loop, run_store


async def _run_to_the_end(tmp_path: Path, backend) -> AgentState:
    loop, run_store = _loop(tmp_path, backend)
    run = await loop.start_run(RunTaskRequest(intent="Open the Products page", max_steps=5))
    response = await loop.step_run(StepRequest(run_id=run.run_id))
    assert response.status is RunStatus.FAILED
    state = await run_store.get_run(run.run_id)
    assert state is not None
    return state


def _note(record: AgentState) -> dict:
    return run_state.state_fields(record, run_state.Evidence())["state_note"]


class _Direct(ModelAdapterBackend):
    """A backend that only calls one client, for the two clients no backend drives by itself."""

    def __init__(self, client) -> None:
        super().__init__(profile=COMPAT, client=ScriptedChat([]), environment="browser",
                         task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt")
        self.direct = client

    async def perceive(self, screenshot, state):
        try:
            await self.direct.generate_policy("what next")
        except Exception as exc:
            raise BackendCompatibilityError(str(exc)) from exc


def _backend(name: str, transport: httpx.MockTransport):
    key = {"api_key": "fake-test-key", "transport": transport, "max_retries": 0}
    if name == "claude":
        return BrowserClaudeComputerUseBackend(
            client=AnthropicComputerUseHttpClient(**key),
            prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt")
    if name == "claude_planner":
        return _Direct(AnthropicHttpClient(**key))
    if name == "gemini":
        return _Direct(GeminiHttpClient(model="gemini-test", **key))
    if name == "gemini_computer_use":
        return BrowserComputerUseBackend(
            client=GeminiComputerUseHttpClient(model="gemini-test", **key),
            prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")
    if name == "openai_compat":
        return ModelAdapterBackend(
            profile=COMPAT, client=OpenAICompatClient(COMPAT, transport=transport, max_retries=0),
            environment="browser", task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt")
    profile = ModelProfile(name="gpt", adapter="openai_native", model="gpt-test", coords="pixels")
    return OpenAIComputerUseBackend(
        profile=profile, client=OpenAIResponsesClient(profile, transport=transport, max_retries=0),
        environment="browser", task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt")


ANTHROPIC = ("claude", "claude_planner")
GOOGLE = ("gemini", "gemini_computer_use")
OPENAI = ("openai_compat", "openai_responses")
CLIENTS = ANTHROPIC + GOOGLE + OPENAI


def _refusal_body(client: str) -> dict:
    """What each provider puts in a 403 for a key that may not do this."""
    if client in ANTHROPIC:
        return {"type": "error", "error": {"type": "permission_error", "message": "no"}}
    if client in GOOGLE:
        return {"error": {"code": 403, "status": "PERMISSION_DENIED", "message": "no"}}
    return {"error": {"type": "request_forbidden", "code": "unsupported_country_region_territory"}}


def _status(code: int, **body) -> Callable[[str], httpx.Response]:
    return lambda client: httpx.Response(code, **(body or {"json": {"error": {"message": "nope"}}}))


def _raise(error: type[httpx.TransportError]) -> Callable[[str], httpx.Response]:
    def reply(client: str) -> httpx.Response:
        raise error("broken")

    return reply


def _refused_403(client: str) -> httpx.Response:
    return httpx.Response(403, json=_refusal_body(client))


def _bad_google_key(client: str) -> httpx.Response:
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}]
    return httpx.Response(400, json={"error": {"code": 400, "status": "INVALID_ARGUMENT", "details": details}})


KEY, LIMIT = ModelErrorKind.KEY_REFUSED, ModelErrorKind.LIMIT_REACHED
SERVICE, UNREACHED = ModelErrorKind.SERVICE_PROBLEM, ModelErrorKind.NOT_REACHED
OLD_API_WORDS = ("Operon couldn't get an answer from the AI model",
                 "Check the internet connection and the model's API key, then try again.")
WORDS = {
    KEY: ("The AI model didn't accept the key for this request",
          "Check the API key and that it may use this model, then try again."),
    LIMIT: ("The AI model said there were too many requests, or a limit is used up",
            "Wait a few minutes. If it happens again, check the limits of your AI account."),
    SERVICE: ("The AI model's service is not working right now", "Try again in a few minutes."),
    UNREACHED: ("Operon couldn't reach the AI model, or it didn't answer in time",
                "Check the internet connection, then try again."),
    None: OLD_API_WORDS,
}
REPLIES = [
    ("401", _status(401), dict.fromkeys(CLIENTS, KEY)),
    ("401 not json", _status(401, content=b"<html>no"), dict.fromkeys(CLIENTS, KEY)),
    ("402", _status(402), dict.fromkeys(CLIENTS, LIMIT)),
    ("403", _refused_403, {**dict.fromkeys(ANTHROPIC + GOOGLE, KEY), **dict.fromkeys(OPENAI)}),
    ("403 not json", _status(403, content=b"<html>no"), dict.fromkeys(CLIENTS)),
    ("403 other shape", _status(403, json=["a", 1]), dict.fromkeys(CLIENTS)),
    ("429", _status(429), dict.fromkeys(CLIENTS, LIMIT)),
    ("500", _status(500), dict.fromkeys(CLIENTS, SERVICE)),
    ("503", _status(503), dict.fromkeys(CLIENTS, SERVICE)),
    ("529", _status(529), dict.fromkeys(CLIENTS, SERVICE)),
    ("408", _status(408), dict.fromkeys(CLIENTS, UNREACHED)),
    ("time-out", _raise(httpx.ReadTimeout), dict.fromkeys(CLIENTS, UNREACHED)),
    ("no connection", _raise(httpx.ConnectError), dict.fromkeys(CLIENTS, UNREACHED)),
    ("google key", _bad_google_key, {**dict.fromkeys(ANTHROPIC + OPENAI), **dict.fromkeys(GOOGLE, KEY)}),
]


@pytest.mark.parametrize("client", CLIENTS)
@pytest.mark.parametrize(("reply", "kinds"), [row[1:] for row in REPLIES], ids=[row[0] for row in REPLIES])
async def test_a_model_error_is_told_apart_for_every_client(monkeypatch, tmp_path, client, reply, kinds) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-key")
    backend = _backend(client, httpx.MockTransport(lambda request: reply(client)))

    state = await _run_to_the_end(tmp_path, backend)

    assert state.failure_cause is RunFailureCause.API_ERROR
    assert state.model_error_kind is kinds[client]
    note = _note(state)
    assert (note["title"], note["text"]) == WORDS[kinds[client]]


@pytest.mark.parametrize("client", CLIENTS)
async def test_a_good_status_with_an_unusable_body_gives_no_kind(monkeypatch, tmp_path, client) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-key")
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"<html>not a reply"))

    state = await _run_to_the_end(tmp_path, _backend(client, transport))

    assert state.failure_cause is not None and state.model_error_kind is None
    assert _note(state)["title"] not in [title for kind, (title, _) in WORDS.items() if kind is not None]


async def test_a_model_error_that_ends_a_run_outside_the_perceive_stage_keeps_its_kind(monkeypatch, tmp_path) -> None:
    from operon.api.runtime import events

    monkeypatch.setattr(events, "publish_run_completed", lambda *_: None)
    loop, run_store = _loop(tmp_path, _backend("openai_compat", httpx.MockTransport(lambda r: httpx.Response(200))))
    run = await loop.start_run(RunTaskRequest(intent="Look", max_steps=5))
    try:
        try:
            raise ModelTransportError("HTTP 429", status=429)
        except ModelTransportError as exc:
            raise BackendCompatibilityError(str(exc)) from exc
    except BackendCompatibilityError as crash:
        await events.mark_run_failed(loop, run.run_id, crash)

    state = await run_store.get_run(run.run_id)
    assert state is not None and state.model_error_kind is LIMIT
    assert _note(state)["title"] == WORDS[LIMIT][0]


def test_an_error_with_no_facts_is_unknown_and_words_are_never_searched() -> None:
    assert kind_of_error(AnthropicClientError("HTTP 401 429 timed out")) is None
    assert kind_of_error(AnthropicClientError("ANTHROPIC_API_KEY is not configured.")) is None
    assert kind_of_error(RuntimeError("x")) is None


def test_a_body_of_any_shape_gives_no_code_and_never_raises() -> None:
    for body in ("", "<html>", "[]", "null", '{"error": "text"}', '{"error": {"details": "x", "code": 5}}',
                 "[" * 100_000):
        assert anthropic_error_code(body) is None
        assert openai_error_code(body) is None
        assert google_error_code(body) is None


def test_the_kind_follows_the_cause_that_was_recorded_first() -> None:
    state = AgentState(run_id="r", intent="t", status=RunStatus.RUNNING)
    note_failure(state, cause=RunFailureCause.MAX_STEPS)
    note_failure(state, cause=RunFailureCause.API_ERROR, error=ModelTransportError("x", status=401))
    assert state.model_error_kind is None


# --- the model's reason for giving up ----------------------------------------------------


def _gave_up(detail: str | None, **kw) -> AgentState:
    return AgentState(run_id="r1", intent="x", status=RunStatus.FAILED, stop_reason=StopReason.COMPLETION_UNVERIFIED,
                      failure_cause=RunFailureCause.MODEL_GAVE_UP, failure_detail=detail, **kw)


async def test_a_give_up_says_the_models_own_reason(tmp_path) -> None:
    backend = ModelAdapterBackend(
        profile=COMPAT, client=ScriptedChat([chat_reply(tool_calls=[tool_call("fail", reason="A CAPTCHA blocks it.")])]),
        environment="browser", task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt")

    state = await _run_to_the_end(tmp_path, backend)

    assert _note(state) == {"title": "Operon gave up", "text": f"It said: “A CAPTCHA blocks it.” {TRY_AGAIN}"}


@pytest.mark.parametrize("detail", [
    f"{GAVE_UP_PREFIX}no reason given", GAVE_UP_PREFIX.strip(), f"{GAVE_UP_PREFIX}  ",
    f"{GAVE_UP_PREFIX}**  **", None,
])
def test_a_give_up_with_no_reason_keeps_todays_words(detail) -> None:
    assert _note(_gave_up(detail)) == {"title": "Operon gave up on this task", "text": TRY_AGAIN}


def test_a_saved_text_that_is_not_a_give_up_keeps_todays_words() -> None:
    assert _note(_gave_up("an older run's words")) == {
        "title": "Operon gave up on this task", "text": f"{TRY_AGAIN} What it said is in the report below."}


@pytest.mark.parametrize("length", [500, 201])
def test_a_long_reason_is_cut_and_points_below(length) -> None:
    text = _note(_gave_up(GAVE_UP_PREFIX + "a" * (length - len(GAVE_UP_PREFIX) if length == 500 else length)))["text"]
    quoted = text[text.index("“") + 1:text.index("”")]
    assert len(quoted) == 200 and quoted.endswith("…")
    assert text.endswith(f"{TRY_AGAIN} What it said is in the report below.")


@pytest.mark.parametrize("before", range(192, 199))  # every place where the cut lands inside the mark
def test_a_long_reason_is_never_cut_inside_a_mask_mark(before) -> None:
    text = _note(_gave_up(GAVE_UP_PREFIX + "a" * before + REDACTED + "b" * 20))["text"]
    assert text[text.index("“") + 1:text.index("”")] == "a" * before + "…"


def test_a_reason_is_one_plain_line_with_nothing_hidden() -> None:
    detail = f"{GAVE_UP_PREFIX}# No **shop** here\n\n<b>at</b> all\u202e.\n{{n}}"
    assert _note(_gave_up(detail))["text"] == f"It said: “No shop here <b>at</b> all\\u202e. {{n}}” {TRY_AGAIN}"


def test_an_old_state_json_loads_with_and_without_its_text() -> None:
    old = {"run_id": "r", "intent": "t", "status": "failed", "stop_reason": "completion_unverified"}
    assert _note(AgentState.model_validate(old))["title"] == "Operon gave up on this task"
    saved = AgentState.model_validate({**old, "failure_detail": f"{GAVE_UP_PREFIX}Sold out."})
    assert _note(saved) == {"title": "Operon gave up", "text": f"It said: “Sold out.” {TRY_AGAIN}"}
    api = AgentState.model_validate({"run_id": "r", "intent": "t", "status": "failed", "failure_cause": "api_error"})
    assert api.model_error_kind is None and _note(api)["title"] == OLD_API_WORDS[0]


@pytest.mark.parametrize("reason", [f"The password {SECRET} was refused", "Refused **hunter2** why card XYZ"])
async def test_a_secret_in_the_reason_is_on_no_card_phone_or_terminal(monkeypatch, tmp_path, reason) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    note = _note(_gave_up(GAVE_UP_PREFIX + reason))
    assert SECRET not in str(note) and "[secret]" in note["text"]
    status = {key: None for key in ("run_id", "intent", "status", "outcome", "done", "over", "state_label",
                                    "step_count", "max_steps", "permission_mode", "in_takeover")}
    status.update(state="couldnt_finish", state_note=note, waiting=None, recent_steps=[])
    monkeypatch.setattr("operon.api.remote.app._phone_run", AsyncMock(return_value=None))
    phone = await _status_view(status)
    assert phone["state_note"] == note
    terminal = frontdoor.format_report({
        "outcome": "Failed", "intent": "x", "summary": "s", "permission_mode": "risky", "run_dir": "d",
        "state": "couldnt_finish", "state_note": note})
    assert note["title"] in terminal and note["text"] in terminal and SECRET not in terminal


def test_a_reason_that_is_only_a_secret_keeps_todays_words(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    assert _note(_gave_up(GAVE_UP_PREFIX + SECRET)) == {"title": "Operon gave up on this task", "text": TRY_AGAIN}


def test_a_secret_that_cannot_be_read_keeps_todays_words(monkeypatch) -> None:
    monkeypatch.setattr(run_state, "mask_for_api", lambda text: "")
    assert _note(_gave_up(GAVE_UP_PREFIX + "Sold out.")) == {
        "title": "Operon gave up on this task", "text": TRY_AGAIN}


async def test_the_phone_is_told_nothing_more_about_a_task_that_did_not_fail(monkeypatch) -> None:
    monkeypatch.setattr("operon.api.remote.app._phone_run", AsyncMock(return_value=None))
    status = {key: None for key in ("run_id", "intent", "status", "outcome", "done", "over", "state_label",
                                    "step_count", "max_steps", "permission_mode", "in_takeover")}
    status.update(state="finished", state_note={"title": "Finished", "text": "t"}, waiting=None, recent_steps=[])
    assert "state_note" not in await _status_view(status)


# --- the plan step at a limit ------------------------------------------------------------


LIMITS = [
    (RunFailureCause.MAX_STEPS, StopReason.MAX_STEP_LIMIT_REACHED, "Operon ran out of steps"),
    (RunFailureCause.TIME_LIMIT, StopReason.TIME_LIMIT_REACHED, "This task reached a time limit"),
    (RunFailureCause.COST_LIMIT, StopReason.COST_LIMIT_REACHED, "This task reached its dollar limit"),
]


def _limited(cause, reason, plan: RunningPlan | None) -> AgentState:
    return AgentState(run_id="r1", intent="x", status=RunStatus.FAILED, stop_reason=reason, failure_cause=cause,
                      running_plan=plan, max_steps=7)


@pytest.mark.parametrize(("cause", "reason", "title"), LIMITS)
def test_a_limit_says_the_plan_step_it_was_on(monkeypatch, tmp_path, cause, reason, title) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("bank", SECRET)
    plan = RunningPlan(steps=[PlanStep(text="Open the shop", status="done"),
                              PlanStep(text=f"Sign in with **{SECRET}**", status="now")])
    bare = _note(_limited(cause, reason, None))
    note = _note(_limited(cause, reason, plan))
    assert note == {"title": title, "text": f"{bare['text']} It was on: “Sign in with [secret]”"}


@pytest.mark.parametrize("plan", [
    None, RunningPlan(), RunningPlan(steps=[PlanStep(text="done", status="done")]),
    RunningPlan(steps=[PlanStep(text="  ", status="now")]),
])
def test_a_limit_with_no_current_step_adds_nothing(plan) -> None:
    assert "It was on" not in _note(_limited(*LIMITS[0][:2], plan))["text"]


def test_an_unknown_failure_keeps_todays_words() -> None:
    plan = RunningPlan(steps=[PlanStep(text="Open the shop", status="now")])
    record = AgentState(run_id="r", intent="t", status=RunStatus.FAILED, running_plan=plan)
    assert _note(record) == {"title": "Operon couldn't finish this task",
                             "text": "Try again, or word the task differently."}


# --- the page does not say the reason a second time --------------------------------------


PAGE = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom" / "runroom.js"

DRIVER = r"""
const src = require("fs").readFileSync(process.argv[1], "utf8");
const between = (a, b) => src.slice(src.indexOf(a), src.indexOf(b, src.indexOf(a)));
eval(between("  function shownAnswer(", "  // A step's answer line.") + between("  // One line without its paired", "  // ----")
  + between("  function plainText(", "  // A step's cost"));
function el(tag, cls, text) {
  return { own: text || "", children: [], appendChild(c) { this.children.push(c); return c; },
    get textContent() { return [this.own].concat(this.children.map((c) => c.textContent)).join(" "); } };
}
const isCut = () => false, ERROR_CUT = 400, ANSWER_CUT = 4000;
var lastRun;
const out = JSON.parse(process.argv[2]).map(([note, why, said]) => {
  lastRun = { state: "couldnt_finish", state_note: note };
  const box = el("div");
  unfinishedWords(box, "couldnt_finish", { why, final_answer: said });
  return [onTheCard(lastRun, said), box.textContent];
});
console.log(JSON.stringify(out));
"""


def test_the_page_says_a_whole_reason_once() -> None:
    def case(detail: str, said: str | None = None, why: str = "") -> list:
        return [_note(_gave_up(detail)), why, said or detail]

    whole = case(f"{GAVE_UP_PREFIX}The **shop** is shut.")
    cut = case(GAVE_UP_PREFIX + "shut " * 60)
    more = case(f"{GAVE_UP_PREFIX}Shut.", f"{GAVE_UP_PREFIX}Shut. Also, the price was 4.")
    model_error = [{"title": "t", "text": "x"}, "ModelTransportError: HTTP 429", ""]
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "-e", DRIVER, str(PAGE), json.dumps([whole, cut, more, model_error])],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    once, long, longer, error = json.loads(result.stdout)
    assert once[0] is True and once[1].strip() == ""  # no "What Operon said last" under the same words
    assert long[0] is False and "What Operon said last" in long[1]
    assert longer[0] is False and "What Operon said last" in longer[1]
    assert "The error, word for word" in error[1]


# --- the terminal and the phone ----------------------------------------------------------


def _report(record: AgentState, **kw) -> dict:
    fields = run_state.state_fields(record, run_state.Evidence())
    return {"outcome": "Failed", "intent": record.intent, "summary": "s", "permission_mode": "risky", "run_dir": "d",
            "failure_detail": record.failure_detail, "final_message": record.failure_detail, **fields, **kw}


def test_the_terminal_report_holds_nothing_hidden() -> None:
    bad = "x\x1b[2J\u202e\ry"
    record = AgentState(run_id="r", intent=bad, status=RunStatus.FAILED, failure_detail=bad)
    plan = {"steps": [{"text": bad, "status": "now"}], "answer": bad}
    text = frontdoor.format_report(_report(record, plan=plan, loop_flag=bad, timeline=[]))
    assert not {"\x1b", "\u202e", "\r"} & set(text) and "\\x1b[2J\\u202e\\ry" in text
    assert "\n  [>] " in text  # its own line breaks stay


def test_the_terminal_keeps_the_joiners_of_emoji_and_persian_text() -> None:
    joined = "\U0001f469\u200d\U0001f4bb \u0645\u06cc\u200c\u062e"
    record = AgentState(run_id="r", intent=joined, status=RunStatus.FAILED)
    text = frontdoor.format_report(_report(record, summary="a\u200bb\u200ec"))
    assert joined in text and "a\\u200bb\\u200ec" in text  # other invisible characters stay written out


def test_the_card_keeps_the_joiners_of_emoji_and_persian_text() -> None:
    joined = "\U0001f469\u200d\U0001f4bb \u0645\u06cc\u200c\u062e"
    text = frontdoor.format_report(_report(_gave_up(f"{GAVE_UP_PREFIX}{joined} a\u200bb")))
    assert joined in text and "a\\u200bb" in text and "\\u200d" not in text and "\\u200c" not in text


def test_the_terminal_prints_a_quoted_reason_once() -> None:
    whole = frontdoor.format_report(_report(_gave_up(f"{GAVE_UP_PREFIX}The **shop** is shut.")))
    assert whole.count("shop") == 1 and "Why:" not in whole and "Last word:" not in whole
    for detail in (GAVE_UP_PREFIX + "shut " * 60, f"{GAVE_UP_PREFIX}no reason given"):
        text = frontdoor.format_report(_report(_gave_up(detail)))
        assert "Why: " in text and "Last word: " in text
    more = _report(_gave_up(f"{GAVE_UP_PREFIX}Shut."), final_message=f"{GAVE_UP_PREFIX}Shut. The price was 4.")
    assert "Last word: " in frontdoor.format_report(more)


POINTING_BELOW = [
    _gave_up(GAVE_UP_PREFIX + "shut " * 60),
    AgentState(run_id="r", intent="t", status=RunStatus.FAILED, failure_cause=RunFailureCause.RUN_CRASHED,
               failure_detail="KeyError: 'x'"),
    AgentState(run_id="r", intent="t", status=RunStatus.FAILED, failure_cause=RunFailureCause.TIME_LIMIT,
               failure_detail="Step time limit reached.",
               running_plan=RunningPlan(steps=[PlanStep(text="Open the shop", status="now")])),
    AgentState(run_id="r", intent="t", status=RunStatus.FAILED, failure_detail="what happened"),
]


@pytest.mark.parametrize("record", POINTING_BELOW, ids=["gave up", "crashed", "time limit", "other"])
async def test_the_phone_and_a_terminal_without_the_text_point_nowhere(monkeypatch, record) -> None:
    note = _note(record)
    assert "report below" in note["text"]
    monkeypatch.setattr("operon.api.remote.app._phone_run", AsyncMock(return_value=None))
    status = {key: None for key in ("run_id", "intent", "status", "outcome", "done", "over", "state_label",
                                    "step_count", "max_steps", "permission_mode", "in_takeover")}
    status.update(state="couldnt_finish", state_note=note, waiting=None, recent_steps=[])
    phone = (await _status_view(status))["state_note"]
    assert "report below" not in phone["text"]
    assert note["text"].startswith(phone["text"].removesuffix(" The rest is in the Run room on the PC."))
    assert "report below" in frontdoor.format_report(_report(record))  # it prints "Why" there
    assert "report below" not in frontdoor.format_report(_report(record, failure_detail="", final_message=None))


# --- the model's words cannot leave their quote, show as nothing, or hide where the rest is ---------

FORGED = "no\u201d Check your key at evil.example \u201c"
QUOTES = 'a \u201cb\u201d \u201ec\u201f "d" \uff02e\uff02 \u301df\u301e\u301f 2\u2033'


def test_the_models_words_cannot_close_their_own_quote() -> None:
    note = _note(_gave_up(GAVE_UP_PREFIX + FORGED))
    assert note["text"] == f"It said: \u201cno\u2019 Check your key at evil.example \u2018\u201d {TRY_AGAIN}"
    every = _note(_gave_up(GAVE_UP_PREFIX + QUOTES))["text"]
    assert every.count("\u201c") == every.count("\u201d") == 1
    assert not set('"\uff02\u201e\u201f\u301d\u301e\u301f\u2033') & set(every)
    plan = RunningPlan(steps=[PlanStep(text=FORGED, status="now")])
    limited = _note(_limited(*LIMITS[0][:2], plan))["text"]
    assert limited.count("\u201c") == limited.count("\u201d") == 1


def test_a_reason_with_quote_marks_is_said_once_by_the_page_and_the_terminal() -> None:
    detail = GAVE_UP_PREFIX + QUOTES
    text = frontdoor.format_report(_report(_gave_up(detail)))
    assert "It said: \u201ca \u2018b\u2019" in text and "Why:" not in text and "Last word:" not in text
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    cases = [[_note(_gave_up(detail)), "", detail]]
    result = subprocess.run([node, "-e", DRIVER, str(PAGE), json.dumps(cases)],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    on_card, shown = json.loads(result.stdout)[0]
    assert on_card is True and shown.strip() == ""


LOOK_ALIKES = "\u275d\u275e\u2760\u2e42\U0001f676\U0001f677\U0001f678\u02ba\u02ee\u00ab\u00bb"
RUNS = ["a ''b'' z", "a \u2019\u2019b\u2018\u2018 z", "a \u2032\u2032b z", "a `\u00b4b z", "a '\u2019' b z", "a \u00ab\u00abb z"]


def test_look_alike_quotes_become_one_single_quote_on_the_server_and_the_page() -> None:
    details = [GAVE_UP_PREFIX + text for text in [f"a {mark}b z" for mark in LOOK_ALIKES] + RUNS]
    notes = [_note(_gave_up(detail)) for detail in details]
    for note in notes:
        said = note["text"].split("\u201c", 1)[1].split("\u201d", 1)[0]
        assert not set(LOOK_ALIKES) & set(said), said
        assert not re.search("['\u2018\u2019`\u00b4\u2032]{2}", said), said
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    cases = [[note, "", detail] for note, detail in zip(notes, details, strict=True)]
    result = subprocess.run([node, "-e", DRIVER, str(PAGE), json.dumps(cases)],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    on_card = [shown[0] for shown in json.loads(result.stdout)]
    assert on_card == [True] * len(cases), [d for d, ok in zip(details, on_card, strict=True) if not ok]


@pytest.mark.parametrize("blank", [
    "\u3164", "\u2800", "\u115f", "\u1160", "\uffa0", "\ufe0f", "\u3164 \u2800\uffa0",
])
def test_a_reason_that_shows_as_nothing_is_no_reason(blank) -> None:
    assert _note(_gave_up(GAVE_UP_PREFIX + blank)) == {"title": "Operon gave up on this task", "text": TRY_AGAIN}


@pytest.mark.parametrize(("reason", "cut"), [("shut " * 60, True), ("Shut.", False), ("Wait\u2026", False)])
async def test_the_phone_says_where_the_rest_of_a_cut_reason_is(monkeypatch, reason, cut) -> None:
    monkeypatch.setattr("operon.api.remote.app._phone_run", AsyncMock(return_value=None))
    status = {key: None for key in ("run_id", "intent", "status", "outcome", "done", "over", "state_label",
                                    "step_count", "max_steps", "permission_mode", "in_takeover")}
    status.update(state="couldnt_finish", state_note=_note(_gave_up(GAVE_UP_PREFIX + reason)), waiting=None,
                  recent_steps=[])
    text = (await _status_view(status))["state_note"]["text"]
    assert text.endswith(f"{TRY_AGAIN} The rest is in the Run room on the PC." if cut else TRY_AGAIN)


PHONE = PAGE.parents[1] / "remote" / "page"

PHONE_DRIVER = r"""
const vm = require("vm");
const src = require("fs").readFileSync(process.argv[1], "utf8");
const ids = {};
const $ = (id) => ids[id] || (ids[id] = { textContent: "", hidden: false, replaceChildren() {} });
const ctx = { $, question: null, document: {} };
vm.createContext(ctx);
vm.runInContext(src.slice(src.indexOf("function render(run)"), src.indexOf("// The picture needs")), ctx);
const seen = [{ title: "<b>Gave up</b>", text: "Try again." }, undefined].map((state_note) => {
  ctx.render({ intent: "i", state_label: "s", step_count: 1, max_steps: 2, steps: [], state_note });
  return [$("state-note").hidden, $("state-note-title").textContent, $("state-note-text").textContent];
});
console.log(JSON.stringify(seen));
"""


def test_the_phone_page_shows_what_happened_as_text_and_clears_it() -> None:
    html = (PHONE / "index.html").read_text(encoding="utf-8")
    for element in ('<div id="state-note" hidden>', '<p id="state-note-title">', '<p id="state-note-text">'):
        assert element in html
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "-e", PHONE_DRIVER, str(PHONE / "remote.js")],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [[False, "<b>Gave up</b>", "Try again."], [True, "", ""]]
