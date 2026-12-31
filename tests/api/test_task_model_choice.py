"""KAN-625: a Gemini model picked for one task. A real AgentLoop, computer-use backend and HTTP client over a fake
transport: no server, no screen, no paid call."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from PIL import Image

from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.backends.desktop_computer_use import (
    DESKTOP_ENVIRONMENT,
    DesktopComputerUseBackend,
    launch_app_function,
)
from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
from operon.api import dependencies, frontdoor, scheduler, ws_stream
from operon.api.routes import frontdoor as routes
from operon.api.runtime import loops, tasks
from operon.api.server import app
from operon.clients.gemini import GeminiHttpClient
from operon.clients.gemini_computer_use import (
    GeminiComputerUseHttpClient,
    use_model,
)
from operon.core.contracts.perception import Environment
from operon.core.paths import prompts_dir
from operon.core.runtime import current_runtime, reset_runtime
from operon.executor.browser_adapter import BrowserExecutor
from operon.models import task_model
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, RunTaskRequest, StepRequest, StopReason
from operon.models.execution import ExecutedAction
from operon.models.state import AgentState
from operon.models.usage import estimate_usage_cost
from operon.store.background_writer import bg_writer
from operon.store.run_store import FileBackedRunStore
from operon.store.schedules import Schedule, ScheduleStore
from tests.fixtures.frontdoor import build_loop

DEFAULT = "gemini-3.5-flash-lite"
CARBON = "gemini-4-carbon"
FLASH = "gemini-3.8-flash"
UNOFFERED = "gemini-3-flash-preview"  # priced, but not offered
UTC = timezone.utc


class FakeGemini:
    """Answers every request with a click and records which model each went to."""

    def __init__(self) -> None:
        self.models: list[str] = []
        self.replies: list[str] = []  # "words": no action and no text; "400": refused
        self.gate: asyncio.Event | None = None  # when set, two requests must be in flight together

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.models.append(request.url.path.rsplit("/", 1)[-1].split(":")[0])
        if self.gate is not None:
            if len(self.models) % 2 == 0:
                self.gate.set()
            await asyncio.wait_for(self.gate.wait(), 5)
        reply = self.replies.pop(0) if self.replies else "click"
        if reply == "400":
            return httpx.Response(400, json={"error": {"message": "refused"}})
        x = 100 + 50 * len(self.models)
        part = (
            {"text": ""} if reply == "words"
            else {"functionCall": {"name": "click_at", "args": {"x": x, "y": x}}, "thoughtSignature": "sig"}
        )
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100},
        })


class Executor:
    viewport_size = (100, 100)

    async def execute(self, action):
        return ExecutedAction(action=action, success=True, detail="ok")


def _cost(model: str) -> float:
    return estimate_usage_cost(provider="gemini", model=model, input_tokens=1000, output_tokens=100)[2]


def _build(monkeypatch, root: Path, *, desktop: bool = False):
    fake = FakeGemini()
    transport = httpx.MockTransport(fake)
    if desktop:
        client = GeminiComputerUseHttpClient(
            model=DEFAULT, api_key="fake-test-key", max_retries=0, transport=transport,
            environment=DESKTOP_ENVIRONMENT, function_declarations=[launch_app_function()],
        )
        backend = DesktopComputerUseBackend(client=client, prompt_path=prompts_dir() / "desktop_computer_use_prompt.txt")
    else:
        client = GeminiComputerUseHttpClient(model=DEFAULT, api_key="fake-test-key", max_retries=0, transport=transport)
        backend = BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root))  # where the report looks for the usage files
    loop, _ = build_loop(monkeypatch, root, [])
    if desktop:
        loop.environment = Environment.DESKTOP
        loop.run_store = FileBackedRunStore(root, environment="desktop")
    else:
        loop.run_store = FileBackedRunStore(root, environment="browser")

    async def capture(record) -> CaptureFrame:
        path = loop._before_artifact_path(record.run_id, record.step_count + 1)
        Image.new("RGB", (100, 100), "white").save(path)
        return CaptureFrame(artifact_path=path, width=100, height=100)

    executor = Executor()
    loop.capture_service.capture = capture
    loop.perception_service = backend
    loop.policy_service = ThinPolicy(backend)
    loop.executor = executor
    loop.executor_adapter = BrowserExecutor(executor)
    loop.verifier_service = OwnDoneVerifier()
    loop.recovery_manager = ThinRecovery()
    monkeypatch.setattr(loops, "get_desktop_agent_loop" if desktop else "get_agent_loop", lambda: loop)
    if desktop:
        current_runtime().desktop_loop = loop
    else:
        current_runtime().browser_loop = loop  # the older browser routes build from the runtime
    return loop, fake


@pytest.fixture(autouse=True)
def _world(monkeypatch):
    for name in ("OPERON_BROWSER_MODEL", "OPERON_DESKTOP_MODEL", "OPERON_BROWSER_BACKEND",
                 "OPERON_DESKTOP_BACKEND", "OPERON_ENVIRONMENT", "OPERON_STUCK_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda *a: None)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def _post(path: str, body: dict) -> httpx.Response:
    async with _client() as client:
        return await client.post(path, json=body)


async def _start(**body) -> dict:
    response = await _post("/app/api/runs", {"intent": "Save the form", **body})
    assert response.status_code == 202, response.text
    return response.json()


async def _step(loop, run_id: str, steps: int = 1) -> None:
    for _ in range(steps):
        await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()


def _usage(loop, run_id: str, step: int = 1) -> dict:
    return json.loads((loop._run_dir(run_id) / f"step_{step}" / "computer_use_usage.json").read_text(encoding="utf-8"))


def _runs(loop) -> list[Path]:
    return [p for p in Path(loop.run_store.root_dir).iterdir() if (p / "state.json").is_file()]


# The choice on offer


def test_the_options_are_the_default_then_the_offered_models_at_todays_price() -> None:
    choice = task_model.options("browser")
    assert choice["default"] == DEFAULT
    assert [row["id"] for row in choice["options"]] == [
        DEFAULT, "gemini-3.6-flash", FLASH, CARBON,
        "claude-sonnet-5-6", "claude-opus-5-6", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2", "claude-haiku-5-5",
        "gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.3-astra", "gpt-6-luna",  # KAN-626
    ]
    assert [row["default"] for row in choice["options"]] == [True] + [False] * 13
    carbon = choice["options"][3]
    assert (carbon["name"], carbon["input_usd"], carbon["output_usd"]) == ("Gemini 4 Carbon", 4.0, 20.0)


@pytest.mark.parametrize(("day", "price"), [(date(2026, 12, 31), 0.75), (date(2027, 1, 1), 1.50)])
def test_a_dated_price_change_shows_from_its_day(monkeypatch, day, price) -> None:
    monkeypatch.setattr(task_model, "price_date", lambda: day)
    rows = {row["id"]: row for row in task_model.options("browser")["options"]}
    assert rows["gemini-3.6-flash"]["input_usd"] == price
    assert rows[FLASH]["input_usd"] == price


@pytest.mark.parametrize(("default", "price"), [(UNOFFERED, 0.50), ("gemini-9-unknown", None)])
def test_a_default_that_is_not_offered_is_still_listed_first_and_usable(monkeypatch, default, price) -> None:
    monkeypatch.setenv("OPERON_DESKTOP_MODEL", default)
    choice = task_model.options("desktop")
    first = choice["options"][0]
    assert (first["id"], first["name"], first["input_usd"], first["default"]) == (default, default, price, True)
    assert len(choice["options"]) == 15
    assert task_model.usable("desktop", default) and not task_model.usable("browser", default)


async def test_the_defaults_route_gives_the_choice_per_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_DESKTOP_BACKEND", "model")
    async with _client() as client:
        choice = (await client.get("/app/api/defaults")).json()["model_choice"]
    assert choice["desktop"] is None and choice["browser"] == task_model.options("browser")


# The model that is called


@pytest.mark.parametrize("desktop", [False, True])
async def test_every_call_of_a_task_goes_to_the_chosen_model(monkeypatch, tmp_path, desktop) -> None:
    loop, fake = _build(monkeypatch, tmp_path, desktop=desktop)
    status = await _start(model=CARBON, environment="desktop" if desktop else "browser")
    assert status["model"] == {"id": CARBON, "name": "Gemini 4 Carbon", "offered": True}
    await _step(loop, status["run_id"], 2)

    assert fake.models == [CARBON, CARBON]
    assert _usage(loop, status["run_id"])["model"] == CARBON
    assert _usage(loop, status["run_id"])["estimated_cost_usd"] == pytest.approx(_cost(CARBON))
    assert _cost(CARBON) > _cost(DEFAULT)
    report = await frontdoor.build_report(status["run_id"])
    assert report["model"]["id"] == CARBON and "model Gemini 4 Carbon" in frontdoor.format_report(report)
    assert report["cost_usd"] == pytest.approx(2 * _cost(CARBON), abs=1e-4)


async def test_with_nothing_chosen_the_default_is_used_and_saved(monkeypatch, tmp_path) -> None:
    loop, fake = _build(monkeypatch, tmp_path)
    status = await _start()
    await _step(loop, status["run_id"])
    assert fake.models == [DEFAULT] and status["model"]["id"] == DEFAULT
    assert (await loop.run_store.get_run(status["run_id"])).model == DEFAULT


async def test_the_zoom_call_and_the_retry_use_the_chosen_model(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_ZOOM", "always")
    loop, fake = _build(monkeypatch, tmp_path)
    fake.replies = ["words"]  # the retry answers with a click, which zoom then refines
    run_id = (await _start(model=CARBON))["run_id"]
    await _step(loop, run_id)
    assert fake.models == [CARBON] * 3
    assert _usage(loop, run_id)["model"] == CARBON
    assert _usage(loop, run_id)["estimated_cost_usd"] == pytest.approx(3 * _cost(CARBON))


async def test_the_chosen_models_turns_are_not_taken_for_the_stronger_models(monkeypatch, tmp_path) -> None:
    loop, fake = _build(monkeypatch, tmp_path)
    run_id = (await _start(model=CARBON))["run_id"]
    await _step(loop, run_id)
    assert loop.perception_service._conversations[run_id].strong_turns == []
    with use_model(FLASH):
        assert loop.perception_service.client.model == FLASH
    assert loop.perception_service.client.model == DEFAULT


async def test_the_stuck_model_still_wins_inside_a_chosen_model(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_STUCK_MODEL", FLASH)
    loop, fake = _build(monkeypatch, tmp_path)
    run_id = (await _start(model=CARBON))["run_id"]
    loop._scratch(run_id).stuck_reason = "failed_checks"
    await _step(loop, run_id, 2)
    assert fake.models == [FLASH, CARBON]
    assert len(loop.perception_service._conversations[run_id].strong_turns) == 1


async def test_two_runs_on_one_loop_never_mix_models(monkeypatch, tmp_path) -> None:
    loop, fake = _build(monkeypatch, tmp_path)
    first = (await _start(model=CARBON))["run_id"]
    second = (await _start(model=FLASH))["run_id"]
    await _step(loop, first)
    await _step(loop, second)
    assert fake.models == [CARBON, FLASH]

    await asyncio.gather(_step(loop, first), _step(loop, second))
    assert sorted(fake.models[2:]) == sorted([CARBON, FLASH])
    assert [_usage(loop, run_id, 2)["model"] for run_id in (first, second)] == [CARBON, FLASH]


async def test_two_calls_in_flight_on_one_client_keep_their_models(monkeypatch, tmp_path) -> None:
    """The loop's own lock serialises its steps; the backend and client must not rely on that."""
    loop, fake = _build(monkeypatch, tmp_path)
    fake.gate = asyncio.Event()  # neither request is answered until both are in flight

    async def look(run_id: str, model: str) -> str:
        state = AgentState(run_id=run_id, intent="Save the form", status=RunStatus.RUNNING, model=model)
        path = tmp_path / run_id / "before.png"
        path.parent.mkdir()
        Image.new("RGB", (100, 100), "white").save(path)
        backend = loop.perception_service
        await backend.perceive(CaptureFrame(artifact_path=str(path), width=100, height=100), state)
        return backend.latest_debug_artifacts().usage.model

    assert await asyncio.gather(look("one", CARBON), look("two", FLASH)) == [CARBON, FLASH]
    assert sorted(fake.models) == sorted([CARBON, FLASH])


async def test_the_dollar_limit_stops_at_the_chosen_models_price(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_MAX_TASK_USD", "0.005")
    assert _cost(CARBON) > 0.005 > 2 * _cost(DEFAULT)
    loop, fake = _build(monkeypatch, tmp_path)
    run_id = (await _start(model=CARBON))["run_id"]
    await _step(loop, run_id, 2)
    state = await loop.run_store.get_run(run_id)
    assert state.status is RunStatus.FAILED and state.stop_reason is StopReason.COST_LIMIT_REACHED
    assert fake.models == [CARBON]


async def test_the_checkers_keep_their_own_model() -> None:
    checker = GeminiHttpClient(model=DEFAULT)
    with use_model(CARBON):
        assert checker.model == DEFAULT


# Refusals


@pytest.mark.parametrize("model", ["gemini-9-unknown", "gemini-3.5-flash", UNOFFERED, "Gemini-4-Carbon", f" {CARBON}"])
@pytest.mark.parametrize("path", ["/app/api/runs", "/run-task", "/desktop/run-task"])
async def test_a_model_that_is_not_offered_starts_nothing(monkeypatch, tmp_path, model, path) -> None:
    loop, fake = _build(monkeypatch, tmp_path, desktop=path.startswith("/desktop"))

    async def not_now(*_args, **_kwargs):
        raise AssertionError("a browser or machine was started")

    for module in (dependencies, loops):
        for name in ("ensure_cdp_ready", "ensure_desktop_provider", "replace_dead_desktop"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, not_now)
    monkeypatch.setattr("operon.api.routes.browser.ensure_cdp_ready", not_now)
    monkeypatch.setattr("operon.api.routes.browser.test_safe_mode_enabled", lambda: False)
    monkeypatch.setattr(routes, "test_safe_mode_enabled", lambda: False)

    response = await _post(path, {"intent": "Save the form", "model": model})

    assert response.status_code == 400, response.text
    assert "does not offer the model" in response.json()["detail"]
    assert _runs(loop) == [] and fake.models == []


async def test_another_model_service_offers_no_choice_and_saves_none(monkeypatch, tmp_path) -> None:
    loop, _ = _build(monkeypatch, tmp_path)
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "model")
    response = await _post("/app/api/runs", {"intent": "Save the form", "model": DEFAULT})
    assert response.status_code == 400 and "another model service" in response.json()["detail"]
    assert _runs(loop) == []

    status = await _start()
    assert status["model"] is None
    await loop.run_store.set_status(status["run_id"], RunStatus.SUCCEEDED)
    assert (await _start(follow_up_of=status["run_id"]))["model"] is None


# Follow-ups and the phone


async def _ended(loop, **body) -> str:
    run_id = (await _start(**body))["run_id"]
    await loop.run_store.set_status(run_id, RunStatus.SUCCEEDED)
    return run_id


async def test_a_follow_up_uses_the_earlier_tasks_model_unless_it_names_one(monkeypatch, tmp_path) -> None:
    loop, _ = _build(monkeypatch, tmp_path)
    earlier = await _ended(loop, model=CARBON)
    assert (await _start(follow_up_of=earlier))["model"]["id"] == CARBON
    assert (await _start(follow_up_of=earlier, model=FLASH))["model"]["id"] == FLASH


async def test_a_follow_up_of_a_model_no_longer_offered_is_refused(monkeypatch, tmp_path) -> None:
    loop, _ = _build(monkeypatch, tmp_path)
    monkeypatch.setenv("OPERON_BROWSER_MODEL", UNOFFERED)
    earlier = await _ended(loop)
    monkeypatch.delenv("OPERON_BROWSER_MODEL")
    response = await _post("/app/api/runs", {"intent": "Again", "follow_up_of": earlier})
    assert response.status_code == 400 and "Choose another model" in response.json()["detail"]
    assert len(_runs(loop)) == 1


async def test_a_task_from_a_phone_uses_the_default(monkeypatch, tmp_path) -> None:
    loop, _ = _build(monkeypatch, tmp_path)
    earlier = await _ended(loop, model=CARBON)
    request = RunTaskRequest(intent="Again", from_phone=True, follow_up_of=earlier)
    response = await frontdoor.begin_run(request, "browser", auto_run=False)
    assert (await loop.run_store.get_run(response.run_id)).model == DEFAULT
    named = request.model_copy(update={"model": CARBON})
    with pytest.raises(frontdoor.FrontDoorError, match="default model"):
        await frontdoor.begin_run(named, "browser", auto_run=False)


# Schedules


NOW = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
DUE = datetime(2027, 1, 4, 8, 0, tzinfo=UTC)


async def _tick(store: ScheduleStore) -> Schedule:
    await scheduler.Scheduler(store, lambda: DUE + timedelta(seconds=5)).tick()
    return store.list()[0]


async def test_a_schedule_keeps_its_model_and_runs_on_it(monkeypatch, tmp_path) -> None:
    loop, _ = _build(monkeypatch, tmp_path)
    at = (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%dT%H:%M")
    added = await _post("/app/api/schedules", {"intent": "Save the form", "at": at, "model": CARBON})
    assert added.status_code == 201, added.text
    assert added.json()["model"] == CARBON and ScheduleStore().list()[0].model == CARBON

    refused = await _post("/app/api/schedules", {"intent": "Save", "at": at, "model": UNOFFERED})
    assert refused.status_code == 400 and "does not offer" in refused.json()["detail"]
    assert len(ScheduleStore().list()) == 1

    store = ScheduleStore(tmp_path / "due.json", tz=UTC)
    store.add(intent="Save the form", at="2027-01-04 08:00", now=NOW, model=CARBON)
    entry = await _tick(store)
    assert entry.last_status == "started"
    assert (await loop.run_store.get_run(entry.last_run_id)).model == CARBON


async def test_a_scheduled_model_no_longer_offered_fails_in_plain_words(monkeypatch, tmp_path) -> None:
    loop, _ = _build(monkeypatch, tmp_path)
    store = ScheduleStore(tmp_path / "due.json", tz=UTC)
    store.add(intent="Save the form", at="2027-01-04 08:00", now=NOW, model=UNOFFERED)
    entry = await _tick(store)
    assert entry.last_status == "failed" and "does not offer the model" in entry.last_error
    assert _runs(loop) == []


# A restart


async def _paused_run(monkeypatch, tmp_path, *, interrupted: bool = False, default: str | None = None, **body) -> str:
    """A run saved by an earlier process, waiting for the person."""
    if default:
        monkeypatch.setenv("OPERON_BROWSER_MODEL", default)
    loop, _ = _build(monkeypatch, tmp_path)
    run_id = (await _start(**body))["run_id"]
    state = await loop.run_store.get_run(run_id)
    if interrupted:
        state.stop_reason, state.interrupted_from = StopReason.INTERRUPTED, RunStatus.RUNNING
    state.pause_reason = "Waiting."
    state.status = RunStatus.WAITING_FOR_USER
    await loop.run_store.save_state(state)
    await bg_writer.flush()
    reset_runtime()
    return run_id


async def test_a_restarted_run_keeps_its_model_when_the_default_changed(monkeypatch, tmp_path) -> None:
    run_id = await _paused_run(monkeypatch, tmp_path)  # saved with the default of then
    monkeypatch.setenv("OPERON_BROWSER_MODEL", CARBON)
    loop, fake = _build(monkeypatch, tmp_path)
    response = await _post(f"/app/api/runs/{run_id}/approve", {})
    assert response.status_code == 200, response.text
    await _step(loop, run_id)
    assert fake.models == [DEFAULT]


@pytest.mark.parametrize(("path", "interrupted"), [
    ("/app/api/runs/{}/approve", False),
    ("/app/api/runs/{}/decline", False),
    ("/app/api/runs/{}/resume-interrupted", True),
    ("/run/{}/resume-interrupted", True),
    ("/resume", False),
])
async def test_a_restarted_run_whose_model_is_gone_is_refused_and_can_be_stopped(
    monkeypatch, tmp_path, path, interrupted
) -> None:
    run_id = await _paused_run(monkeypatch, tmp_path, interrupted=interrupted, default=UNOFFERED)
    monkeypatch.delenv("OPERON_BROWSER_MODEL")
    loop, fake = _build(monkeypatch, tmp_path)
    before = (loop._run_dir(run_id) / "state.json").read_text(encoding="utf-8")

    response = await _post(path.format(run_id), {"run_id": run_id} if path == "/resume" else {})

    assert response.status_code == 409, response.text
    assert "no longer offers here. Start it again with another model." in response.json()["detail"]
    await bg_writer.flush()
    assert (loop._run_dir(run_id) / "state.json").read_text(encoding="utf-8") == before and fake.models == []
    stopped = await _post(f"/app/api/runs/{run_id}/stop", {})
    assert stopped.status_code == 200 and stopped.json()["status"] == "cancelled"
    assert stopped.json()["model"]["offered"] is False


async def test_a_websocket_resume_of_a_run_whose_model_is_gone_says_why_and_runs_no_step(monkeypatch, tmp_path) -> None:
    run_id = await _paused_run(monkeypatch, tmp_path, default=UNOFFERED)
    monkeypatch.delenv("OPERON_BROWSER_MODEL")
    loop, fake = _build(monkeypatch, tmp_path)
    events: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", events.append)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", run_id)
    monkeypatch.setattr(current_runtime().stream, "active_loop", None)
    before = (loop._run_dir(run_id) / "state.json").read_text(encoding="utf-8")

    await ws_stream._handle_control({"type": "resume", "run_id": run_id})

    with pytest.raises(task_model.ModelNotOfferedError) as refused:  # the words REST answers with
        task_model.check_saved_model("browser", UNOFFERED)
    assert events == [{"type": "control_ack", "action": "resume", "run_id": run_id, "error": str(refused.value)}]
    await bg_writer.flush()
    assert (loop._run_dir(run_id) / "state.json").read_text(encoding="utf-8") == before and fake.models == []


async def test_stepping_a_saved_browser_run_whose_model_is_gone_answers_409(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_BROWSER_MODEL", UNOFFERED)
    loop, _ = _build(monkeypatch, tmp_path)
    run_id = (await _start())["run_id"]  # saved while running: no checkpoint turned it into a paused one
    await bg_writer.flush()
    reset_runtime()
    monkeypatch.delenv("OPERON_BROWSER_MODEL")
    loop, fake = _build(monkeypatch, tmp_path)
    response = await _post("/step", {"run_id": run_id})
    assert response.status_code == 409, response.text
    assert "no longer offers" in response.json()["detail"] and fake.models == []
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.PENDING


@pytest.mark.parametrize("path", ["/app/api/runs/{}/approve", "/desktop/resume", "/desktop/step"])
async def test_no_machine_starts_for_a_saved_desktop_run_whose_model_is_gone(monkeypatch, tmp_path, path) -> None:
    store = FileBackedRunStore(tmp_path, environment="desktop")
    record = store.create_run("Open Notepad", model=UNOFFERED)
    await store.set_status(record.run_id, RunStatus.WAITING_FOR_USER if path != "/desktop/step" else RunStatus.RUNNING)
    await bg_writer.flush()
    monkeypatch.setattr(loops, "FileBackedRunStore", lambda environment=None: FileBackedRunStore(tmp_path, environment=environment))
    monkeypatch.setattr(frontdoor, "stored_environment", lambda run_id: "desktop")

    async def not_now():
        raise AssertionError("a machine was started")

    monkeypatch.setattr(loops, "ensure_desktop_provider", not_now)
    body = {} if path.startswith("/app") else {"run_id": record.run_id}
    response = await _post(path.format(record.run_id), body)
    assert response.status_code == 409, response.text
    assert "no longer offers" in response.json()["detail"]


def test_state_and_schedule_files_saved_before_still_load(tmp_path) -> None:
    assert AgentState.model_validate_json('{"run_id": "r", "intent": "i", "status": "pending"}').model is None
    path = tmp_path / "schedules.json"
    row = {"id": "0" * 32, "intent": "i", "at": "2027-01-04T08:00", "next_at": None}
    path.write_text(json.dumps({"schedules": [row]}), encoding="utf-8")
    assert ScheduleStore(path).list()[0].model is None


def test_an_environment_without_a_run_room_choice_has_no_options(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "model")
    assert task_model.options("browser") is None
    assert task_model.view("browser", CARBON) == {"id": CARBON, "name": "Gemini 4 Carbon", "offered": False}
