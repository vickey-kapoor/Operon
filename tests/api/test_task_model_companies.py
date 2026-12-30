"""KAN-626: a Claude or GPT model picked for one task. The production services and router inside a real
AgentLoop, the real clients over a fake transport: no server, no screen, no paid call."""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from operon.agent.backends.base import AgentBackend
from operon.agent.backends.routed import RoutedBackend
from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
from operon.agent.policy.trust_gate import TrustGate
from operon.agent.prompt_version import prompt_fingerprint
from operon.api import frontdoor, scheduler, ws_stream
from operon.api.runtime import loops, services, tasks
from operon.api.server import app
from operon.core.contracts.perception import Environment
from operon.core.runtime import current_runtime, reset_runtime
from operon.executor.browser_adapter import BrowserExecutor
from operon.models import task_model
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, RunTaskRequest, StepRequest, StopReason
from operon.models.execution import ExecutedAction
from operon.models.usage import estimate_usage_cost
from operon.store.background_writer import bg_writer
from operon.store.run_store import FileBackedRunStore
from operon.store.schedules import ScheduleStore
from tests.fixtures.frontdoor import build_loop

GEMINI = "gemini-3.5-flash-lite"
CLAUDE = "claude-sonnet-5-5"
GPT = "gpt-6.1-sol"
_VARIABLES = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
# Each company its own made-up value, so a test can tell which one was sent; SENTINEL is looked for in what is shown.
KEYS = {company: (variable, f"fake-{company}-SENTINEL-key") for company, variable in _VARIABLES.items()}
MODELS = {"gemini": GEMINI, "anthropic": CLAUDE, "openai": GPT}
COMPANY = {"gemini": "Google", "anthropic": "Anthropic", "openai": "OpenAI"}
UTC = timezone.utc


class FakeProviders:
    """One transport for the three companies: a click each time, unless ``replies`` says otherwise."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict, httpx.Headers]] = []
        self.replies: list = []  # an int is an HTTP status, "timeout", or a (kind, value) pair

    @property
    def models(self) -> list[str]:
        return [body["model"] for _, body, _ in self.requests]

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        host = request.url.host
        if "anthropic" in host:
            company = "anthropic"
        elif "openai" in host:
            company = "openai"
        else:
            company = "gemini"
            body["model"] = request.url.path.rsplit("/", 1)[-1].split(":")[0]
        self.requests.append((company, body, request.headers))
        reply = self.replies.pop(0) if self.replies else "click"
        number = len(self.requests)
        if reply == "timeout":
            raise httpx.ReadTimeout("no answer", request=request)
        if isinstance(reply, int):
            code = {401: "authentication_error", 403: "permission_error", 404: "not_found_error"}.get(reply, "api_error")
            return httpx.Response(reply, json={"error": {"type": code, "code": code, "message": "refused"}})
        kind, value = reply if isinstance(reply, tuple) else (reply, None)
        x = 10 + 3 * number
        if company == "anthropic":
            name, args = ("type", {"text": value}) if kind == "type" else ("left_click", {"coordinate": [x, x]})
            return httpx.Response(200, json={
                "id": f"msg_{number}", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "tool_use", "id": f"t{number}", "name": name, "toolset_name": "computer",
                             "input": args}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 1000, "output_tokens": 100},
            })
        if company == "openai":
            action = {"type": "type", "text": value} if kind == "type" else {
                "type": "click", "x": x, "y": x, "button": "left"}
            checks = [{"id": "sc1", "code": "sensitive", "message": "Check this."}] if kind == "safety" else []
            return httpx.Response(200, json={
                "id": f"resp_{number}", "model": body["model"], "status": "completed",
                "output": [{"type": "computer_call", "call_id": f"c{number}", "actions": [action],
                            "pending_safety_checks": checks}],
                "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
            })
        call = ({"name": "type_text_at", "args": {"x": x, "y": x, "text": value}} if kind == "type"
                else {"name": "click_at", "args": {"x": x, "y": x}})
        return httpx.Response(200, json={
            "candidates": [{"content": {"role": "model", "parts": [{"functionCall": call, "thoughtSignature": "s"}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100},
        })


def _cost(company: str) -> float:
    model = MODELS[company]
    if company == "openai":
        return (1000 * 2.0 + 100 * 10.0) / 1_000_000
    provider = "anthropic" if company == "anthropic" else "gemini"
    return estimate_usage_cost(provider=provider, model=model, input_tokens=1000, output_tokens=100)[2]


class Executor:
    viewport_size = (100, 100)

    def __init__(self) -> None:
        self.executed: list = []

    async def execute(self, action):
        self.executed.append(action)
        return ExecutedAction(action=action, success=True, detail="ok")


@pytest.fixture
def fake(monkeypatch) -> FakeProviders:
    for name in ("OPERON_BROWSER_MODEL", "OPERON_DESKTOP_MODEL", "OPERON_BROWSER_BACKEND", "OPERON_DESKTOP_BACKEND",
                 "OPERON_ENVIRONMENT", "OPERON_STUCK_MODEL", "OPERON_MODEL_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in KEYS.values():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda *a: None)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    providers = FakeProviders()
    transport = httpx.MockTransport(providers)
    for name in ("AnthropicComputerUseHttpClient", "GeminiComputerUseHttpClient", "OpenAIResponsesClient"):
        real = getattr(services, name)
        monkeypatch.setattr(services, name, functools.partial(real, transport=transport, max_retries=0))
    return providers


def _build(monkeypatch, root: Path, environment: str = "browser"):
    """A loop wired as production wires it (``build_*_services`` with the store's ``model_of``)."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root))
    loop, _ = build_loop(monkeypatch, root, [])
    loop.run_store = FileBackedRunStore(root, environment=environment)
    if environment == "desktop":
        loop.environment = Environment.DESKTOP
        built = services.build_desktop_services(model_of=loop.run_store.model_of)
    else:
        built = services.build_browser_services(None, model_of=loop.run_store.model_of)

    async def capture(record) -> CaptureFrame:
        path = loop._before_artifact_path(record.run_id, record.step_count + 1)
        Image.new("RGB", (100, 100), "white").save(path)
        return CaptureFrame(artifact_path=path, width=100, height=100)

    executor = Executor()
    loop.capture_service.capture = capture
    loop.perception_service = built.perception_service
    loop.policy_service = ThinPolicy(built.policy_delegate)
    loop.executor = executor
    loop.executor_adapter = BrowserExecutor(executor)
    loop.verifier_service = OwnDoneVerifier()
    loop.recovery_manager = ThinRecovery()
    monkeypatch.setattr(loops, "get_desktop_agent_loop" if environment == "desktop" else "get_agent_loop",
                        lambda: loop)
    setattr(current_runtime(), f"{environment}_loop", loop)
    return loop


def _http() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def _post(path: str, body: dict) -> httpx.Response:
    async with _http() as client:
        return await client.post(path, json=body)


async def _start(**body) -> dict:
    response = await _post("/app/api/runs", {"intent": "Save the form", **body})
    assert response.status_code == 202, response.text
    return response.json()


async def _step(loop, run_id: str, steps: int = 1) -> None:
    for _ in range(steps):
        await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()


def _usage(loop, run_id: str, company: str, step: int = 1) -> dict:
    name = "model_usage.json" if company == "openai" else "computer_use_usage.json"
    return json.loads((loop._run_dir(run_id) / f"step_{step}" / name).read_text(encoding="utf-8"))


def _runs(loop) -> list[Path]:
    return [p for p in Path(loop.run_store.root_dir).iterdir() if (p / "state.json").is_file()]


# The router


def test_the_router_forwards_every_public_backend_method() -> None:
    public = {name for name, member in inspect.getmembers(AgentBackend)
              if not name.startswith("_") and (inspect.isfunction(member) or isinstance(member, property))}
    assert public - set(vars(RoutedBackend)) == set()


def test_the_loops_route_by_their_own_store(monkeypatch, tmp_path, fake) -> None:
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    for loop in (loops.get_agent_loop(), loops.get_desktop_agent_loop()):
        assert isinstance(loop.perception_service, RoutedBackend)
        assert loop.perception_service._model_of == loop.run_store.model_of


def test_without_a_run_store_and_with_backend_model_there_is_no_router(monkeypatch, fake) -> None:
    assert not isinstance(services.build_browser_services(None).perception_service, RoutedBackend)
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "model")
    monkeypatch.setenv("OPERON_MODEL_PROFILE", CLAUDE)
    backend = services.build_browser_services(None, model_of=lambda run_id: None).perception_service
    assert not isinstance(backend, RoutedBackend)
    assert backend.client.fallbacks and not backend.full_history  # its requests are as before


def test_a_chosen_models_price_is_the_packaged_one_whatever_registry_is_set(monkeypatch, fake) -> None:
    monkeypatch.setenv("OPERON_MODEL_REGISTRY", "/nowhere/models.yaml")
    assert services.build_chosen_backend("browser", GPT).profile.pricing.input_per_mtok == 2.0


def test_a_chosen_claude_models_history_is_never_edited(monkeypatch, fake) -> None:
    monkeypatch.setenv("OPERON_KEEP_SCREENSHOTS", "1")
    monkeypatch.setenv("OPERON_SHORT_CONTEXT", "on")
    monkeypatch.setenv("OPERON_SMART_CAPTURE", "on")
    backend = services.build_chosen_backend("browser", CLAUDE)
    messages = [{"role": "user", "content": []}]
    backend.add_step_images([object()], "r", "shot.png")
    assert backend._messages_to_send(messages, "r") is messages and backend.step_images_for("r", "shot.png") == []


# The model that is called


@pytest.mark.parametrize("environment", ["browser", "desktop"])
@pytest.mark.parametrize("company", ["gemini", "anthropic", "openai"])
async def test_a_task_calls_its_company_at_its_price(monkeypatch, tmp_path, fake, environment, company) -> None:
    loop = _build(monkeypatch, tmp_path, environment)
    status = await _start(model=MODELS[company], environment=environment)
    assert status["model"]["id"] == MODELS[company] and status["model"]["offered"] is True
    await _step(loop, status["run_id"], 2)

    assert [(c, b["model"]) for c, b, _ in fake.requests] == [(company, MODELS[company])] * 2
    for _, _, headers in fake.requests:  # its own company's key, never another's
        sent = " ".join(headers.values())
        assert [c for c, (_, value) in KEYS.items() if value in sent] == [company]
    assert _usage(loop, status["run_id"], company)["estimated_cost_usd"] == pytest.approx(_cost(company))
    report = await frontdoor.build_report(status["run_id"])
    assert report["cost_usd"] == pytest.approx(2 * _cost(company), abs=1e-4)
    if company == "anthropic":  # never re-run on another model
        _, body, headers = fake.requests[0]
        assert "fallbacks" not in body and "fallback" not in headers.get("anthropic-beta", "")


async def test_runs_of_three_companies_take_turns_on_one_loop(monkeypatch, tmp_path, fake) -> None:
    loop = _build(monkeypatch, tmp_path)
    ids = {c: (await _start(model=m))["run_id"] for c, m in MODELS.items()}
    for company in ("anthropic", "gemini", "openai", "anthropic", "gemini"):
        await _step(loop, ids[company])
    assert fake.models == [CLAUDE, GEMINI, GPT, CLAUDE, GEMINI]
    assert _usage(loop, ids["gemini"], "gemini")["provider"] == "gemini"
    # Claude's second turn answers its own call, not another run's.
    second = fake.requests[3][1]["messages"]
    assert second[-1]["content"][0]["tool_use_id"] == "t1"


async def test_browser_and_desktop_run_different_companies_at_once(monkeypatch, tmp_path, fake) -> None:
    browser = _build(monkeypatch, tmp_path)
    desktop = _build(monkeypatch, tmp_path, "desktop")
    first = (await _start(model=CLAUDE))["run_id"]
    second = (await _start(model=GPT, environment="desktop"))["run_id"]
    await asyncio.gather(_step(browser, first), _step(desktop, second))
    assert sorted(fake.models) == sorted([CLAUDE, GPT])


async def test_a_hint_before_the_first_step_reaches_the_chosen_model(monkeypatch, tmp_path, fake) -> None:
    loop = _build(monkeypatch, tmp_path)
    run_id = (await _start(model=CLAUDE))["run_id"]
    loop.perception_service.add_advisory_hints(["use the blue button"], source="user_override", run_id=run_id)
    await _step(loop, run_id)
    assert "use the blue button" in json.dumps(fake.requests[0][1]["messages"])


async def test_the_prompt_fingerprint_is_the_chosen_backends(monkeypatch, tmp_path, fake) -> None:
    loop = _build(monkeypatch, tmp_path)
    seen = {}
    for company, model in MODELS.items():
        run_id = (await _start(model=model))["run_id"]
        await bg_writer.flush()
        settings = json.loads((loop._run_dir(run_id) / "settings.json").read_text(encoding="utf-8"))
        seen[company] = settings["prompt_fingerprint"]
        assert seen[company] == prompt_fingerprint(loop.perception_service.backend_for(run_id))
    assert len(set(seen.values())) == 3


# Gates


@pytest.mark.parametrize("company", ["gemini", "anthropic", "openai"])
async def test_the_trust_gate_holds_a_risky_step_until_yes(monkeypatch, tmp_path, fake, company) -> None:
    loop = _build(monkeypatch, tmp_path)
    loop._trust_gate = TrustGate(enabled=True, confirm=("purchase",))
    fake.replies = [("type", "purchase now")]
    run_id = (await _start(model=MODELS[company]))["run_id"]
    await _step(loop, run_id)
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER
    assert loop.executor.executed == []

    response = await _post(f"/app/api/runs/{run_id}/approve", {})
    assert response.status_code == 200, response.text
    await _step(loop, run_id)
    assert loop.executor.executed


@pytest.mark.parametrize("company", ["anthropic", "openai"])
async def test_the_dollar_and_step_limits_stop_a_chosen_model(monkeypatch, tmp_path, fake, company) -> None:
    loop = _build(monkeypatch, tmp_path)
    monkeypatch.setenv("OPERON_MAX_TASK_USD", str(_cost(company) / 2))
    run_id = (await _start(model=MODELS[company]))["run_id"]
    await _step(loop, run_id, 2)
    assert (await loop.run_store.get_run(run_id)).stop_reason is StopReason.COST_LIMIT_REACHED
    assert len(fake.requests) == 1

    monkeypatch.delenv("OPERON_MAX_TASK_USD")
    run_id = (await _start(model=MODELS[company], max_steps=1))["run_id"]
    await _step(loop, run_id, 2)
    assert (await loop.run_store.get_run(run_id)).stop_reason is StopReason.MAX_STEP_LIMIT_REACHED


async def test_gpts_safety_check_is_held_for_a_yes(monkeypatch, tmp_path, fake) -> None:
    loop = _build(monkeypatch, tmp_path)
    fake.replies = ["safety"]
    run_id = (await _start(model=GPT))["run_id"]
    await _step(loop, run_id)
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER
    assert loop.executor.executed == []
    assert (await _post(f"/app/api/runs/{run_id}/approve", {})).status_code == 200
    await _step(loop, run_id)
    assert loop.executor.executed and len(fake.requests) == 1  # the held action, with no new model call


# Keys


@pytest.mark.parametrize("have", [(), ("gemini",), ("anthropic",), ("openai",), ("gemini", "anthropic"),
                                  ("gemini", "openai"), ("anthropic", "openai"), ("gemini", "anthropic", "openai")])
async def test_each_company_is_usable_only_with_its_key(monkeypatch, tmp_path, fake, have) -> None:
    for company, (name, _) in KEYS.items():
        if company not in have:
            monkeypatch.setenv(name, "  ")  # a blank key counts as none
    choice = task_model.options("browser")
    by_company = {row["company"]: row["available"] for row in choice["options"]}
    assert by_company == {COMPANY[c]: c in have for c in KEYS}
    missing = [name for company, (name, _) in KEYS.items() if company not in have]
    if missing:
        assert all(name in choice["add_key"] for name in missing)
    else:
        assert choice["add_key"] is None
    async with _http() as client:
        shown = (await client.get("/app/api/defaults")).text + (await client.get("/app")).text
    assert "SENTINEL" not in shown


@pytest.mark.parametrize(("store", "words"), [
    (True, "To use Claude, run operon keys set ANTHROPIC_API_KEY, then restart Operon."),
    (False, "To use Claude, add ANTHROPIC_API_KEY to your .env file, then restart Operon."),
])
def test_how_to_add_a_key_fits_the_computer(monkeypatch, fake, store, words) -> None:
    monkeypatch.setattr(task_model.keystore, "enabled", lambda: store)
    monkeypatch.setattr(task_model.keystore, "available", lambda: store)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert task_model.refusal("browser", CLAUDE) == words


@pytest.mark.parametrize("path", ["/app/api/runs", "/run-task", "/desktop/run-task"])
@pytest.mark.parametrize(("model", "said"), [
    (CLAUDE, "To use Claude"), (GPT, "To use GPT"),
    ("Qwen/Qwen3-VL-32B-Instruct", "does not offer"), ("Claude-Sonnet-5-5", "does not offer"),
    ("claude-opus-5", "does not offer"), ("openai-computer-use", "does not offer"),
])
async def test_a_refused_model_starts_nothing(monkeypatch, tmp_path, fake, path, model, said) -> None:
    loop = _build(monkeypatch, tmp_path, "desktop" if path.startswith("/desktop") else "browser")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("OPENAI_API_KEY")
    response = await _post(path, {"intent": "Save the form", "model": model})
    assert response.status_code == 400, response.text
    assert said in response.json()["detail"] and "SENTINEL" not in response.text
    assert _runs(loop) == [] and fake.requests == []


@pytest.mark.parametrize("given", [{"files": [{"name": "a.txt", "data": "aGk="}]}, {"work_folder": "."}])
@pytest.mark.parametrize("model", [CLAUDE, GPT])
async def test_files_and_folders_are_refused_for_a_screen_only_model(monkeypatch, tmp_path, fake, given, model) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    monkeypatch.setenv("OPERON_TOOLS", "all")
    loop = _build(monkeypatch, tmp_path)
    response = await _post("/app/api/runs", {"intent": "Read it", "model": model, **given})
    assert response.status_code == 400 and "works from the screen only" in response.json()["detail"], response.text
    assert _runs(loop) == []

    # A follow-up takes the earlier run's model, so it is refused the same way.
    earlier = (await _start(model=model))["run_id"]
    await loop.run_store.set_status(earlier, RunStatus.SUCCEEDED)
    response = await _post("/app/api/runs", {"intent": "Read it", "follow_up_of": earlier, **given})
    assert response.status_code == 400 and "works from the screen only" in response.json()["detail"], response.text
    assert len(_runs(loop)) == 1


async def test_follow_ups_keep_the_model_and_a_phone_uses_the_default(monkeypatch, tmp_path, fake) -> None:
    loop = _build(monkeypatch, tmp_path)
    earlier = (await _start(model=CLAUDE))["run_id"]
    await loop.run_store.set_status(earlier, RunStatus.SUCCEEDED)
    assert (await _start(follow_up_of=earlier))["model"]["id"] == CLAUDE
    request = RunTaskRequest(intent="Again", from_phone=True, follow_up_of=earlier)
    response = await frontdoor.begin_run(request, "browser", auto_run=False)
    assert (await loop.run_store.get_run(response.run_id)).model == GEMINI


async def test_the_command_lines_model_goes_the_same_way(monkeypatch, tmp_path, fake) -> None:
    loop = _build(monkeypatch, tmp_path)
    task = frontdoor.FrontDoorTask(intent="Save the form", model=GPT)
    status = await frontdoor.start_task(task, auto_run=False, live_view=False)
    await _step(loop, status["run_id"])
    assert fake.models == [GPT]


@pytest.mark.parametrize("company", ["gemini", "anthropic", "openai"])
async def test_the_work_folder_limit_is_not_given_to_a_screen_only_run(monkeypatch, tmp_path, fake, company) -> None:
    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    monkeypatch.setenv("OPERON_WORK_FOLDER", str(folder))
    loop = _build(monkeypatch, tmp_path / "runs")
    run_id = (await _start(model=MODELS[company]))["run_id"]
    saved = (await loop.run_store.get_run(run_id)).work_folder
    assert saved == (str(folder.resolve()) if company == "gemini" else None)


def test_the_stuck_model_says_it_does_nothing_for_a_chosen_model(monkeypatch, fake, caplog) -> None:
    monkeypatch.setenv("OPERON_STUCK_MODEL", "gemini-3.8-flash")
    router = services.build_browser_services(None, model_of=lambda run_id: GPT).perception_service
    router.backend_for("r")
    router.backend_for("r")
    assert caplog.text.count("OPERON_STUCK_MODEL does nothing") == 1


# A restart, and schedules


async def _paused(monkeypatch, tmp_path, model: str) -> str:
    loop = _build(monkeypatch, tmp_path)
    run_id = (await _start(model=model))["run_id"]
    state = await loop.run_store.get_run(run_id)
    state.pause_reason, state.status = "Waiting.", RunStatus.WAITING_FOR_USER
    await loop.run_store.save_state(state)
    await bg_writer.flush()
    reset_runtime()
    return run_id


async def test_a_restarted_run_resumes_on_its_model(monkeypatch, tmp_path, fake) -> None:
    run_id = await _paused(monkeypatch, tmp_path, CLAUDE)
    loop = _build(monkeypatch, tmp_path)
    response = await _post(f"/app/api/runs/{run_id}/approve", {})
    assert response.status_code == 200, response.text
    await _step(loop, run_id)
    assert fake.models == [CLAUDE]


async def test_a_restarted_run_whose_key_is_gone_says_how_to_add_it_and_can_be_stopped(
    monkeypatch, tmp_path, fake
) -> None:
    run_id = await _paused(monkeypatch, tmp_path, CLAUDE)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    _build(monkeypatch, tmp_path)
    response = await _post(f"/app/api/runs/{run_id}/approve", {})
    assert response.status_code == 409, response.text
    assert "This task used Claude Sonnet 5.5. To use Claude" in response.json()["detail"]
    assert fake.requests == []
    stopped = await _post(f"/app/api/runs/{run_id}/stop", {})
    assert stopped.status_code == 200 and stopped.json()["status"] == "cancelled"
    assert stopped.json()["model"]["offered"] is False and "To use Claude" in stopped.json()["model"]["add_key"]


@pytest.mark.parametrize("model", [CLAUDE, GPT])
async def test_a_schedule_runs_on_its_model_until_the_key_is_gone(monkeypatch, tmp_path, fake, model) -> None:
    loop = _build(monkeypatch, tmp_path)
    assert scheduler.unpriced_model("browser", model) is None
    now, due = datetime(2027, 1, 1, 12, 0, tzinfo=UTC), datetime(2027, 1, 4, 8, 0, tzinfo=UTC)

    async def tick(name: str):
        store = ScheduleStore(tmp_path / name, tz=UTC)
        store.add(intent="Save the form", at="2027-01-04 08:00", now=now, model=model)
        await scheduler.Scheduler(store, lambda: due + timedelta(seconds=5)).tick()
        return store.list()[0]

    entry = await tick("a.json")
    assert entry.last_status == "started", entry.last_error
    assert (await loop.run_store.get_run(entry.last_run_id)).model == model
    await loop.run_store.set_status(entry.last_run_id, RunStatus.SUCCEEDED)

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("OPENAI_API_KEY")
    entry = await tick("b.json")
    assert entry.last_status == "failed" and "To use" in entry.last_error


@pytest.mark.parametrize(("model", "company"), [
    (CLAUDE, "Anthropic"), ("claude-sonnet-5", "Anthropic"), ("claude-gone-9", "Anthropic"),
    ("gpt-4-gone", "OpenAI"), ("gemini-9-unknown", "Google"), ("some-model", None), (None, None),
])
def test_an_old_runs_card_never_blames_google_for_another_companys_model(fake, model, company) -> None:
    assert task_model.company_of(SimpleNamespace(model=model, environment="browser")) == company


# Error cards


@pytest.mark.parametrize(("reply", "words"), [
    (401, "didn't accept the key"), (402, "a limit is used up"), (404, "does not offer this model"),
    (429, "a limit is used up"), (500, "service is not working"), ("timeout", "didn't answer in time"),
    (400, "get an answer from"),
])
@pytest.mark.parametrize("company", ["gemini", "anthropic", "openai"])
async def test_an_error_card_names_the_company(monkeypatch, tmp_path, fake, company, reply, words) -> None:
    if company == "gemini" and reply == 404:
        words = "get an answer from"  # Google's 404 has its own code, so it keeps the general words
    loop = _build(monkeypatch, tmp_path)
    fake.replies = [reply] * 4
    run_id = (await _start(model=MODELS[company]))["run_id"]
    await _step(loop, run_id)
    note = (await frontdoor.run_status(run_id))["state_note"]
    assert words in note["title"] and COMPANY[company] in note["title"], note
    assert "SENTINEL" not in json.dumps(await frontdoor.build_report(run_id))


async def test_a_403_with_anthropics_code_names_anthropic(monkeypatch, tmp_path, fake) -> None:
    loop = _build(monkeypatch, tmp_path)
    fake.replies = [403]
    run_id = (await _start(model=CLAUDE))["run_id"]
    await _step(loop, run_id)
    assert (await frontdoor.run_status(run_id))["state_note"]["title"] == (
        "Anthropic didn't accept the key for this request")


def test_the_picker_gets_names_companies_and_long_request_prices(fake) -> None:
    rows = {row["id"]: row for row in task_model.options("browser")["options"]}
    assert rows[GPT]["name"] == "GPT-6.1 Sol" and rows[GPT]["screen_only"] and not rows[GEMINI]["screen_only"]
    assert rows["claude-haiku-5-5"]["long"] == {"above": 100000, "input_usd": 0.5, "output_usd": 2.5}
    assert rows["gpt-6.3-astra"]["long"] == {"above": 272000, "input_usd": 16.0, "output_usd": 60.0}
    assert rows[CLAUDE]["long"] is None
