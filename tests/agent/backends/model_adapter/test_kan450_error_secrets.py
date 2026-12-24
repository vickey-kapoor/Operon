"""KAN-450: a model service's error text is masked before it is cut, so no half of a stored secret is left."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.backends.model_adapter.transports import (
    ModelTransportError,
    OpenAICompatClient,
    OpenAIResponsesClient,
)
from operon.agent.failure_cause import note_failure
from operon.core import secret_text, vault
from operon.core.paths import prompts_dir
from operon.models.common import RunStatus
from operon.models.state import AgentState

from .conftest import ScriptedChat, chat_reply, state, tool_call

VALUE = "Zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
FRAGMENT = VALUE[:4]
LIMIT = 300
PROFILE = ModelProfile(name="m", adapter="openai_compat", model="m1", base_url="http://gpu:8000/v1")

# (id, client, HTTP status, what the cut text starts with, how the error starts, whether it is the repr of a JSON body)
PATHS = [
    ("compat_http", OpenAICompatClient, 400, "", "m: HTTP 400: ", False),
    ("compat_no_message", OpenAICompatClient, 200, "", "m: reply has no message: ", False),
    ("responses_http", OpenAIResponsesClient, 400, "", "OpenAI HTTP 400: ", False),
    ("responses_not_json", OpenAIResponsesClient, 200, "", "OpenAI reply is not JSON: ", False),
    ("responses_no_output", OpenAIResponsesClient, 200, "{'note': '", "OpenAI reply has no output: ", True),
]


@pytest.fixture(autouse=True)
def _stored_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-key")
    monkeypatch.delenv("OPENAI_API_BASE_URL", raising=False)
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    vault.set_secret("pw", VALUE)


def _filler(lead: str) -> str:
    """Filler that makes the stored secret start 6 characters before the cut."""
    return "a" * (LIMIT - 6 - len(lead))


async def _error(client_type: type, status: int, as_json: bool, lead: str) -> ModelTransportError:
    text = _filler(lead) + VALUE + "b" * 100

    def handler(request: httpx.Request) -> httpx.Response:
        if as_json:
            return httpx.Response(status, json={"note": text})
        return httpx.Response(status, text=text)

    client = client_type(PROFILE, transport=httpx.MockTransport(handler))
    with pytest.raises(ModelTransportError) as raised:
        if isinstance(client, OpenAICompatClient):
            await client.chat([], tools=None)
        else:
            await client.create(input_items=[], tools=[], previous_response_id=None)
    return raised.value


@pytest.mark.parametrize(("name", "client_type", "status", "lead", "prefix", "as_json"), PATHS, ids=[p[0] for p in PATHS])
async def test_the_error_cut_leaves_no_fragment(
    name: str, client_type: type, status: int, lead: str, prefix: str, as_json: bool
) -> None:
    message = str(await _error(client_type, status, as_json, lead))

    assert FRAGMENT not in message
    # Still the service's own words up to the secret, with the mask cut at the same place.
    assert message == prefix + lead + _filler(lead) + secret_text.REDACTED[:6]


@pytest.mark.parametrize(("name", "client_type", "status", "lead", "prefix", "as_json"), PATHS, ids=[p[0] for p in PATHS])
async def test_a_long_error_is_withheld_when_the_secrets_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, name: str, client_type: type, status: int, lead: str, prefix: str, as_json: bool
) -> None:
    def fail(self, *args, **kwargs):
        raise vault.SecretError("unreadable")

    monkeypatch.setattr(secret_text.Masker, "needles", fail)

    message = str(await _error(client_type, status, as_json, lead))

    assert message == prefix + secret_text.WITHHELD


@pytest.mark.parametrize(("name", "client_type", "status", "lead", "prefix", "as_json"), PATHS, ids=[p[0] for p in PATHS])
async def test_the_saved_failure_text_has_no_fragment(
    name: str, client_type: type, status: int, lead: str, prefix: str, as_json: bool
) -> None:
    state = AgentState(run_id="r", intent="t", status=RunStatus.FAILED)

    note_failure(state, detail=str(await _error(client_type, status, as_json, lead)))

    assert state.failure_detail is not None and state.failure_detail.startswith(prefix)
    assert FRAGMENT not in state.failure_detail


async def test_a_refused_actions_reason_is_masked_before_the_cut(frame) -> None:
    backend = ModelAdapterBackend(
        profile=PROFILE,
        client=ScriptedChat([chat_reply(tool_calls=[tool_call("click", "c1", x=1, y=1)])]),
        environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )
    st = state()
    await backend.choose_action(st, await backend.perceive(frame("s1"), st))

    backend.refuse_last_call("run-1", _filler("") + VALUE + "b" * 100)

    reason = backend._runs["run-1"].refused_reason
    assert FRAGMENT not in reason
    assert reason == _filler("") + secret_text.REDACTED[:6]
