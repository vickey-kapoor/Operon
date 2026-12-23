"""KAN-440: a stored secret is masked by matching its whole value, so it is masked before a text is cut."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from operon.agent.actions.subgoal_utils import (
    SUBGOAL_MAX_CHARS,
    truncate_subgoal,
    wrap_subgoal,
)
from operon.agent.tools import runner as tool_runner
from operon.agent.tools.runner import STREAM_LIMIT, TEXT_LIMIT, ToolRunner
from operon.core import secret_text, vault
from operon.models.common import FailureCategory, LoopStage, RunStatus
from operon.models.execution import ExecutedAction
from operon.models.perception import PageHint, ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.state import AgentState
from operon.models.verification import (
    VerificationFailureType,
    VerificationResult,
    VerificationStatus,
)
from operon.store.background_writer import bg_writer
from operon.store.memory import FileBackedMemoryStore

VALUE = "Zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
FRAGMENT = VALUE[:4]
SHORT = "q7" + "z"


def _across(limit: int, fill: str = "a", tail: int = 100) -> str:
    """A text whose stored secret starts 6 characters before ``limit``."""
    return fill * (limit - 6) + VALUE + "b" * tail


@pytest.fixture(autouse=True)
def _stored_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", VALUE)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)
    return home


def _unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self, *args, **kwargs):
        raise vault.SecretError("unreadable")

    monkeypatch.setattr(secret_text.Masker, "needles", fail)


async def _tool(name: str, **args: str) -> str:
    result = await ToolRunner((name,)).run(name, args)
    assert result.ok, result.output
    return result.output


# -- tools --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_file_cut_leaves_no_fragment(home: Path) -> None:
    text = _across(TEXT_LIMIT)
    (home / "notes.txt").write_text(text, encoding="utf-8")

    output = await _tool("read_file", path=str(home / "notes.txt"))

    assert FRAGMENT not in output
    assert output.endswith(f"\n[cut: {len(text) - TEXT_LIMIT} more characters]")


@pytest.mark.asyncio
async def test_list_dir_cut_leaves_no_fragment(home: Path) -> None:
    folder = home / "many"
    folder.mkdir()
    for i in range(194):  # each line is 103 characters with its newline
        (folder / f"a{i:03d}{'x' * 96}").touch()
    (folder / f"z{'x' * 11}{VALUE}").touch()  # the value starts at TEXT_LIMIT - 6
    (folder / "zz").touch()

    output = await _tool("list_dir", path=str(folder))

    assert "[cut:" in output
    assert FRAGMENT not in output


@pytest.mark.skipif(sys.platform == "win32", reason="needs bash")
@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", ["", " >&2"], ids=["stdout", "stderr"])
async def test_shell_output_cut_leaves_no_fragment(home: Path, redirect: str) -> None:
    (home / "out.txt").write_text(_across(STREAM_LIMIT), encoding="utf-8")

    output = await _tool("run_shell", command=f"cat out.txt{redirect}")

    assert "[cut:" in output
    assert FRAGMENT not in output


@pytest.mark.asyncio
async def test_http_get_cut_leaves_no_fragment(monkeypatch: pytest.MonkeyPatch) -> None:
    real = httpx.AsyncClient
    handler = httpx.MockTransport(lambda request: httpx.Response(200, text=_across(TEXT_LIMIT)))
    monkeypatch.setattr(
        "operon.agent.tools.runner.httpx.AsyncClient", lambda **kwargs: real(transport=handler, **kwargs)
    )

    async def resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr("operon.agent.tools.runner._resolve", resolve)

    output = await _tool("http_get", url="https://example.com/a")

    assert "[cut:" in output
    assert FRAGMENT not in output


@pytest.mark.asyncio
async def test_a_secret_across_the_mask_window_is_not_shown_when_masking_shrinks_the_text(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    margin = 1000
    monkeypatch.setattr("operon.agent.tools.runner._MASK_MARGIN", margin, raising=False)
    long_value = "Jm4" + "n" * 197
    vault.set_secret("long", long_value)
    head = long_value * 10  # masked, this is 1920 characters shorter: more than the margin
    text = head + "a" * (TEXT_LIMIT + margin - 6 - len(head)) + VALUE + "b" * 100
    (home / "notes.txt").write_text(text, encoding="utf-8")

    output = await _tool("read_file", path=str(home / "notes.txt"))

    assert FRAGMENT not in output
    assert long_value[:4] not in output
    assert "a" * 100 in output


@pytest.mark.asyncio
async def test_a_stored_secret_longer_than_the_margin_leaves_no_fragment(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("operon.agent.tools.runner._MASK_MARGIN", 1000)
    long_value = "Jm4" + "".join(f"{i:04d}" for i in range(1250))  # 5,003 characters, five times the margin
    vault.set_secret("long", long_value)
    text = "a" * (TEXT_LIMIT - 6) + long_value + "b" * 10_000
    (home / "notes.txt").write_text(text, encoding="utf-8")

    output = await _tool("read_file", path=str(home / "notes.txt"))

    assert "[cut:" in output and long_value[:4] not in output


def _entities(value: str, zeros: int) -> list[str]:
    """``value`` as entities, decimal and hex in turn, each with ``zeros`` zeros in front."""
    pad = "0" * zeros
    return [f"&#{pad}{ord(c)};" if i % 2 else f"&#x{pad}{ord(c):x};" for i, c in enumerate(value)]


def _shows_none(output: str, value: str, pieces: list[str]) -> bool:
    raw = any(value[i : i + 6] in output for i in range(len(value) - 5))
    return not raw and not any("".join(pieces[i : i + 6]) in output for i in range(len(pieces) - 5)) and "&#" not in output


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["&#", "&#x"], ids=["decimal", "hex"])
async def test_a_zero_padded_entity_past_the_window_leaves_no_fragment(home: Path, form: str) -> None:
    code = f"{ord(VALUE[-1]):x}" if form == "&#x" else str(ord(VALUE[-1]))
    text = "a" * (TEXT_LIMIT - 20) + VALUE[:-1] + form + "0" * 150_000 + code + ";" + "b" * 100
    (home / "notes.txt").write_text(text, encoding="utf-8")

    output = await _tool("read_file", path=str(home / "notes.txt"))

    assert FRAGMENT not in output and "[secret]" in output


@pytest.mark.asyncio
async def test_an_all_entity_secret_across_the_window_end_leaves_no_fragment(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("operon.agent.tools.runner._MASK_MARGIN", 1000)
    long_value = "Jm4" + "".join(f"{i:04d}" for i in range(250))
    vault.set_secret("long", long_value)
    pieces = _entities(long_value, 25)  # over 30,000 characters, far more than the needles
    (home / "notes.txt").write_text("a" * (TEXT_LIMIT - 200) + "".join(pieces) + "b" * 100_000, encoding="utf-8")

    output = await _tool("read_file", path=str(home / "notes.txt"))

    assert "[cut:" in output and _shows_none(output, long_value, pieces)


@pytest.mark.parametrize("zeros", [12, 3_000])
@pytest.mark.parametrize("lead", ["", "&#"], ids=["whole", "zeros-first"])
def test_a_secret_that_holds_a_padded_entity_is_still_masked(home: Path, zeros: int, lead: str) -> None:
    # "zeros-first": the secret starts with the zeros and the "&#" before it is only the text around it
    value = ("" if lead else VALUE[:3] + "&#") + "0" * zeros + "65;" + VALUE[3:]
    vault.set_secret("padded", value)

    for before in (0, TEXT_LIMIT - 60):
        output = tool_runner._cut("a" * before + lead + value + "b" * 300_000, TEXT_LIMIT)

        assert "[secret]" in output and "000" not in output and VALUE[3:] not in output


@pytest.mark.parametrize("form", ["&#", "&#x"], ids=["decimal", "hex"])
def test_a_cut_off_entity_at_the_end_of_a_partial_text_is_never_shown(form: str) -> None:
    text = "a" * 100 + VALUE[:-1] + form + "0" * 150_000  # the start of a longer text: the entity has no end

    output = tool_runner._cut(text, TEXT_LIMIT, len(text) + 1_000)

    assert FRAGMENT not in output and f"[cut: {len(text) + 1_000 - TEXT_LIMIT} more characters]" in output


@pytest.mark.asyncio
async def test_a_secret_the_pdf_reader_cut_in_half_is_never_shown(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The reader stops at MAX_CHARS, here inside a padded entity that ends the secret.
    text = ("a" * 100 + VALUE[:-1] + "&#" + "0" * tool_runner.pdf_text.MAX_CHARS)[: tool_runner.pdf_text.MAX_CHARS]
    monkeypatch.setattr(tool_runner, "get_settings", lambda: SimpleNamespace(task_files=True))
    monkeypatch.setattr(ToolRunner, "_pdf_text", AsyncMock(return_value=text))
    (home / "long.pdf").write_bytes(b"%PDF-1.7")

    output = await _tool("read_file", path=str(home / "long.pdf"))

    assert "[cut:" in output and FRAGMENT not in output


@pytest.mark.asyncio
async def test_a_huge_file_is_masked_in_a_bounded_window(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []
    real = secret_text.Masker.mask

    def spy(self, text: str) -> str:
        sizes.append(len(text))
        return real(self, text)

    monkeypatch.setattr(secret_text.Masker, "mask", spy)
    (home / "big.txt").write_text("a" * 500_000, encoding="utf-8")

    await _tool("read_file", path=str(home / "big.txt"))

    assert sizes == [TEXT_LIMIT + 100_000]


@pytest.mark.asyncio
async def test_short_tool_text_stays_raw(home: Path) -> None:
    text = f"login {VALUE}"  # no newline: Windows would write \r\n and the tool returns the bytes as they are
    (home / "notes.txt").write_text(text, encoding="utf-8")

    assert await _tool("read_file", path=str(home / "notes.txt")) == text


@pytest.mark.asyncio
async def test_an_unreadable_vault_still_returns_the_tool_text_cut(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _unreadable(monkeypatch)
    (home / "notes.txt").write_text("a" * (TEXT_LIMIT + 5), encoding="utf-8")

    output = await _tool("read_file", path=str(home / "notes.txt"))

    assert output == "a" * TEXT_LIMIT + "\n[cut: 5 more characters]"


# -- page text, subgoals, zoom, OSWorld ----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("screenshot_fails", [False, True], ids=["normal", "no after screenshot"])
async def test_read_text_detail_leaves_no_fragment_and_the_file_stays_raw(
    tmp_path: Path, screenshot_fails: bool
) -> None:
    from tests.executor.test_browser_native_more_actions import _executor, _page

    extracted = _across(500)
    executor = _executor(tmp_path, _page(evaluate=AsyncMock(return_value=extracted)))
    if screenshot_fails:
        executor._capture_after = AsyncMock(side_effect=RuntimeError("screenshot exploded"))
    out = tmp_path / "out.txt"

    result = await executor.execute(AgentAction(action_type=ActionType.READ_TEXT, text=str(out)))

    assert result.success is True
    assert FRAGMENT not in result.detail
    assert out.read_text(encoding="utf-8") == extracted


def test_truncate_subgoal_leaves_no_fragment() -> None:
    cut = truncate_subgoal(_across(SUBGOAL_MAX_CHARS - 1, "g"))

    assert cut is not None and len(cut) <= SUBGOAL_MAX_CHARS
    assert FRAGMENT not in cut


def test_wrap_subgoal_leaves_no_fragment() -> None:
    prefix = "Try: "
    budget = SUBGOAL_MAX_CHARS - len(prefix) - 1

    wrapped = wrap_subgoal(prefix, _across(budget, "g"))

    assert len(wrapped) <= SUBGOAL_MAX_CHARS
    assert FRAGMENT not in wrapped


def test_zoom_target_leaves_no_fragment() -> None:
    from tests.agent.actions.test_zoom import ZoomClient, _refine, _reply, _screen

    client = ZoomClient(turn={}, zoomed=_reply("click_at", 1, 1))
    calls = [{"name": "click_at", "args": {"x": 500, "y": 500, "intent": _across(300, "t")}}]

    _refine(client, _screen(4000, 2000), calls)

    prompt, _size = client.zoom_requests[0]
    assert FRAGMENT not in prompt


def test_osworld_launch_refusal_leaves_no_fragment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from operon.environments.osworld import WINDOWS_GUEST
    from tests.environments.test_waa import _reply_executor, _run

    monkeypatch.setenv("OPERON_ENVIRONMENT", "waa")
    reply = {"status": "error", "returncode": 1, "error": ""}
    reply["error"] = "e" * (294 - len(json.dumps(reply)[:-2])) + VALUE
    executor, _posts = _reply_executor(tmp_path, reply, WINDOWS_GUEST)

    result = _run(executor, AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad"))

    assert result.detail.startswith("VM refused launch_app: ")
    assert FRAGMENT not in result.detail


# -- refusal reasons and page control errors -----------------------------------------------


@pytest.mark.parametrize("backend", ["claude", "gpt", "model adapter"])
def test_a_refusal_reason_cut_leaves_no_fragment(backend: str) -> None:
    from operon.agent.backends.browser_claude_computer_use import (
        BrowserClaudeComputerUseBackend,
    )
    from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
    from operon.agent.backends.model_adapter.openai_native import (
        OpenAIComputerUseBackend,
    )

    cls, runs, state = {
        "claude": (BrowserClaudeComputerUseBackend, "_conversations", SimpleNamespace(pending_calls=[1])),
        "gpt": (OpenAIComputerUseBackend, "_runs", SimpleNamespace(pending=[1])),
        "model adapter": (ModelAdapterBackend, "_runs", SimpleNamespace(turns=[1])),
    }[backend]
    instance = cls.__new__(cls)  # note_not_executed reads only the run table
    setattr(instance, runs, {"run-1": state})

    instance.note_not_executed("run-1", _across(300, "r"))

    assert state.not_executed_reason.startswith("r" * 290)
    assert FRAGMENT not in state.not_executed_reason


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", ["the act", "the wait after it"])
@pytest.mark.parametrize("typed", [VALUE, "Vb3" + "Nt8rk" + "Hd5"], ids=["stored secret", "typed value"])
async def test_a_page_control_error_cut_leaves_no_fragment(fails: str, typed: str) -> None:
    from operon.agent.structure.backend import ActResult, RawControl, StructureSnapshot
    from operon.agent.structure.runner import StructureRunner
    from operon.executor.browser_structure import BrowserStructureBackend

    error = RuntimeError("e" * 114 + typed + " was refused\nCall log:")
    element = SimpleNamespace(as_element=lambda: object())
    find = AsyncMock(side_effect=error) if fails == "the act" else AsyncMock(return_value=element)
    executor = SimpleNamespace(
        _current_page=AsyncMock(return_value=SimpleNamespace(evaluate_handle=find)),
        settle_now=AsyncMock(side_effect=error),
        _dialog_pending=lambda: False,
    )

    class Backend(BrowserStructureBackend):
        async def read(self) -> StructureSnapshot:
            return StructureSnapshot(window="w", controls=(RawControl("h", "textbox", "Name"),))

        async def _do(self, *args) -> ActResult:
            return ActResult(True, "typed")

    async def allow(_ref) -> None:
        return None

    backend = Backend(executor)
    runner = StructureRunner(lambda: backend)
    await runner.run("read_controls", {})

    out = await runner.run("act_on_controls", {"actions": [{"id": "a1", "op": "type", "value": typed}]}, gate=allow)

    line = out.output.splitlines()[0]
    assert "failed" in line
    assert typed[:4] not in line


# -- memory.jsonl --------------------------------------------------------------------------


def _record(store: FileBackedMemoryStore, subgoal: str, *, fail: bool = False, target: str = "name-input"):
    action = AgentAction(action_type=ActionType.TYPE, target_element_id=target, text="x")
    category = FailureCategory.EXECUTION_TARGET_NOT_EDITABLE if fail else None
    return store.record_step(
        state=AgentState(run_id="run-1", intent="Fill in the form", status=RunStatus.RUNNING, current_subgoal=subgoal),
        perception=ScreenPerception(
            summary="Form.", page_hint=PageHint.FORM_PAGE, visible_elements=[], capture_artifact_path="before.png",
            confidence=0.9,
        ),
        decision=PolicyDecision(action=action, rationale="type", confidence=0.9, active_subgoal="type"),
        executed_action=ExecutedAction(
            action=action, success=not fail, detail="done", failure_category=category,
            failure_stage=LoopStage.EXECUTE if fail else None,
        ),
        verification=VerificationResult(
            status=VerificationStatus.FAILURE if fail else VerificationStatus.SUCCESS,
            expected_outcome_met=not fail,
            stop_condition_met=False,
            reason="checked",
            failure_type=VerificationFailureType.ACTION_FAILED if fail else None,
            failure_category=category,
            failure_stage=LoopStage.EXECUTE if fail else None,
        ),
        recovery=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="Advance"),
    )


async def _memory_text(store: FileBackedMemoryStore) -> str:
    await bg_writer.flush()
    return store.memory_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure and decay"])
@pytest.mark.parametrize(
    "goal", [_across(SUBGOAL_MAX_CHARS - 1, "g"), f"log in with {VALUE}"], ids=["long goal", "short goal"]
)
async def test_memory_rows_hold_no_secret(tmp_path: Path, goal: str, fail: bool) -> None:
    store = FileBackedMemoryStore(root_dir=tmp_path / "runs")

    written = _record(store, goal, fail=fail)

    text = await _memory_text(store)
    assert written and FRAGMENT not in text
    assert all(FRAGMENT not in (record.subgoal or "") for record in store._load_records())
    if fail:  # the decay rows carry the goal too
        assert any(row["weight"] < 1 and row["subgoal"] for row in map(json.loads, text.splitlines()))


@pytest.mark.asyncio
async def test_a_row_a_mask_made_longer_still_loads(tmp_path: Path) -> None:
    vault.set_secret("short", SHORT)
    store = FileBackedMemoryStore(root_dir=tmp_path / "runs")

    written = _record(store, (SHORT + " ") * 50, target=SHORT * 60)

    text = await _memory_text(store)
    assert SHORT not in text
    rows = FileBackedMemoryStore(root_dir=tmp_path / "runs")._load_records()
    assert len(rows) == len(text.splitlines())
    assert written[-1] in rows
    assert all(len(r.subgoal or "") <= 200 and len(r.target_element_id or "") <= 200 for r in rows)


@pytest.mark.asyncio
async def test_memory_text_is_withheld_when_the_vault_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _unreadable(monkeypatch)
    store = FileBackedMemoryStore(root_dir=tmp_path / "runs")

    written = _record(store, f"log in with {VALUE}")

    assert FRAGMENT not in await _memory_text(store)
    assert written[0].subgoal == secret_text.WITHHELD


@pytest.mark.asyncio
async def test_a_placeholder_survives_in_memory_rows(tmp_path: Path) -> None:
    store = FileBackedMemoryStore(root_dir=tmp_path / "runs")

    written = _record(store, f"type {{{{secret:pw}}}} then {VALUE}")

    assert FRAGMENT not in await _memory_text(store)
    assert written[0].subgoal == "type {{secret:pw}} then [secret]"


def test_a_goal_holding_a_secret_still_matches_its_hints(tmp_path: Path) -> None:
    store = FileBackedMemoryStore(root_dir=tmp_path / "runs")
    goal = f"log in with {VALUE}"
    _record(store, goal)
    for _ in range(2):  # a fuller bucket, which wins unless the goal matches
        _record(store, "another goal", fail=True)

    hints = store.get_hints(
        benchmark="generic_task", page_hint=PageHint.FORM_PAGE, subgoal=goal, recent_failure_category=None, limit=1
    )

    assert [hint.key for hint in hints] == ["successful_action_pattern"]
