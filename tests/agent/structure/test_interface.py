import asyncio

import pytest

from operon.agent.structure import (
    ACT_ON_CONTROLS,
    READ_CONTROLS,
    STRUCTURE_TOOL_NAMES,
    function_declarations,
    structure_enabled,
)
from operon.agent.structure.backend import OPS, RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.agent.structure.registry import backend_of
from operon.core.paths import prompts_dir


def test_declarations_are_valid_dicts_with_the_right_names() -> None:
    decls = function_declarations()
    assert [d["name"] for d in decls] == list(STRUCTURE_TOOL_NAMES) == [READ_CONTROLS, ACT_ON_CONTROLS]
    read, act = decls
    assert read["parameters"]["properties"]["max_controls"]["type"] == "integer"
    assert "required" not in read["parameters"]
    assert act["parameters"]["required"] == ["actions"]
    item = act["parameters"]["properties"]["actions"]["items"]
    assert item["properties"]["op"]["enum"] == list(OPS)
    assert item["required"] == ["id", "op"]


def test_skill_notes_exist() -> None:
    for name in STRUCTURE_TOOL_NAMES:
        assert (prompts_dir() / "tools" / f"{name}.md").read_text(encoding="utf-8").strip()


def test_structure_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    assert structure_enabled() is False


@pytest.mark.parametrize("value", ["on", "true", "1"])
def test_structure_turns_on(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("OPERON_STRUCTURE", value)
    assert structure_enabled() is True
    assert structure_enabled(value) is True


def test_structure_enabled_off_values() -> None:
    assert not structure_enabled("off") and not structure_enabled("")


def test_fake_backend_reads_acts_and_fails() -> None:
    ok = RawControl("h1", "button", "OK")
    bad = RawControl("h2", "textbox", "Name")
    fake = FakeStructureBackend([ok, bad], window="w1")
    fake.fail("h2")

    async def run() -> None:
        snap = await fake.read()
        assert snap.window == "w1" and snap.controls == (ok, bad)
        assert (await fake.act(ok, "click", None)).ok
        res = await fake.act(bad, "type", "x")
        assert not res.ok and res.note
        fake.window = "w2"
        assert (await fake.read()).window == "w2"

    asyncio.run(run())
    assert fake.acts == [(ok, "click", None), (bad, "type", "x")]


def test_backend_of() -> None:
    class Has:
        structure_backend = FakeStructureBackend()

    assert backend_of(Has()) is Has.structure_backend
    assert backend_of(object()) is None
