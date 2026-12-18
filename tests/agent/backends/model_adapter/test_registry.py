"""Model registry: the shipped src/operon/agent/backends/model_adapter/models.yaml loads, and bad profiles fail loudly."""

from __future__ import annotations

from pathlib import Path

import pytest

from operon.agent.backends.model_adapter.registry import (
    ModelRegistryError,
    load_registry,
    resolve_profile,
)


def test_shipped_registry_loads_every_profile() -> None:
    profiles = load_registry()
    assert {"claude-opus-5-5", "openai-computer-use", "qwen3-vl-32b"} <= set(profiles)
    qwen = profiles["qwen3-vl-32b"]
    assert qwen.adapter == "openai_compat" and qwen.coords == "relative_1000"
    assert qwen.image.resize == "smart" and qwen.image.factor == 32
    assert qwen.pricing.gpu_hour_usd == 2.5
    assert profiles["openai-computer-use"].environments == ("browser", "desktop")


def test_resolve_profile_reads_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_MODEL_PROFILE", "qwen3-vl-32b")
    assert resolve_profile().model == "Qwen/Qwen3-VL-32B-Instruct"


def test_unset_or_unknown_profile_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPERON_MODEL_PROFILE", raising=False)
    with pytest.raises(ModelRegistryError, match="OPERON_MODEL_PROFILE"):
        resolve_profile()
    with pytest.raises(ModelRegistryError, match="unknown model profile 'nope'"):
        resolve_profile("nope")


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_typo_in_a_field_fails_at_load(tmp_path: Path) -> None:
    path = _write(tmp_path, "m:\n  adapter: openai_compat\n  model: x\n  cords: pixels\n")
    with pytest.raises(ModelRegistryError, match="cords"):
        load_registry(path)


def test_native_adapter_rejects_a_text_parser(tmp_path: Path) -> None:
    path = _write(tmp_path, "m:\n  adapter: claude_native\n  model: x\n  parser: ui_tars\n")
    with pytest.raises(ModelRegistryError, match="own action format"):
        load_registry(path)


def test_base_url_comes_from_the_named_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path, "m:\n  adapter: openai_compat\n  model: x\n  base_url_env: MY_URL\n")
    profile = load_registry(path)["m"]
    monkeypatch.delenv("MY_URL", raising=False)
    with pytest.raises(ModelRegistryError, match="MY_URL"):
        profile.resolved_base_url()
    monkeypatch.setenv("MY_URL", "http://gpu:8000/v1/")
    assert profile.resolved_base_url() == "http://gpu:8000/v1"


def test_the_default_registry_ships_inside_the_package() -> None:
    from operon.agent.backends.model_adapter.registry import registry_path

    assert registry_path().parent.name == "model_adapter" and registry_path().name == "models.yaml"
    assert registry_path().is_file()


def test_gemini_native_adapter_is_rejected_at_validation() -> None:
    from operon.agent.backends.model_adapter.registry import ModelProfile

    with pytest.raises(ValueError, match="gemini_native is not available"):
        ModelProfile(name="g", adapter="gemini_native", model="gemini-x")


def test_kan_361_newest_models_are_profiles() -> None:
    profiles = load_registry()
    assert (profiles["claude-fable-5-2"].adapter, profiles["claude-fable-5-2"].model) == ("claude_native", "claude-fable-5-2")
    for name in ("gpt-6.2-sol", "gpt-6.3-astra"):
        assert (profiles[name].adapter, profiles[name].model) == ("openai_native", name)
        assert profiles[name].image == profiles["openai-computer-use"].image
    # The old profile keeps its model so old reports and cells keep their meaning.
    assert profiles["openai-computer-use"].model == "gpt-6.1-sol"
    assert profiles["gpt-6.3-astra"].pricing.output_per_mtok == 40.0


def test_every_closed_model_profile_is_priced_and_claude_models_are_in_the_cost_cap_table() -> None:
    from operon.models.catalog import catalog

    for name, profile in load_registry().items():
        if profile.adapter in ("claude_native", "openai_native"):
            assert profile.pricing.input_per_mtok and profile.pricing.output_per_mtok, name
        if profile.adapter == "claude_native":
            assert profile.model in catalog().anthropic_prices, f"{name}: the run cost cap would count {profile.model} as $0"
