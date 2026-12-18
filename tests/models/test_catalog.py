"""KAN-377: models.yaml is the one catalog; these pin that moving to it changed no price, id, label or default."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from operon.agent.backends.model_adapter import registry
from operon.agent.backends.model_adapter.registry import (
    ModelRegistryError,
    load_catalog,
    load_registry,
)
from operon.models import catalog as catalog_module
from operon.models.catalog import (
    catalog,
    dashboard_js_text,
    osworld_json_text,
    stale_files,
)
from operon.models.usage import ModelProvider, estimate_usage_cost

REPO = Path(__file__).resolve().parents[2]
PACKAGED_PATH = catalog_module.PACKAGED_REGISTRY

# Copied from main (src/operon/models/usage.py before KAN-377): (input, output, cache read) per million tokens.
OLD_ANTHROPIC_PRICES = {
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-fable-5-1": (10.0, 50.0, 0.25),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.20),
    "claude-sonnet-5": (2.0, 10.0, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
OLD_GEMINI_PRICES = {
    "gemini-4-carbon": (4.00, 20.00, 0.20),
    "gemini-3.8-flash": (0.75, 3.75, 0.075),
    "gemini-3.5-flash": (1.50, 9.00, 0.15),
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03),
    "gemini-3-flash-preview": (0.50, 3.00, 0.05),
    "gemini-2.5-flash": (0.30, 2.50, 0.03),
    "gemini-2.5-computer-use-preview-10-2025": (1.25, 10.00, 0.125),
}
# Copied from main (evals/osworld.py and dashboard/app.js).
OLD_MODEL_LABELS = {
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-fable-5-2": "Claude Fable 5.2",
    "openai-computer-use": "GPT computer use",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "gpt-6.3-astra": "GPT-6.3 Astra",
}
OLD_GEMINI_MODELS = {
    "gemini-3.5-flash": "Gemini 3.5 Flash",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-4-carbon": "Gemini 4 Carbon",
}
OLD_PROFILE_NAMES = {
    "claude-sonnet-5-5": "Claude Sonnet 5.5", "claude-opus-5-5": "Claude Opus 5.5", "claude-fable-5-2": "Claude Fable 5.2",
    "openai-computer-use": "GPT", "gpt-6.2-sol": "GPT-6.2 Sol", "gpt-6.3-astra": "GPT-6.3 Astra",
}
OLD_GEMINI_NAMES = {"gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-4-carbon": "Gemini 4 Carbon"}


def test_the_catalog_prices_equal_the_old_tables() -> None:
    cat = catalog()
    assert cat.anthropic_prices == OLD_ANTHROPIC_PRICES
    assert cat.gemini_prices == OLD_GEMINI_PRICES


@pytest.mark.parametrize(("provider", "table"), [("anthropic", OLD_ANTHROPIC_PRICES), ("gemini", OLD_GEMINI_PRICES)])
def test_estimate_usage_cost_uses_every_old_price(provider: ModelProvider, table: dict[str, tuple[float, float, float]]) -> None:
    for model, (rate_in, rate_out, rate_cache) in table.items():
        plain = estimate_usage_cost(provider=provider, model=model, input_tokens=1_000_000, output_tokens=1_000_000)
        assert plain[2] == pytest.approx(rate_in + rate_out)
        cached = estimate_usage_cost(provider=provider, model=model, input_tokens=1_000_000, output_tokens=0,
                                     cache_read_input_tokens=1_000_000)
        if provider == "anthropic":  # input_tokens excludes the cache reads
            assert cached[0] == pytest.approx(rate_in + rate_cache)
        else:  # the prompt count includes them
            assert cached[0] == pytest.approx(rate_cache)


def test_osworld_labels_names_and_default_equal_main() -> None:
    cat = catalog()
    assert list(cat.osworld_profiles.items()) == list(OLD_MODEL_LABELS.items())
    assert list(cat.osworld_gemini.items()) == list(OLD_GEMINI_MODELS.items())
    assert cat.default_gemini == "gemini-3.5-flash"
    assert list(cat.dashboard_profiles.items()) == list(OLD_PROFILE_NAMES.items())
    from evals import osworld

    assert list(osworld.MODEL_LABELS.items()) == list(OLD_MODEL_LABELS.items())
    assert list(osworld.GEMINI_MODELS.items()) == list(OLD_GEMINI_MODELS.items())
    assert osworld.DEFAULT_GEMINI_MODEL == "gemini-3.5-flash"
    assert osworld.GEMINI_LABELS == {"gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-4-carbon": "Gemini 4 Carbon"}


def test_the_dashboard_file_has_the_old_names() -> None:
    text = (REPO / "dashboard" / "models.js").read_text(encoding="utf-8")
    for name, old in (("PROFILE_NAMES", OLD_PROFILE_NAMES), ("GEMINI_NAMES", OLD_GEMINI_NAMES)):
        body = re.search(rf"^const {name} = (\{{.*?\n\}});\n", text, re.M | re.S)
        assert body, name
        parsed = json.loads(re.sub(r",\s*\}$", "}", body.group(1)))
        assert list(parsed.items()) == list(old.items())


def test_the_generated_files_are_up_to_date() -> None:
    stale = stale_files()
    assert not stale, f"stale: {[p.name for p in stale]}; run python -m operon.models.catalog --write"
    assert osworld_json_text() == (REPO / "evals" / "osworld_models.json").read_text(encoding="utf-8")
    assert dashboard_js_text() == (REPO / "dashboard" / "models.js").read_text(encoding="utf-8")


def test_check_exits_1_and_names_the_fix_when_a_file_is_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(catalog_module, "OSWORLD_JSON", tmp_path / "osworld_models.json")
    monkeypatch.setattr(catalog_module, "DASHBOARD_JS", tmp_path / "models.js")
    monkeypatch.setattr(catalog_module, "REPO_ROOT", tmp_path)
    assert catalog_module.main(["--check"]) == 1
    assert "run python -m operon.models.catalog --write" in capsys.readouterr().err
    assert catalog_module.main(["--write"]) == 0
    assert catalog_module.main(["--check"]) == 0
    assert (tmp_path / "models.js").read_bytes().endswith(b"\n") and b"\r" not in (tmp_path / "models.js").read_bytes()


def test_the_check_command_passes_on_this_checkout() -> None:
    done = subprocess.run([sys.executable, "-m", "operon.models.catalog", "--check"], capture_output=True, text=True,
                          encoding="utf-8", cwd=REPO, stdin=subprocess.DEVNULL, timeout=120)
    assert done.returncode == 0, done.stderr


def test_every_claude_profile_is_priced_for_the_cost_cap() -> None:
    for name, profile in load_registry().items():
        if profile.adapter == "claude_native":
            assert profile.model in catalog().anthropic_prices, f"{name}: the run cost cap would count {profile.model} as $0"


def test_every_osworld_profile_is_a_registry_profile_with_a_label() -> None:
    profiles = load_registry()
    assert set(catalog().osworld_profiles) <= set(profiles)
    assert all(profiles[name].label for name in catalog().osworld_profiles)


def test_a_custom_registry_neither_needs_a_catalog_nor_moves_the_cost_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "models.yaml"
    custom.write_text(yaml.safe_dump({"mine": {"adapter": "openai_compat", "model": "x/y", "pricing": {"gpu_hour_usd": 1.0}}}),
                      encoding="utf-8")
    assert list(load_registry(custom)) == ["mine"] and load_catalog(custom) == {}
    monkeypatch.setenv("OPERON_MODEL_REGISTRY", str(custom))
    assert estimate_usage_cost(provider="anthropic", model="claude-opus-5-5", input_tokens=1_000_000,
                               output_tokens=0)[2] == pytest.approx(4.0)


def _write(tmp_path: Path, body: dict) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    registry._load.cache_clear()
    registry._load_catalog.cache_clear()
    return path


GEMINI = {"provider": "gemini", "label": "G", "osworld": True, "osworld_default": True,
          "pricing": {"input_per_mtok": 1, "output_per_mtok": 2, "cached_input_per_mtok": 0.1}}


def test_a_model_priced_by_a_profile_and_the_catalog_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, {
        "p": {"adapter": "claude_native", "model": "claude-x", "pricing": {"input_per_mtok": 1, "output_per_mtok": 2}},
        "catalog": {"claude-x": {"provider": "anthropic", "pricing": GEMINI["pricing"]}},
    })
    with pytest.raises(ModelRegistryError, match="priced twice"):
        load_registry(path)


def test_exactly_one_osworld_default_and_it_is_gemini(tmp_path: Path) -> None:
    two = {"catalog": {"a": GEMINI, "b": GEMINI}}
    with pytest.raises(ModelRegistryError, match="exactly one"):
        load_registry(_write(tmp_path, two))
    none = {"catalog": {"a": {**GEMINI, "osworld_default": False}}}
    with pytest.raises(ModelRegistryError, match="exactly one"):
        load_registry(_write(tmp_path, none))
    claude = {"catalog": {"a": {**GEMINI, "provider": "anthropic"}}}
    with pytest.raises(ModelRegistryError, match="gemini"):
        load_registry(_write(tmp_path, claude))


def test_a_catalog_entry_with_an_unknown_field_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ModelRegistryError, match="invalid"):
        load_registry(_write(tmp_path, {"catalog": {"a": {**GEMINI, "colour": "red"}}}))


def test_the_catalog_default_gemini_is_the_settings_default() -> None:
    """KAN-377: the OSWorld runner's default model and the Settings defaults it relies on must move together."""
    from evals import osworld
    from operon.core.settings import Settings

    defaults = Settings.from_env({})
    assert catalog().default_gemini == defaults.desktop_model == defaults.gemini_model
    assert osworld.DEFAULT_GEMINI_MODEL == catalog().default_gemini
    # The done check and the planner defaults the runner pins (KAN-373) are priced models too.
    assert osworld.DONE_CHECK_MODEL in catalog().gemini_prices and osworld.PLANNER_MODEL in catalog().gemini_prices


def test_dashboard_families_named_in_app_js_are_model_labels() -> None:
    """KAN-377: app.js keys FIXED_SLOTS and RUN_PLAN by display name; renaming a label in models.yaml must fail here."""
    app = (REPO / "dashboard" / "app.js").read_text(encoding="utf-8")
    slots = re.search(r"^const FIXED_SLOTS = \{(.*?)\};", app, re.M | re.S)
    plan = re.search(r"^const RUN_PLAN = \[(.*?)\n\];", app, re.M | re.S)
    assert slots and plan
    families = set(re.findall(r'^\s*\{ family: "([^"]+)"', plan.group(1), re.M))
    families |= {key.split(" · ")[0] for key in re.findall(r'"([^"]+)":\s*\d', slots.group(1))}
    others = {name for name in families if name != "Gemini"}
    assert others, "expected the non-Gemini families to be found in app.js"
    shown = set(catalog().dashboard_profiles.values())
    assert others <= shown, f"app.js names {sorted(others - shown)}, which no label in models.yaml gives; update app.js"


@pytest.mark.parametrize("module", ["operon.models.usage", "operon.models.logs", "operon.models.catalog", "evals.live_bench"])
def test_a_fresh_interpreter_imports_the_cost_modules_first(module: str) -> None:
    """KAN-377: the registry's package imports operon.models.usage, so usage must not need the catalog's registry at load."""
    code = (
        "import sys; sys.path[:0] = ['src', '.']; "
        f"import {module}; "
        "assert not [m for m in sys.modules if m == 'operon.agent' or m.startswith('operon.agent.')], 'pulled in operon.agent'"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, encoding="utf-8", cwd=REPO,
                          stdin=subprocess.DEVNULL, timeout=120)
    if module == "evals.live_bench":  # it imports the agent for its own reasons; only the import itself must work
        code = f"import sys; sys.path[:0] = ['src', '.']; import {module}"
        done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, encoding="utf-8", cwd=REPO,
                              stdin=subprocess.DEVNULL, timeout=120)
    assert done.returncode == 0, done.stderr


def test_ids_are_compared_in_lower_case(tmp_path: Path) -> None:
    profile = {"adapter": "claude_native", "model": "Claude-X", "pricing": {"input_per_mtok": 1, "output_per_mtok": 2}}
    entry = {"provider": "anthropic", "pricing": GEMINI["pricing"]}
    with pytest.raises(ModelRegistryError, match="priced twice"):
        load_registry(_write(tmp_path, {"p": profile, "catalog": {"claude-x": entry}}))
    with pytest.raises(ModelRegistryError, match="differ only by case"):
        load_registry(_write(tmp_path, {"catalog": {"claude-y": entry, "Claude-Y": entry}}))


def test_a_catalog_with_no_osworld_default_is_a_clear_error(tmp_path: Path) -> None:
    from operon.models.catalog import build_catalog

    path = _write(tmp_path, {"catalog": {"a": {"provider": "gemini", "pricing": GEMINI["pricing"]}}})
    with pytest.raises(ModelRegistryError, match="osworld_default"):
        build_catalog(path)
    assert build_catalog(PACKAGED_PATH).default_gemini == "gemini-3.5-flash"
