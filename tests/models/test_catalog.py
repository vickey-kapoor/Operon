"""KAN-377: models.yaml is the one catalog; these pin that moving to it changed no price, id, label or default."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, cast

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
# KAN-510: gemini-3.5-flash is an alias of gemini-3.6-flash since Google routes it there, so its price moved on purpose.
OLD_GEMINI_PRICES = {
    "gemini-4-carbon": (4.00, 20.00, 0.20),
    "gemini-3.8-flash": (0.75, 3.75, 0.075),
    "gemini-3.6-flash": (0.75, 3.75, 0.075),
    "gemini-3.5-flash": (0.75, 3.75, 0.075),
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
    "gemini-3.6-flash": "Gemini 3.6 Flash",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-4-carbon": "Gemini 4 Carbon",
}
OLD_PROFILE_NAMES = {
    "claude-sonnet-5-5": "Claude Sonnet 5.5", "claude-opus-5-5": "Claude Opus 5.5", "claude-fable-5-2": "Claude Fable 5.2",
    "openai-computer-use": "GPT", "gpt-6.2-sol": "GPT-6.2 Sol", "gpt-6.3-astra": "GPT-6.3 Astra",
}
OLD_GEMINI_NAMES = {"gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-4-carbon": "Gemini 4 Carbon"}


def _keeps(old: Mapping[str, object], new: Mapping[str, object], *, ordered: bool = True) -> None:
    """Every old entry is still there with the same value and in the same relative order. New entries are allowed, so
    adding a model is one models.yaml edit plus --write; changing an old value still needs this test edited on purpose."""
    for key, value in old.items():
        assert key in new, f"{key} is gone from the catalog"
        assert new[key] == value, f"{key}: {new[key]!r}, was {value!r}"
    if ordered:  # lists and error messages keep the order; a price table has none
        assert [k for k in new if k in old] == list(old), "the old entries changed their order"


def test_the_catalog_prices_keep_the_old_tables() -> None:
    cat = catalog()  # the list price before any dated change
    _keeps(OLD_ANTHROPIC_PRICES, cat.anthropic_prices, ordered=False)
    _keeps(OLD_GEMINI_PRICES, cat.gemini_prices, ordered=False)


@pytest.mark.parametrize(("provider", "table"), [("anthropic", OLD_ANTHROPIC_PRICES), ("gemini", OLD_GEMINI_PRICES)])
def test_estimate_usage_cost_uses_every_old_price(provider: ModelProvider, table: dict[str, tuple[float, float, float]]) -> None:
    # 50k input plus 50k cached stays within Claude Haiku 5.5's lower price tier (KAN-546).
    for model, rates in table.items():
        rate_in, rate_out, rate_cache = (rate / 20 for rate in rates)
        plain = estimate_usage_cost(provider=provider, model=model, input_tokens=50_000, output_tokens=50_000,
                                    on=date(2026, 12, 31))
        assert plain[2] == pytest.approx(rate_in + rate_out)
        cached = estimate_usage_cost(provider=provider, model=model, input_tokens=50_000, output_tokens=0,
                                     cache_read_input_tokens=50_000, on=date(2026, 12, 31))
        if provider == "anthropic":  # input_tokens excludes the cache reads
            assert cached[0] == pytest.approx(rate_in + rate_cache)
        else:  # the prompt count includes them
            assert cached[0] == pytest.approx(rate_cache)


def test_osworld_labels_names_and_default_keep_main() -> None:
    cat = catalog()
    _keeps(OLD_MODEL_LABELS, cat.osworld_profiles)
    _keeps(OLD_GEMINI_MODELS, cat.osworld_gemini)
    assert cat.default_gemini == "gemini-3.5-flash-lite"
    _keeps(OLD_PROFILE_NAMES, cat.dashboard_profiles)
    from evals import bench_runner

    _keeps(OLD_MODEL_LABELS, bench_runner.MODEL_LABELS)
    _keeps(OLD_GEMINI_MODELS, bench_runner.GEMINI_MODELS)
    assert bench_runner.DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    _keeps(OLD_GEMINI_NAMES, bench_runner.GEMINI_LABELS)


def test_the_dashboard_file_has_the_old_names() -> None:
    text = (REPO / "dashboard" / "models.js").read_text(encoding="utf-8")
    for name, old in (("PROFILE_NAMES", OLD_PROFILE_NAMES), ("GEMINI_NAMES", OLD_GEMINI_NAMES)):
        body = re.search(rf"^const {name} = (\{{.*?\n\}});\n", text, re.M | re.S)
        assert body, name
        parsed = json.loads(re.sub(r",\s*\}$", "}", body.group(1)))
        _keeps(old, parsed)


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
    from evals import bench_runner
    from operon.core.settings import Settings

    defaults = Settings.from_env({})
    assert catalog().default_gemini == defaults.desktop_model == defaults.gemini_model
    assert bench_runner.DEFAULT_GEMINI_MODEL == catalog().default_gemini
    # The done check and the planner defaults the runner pins (KAN-373) are priced models too.
    assert bench_runner.DONE_CHECK_MODEL in catalog().gemini_prices and bench_runner.PLANNER_MODEL in catalog().gemini_prices


def test_dashboard_families_named_in_app_js_are_model_labels() -> None:
    """KAN-377: app.js names the models it lists as not run yet; each must be a model models.yaml knows, under the
    same label, or a model that did run would also be listed as not run."""
    app = (REPO / "dashboard" / "app.js").read_text(encoding="utf-8")
    listed = re.search(r"^const COMPARE_MODELS = \[(.*?)\];", app, re.M | re.S)
    assert listed
    names = re.findall(r'"([^"]+)"', listed.group(1))
    assert names
    models = (REPO / "src" / "operon" / "agent" / "backends" / "model_adapter" / "models.yaml").read_text(encoding="utf-8")
    labels = catalog().dashboard_profiles
    for name in names:
        model = name.lower().replace(" ", "-")
        if model.startswith("claude-"):
            model = model.replace(".", "-")
        assert re.search(rf"(?<![\w.-]){re.escape(model)}(?![\w.-])", models), f"app.js lists {name}: no {model} in models.yaml"
        assert labels.get(model, name) == name, f"app.js lists {name}, models.yaml labels {model} {labels[model]}"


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
    with pytest.raises(ModelRegistryError, match=r"twice \(ids are compared as lower-case text\)"):
        load_registry(_write(tmp_path, {"catalog": {"claude-y": entry, "Claude-Y": entry}}))


def test_a_catalog_with_no_osworld_default_is_a_clear_error(tmp_path: Path) -> None:
    from operon.models.catalog import build_catalog

    path = _write(tmp_path, {"catalog": {"a": {"provider": "gemini", "pricing": GEMINI["pricing"]}}})
    with pytest.raises(ModelRegistryError, match="osworld_default"):
        build_catalog(path)
    assert build_catalog(PACKAGED_PATH).default_gemini == "gemini-3.5-flash-lite"


def test_a_repeated_key_in_models_yaml_is_refused(tmp_path: Path) -> None:
    top = tmp_path / "top.yaml"
    top.write_text("a:\n  adapter: claude_native\n  model: m\na:\n  adapter: claude_native\n  model: n\n", encoding="utf-8")
    with pytest.raises(ModelRegistryError, match=rf"{re.escape(str(top))}.*duplicate key 'a'"):
        load_registry(top)
    inner = tmp_path / "inner.yaml"
    inner.write_text("catalog:\n  x: {provider: gemini, pricing: {input_per_mtok: 1, output_per_mtok: 1, cached_input_per_mtok: 1}}\n"
                     "  x: {provider: gemini, pricing: {input_per_mtok: 2, output_per_mtok: 1, cached_input_per_mtok: 1}}\n",
                     encoding="utf-8")
    with pytest.raises(ModelRegistryError, match=rf"{re.escape(str(inner))}.*duplicate key 'x'"):
        load_catalog(inner)


def test_two_claude_profiles_with_one_model_and_different_prices_are_refused(tmp_path: Path) -> None:
    from operon.models.catalog import build_catalog

    def profile(price: float) -> dict:
        return {"adapter": "claude_native", "model": "claude-x",
                "pricing": {"input_per_mtok": price, "output_per_mtok": 2, "cached_input_per_mtok": 0.1}}

    other = {"adapter": "claude_native", "model": "CLAUDE-X",
             "pricing": {"input_per_mtok": 9, "output_per_mtok": 2, "cached_input_per_mtok": 0.1}}
    with pytest.raises(ModelRegistryError, match="priced differently"):
        build_catalog(_write(tmp_path, {"a": profile(1), "b": other, "catalog": {"g": GEMINI}}))


def test_two_profiles_of_one_model_with_different_write_prices_are_refused(tmp_path: Path) -> None:
    from operon.models.catalog import build_catalog

    def profile(write: float) -> dict:
        return {"adapter": "openai_native", "model": "gpt-x",
                "pricing": {"input_per_mtok": 1, "output_per_mtok": 2, "cache_write_per_mtok": write}}

    with pytest.raises(ModelRegistryError, match="priced differently"):
        build_catalog(_write(tmp_path, {"a": profile(1.25), "b": profile(2), "catalog": {"g": GEMINI}}))


@pytest.mark.parametrize("adapter", ["claude_native", "openai_compat"])
def test_a_write_price_no_transport_reads_is_refused(tmp_path: Path, adapter: str) -> None:
    profile = {"adapter": adapter, "model": "x", "pricing": {"input_per_mtok": 1, "cache_write_per_mtok": 2}}
    with pytest.raises(ModelRegistryError, match="does not read cache_write_per_mtok"):
        load_registry(_write(tmp_path, {"p": profile}))


def test_only_claude_profiles_share_the_catalog_price_table(tmp_path: Path) -> None:
    openai = {"adapter": "openai_native", "model": "gemini-x", "pricing": {"input_per_mtok": 1, "output_per_mtok": 2}}
    entry = {"provider": "gemini", "pricing": GEMINI["pricing"]}
    assert "p" in load_registry(_write(tmp_path, {"p": openai, "catalog": {"gemini-x": entry}}))


def test_only_a_gemini_catalog_entry_can_be_osworld(tmp_path: Path) -> None:
    claude = {"provider": "anthropic", "label": "C", "pricing": GEMINI["pricing"]}
    with pytest.raises(ModelRegistryError, match="only a gemini"):
        load_registry(_write(tmp_path, {"catalog": {"c": {**claude, "osworld": True}}}))
    with pytest.raises(ModelRegistryError, match="only a gemini"):
        load_registry(_write(tmp_path, {"catalog": {"c": {**claude, "osworld_default": True}}}))


def test_a_profile_named_catalog_gets_a_clear_error(tmp_path: Path) -> None:
    body = {"catalog": {"adapter": "openai_compat", "model": "x/y", "pricing": {"gpu_hour_usd": 1.0}}}
    with pytest.raises(ModelRegistryError, match="reserved for the price catalog"):
        load_registry(_write(tmp_path, body))


def test_the_catalog_is_read_only() -> None:
    with pytest.raises(TypeError):
        cast(Any, catalog().gemini_prices)["x"] = (1.0, 1.0, 1.0)


def test_write_and_check_outside_a_checkout_exit_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(catalog_module, "OSWORLD_JSON", tmp_path / "evals" / "osworld_models.json")
    monkeypatch.setattr(catalog_module, "DASHBOARD_JS", tmp_path / "dashboard" / "models.js")
    for flag in ("--write", "--check"):
        assert catalog_module.main([flag]) == 2
        assert "run from an Operon repo checkout" in capsys.readouterr().err


MERGED = """
base: &base
  adapter: openai_native
  model: gpt-x
  image: &img {resize: long_edge, max_long_edge: 1280, format: png}
  pricing: {input_per_mtok: 1, output_per_mtok: 2}
child:
  <<: *base
  model: gpt-y
  image: {<<: *img, max_long_edge: 640}
"""


def test_yaml_merge_keys_still_load_and_an_explicit_key_overrides(tmp_path: Path) -> None:
    path = tmp_path / "merge.yaml"
    path.write_text(MERGED, encoding="utf-8")
    profiles = load_registry(path)
    assert profiles["child"].adapter == "openai_native" and profiles["child"].pricing.output_per_mtok == 2  # inherited
    assert profiles["child"].model == "gpt-y" and profiles["base"].model == "gpt-x"  # explicit key wins
    assert profiles["child"].image.max_long_edge == 640 and profiles["child"].image.format == "png"


def test_a_duplicate_explicit_key_next_to_a_merge_key_is_still_refused(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text(MERGED + "  model: gpt-z\n", encoding="utf-8")
    with pytest.raises(ModelRegistryError, match=rf"{re.escape(str(path))}.*duplicate key 'model'"):
        load_registry(path)


def test_two_merge_keys_in_one_mapping_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "two_merges.yaml"
    path.write_text(MERGED + "  <<: *base\n", encoding="utf-8")
    with pytest.raises(ModelRegistryError, match=rf"{re.escape(str(path))}.*duplicate key '<<'"):
        load_registry(path)


def test_the_list_form_merges_several_anchors(tmp_path: Path) -> None:
    path = tmp_path / "list_merge.yaml"
    path.write_text(MERGED + "other:\n  <<: [*base]\n  model: gpt-w\n", encoding="utf-8")
    assert load_registry(path)["other"].pricing.output_per_mtok == 2


def test_an_inline_merged_anchor_used_again_later_still_loads(tmp_path: Path) -> None:
    """Codex on d1d98d0: SafeLoader flattens an anchored mapping in place while building the first user, so a later
    alias of it must not be read as having duplicate keys."""
    path = tmp_path / "inline_anchor.yaml"
    path.write_text(
        "child: {<<: &base {<<: &root {adapter: openai_native, model: x, pricing: {input_per_mtok: 1, output_per_mtok: 2}},"
        " model: y}, model: z}\nbase: *base\nroot: *root\n",
        encoding="utf-8",
    )
    profiles = load_registry(path)
    assert (profiles["child"].model, profiles["base"].model, profiles["root"].model) == ("z", "y", "x")


def test_two_keys_that_name_the_same_profile_are_refused(tmp_path: Path) -> None:
    """Fable on 06925dd: `1:` and `'1':` are two YAML keys, so the duplicate-key check let both through, and the
    profile name (their text) silently kept the last."""
    path = tmp_path / "same_name.yaml"
    body = "{adapter: openai_native, model: m, pricing: {input_per_mtok: 1, output_per_mtok: 2}}"
    path.write_text(f"1: {body}\n'1': {body}\n", encoding="utf-8")
    with pytest.raises(ModelRegistryError, match="profile '1' is listed twice"):
        load_registry(path)


OLD_FLASH, NEW_FLASH = "gemini-3.5-flash", "gemini-3.6-flash"
FLASH_2026 = (0.75, 3.75, 0.075)
FLASH_2027 = (1.50, 7.50, 0.15)


def test_the_old_flash_id_is_an_alias_with_its_targets_price_on_every_date() -> None:
    cat = catalog()
    assert dict(cat.gemini_aliases) == {OLD_FLASH: NEW_FLASH}
    for model in (OLD_FLASH, NEW_FLASH):
        assert cat.price("gemini", model, date(2026, 12, 31)) == FLASH_2026, model
        assert cat.price("gemini", model, date(2027, 1, 1)) == FLASH_2027, model
        assert cat.price("gemini", model, date(2028, 6, 1)) == FLASH_2027, model
    # A different real model, not an alias.
    assert cat.price("gemini", "gemini-3.5-flash-lite", date(2027, 1, 1)) == (0.30, 2.50, 0.03)
    # The runner and the dashboard: the alias is not a model to pick, and old saved reports stay "Gemini".
    assert OLD_FLASH not in cat.osworld_gemini
    assert f'"{NEW_FLASH}"' not in dashboard_js_text() and f'"{OLD_FLASH}"' not in dashboard_js_text()
    assert json.loads(osworld_json_text())["gemini_aliases"] == {OLD_FLASH: NEW_FLASH}


PRICE = {"input_per_mtok": 1, "output_per_mtok": 2, "cached_input_per_mtok": 0.1}
ALIAS = {"provider": "gemini", "alias_of": "a"}


@pytest.mark.parametrize(("entries", "message"), [
    ({"b": ALIAS}, "unknown model"),
    ({"a": GEMINI, "b": ALIAS, "c": {"provider": "gemini", "alias_of": "b"}}, "is itself an alias"),
    ({"a": GEMINI, "b": {"provider": "anthropic", "alias_of": "a"}}, "same provider"),
    ({"a": GEMINI, "b": {**ALIAS, "pricing": PRICE}}, "an alias has no pricing"),
    ({"a": GEMINI, "b": {**ALIAS, "price_change": {"from": date(2027, 1, 1), "pricing": PRICE}}}, "an alias has no pricing"),
    ({"a": GEMINI, "b": {**ALIAS, "label": "B", "osworld": True}}, "an alias has no pricing"),
    ({"a": GEMINI, "b": {"provider": "gemini"}}, "needs pricing"),
    ({"a": {**GEMINI, "price_change": {"from": "2027-01-01", "pricing": PRICE}}}, "invalid"),
    ({"a": {**GEMINI, "price_change": {"from": 2027, "pricing": PRICE}}}, "invalid"),
    ({"a": {**GEMINI, "price_change": {"pricing": PRICE}}}, "invalid"),
    ({"a": {**GEMINI, "price_change": {"from": date(2027, 1, 1)}}}, "invalid"),
    ({"a": {**GEMINI, "price_change": {"from": date(2027, 1, 1), "pricing": PRICE, "until": 1}}}, "invalid"),
])
def test_a_wrong_alias_or_price_change_is_refused(tmp_path: Path, entries: dict, message: str) -> None:
    with pytest.raises(ModelRegistryError, match=message):
        load_catalog(_write(tmp_path, {"catalog": entries}))



def test_every_generated_file_is_checked_out_with_lf_endings() -> None:
    """stale_files() compares bytes, so a CRLF checkout on Windows would call a generated file stale."""
    lines = (REPO / ".gitattributes").read_text(encoding="utf-8").splitlines()
    for path in catalog_module.generated_files():
        assert f"{path.relative_to(REPO).as_posix()} text eol=lf" in lines


def test_the_grader_model_is_priced_from_the_catalog() -> None:
    """KAN-543: GPT-6 Luna is not a profile, so its list price is a catalog entry that reaches model_prices.json."""
    cat = catalog()
    assert cat.profile_prices["gpt-6-luna"] == (0.10, 0.50, 0.01) and cat.profile_write_prices["gpt-6-luna"] == 0.125
    assert "gpt-6-luna" not in {*cat.anthropic_prices, *cat.gemini_prices}
