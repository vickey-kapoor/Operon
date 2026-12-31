"""Model registry: ``models.yaml`` next to this module (or ``$OPERON_MODEL_REGISTRY``).

Each top-level key is a profile name; its value says how Operon talks to that model.
The one reserved key, ``catalog``, is not a profile: it lists priced models that are not profiles (KAN-377).
A typo in a key fails loudly at load time rather than silently using a default.
"""

from __future__ import annotations

import os
from collections.abc import Hashable
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from operon.core.settings import get_settings

# Env vars an ``openai_compat`` profile reads unless it names others.
DEFAULT_BASE_URL_ENV = "OPENWEIGHT_BASE_URL"
DEFAULT_API_KEY_ENV = "OPENWEIGHT_API_KEY"

Adapter = Literal["openai_compat", "claude_native", "gemini_native", "openai_native"]
Parser = Literal["neutral_tools", "ui_tars", "opencua", "native"]
CoordSpace = Literal["pixels", "relative_1000", "normalized"]
Environment = Literal["browser", "desktop"]

# The one top-level key of models.yaml that is not a profile (KAN-377).
CATALOG_KEY = "catalog"

# Adapters whose actions come from Operon's existing native backends; their profile
# only picks the model, so format, coordinates and images are the backend's own.
NATIVE_ADAPTERS = frozenset({"claude_native", "gemini_native", "openai_native"})


class ModelRegistryError(ValueError):
    """The registry file or a profile in it is invalid, or a profile is unknown."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ImageRule(_Strict):
    """How a screenshot is resized before it is sent.

    ``long_edge``: scale down so the longer side is at most ``max_long_edge`` px.
    ``smart``: Qwen-VL style ``smart_resize``, both sides rounded to multiples of
    ``factor`` (28 for Qwen2.5-VL and UI-TARS, 32 for Qwen3-VL) with the pixel count
    kept between ``min_pixels`` and ``max_pixels``."""

    resize: Literal["long_edge", "smart"] = "long_edge"
    max_long_edge: int = Field(default=1280, ge=64)
    factor: int = Field(default=28, ge=1)
    min_pixels: int = Field(default=3136, ge=784)
    max_pixels: int = Field(default=1_003_520, ge=784)
    format: Literal["jpeg", "png"] = "jpeg"


class LongContextPricing(_Strict):
    """The rates of a request whose whole prompt (cached and stored tokens too) is above ``above_input_tokens``."""

    above_input_tokens: int = Field(ge=1)
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    cached_input_per_mtok: float = Field(ge=0)
    cache_write_per_mtok: float | None = Field(default=None, ge=0)  # openai_native only


class Pricing(_Strict):
    """List prices for cost reports: per million tokens, or per GPU hour when self-hosted."""

    input_per_mtok: float | None = Field(default=None, ge=0)
    output_per_mtok: float | None = Field(default=None, ge=0)
    # Cached input tokens (prompt-cache hits); left out, they bill at input_per_mtok.
    cached_input_per_mtok: float | None = Field(default=None, ge=0)
    # Input tokens stored in the prompt cache (openai_native: cache writes, part of the input count); left out, they
    # bill at input_per_mtok. Claude's write price is a fixed multiple of its input price (operon.models.usage).
    cache_write_per_mtok: float | None = Field(default=None, ge=0)
    gpu_hour_usd: float | None = Field(default=None, ge=0)
    long_context: LongContextPricing | None = None

    def for_request(self, prompt_tokens: int | None) -> Pricing:
        """The rates of one request with this many prompt tokens. A tier prices the whole request, so never pass a
        sum over several requests."""
        tier = self.long_context
        if tier is None or prompt_tokens is None or prompt_tokens <= tier.above_input_tokens:
            return self
        return self.model_copy(update=tier.model_dump(exclude={"above_input_tokens"}))


class ModelProfile(_Strict):
    name: str = Field(min_length=1)
    adapter: Adapter
    parser: Parser = "neutral_tools"
    model: str = Field(min_length=1)
    # Where an openai_compat request goes: ``base_url`` itself, else the env var it names.
    base_url: str | None = None
    base_url_env: str = DEFAULT_BASE_URL_ENV
    api_key_env: str = DEFAULT_API_KEY_ENV
    coords: CoordSpace = "pixels"
    image: ImageRule = ImageRule()
    # Screenshots kept in the request: the current one plus up to N - 1 earlier ones.
    # Older turns stay in as text, so the model still sees what it did.
    history_screens: int = Field(default=3, ge=1, le=20)
    temperature: float | None = Field(default=0.0, ge=0, le=2)
    max_tokens: int = Field(default=1024, ge=16, le=32768)
    # Native adapters: Claude's effort or Gemini's thinking level ("low", "high", ...).
    effort: str | None = None
    pricing: Pricing = Pricing()
    environments: tuple[Environment, ...] = ("browser", "desktop")
    notes: str = ""
    # The name an OSWorld run of this profile carries, the dashboard's shorter name where it differs, and whether an
    # OSWorld run may use the profile (KAN-377; evals and the dashboard read generated files, not this class).
    label: str | None = Field(default=None, min_length=1)
    dashboard_label: str | None = Field(default=None, min_length=1)
    osworld: bool = False
    # Claude: the models Anthropic's server-side pass-on may hand a declined request to (KAN-626; None: not listed).
    permitted_fallbacks: tuple[str, ...] | None = None
    # A person may pick this model for a task (KAN-626): native Claude and GPT profiles priced per token.
    # ``run_room_label`` is the picker's name, where it differs from ``label``.
    run_room: bool = False
    run_room_label: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _check_pairing(self) -> "ModelProfile":
        if self.osworld and not self.label:
            raise ValueError("an osworld profile needs a label")
        if self.run_room and not (
            self.adapter in {"claude_native", "openai_native"}
            and self.pricing.input_per_mtok is not None
            and self.pricing.output_per_mtok is not None
            and (self.run_room_label or self.label)
        ):
            raise ValueError("a run_room profile needs a claude_native or openai_native adapter, token prices and a label")
        if self.adapter == "gemini_native":
            raise ValueError(
                "adapter gemini_native is not available: Gemini runs through "
                "OPERON_BROWSER_BACKEND=computer_use, not the model registry"
            )
        if self.adapter in NATIVE_ADAPTERS and self.parser not in {"native", "neutral_tools"}:
            raise ValueError(f"adapter {self.adapter} has its own action format; drop parser={self.parser}")
        if self.adapter == "openai_compat" and self.parser == "native":
            raise ValueError("adapter openai_compat needs parser neutral_tools, ui_tars or opencua")
        if self.adapter != "openai_native" and self.pricing.cache_write_per_mtok is not None:
            raise ValueError(f"adapter {self.adapter} does not read cache_write_per_mtok; drop it")
        tier = self.pricing.long_context
        if tier is not None:
            if self.adapter not in {"claude_native", "openai_native"}:
                raise ValueError(f"adapter {self.adapter} does not read long_context; drop it")
            if (tier.cache_write_per_mtok is None) != (self.pricing.cache_write_per_mtok is None):
                raise ValueError("long_context needs cache_write_per_mtok exactly when the base pricing has it")
        return self

    @property
    def is_native(self) -> bool:
        return self.adapter in NATIVE_ADAPTERS

    def resolved_base_url(self) -> str:
        url = (self.base_url or os.getenv(self.base_url_env) or "").strip()
        if not url:
            raise ModelRegistryError(f"profile {self.name}: set {self.base_url_env} to the model server's base URL")
        return url.rstrip("/")

    def api_key(self) -> str | None:
        if self.api_key_env == DEFAULT_API_KEY_ENV:
            return get_settings().openweight_api_key or None
        return (os.getenv(self.api_key_env) or "").strip() or None


class CatalogPricing(_Strict):
    """List prices in USD per million tokens of a priced model that is not a profile."""

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    cached_input_per_mtok: float = Field(ge=0)
    cache_write_per_mtok: float | None = Field(default=None, ge=0)  # openai entries only


class PriceChange(_Strict):
    """A later list price and the first day (UTC) it applies; ``from:`` is an unquoted YAML date."""

    from_date: date = Field(alias="from", strict=True)
    pricing: CatalogPricing


class CatalogEntry(_Strict):
    """A model id the cost cap prices that is not a registry profile (``catalog:`` in models.yaml).

    ``alias_of``: the provider serves this id as that other entry, so it always has that entry's price."""

    model_id: str = Field(min_length=1)
    provider: Literal["anthropic", "gemini", "openai"]
    pricing: CatalogPricing | None = None
    price_change: PriceChange | None = None
    alias_of: str | None = Field(default=None, min_length=1)
    label: str | None = Field(default=None, min_length=1)
    osworld: bool = False
    osworld_default: bool = False
    run_room: bool = False
    permitted_fallbacks: tuple[str, ...] | None = None  # as on ModelProfile

    @model_validator(mode="after")
    def _check_osworld(self) -> "CatalogEntry":
        if self.alias_of:
            if self.pricing or self.price_change or self.label or self.osworld or self.osworld_default or self.run_room:
                raise ValueError("an alias has no pricing, price_change, label, osworld or run_room flags of its own")
        elif self.pricing is None:
            raise ValueError("a catalog entry needs pricing (or alias_of)")
        prices = [self.pricing, self.price_change.pricing if self.price_change else None]
        if self.provider != "openai" and any(p is not None and p.cache_write_per_mtok is not None for p in prices):
            raise ValueError("only an openai catalog entry has its own cache_write_per_mtok")
        if (self.osworld or self.osworld_default) and not self.label:
            raise ValueError("an osworld model needs a label")
        if (self.osworld or self.osworld_default) and self.provider != "gemini":
            raise ValueError("only a gemini catalog entry can be osworld (OSWorld runs other models through profiles)")
        if self.osworld_default and not self.osworld:
            raise ValueError("osworld_default must be a gemini model with osworld: true")
        if self.run_room and not (self.label and self.provider == "gemini"):
            raise ValueError("only a gemini catalog entry with a label can be run_room")
        return self


def registry_path() -> Path:
    value = get_settings().model_registry
    return Path(value) if value else Path(__file__).with_name("models.yaml")


def load_registry(path: Path | None = None) -> dict[str, ModelProfile]:
    """Every profile in the registry file, by name."""
    path = path or registry_path()
    return dict(_load(str(path.resolve())))


def load_catalog(path: Path | None = None) -> dict[str, CatalogEntry]:
    """The ``catalog:`` entries of the registry file (priced models that are not profiles), by model id."""
    path = path or registry_path()
    return dict(_load_catalog(str(path.resolve())))


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that refuses a repeated mapping key: PyYAML keeps the last one, so a duplicate would hide a price.

    The keys are checked on the composed node tree before anything is constructed, because SafeLoader flattens a
    ``<<`` merge by rewriting the anchored node in place, so a later look at that node would see inherited keys."""

    def construct_document(self, node: yaml.Node) -> Any:
        self._refuse_repeated_keys(node, set())
        return super().construct_document(node)

    def _refuse_repeated_keys(self, node: yaml.Node, visited: set[int]) -> None:
        if id(node) in visited:  # an alias shares its anchor's node
            return
        visited.add(id(node))
        if isinstance(node, yaml.SequenceNode):
            for item in node.value:
                self._refuse_repeated_keys(item, visited)
            return
        if not isinstance(node, yaml.MappingNode):
            return
        seen: set[Any] = set()
        merges = 0
        for key_node, value_node in node.value:
            line = key_node.start_mark.line + 1
            if key_node.tag == "tag:yaml.org,2002:merge":
                # `<<: *anchor`: SafeLoader flattens it later; an explicit key may override an inherited one.
                # A second `<<` would silently hide the first: merge several with the list form `<<: [*a, *b]`.
                merges += 1
                if merges > 1:
                    raise ModelRegistryError(
                        f"duplicate key '<<' in the model registry (line {line}); merge several anchors with `<<: [*a, *b]`"
                    )
            elif isinstance(key_node, yaml.ScalarNode):
                key = self.construct_object(key_node)  # a scalar: constructing it changes no node
                if isinstance(key, Hashable) and key in seen:
                    raise ModelRegistryError(f"duplicate key {key!r} in the model registry (line {line})")
                seen.add(key)
            self._refuse_repeated_keys(key_node, visited)
            self._refuse_repeated_keys(value_node, visited)


def _parse(text: str) -> Any:
    loader = _UniqueKeyLoader(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def _read(path: str) -> dict[str, Any]:
    try:
        raw = _parse(Path(path).read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ModelRegistryError(f"cannot read model registry {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ModelRegistryError(f"model registry {path} is not valid YAML: {exc}") from exc
    except ModelRegistryError as exc:  # a duplicate key, from _UniqueKeyLoader
        raise ModelRegistryError(f"model registry {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ModelRegistryError(f"model registry {path} must map profile names to settings")
    return raw


@lru_cache(maxsize=4)
def _load(path: str) -> tuple[tuple[str, ModelProfile], ...]:
    raw = _read(path)
    profiles = []
    names: set[str] = set()
    for name, body in raw.items():
        if str(name) == CATALOG_KEY:
            continue
        if str(name) in names:  # `1:` and `'1':` are two YAML keys but one profile name
            raise ModelRegistryError(f"profile {str(name)!r} is listed twice in {path}")
        names.add(str(name))
        if not isinstance(body, dict):
            raise ModelRegistryError(f"profile {name!r} in {path} must be a mapping")
        try:
            profiles.append((str(name), ModelProfile(name=str(name), **body)))
        except ValidationError as exc:
            raise ModelRegistryError(f"profile {name!r} in {path} is invalid: {exc}") from exc
    entries = _load_catalog(path)
    # Ids are compared in lower case, as the cost cap looks them up (operon.models.catalog).
    # Only claude_native profiles share the Anthropic price table with the catalog; an OpenAI or open-weight profile
    # prices itself from its own pricing line, so its model id may equal a catalog id.
    priced = {profile.model.lower(): name for name, profile in profiles if profile.adapter == "claude_native"}
    seen: set[str] = set()
    for model_id, _ in entries:
        key = model_id.lower()
        if key in seen:
            raise ModelRegistryError(f"catalog in {path} lists model {model_id!r} twice (ids are compared as lower-case text)")
        seen.add(key)
        if key in priced:
            raise ModelRegistryError(
                f"model {model_id!r} in {path} is priced twice: by profile {priced[key]!r} and by the catalog"
            )
    return tuple(profiles)


@lru_cache(maxsize=4)
def _load_catalog(path: str) -> tuple[tuple[str, CatalogEntry], ...]:
    body = _read(path).get(CATALOG_KEY) or {}
    if not isinstance(body, dict):
        raise ModelRegistryError(f"{CATALOG_KEY!r} in {path} must map model ids to settings")
    entries = []
    if "adapter" in body or "model" in body:
        raise ModelRegistryError(
            f"{CATALOG_KEY!r} in {path} is reserved for the price catalog (model id -> provider and pricing); "
            "it cannot be a profile, so give the profile another name"
        )
    for model_id, fields in body.items():
        if not isinstance(fields, dict):
            raise ModelRegistryError(f"catalog entry {model_id!r} in {path} must be a mapping")
        try:
            entries.append((str(model_id), CatalogEntry(model_id=str(model_id), **fields)))
        except ValidationError as exc:
            raise ModelRegistryError(f"catalog entry {model_id!r} in {path} is invalid: {exc}") from exc
    by_id = {model_id.lower(): entry for model_id, entry in entries}
    for model_id, entry in entries:
        if not entry.alias_of:
            continue
        target = by_id.get(entry.alias_of.lower())
        problem = ("names an unknown model" if target is None else "names a model that is itself an alias"
                   if target.alias_of else "must have the same provider as its target"
                   if target.provider != entry.provider else None)
        if problem:
            raise ModelRegistryError(f"catalog entry {model_id!r} in {path}: alias_of {entry.alias_of!r} {problem}")
    defaults = [model_id for model_id, entry in entries if entry.osworld_default]
    if entries and any(entry.osworld for _, entry in entries) and len(defaults) != 1:
        raise ModelRegistryError(f"{path}: exactly one catalog entry must be osworld_default, found {len(defaults)}")
    return tuple(entries)


def resolve_profile(name: str | None = None, *, path: Path | None = None) -> ModelProfile:
    """The profile ``name``, or ``$OPERON_MODEL_PROFILE`` when no name is given."""
    name = (name or get_settings().model_profile).strip()
    if not name:
        raise ModelRegistryError("backend=model needs OPERON_MODEL_PROFILE set to a profile in the model registry")
    profiles = load_registry(path)
    if name not in profiles:
        raise ModelRegistryError(f"unknown model profile {name!r}; known: {', '.join(sorted(profiles))}")
    return profiles[name]
