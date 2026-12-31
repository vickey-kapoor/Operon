"""Operon's settings as one typed object (KAN-157).

Every ``OPERON_*`` (and the few other) environment variables the agent reads are
parsed here, into :class:`Settings`, instead of by ``os.getenv`` calls spread over
the code. ``get_settings()`` returns the current settings; code reads fields off it.

* **Same values as before.** Each field is parsed exactly as its old call site did:
  the same defaults, the same accepted spellings, and the same quiet fallback for a
  value that is not understood.
* **Validated once at startup.** ``operon serve`` / the API and ``operon run`` call
  :func:`check_startup_settings`: a value that would crash later (``BROWSER_WIDTH=wide``)
  or that names something unknown (``OPERON_BROWSER_BACKEND=conputer_use``) stops
  startup with every problem listed; a value that quietly falls back to its default
  (``OPERON_ZOOM=maybe``) is logged as a warning.
* **Recorded with each run.** :meth:`Settings.effective` is the set of variables a run
  saw, with secrets replaced by ``"<set>"``; the run store writes it to the run's
  ``settings.json``.
* **Follows the environment.** The result is cached against the current values of the
  variables it reads, so a ``.env`` loaded at startup, or
  a test's ``monkeypatch.setenv`` is picked up on the next call without a reload step.

``.env.example`` stays the contract: every variable listed there is a field here (or
one of :data:`DIRECT_READS`), and ``tests/test_settings.py`` checks both ways.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

logger = logging.getLogger(__name__)

_KEYRING_ALIASES = {"true": "on", "1": "on", "yes": "on", "false": "off", "0": "off", "no": "off"}
_TRUE = {"1", "true", "yes", "on"}

# KAN-235 (decision D7): the default of OPERON_CLICK_TEXT (click-label OCR) for a real-PC run. False until the OCR time
# per click is measured on the Windows VM (KAN-235's timing step, needs Vickey's OK for the VM).
REAL_PC_CLICK_TEXT_DEFAULT = False
# KAN-551: the default of OPERON_TRUST_CATEGORIES (ask before Delete all, Send and other named risks) for a real-PC run.
# For both: a benchmark run (see ``Settings.is_benchmark_run``) resolves to off, and an explicit on or off wins.
REAL_PC_TRUST_CATEGORIES_DEFAULT = True


def benchmark_run(benchmark: bool, environment: str) -> bool:
    """The one rule for a benchmark run (KAN-235): ``OPERON_BENCHMARK`` is on, or the environment is a benchmark task
    VM (OSWorld, or Windows Agent Arena, KAN-184)."""
    return benchmark or environment in ("osworld", "waa")


# Variables some module still reads itself, and why (the contract test allows these).
DIRECT_READS: dict[str, str] = {
    # The Windows Sandbox guest runs inside the sandbox, as its own process.
    "OPERON_GUEST_TOKEN": "sandbox guest (src/operon/environments/guest.py)",
}

# Values never written to a run's settings.json or a log.
SECRET_VARIABLES = frozenset(
    {"API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY", "HITL_WEBHOOK_URL", "OPERON_PHONE_NOTIFY_URL", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENWEIGHT_API_KEY",
     "OPERON_BROWSER_EXTRA_HEADERS"}
)


def _env_field(env: str, default: Any = None, **kwargs: Any) -> Any:
    return Field(default=default, json_schema_extra={"env": env}, **kwargs)


class Settings(BaseModel):
    """Operon's effective settings, parsed from the environment."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    # --- API and CLI --------------------------------------------------------------
    api_keys: tuple[str, ...] = _env_field("API_KEYS", ())
    allow_unauthenticated: bool = _env_field("OPERON_ALLOW_UNAUTHENTICATED", False)
    cors_origins: tuple[str, ...] = _env_field("CORS_ORIGINS", ())
    allowed_hosts: tuple[str, ...] = _env_field("OPERON_ALLOWED_HOSTS", ())
    api_url: str | None = _env_field("OPERON_API_URL")
    runs_retain_days: int = _env_field("OPERON_RUNS_RETAIN_DAYS", 14)
    screenshots_retain_days: int = _env_field("OPERON_SCREENSHOTS_RETAIN_DAYS", 7)
    stream_token_ttl_s: int = _env_field("OPERON_STREAM_TOKEN_TTL_S", 600)
    hitl_webhook_url: str = _env_field("HITL_WEBHOOK_URL", "")
    phone_notify_url: str = _env_field("OPERON_PHONE_NOTIFY_URL", "")  # KAN-555: an ntfy topic address; secret
    # KAN-557 (RFC 0005): start tasks from a paired phone, through a second loopback port.
    remote: bool = _env_field("OPERON_REMOTE", False)
    remote_port: int = _env_field("OPERON_REMOTE_PORT", 8081)
    remote_user: str = _env_field("OPERON_REMOTE_USER", "")  # the Tailscale login allowed in

    # --- Folders (None: the default under runtime_dir()) -----------------------------
    config_dir: Path | None = _env_field("OPERON_CONFIG_DIR")
    runtime_root: Path | None = _env_field("OPERON_RUNTIME_ROOT")
    runs_root: Path | None = _env_field("OPERON_RUNS_ROOT")
    browser_artifacts_root: Path | None = _env_field("OPERON_BROWSER_ARTIFACTS_ROOT")
    desktop_artifacts_root: Path | None = _env_field("OPERON_DESKTOP_ARTIFACTS_ROOT")
    test_artifacts_root: Path | None = _env_field("OPERON_TEST_ARTIFACTS_ROOT")

    # --- Gemini ------------------------------------------------------------------
    gemini_api_key: str | None = _env_field("GEMINI_API_KEY")
    google_api_key: str | None = _env_field("GOOGLE_API_KEY")
    gemini_model: str = _env_field("GEMINI_MODEL", "gemini-3.5-flash-lite")
    gemini_api_base_url: str = _env_field(
        "GEMINI_API_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/models"
    )
    use_vertex: bool = _env_field("OPERON_USE_VERTEX", False)
    vertex_project: str | None = _env_field("VERTEX_PROJECT")
    vertex_location: str = _env_field("VERTEX_LOCATION", "us-central1")

    # --- Other models, side by side with Gemini (KAN-168): backend=model + a profile ---
    model_profile: str = _env_field("OPERON_MODEL_PROFILE", "")
    model_registry: str = _env_field("OPERON_MODEL_REGISTRY", "")
    anthropic_api_key: str | None = _env_field("ANTHROPIC_API_KEY")
    openweight_api_key: str | None = _env_field("OPENWEIGHT_API_KEY")
    anthropic_api_base_url: str = _env_field("ANTHROPIC_API_BASE_URL", "https://api.anthropic.com/v1/messages")
    claude_zoom: bool = _env_field("OPERON_CLAUDE_ZOOM", False)
    openai_api_key: str | None = _env_field("OPENAI_API_KEY")
    openai_api_base_url: str = _env_field("OPENAI_API_BASE_URL", "")

    # --- Per-environment models (None for thinking: the model's own default) --------
    desktop_backend: str = _env_field("OPERON_DESKTOP_BACKEND", "computer_use")
    desktop_model: str = _env_field("OPERON_DESKTOP_MODEL", "gemini-3.5-flash-lite")
    desktop_thinking: str | None = _env_field("OPERON_DESKTOP_THINKING", "low")
    browser_backend: str = _env_field("OPERON_BROWSER_BACKEND", "computer_use")
    browser_model: str = _env_field("OPERON_BROWSER_MODEL", "gemini-3.5-flash-lite")
    browser_thinking: str | None = _env_field("OPERON_BROWSER_THINKING", "low")

    # --- Harness and policy ---------------------------------------------------------
    # Batch-mode browser runs that may step at the same time, each on its own browser (KAN-81).
    parallel_runs: int = _env_field("OPERON_PARALLEL_RUNS", 1)
    # Wait for the screen to stop changing after an action, not a fixed time (KAN-110).
    settle_detect: bool = _env_field("OPERON_SETTLE_DETECT", False)
    # Browser runs share one persistent profile of Operon's own, so sign-ins last between runs (KAN-406, KAN-573).
    browser_profile: bool = _env_field("OPERON_BROWSER_PROFILE", True)
    # Folder where each run's browser traffic is saved as <run_id>.har; empty is off (KAN-496).
    browser_har_dir: Path | None = _env_field("OPERON_BROWSER_HAR_DIR")
    # Headers added to every request to every site; empty is off (KAN-496). The values are secrets.
    browser_extra_headers: dict[str, str] = _env_field("OPERON_BROWSER_EXTRA_HEADERS", {})
    # KAN-356: whether the browser may open local and private addresses. Cloud-metadata ones never open.
    browser_allow_private: bool = _env_field("OPERON_BROWSER_ALLOW_PRIVATE", False)
    # Look at the screen again just before a pointer action (KAN-207): "on" skips it if the spot changed,
    # "watch" lets it run and records what "on" would have done (KAN-537), "off" does not look.
    fresh_look: str = _env_field("OPERON_FRESH_LOOK", "off")
    # Gemini's own content filter: "default" sends no safetySettings, "high_only" relaxes it to
    # BLOCK_ONLY_HIGH. Never touches Operon's safety gates or the safety_decision flow.
    gemini_safety: str = _env_field("OPERON_GEMINI_SAFETY", "default")
    # Benchmark runs only (KAN-169): answer the model's own "require confirmation" pauses yes.
    auto_confirm: bool = _env_field("OPERON_AUTO_CONFIRM", False)
    settle_max_s: float = _env_field("OPERON_SETTLE_MAX_S", 3.0)
    # KAN-550: a normal task stops by itself at these limits; 0 turns one off. Benchmarks set 0.
    max_task_usd: float = _env_field("OPERON_MAX_TASK_USD", 1.0)
    max_task_minutes: float = _env_field("OPERON_MAX_TASK_MINUTES", 30.0)
    max_step_seconds: float = _env_field("OPERON_MAX_STEP_SECONDS", 300.0)
    # One line of text about what flashed past while the screen settled (KAN-111).
    change_note: bool = _env_field("OPERON_CHANGE_NOTE", False)
    # Tell the model when an action left the screen exactly as it was (KAN-613).
    unchanged_note: bool = _env_field("OPERON_UNCHANGED_NOTE", False)
    # Wait for a still screen, and send small frames of a moving one and a close-up of what changed (KAN-571).
    smart_capture: bool = _env_field("OPERON_SMART_CAPTURE", False)
    # The model keeps a short running plan in its own words; Operon only saves it (KAN-388).
    running_plan: bool = _env_field("OPERON_RUNNING_PLAN", False)
    # Record a loop the progress tracker finds on the run and tell the model once per loop episode (KAN-85).
    loop_flag: bool = _env_field("OPERON_LOOP_FLAG", False)
    # A stronger Gemini model for only the step after a run goes wrong (KAN-574); "" is off.
    stuck_model: str = _env_field("OPERON_STUCK_MODEL", "")
    # Windows desktop: do not act when another process took focus since the capture (KAN-92).
    focus_guard: bool = _env_field("OPERON_FOCUS_GUARD", False)
    # Windows desktop: make the process per-monitor-v2 DPI aware before pyautogui loads (KAN-90).
    dpi_aware: bool = _env_field("OPERON_DPI_AWARE", False)
    # Windows screen capture backend: "mss" (default) or "dxgi" (GPU Desktop Duplication, KAN-91).
    capture_backend: str = _env_field("OPERON_CAPTURE_BACKEND", "mss")
    # On startup, runs the last process left in flight are marked interrupted and can be
    # resumed from the current screen on request (KAN-80). On by default (KAN-558).
    checkpoints: bool = _env_field("OPERON_CHECKPOINTS", True)
    # One independent check of the model's "done": a model that sees the final screen can send
    # the run back to work, at most twice per run (KAN-208).
    # KAN-396: a planner model (Claude) gives the screen model one subtask at a time.
    subtask_planner: bool = _env_field("OPERON_SUBTASK_PLANNER", False)
    subtask_planner_model: str = _env_field("OPERON_SUBTASK_PLANNER_MODEL", "claude-haiku-5-5")
    done_check: bool = _env_field("OPERON_DONE_CHECK", False)
    done_check_model: str = _env_field("OPERON_DONE_CHECK_MODEL", "gemini-3.5-flash-lite")
    # One short check of a risky action the trust gate flagged but auto mode let through: a cheap model
    # that sees the task, the action and the screen says whether it fits the request. A "no" or an
    # error pauses the run and asks the person (KAN-407).
    intent_check: bool = _env_field("OPERON_INTENT_CHECK", False)
    intent_check_model: str = _env_field("OPERON_INTENT_CHECK_MODEL", "gemini-3.5-flash-lite")
    # A lesson kept from a failed run and sent to later matching runs as a note (KAN-572).
    lessons: bool = _env_field("OPERON_LESSONS", False)
    lesson_model: str = _env_field("OPERON_LESSON_MODEL", "gemini-3.5-flash-lite")
    # Proof-backed done (KAN-332, KAN-333): the model names the step behind each part of its done, and a
    # free check against the run log sends an unproven done back as a note, at most twice per run.
    done_proof: bool = _env_field("OPERON_DONE_PROOF", False)
    # One line in the model's instructions saying it may send several certain actions in one reply (KAN-85).
    batch_hint: bool = _env_field("OPERON_BATCH_HINT", False)
    # Tell the native Claude and GPT computer-use models how to give up, and take that reply as a give-up (KAN-524).
    give_up_line: bool = _env_field("OPERON_GIVE_UP_LINE", False)
    exact_task: bool = _env_field("OPERON_EXACT_TASK", False)
    # The model may ask the person a question and wait for the answer (KAN-575).
    ask_user: bool = _env_field("OPERON_ASK_USER", False)
    wait_before_giving_up: bool = _env_field("OPERON_WAIT_BEFORE_GIVING_UP", False)
    # Send the model only its most recent screenshots (KAN-85); 0 keeps them all.
    keep_screenshots: int = _env_field("OPERON_KEEP_SCREENSHOTS", 0)
    # Send the model the task, a short record of older turns and only the last few turns whole (KAN-395).
    short_context: bool = _env_field("OPERON_SHORT_CONTEXT", False)
    trust_gate: bool = _env_field("OPERON_TRUST_GATE", True)
    # The trust gate reads the text under a click from the screenshot (KAN-163; needs [ocr]).
    # Unset: REAL_PC_CLICK_TEXT_DEFAULT on a real-PC run, off on a benchmark run (KAN-235); an explicit value wins.
    click_text: bool = _env_field("OPERON_CLICK_TEXT", False)
    trust_deny: tuple[str, ...] = _env_field("OPERON_TRUST_DENY", ())
    # Empty: the gate's built-in confirm list.
    trust_confirm: tuple[str, ...] = _env_field("OPERON_TRUST_CONFIRM", ())
    trust_allow_domains: tuple[str, ...] = _env_field("OPERON_TRUST_ALLOW_DOMAINS", ())
    # Named risk categories (KAN-103). Unset: REAL_PC_TRUST_CATEGORIES_DEFAULT (on, KAN-551) on a real-PC run, off on a
    # benchmark run; an explicit value wins.
    trust_categories: bool = _env_field("OPERON_TRUST_CATEGORIES", False)
    # Secrets vault (KAN-103): experimental, off by default.
    secrets: bool = _env_field("OPERON_SECRETS", False)
    # Model API keys from the OS credential store (KAN-186): auto (Windows and macOS only), on, or off.
    keyring: str = _env_field("OPERON_KEYRING", "auto")
    # Empty: all seven categories.
    trust_category_list: tuple[str, ...] = _env_field("OPERON_TRUST_CATEGORY_LIST", ())
    # "" when unset or not a known mode: the server default (risky).
    permission_mode: str = _env_field("OPERON_PERMISSION_MODE", "")
    allowed_file_roots: tuple[str, ...] = _env_field("OPERON_ALLOWED_FILE_ROOTS", ())
    # KAN-563: one folder that file actions are kept to (with the run's own folder); "" = no limit.
    work_folder: str = _env_field("OPERON_WORK_FOLDER", "")
    # None: unset (the tool list's own default, "on").
    tools: str | None = _env_field("OPERON_TOOLS")
    # Structure tools read_controls / act_on_controls (KAN-270); off by default.
    structure: bool = _env_field("OPERON_STRUCTURE", False)
    # KAN-562: read_controls alone, with no acting by name; off by default.
    structure_read: bool = _env_field("OPERON_STRUCTURE_READ", False)
    # KAN-397: let a task take uploaded files or one work folder; off by default.
    task_files: bool = _env_field("OPERON_TASK_FILES", False)
    zoom: str = _env_field("OPERON_ZOOM", "dense")
    zoom_min_side: int = _env_field("OPERON_ZOOM_MIN_SIDE", 2000)
    zoom_factor: float = _env_field("OPERON_ZOOM_FACTOR", 2.0)

    # --- Machines ------------------------------------------------------------------
    environment: str = _env_field("OPERON_ENVIRONMENT", "live")
    # Marks a benchmark run (KAN-235): click_text and trust_categories default to off. The OSWorld environment counts too.
    benchmark: bool = _env_field("OPERON_BENCHMARK", False)
    desktop_platform: str = _env_field("OPERON_DESKTOP_PLATFORM", "windows")
    # 0: pick from this PC's memory (KAN-565).
    sandbox_memory_mb: int = _env_field("OPERON_SANDBOX_MEMORY_MB", 0)
    sandbox_start_timeout: int = _env_field("OPERON_SANDBOX_START_TIMEOUT", 240)
    # "" : the image built from this checkout.
    container_image: str = _env_field("OPERON_CONTAINER_IMAGE", "")
    container_start_timeout: int = _env_field("OPERON_CONTAINER_START_TIMEOUT", 120)
    container_ca_bundle: str = _env_field("OPERON_CONTAINER_CA_BUNDLE", "")
    # dockur-windows (KAN-80): Windows in a local container (dockur/windows, needs KVM).
    dockur_image: str = _env_field("OPERON_DOCKUR_IMAGE", "dockurr/windows:5.14")
    dockur_pull: bool = _env_field("OPERON_DOCKUR_PULL", False)
    dockur_port: int = _env_field("OPERON_DOCKUR_PORT", 0)
    dockur_ram: str = _env_field("OPERON_DOCKUR_RAM", "4G")
    dockur_cpus: int = _env_field("OPERON_DOCKUR_CPUS", 2)
    dockur_disk: str = _env_field("OPERON_DOCKUR_DISK", "64G")
    dockur_version: str = _env_field("OPERON_DOCKUR_VERSION", "11")
    dockur_storage: str = _env_field("OPERON_DOCKUR_STORAGE", "")
    dockur_python_url: str = _env_field("OPERON_DOCKUR_PYTHON_URL", "https://www.python.org/ftp/python/3.14.0/python-3.14.0-amd64.exe")
    dockur_boot_timeout: int = _env_field("OPERON_DOCKUR_BOOT_TIMEOUT", 1800)
    # Azure VM environment (KAN-80). No secrets: az uses its own login, ssh the user's key file.
    azure_vm_name: str = _env_field("OPERON_AZURE_VM_NAME", "")
    azure_resource_group: str = _env_field("OPERON_AZURE_RESOURCE_GROUP", "")
    azure_ssh_user: str = _env_field("OPERON_AZURE_SSH_USER", "")
    azure_ssh_known_hosts: str = _env_field("OPERON_AZURE_SSH_KNOWN_HOSTS", "")
    azure_ssh_key: str = _env_field("OPERON_AZURE_SSH_KEY", "")
    azure_guest_port: int = _env_field("OPERON_AZURE_GUEST_PORT", 8765)
    azure_local_port: int = _env_field("OPERON_AZURE_LOCAL_PORT", 0)
    azure_start_timeout: int = _env_field("OPERON_AZURE_START_TIMEOUT", 600)
    azure_guest_timeout: int = _env_field("OPERON_AZURE_GUEST_TIMEOUT", 180)
    # "" : no OSWorld VM (KAN-169). Otherwise its server URL, e.g. http://127.0.0.1:5000.
    osworld_url: str = _env_field("OPERON_OSWORLD_URL", "")
    # Seconds the OSWorld executor waits after each input action or app launch, before the next screenshot
    # (0 = off; default 2 like OSWorld's own runner). With OPERON_SETTLE_DETECT on it can end as soon as a few
    # screenshots match, about 1-3 s on OSWorld (an estimate), even while an app is busy without drawing, and
    # it runs up to OPERON_SETTLE_MAX_S while the screen keeps moving. OPERON_CHANGE_NOTE has no effect here.
    # 0 also turns off the launch wait; a launch with no visible change waits the full 10 s.
    osworld_post_action_wait_s: float = _env_field("OPERON_OSWORLD_POST_ACTION_WAIT_S", 2.0)
    # "" : no Windows Agent Arena VM (KAN-184). Otherwise its server URL, e.g. http://20.20.20.21:5000.
    waa_url: str = _env_field("OPERON_WAA_URL", "")
    # Seconds the waa executor waits after each input action or app launch (the same wait as OSWorld's, 0 = off).
    waa_post_action_wait_s: float = _env_field("OPERON_WAA_POST_ACTION_WAIT_S", 2.0)
    browser_width: int = _env_field("BROWSER_WIDTH", 1920)
    browser_height: int = _env_field("BROWSER_HEIGHT", 1080)
    browser_headless: bool = _env_field("BROWSER_HEADLESS", False)

    # --- Diagnostics -----------------------------------------------------------------
    test_safe_mode: bool = _env_field("OPERON_TEST_SAFE_MODE", False)
    strict_errors: bool = _env_field("OPERON_STRICT_ERRORS", False)
    trace: bool = _env_field("OPERON_TRACE", False)

    # Problems found while parsing (not settings themselves).
    errors: tuple[str, ...] = Field(default=(), exclude=True)
    warnings: tuple[str, ...] = Field(default=(), exclude=True)

    @property
    def is_benchmark_run(self) -> bool:
        """A benchmark run: ``OPERON_BENCHMARK`` is on, or the environment is a benchmark task VM (OSWorld, waa; KAN-235)."""
        return benchmark_run(self.benchmark, self.environment)

    @property
    def file_limit_folder(self) -> str:
        """``OPERON_WORK_FOLDER`` where it applies, else "" (KAN-563). A benchmark task VM's file tools act
        on the VM, not this computer, so there is no limit there."""
        return "" if benchmark_run(False, self.environment) else self.work_folder

    @classmethod
    def env_names(cls) -> dict[str, str]:
        """Field name -> environment variable, for every setting."""
        names: dict[str, str] = {}
        for name, info in cls.model_fields.items():
            extra = info.json_schema_extra
            if isinstance(extra, dict) and "env" in extra:
                names[name] = str(extra["env"])
        return names

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Parse settings from ``env`` (default ``os.environ``)."""
        return _Parser(os.environ if env is None else env).build()

    def effective(self) -> dict[str, Any]:
        """The settings a run used, by variable name; secrets show only as ``"<set>"``."""
        out: dict[str, Any] = {}
        for field_name, env_name in self.env_names().items():
            value = getattr(self, field_name)
            if env_name in SECRET_VARIABLES:
                value = "<set>" if value else None
            elif isinstance(value, Path):
                value = str(value)
            elif isinstance(value, tuple):
                value = list(value)
            out[env_name] = value
        return out


# Variables of the retired Full harness (KAN-183). Nothing reads them; a leftover value is
# reported as a warning so an old .env does not silently look as if it still does something.
_REMOVED_FULL_HARNESS_VARS: tuple[str, ...] = (
    "OPERON_HARNESS_PROFILE",
    "OPERON_CRITIC",
    "OPERON_GROUNDER",
    "OPERON_BESTOFN_N",
    "OPERON_SITE_ADAPTERS",
    "OPERON_BESTOFN_CONFIDENCE",
    "OPERON_BROWSER_FALLBACK_BACKEND",
    "OPERON_BROWSER_FALLBACK_MODEL",
    "OPERON_DESKTOP_FALLBACK_MODEL",
    "OPERON_BROWSER_VERIFIER_MODEL",
    "OPERON_BROWSER_VERIFIER_THINKING",
    "OPERON_DESKTOP_VERIFIER_MODEL",
    "OPERON_DESKTOP_VERIFIER_THINKING",
)


GEMINI_SAFETY_MODES = frozenset({"default", "high_only"})
_GEMINI_HARM_CATEGORIES = (
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
)


def gemini_safety_settings(mode: str) -> list[dict[str, str]] | None:
    """The ``safetySettings`` for a Gemini request, or None to send none (``default``)."""
    if mode != "high_only":
        return None
    return [{"category": c, "threshold": "BLOCK_ONLY_HIGH"} for c in _GEMINI_HARM_CATEGORIES]


def _split(raw: str, *, lower: bool = False) -> tuple[str, ...]:
    items = (item.strip() for item in raw.split(","))
    return tuple(item.lower() if lower else item for item in items if item)


class _Parser:
    """Reads each variable as its old call site did, noting values it cannot use."""

    def __init__(self, env: Mapping[str, str]) -> None:
        self.env = env
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def raw(self, name: str) -> str | None:
        return self.env.get(name)

    def text(self, name: str, default: str = "") -> str:
        return self.env.get(name, default)

    def or_default(self, name: str, default: str) -> str:
        """``os.getenv(name) or default``: unset and blank both mean the default."""
        return self.env.get(name) or default

    def stripped(self, name: str, default: str = "") -> str:
        return (self.env.get(name) or "").strip() or default

    def cors_origins(self) -> tuple[str, ...]:
        origins = _split(self.text("CORS_ORIGINS"))
        if "*" in origins:
            self.errors.append(
                "CORS_ORIGINS=* is not allowed: this API can drive your computer. "
                "List exact origins, such as http://localhost:3000"
            )
        return tuple(origin for origin in origins if origin != "*")

    def flag_or_default(self, name: str, default: bool) -> bool:
        """An explicit (non-blank) value wins; otherwise ``default`` (KAN-235)."""
        if (self.env.get(name) or "").strip():
            return self.flag(name)
        return default

    def flag(self, name: str, default: str = "", *, on: set[str] | None = None) -> bool:
        return self.env.get(name, default).strip().lower() in (on or _TRUE)

    def path(self, name: str) -> Path | None:
        value = self.env.get(name, "")
        return Path(value) if value.strip() else None

    def number(self, name: str, default: str, convert: Callable[[str], Any], *, fatal: bool) -> Any:
        raw = self.env.get(name, default)
        try:
            return convert(raw)
        except ValueError:
            message = f"{name}={raw!r} is not a number"
            if fatal:
                self.errors.append(message)
            else:
                self.warnings.append(f"{message}; using {default}")
            return convert(default)

    def limit(self, name: str, default: str) -> float:
        """A limit where 0 means off: a negative, ``nan`` or ``inf`` value keeps the default, never "no limit"."""
        value = float(self.number(name, default, float, fatal=False))
        if not math.isfinite(value) or value < 0:
            self.warnings.append(f"{name}={self.env.get(name)!r} is not 0 or a positive number; using {default}")
            return float(default)
        return value

    def port(self, name: str, default: int) -> int:
        value = int(self.number(name, str(default), int, fatal=False))
        if not 0 < value < 65536:
            self.warnings.append(f"{name}={value} is not a port number; using {default}")
            return default
        return value

    def headers(self, name: str) -> dict[str, str]:
        """A JSON object of header name to text value. The errors never show a value: it may be a sign-in."""
        raw = self.stripped(name)
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict) or not all(isinstance(value, str) for value in parsed.values()):
            self.errors.append(f'{name} must be a JSON object of text values, such as {{"X-Name": "value"}}')
            return {}
        if any(not key or set("\r\n") & set(key + value) for key, value in parsed.items()):
            self.errors.append(f"{name} has an empty header name, or a line break in a name or value")
            return {}
        return parsed

    def choice(self, name: str, value: str, allowed: set[str], fallback: str) -> str:
        if value in allowed:
            return value
        if value:
            self.warnings.append(f"{name}={value!r} is not one of {sorted(allowed)}; using {fallback!r}")
        return fallback

    def build(self) -> Settings:
        keyring_raw = self.text("OPERON_KEYRING").strip().lower()
        from operon.agent.actions import zoom as zoom_mod
        from operon.agent.perception import fresh_look as fresh_look_mod

        for name in _REMOVED_FULL_HARNESS_VARS:
            value = self.env.get(name, "").strip()
            if name == "OPERON_HARNESS_PROFILE" and value.lower() == "thin":
                continue  # matches what runs; CI sets it so benchmarks of older revisions run thin
            if value:
                self.warnings.append(f"{name} was removed with the Full harness (KAN-183), ignored")

        zoom_mode = (self.raw("OPERON_ZOOM") or zoom_mod.DENSE).strip().lower()
        if zoom_mode in _TRUE:
            zoom_mode = zoom_mod.DENSE
        zoom_mode = self.choice("OPERON_ZOOM", zoom_mode, set(zoom_mod.MODES), zoom_mod.DENSE)

        fresh_look = self.text("OPERON_FRESH_LOOK").strip().lower()
        if fresh_look in _TRUE:
            fresh_look = fresh_look_mod.ON
        elif fresh_look in {"0", "false", "no"}:
            fresh_look = fresh_look_mod.OFF
        fresh_look = self.choice("OPERON_FRESH_LOOK", fresh_look, set(fresh_look_mod.MODES), fresh_look_mod.OFF)

        permission = self.text("OPERON_PERMISSION_MODE").strip().lower()
        permission = self.choice("OPERON_PERMISSION_MODE", permission, {"ask", "risky", "auto"}, "")

        gemini_safety = self.text("OPERON_GEMINI_SAFETY", "default").strip().lower() or "default"
        if gemini_safety not in GEMINI_SAFETY_MODES:
            self.errors.append(
                f"OPERON_GEMINI_SAFETY={gemini_safety!r} is not one of {sorted(GEMINI_SAFETY_MODES)}"
            )
            gemini_safety = "default"

        capture_backend = self.choice(
            "OPERON_CAPTURE_BACKEND", self.stripped("OPERON_CAPTURE_BACKEND", "mss").lower(), {"mss", "dxgi"}, "mss"
        )

        platform = (self.raw("OPERON_DESKTOP_PLATFORM") or "").strip().lower()
        platform = "linux" if platform == "linux" else "windows"

        def thinking(name: str) -> str | None:
            return self.text(name, "low") or None

        def sandbox_int(name: str, default: int) -> int:
            raw = self.raw(name) or str(default)
            try:
                return int(raw)
            except ValueError:
                self.warnings.append(f"{name}={raw!r} is not a number; using {default}")
                return default

        environment = (self.raw("OPERON_ENVIRONMENT") or "").strip().lower() or "live"
        benchmark = self.flag("OPERON_BENCHMARK", "off")
        real_pc = not benchmark_run(benchmark, environment)

        values: dict[str, Any] = dict(
            benchmark=benchmark,
            api_keys=_split(self.text("API_KEYS")),
            allow_unauthenticated=self.flag("OPERON_ALLOW_UNAUTHENTICATED", "false"),
            cors_origins=self.cors_origins(),
            allowed_hosts=_split(self.text("OPERON_ALLOWED_HOSTS"), lower=True),
            api_url=self.raw("OPERON_API_URL"),
            runs_retain_days=self.number("OPERON_RUNS_RETAIN_DAYS", "14", int, fatal=True),
            screenshots_retain_days=self.number("OPERON_SCREENSHOTS_RETAIN_DAYS", "7", int, fatal=True),
            stream_token_ttl_s=max(10, min(self.number("OPERON_STREAM_TOKEN_TTL_S", "600", int, fatal=False), 86400)),
            hitl_webhook_url=self.text("HITL_WEBHOOK_URL").strip(),
            phone_notify_url=self.text("OPERON_PHONE_NOTIFY_URL").strip(),
            remote=self.flag("OPERON_REMOTE", "off"),
            remote_port=self.port("OPERON_REMOTE_PORT", 8081),
            remote_user=self.text("OPERON_REMOTE_USER").strip(),
            config_dir=self.path("OPERON_CONFIG_DIR"),
            runtime_root=self.path("OPERON_RUNTIME_ROOT"),
            runs_root=self.path("OPERON_RUNS_ROOT"),
            browser_artifacts_root=self.path("OPERON_BROWSER_ARTIFACTS_ROOT"),
            desktop_artifacts_root=self.path("OPERON_DESKTOP_ARTIFACTS_ROOT"),
            test_artifacts_root=self.path("OPERON_TEST_ARTIFACTS_ROOT"),
            gemini_api_key=self.raw("GEMINI_API_KEY"),
            google_api_key=self.raw("GOOGLE_API_KEY"),
            gemini_model=self.text("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            gemini_api_base_url=self.text("GEMINI_API_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/models"),
            use_vertex=self.text("OPERON_USE_VERTEX").lower() in {"1", "true", "yes"},
            vertex_project=self.raw("VERTEX_PROJECT"),
            vertex_location=self.text("VERTEX_LOCATION", "us-central1"),
            model_profile=self.stripped("OPERON_MODEL_PROFILE"),
            model_registry=self.stripped("OPERON_MODEL_REGISTRY"),
            anthropic_api_key=self.raw("ANTHROPIC_API_KEY"),
            openweight_api_key=self.stripped("OPENWEIGHT_API_KEY") or None,
            anthropic_api_base_url=self.or_default("ANTHROPIC_API_BASE_URL", "https://api.anthropic.com/v1/messages"),
            claude_zoom=self.flag("OPERON_CLAUDE_ZOOM"),
            openai_api_key=self.raw("OPENAI_API_KEY"),
            openai_api_base_url=self.stripped("OPENAI_API_BASE_URL"),
            desktop_backend=self.stripped("OPERON_DESKTOP_BACKEND", "computer_use"),
            desktop_model=self.or_default("OPERON_DESKTOP_MODEL", "gemini-3.5-flash-lite"),
            desktop_thinking=thinking("OPERON_DESKTOP_THINKING"),
            browser_backend=self.stripped("OPERON_BROWSER_BACKEND", "computer_use"),
            browser_model=self.or_default("OPERON_BROWSER_MODEL", "gemini-3.5-flash-lite"),
            browser_thinking=thinking("OPERON_BROWSER_THINKING"),
            parallel_runs=max(1, self.number("OPERON_PARALLEL_RUNS", "1", int, fatal=False)),
            settle_detect=self.flag("OPERON_SETTLE_DETECT", "off"),
            browser_profile=self.flag_or_default("OPERON_BROWSER_PROFILE", True),
            browser_har_dir=self.path("OPERON_BROWSER_HAR_DIR"),
            browser_extra_headers=self.headers("OPERON_BROWSER_EXTRA_HEADERS"),
            browser_allow_private=self.flag_or_default("OPERON_BROWSER_ALLOW_PRIVATE", False),
            fresh_look=fresh_look,
            gemini_safety=gemini_safety,
            auto_confirm=self.flag("OPERON_AUTO_CONFIRM", "off"),
            settle_max_s=min(15.0, max(0.5, self.number("OPERON_SETTLE_MAX_S", "3.0", float, fatal=False))),
            change_note=self.flag("OPERON_CHANGE_NOTE", "off"),
            unchanged_note=self.flag("OPERON_UNCHANGED_NOTE", "off"),
            smart_capture=self.flag("OPERON_SMART_CAPTURE", "off"),
            max_task_usd=self.limit("OPERON_MAX_TASK_USD", "1.0"),
            max_task_minutes=self.limit("OPERON_MAX_TASK_MINUTES", "30"),
            max_step_seconds=self.limit("OPERON_MAX_STEP_SECONDS", "300"),
            running_plan=self.flag("OPERON_RUNNING_PLAN", "off"),
            loop_flag=self.flag("OPERON_LOOP_FLAG", "off"),
            stuck_model=self.stripped("OPERON_STUCK_MODEL"),
            focus_guard=self.flag("OPERON_FOCUS_GUARD", "off"),
            dpi_aware=self.flag("OPERON_DPI_AWARE", "off"),
            capture_backend=capture_backend,
            checkpoints=self.flag("OPERON_CHECKPOINTS", "on"),
            subtask_planner=self.flag("OPERON_SUBTASK_PLANNER", "off"),
            subtask_planner_model=self.or_default("OPERON_SUBTASK_PLANNER_MODEL", "claude-haiku-5-5"),
            done_check=self.flag("OPERON_DONE_CHECK", "off"),
            done_check_model=self.or_default("OPERON_DONE_CHECK_MODEL", "gemini-3.5-flash-lite"),
            intent_check=self.flag("OPERON_INTENT_CHECK", "off"),
            intent_check_model=self.or_default("OPERON_INTENT_CHECK_MODEL", "gemini-3.5-flash-lite"),
            lessons=self.flag("OPERON_LESSONS", "off"),
            lesson_model=self.or_default("OPERON_LESSON_MODEL", "gemini-3.5-flash-lite"),
            done_proof=self.flag("OPERON_DONE_PROOF", "off"),
            batch_hint=self.flag("OPERON_BATCH_HINT", "off"),
            give_up_line=self.flag("OPERON_GIVE_UP_LINE", "off"),
            exact_task=self.flag("OPERON_EXACT_TASK", "off"),
            ask_user=self.flag("OPERON_ASK_USER", "off"),
            wait_before_giving_up=self.flag("OPERON_WAIT_BEFORE_GIVING_UP", "off"),
            keep_screenshots=max(0, self.number("OPERON_KEEP_SCREENSHOTS", "0", int, fatal=False)),
            short_context=self.flag("OPERON_SHORT_CONTEXT", "off"),
            trust_gate=self.text("OPERON_TRUST_GATE", "on").strip().lower() not in {"off", "false", "0", "no"},
            click_text=self.flag_or_default("OPERON_CLICK_TEXT", REAL_PC_CLICK_TEXT_DEFAULT and real_pc),
            trust_deny=_split(self.text("OPERON_TRUST_DENY"), lower=True),
            trust_confirm=_split(self.text("OPERON_TRUST_CONFIRM"), lower=True),
            trust_allow_domains=_split(self.text("OPERON_TRUST_ALLOW_DOMAINS"), lower=True),
            trust_categories=self.flag_or_default("OPERON_TRUST_CATEGORIES", REAL_PC_TRUST_CATEGORIES_DEFAULT and real_pc),
            secrets=self.flag("OPERON_SECRETS", "off"),
            keyring=self.choice(
                "OPERON_KEYRING", _KEYRING_ALIASES.get(keyring_raw, keyring_raw), {"auto", "on", "off"}, "auto"
            ),
            trust_category_list=_split(self.text("OPERON_TRUST_CATEGORY_LIST"), lower=True),
            permission_mode=permission,
            allowed_file_roots=_split(self.text("OPERON_ALLOWED_FILE_ROOTS")),
            work_folder=self.text("OPERON_WORK_FOLDER").strip(),
            tools=self.raw("OPERON_TOOLS"),
            structure=self.flag("OPERON_STRUCTURE", "off"),
            structure_read=self.flag("OPERON_STRUCTURE_READ", "off"),
            task_files=self.flag("OPERON_TASK_FILES", "off"),
            zoom=zoom_mode,
            zoom_min_side=max(1, self.number("OPERON_ZOOM_MIN_SIDE", str(zoom_mod.DEFAULT_MIN_SIDE), int, fatal=False)),
            zoom_factor=min(6.0, max(1.5, self.number("OPERON_ZOOM_FACTOR", str(zoom_mod.DEFAULT_FACTOR), float, fatal=False))),
            environment=environment,
            desktop_platform=platform,
            sandbox_memory_mb=sandbox_int("OPERON_SANDBOX_MEMORY_MB", 0),
            sandbox_start_timeout=sandbox_int("OPERON_SANDBOX_START_TIMEOUT", 240),
            container_image=self.text("OPERON_CONTAINER_IMAGE").strip(),
            container_start_timeout=sandbox_int("OPERON_CONTAINER_START_TIMEOUT", 120),
            container_ca_bundle=self.text("OPERON_CONTAINER_CA_BUNDLE").strip(),
            dockur_image=self.stripped("OPERON_DOCKUR_IMAGE", "dockurr/windows:5.14"),
            dockur_pull=self.flag("OPERON_DOCKUR_PULL", "off"),
            dockur_port=min(65535, max(0, sandbox_int("OPERON_DOCKUR_PORT", 0))),
            dockur_ram=self.stripped("OPERON_DOCKUR_RAM", "4G"),
            dockur_cpus=max(1, sandbox_int("OPERON_DOCKUR_CPUS", 2)),
            dockur_disk=self.stripped("OPERON_DOCKUR_DISK", "64G"),
            dockur_version=self.stripped("OPERON_DOCKUR_VERSION", "11"),
            dockur_storage=self.text("OPERON_DOCKUR_STORAGE").strip(),
            dockur_python_url=self.stripped(
                "OPERON_DOCKUR_PYTHON_URL", "https://www.python.org/ftp/python/3.14.0/python-3.14.0-amd64.exe"),
            dockur_boot_timeout=max(30, sandbox_int("OPERON_DOCKUR_BOOT_TIMEOUT", 1800)),
            azure_vm_name=self.text("OPERON_AZURE_VM_NAME").strip(),
            azure_resource_group=self.text("OPERON_AZURE_RESOURCE_GROUP").strip(),
            azure_ssh_user=self.text("OPERON_AZURE_SSH_USER").strip(),
            azure_ssh_known_hosts=self.text("OPERON_AZURE_SSH_KNOWN_HOSTS").strip(),
            azure_ssh_key=self.text("OPERON_AZURE_SSH_KEY").strip(),
            azure_guest_port=min(65535, max(1, sandbox_int("OPERON_AZURE_GUEST_PORT", 8765))),
            azure_local_port=min(65535, max(0, sandbox_int("OPERON_AZURE_LOCAL_PORT", 0))),
            azure_start_timeout=min(3600, max(30, sandbox_int("OPERON_AZURE_START_TIMEOUT", 600))),
            azure_guest_timeout=min(1800, max(10, sandbox_int("OPERON_AZURE_GUEST_TIMEOUT", 180))),
            osworld_url=self.text("OPERON_OSWORLD_URL").strip(),
            osworld_post_action_wait_s=min(
                10.0, max(0.0, self.number("OPERON_OSWORLD_POST_ACTION_WAIT_S", "2", float, fatal=False))),
            waa_url=self.text("OPERON_WAA_URL").strip(),
            waa_post_action_wait_s=min(
                10.0, max(0.0, self.number("OPERON_WAA_POST_ACTION_WAIT_S", "2", float, fatal=False))),
            browser_width=self.number("BROWSER_WIDTH", "1920", int, fatal=True),
            browser_height=self.number("BROWSER_HEIGHT", "1080", int, fatal=True),
            browser_headless=self.text("BROWSER_HEADLESS", "false").lower() == "true",
            test_safe_mode=self.text("OPERON_TEST_SAFE_MODE", "false").lower() == "true",
            strict_errors=self.flag("OPERON_STRICT_ERRORS"),
            trace=self.text("OPERON_TRACE").lower() in {"1", "true", "yes"},
        )
        return Settings(**values, errors=tuple(self.errors), warnings=tuple(self.warnings))


_ENV_NAMES: tuple[str, ...] = tuple(Settings.env_names().values())
_lock = threading.Lock()
_cached: tuple[tuple[str | None, ...], Settings] | None = None


# KAN-639: the fields one task may have its own value of, one for each on/off ability. Never the trust gate, a
# limit, a key, a model address, the permission mode or a file root.
TASK_FIELDS = frozenset({
    "ask_user", "batch_hint", "browser_profile", "change_note", "done_check", "done_proof", "focus_guard",
    "fresh_look", "intent_check", "lessons", "loop_flag", "running_plan", "secrets", "settle_detect",
    "smart_capture", "structure", "structure_read", "stuck_model", "subtask_planner", "task_files", "tools", "zoom",
})


# The switches that stop or pause an action: a task may add one, never take away one the server has on.
TASK_GUARDS = ("focus_guard", "fresh_look", "intent_check")
# The switches that start calls to another model, with its company and the setting that names it.
HELPER_MODELS = {
    "subtask_planner": ("anthropic", "subtask_planner_model"),
    "done_check": ("gemini", "done_check_model"),
    "intent_check": ("gemini", "intent_check_model"),
    "lessons": ("gemini", "lesson_model"),
}


def _priced(company: str, model: str) -> bool:
    """Whether ``model`` has a list price, spelled exactly so: every catalog id is lower case."""
    from operon.models.catalog import catalog
    from operon.models.usage import price_date

    return catalog().price(company, model, price_date()) is not None


def stuck_model_problem(model: str) -> str | None:
    """OPERON_STUCK_MODEL must be a priced Gemini model, spelled as the catalog has it since it is sent as written:
    an unpriced one would count $0 against the dollar cap."""
    if not model or model.startswith("gemini-") and _priced("gemini", model):
        return None
    return f"OPERON_STUCK_MODEL={model!r} is not a Gemini model with a price in the model catalog"


def task_setting_problem(server: Settings, changes: Mapping[str, Any]) -> str | None:
    """Why a task must not have ``changes`` (fields of :data:`TASK_FIELDS`) over ``server``, or None (KAN-639)."""
    from operon.agent.actions import zoom
    from operon.agent.perception import fresh_look
    from operon.agent.tools import RUN_SHELL, enabled_tools, unknown_tools

    for name, value in changes.items():
        kind = Settings.model_fields[name].annotation
        assert kind is not None  # every setting is typed
        try:
            TypeAdapter(kind).validate_python(value, strict=True)
        except ValidationError:
            return f"{name} cannot be {value!r}: that is not the kind of value this setting takes"
        if name == "zoom" and value not in zoom.MODES:
            return f"zoom cannot be {value!r}: it is one of {', '.join(sorted(zoom.MODES))}"
        if name == "fresh_look" and value not in fresh_look.MODES:
            return f"fresh_look cannot be {value!r}: it is one of {', '.join(sorted(fresh_look.MODES))}"
        if name == "tools" and value is not None and (unknown := unknown_tools(value)):
            return f"tools cannot name {', '.join(unknown)}: Operon has no such tool"
        if value == getattr(server, name):
            continue
        # Of fresh_look's modes only "on" stops an action, so only taking "on" away removes a guard.
        removed = getattr(server, name) == fresh_look.ON if name == "fresh_look" else not value
        if name in TASK_GUARDS and removed:
            return f"a task cannot switch off {name}, which this computer has on"
        if name == "browser_profile" and value:
            return "a task cannot switch on browser_profile, which this computer has off"
        if name == "secrets" and value and not server.trust_gate:
            return "a task cannot switch on secrets while the trust gate is off"
        if name == "tools" and not server.trust_gate and value is not None and RUN_SHELL in enabled_tools(value):
            if RUN_SHELL not in enabled_tools("on" if server.tools is None else server.tools):
                return "a task cannot switch on run_shell while the trust gate is off"
        if name in HELPER_MODELS and value:
            company, setting = HELPER_MODELS[name]
            model = getattr(server, setting)
            if not _priced(company, model.strip().lower()):  # spend counting prices this spelling too
                return f"{name} would call {model!r}, which Operon has no price for, so no dollar limit could count it"
        if name == "stuck_model" and (problem := stuck_model_problem(value)):
            return problem
    return None


class _TaskSettings:
    """One scope's changes, and the settings they last made."""

    def __init__(self, changes: dict[str, Any]) -> None:
        self.changes = changes
        self.made: tuple[Settings, Settings] | None = None  # (the server's, with the changes)

    def over(self, server: Settings) -> Settings:
        made = self.made
        if made is None or made[0] is not server:
            made = self.made = (server, server.model_copy(update=self.changes))
        return made[1]


_task: ContextVar[_TaskSettings | None] = ContextVar("operon_task_settings", default=None)


@contextmanager
def task_settings_scope(changes: Mapping[str, Any]) -> Iterator[None]:
    """Inside, ``get_settings()`` has ``changes`` (field name -> parsed value) over the server's settings (KAN-639).
    Context-local: child tasks and ``asyncio.to_thread`` see it, other tasks do not. Refuses a field outside
    :data:`TASK_FIELDS`, and whatever :func:`task_setting_problem` names.
    The refusals run when the scope opens; a change of the server's settings after that does not reach it."""
    refused = sorted(set(changes) - TASK_FIELDS)
    if refused:
        raise ValueError(f"a task cannot have its own {', '.join(refused)}")
    if problem := task_setting_problem(_server_settings(), changes):
        raise ValueError(problem)
    outer = _task.get()
    token = _task.set(_TaskSettings({**(outer.changes if outer else {}), **changes}))
    try:
        yield
    finally:
        _task.reset(token)


@contextmanager
def server_settings_scope() -> Iterator[None]:
    """Inside, no task's own settings apply: for what outlives a task, such as a loop or a machine."""
    token = _task.set(None)
    try:
        yield
    finally:
        _task.reset(token)


def in_task_settings() -> bool:
    return _task.get() is not None


def get_settings() -> Settings:
    """The current settings: the server's, with a task's own changes inside ``task_settings_scope``."""
    task = _task.get()
    server = _server_settings()
    return server if task is None else task.over(server)


def _server_settings() -> Settings:
    """The server's settings, re-parsed only when one of their variables changed."""
    global _cached
    key = tuple(os.environ.get(name) for name in _ENV_NAMES)
    cached = _cached
    if cached is not None and cached[0] == key:
        return cached[1]
    with _lock:
        settings = Settings.from_env(dict(os.environ))
        _cached = (key, settings)
        return settings


class SettingsError(RuntimeError):
    """Raised at startup when a setting cannot be used."""


def startup_problems(settings: Settings | None = None) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` for the current settings, including model/backend checks."""
    from operon.api.runtime_config import validate_modes

    current = settings or get_settings()
    warnings = list(current.warnings)
    if current.click_text and not ocr_available():
        warnings.append(
            "click text is on (OPERON_CLICK_TEXT, explicitly or by default) but the [ocr] extra is not installed, "
            'so click labels are NOT being read and a coordinate click is not judged by its label; '
            'install it with: pip install -e ".[ocr]"'
        )
    return [*current.errors, *validate_modes(current)], warnings


def ocr_available() -> bool:
    """Whether the optional [ocr] extra (RapidOCR) can be imported (KAN-235)."""
    return importlib.util.find_spec("rapidocr") is not None


def check_startup_settings(settings: Settings | None = None) -> Settings:
    """Validate the settings once at startup: log warnings, raise on errors."""
    current = settings or get_settings()
    errors, warnings = startup_problems(current)
    for warning in warnings:
        logger.warning("setting warning: %s", warning)
    if errors:
        joined = "\n  - ".join(errors)
        raise SettingsError(f"Invalid Operon runtime configuration:\n  - {joined}")
    return current
