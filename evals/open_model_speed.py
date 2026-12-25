"""How long one Operon step takes on a small open model on GitHub's free runner (KAN-527; Vickey, 2026-12-24).

    python -m evals.open_model_speed fetch   --model qwen3-vl-2b --dir MODELS
    python -m evals.open_model_speed convert --model qwen3-vl-2b --dir MODELS
    python -m evals.open_model_speed shots   --url http://localhost:5000 --out SHOTS
    python -m evals.open_model_speed measure --model qwen3-vl-2b --dir MODELS --shots SHOTS --condition running --out OUT
    python -m evals.open_model_speed report  --model qwen3-vl-2b --dir MODELS --out OUT

A free trial that only measures: not a benchmark, not a score, not a decision to use open models. llama.cpp serves the
model in Docker on 127.0.0.1 and it gets the real Operon step request (one screenshot, one action), built by Operon's
own model adapter: first steps with the prompt cache off, then whole runs of four steps with it on, because later steps
send more screenshots. Nothing here calls a paid model. ``fetch``, ``convert``, ``shots`` and ``report`` need only the
standard library; ``measure`` imports ``operon``. Exit 0 also when the answer is "too slow"; 1 only when it could not
measure.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

# llama.cpp b13681 (MIT), its "full" image: llama-server, llama-quantize and convert_hf_to_gguf.py in /app.
IMAGE = "ghcr.io/ggml-org/llama.cpp:full@sha256:99b8384a4cea2d1e4b6621e8e79728e291878fb6d804a6e40576efed17987160"
SERVER = "operon-speed-server"
PORT = 8081  # OSWorld's desktop container already holds 8080
THREADS = 4
CTX_SIZE = 8192
LOAD_TIMEOUT_S = 600.0
REQUEST_TIMEOUT_S = 300.0
STEP_LIMIT_S = 60.0  # the stop sign: a median step slower than this is too slow
REPEATS = 3
BUDGET_MINUTES = 20.0  # for each pass (prompt cache off, then on)
# Picture sizes by name, as max_pixels for Operon's smart resize; None is the qwen3-vl profile's own.
SIZES: dict[str, int | None] = {"about 1280x720": 1280 * 720, "profile's normal": None}
SHOTS: dict[str, str] = {
    "desktop": "Open the Files application.",
    "gedit": "Type the word hello into the text editor.",
    "chrome": "Click the address bar and type example.com.",
}
# The second pass: short whole runs, one fixed task, so later steps carry the history Operon's adapter really sends.
RUNS = 2  # of each picture size
RUN_SHOTS = ("desktop", "gedit", "chrome", "desktop")
RUN_TASK = "Write the word hello in the text editor and save the file."
LATER_STEPS = (3, 4)  # the steps that send three screenshots
FIRST, LATER = "first step, cache off", "steps 3 and 4 of a run, cache on"
CONDITIONS = ("running", "stopped")
GB = 1e9

GUI_OWL_REVISION = "528ceaec795bbfbe6103bd79e03db849feadfb24"
QWEN_REVISION = "52d6c8ffea26cc873ac5ad116f8631268d7eb503"
# files: (name, size or None, sha256 or None); a file with no checksum is pinned by the revision.
MODELS: dict[str, dict[str, Any]] = {
    "gui-owl-1.5-2b": {
        "title": "GUI-Owl 1.5 2B Instruct (Q4_K_M, converted here)",
        "repo": "mPLUG/GUI-Owl-1.5-2B-Instruct",
        "revision": GUI_OWL_REVISION,
        "convert": True,
        "files": [
            ("model.safetensors", 4255140312, "f6847dd4ded9506962f75dbc254346d16bb8173fec3a16b31088ded0eb439186"),
            *((name, None, None) for name in (
                "chat_template.json", "config.json", "generation_config.json", "merges.txt",
                "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                "video_preprocessor_config.json", "vocab.json")),
        ],
        "model": "gui-owl-1.5-2b-Q4_K_M.gguf",
        "mmproj": "mmproj-gui-owl-1.5-2b-Q8_0.gguf",
    },
    "qwen3-vl-2b": {
        "title": "Qwen3-VL 2B Instruct (official Q4_K_M)",
        "repo": "Qwen/Qwen3-VL-2B-Instruct-GGUF",
        "revision": QWEN_REVISION,
        "convert": False,
        "files": [
            ("Qwen3VL-2B-Instruct-Q4_K_M.gguf", 1107409952,
             "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae"),
            ("mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf", 445053216,
             "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82"),
        ],
        "model": "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
        "mmproj": "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
    },
}

Run = Callable[..., subprocess.CompletedProcess]
Open = Callable[..., Any]


class CannotMeasure(RuntimeError):
    """Something broke, so there is no answer (not the same as "too slow")."""


def _print(text: str) -> None:
    print(text, flush=True)


def _free_gb(path: Path) -> float:
    return round(shutil.disk_usage(path).free / GB, 2)


def _docker(run: Run, args: list[str], timeout: float = 300.0) -> str:
    done = run(["docker", *args], capture_output=True, text=True, check=False, timeout=timeout)
    if done.returncode != 0:
        raise CannotMeasure(f"docker {args[0]} failed ({done.returncode}): {((done.stderr or '') + (done.stdout or ''))[-2000:]}")
    return done.stdout or ""


# ── fetch and convert ───────────────────────────────────────────────────────


def download(url: str, target: Path, size: int | None, sha256: str | None, *, opener: Open = urllib.request.urlopen,
             attempts: int = 4, sleep: Callable[[float], None] = time.sleep) -> None:
    """Fetch ``url`` to ``target``, again after a dropped download; refuse a wrong size or checksum."""
    for attempt in range(1, attempts + 1):
        digest, received = hashlib.sha256(), 0
        try:
            with opener(url, timeout=120) as response, target.open("wb") as out:
                length = response.headers.get("Content-Length")
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
            if length is not None and received < int(length):
                raise OSError(f"the download stopped at {received} of {length} bytes")
        except OSError as exc:
            target.unlink(missing_ok=True)
            if attempt == attempts:
                raise CannotMeasure(f"{target.name}: {exc}") from exc
            _print(f"{target.name}: {exc}; trying again ({attempt} of {attempts - 1})")
            sleep(5 * attempt)
            continue
        if (size is not None and received != size) or (sha256 is not None and digest.hexdigest() != sha256):
            target.unlink(missing_ok=True)
            raise CannotMeasure(f"{target.name}: got {received} bytes with sha256 {digest.hexdigest()}, "
                                f"not the pinned {size} bytes and {sha256}; refusing the file")
        return


def fetch(model: str, folder: Path, *, opener: Open = urllib.request.urlopen) -> None:
    spec = MODELS[model]
    into = folder / "hf" if spec["convert"] else folder
    into.mkdir(parents=True, exist_ok=True)
    disk = {"free_gb_before": _free_gb(folder)}
    for name, size, sha256 in spec["files"]:
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
        download(url, into / name, size, sha256, opener=opener)
        _print(f"got {name} ({(into / name).stat().st_size} bytes)")
    (folder / "disk.json").write_text(json.dumps(disk) + "\n", encoding="utf-8")


def tool_args(folder: Path, entrypoint: str, *args: str) -> list[str]:
    return ["run", "--rm", "-v", f"{folder.resolve()}:/models", "--entrypoint", entrypoint, IMAGE, *args]


def convert(model: str, folder: Path, *, run: Run = subprocess.run) -> None:
    """Make the two GGUF files (when the maker publishes none), deleting the big intermediates on the way."""
    spec = MODELS[model]
    listing = _docker(run, ["run", "--rm", "--entrypoint", "ls", IMAGE, "/app"], 900.0).split()
    _print(f"ls /app: {' '.join(listing)}")
    missing = [n for n in ("llama-server", "llama-quantize", "convert_hf_to_gguf.py") if n not in listing]
    if missing:
        raise CannotMeasure(f"the llama.cpp image has no {', '.join(missing)} in /app")
    if spec["convert"]:
        f16 = "model-f16.gguf"
        script = "/app/convert_hf_to_gguf.py"
        _docker(run, tool_args(folder, "python3", script, "/models/hf", "--outtype", "f16",
                               "--outfile", f"/models/{f16}"), 3600.0)
        _docker(run, tool_args(folder, "python3", script, "/models/hf", "--mmproj", "--outtype", "q8_0",
                               "--outfile", f"/models/{spec['mmproj']}"), 3600.0)
        shutil.rmtree(folder / "hf", ignore_errors=True)
        _docker(run, tool_args(folder, "/app/llama-quantize", f"/models/{f16}", f"/models/{spec['model']}",
                               "Q4_K_M", str(THREADS)), 3600.0)
        (folder / f16).unlink(missing_ok=True)
    files = {}
    for name in (spec["model"], spec["mmproj"]):
        if not (folder / name).is_file():
            raise CannotMeasure(f"no {name} after the conversion")
        files[name] = (folder / name).stat().st_size
    disk_file = folder / "disk.json"
    disk = json.loads(disk_file.read_text(encoding="utf-8")) if disk_file.exists() else {}
    disk.update(free_gb_after=_free_gb(folder), files=files)
    disk_file.write_text(json.dumps(disk) + "\n", encoding="utf-8")
    _print(json.dumps(disk))


# ── screenshots ─────────────────────────────────────────────────────────────


def take_shots(url: str, out: Path, *, opener: Open | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
    """The plain desktop, then gedit, then Chrome, from the running OSWorld desktop."""
    send = opener or urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    out.mkdir(parents=True, exist_ok=True)
    for name, command in (("desktop", None), ("gedit", ["gedit"]), ("chrome", ["google-chrome"])):
        if command:
            request = urllib.request.Request(f"{url}/setup/launch", method="POST",
                                             data=json.dumps({"command": command, "shell": False}).encode(),
                                             headers={"Content-Type": "application/json"})
            with send(request, timeout=60) as response:
                _print(f"launch {name}: {response.status}")
            sleep(20)
        with send(f"{url}/screenshot", timeout=60) as response:
            (out / f"{name}.png").write_bytes(response.read())
        _print(f"screenshot {name}: {(out / f'{name}.png').stat().st_size} bytes")


# ── measure ─────────────────────────────────────────────────────────────────


def server_args(folder: Path, model: str, *, cache: bool) -> list[str]:
    spec = MODELS[model]
    args = ["run", "-d", "--name", SERVER, "-p", f"127.0.0.1:{PORT}:8080", "-v", f"{folder.resolve()}:/models:ro",
            "--entrypoint", "/app/llama-server", IMAGE, "-m", f"/models/{spec['model']}",
            "--mmproj", f"/models/{spec['mmproj']}", "--host", "0.0.0.0", "--port", "8080",
            "--threads", str(THREADS), "--ctx-size", str(CTX_SIZE), "--jinja", "--parallel", "1", "--no-ui",
            # No host-memory cache of older prompts: a repeated screenshot would come back nearly free.
            "--cache-ram", "0"]
    return args if cache else [*args, "--no-cache-prompt"]


def _number(path: Path, key: str) -> int | None:
    """The value after ``key`` in a /proc file."""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts and parts[0].rstrip(":") == key:
                return int(parts[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


class Memory:
    """Peak of the server container and the machine's lowest free memory, sampled in a thread."""

    def __init__(self, container_id: str, *, run: Run = subprocess.run, proc: Path = Path("/proc"),
                 cgroup: Path = Path("/sys/fs/cgroup/system.slice"), every_s: float = 1.0) -> None:
        self.scope = cgroup / f"docker-{container_id}.scope"
        self.run, self.proc, self.every_s = run, proc, every_s
        self.peak_bytes: int | None = None
        self.min_available_kb: int | None = None
        self.max_swap_kb = 0
        self.oom_before = _number(proc / "vmstat", "oom_kill")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _container_bytes(self) -> int | None:
        for name in ("memory.peak", "memory.current"):
            try:
                return int((self.scope / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
        try:
            done = self.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", SERVER],
                            capture_output=True, text=True, check=False, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        used = (done.stdout or "").split("/")[0].strip()
        for unit, factor in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
            if used.endswith(unit):
                return int(float(used[: -len(unit)]) * factor)
        return None

    def sample(self) -> None:
        used = self._container_bytes()
        if used:
            self.peak_bytes = max(used, self.peak_bytes or 0)
        meminfo = self.proc / "meminfo"
        free = _number(meminfo, "MemAvailable")
        if free is not None:
            self.min_available_kb = free if self.min_available_kb is None else min(free, self.min_available_kb)
        total, left = _number(meminfo, "SwapTotal"), _number(meminfo, "SwapFree")
        if total is not None and left is not None:
            self.max_swap_kb = max(self.max_swap_kb, total - left)

    def __enter__(self) -> Memory:
        def loop() -> None:
            while not self._stop.is_set():
                self.sample()
                self._stop.wait(self.every_s)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=60)
        self.sample()

    def result(self) -> dict[str, Any]:
        after = _number(self.proc / "vmstat", "oom_kill")
        return {
            "peak_container_gb": None if self.peak_bytes is None else round(self.peak_bytes / GB, 2),
            "min_available_gb": None if self.min_available_kb is None else round(self.min_available_kb * 1024 / GB, 2),
            "max_swap_gb": round(self.max_swap_kb * 1024 / GB, 2),
            "machine_oom_kills": (after - self.oom_before) if after is not None and self.oom_before is not None else 0,
        }


def server_state(run: Run = subprocess.run) -> dict[str, Any]:
    out = _docker(run, ["inspect", "--format", "{{json .State}}", SERVER])
    state = json.loads(out)
    return {"running": bool(state.get("Running")), "exit_code": state.get("ExitCode"),
            "oom": bool(state.get("OOMKilled")) or state.get("ExitCode") == 137}


def healthy(url: str) -> bool:
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"{url}/health", timeout=10) as response:
            return response.status == 200
    except OSError:  # not up yet, or 503 while loading
        return False


def wait_until_loaded(*, run: Run, ready: Callable[[str], bool], clock: Callable[[], float],
                      sleep: Callable[[float], None], started: float) -> float | None:
    """Seconds to load, or None when the server ran out of memory."""
    while True:
        if ready(f"http://127.0.0.1:{PORT}"):
            return round(clock() - started, 1)
        state = server_state(run)
        if state["oom"]:
            return None
        if not state["running"] or clock() - started >= LOAD_TIMEOUT_S:
            logs = run(["docker", "logs", "--tail", "80", SERVER], capture_output=True, text=True, check=False, timeout=60)
            why = "exited" if not state["running"] else f"was not ready after {LOAD_TIMEOUT_S:.0f} s"
            raise CannotMeasure(f"llama-server {why}: {((logs.stdout or '') + (logs.stderr or ''))[-4000:]}")
        sleep(2)


class Step:
    """One real Operon step: a screenshot goes through the model adapter and comes back as a decision."""

    def __init__(self, model: str, max_pixels: int | None, work: Path, *, transport: Any = None) -> None:
        import operon
        from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
        from operon.agent.backends.model_adapter.registry import load_registry
        from operon.agent.backends.model_adapter.transports import ModelTransportError
        from operon.agent.backends.model_adapter.transports.openai_compat import (
            OpenAICompatClient,
        )

        profile = load_registry()["qwen3-vl-32b"]
        image = profile.image if max_pixels is None else profile.image.model_copy(update={"max_pixels": max_pixels})
        profile = profile.model_copy(update={"model": model, "base_url": f"http://127.0.0.1:{PORT}/v1", "image": image})
        client = OpenAICompatClient(profile, timeout_seconds=REQUEST_TIMEOUT_S, max_retries=0, transport=transport)
        self.seen: dict[str, Any] = {}
        seen = self.seen

        class Recorder:
            def latest_usage(self) -> Any:
                return client.latest_usage()

            async def chat(self, messages: list[dict[str, Any]], *, tools: Any) -> dict[str, Any]:
                try:
                    body = await client.chat(messages, tools=tools)
                except ModelTransportError as exc:
                    seen["cause"] = exc.__cause__
                    raise
                seen["body"] = body
                return body

        self.backend = ModelAdapterBackend(
            profile=profile, client=Recorder(), environment="desktop",
            task_prompt_path=Path(operon.__file__).parent / "prompts" / "model_adapter_task_prompt.txt")
        self.work = work
        self.count = 0
        self.state: Any = None  # the run in progress

    async def __call__(self, shot: Path, task: str, step: int = 1) -> dict[str, Any]:
        """Step 1 starts a new run; a later step goes on in it, with the history the adapter keeps."""
        import httpx
        from PIL import Image

        from operon.agent.backends.base import BackendCompatibilityError
        from operon.agent.backends.model_adapter.backend import INVALID_PREFIX
        from operon.models.capture import CaptureFrame
        from operon.models.common import RunStatus
        from operon.models.execution import ExecutedAction
        from operon.models.state import AgentState

        if step == 1:
            self.count += 1
            run_id = f"speed-{self.count}-{time.monotonic_ns()}"
            self.state = AgentState(run_id=run_id, intent=task, status=RunStatus.RUNNING)
        state = self.state
        folder = self.work / state.run_id / f"step_{step}"
        folder.mkdir(parents=True, exist_ok=True)
        picture = folder / "screen.png"
        shutil.copy(shot, picture)
        with Image.open(picture) as image:
            width, height = image.size
        self.seen.clear()
        started = time.monotonic()
        try:
            perception = await self.backend.perceive(
                CaptureFrame(artifact_path=str(picture), width=width, height=height), state)
            decision = await self.backend.choose_action(state, perception)
        except BackendCompatibilityError as exc:
            timed_out = isinstance(self.seen.get("cause"), httpx.TimeoutException)
            return {"seconds": round(time.monotonic() - started, 2), "outcome": "timeout" if timed_out else "error",
                    "note": str(exc)[:300]}
        # Nothing runs here: the next step is told the action worked, as in a run where it did.
        state.action_history.append(ExecutedAction(action=decision.action, success=True, detail="ok"))
        seconds = round(time.monotonic() - started, 2)
        body = self.seen.get("body") or {}
        usage, timings = body.get("usage") or {}, body.get("timings") or {}
        parsed = not decision.rationale.startswith(INVALID_PREFIX)
        action = decision.action.action_type.value if parsed else decision.rationale[:200]
        return {"seconds": seconds, "outcome": "ok", "parsed": parsed, "action": action,
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "prompt_ms": timings.get("prompt_ms"), "predicted_ms": timings.get("predicted_ms"),
                "cached_tokens": timings.get("cache_n"), "tokens_per_second": timings.get("predicted_per_second"),
                "prompt_tokens_per_second": timings.get("prompt_per_second")}


def plan_calls() -> list[tuple[str, str]]:
    """(screenshot, size) in rounds, so a short budget still covers every size; neighbours never share a screenshot."""
    return [(shot, size) for _ in range(REPEATS) for size in SIZES for shot in SHOTS]


def plan_runs() -> list[str]:
    """The size of each run of the second pass, taking turns, so a short budget still covers every size."""
    return [size for _ in range(RUNS) for size in SIZES]


def measure(model: str, folder: Path, shots: Path, condition: str, out: Path, *, run: Run = subprocess.run,
            ready: Callable[[str], bool] = healthy, memory: Callable[[str], Memory] = Memory,
            step_for: Callable[[str, int | None, Path], Any] | None = None, clock: Callable[[], float] = time.monotonic,
            sleep: Callable[[float], None] = time.sleep, budget_s: float = BUDGET_MINUTES * 60) -> dict[str, Any]:
    """Both passes (first steps with the prompt cache off, then whole runs with it on) for one desktop condition.

    Each pass has ``budget_s`` to start calls, so a slow first pass cannot leave the later steps unmeasured. Writes
    the JSON after every call.
    """
    missing = [name for name in SHOTS if not (shots / f"{name}.png").is_file()]
    if missing:
        raise CannotMeasure(f"no screenshot for {', '.join(missing)} in {shots}")
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work" / condition
    make = step_for or (lambda m, px, w: Step(m, px, w))
    result: dict[str, Any] = {"model": model, "condition": condition, "calls": [], "warmups": [], "passes": [],
                              "oom": False}
    target = out / f"measure-{model}-{condition}.json"

    def save() -> None:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    for cache in (False, True):
        label = "on" if cache else "off"
        if result["oom"]:
            break
        run(["docker", "rm", "-f", SERVER], capture_output=True, text=True, check=False, timeout=120)
        started = clock()
        container_id = _docker(run, server_args(folder, model, cache=cache)).strip()
        watch = memory(container_id)
        info: dict[str, Any] = {"cache": label}
        with watch:
            info["load_seconds"] = wait_until_loaded(run=run, ready=ready, clock=clock, sleep=sleep, started=started)
            if info["load_seconds"] is None:
                result["oom"] = True
            else:
                _print(f"{condition}, cache {label}: loaded in {info['load_seconds']} s")
                steps = {size: make(model, pixels, work) for size, pixels in SIZES.items()}
                last = list(SHOTS)[-1]  # the warm-up's screenshot differs from the first counted one
                groups: list[list[tuple[str, str, str, int]]] = [[(last, next(iter(SIZES)), SHOTS[last], 1)]]
                if cache:
                    groups += [[(shot, size, RUN_TASK, number) for number, shot in enumerate(RUN_SHOTS, 1)]
                               for size in plan_runs()]
                else:
                    groups += [[(shot, size, SHOTS[shot], 1)] for shot, size in plan_calls()]
                total, made, began = sum(map(len, groups)) - 1, -1, clock()
                # One event loop for the whole pass: each step's HTTP client keeps its connection between calls.
                with asyncio.Runner() as runner:
                    for index, group in enumerate(groups):
                        if result["oom"]:
                            break
                        for shot, size, task, number in group:
                            if index and clock() - began >= budget_s:
                                break
                            row = runner.run(steps[size](shots / f"{shot}.png", task, number))
                            made += 1
                            row.update(shot=shot, size=size, cache=label, step=number)
                            result["calls" if index else "warmups"].append(row)
                            _print(f"{'' if index else 'warm-up '}{json.dumps(row)}")
                            save()
                            if row["outcome"] != "ok":
                                state = server_state(run)
                                if state["oom"]:
                                    result["oom"] = True
                                elif not state["running"]:
                                    raise CannotMeasure(
                                        f"llama-server stopped (exit {state['exit_code']}): {row['note']}")
                                break  # without this step's answer the rest would not be later steps of a run
                if made < total:
                    _print(f"{made} of {total} calls made with cache {label}")
        info.update(watch.result())
        result["oom"] = result["oom"] or info["machine_oom_kills"] > 0 or server_state(run)["oom"]
        result["passes"].append(info)
        save()
        run(["docker", "rm", "-f", SERVER], capture_output=True, text=True, check=False, timeout=120)
    if not result["oom"] and not any(row["outcome"] in ("ok", "timeout") for row in result["calls"]):
        raise CannotMeasure(f"no call got an answer with the desktop {condition}")
    save()
    return result


# ── report ──────────────────────────────────────────────────────────────────


def _timed(calls: list[dict[str, Any]], kind: str, size: str) -> list[dict[str, Any]]:
    """The calls behind one table row: first steps with the cache off, or later steps of a run with it on."""
    cache, steps = ("off", (1,)) if kind == FIRST else ("on", LATER_STEPS)
    return [c for c in calls if c["cache"] == cache and c["step"] in steps and c["size"] == size
            and c["outcome"] in ("ok", "timeout")]


def _median(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    return round(statistics.median(values), 1) if values else None


def _worst(passes: list[dict[str, Any]], key: str, pick: Callable[..., Any]) -> Any:
    values = [p[key] for p in passes if p.get(key) is not None]
    return pick(values) if values else None


def _cell(value: Any, unit: str = "") -> str:
    return "-" if value is None else f"{value}{unit}"


def verdict(model: str, running: dict[str, Any] | None) -> str:
    """The stop sign, with the desktop running: a first step and a later step must both be in time at one size."""
    name = MODELS[model]["title"]
    if running is None:
        return f"{name}: could not measure with the desktop running."
    if running["oom"]:
        return f"{name}: stop here: it ran out of memory with the desktop running."
    kinds = {"first step": FIRST, "later step": LATER}
    times: dict[str, dict[str, float | None]] = {}
    for size in SIZES:
        rows = {what: _timed(running["calls"], kind, size) for what, kind in kinds.items()}
        times[size] = {what: statistics.median(c["seconds"] for c in r) if r else None for what, r in rows.items()}

    def known(size: str) -> list[float]:
        return [t for t in times[size].values() if t is not None]

    def words(pairs: list[tuple[str, float]]) -> str:
        return " and ".join(f"the median {what} is {seconds:.1f} s" for what, seconds in pairs)

    passing = [size for size in SIZES if len(known(size)) == len(kinds) and max(known(size)) <= STEP_LIMIT_S]
    if passing:
        size = min(passing, key=lambda s: max(known(s)))
        first, later = known(size)
        return (f"{name}: fits and is fast enough to try the five tasks (median {first:.1f} s for a first step and "
                f"{later:.1f} s for a later step at {size} size, limit {STEP_LIMIT_S:.0f} s).")
    # A size with no slow number but a missing one might still pass, so there is no answer yet.
    unknown = [size for size in SIZES if all(t <= STEP_LIMIT_S for t in known(size))]
    if unknown:
        missing = "; ".join(f"no {' or '.join(w for w, t in times[size].items() if t is None)} time at {size} size"
                            for size in unknown)
        return f"{name}: could not measure with the desktop running: {missing}."
    size = min(SIZES, key=lambda s: max(known(s)))
    slow = [(what, t) for what, t in times[size].items() if t is not None and t > STEP_LIMIT_S]
    return f"{name}: stop here: at the best size ({size}) {words(slow)}, over {STEP_LIMIT_S:.0f} s."


def report(model: str, folder: Path, out: Path) -> tuple[str, int]:
    """The markdown (table and verdict) and the exit code; writes report-<model>.json."""
    disk = json.loads((folder / "disk.json").read_text(encoding="utf-8")) if (folder / "disk.json").exists() else {}
    files = disk.get("files") or {}
    on_disk = f"{sum(files.values()) / GB:.2f} GB" if files else "-"
    found: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        path = out / f"measure-{model}-{condition}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["oom"] or any(c["outcome"] in ("ok", "timeout") for c in data["calls"]):
                found[condition] = data
    lines = ["| Model | Desktop | Picture size | Step | Calls | Median s | Slowest s | Tokens/s | "
             "Tokens from cache | Peak memory | Lowest free | Swap used | On disk |", "|" + "---|" * 13]
    for condition, data in found.items():
        passes = data["passes"]
        for kind, cache in ((FIRST, "off"), (LATER, "on")):
            own = [p for p in passes if p["cache"] == cache]
            for size in SIZES:
                rows = _timed(data["calls"], kind, size)
                seconds = [c["seconds"] for c in rows]
                late = sum(c["outcome"] == "timeout" for c in rows)
                errors = sum(c["outcome"] == "error" and c["cache"] == cache and c["size"] == size
                             for c in data["calls"])
                extra = ", ".join(f"{n} {what}" for n, what in ((late, "timed out"), (errors, "errors")) if n)
                lines.append("| " + " | ".join([
                    MODELS[model]["title"], condition, size, kind,
                    f"{len(rows)}" + (f" ({extra})" if extra else ""),
                    _cell(_median(rows, "seconds")), _cell(max(seconds) if seconds else None),
                    _cell(_median(rows, "tokens_per_second")), _cell(_median(rows, "cached_tokens")),
                    _cell(_worst(own, "peak_container_gb", max), " GB"),
                    _cell(_worst(own, "min_available_gb", min), " GB"),
                    _cell(_worst(own, "max_swap_gb", max), " GB"), on_disk]) + " |")
    calls = [c for data in found.values() for c in data["calls"]]
    answered = [c for c in calls if c["outcome"] == "ok"]
    notes = [
        f"Replies Operon could read as an action: {sum(c['parsed'] for c in answered)} of {len(answered)} "
        f"(actions seen: {', '.join(sorted({c['action'] for c in answered if c['parsed']})) or 'none'}). Not a score.",
        "Load seconds: " + (", ".join(f"{c} desktop, cache {p['cache']}: {_cell(p.get('load_seconds'))}"
                                      for c, d in found.items() for p in d["passes"]) or "-"),
        f"Free disk at the model folder: {_cell(disk.get('free_gb_before'), ' GB')} before the download, "
        f"{_cell(disk.get('free_gb_after'), ' GB')} after.",
        "A first step sends one screenshot. Steps 3 and 4 of a run send three, with the run's history, as a real run "
        "does (the actions are not run).",
    ]
    errors = sorted({c["note"] for c in calls if c["outcome"] == "error"})
    notes += [f"Error: {' '.join(note.split())}" for note in errors]
    line = verdict(model, found.get("running"))
    text = "\n".join([f"**{line}**", "", *lines, "", *(f"- {note}" for note in notes)]) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"report-{model}.json").write_text(
        json.dumps({"model": model, "verdict": line, "disk": disk, "conditions": found}, indent=2) + "\n",
        encoding="utf-8")
    return text, 0 if len(found) == len(CONDITIONS) and "could not measure" not in line else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.open_model_speed", description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "convert", "measure", "report"):
        sub = commands.add_parser(name)
        sub.add_argument("--model", required=True, choices=sorted(MODELS))
        sub.add_argument("--dir", required=True, type=Path, help="folder of the model files")
        if name in ("measure", "report"):
            sub.add_argument("--out", required=True, type=Path, help="folder of the results")
        if name == "measure":
            sub.add_argument("--shots", required=True, type=Path, help="folder of the three screenshots")
            sub.add_argument("--condition", required=True, choices=CONDITIONS, help="is the desktop running")
            sub.add_argument("--budget-minutes", type=float, default=BUDGET_MINUTES)
    sub = commands.add_parser("shots")
    sub.add_argument("--url", required=True, help="the OSWorld desktop's server")
    sub.add_argument("--out", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch":
            fetch(args.model, args.dir)
        elif args.command == "convert":
            convert(args.model, args.dir)
        elif args.command == "shots":
            take_shots(args.url, args.out)
        elif args.command == "measure":
            measure(args.model, args.dir, args.shots, args.condition, args.out, budget_s=args.budget_minutes * 60)
        else:
            text, code = report(args.model, args.dir, args.out)
            _print(text)
            if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
                with open(summary, "a", encoding="utf-8") as stream:
                    stream.write(text + "\n")
            return code
    except (CannotMeasure, OSError, subprocess.SubprocessError) as exc:
        _print(f"::error::could not measure: {exc}")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
